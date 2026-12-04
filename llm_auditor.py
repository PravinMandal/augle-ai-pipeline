#!/usr/bin/env python3
"""RAG + tool-calling auditor for the Augle circuit-board detection pipeline.

Phase 3 of the Augle assignment.  The module ingests the COCO annotation files,
the training run artefacts and the scrape manifest into a chunked, embeddable
corpus, serves retrieval over FAISS, and lets a local OpenAI-compatible LLM
(Ollama + qwen2.5:3b-instruct) call five real Python tools before answering.

Public API (see SPEC.md section 5)::

    build_index(data_dir="data", runs_dir="runs", out_dir="audit",
                embed_backend="auto", rebuild=False) -> dict
    retrieve(question, k=6) -> list[dict]
    get_llm() -> object | None
    TOOLS: list[dict]
    call_tool(name, args) -> dict
    ask(question, k=6, max_tool_rounds=6, verbose=False) -> dict
    main(argv=None)

Everything runs locally: sentence-transformers/all-MiniLM-L6-v2 for the default
embeddings (or Ollama `nomic-embed-text`), FAISS `IndexFlatIP`, and a local
Ollama chat model.  There are no network API keys and no cloud calls.

CLI::

    python llm_auditor.py build [--rebuild] [--embed-backend auto|st|ollama]
    python llm_auditor.py ask "How many images are in the training split?"
    python llm_auditor.py chat
    python llm_auditor.py eval
    python llm_auditor.py tools

All commands accept `--data-dir`, `--runs-dir` and `--out-dir`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

# --------------------------------------------------------------------------- #
# Configuration / module state
# --------------------------------------------------------------------------- #

DEFAULT_DATA_DIR = "data"
DEFAULT_RUNS_DIR = "runs"
DEFAULT_OUT_DIR = "audit"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
EMBED_MODEL_ST = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_MODEL_OLLAMA = "nomic-embed-text"
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "qwen2.5:3b-instruct")
LLM_TEMPERATURE = 0.1
LLM_TIMEOUT = 90.0
MAX_TOOL_ROUNDS = 6

CONFIG: dict[str, str] = {
    "data_dir": DEFAULT_DATA_DIR,
    "runs_dir": DEFAULT_RUNS_DIR,
    "out_dir": DEFAULT_OUT_DIR,
}

_STATE: dict[str, Any] = {}


def configure(
    data_dir: str | os.PathLike[str] | None = None,
    runs_dir: str | os.PathLike[str] | None = None,
    out_dir: str | os.PathLike[str] | None = None,
) -> None:
    """Point the module at another corpus/run/output tree (used by tests/CLI)."""
    if data_dir is not None:
        CONFIG["data_dir"] = str(data_dir)
    if runs_dir is not None:
        CONFIG["runs_dir"] = str(runs_dir)
    if out_dir is not None:
        CONFIG["out_dir"] = str(out_dir)
    # A different output directory invalidates the in-memory index cache.
    _STATE.clear()


def _paths() -> tuple[Path, Path, Path]:
    return (
        Path(CONFIG["data_dir"]),
        Path(CONFIG["runs_dir"]),
        Path(CONFIG["out_dir"]),
    )


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / Path / tuple values to JSON-safe objects."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        return obj
    try:  # numpy scalars / arrays
        import numpy as np

        if isinstance(obj, np.generic):
            return _jsonable(obj.item())
        if isinstance(obj, np.ndarray):
            return _jsonable(obj.tolist())
    except Exception:  # pragma: no cover - numpy always present here
        pass
    return str(obj)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_coco(data_dir: Path, split: str) -> dict[str, Any] | None:
    """Load `instances_<split>.json`.  Returns None only when the file is absent."""
    path = data_dir / "annotations" / f"instances_{split}.json"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _coco_or_raise(split: str) -> dict[str, Any]:
    data_dir, _, _ = _paths()
    coco = _load_coco(data_dir, split)
    if coco is None:
        raise FileNotFoundError(
            f"Missing {data_dir / 'annotations' / f'instances_{split}.json'}. "
            "Run Phase 1 (collect_and_annotate.py) first or pass --data-dir."
        )
    return coco


def _category_name(coco: dict[str, Any], cat_id: int) -> str:
    for cat in coco.get("categories", []):
        if cat.get("id") == cat_id:
            return str(cat.get("name", f"category_{cat_id}"))
    return f"category_{cat_id}"


def _license_map(coco: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(lic.get("id", -1)): lic for lic in coco.get("licenses", [])}


def _stats(values: Sequence[float]) -> dict[str, float | int | None]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"count": 0, "min": None, "mean": None, "median": None, "max": None}
    ordered = sorted(vals)

    def percentile(q: float) -> float:
        if len(ordered) == 1:
            return ordered[0]
        pos = q * (len(ordered) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)

    return {
        "count": len(vals),
        "min": round(min(vals), 3),
        "p10": round(percentile(0.10), 3),
        "mean": round(statistics.fmean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "p90": round(percentile(0.90), 3),
        "max": round(max(vals), 3),
    }


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _iou_xywh(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay, aw, ah = (float(v) for v in a[:4])
    bx, by, bw, bh = (float(v) for v in b[:4])
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    separators: Sequence[str] | None = None,
) -> list[str]:
    """Recursive character splitter.

    Splits on paragraph, line, sentence, word and finally hard character
    boundaries.  Atoms are greedily packed up to `chunk_size` characters and
    every chunk after the first is prefixed with the last `overlap` characters
    of the previous chunk.  No returned chunk is longer than
    `chunk_size + overlap`, and every input atom appears in at least one chunk.
    """
    text = (text or "").strip()
    if not text:
        return []
    seps = list(separators or ["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""])

    def _split(t: str, sep_list: Sequence[str]) -> list[str]:
        if len(t) <= chunk_size:
            return [t]
        if not sep_list:
            return [t[i : i + chunk_size] for i in range(0, len(t), chunk_size)]
        sep = sep_list[0]
        if sep == "":
            # Hard split: backtrack to the last space so a chunk never starts
            # mid-word (a long URL used to begin with "technician_monitors...").
            out = []
            start = 0
            while start < len(t):
                end = min(start + chunk_size, len(t))
                if end < len(t):
                    cut = t.rfind(" ", start, end)
                    if cut > start + chunk_size // 2:
                        end = cut + 1
                out.append(t[start:end])
                start = end
            return out
        parts = t.split(sep)
        pieces: list[str] = []
        for i, part in enumerate(parts):
            if not part:
                continue
            pieces.append(part + (sep if i < len(parts) - 1 else ""))
        if len(pieces) <= 1:
            return _split(t, sep_list[1:])
        out: list[str] = []
        for piece in pieces:
            if len(piece) <= chunk_size:
                out.append(piece)
            else:
                out.extend(_split(piece, sep_list[1:]))
        return out

    atoms = _split(text, seps)

    chunks: list[str] = []
    current = ""
    soft_limit = chunk_size + overlap
    for atom in atoms:
        if not current:
            current = atom
        elif len(current) + len(atom) <= chunk_size:
            current += atom
        elif len(current) < chunk_size * 0.25 and len(current) + len(atom) <= soft_limit:
            # Keep a short heading/lead-in with its body instead of emitting an
            # orphan chunk such as "# Dataset summary" on its own.
            current += atom
        else:
            chunks.append(current)
            current = atom
    if current:
        chunks.append(current)

    max_len = chunk_size + overlap
    if overlap > 0 and len(chunks) > 1:
        merged = [chunks[0]]
        for i in range(1, len(chunks)):
            room = max_len - len(chunks[i])
            prefix = chunks[i - 1][-overlap:] if room > 0 else ""
            if len(prefix) > room:
                prefix = prefix[-room:]
            merged.append(prefix + chunks[i])
        chunks = merged
    final: list[str] = []
    for chunk in chunks:
        if len(chunk) <= max_len:
            final.append(chunk)
        else:
            final.extend(chunk[i : i + max_len] for i in range(0, len(chunk), max_len))
    return [c.strip() for c in final if c.strip()]


# --------------------------------------------------------------------------- #
# Document corpus construction
# --------------------------------------------------------------------------- #


def _all_image_annotations(coco: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    return by_image


def _combined_corpus(
    all_coco: dict[str, Any] | None,
    train: dict[str, Any] | None,
    val: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if all_coco is not None:
        return all_coco
    if train is None and val is None:
        return None
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for coco in (train, val):
        if coco is None:
            continue
        images.extend(coco.get("images", []))
        annotations.extend(coco.get("annotations", []))
    base = train or val or {}
    return {
        "info": base.get("info", {}),
        "licenses": base.get("licenses", []),
        "categories": base.get("categories", []),
        "images": images,
        "annotations": annotations,
    }


def _decode_rle(segmentation: dict[str, Any]) -> Any:
    """Decode one COCO RLE mask to a 2-D uint8 array, or None on failure."""
    try:
        from pycocotools import mask as mask_utils

        counts = segmentation["counts"]
        if isinstance(counts, str):
            counts = counts.encode("ascii")
        decoded = mask_utils.decode({"size": list(segmentation["size"]), "counts": counts})
        if decoded.ndim == 3:
            decoded = decoded[:, :, 0]
        return decoded
    except Exception:
        return None


def _quality_report(
    coco: dict[str, Any],
    iou_threshold: float = 0.7,
    min_area: float = 64.0,
    max_aspect: float = 6.0,
) -> dict[str, Any]:
    by_image = _all_image_annotations(coco)
    overlapping: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    tiny: list[dict[str, Any]] = []
    extreme: list[dict[str, Any]] = []
    max_pair_iou = 0.0

    for image_id, anns in by_image.items():
        for i in range(len(anns)):
            a = anns[i]
            ax, ay, aw, ah = (float(v) for v in a["bbox"][:4])
            area_a = float(a.get("area", aw * ah))
            if area_a < min_area:
                tiny.append({"image_id": image_id, "annotation_id": int(a["id"]), "area": round(area_a, 2)})
            if ah > 0 and aw > 0:
                aspect = max(aw / ah, ah / aw)
                if aspect > max_aspect:
                    extreme.append(
                        {
                            "image_id": image_id,
                            "annotation_id": int(a["id"]),
                            "aspect": round(aspect, 2),
                            "bbox": [round(aw, 1), round(ah, 1)],
                        }
                    )
            for j in range(i + 1, len(anns)):
                b = anns[j]
                iou = _iou_xywh(a["bbox"], b["bbox"])
                max_pair_iou = max(max_pair_iou, float(iou))
                if iou >= iou_threshold:
                    record = {
                        "image_id": image_id,
                        "a": int(a["id"]),
                        "b": int(b["id"]),
                        "iou": round(iou, 4),
                    }
                    overlapping.append(record)
                    bx, by, bw, bh = (float(v) for v in b["bbox"][:4])
                    if abs(ax - bx) <= 1 and abs(ay - by) <= 1 and abs(aw - bw) <= 1 and abs(ah - bh) <= 1:
                        duplicates.append(record)

    overlapping.sort(key=lambda r: r["iou"], reverse=True)
    tiny.sort(key=lambda r: r["area"])
    extreme.sort(key=lambda r: r["aspect"], reverse=True)

    # Class balance: the brief asks the auditor to flag class imbalance, and a
    # single-class corpus should say so explicitly rather than stay silent.
    category_name = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
    class_counts: dict[str, int] = {}
    for ann in coco.get("annotations", []):
        name = category_name.get(int(ann.get("category_id", 0)), "unknown")
        class_counts[name] = class_counts.get(name, 0) + 1
    values = [v for v in class_counts.values() if v]
    imbalance = round(max(values) / min(values), 3) if len(values) > 1 else 1.0

    # Over-segmentation: count connected components per mask.  A mask that
    # decodes into several disjoint blobs usually means SAM split one board.
    import cv2

    fragmented: list[dict[str, Any]] = []
    extra_components = 0
    for ann in coco.get("annotations", []):
        segmentation = ann.get("segmentation") or {}
        if not isinstance(segmentation, dict) or "counts" not in segmentation:
            continue
        mask = _decode_rle(segmentation)
        if mask is None:
            continue
        count, _ = cv2.connectedComponents(mask.astype("uint8"), connectivity=8)
        components = max(0, count - 1)
        if components > 1:
            extra_components += components - 1
            fragmented.append(
                {
                    "image_id": int(ann["image_id"]),
                    "annotation_id": int(ann["id"]),
                    "components": components,
                }
            )
    fragmented.sort(key=lambda r: -r["components"])

    return {
        "iou_threshold": iou_threshold,
        "min_area": min_area,
        "max_aspect": max_aspect,
        "images_checked": len(by_image),
        "annotations_checked": sum(len(v) for v in by_image.values()),
        "max_pair_iou": round(max_pair_iou, 4),
        "pairs_above_zero": sum(1 for _ in overlapping),
        "min_box_area_px2": round(
            min(float(a.get("area", 0)) for a in coco.get("annotations", [])), 1
        )
        if coco.get("annotations")
        else None,
        "median_box_area_px2": round(
            statistics.median([float(a.get("area", 0)) for a in coco.get("annotations", [])]), 1
        )
        if coco.get("annotations")
        else None,
        "counts": {
            "overlapping_pairs": len(overlapping),
            "duplicate_boxes": len(duplicates),
            "tiny_boxes": len(tiny),
            "extreme_aspect_boxes": len(extreme),
            "fragmented_masks": len(fragmented),
            "extra_mask_components": extra_components,
            "classes": len(class_counts),
            "class_imbalance_ratio": imbalance,
        },
        "class_counts": class_counts,
        "overlapping_pairs": overlapping[:100],
        "duplicate_boxes": duplicates[:100],
        "tiny_boxes": tiny[:100],
        "extreme_aspect_boxes": extreme[:100],
        "fragmented_masks": fragmented[:100],
    }


def _scrape_manifest(data_dir: Path) -> list[dict[str, Any]]:
    path = data_dir / "annotations" / "scrape_manifest.jsonl"
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _manifest_by_file(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        for key in ("file_name", "filename", "local_path"):
            value = row.get(key)
            if value:
                out[Path(str(value)).name] = row
    return out


def _build_documents() -> list[dict[str, Any]]:
    """Create the document corpus from COCO, training artefacts and manifest."""
    data_dir, runs_dir, _ = _paths()
    train = _load_coco(data_dir, "train")
    val = _load_coco(data_dir, "val")
    all_coco = _load_coco(data_dir, "all")
    corpus = _combined_corpus(all_coco, train, val)
    if corpus is None:
        raise FileNotFoundError(
            f"No COCO annotations found under {data_dir / 'annotations'}. "
            "Expected instances_train.json / instances_val.json / instances_all.json."
        )

    manifest_rows = _scrape_manifest(data_dir)
    manifest = _manifest_by_file(manifest_rows)
    docs: list[dict[str, Any]] = []

    def add(doc_id: str, source: str, section: str, text: str, image_id: int | None = None) -> None:
        text = text.strip()
        if not text:
            return
        doc: dict[str, Any] = {
            "doc_id": doc_id,
            "source": source,
            "section": section,
            "text": text,
        }
        if image_id is not None:
            doc["image_id"] = int(image_id)
        docs.append(doc)

    images = corpus.get("images", [])
    annotations = corpus.get("annotations", [])
    by_image = _all_image_annotations(corpus)
    licenses = _license_map(corpus)
    info = corpus.get("info", {})

    split_counts: dict[str, dict[str, int]] = {}
    for name, coco in (("train", train), ("val", val), ("all", all_coco)):
        if coco is None:
            continue
        split_counts[name] = {
            "images": len(coco.get("images", [])),
            "annotations": len(coco.get("annotations", [])),
        }

    licence_counts: dict[str, int] = {}
    for image in images:
        lic = licenses.get(int(image.get("license", -1)), {})
        name = str(lic.get("name", image.get("license_name", "unknown")))
        licence_counts[name] = licence_counts.get(name, 0) + 1

    widths = [float(i.get("width", 0)) for i in images if i.get("width")]
    heights = [float(i.get("height", 0)) for i in images if i.get("height")]
    _dims = {
        int(i["id"]): (float(i.get("width", 0)), float(i.get("height", 0)))
        for i in images
    }
    areas = [float(a.get("area", 0)) for a in annotations]
    boxes_per_image = [len(by_image.get(int(i["id"]), [])) for i in images]
    total_images = len(images)
    total_anns = len(annotations)

    split_text = ", ".join(
        f"{name}={vals['images']} images/{vals['annotations']} annotations"
        for name, vals in split_counts.items()
    ) or "unknown"
    licence_pairs = sorted(licence_counts.items(), key=lambda kv: -kv[1])
    licence_text = ", ".join(f"{name} ({count})" for name, count in licence_pairs) or "unknown"
    mp = (statistics.fmean(widths) * statistics.fmean(heights) / 1e6) if widths and heights else 0.0

    add(
        "dataset_summary",
        "dataset_summary",
        "overview",
        (
            "# Dataset summary\n\n"
            f"The corpus contains {total_images} images and {total_anns} annotations of the single "
            "category `circuit_board` (supercategory electronics).\n"
            f"Split counts: {split_text}.\n"
            f"Image resolution: width {_fmt(_stats(widths)['min'], 0)}-{_fmt(_stats(widths)['max'], 0)} px, "
            f"height {_fmt(_stats(heights)['min'], 0)}-{_fmt(_stats(heights)['max'], 0)} px "
            f"(mean {mp:.2f} megapixels).\n"
            f"Boxes per image: mean {_fmt(_stats(boxes_per_image)['mean'], 2)}, "
            f"max {_fmt(_stats(boxes_per_image)['max'], 0)}.\n"
            f"Box area (px^2): min {_fmt(_stats(areas)['min'], 1)}, mean {_fmt(_stats(areas)['mean'], 1)}, "
            f"max {_fmt(_stats(areas)['max'], 1)}.\n"
            f"Licences: {licence_text}.\n"
            f"Annotation pipeline: {info.get('annotator', 'Grounding DINO + SAM')}; "
            f"text prompt: {info.get('prompt', 'circuit board')!r}; "
            f"score threshold: {info.get('score_threshold', 'n/a')}.\n"
            f"Licence names, authors and source URLs are recorded per image in the COCO `images[]` "
            "fields and in the scrape manifest (`data/annotations/scrape_manifest.jsonl`)."
        ),
    )

    for split_name, coco in (("train", train), ("val", val), ("all", all_coco)):
        if coco is None:
            continue
        c_images = coco.get("images", [])
        c_anns = coco.get("annotations", [])
        c_by_image = _all_image_annotations(coco)
        c_areas = [float(a.get("area", 0)) for a in c_anns]
        c_bpi = [len(c_by_image.get(int(i["id"]), [])) for i in c_images]
        add(
            f"split_stats_{split_name}",
            f"split_stats_{split_name}",
            "splits",
            (
                f"# {split_name.capitalize()} split statistics\n\n"
                f"The {split_name} split has {len(c_images)} images and {len(c_anns)} annotations.\n"
                f"Boxes per image: min {_fmt(_stats(c_bpi)['min'], 0)}, "
                f"mean {_fmt(_stats(c_bpi)['mean'], 2)}, max {_fmt(_stats(c_bpi)['max'], 0)}.\n"
                f"Box area (px^2): min {_fmt(_stats(c_areas)['min'], 1)}, "
                f"mean {_fmt(_stats(c_areas)['mean'], 1)}, max {_fmt(_stats(c_areas)['max'], 1)}.\n"
                f"Images without boxes: {sum(1 for n in c_bpi if n == 0)}."
            ),
        )

    for cat in corpus.get("categories", []):
        cat_id = int(cat.get("id", 0))
        cat_anns = [a for a in annotations if int(a.get("category_id", -1)) == cat_id]
        cat_images = {int(a["image_id"]) for a in cat_anns}
        cat_areas = [float(a.get("area", 0)) for a in cat_anns]
        cat_bpi = [len(by_image.get(int(i["id"]), [])) for i in images if int(i["id"]) in cat_images]
        add(
            "per_class_stats",
            "per_class_stats",
            "classes",
            (
                f"# Per-class statistics: {cat.get('name', cat_id)}\n\n"
                f"Category id {cat_id}, supercategory {cat.get('supercategory', 'n/a')}.\n"
                f"Annotations: {len(cat_anns)} across {len(cat_images)} images.\n"
                f"Boxes per positive image: mean {_fmt(_stats(cat_bpi)['mean'], 2)}, "
                f"max {_fmt(_stats(cat_bpi)['max'], 0)}.\n"
                f"Box area (px^2): min {_fmt(_stats(cat_areas)['min'], 1)}, "
                f"mean {_fmt(_stats(cat_areas)['mean'], 1)}, max {_fmt(_stats(cat_areas)['max'], 1)}."
            ),
        )

    # Licence documents grouped by licence name.
    by_licence: dict[str, list[int]] = {}
    for image in images:
        lic = licenses.get(int(image.get("license", -1)), {})
        name = str(lic.get("name", image.get("license_name", "unknown")))
        by_licence.setdefault(name, []).append(int(image.get("id", 0)))
    for lic_name, ids in sorted(by_licence.items(), key=lambda kv: -len(kv[1])):
        add(
            "licence_" + re.sub(r"[^a-z0-9]+", "_", lic_name.lower()).strip("_"),
            "licences",
            "licensing",
            (
                f"# Licence: {lic_name}\n\n"
                f"{len(ids)} images use the {lic_name} licence.\n"
                f"Image ids: {', '.join(str(i) for i in sorted(ids)[:40])}"
                f"{' ...' if len(ids) > 40 else ''}.\n"
                "Each image record in the COCO JSON stores `license`, `source_url`, `author` and "
                "`commons_title`; the scrape manifest stores the original Wikimedia Commons URL, "
                "licence string and author. Attribution is preserved per image."
            ),
        )

    # One document per image.
    for image in images:
        image_id = int(image["id"])
        file_name = str(image.get("file_name", f"{image_id}.jpg"))
        width = float(image.get("width", 0) or 0)
        height = float(image.get("height", 0) or 0)
        anns = by_image.get(image_id, [])
        box_areas = [float(a.get("area", 0)) for a in anns]
        box_widths = [float(a["bbox"][2]) for a in anns]
        box_heights = [float(a["bbox"][3]) for a in anns]
        lic = licenses.get(int(image.get("license", -1)), {})
        lic_name = str(lic.get("name", image.get("license_name", "unknown")))
        mrow = manifest.get(Path(file_name).name, {})
        split = str(image.get("split", "n/a"))
        area_pct = (max(box_areas) / (width * height) * 100.0) if box_areas and width and height else 0.0
        title = image.get("commons_title") or mrow.get("commons_title") or mrow.get("title") or ""
        source_url = image.get("source_url") or mrow.get("source_url") or mrow.get("url") or "unknown"
        add(
            f"image_{image_id}",
            "image",
            "images",
            (
                f"# Image {image_id}: {file_name}\n\n"
                f"Split: {split}. Resolution: {width:.0f} x {height:.0f} px.\n"
                f"Box count: {len(anns)} boxes. Box area (px^2): min {_fmt(_stats(box_areas)['min'], 1)}, "
                f"mean {_fmt(_stats(box_areas)['mean'], 1)}, max {_fmt(_stats(box_areas)['max'], 1)} "
                f"(largest box covers {area_pct:.1f}% of the image).\n"
                f"Box width: {_fmt(_stats(box_widths)['min'], 1)}-{_fmt(_stats(box_widths)['max'], 1)} px; "
                f"height: {_fmt(_stats(box_heights)['min'], 1)}-{_fmt(_stats(box_heights)['max'], 1)} px.\n"
                f"Licence: {lic_name}. Author: {image.get('author', mrow.get('author', 'unknown'))}.\n"
                f"Source: {source_url}.\n"
                + (f"Commons title: {title}.\n" if title else "")
            ),
            image_id=image_id,
        )

    # Annotation-quality findings, computed live at index build time.
    for split_name, coco in (("train", train), ("val", val), ("all", all_coco)):
        if coco is None:
            continue
        report = _quality_report(coco)
        counts = report["counts"]
        sample_pairs = report["overlapping_pairs"][:5]
        sample_tiny = report["tiny_boxes"][:5]
        sample_extreme = report["extreme_aspect_boxes"][:5]
        add(
            f"annotation_quality_{split_name}",
            f"annotation_quality_{split_name}",
            "quality",
            (
                f"# Annotation quality findings ({split_name})\n\n"
                f"Live check over {report['images_checked']} images and "
                f"{report['annotations_checked']} annotations.\n"
                f"Overlapping box pairs at IoU >= {report['iou_threshold']}: {counts['overlapping_pairs']}. "
                f"Exact duplicate boxes: {counts['duplicate_boxes']}.\n"
                f"Tiny boxes (area < {report['min_area']} px^2): {counts['tiny_boxes']}.\n"
                f"Extreme aspect-ratio boxes (ratio > {report['max_aspect']}): "
                f"{counts['extreme_aspect_boxes']}.\n"
                + (f"Largest overlaps: {json.dumps(sample_pairs)}.\n" if sample_pairs else "")
                + (f"Smallest boxes: {json.dumps(sample_tiny)}.\n" if sample_tiny else "")
                + (f"Most extreme aspects: {json.dumps(sample_extreme)}.\n" if sample_extreme else "")
                + "These findings come from the COCO boxes themselves, not from the vector index."
            ),
        )

    if manifest_rows:
        lic_rows: dict[str, int] = {}
        for row in manifest_rows:
            name = str(row.get("license") or row.get("licence") or "unknown")
            lic_rows[name] = lic_rows.get(name, 0) + 1
        add(
            "scrape_manifest",
            "scrape_manifest",
            "licensing",
            (
                "# Scrape manifest\n\n"
                f"{len(manifest_rows)} downloaded images have a manifest record with url, licence, "
                "author and title.\n"
                f"Licence counts in the manifest: {json.dumps(lic_rows, sort_keys=True)}.\n"
                "The manifest is the audit trail for Wikimedia Commons provenance and attribution."
            ),
        )

    # Training artefacts.
    runs_dir = _paths()[1]
    config = _read_json(runs_dir / "circuitnet" / "config.json") or {}
    metrics = _read_json(runs_dir / "circuitnet" / "metrics.json") or {}
    if not config:
        config = metrics.get("config", {}) or {}
    if config:
        cfg_lines = "\n".join(f"- {key}: {value}" for key, value in sorted(config.items()))
        add(
            "training_config",
            "training_config",
            "training",
            (
                "# Training configuration\n\n"
                "CircuitNet is a custom from-scratch CNN with CenterNet-style heads "
                "(no torchvision or pretrained weights).\n"
                f"{cfg_lines}\n"
                "Optimizer AdamW, ReduceLROnPlateau(mode=min, factor=0.5, patience=4), "
                "gradient clipping at 5.0, penalty-reduced focal loss for the heatmap plus L1 losses "
                "for width/height and sub-cell offset."
            ),
        )

    history = _read_history(runs_dir)
    if history:
        for start in range(0, len(history), 5):
            group = history[start : start + 5]
            lines = [f"# Training history, epochs {group[0]['epoch']}-{group[-1]['epoch']}\n"]
            for row in group:
                lines.append(
                    f"epoch {row.get('epoch', '')}: train_loss={row.get('train_loss', '')}, "
                    f"val_loss={row.get('val_loss', '')}, lr={row.get('lr', '')}, "
                    f"mAP@0.5={row.get('mAP@0.5', '')}, precision={row.get('precision', '')}, "
                    f"recall={row.get('recall', '')}, f1={row.get('f1', '')}, "
                    f"time_s={row.get('time_s', '')}"
                )
            add(
                f"history_{group[0]['epoch']}_{group[-1]['epoch']}",
                "training_history",
                "training",
                "\n".join(lines),
            )

    if metrics:
        final = metrics.get("final", {}) or {}
        per_class = metrics.get("per_class", {}) or {}
        final_lines = [
            "# Final evaluation metrics",
            "",
            f"Best epoch: {metrics.get('best_epoch', 'n/a')}; epochs run: {metrics.get('epochs_run', 'n/a')}; "
            f"stopped early: {metrics.get('stopped_early', 'n/a')}.",
            f"Best validation loss: {_fmt(metrics.get('best_val_loss'))}.",
            f"mAP@0.5: {_fmt(final.get('mAP@0.5'))}; precision: {_fmt(final.get('precision'))}; "
            f"recall: {_fmt(final.get('recall'))}; F1: {_fmt(final.get('f1'))}; "
            f"val loss: {_fmt(final.get('val_loss'))}.",
            f"Test time: {_fmt(metrics.get('test_time_ms_per_image'))} ms/image; "
            f"parameters: {metrics.get('param_count', 'n/a')}.",
        ]
        for name, vals in per_class.items():
            final_lines.append(
                f"Per class {name}: AP@0.5={_fmt(vals.get('AP@0.5'))}, "
                f"precision={_fmt(vals.get('precision'))}, recall={_fmt(vals.get('recall'))}, "
                f"F1={_fmt(vals.get('f1'))}."
            )
        add("final_metrics", "final_metrics", "results", "\n".join(final_lines))

        best_epoch = metrics.get("best_epoch")
        best_loss = metrics.get("best_val_loss")
        final_train = final.get("train_loss")
        final_val = final.get("val_loss")
        if final_train is None and history:
            match = [r for r in history if str(r.get("epoch")) == str(metrics.get("epochs_run"))]
            if match:
                final_train = match[-1].get("train_loss")
        if final_val is None:
            final_val = final.get("val_loss")
        gap = None
        if final_train is not None and final_val is not None:
            try:
                gap = float(final_val) - float(final_train)
            except (TypeError, ValueError):
                gap = None
        if gap is None:
            verdict = "The gap between train and validation loss could not be computed from the recorded metrics."
        elif gap > 0.1:
            verdict = (
                f"The final validation loss exceeds the final training loss by {gap:.3f}, "
                "which is a positive generalisation gap and suggests mild overfitting."
            )
        else:
            verdict = (
                f"The final validation loss is within {abs(gap):.3f} of the training loss, "
                "so there is no strong evidence of overfitting."
            )
        add(
            "best_epoch",
            "best_epoch",
            "results",
            (
                "# Best epoch and overfitting narrative\n\n"
                f"The best epoch is {best_epoch} with validation loss {_fmt(best_loss)}.\n"
                f"{verdict}\n"
                f"Early stopping patience is {config.get('patience', 'n/a')}; "
                f"the run stopped early: {metrics.get('stopped_early', 'n/a')} after "
                f"{metrics.get('epochs_run', 'n/a')} epochs."
            ),
        )

    return docs


def _read_history(runs_dir: Path) -> list[dict[str, Any]]:
    path = runs_dir / "circuitnet" / "history.csv"
    if not path.exists():
        metrics = _read_json(runs_dir / "circuitnet" / "metrics.json") or {}
        fallback = metrics.get("history") or []
        return [row for row in fallback if isinstance(row, dict)]
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                if key is None:
                    continue
                try:
                    parsed[key] = int(value)
                except (TypeError, ValueError):
                    try:
                        parsed[key] = float(value)
                    except (TypeError, ValueError):
                        parsed[key] = value
            rows.append(parsed)
    return rows


# --------------------------------------------------------------------------- #
# Embeddings + FAISS
# --------------------------------------------------------------------------- #


def _normalise(matrix: Any) -> Any:
    import numpy as np

    arr = np.asarray(matrix, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _st_model() -> Any:
    key = "st_model"
    if key not in _STATE:
        from sentence_transformers import SentenceTransformer

        _STATE[key] = SentenceTransformer(EMBED_MODEL_ST)
    return _STATE[key]


def _ollama_embed(texts: Sequence[str], timeout: float = 180.0) -> Any:
    import numpy as np

    payload = json.dumps({"model": EMBED_MODEL_OLLAMA, "input": list(texts)}).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_BASE_URL.rstrip("/") + "/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    vectors = data.get("embeddings")
    if vectors is None:  # older Ollama API
        single = data.get("embedding")
        vectors = [single] if single else []
    return _normalise(np.asarray(vectors, dtype="float32"))


def _embed_texts(texts: Sequence[str], backend: str) -> Any:
    import numpy as np

    if backend == "sentence-transformers":
        model = _st_model()
        return _normalise(
            model.encode(
                list(texts),
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        )
    if backend == "ollama":
        out: list[Any] = []
        batch = 64
        for start in range(0, len(texts), batch):
            out.append(_ollama_embed(texts[start : start + batch]))
        if not out:
            return np.zeros((0, 768), dtype="float32")
        return _normalise(np.vstack(out))
    raise ValueError(f"Unknown embedding backend: {backend}")


def _resolve_backend(requested: str) -> str:
    requested = (requested or "auto").lower()
    if requested in ("auto", ""):
        try:
            _st_model()
            return "sentence-transformers"
        except Exception:
            return "ollama"
    if requested in ("st", "sentence-transformers", "minilm"):
        try:
            _st_model()
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {EMBED_MODEL_ST}: {exc}. "
                "Install sentence-transformers or use --embed-backend ollama."
            ) from exc
        return "sentence-transformers"
    if requested in ("ollama", "nomic", "nomic-embed-text"):
        return "ollama"
    raise ValueError(f"Unknown --embed-backend {requested!r}; use auto, st or ollama.")


def _model_for(backend: str) -> str:
    return EMBED_MODEL_ST if backend == "sentence-transformers" else EMBED_MODEL_OLLAMA


def _corpus_hashes(data_path: Path, run_path: Path) -> dict[str, str]:
    """SHA-256 of every file the index is built from."""
    corpus_files = [
        data_path / "annotations" / "instances_train.json",
        data_path / "annotations" / "instances_val.json",
        data_path / "annotations" / "instances_all.json",
        data_path / "annotations" / "scrape_manifest.jsonl",
        run_path / "circuitnet" / "metrics.json",
        run_path / "circuitnet" / "history.csv",
        run_path / "circuitnet" / "config.json",
    ]
    hashes: dict[str, str] = {}
    for path in corpus_files:
        if path.exists():
            try:
                hashes[str(path)] = _sha256(path)
            except OSError:
                continue
    return hashes


def build_index(
    data_dir: str = DEFAULT_DATA_DIR,
    runs_dir: str = DEFAULT_RUNS_DIR,
    out_dir: str = DEFAULT_OUT_DIR,
    embed_backend: str = "auto",
    rebuild: bool = False,
) -> dict[str, Any]:
    """Ingest the corpus, chunk it, embed it and write the FAISS audit index."""
    configure(data_dir=data_dir, runs_dir=runs_dir, out_dir=out_dir)
    data_path, run_path, out_path = _paths()
    manifest_path = out_path / "manifest.json"

    existing = _read_json(manifest_path) if manifest_path.exists() else None
    if not rebuild and existing:
        files = [out_path / "chunks.jsonl", out_path / "embeddings.npy", out_path / "index.faiss"]
        if all(f.exists() for f in files):
            if (embed_backend or "auto").lower() in ("auto", ""):
                backend = str(existing.get("backend") or _resolve_backend(embed_backend))
            else:
                backend = _resolve_backend(embed_backend)
            if existing.get("backend") != backend:
                raise RuntimeError(
                    f"Existing index at {out_path} was built with {existing.get('backend')} "
                    f"({existing.get('model')}); requested {backend}. "
                    "Run `python llm_auditor.py build --rebuild` to rebuild it."
                )
            stored_hashes = existing.get("corpus_hashes") or {}
            if stored_hashes and stored_hashes != _corpus_hashes(data_path, run_path):
                print(
                    "Corpus changed since the index was built (hash mismatch); "
                    "rebuilding instead of serving stale chunks."
                )
                rebuild = True
            else:
                loaded = _load_assets(out_path)
                summary = dict(existing)
                summary.update(
                    {
                        "reused": True,
                        "out_dir": str(out_path.resolve()),
                        "num_chunks": len(loaded["chunks"]),
                    }
                )
                print(f"Reusing existing index at {out_path} ({summary['num_chunks']} chunks).")
                return _jsonable(summary)

    backend = _resolve_backend(embed_backend)

    docs = _build_documents()
    chunks: list[dict[str, Any]] = []
    for doc in docs:
        pieces = chunk_text(doc["text"])
        heading = doc["text"].splitlines()[0][:90]
        for index, piece in enumerate(pieces):
            text = piece if index == 0 else f"[{heading} — continued]\n{piece}"
            chunk: dict[str, Any] = {
                "doc_id": doc["doc_id"],
                "chunk_id": f"{doc['doc_id']}#{index}",
                "source": doc["source"],
                "section": doc["section"],
                "text": text,
            }
            if "image_id" in doc:
                chunk["image_id"] = doc["image_id"]
            chunks.append(chunk)
    if not chunks:
        raise RuntimeError("Corpus produced zero chunks; refusing to write an empty index.")

    embed_inputs = [f"{c['source']} | {c['section']}\n{c['text']}" for c in chunks]
    print(f"Embedding {len(chunks)} chunks with {_model_for(backend)} ...")
    started = time.time()
    try:
        matrix = _embed_texts(embed_inputs, backend)
    except Exception as exc:
        hint = (
            " Is Ollama running at "
            + OLLAMA_BASE_URL
            + " with `nomic-embed-text` pulled?"
            if backend == "ollama"
            else " Check the sentence-transformers model cache or use --embed-backend ollama."
        )
        raise RuntimeError(f"Embedding with {_model_for(backend)} failed: {exc}.{hint}") from exc
    elapsed = time.time() - started
    dim = int(matrix.shape[1])

    import faiss
    import numpy as np

    matrix = np.ascontiguousarray(matrix.astype("float32"))
    index = faiss.IndexFlatIP(dim)
    index.add(matrix)

    out_path.mkdir(parents=True, exist_ok=True)
    chunks_path = out_path / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    np.save(out_path / "embeddings.npy", matrix)
    faiss.write_index(index, str(out_path / "index.faiss"))

    hashes = _corpus_hashes(data_path, run_path)

    manifest = {
        "built_at": _now_iso(),
        "backend": backend,
        "model": _model_for(backend),
        "dim": dim,
        "num_documents": len(docs),
        "num_chunks": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "corpus_hashes": hashes,
        "files": {
            "chunks": "chunks.jsonl",
            "embeddings": "embeddings.npy",
            "index": "index.faiss",
        },
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)

    _STATE.clear()
    summary = dict(manifest)
    summary.update(
        {
            "reused": False,
            "out_dir": str(out_path.resolve()),
            "embed_seconds": round(elapsed, 2),
        }
    )
    print(
        f"Wrote {len(docs)} documents / {len(chunks)} chunks, dim={dim}, "
        f"backend={backend}, {elapsed:.1f}s -> {out_path.resolve()}"
    )
    return _jsonable(summary)


def _load_assets(out_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    _, _, out_path = _paths()
    if out_dir is not None:
        out_path = Path(out_dir)
    key = "assets:" + str(out_path.resolve())
    if key in _STATE:
        return _STATE[key]

    manifest_path = out_path / "manifest.json"
    chunks_path = out_path / "chunks.jsonl"
    embeddings_path = out_path / "embeddings.npy"
    index_path = out_path / "index.faiss"
    missing = [p for p in (manifest_path, chunks_path, embeddings_path, index_path) if not p.exists()]
    if missing:
        raise RuntimeError(
            f"No usable audit index at {out_path} (missing {', '.join(p.name for p in missing)}). "
            "Run: python llm_auditor.py build"
        )

    import faiss
    import numpy as np

    manifest = _read_json(manifest_path) or {}
    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    embeddings = np.load(embeddings_path)
    index = faiss.read_index(str(index_path))

    dim = int(manifest.get("dim", 0))
    if embeddings.ndim != 2 or embeddings.shape[1] != dim or index.d != dim:
        raise RuntimeError(
            f"Dimension mismatch in {out_path}: manifest dim={dim}, "
            f"embeddings shape={getattr(embeddings, 'shape', None)}, index.d={index.d}. "
            "The index is stale; run `python llm_auditor.py build --rebuild`."
        )
    if len(chunks) != embeddings.shape[0]:
        raise RuntimeError(
            f"Corrupt index at {out_path}: {len(chunks)} chunks but {embeddings.shape[0]} vectors. "
            "Run `python llm_auditor.py build --rebuild`."
        )

    assets = {
        "out_dir": out_path,
        "manifest": manifest,
        "chunks": chunks,
        "embeddings": embeddings,
        "index": index,
    }
    _STATE[key] = assets
    return assets


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

_SYNONYMS: dict[str, str] = {
    "map": "mean average precision AP",
    "ap": "average precision AP",
    "box": "annotation bounding box",
    "boxes": "annotations bounding boxes",
    "annotation": "label bounding box",
    "annotations": "labels boxes",
    "overfit": "overfitting generalisation gap train validation loss",
    "overfitting": "generalisation gap train validation loss",
    "tiny": "small area boxes",
    "small": "tiny area boxes",
    "images": "image count dataset",
    "licence": "license attribution Wikimedia Commons",
    "license": "licence attribution Wikimedia Commons",
    "lr": "learning rate",
    "quality": "duplicate overlap tiny extreme aspect annotation quality",
}


def expand_query(question: str) -> str:
    """Append domain synonyms so short questions hit the right chunks."""
    lowered = question.lower()
    extras: list[str] = []
    for token, expansion in _SYNONYMS.items():
        if re.search(rf"\b{re.escape(token)}\b", lowered):
            extras.append(expansion)
    if not extras:
        return question
    seen: list[str] = []
    for extra in extras:
        if extra not in seen:
            seen.append(extra)
    return question + " " + " ".join(seen)


def _lexical_boost(question: str, chunk: dict[str, Any]) -> float:
    """Small, deterministic boost when question words match chunk metadata.

    Pure embedding similarity can rank an annotation-quality chunk above the
    dataset summary for "how many images/annotations" because both mention
    counts.  Matching the question against `source`/`doc_id`/`section` (never
    the chunk body) restores the obvious intent without hard-coding answers.
    """
    stop = {
        "the", "and", "for", "are", "was", "were", "with", "what", "which", "how",
        "many", "much", "does", "did", "has", "have", "from", "that", "this", "into",
        "you", "your", "give", "show", "tell", "me", "about", "there", "their",
    }
    tokens = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 3 and t not in stop}
    fields = " ".join(
        str(chunk.get(key, "")) for key in ("source", "doc_id", "section")
    ).replace("_", " ").lower()
    hits = sum(1 for token in tokens if token in fields)
    boost = min(0.16, 0.04 * hits)
    # Explicit "image 7" questions should land on image_7, not on a quality doc
    # that merely mentions boxes and images.
    match = re.search(r"(?:image|img)\s*#?\s*(\d+)", question, re.IGNORECASE)
    if match and str(chunk.get("doc_id", "")) == f"image_{int(match.group(1))}":
        boost += 0.60
    return boost


def retrieve(
    question: str,
    k: int = 6,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return the top-k chunks for a question, optionally filtered by metadata."""
    assets = _load_assets()
    manifest = assets["manifest"]
    backend = str(manifest.get("backend", "sentence-transformers"))
    query = expand_query(question)
    vector = _embed_texts([query], backend)
    if vector.shape[1] != int(manifest.get("dim", 0)):
        raise RuntimeError(
            f"Query embedding dimension {vector.shape[1]} does not match the index dimension "
            f"{manifest.get('dim')} ({manifest.get('model')}). Run `python llm_auditor.py build --rebuild`."
        )
    pool = min(max(int(k) * (20 if where else 6), int(k)), len(assets["chunks"]))
    scores, indices = assets["index"].search(vector.astype("float32"), pool)

    candidates: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = assets["chunks"][int(idx)]
        if where and any(chunk.get(key) != value for key, value in where.items()):
            continue
        candidates.append(
            {
                "text": chunk["text"],
                "score": round(min(1.0, float(score) + _lexical_boost(question, chunk)), 6),
                "source": chunk["source"],
                "doc_id": chunk["doc_id"],
                "section": chunk["section"],
            }
        )
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[: int(k)]


# --------------------------------------------------------------------------- #
# Tools
# --------------------------------------------------------------------------- #

TOOL_NAMES = (
    "query_coco_stats",
    "check_annotation_quality",
    "plot_training_curve",
    "render_annotations",
    "retrieval_eval",
)


def _split_from_text(text: str) -> str:
    lowered = text.lower()
    if re.search(r"\b(validation|val)\b", lowered):
        return "val"
    if re.search(r"\btraining\b|\btrain\b", lowered):
        return "train"
    if any(token in lowered for token in ("dataset", "corpus", "all split", "entire", "whole")):
        return "all"
    return "train"


def query_coco_stats(split: str = "train", group_by: str = "class", top_k: int = 10) -> dict[str, Any]:
    """Live COCO statistics; never reads the vector index."""
    split = str(split).lower()
    if split == "validation":
        split = "val"
    if split not in ("train", "val", "all"):
        return {"error": f"unknown split {split!r}; use train, val or all"}
    coco = _coco_or_raise(split)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    by_image = _all_image_annotations(coco)
    areas = [float(a.get("area", 0)) for a in annotations]
    boxes_per_image = [len(by_image.get(int(i["id"]), [])) for i in images]
    widths = [float(i.get("width", 0)) for i in images if i.get("width")]
    heights = [float(i.get("height", 0)) for i in images if i.get("height")]
    _dims = {
        int(i["id"]): (float(i.get("width", 0)), float(i.get("height", 0)))
        for i in images
    }

    result: dict[str, Any] = {
        "split": split,
        "group_by": group_by,
        "totals": {
            "images": len(images),
            "annotations": len(annotations),
            "images_with_annotations": sum(1 for i in images if by_image.get(int(i["id"]))),
            "boxes_per_image": _stats(boxes_per_image),
        },
        "box_area_px2": _stats(areas),
        "box_area_fraction": _stats(
            [
                float(a.get("area", 0)) / (dims[0] * dims[1])
                for a in annotations
                if (dims := _dims.get(int(a.get("image_id", -1)))) and dims[0] > 0 and dims[1] > 0
            ]
        ),
        "image_width_px": _stats(widths),
        "image_height_px": _stats(heights),
    }

    group_by = str(group_by or "class").lower()
    if group_by == "class":
        groups = []
        for cat in coco.get("categories", []):
            cat_id = int(cat.get("id", 0))
            cat_anns = [a for a in annotations if int(a.get("category_id", -1)) == cat_id]
            cat_images = {int(a["image_id"]) for a in cat_anns}
            groups.append(
                {
                    "category": cat.get("name", f"category_{cat_id}"),
                    "category_id": cat_id,
                    "annotations": len(cat_anns),
                    "images": len(cat_images),
                    "area_px2": _stats([float(a.get("area", 0)) for a in cat_anns]),
                }
            )
        result["groups"] = sorted(groups, key=lambda g: -g["annotations"])
    elif group_by == "split":
        groups = []
        for name in ("train", "val", "all"):
            coco_name = _load_coco(_paths()[0], name)
            if coco_name is None:
                continue
            groups.append(
                {
                    "split": name,
                    "images": len(coco_name.get("images", [])),
                    "annotations": len(coco_name.get("annotations", [])),
                }
            )
        result["groups"] = groups
    elif group_by in ("image", "images"):
        rows = [
            {
                "image_id": int(image["id"]),
                "file_name": image.get("file_name"),
                "boxes": len(by_image.get(int(image["id"]), [])),
            }
            for image in images
        ]
        rows.sort(key=lambda r: (-r["boxes"], r["image_id"]))
        result["groups"] = rows[: max(1, int(top_k))]
    else:
        return {"error": f"unknown group_by {group_by!r}; use class, split or image"}

    return _jsonable(result)


def check_annotation_quality(
    split: str = "train",
    iou_threshold: float = 0.7,
    min_area: float = 64.0,
    max_aspect: float = 6.0,
) -> dict[str, Any]:
    """Live duplicate/overlap/tiny/extreme-aspect audit over COCO boxes."""
    split = str(split).lower()
    if split == "validation":
        split = "val"
    if split not in ("train", "val", "all"):
        return {"error": f"unknown split {split!r}; use train, val or all"}
    if not 0.0 < float(iou_threshold) <= 1.0:
        return {"error": "iou_threshold must be in (0, 1]"}
    if float(min_area) < 1.0:
        return {"error": "min_area must be >= 1 pixel"}
    if float(max_aspect) < 1.0:
        return {"error": "max_aspect must be >= 1"}
    coco = _coco_or_raise(split)
    report = _quality_report(
        coco,
        iou_threshold=float(iou_threshold),
        min_area=float(min_area),
        max_aspect=float(max_aspect),
    )
    report["split"] = split
    return _jsonable(report)


def plot_training_curve(metric: str = "val_loss", smooth: int = 1) -> dict[str, Any]:
    """Plot a history.csv metric to audit/plots and return summary statistics."""
    data_dir, runs_dir, out_dir = _paths()
    history = _read_history(runs_dir)
    if not history:
        return {"error": f"no training history at {runs_dir / 'circuitnet' / 'history.csv'}"}
    available = [k for k in history[0].keys() if k != "epoch"]
    metric = str(metric)
    if metric not in available:
        return {"error": f"unknown metric {metric!r}; available: {available}"}
    epochs = [int(row.get("epoch", i + 1)) for i, row in enumerate(history)]
    values = [float(row.get(metric, 0.0) or 0.0) for row in history]

    window = max(1, int(smooth))
    if window > 1:
        smoothed: list[float] = []
        for i in range(len(values)):
            lo = max(0, i - window + 1)
            smoothed.append(statistics.fmean(values[lo : i + 1]))
        plotted = smoothed
    else:
        plotted = list(values)

    lower_is_better = "loss" in metric.lower()
    pick = min if lower_is_better else max
    # Best epoch is defined on the raw series; smoothing only affects the line.
    best_index = pick(range(len(values)), key=lambda i: values[i])

    gap = None
    try:
        train_vals = [float(row.get("train_loss", 0.0) or 0.0) for row in history]
        val_vals = [float(row.get("val_loss", 0.0) or 0.0) for row in history]
        if train_vals and val_vals:
            gap = round(val_vals[best_index] - train_vals[best_index], 6)
    except (TypeError, ValueError):
        gap = None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    safe_metric = re.sub(r"[^A-Za-z0-9_.-]+", "_", metric)
    path = plots_dir / f"{safe_metric}.png"
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    ax.plot(epochs, values, color="#9aa4b2", linewidth=1.2, alpha=0.6, label=f"{metric} (raw)")
    if window > 1:
        ax.plot(epochs, plotted, color="#2563eb", linewidth=2.0, label=f"{metric} (smoothed w={window})")
    else:
        ax.plot(epochs, plotted, color="#2563eb", linewidth=2.0, label=metric)
    ax.scatter(
        [epochs[best_index]],
        [plotted[best_index]],
        color="#dc2626",
        zorder=5,
        label=f"best epoch {epochs[best_index]}",
    )
    ax.set_xlabel("epoch")
    ax.set_ylabel(metric)
    ax.set_title(f"CircuitNet training: {metric}")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    return _jsonable(
        {
            "metric": metric,
            "path": str(path.resolve()),
            "best_epoch": epochs[best_index],
            "best_value": round(plotted[best_index], 6),
            "min": round(min(values), 6),
            "max": round(max(values), 6),
            "final": round(values[-1], 6),
            "overfit_gap": gap,
            "epochs": len(values),
            "smooth": window,
        }
    )


def _find_image(coco: dict[str, Any], image_id: int) -> dict[str, Any] | None:
    for image in coco.get("images", []):
        if int(image.get("id", -1)) == int(image_id):
            return image
    return None


def render_annotations(image_id: int = 1, split: str = "train") -> dict[str, Any]:
    """Decode the RLE mask, draw mask + box + score, and save a PNG."""
    split = str(split).lower()
    if split == "validation":
        split = "val"
    if split not in ("train", "val", "all"):
        return {"error": f"unknown split {split!r}; use train, val or all"}
    data_dir, _, out_dir = _paths()
    coco = _coco_or_raise(split)
    image = _find_image(coco, int(image_id))
    resolved_split = split
    if image is None and split != "all":
        # The caller guessed a split. Search the full corpus and report where
        # the image actually lives instead of silently claiming the guess.
        coco = _coco_or_raise("all")
        image = _find_image(coco, int(image_id))
        if image is not None:
            resolved_split = str(image.get("split") or "all")
    if image is None:
        return {"error": f"image_id {image_id} is not in the {split} split"}

    file_name = str(image.get("file_name", f"{image_id}.jpg"))
    candidates = [
        data_dir / "raw" / "images" / file_name,
        data_dir / "raw" / file_name,
        data_dir / "raw" / "images" / Path(file_name).name,
    ]
    image_path = next((p for p in candidates if p.exists()), None)
    if image_path is None:
        return {"error": f"image file not found for image_id {image_id}; looked in {[str(p) for p in candidates]}"}

    from PIL import Image, ImageDraw
    import numpy as np
    from pycocotools import mask as mask_utils

    with Image.open(image_path) as opened:
        base = opened.convert("RGB")
    width, height = base.size
    canvas = base.copy()

    anns = [a for a in coco.get("annotations", []) if int(a.get("image_id", -1)) == int(image_id)]
    mask_union = np.zeros((height, width), dtype=np.uint8)
    overlay = np.array(canvas, dtype=np.float32)
    tint = np.array([255, 64, 64], dtype=np.float32)
    for ann in anns:
        segmentation = ann.get("segmentation")
        if isinstance(segmentation, dict) and "counts" in segmentation and "size" in segmentation:
            counts = segmentation["counts"]
            if isinstance(counts, str):
                counts = counts.encode("ascii")
            decoded = mask_utils.decode({"size": list(segmentation["size"]), "counts": counts})
            if decoded.ndim == 3:
                decoded = decoded[:, :, 0]
            if decoded.shape[:2] == (height, width):
                mask_union = np.maximum(mask_union, (decoded > 0).astype(np.uint8))
    if mask_union.any():
        mask_bool = mask_union.astype(bool)
        overlay[mask_bool] = overlay[mask_bool] * 0.55 + tint * 0.45
    canvas = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)

    box_rows: list[dict[str, Any]] = []
    line_width = max(2, int(round(min(width, height) / 300)))
    for ann in anns:
        x, y, w, h = (float(v) for v in ann["bbox"][:4])
        score = ann.get("score")
        draw.rectangle([x, y, x + w, y + h], outline=(255, 210, 0), width=line_width)
        label = f"circuit_board {float(score):.2f}" if score is not None else "circuit_board"
        try:
            bbox = draw.textbbox((x + 4, y + 4), label)
            draw.rectangle(bbox, fill=(0, 0, 0))
        except Exception:
            pass
        draw.text((x + 4, y + 4), label, fill=(255, 255, 255))
        box_rows.append(
            {
                "annotation_id": int(ann.get("id", -1)),
                "bbox": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)],
                "score": None if score is None else round(float(score), 4),
            }
        )

    renders_dir = out_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    out_path = renders_dir / f"image_{int(image_id)}.png"
    canvas.save(out_path)

    return _jsonable(
        {
            "image_id": int(image_id),
            "split": resolved_split,
            "path": str(out_path.resolve()),
            "width": width,
            "height": height,
            "boxes": box_rows,
            "num_boxes": len(box_rows),
            "mask_pixels": int(mask_union.sum()),
        }
    )


EVAL_QUESTIONS: list[dict[str, Any]] = [
    {
        "question": "How many images and annotations are in the dataset?",
        "expect": ["dataset_summary"],
    },
    {
        "question": "How many images are in the training split and the validation split?",
        "expect": ["split_stats", "dataset_summary"],
    },
    {
        "question": "What is the class distribution and box area for circuit_board?",
        "expect": ["per_class_stats"],
    },
    {
        "question": "What licence are the Wikimedia images under and where is attribution recorded?",
        "expect": ["licence", "licenses", "scrape_manifest"],
    },
    {
        "question": "What annotator, prompt and score threshold produced the COCO labels?",
        "expect": ["dataset_summary"],
    },
    {
        "question": "What batch size, learning rate and weight decay were used for training?",
        "expect": ["training_config"],
    },
    {
        "question": "How did training and validation loss change across epochs?",
        "expect": ["training_history"],
    },
    {
        "question": "Which epoch was the best and what was the best validation loss?",
        "expect": ["best_epoch", "final_metrics"],
    },
    {
        "question": "Is the model overfitting? What is the train-validation gap?",
        "expect": ["best_epoch", "overfitting"],
    },
    {
        "question": "What are the final mAP@0.5, precision, recall and F1 scores?",
        "expect": ["final_metrics"],
    },
    {
        "question": "Are there duplicate or overlapping boxes, tiny boxes or extreme aspect ratios?",
        "expect": ["annotation_quality"],
    },
    {
        "question": "What is the resolution and box count of image 1?",
        "expect": ["image_1", "image"],
    },
]


def retrieval_eval(k: int = 5) -> dict[str, Any]:
    """Evaluate retrieval against the packaged labelled question set."""
    k = max(1, int(k))
    per_question: list[dict[str, Any]] = []
    reciprocal_ranks: list[float] = []
    hits = 0
    for item in EVAL_QUESTIONS:
        question = str(item["question"])
        expected = [str(e).lower() for e in item["expect"]]
        results = retrieve(question, k=k)
        rank: int | None = None
        for position, result in enumerate(results, start=1):
            haystack = " ".join(
                str(result.get(key, "")) for key in ("source", "doc_id", "section")
            ).lower()
            if any(token in haystack for token in expected):
                rank = position
                break
        if rank is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
        per_question.append(
            {
                "question": question,
                "expected": expected,
                "rank": rank,
                "top_source": results[0]["source"] if results else None,
                "top_score": results[0]["score"] if results else None,
            }
        )
    total = len(EVAL_QUESTIONS)
    return _jsonable(
        {
            "k": k,
            "n": total,
            "hit_at_k": round(hits / total, 4) if total else 0.0,
            "mrr": round(statistics.fmean(reciprocal_ranks), 4) if reciprocal_ranks else 0.0,
            "per_question": per_question,
        }
    )


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_coco_stats",
            "description": "Live counts and box-area statistics from a COCO split (train, val or all).",
            "parameters": {
                "type": "object",
                "properties": {
                    "split": {"type": "string", "enum": ["train", "val", "all"], "description": "COCO split."},
                    "group_by": {
                        "type": "string",
                        "enum": ["class", "split", "image"],
                        "description": "Grouping for the result.",
                    },
                    "top_k": {"type": "integer", "description": "Rows for group_by=image (default 10)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_annotation_quality",
            "description": "Live audit for overlapping/duplicate boxes, tiny boxes and extreme aspect ratios.",
            "parameters": {
                "type": "object",
                "properties": {
                    "split": {"type": "string", "enum": ["train", "val", "all"], "description": "COCO split."},
                    "iou_threshold": {"type": "number", "description": "Overlap threshold (default 0.7)."},
                    "min_area": {"type": "number", "description": "Tiny-box area threshold in px^2 (default 64)."},
                    "max_aspect": {"type": "number", "description": "Extreme aspect threshold (default 6.0)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "plot_training_curve",
            "description": (
                "Plot one history.csv metric with matplotlib and return best epoch, "
                "min/max and overfit gap."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {
                        "type": "string",
                        "description": "val_loss, train_loss, mAP@0.5, precision, recall, f1 or lr.",
                    },
                    "smooth": {"type": "integer", "description": "Moving-average window (default 1)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_annotations",
            "description": "Draw the RLE mask, box and score for one image and save audit/renders/image_<id>.png.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image_id": {"type": "integer", "description": "COCO image id."},
                    "split": {"type": "string", "enum": ["train", "val", "all"], "description": "COCO split."},
                },
                "required": ["image_id"],
            },
        },
    },
]

# ``retrieval_eval`` stays available on the CLI (``llm_auditor.py eval``) and to
# ``ask``'s deterministic router, but it is deliberately *not* offered to the
# chat model: it measures the retriever rather than the corpus, and in practice
# the model preferred it over tools that answer the question.

_TOOL_IMPL = {
    "query_coco_stats": query_coco_stats,
    "check_annotation_quality": check_annotation_quality,
    "plot_training_curve": plot_training_curve,
    "render_annotations": render_annotations,
    "retrieval_eval": retrieval_eval,
}


def call_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a named tool with JSON-serialisable arguments and result."""
    if name not in _TOOL_IMPL:
        return {"error": f"unknown tool {name!r}; available: {sorted(_TOOL_IMPL)}"}
    args = dict(args or {})
    # Small models sometimes invent parameters (``split`` on a tool that has
    # none). Drop anything the callable does not accept instead of failing the
    # whole turn, and record what was ignored.
    import inspect

    signature = inspect.signature(_TOOL_IMPL[name])
    accepts_var_kw = any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    ignored = []
    if not accepts_var_kw:
        for key in list(args):
            if key not in signature.parameters:
                ignored.append(key)
                del args[key]
    try:
        result = _TOOL_IMPL[name](**args)
    except TypeError as exc:
        return {"error": f"bad arguments for {name}: {exc}"}
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # never let a tool crash the agent loop
        return {"error": f"{type(exc).__name__}: {exc}"}
    if ignored and isinstance(result, dict) and "error" not in result:
        result = dict(result)
        result["ignored_arguments"] = ignored
    return _jsonable(result)


# --------------------------------------------------------------------------- #
# LLM
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You are the Augle dataset auditor. Answer ONLY from the RETRIEVED CONTEXT and TOOL RESULTS "
    "provided to you. Never invent numbers, metrics, filenames or facts. Cite evidence inline as "
    "[source] or [source#doc_id]. If the retrieved context and tool results do not support an answer, "
    'reply exactly: "Not in the dataset."\n\n'
    "Tool routing - follow it, do not improvise:\n"
    "- image/box/annotation counts, area, area fraction, licences, resolution -> query_coco_stats\n"
    "- duplicates, overlaps, tiny boxes, extreme aspect, fragmented masks, class balance -> check_annotation_quality\n"
    "- loss, mAP, precision, recall, f1, overfitting gap, best epoch, loss/mAP curve -> plot_training_curve\n"
    "- 'image N', render, boxes on a specific image -> render_annotations with image_id=N\n\n"
    "When a quality tool reports overlaps, state the IoU threshold and the maximum pair IoU; never "
    "describe boxes as overlapping when none exceed the threshold. "
    "Call exactly ONE tool that the question needs, then answer from its result. Never call the same "
    "tool twice. If a tool returns an error, do not retry it; answer from the context or reply "
    'exactly: "Not in the dataset."'
)


def _ollama_ready(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(OLLAMA_BASE_URL.rstrip("/") + "/api/tags", timeout=timeout) as resp:
            if resp.status != 200:
                return False
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False
    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list) or not models:
        return True
    names = {str(model.get("name", "")) for model in models if isinstance(model, dict)}
    if OLLAMA_CHAT_MODEL in names:
        return True
    base = OLLAMA_CHAT_MODEL.split(":")[0]
    return any(name.split(":")[0] == base for name in names)


def get_llm() -> Any:
    """Return a local OpenAI-compatible client, or None when Ollama is unreachable."""
    if "llm_client" in _STATE:
        return _STATE["llm_client"]
    if not _ollama_ready():
        return None
    try:
        from openai import OpenAI

        client = OpenAI(base_url=OLLAMA_BASE_URL.rstrip("/") + "/v1", api_key="ollama")
        _STATE["llm_client"] = client
        return client
    except Exception:
        return None


def _format_context(retrieved: Sequence[dict[str, Any]], limit: int = 1400) -> str:
    lines: list[str] = []
    for i, result in enumerate(retrieved, start=1):
        text = str(result.get("text", ""))
        if len(text) > limit:
            text = text[:limit].rstrip() + " ..."
        lines.append(
            f"[{result['source']}#{result['doc_id']}] "
            f"(section={result['section']}, score={result['score']:.4f})\n{text}"
        )
    return "\n\n".join(lines) if lines else "(no retrieved context)"


def _user_message(question: str, retrieved: Sequence[dict[str, Any]], history: Sequence[tuple[str, str]] | None) -> str:
    parts: list[str] = []
    if history:
        trimmed = []
        for q, a in list(history)[-3:]:
            trimmed.append(f"Q: {q}\nA: {a[:600]}")
        parts.append("Conversation so far:\n" + "\n\n".join(trimmed))
    parts.append("RETRIEVED CONTEXT:\n" + _format_context(retrieved))
    parts.append("QUESTION:\n" + question)
    parts.append("Answer from the context above. Call a tool only if you need live numbers or a plot/render.")
    return "\n\n".join(parts)


def _chat_completion(client: Any, messages: list[dict[str, Any]], tools: bool = True) -> Any:
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            kwargs: dict[str, Any] = {
                "model": OLLAMA_CHAT_MODEL,
                "messages": messages,
                "temperature": LLM_TEMPERATURE,
                "seed": 0,
                "timeout": LLM_TIMEOUT,
            }
            if tools:
                kwargs["tools"] = TOOLS
                kwargs["tool_choice"] = "auto"
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # retry once on timeout/transient errors
            last_error = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"LLM call failed after retry: {last_error}")


def _tool_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    try:
        parsed = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        return None, f"malformed JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, f"tool arguments must be a JSON object, got {type(parsed).__name__}"
    return parsed, None


def _text_tool_calls(content: str) -> list[tuple[str, Any]]:
    """Recover a tool call that a small model wrote as JSON text.

    qwen2.5:3b occasionally emits `[{"name": ..., "arguments": {...}}]` in the
    assistant content instead of the native `tool_calls` field.  Treating that
    as a real call keeps the round-trip honest and avoids leaking JSON into the
    final answer.
    """
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    if not text or text[0] not in "[{":
        return []
    try:
        payload, _end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        return []
    items = payload if isinstance(payload, list) else [payload]
    calls: list[tuple[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = item.get("name") or function.get("name")
        arguments = item.get("arguments", function.get("arguments", {}))
        if name in _TOOL_IMPL:
            calls.append((str(name), arguments))
    return calls


def _tool_summary(name: str, result: dict[str, Any]) -> str:
    if "error" in result:
        return f"error: {result['error']}"
    if name == "query_coco_stats":
        totals = result.get("totals", {})
        return (
            f"{totals.get('images')} images, {totals.get('annotations')} annotations, "
            f"boxes/image mean {_fmt(totals.get('boxes_per_image', {}).get('mean'), 2)}"
        )
    if name == "check_annotation_quality":
        counts = result.get("counts", {})
        return (
            f"{counts.get('overlapping_pairs')} pairs at or above IoU {result.get('iou_threshold')} "
            f"(max pair IoU {result.get('max_pair_iou')}), {counts.get('tiny_boxes')} tiny boxes, "
            f"{counts.get('extreme_aspect_boxes')} extreme-aspect boxes"
        )
    if name == "plot_training_curve":
        return (
            f"best epoch {result.get('best_epoch')}, {result.get('metric')} "
            f"min={result.get('min')} max={result.get('max')}, overfit gap={result.get('overfit_gap')}, "
            f"plot={result.get('path')}"
        )
    if name == "render_annotations":
        return (
            f"image {result.get('image_id')} (split {result.get('split')}, "
            f"{result.get('width')}x{result.get('height')}), {result.get('num_boxes')} boxes, "
            f"rendered to {result.get('path')}"
        )
    if name == "retrieval_eval":
        return f"hit@{result.get('k')}={result.get('hit_at_k')}, MRR={result.get('mrr')}"
    return json.dumps(result, default=str)[:300]


def _synthesise(
    question: str,
    retrieved: Sequence[dict[str, Any]],
    tool_log: Sequence[dict[str, Any]],
    reason: str,
) -> str:
    parts = [
        f"Fallback answer ({reason}). The local LLM loop did not produce a final message, "
        "so this answer is assembled from the retrieved chunks and executed tool results only."
    ]
    if tool_log:
        parts.append("Tool results:")
        for entry in tool_log:
            args_json = json.dumps(entry.get("arguments", {}))
            parts.append(f"- {entry['name']}({args_json}) -> {_tool_summary(entry['name'], entry['result'])}")
    if retrieved:
        parts.append("Retrieved evidence:")
        for result in list(retrieved)[:3]:
            snippet = str(result["text"]).strip().replace("\n", " ")
            parts.append(f"- [{result['source']}#{result['doc_id']}] {snippet[:420]}")
    if not tool_log and not retrieved:
        parts.append("Not in the dataset.")
    parts.append(f"Question was: {question}")
    return "\n".join(parts)


def _ask_llm(
    question: str,
    retrieved: Sequence[dict[str, Any]],
    max_tool_rounds: int,
    verbose: bool,
    history: Sequence[tuple[str, str]] | None,
) -> tuple[str, list[dict[str, Any]]] | None:
    client = get_llm()
    if client is None:
        return None

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_message(question, retrieved, history)},
    ]
    tool_log: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    max_rounds = max(1, int(max_tool_rounds))

    for round_index in range(max_rounds):
        try:
            response = _chat_completion(client, messages, tools=True)
        except Exception as exc:
            if verbose:
                print(f"[llm] round {round_index + 1} failed: {exc}")
            return _synthesise(question, retrieved, tool_log, "LLM error"), tool_log

        message = response.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        content = (message.content or "").strip()

        pending: list[dict[str, Any]] = []
        if tool_calls:
            assistant_calls = []
            for call_index, call in enumerate(tool_calls):
                call_id = call.id or f"call_{round_index}_{call_index}"
                assistant_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                )
                pending.append(
                    {
                        "id": call_id,
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    }
                )
            messages.append({"role": "assistant", "content": content, "tool_calls": assistant_calls})
        else:
            text_calls = _text_tool_calls(content) if content else []
            if text_calls:
                assistant_calls = []
                for call_index, (name, arguments) in enumerate(text_calls):
                    call_id = f"textcall_{round_index}_{call_index}"
                    raw_arguments = (
                        arguments
                        if isinstance(arguments, str)
                        else json.dumps(arguments, ensure_ascii=False)
                    )
                    assistant_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": raw_arguments},
                        }
                    )
                    pending.append({"id": call_id, "name": name, "arguments": raw_arguments})
                messages.append({"role": "assistant", "content": "", "tool_calls": assistant_calls})
            elif content:
                return content, tool_log
            else:
                # Empty assistant message: nudge once, then stop.
                if round_index < max_rounds - 1:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Please give the final answer now using only the retrieved "
                                "context and tool results."
                            ),
                        }
                    )
                    continue
                break

        for item in pending:
            name = str(item["name"])
            raw_arguments = item["arguments"]
            args, error = _tool_arguments(raw_arguments)
            if error is not None:
                result: dict[str, Any] = {"error": error}
                arguments_for_log: Any = raw_arguments
            elif name not in _TOOL_IMPL:
                result = {"error": f"unknown tool {name!r}; available: {sorted(_TOOL_IMPL)}"}
                arguments_for_log = args
            else:
                arguments_for_log = args
                signature = name + ":" + json.dumps(args, sort_keys=True, default=str)
                if signature in seen:
                    result = dict(seen[signature])
                    result["_note"] = "duplicate call skipped; returning the previous result"
                else:
                    result = call_tool(name, args)
                    seen[signature] = result
            if verbose:
                print(f"[tool] {name}({json.dumps(arguments_for_log, default=str)}) -> {_tool_summary(name, result)}")
            tool_log.append({"name": name, "arguments": _jsonable(arguments_for_log), "result": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["id"],
                    "content": json.dumps(result, default=str)[:8000],
                }
            )
        continue

    # Tool rounds are exhausted (or the model went blank).  Force one final
    # completion with tools disabled so the model must answer from what it
    # already has, instead of leaving the user with a fallback transcript.
    messages.append(
        {
            "role": "user",
            "content": (
                "Using the tool results and retrieved context above, write the final answer "
                "now as a complete sentence that states every value the tool returned "
                "(counts, resolution, box count, best epoch, loss, gap, path). Do not end "
                "with a colon. If the context does not answer the question, reply exactly: "
                "Not in the dataset."
            ),
        }
    )
    try:
        response = _chat_completion(client, messages, tools=False)
        content = (response.choices[0].message.content or "").strip()
        if content:
            return content, tool_log
    except Exception as exc:
        if verbose:
            print(f"[llm] final answer failed: {exc}")
    return _synthesise(question, retrieved, tool_log, "max tool rounds reached"), tool_log


# --------------------------------------------------------------------------- #
# Offline deterministic router
# --------------------------------------------------------------------------- #


def _pick_metric(question: str) -> str:
    lowered = question.lower()
    if "train loss" in lowered or "training loss" in lowered:
        return "train_loss"
    if "val loss" in lowered or "validation loss" in lowered or "loss" in lowered:
        return "val_loss"
    if "best epoch" in lowered:
        return "val_loss"
    if "map" in lowered or "ap@" in lowered:
        return "mAP@0.5"
    if "precision" in lowered:
        return "precision"
    if "recall" in lowered:
        return "recall"
    if "f1" in lowered:
        return "f1"
    if "learning rate" in lowered or re.search(r"\blr\b", lowered):
        return "lr"
    return "val_loss"


def _image_id_from(question: str) -> int | None:
    match = re.search(r"(?:image|img|id)\s*#?\s*(\d+)", question, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d{1,6})\b", question)
    return int(match.group(1)) if match else None


def _route_offline(question: str) -> list[tuple[str, dict[str, Any]]]:
    lowered = question.lower()
    split = _split_from_text(question)
    if "split" in lowered and re.search(r"\btrain", lowered) and re.search(r"\bval", lowered):
        split = "all"
    selected: list[tuple[str, dict[str, Any]]] = []

    quality_words = ("quality", "duplicate", "overlap", "tiny", "aspect", "bad box", "annotation issue")
    plot_words = ("loss", "curve", "overfit", "gap", "trend", "across epochs", "over epochs")
    render_words = ("render", "draw", "visuali", "show me", "mask")
    size_words = ("resolution", "box count", "dimensions", "image size")
    eval_words = ("retrieval", "hit@", "mrr", "evaluate retrieval")
    image_id = _image_id_from(question)

    if any(word in lowered for word in quality_words):
        selected.append(("check_annotation_quality", {"split": split}))
    if any(word in lowered for word in plot_words):
        selected.append(("plot_training_curve", {"metric": _pick_metric(question)}))
    if any(word in lowered for word in render_words) or (
        image_id is not None and any(word in lowered for word in size_words)
    ):
        if image_id is not None:
            explicit_split = re.search(r"\b(train|training|val|validation)\b", lowered)
            image_split = split if explicit_split else "all"
            selected.append(("render_annotations", {"image_id": image_id, "split": image_split}))
    if any(word in lowered for word in eval_words):
        selected.append(("retrieval_eval", {"k": 5}))

    stats_words = (
        "how many", "count", "number of", "stat", "split", "class distribution",
        "resolution", "licence", "license", "dataset", "corpus",
    )
    selected_names = {name for name, _ in selected}
    licence_question = any(word in lowered for word in ("licence", "license", "attribution"))
    if any(word in lowered for word in stats_words) and not selected_names and not licence_question:
        group_by = "split" if split == "all" and "split" in lowered else "class"
        selected.append(("query_coco_stats", {"split": split, "group_by": group_by}))

    unique: list[tuple[str, dict[str, Any]]] = []
    signatures: set[str] = set()
    for name, args in selected:
        signature = name + json.dumps(args, sort_keys=True)
        if signature not in signatures:
            signatures.add(signature)
            unique.append((name, args))
    return unique[:2]


def _grounded_facts(question: str, retrieved: Sequence[dict[str, Any]]) -> list[str]:
    """Extract exact figures from retrieved chunks; never generates new numbers."""
    lowered = question.lower()
    by_source: dict[str, list[str]] = {}
    by_doc: dict[str, str] = {}
    for item in retrieved:
        by_source.setdefault(str(item.get("source", "")), []).append(str(item.get("text", "")))
        by_doc[str(item.get("doc_id", ""))] = str(item.get("text", ""))

    def first_text(*sources: str) -> str:
        for source in sources:
            if source in by_source and by_source[source]:
                return by_source[source][0]
        return ""

    def grab(text: str, pattern: str) -> str | None:
        match = re.search(pattern, text, re.IGNORECASE)
        return match.group(1).strip() if match else None

    facts: list[str] = []
    config_text = first_text("training_config")
    if not config_text:
        # The config chunk can lose the ranking to epoch rows; if the question
        # asks about hyperparameters, read it straight from the index.
        if re.search(r"batch|learning rate|\blr\b|weight decay|optimizer|epochs", lowered):
            try:
                for chunk in _load_assets(_paths()[2])["chunks"]:
                    if chunk.get("doc_id") == "training_config":
                        config_text = str(chunk.get("text", ""))
                        break
            except Exception:
                config_text = ""
    if "batch size" in lowered:
        value = grab(config_text, r"batch_size[:\s=]+([0-9]+)")
        if value:
            facts.append(f"batch size {value}")
    if "learning rate" in lowered or re.search(r"\blr\b", lowered):
        value = grab(config_text, r"(?:^|\n)\s*[-*]?\s*lr[:\s=]+([0-9.eE+-]+)")
        if value:
            facts.append(f"learning rate {value}")
    if "weight decay" in lowered:
        value = grab(config_text, r"weight_decay[:\s=]+([0-9.eE+-]+)")
        if value:
            facts.append(f"weight decay {value}")
    if "best epoch" in lowered or ("best" in lowered and "epoch" in lowered):
        value = grab(first_text("best_epoch", "final_metrics"), r"best epoch(?: is|:)\s*([0-9]+)")
        if value:
            facts.append(f"best epoch {value}")
    if "overfit" in lowered:
        narrative = first_text("best_epoch", "final_metrics")
        value = grab(narrative, r"(suggests mild overfitting|no strong evidence of overfitting)")
        if value:
            facts.append(f"overfitting assessment: {value}")
    if "final" in lowered or "map" in lowered:
        final_text = first_text("final_metrics")
        for pattern, label in (
            (r"mAP@0\.5[:\s=]+([0-9.]+)", "final mAP@0.5"),
            (r"precision[:\s=]+([0-9.]+)", "final precision"),
            (r"recall[:\s=]+([0-9.]+)", "final recall"),
            (r"F1[:\s=]+([0-9.]+)", "final F1"),
        ):
            value = grab(final_text, pattern)
            if value:
                facts.append(f"{label} {value}")
    image_match = re.search(r"(?:image|img)\s*#?\s*(\d+)", lowered)
    image_text = ""
    if image_match:
        image_text = by_doc.get(f"image_{int(image_match.group(1))}", "")
    if not image_text:
        image_text = next((text for doc, text in by_doc.items() if doc.startswith("image_")), "")
    if "resolution" in lowered or "image size" in lowered or "dimensions" in lowered:
        value = grab(image_text, r"Resolution:\s*([0-9]+\s*x\s*[0-9]+)")
        if value:
            facts.append(f"resolution {value} px")
    if "box count" in lowered or "how many boxes" in lowered:
        value = grab(image_text, r"Box count:\s*([0-9]+)")
        if value:
            facts.append(f"box count {value}")
    if "licence" in lowered or "license" in lowered:
        names: list[str] = []
        counts: list[str] = []
        for text in by_source.get("licences", []) + by_source.get("scrape_manifest", []):
            for match in re.findall(r"# Licence:\s*([^\n]+)", text):
                name = match.strip()
                if name and name not in names:
                    names.append(name)
            for match in re.finditer(r"(\d+) images use the ([^\n]+?) licence", text):
                counts.append(f"{match.group(1)} under {match.group(2).strip()}")
        if names:
            facts.append("licences " + ", ".join(names))
        if counts:
            facts.append("licence counts " + "; ".join(counts))
    seen: list[str] = []
    for fact in facts:
        if fact not in seen:
            seen.append(fact)
    return seen


_DOMAIN_TERMS = (
    "image", "dataset", "corpus", "coco", "annotation", "box", "boxes", "mask",
    "split", "train", "training", "val", "validation", "epoch", "loss", "map",
    "ap@", "precision", "recall", "f1", "learning rate", "licence", "license",
    "resolution", "tiny", "overlap", "aspect", "duplicate", "render", "plot",
    "retrieval", "class", "board", "circuit", "sam", "dino", "label", "score",
    "parameter", "checkpoint", "augment", "quality",
)

_OFF_DOMAIN_TERMS = (
    "dog", "cat", "bird", "person", "people", "car", "food", "weather",
    "celebrity", "movie", "stock price", "football", "recipe",
)


def _out_of_scope_answer(question: str) -> str | None:
    """Return a refusal for questions this corpus cannot answer, else None.

    Without this the deterministic router happily answers any question with the
    nearest chunk, which is how "mAP on the test split" used to be answered with
    train-split statistics.
    """
    lowered = question.lower()
    if re.search(r"\btest\b", lowered) and re.search(r"\b(split|set)\b", lowered):
        return (
            "There is no test split in this pipeline: the COCO corpus is divided "
            "into train and val only, and both are described in the dataset docs."
        )
    has_off_domain = any(
        re.search(rf"\b{re.escape(term)}", lowered) for term in _OFF_DOMAIN_TERMS
    )
    if has_off_domain:
        return "Not in the dataset."
    if not any(term in lowered for term in _DOMAIN_TERMS):
        return "Not in the dataset."
    return None


def _offline_answer(
    question: str,
    retrieved: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    refusal = _out_of_scope_answer(question)
    if refusal is not None:
        return {
            "answer": refusal,
            "tool_calls": [],
            "retrieved": list(retrieved),
            "mode": "offline-fallback",
            "mode_type": "offline",
            "question": question,
        }
    tool_log: list[dict[str, Any]] = []
    for name, args in _route_offline(question):
        result = call_tool(name, args)
        tool_log.append({"name": name, "arguments": args, "result": result})

    parts: list[str] = [
        "Offline fallback: no local LLM was available, so this deterministic router used the "
        "vector index and live tools directly. Every number below comes from those results."
    ]

    facts = _grounded_facts(question, retrieved)
    if facts:
        label = "Additional grounded facts:" if tool_log else "Answer:"
        parts.append(label + " " + "; ".join(facts) + ".")

    # A short, template-based answer for the most common tool intents.
    for entry in tool_log:
        name, result = entry["name"], entry["result"]
        if "error" in result:
            continue
        if name == "query_coco_stats":
            totals = result.get("totals", {})
            split = result.get("split")
            if result.get("group_by") == "split" and result.get("groups"):
                split_bits = ", ".join(
                    f"{group.get('split')}={group.get('images')} images/{group.get('annotations')} annotations"
                    for group in result["groups"]
                )
                parts.append(f"Answer: split counts are {split_bits}.")
            else:
                label = "dataset" if split == "all" else f"{split} split"
                parts.append(
                    f"Answer: the {label} has {totals.get('images')} images and "
                    f"{totals.get('annotations')} annotations; boxes per image mean "
                    f"{_fmt(totals.get('boxes_per_image', {}).get('mean'), 2)}."
                )
        elif name == "check_annotation_quality":
            counts = result.get("counts", {})
            parts.append(
                f"Answer: at IoU >= {result.get('iou_threshold')} there are "
                f"{counts.get('overlapping_pairs')} overlapping pairs, "
                f"{counts.get('duplicate_boxes')} exact duplicates, "
                f"{counts.get('tiny_boxes')} boxes below {result.get('min_area')} px^2, and "
                f"{counts.get('extreme_aspect_boxes')} boxes with aspect ratio above "
                f"{result.get('max_aspect')}."
            )
        elif name == "plot_training_curve":
            parts.append(
                f"Answer: the best epoch for {result.get('metric')} is {result.get('best_epoch')} "
                f"(value {result.get('best_value')}); min={result.get('min')}, max={result.get('max')}, "
                f"final={result.get('final')}, train/validation gap={result.get('overfit_gap')}. "
                f"Plot saved to {result.get('path')}."
            )
        elif name == "render_annotations":
            parts.append(
                f"Answer: image {result.get('image_id')} is {result.get('width')} x "
                f"{result.get('height')} px with {result.get('num_boxes')} boxes; "
                f"rendered to {result.get('path')}."
            )
        elif name == "retrieval_eval":
            parts.append(
                f"Answer: retrieval hit@{result.get('k')} is {result.get('hit_at_k')} "
                f"and MRR is {result.get('mrr')} over {result.get('n')} labelled questions."
            )

    if tool_log:
        parts.append("Tool evidence:")
        for entry in tool_log:
            parts.append(
                f"- {entry['name']}({json.dumps(entry.get('arguments', {}))}) -> "
                f"{_tool_summary(entry['name'], entry['result'])}"
            )

    if retrieved:
        parts.append("Retrieved evidence:")
        for result in list(retrieved)[:3]:
            snippet = str(result.get("text", "")).strip().replace("\n", " ")
            parts.append(f"- [{result['source']}#{result['doc_id']}] {snippet[:450]}")
    else:
        parts.append("Not in the dataset.")

    answer = "\n".join(parts)
    return {
        "answer": answer,
        "tool_calls": tool_log,
        "retrieved": list(retrieved),
        "mode": "offline-fallback",
        "mode_type": "offline",
    }


# --------------------------------------------------------------------------- #
# Public ask()
# --------------------------------------------------------------------------- #


def ask(
    question: str,
    k: int = 6,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    verbose: bool = False,
    history: Sequence[tuple[str, str]] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Answer a question with retrieval, optional tool calls and a local LLM."""
    question = str(question).strip()
    if not question:
        raise ValueError("question must not be empty")
    retrieved = retrieve(question, k=int(k))
    if verbose:
        print(f"[retrieve] {len(retrieved)} chunks")
        for result in retrieved:
            print(
                f"  {result['score']:.4f}  {result['source']}  "
                f"({result['doc_id']}, {result['section']})"
            )

    if offline:
        result = _offline_answer(question, retrieved)
        if verbose:
            for entry in result["tool_calls"]:
                print(
                    f"[tool] {entry['name']}({json.dumps(entry['arguments'])}) "
                    f"-> {_tool_summary(entry['name'], entry['result'])}"
                )
        return result

    llm_result = _ask_llm(question, retrieved, max_tool_rounds, verbose, history)
    if llm_result is None:
        result = _offline_answer(question, retrieved)
        if verbose:
            for entry in result["tool_calls"]:
                print(
                    f"[tool] {entry['name']}({json.dumps(entry['arguments'])}) "
                    f"-> {_tool_summary(entry['name'], entry['result'])}"
                )
        return result

    answer, tool_log = llm_result
    return {
        "answer": answer,
        "tool_calls": tool_log,
        "retrieved": retrieved,
        "mode": "llm",
        "mode_type": "llm",
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _print_result(result: dict[str, Any], verbose: bool = False) -> None:
    print(result["answer"])
    if verbose and result.get("tool_calls"):
        print("\nTool calls:")
        for entry in result["tool_calls"]:
            print(
                f"  - {entry['name']}({json.dumps(entry.get('arguments', {}))}) "
                f"-> {_tool_summary(entry['name'], entry['result'])}"
            )
    print("\nRetrieved sources:")
    for item in result.get("retrieved", []):
        print(
            f"  [{item['source']} | {item['section']}] "
            f"score={item['score']:.4f} doc_id={item['doc_id']}"
        )
    if str(result.get("mode", "")).startswith("offline"):
        print("\n[mode: offline-fallback] deterministic router; no LLM was used. "
              "Start Ollama with qwen2.5:3b-instruct for LLM answers.")
    else:
        print(f"\n[mode: {result.get('mode')}]")


def _cmd_build(args: argparse.Namespace) -> int:
    summary = build_index(
        data_dir=args.data_dir,
        runs_dir=args.runs_dir,
        out_dir=args.out_dir,
        embed_backend=args.embed_backend,
        rebuild=args.rebuild,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_ask(args: argparse.Namespace) -> int:
    question = " ".join(args.question).strip()
    result = ask(question, k=args.k, max_tool_rounds=args.max_tool_rounds, verbose=args.verbose, offline=args.offline)
    if args.json:
        print(json.dumps(_jsonable(result), indent=2, ensure_ascii=False))
    else:
        _print_result(result, verbose=args.verbose)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    print("Augle auditor chat. Commands: :quit, :sources, :history, :help")
    history: list[tuple[str, str]] = []
    last: dict[str, Any] | None = None
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":quit", ":exit", ":q"):
            break
        if line == ":sources":
            if last is None:
                print("(no answer yet)")
            else:
                for item in last.get("retrieved", []):
                    print(f"[{item['source']} | {item['section']}] score={item['score']:.4f} doc_id={item['doc_id']}")
            continue
        if line == ":history":
            for i, (q, a) in enumerate(history, start=1):
                print(f"{i}. Q: {q}\n   A: {a[:300]}")
            continue
        if line == ":help":
            print(":quit exit | :sources show last retrieved chunks | :history show turn history")
            continue
        try:
            result = ask(line, k=args.k, verbose=args.verbose, history=history)
        except Exception as exc:
            print(f"error: {exc}")
            continue
        _print_result(result, verbose=args.verbose)
        history.append((line, result["answer"]))
        last = result
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    result = retrieval_eval(k=args.k)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\nhit@{result['k']} = {result['hit_at_k']} | MRR = {result['mrr']} | n = {result['n']}")
    return 0


def _cmd_tools(args: argparse.Namespace) -> int:
    print(json.dumps(TOOLS, indent=2, ensure_ascii=False))
    return 0


def _add_common(parser: argparse.ArgumentParser, suppress: bool = False) -> None:
    default = argparse.SUPPRESS if suppress else None
    parser.add_argument("--data-dir", default=default, help="Corpus directory (default: data).")
    parser.add_argument("--runs-dir", default=default, help="Training runs directory (default: runs).")
    parser.add_argument("--out-dir", default=default, help="Audit output directory (default: audit).")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm_auditor.py",
        description="RAG + tool-calling auditor for the Augle circuit-board pipeline.",
    )
    _add_common(parser)
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Ingest, chunk, embed and write the audit index.")
    _add_common(build, suppress=True)
    build.add_argument("--rebuild", action="store_true", help="Force a full rebuild.")
    build.add_argument(
        "--embed-backend",
        default="auto",
        choices=["auto", "st", "sentence-transformers", "ollama"],
        help="Embedding backend (default: auto).",
    )
    build.set_defaults(func=_cmd_build)

    ask_parser = sub.add_parser("ask", help="Ask one question.")
    _add_common(ask_parser, suppress=True)
    ask_parser.add_argument("question", nargs="+", help="Question text.")
    ask_parser.add_argument("--k", type=int, default=6, help="Retrieved chunks (default: 6).")
    ask_parser.add_argument("--json", action="store_true", help="Print the full JSON result.")
    ask_parser.add_argument("--verbose", action="store_true", help="Show retrieval and tool calls.")
    ask_parser.add_argument(
        "--max-tool-rounds", type=int, default=MAX_TOOL_ROUNDS, help="LLM tool rounds (default: 6)."
    )
    ask_parser.add_argument("--offline", action="store_true", help="Force the deterministic offline router.")
    ask_parser.set_defaults(func=_cmd_ask)

    chat = sub.add_parser("chat", help="Interactive REPL with history.")
    _add_common(chat, suppress=True)
    chat.add_argument("--k", type=int, default=6, help="Retrieved chunks (default: 6).")
    chat.add_argument("--verbose", action="store_true", help="Show retrieval and tool calls.")
    chat.set_defaults(func=_cmd_chat)

    eval_parser = sub.add_parser("eval", help="Score retrieval on the labelled question set.")
    _add_common(eval_parser, suppress=True)
    eval_parser.add_argument("--k", type=int, default=5, help="Cutoff k (default: 5).")
    eval_parser.set_defaults(func=_cmd_eval)

    tools_parser = sub.add_parser("tools", help="Print the OpenAI tool schemas.")
    _add_common(tools_parser, suppress=True)
    tools_parser.set_defaults(func=_cmd_tools)

    args = parser.parse_args(argv)
    configure(
        data_dir=getattr(args, "data_dir", None),
        runs_dir=getattr(args, "runs_dir", None),
        out_dir=getattr(args, "out_dir", None),
    )
    try:
        return int(args.func(args))
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
