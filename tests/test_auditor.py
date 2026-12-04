#!/usr/bin/env python3
"""Self-contained checks for llm_auditor.py.

Run directly::

    .venv/bin/python tests/test_auditor.py

or with pytest::

    .venv/bin/pytest -q tests/test_auditor.py

The tests create a small synthetic COCO corpus under /tmp/augle_audit_fixture
(override with AUGLE_FIXTURE) so they never touch the real data/ or runs/ trees.
The live-LLM check is skipped with a clear message when Ollama is unreachable.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import llm_auditor as auditor  # noqa: E402

FIXTURE_ROOT = Path(os.environ.get("AUGLE_FIXTURE", "/tmp/augle_audit_fixture"))


class SkipTest(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Fixture
# --------------------------------------------------------------------------- #


def _rle(mask) -> dict:
    from pycocotools import mask as mask_utils
    import numpy as np

    encoded = mask_utils.encode(np.asfortranarray(mask.astype("uint8")))
    counts = encoded["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    return {"size": [int(v) for v in encoded["size"]], "counts": counts}


def ensure_fixture(root: Path = FIXTURE_ROOT) -> Path:
    """Create a tiny but schema-correct COCO + runs fixture (idempotent)."""
    data = root / "data"
    runs = root / "runs" / "circuitnet"
    ann_dir = data / "annotations"
    images_dir = data / "raw" / "images"
    all_json = ann_dir / "instances_all.json"
    if all_json.exists() and (runs / "metrics.json").exists():
        return root

    root.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    runs.mkdir(parents=True, exist_ok=True)

    from PIL import Image, ImageDraw
    import numpy as np

    width, height = 120, 90
    # A few deliberate quality defects: image 3 has an exact duplicate,
    # image 4 has a tiny box, image 5 has an extreme 20:1 aspect box.
    boxes = {
        1: [(10, 10, 60, 40)],
        2: [(5, 5, 40, 30), (60, 20, 40, 40)],
        3: [(10, 10, 50, 30), (10, 10, 50, 30), (80, 10, 30, 30)],
        4: [(10, 10, 6, 6), (30, 30, 60, 40)],
        5: [(10, 10, 100, 5), (20, 30, 50, 40)],
        6: [(5, 5, 30, 30), (40, 40, 30, 30), (75, 10, 30, 30)],
    }
    palette = [(34, 84, 61), (27, 54, 93), (94, 52, 24), (62, 31, 88), (20, 80, 80), (80, 60, 20)]

    for image_id, rects in boxes.items():
        canvas = Image.new("RGB", (width, height), palette[(image_id - 1) % len(palette)])
        draw = ImageDraw.Draw(canvas)
        for (x, y, w, h) in rects:
            draw.rectangle([x, y, x + w, y + h], fill=(30, 160, 90), outline=(240, 220, 60), width=2)
        canvas.save(images_dir / f"{image_id:06d}.jpg", quality=90)

    categories = [{"id": 1, "name": "circuit_board", "supercategory": "electronics"}]
    licenses = [
        {"id": 1, "name": "CC BY-SA 4.0", "url": "https://creativecommons.org/licenses/by-sa/4.0/"},
        {"id": 2, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"},
    ]
    info = {
        "description": "Fixture for the Augle auditor tests",
        "date_created": "2026-12-02T00:00:00Z",
        "year": 2026,
        "annotator": "IDEA-Research/grounding-dino-tiny + facebook/sam-vit-base",
        "prompt": "circuit board. motherboard. printed circuit board.",
        "score_threshold": 0.30,
    }

    images_all = []
    anns_all = []
    ann_id = 1
    for image_id in sorted(boxes):
        split = "train" if image_id <= 4 else "val"
        images_all.append(
            {
                "id": image_id,
                "file_name": f"{image_id:06d}.jpg",
                "width": width,
                "height": height,
                "license": 1 if image_id % 2 else 2,
                "source_url": f"https://commons.wikimedia.org/wiki/File:Circuit_fixture_{image_id}.jpg",
                "author": f"Fixture Author {image_id}",
                "commons_title": f"File:Circuit_fixture_{image_id}.jpg",
                "split": split,
            }
        )
        for (x, y, w, h) in boxes[image_id]:
            mask = np.zeros((height, width), dtype="uint8")
            mask[y : y + h, x : x + w] = 1
            anns_all.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "area": float(w * h),
                    "iscrowd": 0,
                    "segmentation": _rle(mask),
                    "score": round(0.95 - 0.01 * ann_id, 4),
                }
            )
            ann_id += 1

    def _coco(images, annotations, split: str | None) -> dict:
        payload = {
            "info": info,
            "licenses": licenses,
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
        if split is not None:
            payload["info"] = dict(info, split=split)
        return payload

    # Unique ids inside each split, as the SPEC requires.
    def _renumber(images, annotations):
        mapping = {img["id"]: i + 1 for i, img in enumerate(images)}
        new_images = [dict(img, id=mapping[img["id"]]) for img in images]
        new_anns = [dict(ann, image_id=mapping[ann["image_id"]]) for ann in annotations]
        for i, ann in enumerate(new_anns, start=1):
            ann["id"] = i
        return new_images, new_anns

    train_images = [img for img in images_all if img["split"] == "train"]
    val_images = [img for img in images_all if img["split"] == "val"]
    train_ids = {img["id"] for img in train_images}
    val_ids = {img["id"] for img in val_images}
    train_anns = [ann for ann in anns_all if ann["image_id"] in train_ids]
    val_anns = [ann for ann in anns_all if ann["image_id"] in val_ids]

    t_imgs, t_anns = _renumber(train_images, train_anns)
    v_imgs, v_anns = _renumber(val_images, val_anns)

    (ann_dir / "instances_all.json").write_text(json.dumps(_coco(images_all, anns_all, None), indent=2))
    (ann_dir / "instances_train.json").write_text(json.dumps(_coco(t_imgs, t_anns, "train"), indent=2))
    (ann_dir / "instances_val.json").write_text(json.dumps(_coco(v_imgs, v_anns, "val"), indent=2))

    with (ann_dir / "scrape_manifest.jsonl").open("w", encoding="utf-8") as fh:
        for image in images_all:
            lic = "CC BY-SA 4.0" if image["license"] == 1 else "CC BY 4.0"
            fh.write(
                json.dumps(
                    {
                        "file_name": image["file_name"],
                        "url": image["source_url"],
                        "license": lic,
                        "author": image["author"],
                        "title": image["commons_title"],
                    }
                )
                + "\n"
            )

    config = {
        "epochs": 60,
        "batch_size": 8,
        "img_size": 384,
        "lr": 0.003,
        "weight_decay": 0.0001,
        "workers": 4,
        "patience": 15,
        "seed": 42,
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=4)",
        "num_classes": 1,
        "architecture": "CircuitNet custom CNN + CenterNet heads",
    }
    (runs / "config.json").write_text(json.dumps(config, indent=2))

    header = "epoch,train_loss,val_loss,lr,mAP@0.5,precision,recall,f1,time_s\n"
    rows = []
    for epoch in range(1, 13):
        train_loss = round(2.4 - 0.15 * epoch, 4)
        val_loss = round(2.55 - 0.14 * epoch + (0.02 * (epoch - 6) if epoch > 6 else 0.0), 4)
        rows.append(
            f"{epoch},{train_loss},{val_loss},{0.003 if epoch < 9 else 0.0015},"
            f"{round(0.08 + 0.045 * epoch, 4)},{round(0.10 + 0.04 * epoch, 4)},"
            f"{round(0.07 + 0.045 * epoch, 4)},{round(0.085 + 0.042 * epoch, 4)},{round(14.0 + epoch, 2)}"
        )
    (runs / "history.csv").write_text(header + "\n".join(rows) + "\n")

    metrics = {
        "config": config,
        "best_epoch": 10,
        "epochs_run": 12,
        "stopped_early": True,
        "best_val_loss": 1.15,
        "final": {
            "mAP@0.5": 0.62,
            "precision": 0.58,
            "recall": 0.61,
            "f1": 0.5948,
            "val_loss": 1.27,
            "train_loss": 0.6,
        },
        "per_class": {
            "circuit_board": {"AP@0.5": 0.62, "precision": 0.58, "recall": 0.61, "f1": 0.5948}
        },
        "test_time_ms_per_image": 42.0,
        "param_count": 3123456,
        "history": [],
    }
    (runs / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return root


def _setup() -> Path:
    root = ensure_fixture()
    auditor.configure(
        data_dir=str(root / "data"),
        runs_dir=str(root / "runs"),
        out_dir=str(root / "audit"),
    )
    return root


def _ensure_index(root: Path) -> Path:
    _setup()
    if not (root / "audit" / "manifest.json").exists():
        auditor.build_index(
            data_dir=str(root / "data"),
            runs_dir=str(root / "runs"),
            out_dir=str(root / "audit"),
            embed_backend="st",
            rebuild=False,
        )
    return root / "audit"


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_chunker_invariants() -> None:
    paragraphs = [
        "The dataset contains images of circuit boards. " * 8,
        "Annotation quality is important.\n" * 12,
        "Training uses focal loss and L1 box regression. " * 10,
        "Retrieval uses MiniLM embeddings and a FAISS flat index. " * 9,
    ]
    text = "\n\n".join(paragraphs)
    limit, overlap = 300, 60
    chunks = auditor.chunk_text(text, chunk_size=limit, overlap=overlap)
    assert chunks, "chunker returned no chunks"
    for chunk in chunks:
        assert len(chunk) <= limit + overlap, f"chunk too long: {len(chunk)}"
    # Overlap duplicates a tail, so check that every sentence atom survives in
    # at least one chunk instead of requiring a single contiguous join.
    import re as _re

    atoms = [a for a in _re.split(r"(?<=[.!?])\s+", text) if a.strip()]
    for atom in atoms:
        normalized = " ".join(atom.split())
        assert any(normalized in " ".join(chunk.split()) for chunk in chunks), (
            f"text was lost by the chunker: {normalized[:60]!r}"
        )
    assert auditor.chunk_text("", 700, 120) == []


def test_index_build_and_round_trip() -> None:
    root = _setup()
    summary = auditor.build_index(
        data_dir=str(root / "data"),
        runs_dir=str(root / "runs"),
        out_dir=str(root / "audit"),
        embed_backend="st",
        rebuild=True,
    )
    out = root / "audit"
    for name in ("chunks.jsonl", "embeddings.npy", "index.faiss", "manifest.json"):
        assert (out / name).exists(), f"missing {name}"
    assert summary["num_chunks"] > 0 and summary["dim"] > 0

    reused = auditor.build_index(
        data_dir=str(root / "data"),
        runs_dir=str(root / "runs"),
        out_dir=str(root / "audit"),
        embed_backend="st",
        rebuild=False,
    )
    assert reused.get("reused") is True

    results = auditor.retrieve("How many images and annotations are in the dataset?", k=6)
    assert len(results) <= 6
    assert results[0]["source"] == "dataset_summary", results[:3]
    for key in ("text", "score", "source", "doc_id", "section"):
        assert key in results[0]


def test_stale_index_is_refused() -> None:
    root = _setup()
    _ensure_index(root)
    bad = root / "audit_stale"
    if bad.exists():
        shutil.rmtree(bad)
    shutil.copytree(root / "audit", bad)
    manifest = json.loads((bad / "manifest.json").read_text())
    manifest["dim"] = int(manifest["dim"]) + 1
    (bad / "manifest.json").write_text(json.dumps(manifest))
    auditor.configure(
        data_dir=str(root / "data"),
        runs_dir=str(root / "runs"),
        out_dir=str(bad),
    )
    try:
        auditor.retrieve("how many images")
    except RuntimeError as exc:
        assert "build --rebuild" in str(exc)
    else:
        raise AssertionError("a stale dimension mismatch was not refused")
    finally:
        _setup()


def test_chunking_never_starts_mid_word() -> None:
    text = ("word " * 300) + "https://example.org/" + ("segment_" * 120)
    chunks = auditor.chunk_text(text, chunk_size=200, overlap=20)
    assert chunks, "chunker returned nothing"
    assert all(len(c) <= 220 for c in chunks), "chunk exceeded size + overlap"
    for chunk in chunks[1:]:
        assert not chunk.startswith("_"), f"chunk starts mid-token: {chunk[:40]!r}"


def test_offline_refuses_out_of_scope() -> None:
    assert auditor._out_of_scope_answer("How many dogs are in the dataset?") == "Not in the dataset."
    assert auditor._out_of_scope_answer("Are there cars in the images?") == "Not in the dataset."
    refusal = auditor._out_of_scope_answer("What is the mAP on the test split?")
    assert refusal is not None and "no test split" in refusal
    assert auditor._out_of_scope_answer("How many boxes are tiny?") is None
    assert auditor._out_of_scope_answer("What is the best epoch?") is None


def test_quality_rejects_bad_arguments() -> None:
    _setup()
    assert "error" in auditor.check_annotation_quality(min_area=0)
    assert "error" in auditor.check_annotation_quality(iou_threshold=1.5)
    assert "error" in auditor.check_annotation_quality(max_aspect=0.5)


def test_index_rebuilds_when_corpus_changes() -> None:
    root = _setup()
    _ensure_index(root)
    train = root / "data" / "annotations" / "instances_train.json"
    payload = json.loads(train.read_text())
    # Unique per run: the fixture directory persists between invocations.
    import uuid

    payload["info"]["date_created"] = f"2099-01-01T00:00:{uuid.uuid4().hex[:6]}"
    train.write_text(json.dumps(payload))
    summary = auditor.build_index(
        data_dir=str(root / "data"),
        runs_dir=str(root / "runs"),
        out_dir=str(root / "audit"),
    )
    assert not summary.get("reused"), "stale index was reused after the corpus changed"


def test_tools_are_json_serialisable() -> None:
    root = _setup()
    out_dir = _ensure_index(root)
    cases = [
        ("query_coco_stats", {"split": "train", "group_by": "class"}),
        ("check_annotation_quality", {"split": "train"}),
        ("plot_training_curve", {"metric": "val_loss", "smooth": 2}),
        ("render_annotations", {"image_id": 1, "split": "train"}),
        ("retrieval_eval", {"k": 3}),
    ]
    for name, args in cases:
        result = auditor.call_tool(name, args)
        assert isinstance(result, dict), f"{name} did not return a dict"
        assert "error" not in result, f"{name} errored: {result.get('error')}"
        json.dumps(result)  # must not raise
    assert (out_dir / "plots" / "val_loss.png").exists()
    assert (out_dir / "renders" / "image_1.png").exists()
    stats = auditor.call_tool("query_coco_stats", {"split": "train"})
    assert stats["totals"]["images"] == 4
    quality = auditor.call_tool("check_annotation_quality", {"split": "train"})
    assert quality["counts"]["duplicate_boxes"] >= 1
    assert quality["counts"]["tiny_boxes"] >= 1


def test_offline_fallback_never_crashes() -> None:
    root = _setup()
    _ensure_index(root)
    questions = [
        "How many images and annotations are in the dataset?",
        "What batch size and learning rate were used for training?",
        "Is the model overfitting?",
        "Are there duplicate or tiny boxes in the training split?",
        "What is the final mAP?",
    ]
    for question in questions:
        result = auditor.ask(question, k=4, offline=True)
        assert result["mode"] == "offline-fallback"
        assert result["answer"].strip()
        assert result["retrieved"]
        assert "nan" not in result["answer"].lower()


def test_llm_tool_call_round_trip() -> None:
    root = _setup()
    _ensure_index(root)
    client = auditor.get_llm()
    if client is None:
        raise SkipTest(
            "Ollama is not reachable at 127.0.0.1:11434 or "
            f"{auditor.OLLAMA_CHAT_MODEL} is not pulled; live LLM test skipped."
        )
    result = auditor.ask(
        "Check annotation quality in the training split and tell me how many tiny boxes there are.",
        k=4,
        max_tool_rounds=2,
    )
    assert result["mode"] in ("llm", "offline-fallback")
    assert result["answer"].strip()
    if result["mode"] == "llm":
        print(f"  LLM answered in {len(result['tool_calls'])} tool call(s)")
    else:
        print("  LLM was reachable but the loop fell back; answer was still grounded.")


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

_TESTS = [
    test_chunker_invariants,
    test_index_build_and_round_trip,
    test_stale_index_is_refused,
    test_chunking_never_starts_mid_word,
    test_offline_refuses_out_of_scope,
    test_quality_rejects_bad_arguments,
    test_index_rebuilds_when_corpus_changes,
    test_tools_are_json_serialisable,
    test_offline_fallback_never_crashes,
    test_llm_tool_call_round_trip,
]


def main() -> int:
    failures = 0
    for test in _TESTS:
        try:
            test()
        except SkipTest as exc:
            print(f"SKIP {test.__name__}: {exc}")
        except Exception:
            failures += 1
            print(f"FAIL {test.__name__}")
            traceback.print_exc()
        else:
            print(f"PASS {test.__name__}")
    print(f"\n{len(_TESTS) - failures} passed, {failures} failed (fixture: {FIXTURE_ROOT})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
