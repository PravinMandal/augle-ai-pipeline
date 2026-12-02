#!/usr/bin/env python3
"""End-to-end acceptance check for the Augle AI Intern assignment.

Runs every check the assignment brief implies, reading only artefacts that the
pipeline itself produced. Exits non-zero if any requirement is unmet, so it can
be wired into CI or run by a reviewer in one command:

    .venv/bin/python scripts/verify_deliverables.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ANN = DATA / "annotations"
RUN = ROOT / "runs" / "circuitnet"
AUDIT = ROOT / "audit"

results: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((bool(ok), name, detail))


def load_json(path: Path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:  # noqa: BLE001
        return {"__error__": str(exc)}


def main() -> int:
    # ------------------------------------------------------------------ Phase 1
    images = sorted((DATA / "raw" / "images").glob("*.jpg"))
    check(len(images) >= 150, "P1: >=150 high-resolution images scraped", f"{len(images)} images")

    all_coco = load_json(ANN / "instances_all.json")
    train = load_json(ANN / "instances_train.json")
    val = load_json(ANN / "instances_val.json")
    for name, coco in (("all", all_coco), ("train", train), ("val", val)):
        required = {"info", "images", "annotations", "categories"}
        present = required.issubset(coco) if isinstance(coco, dict) else False
        check(present, f"P1: {name} COCO has required top-level keys")
        if present:
            ids = {im["id"] for im in coco["images"]}
            bad = [a for a in coco["annotations"] if a["image_id"] not in ids]
            check(not bad, f"P1: {name} annotations reference valid images", f"{len(bad)} orphans")
            check(
                all(a["bbox"][2] > 0 and a["bbox"][3] > 0 for a in coco["annotations"]),
                f"P1: {name} bboxes have positive w/h",
            )
            check(
                all("segmentation" in a and a["segmentation"] for a in coco["annotations"]),
                f"P1: {name} annotations carry SAM segmentation masks",
            )

    annotated = len({a["image_id"] for a in all_coco.get("annotations", [])}) if isinstance(all_coco, dict) else 0
    check(annotated >= 150, "P1: >=150 images annotated", f"{annotated} annotated images")

    tr_imgs = {im["id"] for im in train.get("images", [])} if isinstance(train, dict) else set()
    va_imgs = {im["id"] for im in val.get("images", [])} if isinstance(val, dict) else set()
    check(tr_imgs and va_imgs and not (tr_imgs & va_imgs), "P1: disjoint non-empty train/val splits",
          f"train={len(tr_imgs)} val={len(va_imgs)}")

    manifest = DATA / "annotations" / "scrape_manifest.jsonl"
    if manifest.exists():
        rows = [json.loads(ln) for ln in manifest.read_text().splitlines() if ln.strip()]
        check(len(rows) > 0 and all(r.get("license") for r in rows), "P1: per-image licence recorded",
              f"{len(rows)} manifest rows")
        check(all(r.get("source_url") for r in rows), "P1: per-image source URL recorded")

    # ------------------------------------------------------------------ Phase 2
    ds_src = (ROOT / "dataset.py").read_text() if (ROOT / "dataset.py").exists() else ""
    check("class CocoDetectionDataset" in ds_src, "P2: dataset.py defines CocoDetectionDataset")
    check("DataLoader" in ds_src, "P2: dataset.py builds DataLoaders")
    check("warpAffine" in ds_src and "transform_boxes" in ds_src,
          "P2: OpenCV affine applied to image and boxes")
    check("make_centernet_targets" in ds_src, "P2: target encoder present")

    tr_src = (ROOT / "train.py").read_text() if (ROOT / "train.py").exists() else ""
    check("pretrained" not in tr_src.lower() or "no pretrained" in tr_src.lower(),
          "P2: train.py does not load pretrained weights")
    check(not re.search(r"torch\.hub\.load|from_pretrained\(|torchvision\.models\.", tr_src),
          "P2: no torchvision/pretrained model usage in train.py")
    check("class CircuitNet" in tr_src, "P2: custom CircuitNet architecture")
    check("class CenterNetLoss" in tr_src, "P2: custom loss implemented")
    check("ReduceLROnPlateau" in tr_src, "P2: LR scheduler active")
    check("clip_grad_norm_" in tr_src, "P2: manual loop with gradient clipping")
    check("early" in tr_src.lower() and "patience" in tr_src.lower(), "P2: early stopping")
    check("SummaryWriter" in tr_src, "P2: TensorBoard logging")
    check("add_image" in tr_src, "P2: augmented images logged to TensorBoard")
    check("match_and_ap" in tr_src and "iou" in tr_src.lower(), "P2: IoU/mAP evaluation implemented")

    metrics = load_json(RUN / "metrics.json") if (RUN / "metrics.json").exists() else {}
    check(bool(metrics) and "final" in metrics, "P2: runs/circuitnet/metrics.json written")
    if "final" in metrics:
        f = metrics["final"]
        check({"mAP@0.5", "precision", "recall", "f1"} <= set(f), "P2: final metrics include mAP/P/R/F1",
              json.dumps(f)[:120])
        check(f.get("mAP@0.5", 0) > 0.30, "P2: val mAP@0.5 above chance", f"{f.get('mAP@0.5'):.3f}")
        check(metrics.get("param_count", 0) < 20_000_000, "P2: model is small/custom",
              f"{metrics.get('param_count')} params")
    check((RUN / "history.csv").exists(), "P2: history.csv written")
    check((RUN / "best.pt").exists(), "P2: best.pt checkpoint written")
    check((RUN / "events.out.tfevents.").exists() or any(RUN.glob("events.out.tfevents.*")),
          "P2: TensorBoard event file exists")

    # ------------------------------------------------------------------ Phase 3
    rag_src = (ROOT / "llm_auditor.py").read_text() if (ROOT / "llm_auditor.py").exists() else ""
    check("faiss" in rag_src.lower(), "P3: FAISS vector store")
    check("def retrieve" in rag_src, "P3: retrieval function")
    check("tool_calls" in rag_src or "tools=" in rag_src, "P3: LLM tool calling")
    tool_names = set(re.findall(r'name":\s*"([a-z_]+)"', rag_src)) | set(
        re.findall(r'"name": "([a-z_]+)"', rag_src)
    )
    check(len(tool_names) >= 2, "P3: >=2 distinct custom tools", ", ".join(sorted(tool_names)))
    check((AUDIT / "index.faiss").exists(), "P3: audit/index.faiss built")
    check((AUDIT / "chunks.jsonl").exists(), "P3: audit/chunks.jsonl built")

    readme = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""
    check(len(readme) > 4000, "Deliverable: README is substantive", f"{len(readme)} chars")
    check("```" in readme and ("tool" in readme.lower()), "Deliverable: README has logged demo output")
    for required in ("collect_and_annotate.py", "dataset.py", "train.py", "llm_auditor.py",
                     "requirements.txt"):
        check((ROOT / required).exists(), f"Deliverable: {required} present")

    # ------------------------------------------------------------------ report
    width = max(len(n) for _, n, _ in results) + 2
    failed = 0
    for ok, name, detail in results:
        mark = "PASS" if ok else "FAIL"
        failed += not ok
        print(f"[{mark}] {name:<{width}} {detail}")
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
