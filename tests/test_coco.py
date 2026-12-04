#!/usr/bin/env python
"""Assertion suite for the Phase 1 circuit-board dataset.

Run from the project root::

    .venv/bin/python tests/test_coco.py

The suite is intentionally pytest-free: each ``test_*`` function raises
``AssertionError`` on failure and ``main`` reports a compact summary.  It
covers the pieces that are easy to get subtly wrong: NMS, RLE/bbox
consistency, COCO schema and split disjointness.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import collect_and_annotate as pipeline  # noqa: E402


# ---------------------------------------------------------------------------
# Geometry / NMS
# ---------------------------------------------------------------------------


def test_box_iou() -> None:
    """IoU is the intersection over union for xyxy boxes."""
    iou = pipeline.box_iou([0, 0, 10, 10], np.array([[5, 0, 15, 10]], dtype=float))
    assert np.isclose(iou[0], 1.0 / 3.0, atol=1e-6), iou
    disjoint = pipeline.box_iou([0, 0, 10, 10], np.array([[20, 20, 30, 30]], dtype=float))
    assert disjoint[0] == 0.0
    contained = pipeline.box_iou([0, 0, 10, 10], np.array([[2, 2, 8, 8]], dtype=float))
    assert np.isclose(contained[0], 36.0 / 100.0, atol=1e-6), contained


def test_nms_handmade_boxes() -> None:
    """Greedy NMS keeps the highest-scoring box and drops heavy overlap."""
    boxes = np.array(
        [
            [0, 0, 10, 10],  # 0.90, kept
            [1, 1, 11, 11],  # 0.80, IoU with 0 ~0.68 -> suppressed
            [50, 50, 60, 60],  # 0.70, disjoint -> kept
            [51, 50, 61, 60],  # 0.60, IoU with 2 ~0.82 -> suppressed
        ],
        dtype=float,
    )
    scores = np.array([0.90, 0.80, 0.70, 0.60])
    kept = pipeline.nms(boxes, scores, iou_threshold=0.6)
    assert kept == [0, 2], kept

    # Exactly-at-threshold boxes are not suppressed (strict ``>`` semantics).
    kept_at_threshold = pipeline.nms(
        [[0, 0, 10, 10], [0, 0, 10, 6]], [0.9, 0.8], iou_threshold=0.6
    )
    assert kept_at_threshold == [0, 1], kept_at_threshold

    # Empty input is valid.
    assert pipeline.nms(np.empty((0, 4)), np.empty((0,))) == []

    # Threshold 1.0 keeps only exact duplicates suppressed.
    kept_loose = pipeline.nms(boxes, scores, iou_threshold=0.99)
    assert kept_loose == [0, 1, 2, 3], kept_loose


def test_box_filter_area_and_cap() -> None:
    """Area-fraction filtering and the 12-box cap are enforced."""
    width, height = 1000, 1000
    boxes = np.array(
        [
            [0, 0, 200, 200],  # 4% kept
            [0, 0, 10, 10],  # 0.01% dropped
            [0, 0, 999, 999],  # 99.8% dropped
        ],
        dtype=float,
    )
    scores = np.array([0.9, 0.9, 0.9])
    kept_boxes, kept_scores = pipeline._filter_boxes(
        boxes, scores, width, height
    )
    assert kept_boxes.shape == (1, 4), kept_boxes
    assert kept_scores.tolist() == [0.9]

    many = np.array([[i * 45, 0, i * 45 + 50, 50] for i in range(20)], dtype=float)
    many_scores = np.linspace(0.9, 0.5, 20)
    many_boxes, _ = pipeline._filter_boxes(many, many_scores, 1000, 1000)
    assert len(many_boxes) == pipeline.MAX_BOXES_PER_IMAGE


# ---------------------------------------------------------------------------
# RLE / mask geometry
# ---------------------------------------------------------------------------


def test_mask_roundtrip_and_bbox() -> None:
    """Encoded RLE decodes to the same mask and a tight, consistent bbox."""
    mask = np.zeros((64, 80), dtype=np.uint8)
    mask[10:40, 20:60] = 1
    rle = pipeline.encode_mask(mask)
    assert isinstance(rle["counts"], str)
    assert rle["size"] == [64, 80]

    decoded = pipeline.decode_mask(rle)
    assert decoded.shape == (64, 80)
    assert np.array_equal(decoded.astype(np.uint8), mask)

    bbox = pipeline.mask_to_bbox(decoded)
    assert bbox == (20.0, 10.0, 40.0, 30.0), bbox
    mask_bbox_area = bbox[2] * bbox[3]
    assert np.isclose(mask_bbox_area, 1200.0)


def test_largest_component() -> None:
    """Only the largest 8-connected component survives."""
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[0:3, 0:3] = 1  # 9 px
    mask[10:20, 10:20] = 1  # 100 px
    result = pipeline.largest_connected_component(mask)
    assert result.sum() == 100
    assert result[0, 0] == 0
    assert result[15, 15] == 1


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------


def _fake_record(index: int, boxes: int = 1) -> dict:
    return {
        "manifest": {
            "id": index,
            "file_name": f"{index:06d}.jpg",
            "width": 100,
            "height": 100,
            "license": "CC0",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0",
            "title": f"File:{index}.jpg",
            "description_url": f"https://commons.wikimedia.org/wiki/File:{index}.jpg",
            "author": "Tester",
        },
        "annotations": [
            {
                "bbox": [0.0, 0.0, 50.0, 50.0],
                "area": 2500.0,
                "score": 0.9,
                "segmentation": pipeline.encode_mask(
                    np.pad(np.ones((50, 50), dtype=np.uint8), ((0, 50), (0, 50)))
                ),
            }
            for _ in range(boxes)
        ],
    }


def test_manifest_dedupes_identical_files() -> None:
    """A byte-identical re-upload must collapse to one manifest row."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images_dir = root / "images"
        images_dir.mkdir()
        payload = np.full((24, 32, 3), 128, dtype=np.uint8)
        for name in ("000001.jpg", "000002.jpg"):
            Image.fromarray(payload).save(images_dir / name, format="JPEG")
        manifest_path = root / "manifest.jsonl"
        rows = [
            {
                "id": index,
                "file_name": name,
                "title": f"File:{name}",
                "source_url": f"https://example.org/{name}",
                "width": 32,
                "height": 24,
            }
            for index, name in enumerate(("000001.jpg", "000002.jpg"), start=1)
        ]
        manifest_path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
        )
        loaded = pipeline._load_manifest(manifest_path, images_dir)
        assert len(loaded) == 1, f"expected 1 unique image, got {len(loaded)}"
        assert loaded[0]["file_name"] == "000001.jpg"


def test_split_disjoint_and_stratified() -> None:
    """Splits are disjoint image-level sets covering every box count."""
    records = [_fake_record(i, boxes=(i % 5) + 1) for i in range(200)]
    train, val = pipeline.assign_split(records, val_ratio=0.15, seed=42)
    assert len(train) + len(val) == 200
    assert len(val) == 30, len(val)
    train_ids = {id(record) for record in train}
    val_ids = {id(record) for record in val}
    assert not (train_ids & val_ids)
    assert {len(r["annotations"]) for r in val} == {1, 2, 3, 4, 5}
    assert {len(r["annotations"]) for r in train} == {1, 2, 3, 4, 5}

    # Determinism: same seed, same membership.
    train2, val2 = pipeline.assign_split(records, val_ratio=0.15, seed=42)
    assert [r["manifest"]["id"] for r in val] == [r["manifest"]["id"] for r in val2]


# ---------------------------------------------------------------------------
# Full COCO assembly + validation
# ---------------------------------------------------------------------------


def _make_coco_fixture(root: Path, count: int = 80) -> tuple[Path, Path]:
    """Create a tiny on-disk manifest/image/raw-annotation fixture."""
    images_dir = root / "raw" / "images"
    annotations_dir = root / "annotations"
    images_dir.mkdir(parents=True)
    annotations_dir.mkdir(parents=True)

    manifest = []
    raw = []
    for index in range(1, count + 1):
        file_name = f"{index:06d}.jpg"
        width, height = 128, 96
        # Unique pixel content per image: the manifest now dedupes identical
        # files, so a fixture of 80 identical JPEGs would collapse to one.
        rng = np.random.default_rng(index)
        pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(images_dir / file_name, format="JPEG")
        manifest.append(
            {
                "id": index,
                "file_name": file_name,
                "title": f"File:{index}.jpg",
                "source_url": f"https://upload.wikimedia.org/{index}.jpg",
                "description_url": f"https://commons.wikimedia.org/wiki/File:{index}.jpg",
                "author": "Tester",
                "license": "CC0" if index % 2 else "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "width": width,
                "height": height,
            }
        )
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[20:70, 30:90] = 1
        raw.append(
            {
                "image_id": index,
                "manifest": manifest[-1],
                "file_name": file_name,
                "width": width,
                "height": height,
                "annotations": [
                    {
                        "bbox": [30.0, 20.0, 60.0, 50.0],
                        "area": 3000.0,
                        "score": 0.75,
                        "segmentation": pipeline.encode_mask(mask),
                    }
                ],
                "dropped_masks": 0,
            }
        )

    manifest_path = annotations_dir / "scrape_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for record in manifest:
            fh.write(json.dumps(record) + "\n")
    raw_path = annotations_dir / "raw_annotations.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for record in raw:
            fh.write(json.dumps(record) + "\n")
    return images_dir, annotations_dir


def test_build_and_validate_coco() -> None:
    """Assembled COCO files pass every SPEC section 2 schema rule."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images_dir, annotations_dir = _make_coco_fixture(root, count=80)
        manifest = pipeline._load_manifest(
            annotations_dir / "scrape_manifest.jsonl", images_dir
        )
        raw = pipeline._read_jsonl(annotations_dir / "raw_annotations.jsonl")
        manifest_by_id = {int(record["id"]): record for record in manifest}
        annotated = [record for record in raw if record["annotations"]]
        summary = pipeline.build_coco_splits(
            annotated,
            manifest_by_id,
            annotations_dir,
            box_threshold=0.3,
        )
        assert summary["images"] == 80
        assert summary["boxes"] == 80

        assert pipeline.validate_coco_files(annotations_dir, images_dir)

        # IDs are sequential within each file and categories are exact.
        for name in ("instances_all.json", "instances_train.json", "instances_val.json"):
            coco = json.loads((annotations_dir / name).read_text(encoding="utf-8"))
            assert set(coco) == {
                "info",
                "licenses",
                "images",
                "annotations",
                "categories",
            }
            image_ids = [image["id"] for image in coco["images"]]
            ann_ids = [ann["id"] for ann in coco["annotations"]]
            assert len(set(image_ids)) == len(image_ids)
            assert len(set(ann_ids)) == len(ann_ids)
            assert all(image_id > 0 for image_id in image_ids)
            if name == "instances_all.json":
                assert image_ids == list(range(1, len(image_ids) + 1))
            assert coco["categories"] == [
                {"id": 1, "name": "circuit_board", "supercategory": "electronics"}
            ]

        train = json.loads(
            (annotations_dir / "instances_train.json").read_text(encoding="utf-8")
        )
        val = json.loads(
            (annotations_dir / "instances_val.json").read_text(encoding="utf-8")
        )
        assert len(train["images"]) >= pipeline.MIN_SPLIT_SIZE
        assert len(val["images"]) >= pipeline.MIN_SPLIT_SIZE
        assert not (
            {image["file_name"] for image in train["images"]}
            & {image["file_name"] for image in val["images"]}
        )
        assert not (
            {image["id"] for image in train["images"]}
            & {image["id"] for image in val["images"]}
        )


def test_validator_rejects_bad_bbox_and_mask() -> None:
    """The validator catches schema, bbox-bounds and mask/bbox mismatches."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        images_dir, annotations_dir = _make_coco_fixture(root, count=4)
        manifest = pipeline._load_manifest(
            annotations_dir / "scrape_manifest.jsonl", images_dir
        )
        raw = pipeline._read_jsonl(annotations_dir / "raw_annotations.jsonl")
        manifest_by_id = {int(record["id"]): record for record in manifest}
        pipeline.build_coco_splits(
            raw, manifest_by_id, annotations_dir, box_threshold=0.3
        )
        coco_path = annotations_dir / "instances_train.json"
        coco = json.loads(coco_path.read_text(encoding="utf-8"))

        # Bad bbox: outside the image.
        coco["annotations"][0]["bbox"] = [120.0, 80.0, 30.0, 30.0]
        coco["annotations"][0]["area"] = 900.0
        errors, _ = pipeline._validate_one(coco, "train", images_dir)
        assert any("outside image" in error for error in errors), errors

        # Bad mask/bbox consistency after restoring the bbox.
        coco["annotations"][0]["bbox"] = [30.0, 20.0, 60.0, 50.0]
        coco["annotations"][0]["area"] = 3000.0
        shifted = np.zeros((96, 128), dtype=np.uint8)
        shifted[30:80, 40:100] = 1
        coco["annotations"][0]["segmentation"] = pipeline.encode_mask(shifted)
        errors, _ = pipeline._validate_one(coco, "train", images_dir)
        assert any("does not match bbox" in error for error in errors), errors

        # Missing category.
        coco["annotations"][0]["category_id"] = 99
        errors, _ = pipeline._validate_one(coco, "train", images_dir)
        assert any("invalid category" in error for error in errors), errors


# ---------------------------------------------------------------------------
# Real artifacts (once the pipeline has run)
# ---------------------------------------------------------------------------


def test_real_artifacts_if_present() -> None:
    """If the full dataset exists, it must pass validation and count checks."""
    annotations_dir = PROJECT_ROOT / "data" / "annotations"
    images_dir = PROJECT_ROOT / "data" / "raw" / "images"
    paths = [
        annotations_dir / "instances_all.json",
        annotations_dir / "instances_train.json",
        annotations_dir / "instances_val.json",
    ]
    if not all(path.exists() for path in paths):
        print("  (skipped: COCO artifacts not built yet)")
        return
    assert pipeline.validate_coco_files(annotations_dir, images_dir)
    all_coco = json.loads(paths[0].read_text(encoding="utf-8"))
    assert len(all_coco["images"]) >= 150, len(all_coco["images"])
    assert len(all_coco["annotations"]) >= 150, len(all_coco["annotations"])
    train = json.loads(paths[1].read_text(encoding="utf-8"))
    val = json.loads(paths[2].read_text(encoding="utf-8"))
    assert len(train["images"]) >= 20
    assert len(val["images"]) >= 20
    assert not (
        {image["file_name"] for image in train["images"]}
        & {image["file_name"] for image in val["images"]}
    )


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def main() -> int:
    """Run every ``test_*`` function and return a process exit code."""
    tests = [
        (name, value)
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    failures: list[tuple[str, BaseException]] = []
    for name, test in tests:
        try:
            test()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure
            failures.append((name, exc))
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - len(failures)}/{len(tests)} tests passed")
    if failures:
        print("Failures:")
        for name, exc in failures:
            print(f"  - {name}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
