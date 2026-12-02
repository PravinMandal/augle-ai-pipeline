"""Runnable checks for ``dataset.py`` (SPEC §3).

Run with::

    .venv/bin/python tests/test_dataset.py

The script builds a small synthetic COCO fixture under ``/tmp/augle_fixture``
(12 images, 2-5 solid rectangles on noise, RLE masks) and asserts the geometry,
augmentation determinism and CenterNet target contract.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pycocotools.mask as mask_utils  # noqa: E402

from dataset import (  # noqa: E402
    DEFAULT_MEAN,
    DEFAULT_STD,
    CocoDetectionDataset,
    affine_matrix,
    build_datasets,
    collate_fn,
    gaussian_radius,
    letterbox,
    make_centernet_targets,
    transform_boxes,
    transform_image,
    transform_mask,
)

FIXTURE = Path("/tmp/augle_fixture")


# --------------------------------------------------------------------------- #
# Fixture
# --------------------------------------------------------------------------- #
def build_fixture(
    root: Path = FIXTURE,
    n_train: int = 9,
    n_val: int = 3,
    seed: int = 0,
    force: bool = False,
) -> dict:
    """Create a synthetic COCO detection corpus and return its paths."""
    root = Path(root)
    train_json = root / "annotations" / "instances_train.json"
    val_json = root / "annotations" / "instances_val.json"
    images_dir = root / "raw" / "images"
    if not force and train_json.is_file() and val_json.is_file():
        return {
            "root": root,
            "train_json": train_json,
            "val_json": val_json,
            "images_dir": images_dir,
        }

    if root.exists():
        shutil.rmtree(root)
    images_dir.mkdir(parents=True, exist_ok=True)
    (root / "annotations").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    total = n_train + n_val
    images = []
    annotations = []
    ann_id = 1

    shapes = [(240, 320), (320, 240), (400, 300), (300, 300)]  # (w, h)
    for i in range(total):
        w, h = shapes[i % len(shapes)]
        img = rng.integers(35, 115, size=(h, w, 3), dtype=np.uint8)

        n_boxes = int(rng.integers(2, 6))  # 2..5
        boxes = []
        for _ in range(n_boxes):
            bw = int(rng.integers(40, max(41, w // 3)))
            bh = int(rng.integers(30, max(31, h // 3)))
            x = int(rng.integers(0, max(1, w - bw)))
            y = int(rng.integers(0, max(1, h - bh)))
            boxes.append((x, y, bw, bh))
            color = tuple(int(c) for c in rng.integers(120, 256, size=3))
            cv2.rectangle(img, (x, y), (x + bw - 1, y + bh - 1), color, thickness=-1)

        file_name = f"img_{i:03d}.jpg"
        cv2.imwrite(str(images_dir / file_name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        image_id = i + 1
        images.append(
            {"id": image_id, "file_name": file_name, "width": w, "height": h}
        )

        for (x, y, bw, bh) in boxes:
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[y : y + bh, x : x + bw] = 1
            rle = mask_utils.encode(np.asfortranarray(mask))
            counts = rle["counts"].decode("ascii") if isinstance(rle["counts"], bytes) else rle["counts"]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [float(x), float(y), float(bw), float(bh)],
                    "area": float(bw * bh),
                    "iscrowd": 0,
                    "segmentation": {"size": [h, w], "counts": counts},
                }
            )
            ann_id += 1

    def write_split(path: Path, image_ids: set) -> None:
        payload = {
            "info": {"description": "synthetic augle fixture"},
            "licenses": [],
            "images": [im for im in images if im["id"] in image_ids],
            "annotations": [a for a in annotations if a["image_id"] in image_ids],
            "categories": [
                {"id": 1, "name": "circuit_board", "supercategory": "object"}
            ],
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh)

    train_ids = set(range(1, n_train + 1))
    val_ids = set(range(n_train + 1, total + 1))
    write_split(train_json, train_ids)
    write_split(val_json, val_ids)

    return {
        "root": root,
        "train_json": train_json,
        "val_json": val_json,
        "images_dir": images_dir,
    }


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def check_letterbox() -> None:
    img = np.full((200, 100, 3), 50, dtype=np.uint8)  # h=200, w=100
    out, scale, (pad_x, pad_y) = letterbox(img, 64)
    assert out.shape == (64, 64, 3), out.shape
    assert abs(scale - 0.32) < 1e-6, scale
    assert (pad_x, pad_y) == (16, 0), (pad_x, pad_y)
    assert out[0, 0].tolist() == [114, 114, 114], out[0, 0]
    assert out[0, 16].tolist() == [50, 50, 50], out[0, 16]
    assert out[0, 47].tolist() == [50, 50, 50], out[0, 47]
    assert out[0, 48].tolist() == [114, 114, 114], out[0, 48]

    # Wide image: padding on top/bottom.
    wide = np.full((100, 200, 3), 50, dtype=np.uint8)
    out2, scale2, (px2, py2) = letterbox(wide, 64)
    assert out2.shape == (64, 64, 3)
    assert abs(scale2 - 0.32) < 1e-6
    assert (px2, py2) == (0, 16), (px2, py2)
    assert out2[0, 0].tolist() == [114, 114, 114]
    assert out2[16, 0].tolist() == [50, 50, 50]

    # Tuple size (h, w) and float input.
    out3, _, _ = letterbox(wide, (32, 64))
    assert out3.shape == (32, 64, 3), out3.shape
    fimg = np.full((100, 50, 3), 0.2, dtype=np.float32)
    out4, s4, (fpx, fpy) = letterbox(fimg, 50)
    assert out4.dtype == np.float32
    assert out4.shape == (50, 50, 3)
    assert (fpx, fpy) == (12, 0)
    assert abs(float(out4[0, 0, 0]) - 114.0 / 255.0) < 1e-6
    assert abs(float(out4[0, 12, 0]) - 0.2) < 1e-6
    print("  letterbox geometry ok")


def check_box_transforms() -> None:
    w, h = 300, 200
    boxes = np.array(
        [[10, 20, 50, 80], [100, 10, 180, 60], [250, 150, 295, 195]], dtype=np.float32
    )
    center = (w / 2.0, h / 2.0)

    # Identity (rotation=0, scale=1, no shear/translation).
    M_id = affine_matrix(0.0, 1.0, 0.0, 0.0, 0.0, center)
    out = transform_boxes(boxes, M_id, w, h)
    assert np.allclose(out, boxes, atol=1e-3), np.abs(out - boxes).max()

    # Horizontal flip matrix: x' = w - x.
    M_flip = np.array([[-1.0, 0.0, w], [0.0, 1.0, 0.0]], dtype=np.float32)
    out = transform_boxes(boxes, M_flip, w, h)
    expected = np.stack(
        [w - boxes[:, 2], boxes[:, 1], w - boxes[:, 0], boxes[:, 3]], axis=1
    )
    assert np.allclose(out, expected, atol=1e-3), np.abs(out - expected).max()

    # The same matrix must move a mask consistently (centroid mirrors).
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:80, 10:50] = 1
    warped = transform_mask(mask, M_flip, (h, w))
    ys, xs = np.nonzero(warped)
    assert abs(xs.mean() - (w - 30.0)) <= 1.0, xs.mean()
    assert abs(ys.mean() - 50.0) <= 1.0, ys.mean()

    # 90-degree affine (analytic corner expectation).
    M90 = affine_matrix(90.0, 1.0, 0.0, 0.0, 0.0, center)
    test_box = np.array([[60, 40, 140, 120]], dtype=np.float32)
    out90 = transform_boxes(test_box, M90, w, h)[0]
    cx, cy = center
    x1, y1, x2, y2 = test_box[0]
    exp90 = np.array(
        [
            cx + y1 - cy,
            cy - (x2 - cx),
            cx + y2 - cy,
            cy - (x1 - cx),
        ],
        dtype=np.float32,
    )
    assert np.allclose(out90, exp90, atol=1e-3), (out90, exp90)

    # Warp the rectangle mask with M90: its centroid must match the transformed
    # box centre, proving image/mask/box share the matrix.
    mask90 = np.zeros((h, w), dtype=np.uint8)
    mask90[40:120, 60:140] = 1
    warped90 = transform_mask(mask90, M90, (h, w))
    ys, xs = np.nonzero(warped90)
    exp_cx = (exp90[0] + exp90[2]) / 2.0
    exp_cy = (exp90[1] + exp90[3]) / 2.0
    assert abs(xs.mean() - exp_cx) <= 1.0, (xs.mean(), exp_cx)
    assert abs(ys.mean() - exp_cy) <= 1.0, (ys.mean(), exp_cy)

    # transform_image uses the same geometric convention.
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[40:120, 60:140] = 255
    moved = transform_image(img, M90, (h, w))
    ys, xs = np.nonzero(moved[..., 0] > 200)
    assert abs(xs.mean() - exp_cx) <= 1.5, (xs.mean(), exp_cx)
    assert abs(ys.mean() - exp_cy) <= 1.5, (ys.mean(), exp_cy)
    print("  identity / hflip / 90-degree box transforms ok")


def check_mask_alignment() -> None:
    h, w = 200, 300
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[60:140, 50:150] = 1
    box = np.array([[50, 60, 150, 140]], dtype=np.float32)

    M = affine_matrix(17.0, 1.07, 5.0, -3.0, 4.0, (w / 2.0, h / 2.0))
    wbox = transform_boxes(box, M, w, h)[0]
    wmask = transform_mask(mask, M, (h, w))
    ys, xs = np.nonzero(wmask)
    assert xs.size > 0, "warped mask is empty"
    box_cx = (wbox[0] + wbox[2]) / 2.0
    box_cy = (wbox[1] + wbox[3]) / 2.0
    assert abs(xs.mean() - box_cx) <= 1.0, (xs.mean(), box_cx)
    assert abs(ys.mean() - box_cy) <= 1.0, (ys.mean(), box_cy)
    print("  warped mask centroid vs box centre ok")


def check_dataset_geometry() -> None:
    paths = build_fixture()
    ds = CocoDetectionDataset(
        paths["train_json"], paths["images_dir"], img_size=128, augment=False, seed=5
    )
    assert len(ds) == 9, len(ds)
    item = ds[0]

    with paths["train_json"].open("r", encoding="utf-8") as fh:
        coco = json.load(fh)
    rec = next(r for r in coco["images"] if int(r["id"]) == int(item["image_id"]))
    native = cv2.imread(str(paths["images_dir"] / rec["file_name"]))
    assert native is not None
    lb, scale, (pad_x, pad_y) = letterbox(native, ds.img_size)

    anns = [a for a in coco["annotations"] if int(a["image_id"]) == int(rec["id"])]
    expected = []
    for ann in anns:
        x, y, bw, bh = ann["bbox"]
        x1 = x * scale + pad_x
        y1 = y * scale + pad_y
        x2 = (x + bw) * scale + pad_x
        y2 = (y + bh) * scale + pad_y
        x1 = min(max(x1, 0.0), ds.img_size)
        y1 = min(max(y1, 0.0), ds.img_size)
        x2 = min(max(x2, 0.0), ds.img_size)
        y2 = min(max(y2, 0.0), ds.img_size)
        if (x2 - x1) >= 2 and (y2 - y1) >= 2 and (x2 - x1) * (y2 - y1) >= ds.min_box_area:
            expected.append([x1, y1, x2, y2])
    expected = np.asarray(expected, dtype=np.float32).reshape(-1, 4)
    got = item["boxes"].numpy()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert np.allclose(got, expected, atol=0.75), np.abs(got - expected).max()

    # Pure deterministic letterbox image.
    rgb = lb.astype(np.float32) / 255.0
    rgb = rgb[..., ::-1]
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    mean = np.asarray(DEFAULT_MEAN, dtype=np.float32)[:, None, None]
    std = np.asarray(DEFAULT_STD, dtype=np.float32)[:, None, None]
    exp_img = (chw - mean) / std
    assert np.allclose(item["image"].numpy(), exp_img, atol=1e-5), np.abs(
        item["image"].numpy() - exp_img
    ).max()
    print("  dataset letterbox geometry and boxes ok")


def check_determinism() -> None:
    paths = build_fixture()
    aug = CocoDetectionDataset(
        paths["train_json"], paths["images_dir"], img_size=128, augment=True, seed=11
    )
    plain = CocoDetectionDataset(
        paths["train_json"], paths["images_dir"], img_size=128, augment=False, seed=11
    )

    for idx in (0, 2, 5):
        a = aug[idx]
        b = aug[idx]
        assert torch.equal(a["image"], b["image"]), f"aug image not deterministic at {idx}"
        assert torch.equal(a["boxes"], b["boxes"]), f"aug boxes not deterministic at {idx}"

        c = plain[idx]
        d = plain[idx]
        assert torch.equal(c["image"], d["image"]), f"val image not deterministic at {idx}"
        assert torch.equal(c["boxes"], d["boxes"])

    differing = sum(
        1
        for i in range(len(aug))
        if not torch.allclose(aug[i]["image"], plain[i]["image"])
    )
    assert differing > 0, "augmentation never changed an image"
    print("  seed+index determinism (augment on/off) ok")


def check_targets() -> None:
    boxes = torch.tensor([[10.0, 20.0, 50.0, 80.0], [40.0, 30.0, 80.0, 70.0]])
    labels = torch.zeros(2, dtype=torch.int64)
    out_h = out_w = 24
    targets = make_centernet_targets(boxes, labels, out_h, out_w, stride=4)

    assert targets["heatmap"].shape == (1, out_h, out_w)
    assert targets["wh"].shape == (2, out_h, out_w)
    assert targets["offset"].shape == (2, out_h, out_w)
    assert targets["mask"].shape == (out_h, out_w)
    assert targets["ind"].shape == (2,)

    hm = targets["heatmap"].numpy()
    assert 0.0 <= float(hm.min()) and float(hm.max()) <= 1.0 + 1e-6
    assert float(hm.max()) > 0.99

    expected_inds = []
    for box in boxes:
        x1, y1, x2, y2 = (float(v) for v in box)
        cx = (x1 + x2) / 2.0 / 4.0
        cy = (y1 + y2) / 2.0 / 4.0
        cj, ci = int(math.floor(cx)), int(math.floor(cy))
        expected_inds.append(ci * out_w + cj)
        assert abs(float(hm[0, ci, cj]) - 1.0) < 1e-6, hm[0, ci, cj]
        wh = targets["wh"][:, ci, cj].numpy()
        assert np.allclose(wh, [(x2 - x1) / 4.0, (y2 - y1) / 4.0], atol=1e-5), wh
        off = targets["offset"][:, ci, cj].numpy()
        assert np.allclose(off, [cx - cj, cy - ci], atol=1e-4), off
        assert 0.0 <= float(off[0]) < 1.0 and 0.0 <= float(off[1]) < 1.0

    assert targets["ind"].tolist() == expected_inds
    assert float(targets["mask"].sum()) == 2.0

    # Gaussian radius (CenterNet paper formula) sanity + monotonicity.
    r10 = gaussian_radius((10, 10), 0.7)
    assert abs(r10 - 2.7332005306815113) < 1e-9, r10
    assert gaussian_radius((10, 10), 0.7) < gaussian_radius((20, 20), 0.7)
    assert gaussian_radius((0, 10)) == 0.0

    # Zero boxes are valid.
    empty = make_centernet_targets(
        torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.int64), 8, 8, stride=4
    )
    assert empty["ind"].numel() == 0
    assert float(empty["heatmap"].abs().sum()) == 0.0
    assert float(empty["mask"].sum()) == 0.0

    # Forward works with a non-square head.
    non_square = make_centernet_targets(boxes, labels, 12, 20, stride=4)
    assert non_square["heatmap"].shape == (1, 12, 20)
    print("  CenterNet targets / gaussian radius ok")


def check_empty_and_collate() -> None:
    paths = build_fixture()
    ds = CocoDetectionDataset(
        paths["train_json"],
        paths["images_dir"],
        img_size=64,
        augment=False,
        min_box_area=1e12,
    )
    sample = ds[0]
    assert sample["boxes"].shape == (0, 4), sample["boxes"].shape
    assert sample["labels"].shape == (0,), sample["labels"].shape

    batch = collate_fn([ds[0], ds[1]])
    assert batch["images"].shape == (2, 3, 64, 64), batch["images"].shape
    assert len(batch["boxes"]) == 2
    assert batch["boxes"][0].shape == (0, 4)
    assert batch["image_id"].shape == (2,)
    assert isinstance(batch["file_name"][0], str)
    print("  empty boxes + collate ok")


def check_masks_and_builders() -> None:
    paths = build_fixture()
    ds = CocoDetectionDataset(
        paths["train_json"],
        paths["images_dir"],
        img_size=128,
        augment=True,
        return_masks=True,
        seed=3,
    )
    sample = ds[1]
    assert sample["mask"].shape == (128, 128)
    assert sample["mask"].dtype == torch.uint8
    assert int(sample["mask"].sum()) > 0

    train_ds, val_ds, train_loader, val_loader = build_datasets(
        paths["root"], img_size=128, batch_size=4, workers=0, augment_train=True
    )
    assert train_ds.augment is True and val_ds.augment is False
    batch = next(iter(train_loader))
    assert batch["images"].shape[0] <= 4
    assert batch["images"].shape[1:] == (3, 128, 128)
    assert isinstance(batch["boxes"], list)
    for loader in (train_loader, val_loader):
        assert loader.drop_last is False
        assert loader.pin_memory is False
        assert loader.collate_fn is collate_fn
    assert len(val_loader) == math.ceil(len(val_ds) / 4)
    print("  return_masks + build_datasets loaders ok")


def main() -> None:
    build_fixture(force=True)
    print("Synthetic fixture:", FIXTURE)
    check_letterbox()
    check_box_transforms()
    check_mask_alignment()
    check_dataset_geometry()
    check_determinism()
    check_targets()
    check_empty_and_collate()
    check_masks_and_builders()
    print("ALL DATASET TESTS PASSED")


if __name__ == "__main__":
    main()
