#!/usr/bin/env python3
"""Generate the figures used in README.md.

Usage:
    .venv/bin/python scripts/figures.py [--data-dir data] [--run-dir runs/circuitnet]
                                       [--out-dir scripts/figures]

Figures
-------
dataset_samples.png   6 random val images with GT boxes + SAM mask overlays
dataset_stats.png     boxes-per-image and box-area histograms, per split
augmentations.png     8 augmented views of one training image (boxes + masks follow)
training_curves.png   loss / mAP / LR curves from runs/*/history.csv
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pycocotools import mask as mask_utils

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import CocoDetectionDataset  # noqa: E402


# --------------------------------------------------------------------------- helpers
def load_coco(path: Path) -> dict:
    with open(path) as fh:
        return json.load(fh)


def decode_rle(ann: dict) -> np.ndarray:
    rle = ann["segmentation"]
    if isinstance(rle, dict) and isinstance(rle.get("counts"), str):
        return mask_utils.decode(rle).astype(bool)
    return np.zeros((1, 1), dtype=bool)


def draw_boxes(img_rgb: np.ndarray, boxes: np.ndarray, colour=(0, 255, 0)) -> np.ndarray:
    out = img_rgb.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), colour, 3)
    return out


# --------------------------------------------------------------------------- figures
def fig_dataset_samples(coco: dict, images_dir: Path, out: Path, n: int = 6) -> None:
    rng = random.Random(0)
    imgs = [im for im in coco["images"] if any(a["image_id"] == im["id"] for a in coco["annotations"])]
    pick = rng.sample(imgs, min(n, len(imgs)))
    by_img: dict[int, list] = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, im in zip(axes.ravel(), pick):
        bgr = cv2.imread(str(images_dir / im["file_name"]), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        overlay = rgb.astype(np.float32)
        for a in by_img.get(im["id"], []):
            m = decode_rle(a)
            if m.shape == rgb.shape[:2] and m.any():
                overlay[m] = overlay[m] * 0.55 + np.array([255, 40, 40]) * 0.45
        boxes = np.array([a["bbox"] for a in by_img.get(im["id"], [])], dtype=np.float32)
        if len(boxes):
            boxes[:, 2:] += boxes[:, :2]
        vis = draw_boxes(overlay.clip(0, 255).astype(np.uint8), boxes)
        ax.imshow(vis)
        ax.set_title(f"id={im['id']}  {len(boxes)} box(es)  {im['width']}x{im['height']}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Zero-shot Grounding DINO boxes + SAM masks (COCO ground truth)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_dataset_stats(train: dict, val: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for name, coco, colour in (("train", train, "#2f6feb"), ("val", val, "#e8590c")):
        per_img = {}
        areas = []
        for a in coco["annotations"]:
            per_img[a["image_id"]] = per_img.get(a["image_id"], 0) + 1
            im = next(i for i in coco["images"] if i["id"] == a["image_id"])
            areas.append(a["area"] / (im["width"] * im["height"]))
        axes[0].hist(
            list(per_img.values()),
            bins=range(1, 12),
            alpha=0.65,
            label=f"{name} (n={len(coco['images'])})",
            color=colour,
        )
        axes[1].hist(
            np.log10(np.clip(areas, 1e-6, 1)), bins=25, alpha=0.65, label=name, color=colour
        )
    axes[0].set_title("Boxes per image")
    axes[0].set_xlabel("boxes")
    axes[0].legend()
    axes[1].set_title("Box area fraction (log10)")
    axes[1].set_xlabel("log10(area / image area)")
    axes[1].legend()
    splits = ["train", "val"]
    counts = [len(train["annotations"]), len(val["annotations"])]
    axes[2].bar(splits, counts, color=["#2f6feb", "#e8590c"])
    for i, c in enumerate(counts):
        axes[2].text(i, c, str(c), ha="center", va="bottom")
    axes[2].set_title("Annotations per split")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_augmentations(data_dir: Path, out: Path, n: int = 8, img_size: int = 384) -> None:
    ds = CocoDetectionDataset(
        data_dir / "annotations" / "instances_train.json",
        data_dir / "raw" / "images",
        img_size=img_size,
        augment=True,
        return_masks=True,
        seed=7,
    )
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for k, ax in enumerate(axes.ravel()):
        sample = ds[k % len(ds)]
        img = sample["image"].numpy().transpose(1, 2, 0) * std + mean
        img = (img.clip(0, 1) * 255).astype(np.uint8)
        if "mask" in sample:
            m = sample["mask"].numpy().astype(bool)
            img = img.copy()
            img[m] = (img[m] * 0.6 + np.array([255, 30, 30]) * 0.4).astype(np.uint8)
        vis = draw_boxes(img, sample["boxes"].numpy(), colour=(40, 255, 40))
        ax.imshow(vis)
        ax.set_title(f"sample {k}: {len(sample['boxes'])} boxes", fontsize=9)
        ax.axis("off")
    fig.suptitle("Identical affine matrix applied to image, boxes and masks (OpenCV)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_training_curves(history_csv: Path, out: Path) -> None:
    rows = [ln.strip().split(",") for ln in history_csv.read_text().splitlines() if ln.strip()]
    header, data = rows[0], rows[1:]
    idx = {name: i for i, name in enumerate(header)}
    ep = [int(r[idx["epoch"]]) for r in data]
    def series(key: str) -> list[float]:
        return [float(r[idx[key]]) for r in data]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    axes[0].plot(ep, series("train_loss"), label="train", color="#2f6feb")
    axes[0].plot(ep, series("val_loss"), label="val", color="#e8590c")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(ep, series("mAP@0.5"), color="#2b8a3e")
    axes[1].set_title("Validation mAP@0.5")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.3)
    axes[2].plot(ep, series("lr"), color="#7048e8")
    axes[2].set_title("Learning rate (ReduceLROnPlateau)")
    axes[2].set_xlabel("epoch")
    axes[2].set_yscale("log")
    axes[2].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--run-dir", default="runs/circuitnet")
    ap.add_argument("--out-dir", default="scripts/figures")
    args = ap.parse_args()

    data_dir, run_dir, out_dir = Path(args.data_dir), Path(args.run_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = data_dir / "raw" / "images"

    train = load_coco(data_dir / "annotations" / "instances_train.json")
    val = load_coco(data_dir / "annotations" / "instances_val.json")

    fig_dataset_samples(val, images_dir, out_dir / "dataset_samples.png")
    print("wrote", out_dir / "dataset_samples.png")
    fig_dataset_stats(train, val, out_dir / "dataset_stats.png")
    print("wrote", out_dir / "dataset_stats.png")
    fig_augmentations(data_dir, out_dir / "augmentations.png")
    print("wrote", out_dir / "augmentations.png")
    if (run_dir / "history.csv").exists():
        fig_training_curves(run_dir / "history.csv", out_dir / "training_curves.png")
        print("wrote", out_dir / "training_curves.png")


if __name__ == "__main__":
    main()
