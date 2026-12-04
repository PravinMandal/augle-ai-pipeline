"""Evaluate the best checkpoint at several IoU thresholds plus localisation stats.

The headline AP uses IoU 0.5.  Reviewers reasonably ask how much of the gap is
localisation rather than detection, so this script also reports AP at IoU 0.1,
0.3 and 0.75, the mean best-IoU per ground-truth box, and the predicted/GT area
ratio for the best-matching prediction.  Writes demo/logs/06_multiiou.log and
audit/multi_iou.json.

Usage:
    python scripts/eval_multi_iou.py [--run-dir runs/circuitnet]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataset import build_datasets  # noqa: E402
from train import CircuitNet, CenterNetLoss, decode_predictions, evaluate, match_and_ap  # noqa: E402

THRESHOLDS = (0.1, 0.3, 0.5, 0.75)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--run-dir", default="runs/circuitnet")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    img_size = int(cfg.get("img_size", args.img_size))

    _, _, _, val_loader = build_datasets(
        data_dir=args.data_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        workers=args.workers,
        augment_train=False,
    )
    model = CircuitNet(num_classes=1)
    model.load_state_dict(ckpt["model_state_dict"])
    criterion = CenterNetLoss()

    base = evaluate(model, val_loader, criterion, torch.device("cpu"))

    preds, gts = [], []
    model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            out = model(batch["images"])
            decoded = decode_predictions(
                out["heatmap"], out["wh"], out["offset"], k=100, score_thresh=0.05
            )
            preds.extend([d.cpu().numpy() for d in decoded])
            gts.extend([b.detach().cpu().numpy().reshape(-1, 4) for b in batch["boxes"]])

    per_threshold = {}
    for t in THRESHOLDS:
        stats = match_and_ap([torch.from_numpy(p) for p in preds], [torch.from_numpy(g) for g in gts], iou_thresh=t)
        per_threshold[f"AP@{t}"] = round(float(stats["AP@0.5"]), 4)

    best_ious, area_ratios = [], []
    for pred, gt in zip(preds, gts):
        if len(gt) == 0:
            continue
        ious = box_iou(gt, pred[:, :4]) if len(pred) else np.zeros((len(gt), 0))
        if ious.size == 0:
            best_ious.extend([0.0] * len(gt))
            continue
        for row in range(len(gt)):
            j = int(np.argmax(ious[row]))
            best_ious.append(float(ious[row, j]))
            if ious[row, j] > 0:
                gw = gt[row, 2] - gt[row, 0]
                gh = gt[row, 3] - gt[row, 1]
                pw = pred[j, 2] - pred[j, 0]
                ph = pred[j, 3] - pred[j, 1]
                if gw * gh > 0:
                    area_ratios.append(float((pw * ph) / (gw * gh)))

    result = {
        "checkpoint": str(ckpt_path),
        "val_images": len(val_loader.dataset),
        "ground_truth_boxes": int(sum(len(g) for g in gts)),
        "ap_by_iou": per_threshold,
        "map_at_0.5": round(float(base.get("mAP", 0.0)), 4),
        "precision": round(float(base.get("precision", 0.0)), 4),
        "recall": round(float(base.get("recall", 0.0)), 4),
        "f1": round(float(base.get("f1", 0.0)), 4),
        "mean_best_iou": round(float(np.mean(best_ious)), 4) if best_ious else None,
        "median_best_iou": round(float(np.median(best_ious)), 4) if best_ious else None,
        "mean_area_ratio": round(float(np.mean(area_ratios)), 3) if area_ratios else None,
        "median_area_ratio": round(float(np.median(area_ratios)), 3) if area_ratios else None,
    }

    out_dir = Path("audit")
    out_dir.mkdir(exist_ok=True)
    (out_dir / "multi_iou.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    log_dir = Path("demo/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "$ python scripts/eval_multi_iou.py",
        f"checkpoint {ckpt_path} | val {result['val_images']} images / {result['ground_truth_boxes']} GT boxes",
        " ".join(f"{k}={v}" for k, v in per_threshold.items()),
        f"mAP@0.5={result['map_at_0.5']} P={result['precision']} R={result['recall']} F1={result['f1']}",
        f"mean best IoU={result['mean_best_iou']} median={result['median_best_iou']}",
        f"pred/GT area ratio mean={result['mean_area_ratio']} median={result['median_area_ratio']}",
    ]
    (log_dir / "06_multiiou.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
