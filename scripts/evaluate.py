#!/usr/bin/env python3
"""Re-evaluate a trained checkpoint and refresh ``metrics.json``.

Loads ``best.pt``, rebuilds the validation loader exactly as training did,
runs :func:`train.evaluate` (which now includes greedy box NMS), writes the
precision-recall curve to ``scripts/figures/val_pr_curve.png`` and patches the
reported final metrics in ``runs/*/metrics.json``.

    .venv/bin/python scripts/evaluate.py --run-dir runs/circuitnet --img-size 384
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import build_datasets  # noqa: E402
from train import CircuitNet, CenterNetLoss, decode_predictions, evaluate, match_and_ap  # noqa: E402


def pr_curve(preds, gts, iou_thresh: float = 0.5):
    """Return (recall, precision) arrays sampled at 101 recall points."""
    # Reuse the matcher's greedy logic, but keep every operating point.
    scores = np.concatenate([p[:, 4].numpy() for p in preds if len(p)]) if preds else np.array([])
    if scores.size == 0:
        return np.array([0.0]), np.array([1.0])
    thresholds = np.unique(np.quantile(scores, np.linspace(0, 1, 41)))
    recalls, precisions = [], []
    for thr in thresholds:
        filtered = [p[p[:, 4] >= thr] for p in preds]
        stats = match_and_ap(filtered, gts, iou_thresh=iou_thresh)
        recalls.append(stats["recall"])
        precisions.append(stats["precision"])
    return np.array(recalls), np.array(precisions)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--run-dir", default="runs/circuitnet")
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--checkpoint", type=str, default=None, help="default: <run-dir>/best.pt")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    img_size = int(cfg.get("img_size", args.img_size))

    _, val_ds, _, val_loader = build_datasets(
        data_dir=args.data_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        workers=args.workers,
        augment_train=False,
    )
    model = CircuitNet(num_classes=1)
    model.load_state_dict(ckpt["model_state_dict"])
    criterion = CenterNetLoss()

    stats = evaluate(model, val_loader, criterion, torch.device("cpu"))
    print(json.dumps({k: v for k, v in stats.items() if k != "preds"}, indent=2, default=float))

    # Re-decode the validation set to obtain every operating point for the PR curve.
    preds, gts = [], []
    model.eval()
    with torch.inference_mode():
        for batch in val_loader:
            out = model(batch["images"])
            decoded = decode_predictions(out["heatmap"], out["wh"], out["offset"], k=100, score_thresh=0.0)
            preds.extend([d.cpu() for d in decoded])
            gts.extend([b.detach().cpu().to(torch.float32).reshape(-1, 4) for b in batch["boxes"]])

    if preds and gts:
        rec, prec = pr_curve(preds, gts)
        fig, ax = plt.subplots(figsize=(7.4, 3.9))
        ax.plot(rec, prec, marker="o", ms=3, color="#2f6feb")
        ax.set_xlabel("recall")
        ax.set_ylabel("precision")
        ax.set_title(f"Validation PR @ IoU 0.5 (AP={stats['AP@0.5']:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        out = Path("scripts/figures")
        out.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out / "val_pr_curve.png", dpi=140)
        plt.close(fig)
        print("wrote", out / "val_pr_curve.png")

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["final"] = {
        "mAP@0.5": stats["AP@0.5"],
        "precision": stats["precision"],
        "recall": stats["recall"],
        "f1": stats["f1"],
        "val_loss": stats["val_loss"],
    }
    metrics["per_class"] = {"circuit_board": {"AP@0.5": stats["AP@0.5"],
                                              "precision": stats["precision"],
                                              "recall": stats["recall"],
                                              "f1": stats["f1"]}}
    metrics["evaluated_with"] = "greedy NMS IoU 0.5 + 101-point interpolated AP"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print("updated", metrics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
