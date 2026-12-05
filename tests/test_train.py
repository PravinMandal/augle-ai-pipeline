"""Runnable checks for ``train.py`` (SPEC §4).

Run with::

    .venv/bin/python tests/test_train.py
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_dataset import build_fixture  # noqa: E402

import train as train_module  # noqa: E402
from train import (  # noqa: E402
    BOX_H_SCALE,
    BOX_W_SCALE,
    CenterNetLoss,
    CircuitNet,
    decode_predictions,
    match_and_ap,
)


def check_model() -> None:
    model = CircuitNet(num_classes=1)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 3_000_000 <= n_params <= 6_000_000, f"param count {n_params:,} outside 3-6M"

    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 128, 128))
    assert out["heatmap"].shape == (2, 1, 32, 32), out["heatmap"].shape
    assert out["wh"].shape == (2, 2, 32, 32), out["wh"].shape
    assert out["offset"].shape == (2, 2, 32, 32), out["offset"].shape

    # Heatmap bias prior.
    bias = model.head_heatmap[-1].bias.detach()
    assert torch.allclose(bias, torch.full_like(bias, -2.19), atol=1e-5)
    print(f"  CircuitNet forward + {n_params:,} params ok")


def check_focal_loss() -> None:
    criterion = CenterNetLoss()
    h = w = 4

    preds = {
        "heatmap": torch.zeros(1, 1, h, w),
        "wh": torch.zeros(1, 2, h, w),
        "offset": torch.zeros(1, 2, h, w),
    }
    target_hm = torch.zeros(1, 1, h, w)
    target_hm[0, 0, 1, 1] = 1.0
    targets = {
        "heatmap": target_hm,
        "wh": torch.zeros(1, 2, h, w),
        "offset": torch.zeros(1, 2, h, w),
        "ind": torch.tensor([[1 * w + 1]]),
        "mask": torch.zeros(1, h, w),
        "num_pos": torch.tensor([1]),
    }
    losses = criterion(preds, targets)
    # p = 0.5: pos = (1-p)^2 * -log(p); 15 negatives * (1-t)^4 * p^2 * -log(1-p).
    expected = 0.25 * math.log(2.0) + 15 * 0.25 * math.log(2.0)
    assert abs(float(losses["loss"]) - expected) < 1e-5, (float(losses["loss"]), expected)
    assert abs(float(losses["heatmap"]) - expected) < 1e-5
    assert float(losses["wh"]) == 0.0 and float(losses["offset"]) == 0.0

    # Gradient flows through the custom loss.
    preds_grad = {k: v.clone().requires_grad_(True) for k, v in preds.items()}
    criterion(preds_grad, targets)["loss"].backward()
    assert preds_grad["heatmap"].grad is not None
    assert torch.isfinite(preds_grad["heatmap"].grad).all()

    # Zero-box batches must be finite and not divide by zero.
    zero_targets = {
        "heatmap": torch.zeros(1, 1, h, w),
        "wh": torch.zeros(1, 2, h, w),
        "offset": torch.zeros(1, 2, h, w),
        "ind": torch.zeros(1, 1, dtype=torch.int64),
        "mask": torch.zeros(1, h, w),
        "num_pos": torch.tensor([0]),
    }
    zero_losses = criterion(preds, zero_targets)
    expected_zero = 16 * 0.25 * math.log(2.0)
    assert torch.isfinite(zero_losses["loss"])
    assert abs(float(zero_losses["loss"]) - expected_zero) < 1e-5

    # Shape validation.
    bad = dict(targets)
    bad["heatmap"] = torch.zeros(1, 1, h + 1, w)
    try:
        criterion(preds, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched target shape did not raise ValueError")

    # wh/offset L1 weights are applied: one unit of error -> 0.1 and 1.0.
    preds2 = {k: v.clone() for k, v in preds.items()}
    targets2 = {k: v.clone() for k, v in targets.items()}
    preds2["wh"][0, :, 1, 1] = 1.0
    targets2["wh"][0, :, 1, 1] = 0.0
    tgt_off = targets2["offset"].clone()
    preds2["offset"][0, :, 1, 1] = 1.0
    tgt_off[0, :, 1, 1] = 0.0
    targets2["offset"] = tgt_off
    weighted = criterion(preds2, targets2)
    two_units = 2.0  # sum of |1-0| over wh's two channels, one positive
    assert abs(float(weighted["wh"]) - two_units) < 1e-5
    assert abs(float(weighted["offset"]) - two_units) < 1e-5
    assert abs(float(weighted["loss"]) - (expected + 0.1 * two_units + 1.0 * two_units)) < 1e-4
    print("  penalty-reduced focal loss + weights + zero boxes ok")


def check_decode() -> None:
    h = w = 8
    heatmap = torch.full((1, 1, h, w), -10.0)
    heatmap[0, 0, 2, 3] = 5.0
    # A weaker neighbour inside the 3x3 window must be suppressed by NMS.
    heatmap[0, 0, 2, 4] = 4.0

    wh = torch.zeros(1, 2, h, w)
    wh[0, :, 2, 3] = torch.tensor([2.0, 1.0])
    offset = torch.zeros(1, 2, h, w)
    offset[0, :, 2, 3] = torch.tensor([0.5, 0.25])

    preds = decode_predictions(heatmap, wh, offset, k=10, score_thresh=0.05)
    assert len(preds) == 1
    det = preds[0]
    assert det.shape == (1, 5), det.shape  # neighbour suppressed

    # cx=(3+0.5)*4=14, cy=(2+0.25)*4=9, w=2*4=8, h=1*4=4; decode then applies
    # the train-fitted box calibration around the centre.
    bw, bh = 8.0 * BOX_W_SCALE, 4.0 * BOX_H_SCALE
    expected = torch.tensor(
        [14.0 - bw / 2, 9.0 - bh / 2, 14.0 + bw / 2, 9.0 + bh / 2, torch.sigmoid(torch.tensor(5.0))]
    )
    assert torch.allclose(det[0], expected, atol=1e-4), (det[0], expected)

    # Below-threshold maps yield an empty (0,5) tensor.
    empty = decode_predictions(torch.full((1, 1, 4, 4), -10.0), torch.zeros(1, 2, 4, 4), torch.zeros(1, 2, 4, 4))
    assert empty[0].shape == (0, 5)
    print("  decode_predictions (NMS + offset -> xyxy) ok")


def check_ap() -> None:
    # Perfect prediction -> AP 1.0 and P/R/F1 = 1.
    perfect = match_and_ap(
        [torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.9]])],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0]])],
    )
    assert abs(perfect["mAP"] - 1.0) < 1e-6, perfect
    assert abs(perfect["precision"] - 1.0) < 1e-6
    assert abs(perfect["recall"] - 1.0) < 1e-6
    assert abs(perfect["f1"] - 1.0) < 1e-6

    # Shifted box (IoU 0) -> AP 0, recall 0.
    shifted = match_and_ap(
        [torch.tensor([[100.0, 100.0, 110.0, 110.0, 0.9]])],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0]])],
    )
    assert abs(shifted["mAP"]) < 1e-9, shifted
    assert abs(shifted["recall"]) < 1e-9
    assert abs(shifted["precision"]) < 1e-9

    # Two GT, one prediction -> recall 0.5, P=1, AP = 51/101.
    partial = match_and_ap(
        [torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.9]])],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])],
    )
    assert abs(partial["recall"] - 0.5) < 1e-6, partial
    assert abs(partial["precision"] - 1.0) < 1e-6
    assert abs(partial["f1"] - 2.0 / 3.0) < 1e-6
    assert abs(partial["mAP"] - 51.0 / 101.0) < 1e-6, partial["mAP"]

    # IoU exactly at the threshold is a match (0.5 boundary box).
    boundary = match_and_ap(
        [torch.tensor([[0.0, 0.0, 10.0, 5.0, 0.9]])],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0]])],
    )
    assert abs(boundary["recall"] - 1.0) < 1e-6, boundary

    # Two images, one FP: precision drops but recall stays 1.
    fp_case = match_and_ap(
        [
            torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.9]]),
            torch.tensor([[0.0, 0.0, 10.0, 10.0, 0.9]]),
        ],
        [torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.zeros((0, 4))],
    )
    assert abs(fp_case["recall"] - 1.0) < 1e-6
    assert abs(fp_case["precision"] - 0.5) < 1e-6
    assert abs(fp_case["f1"] - 2.0 / 3.0) < 1e-6
    print("  match_and_ap: perfect / shifted / 1-of-2 GT / IoU boundary / FP ok")


def check_end_to_end() -> None:
    paths = build_fixture()

    out = Path("/tmp/augle_test_run")
    if out.exists():
        shutil.rmtree(out)

    metrics = train_module.main(
        [
            "--data-dir",
            str(paths["root"]),
            "--epochs",
            "2",
            "--img-size",
            "256",
            "--batch-size",
            "4",
            "--workers",
            "0",
            "--out",
            str(out),
            "--patience",
            "5",
            "--log-every",
            "2",
            "--seed",
            "7",
        ]
    )

    for name in ("metrics.json", "history.csv", "config.json", "best.pt", "last.pt"):
        assert (out / name).is_file(), f"missing artifact {name}"

    with (out / "metrics.json").open("r", encoding="utf-8") as fh:
        saved = json.load(fh)
    assert saved["config"]["epochs"] == 2
    assert saved["epochs_run"] == 2
    assert len(saved["history"]) == 2
    assert len(metrics["history"]) == 2
    for key in ("mAP@0.5", "precision", "recall", "f1", "val_loss"):
        assert key in saved["final"], key
    assert "circuit_board" in saved["per_class"]
    assert saved["param_count"] >= 3_000_000
    assert saved["test_time_ms_per_image"] > 0.0
    assert saved["best_epoch"] >= 1

    with (out / "history.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == [
        "epoch",
        "train_loss",
        "val_loss",
        "lr",
        "mAP@0.5",
        "precision",
        "recall",
        "f1",
        "time_s",
    ]
    assert len(rows) == 3  # header + 2 epochs

    # TensorBoard events were written (including the augmented image grid).
    events = list(out.glob("events.out.tfevents.*"))
    assert events, "no TensorBoard event file written"

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(out))
    acc.Reload()
    scalar_tags = acc.Tags()["scalars"]
    for tag in ("epoch/train_loss", "epoch/val_loss", "epoch/lr", "epoch/mAP@0.5"):
        assert tag in scalar_tags, f"missing scalar tag {tag}"
    assert "aug/train_batch" in acc.Tags()["images"], acc.Tags()["images"]
    assert len(acc.Images("aug/train_batch")) == 2, "expected one image grid per epoch"

    # --no-tensorboard must not write event files.
    out2 = Path("/tmp/augle_test_run_notb")
    if out2.exists():
        shutil.rmtree(out2)
    train_module.main(
        [
            "--data-dir",
            str(paths["root"]),
            "--epochs",
            "1",
            "--img-size",
            "128",
            "--batch-size",
            "4",
            "--workers",
            "0",
            "--out",
            str(out2),
            "--no-tensorboard",
        ]
    )
    assert not list(out2.glob("events.out.tfevents.*"))
    assert (out2 / "metrics.json").is_file()
    print("  2-epoch end-to-end run (metrics/checkpoints/tensorboard/no-tensorboard) ok")


def main() -> None:
    build_fixture()
    print("Synthetic fixture:", Path("/tmp/augle_fixture"))
    check_model()
    check_focal_loss()
    check_decode()
    check_ap()
    check_end_to_end()
    print("ALL TRAIN TESTS PASSED")


if __name__ == "__main__":
    main()
