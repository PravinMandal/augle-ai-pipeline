"""Measure single-image inference latency for the trained detector.

Protocol: batch 1, 3x384x384 input, four CPU threads, five warm-up passes then
thirty timed passes, plus the full decode. Reports the mean. Writes
audit/inference.json and demo/logs/08_inference.log.

Usage:
    python scripts/bench_inference.py [--run-dir runs/circuitnet]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train import CircuitNet, decode_predictions  # noqa: E402

REPEATS = 30
WARMUP = 5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="runs/circuitnet")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--img-size", type=int, default=384)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    ckpt_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best.pt"
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CircuitNet(num_classes=1)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    torch.set_num_threads(args.threads)
    tensor = torch.randn(1, 3, args.img_size, args.img_size)

    with torch.inference_mode():
        for _ in range(WARMUP):
            model(tensor)
        start = time.perf_counter()
        for _ in range(REPEATS):
            out = model(tensor)
            decode_predictions(out["heatmap"], out["wh"], out["offset"], k=100, score_thresh=0.05)
        elapsed = time.perf_counter() - start

    per_image = elapsed / REPEATS * 1000
    result = {
        "checkpoint": str(ckpt_path),
        "img_size": args.img_size,
        "batch_size": 1,
        "threads": args.threads,
        "warmup": WARMUP,
        "timed_repeats": REPEATS,
        "ms_per_image": round(per_image, 2),
        "fps": round(1000 / per_image, 1),
    }
    Path("audit").mkdir(exist_ok=True)
    Path("audit/inference.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    line = (
        f"$ python scripts/bench_inference.py\n"
        f"batch 1, {args.img_size}x{args.img_size}, {args.threads} threads, "
        f"{WARMUP} warm-up + {REPEATS} timed passes (forward + decode)\n"
        f"inference {result['ms_per_image']} ms/image ({result['fps']} images/s)"
    )
    Path("demo/logs").mkdir(parents=True, exist_ok=True)
    Path("demo/logs/08_inference.log").write_text(line + "\n", encoding="utf-8")
    print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
