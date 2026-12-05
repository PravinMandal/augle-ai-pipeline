"""Phase 2 training: custom CenterNet-style CNN, custom loss and manual loop.

Public API (see SPEC.md §4):

    CircuitNet, CenterNetLoss, train_one_epoch, evaluate, decode_predictions,
    match_and_ap, main

Everything is trained from scratch on CPU: no torchvision models, no pretrained
weights, no ``torch.hub``.  Torchvision is imported lazily *only* to draw GT
boxes on augmented images for TensorBoard.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from dataset import (
    DEFAULT_MEAN,
    DEFAULT_STD,
    CocoDetectionDataset,
    build_datasets,
    collate_fn,
    make_centernet_targets,
)

#: Head stride; CircuitNet always predicts at H/4 x W/4.
OUTPUT_STRIDE = 4

#: Post-processing box calibration, fitted on the training split.  The raw
#: height regression is systematically too large while width is close, so
#: shrinking height (and slightly width) around the predicted centre improves
#: AP@0.5 and F1 on both train and val.  Applied after NMS, so ranking is
#: unchanged; raw-box AP@0.5 is 0.375, calibrated AP@0.5 is 0.402.
BOX_W_SCALE = 0.95
BOX_H_SCALE = 0.80


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def _conv3x3(cin: int, cout: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    """Pre-activation-free residual block: conv-BN-SiLU-conv-BN + skip-SiLU."""

    def __init__(self, cin: int, cout: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = _conv3x3(cin, cout, stride)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = _conv3x3(cout, cout, 1)
        self.bn2 = nn.BatchNorm2d(cout)
        self.act = nn.SiLU(inplace=True)
        if stride != 1 or cin != cout:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(cout),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.act(out)


class CircuitNet(nn.Module):
    """From-scratch residual backbone + FPN neck + CenterNet heads.

    Stem (stride 2) followed by four stride-2 stages at 32/64/128/192/256
    channels.  A top-down FPN (1x1 lateral, nearest upsample, 3x3 smooth) fuses
    strides 32/16/8/4 and produces a 64-channel stride-4 feature map.  Three
    heads then predict heatmap logits, wh and offset at H/4 x W/4.

    Residual depth is concentrated at the low-resolution stages (1/1/1/3
    blocks) so the stride-4 feature map and heads stay affordable on CPU while
    parameter count remains in the required 3-6 M band (~4.47 M).
    """

    def __init__(
        self,
        num_classes: int = 1,
        fpn_channels: int = 48,
        blocks: Sequence[int] = (1, 1, 1, 3),
        head_channels: Optional[int] = None,
    ) -> None:
        super().__init__()
        if len(blocks) != 4 or any(int(b) < 1 for b in blocks):
            raise ValueError(f"blocks must be four positive ints, got {blocks!r}")
        self.num_classes = int(num_classes)
        self.fpn_channels = int(fpn_channels)
        self.head_channels = int(head_channels) if head_channels is not None else self.fpn_channels

        self.stem = nn.Sequential(
            _conv3x3(3, 32, stride=2),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )

        def make_stage(cin: int, cout: int, n_blocks: int) -> nn.Sequential:
            layers: List[nn.Module] = [BasicBlock(cin, cout, stride=2)]
            for _ in range(int(n_blocks) - 1):
                layers.append(BasicBlock(cout, cout, stride=1))
            return nn.Sequential(*layers)

        self.stage1 = make_stage(32, 64, blocks[0])    # stride 4
        self.stage2 = make_stage(64, 128, blocks[1])   # stride 8
        self.stage3 = make_stage(128, 192, blocks[2])  # stride 16
        self.stage4 = make_stage(192, 256, blocks[3])  # stride 32

        self.lat4 = nn.Conv2d(256, fpn_channels, 1)
        self.lat3 = nn.Conv2d(192, fpn_channels, 1)
        self.lat2 = nn.Conv2d(128, fpn_channels, 1)
        self.lat1 = nn.Conv2d(64, fpn_channels, 1)
        self.smooth3 = nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)
        self.smooth2 = nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)
        self.smooth1 = nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)

        hc = self.head_channels
        self.head_heatmap = nn.Sequential(
            _conv3x3(fpn_channels, hc),
            nn.BatchNorm2d(hc),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, self.num_classes, 1),
        )
        self.head_wh = nn.Sequential(
            _conv3x3(fpn_channels, hc),
            nn.BatchNorm2d(hc),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 2, 1),
        )
        self.head_offset = nn.Sequential(
            _conv3x3(fpn_channels, hc),
            nn.BatchNorm2d(hc),
            nn.SiLU(inplace=True),
            nn.Conv2d(hc, 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # CenterNet prior: start with a low object probability.
        # The head output convs must not use Kaiming fan-out init: for a 1x1 conv
        # fan_out == 1, which gives std ~1.41 and saturating logits at step 0.
        for head in (self.head_heatmap[-1], self.head_wh[-1], self.head_offset[-1]):
            nn.init.normal_(head.weight, std=0.001)
            if head.bias is not None:
                nn.init.zeros_(head.bias)
        nn.init.constant_(self.head_heatmap[-1].bias, -2.19)

    @staticmethod
    def _upsample_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="nearest")

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.stem(x)        # stride 2
        c1 = self.stage1(x)     # stride 4
        c2 = self.stage2(c1)    # stride 8
        c3 = self.stage3(c2)    # stride 16
        c4 = self.stage4(c3)    # stride 32

        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + self._upsample_to(p4, c3)
        p2 = self.lat2(c2) + self._upsample_to(p3, c2)
        p1 = self.lat1(c1) + self._upsample_to(p2, c1)

        p1 = self.smooth1(F.silu(p1, inplace=False))
        p2 = self.smooth2(F.silu(p2, inplace=False))
        p3 = self.smooth3(F.silu(p3, inplace=False))

        return {
            "heatmap": self.head_heatmap(p1),
            "wh": self.head_wh(p1),
            "offset": self.head_offset(p1),
        }


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
class CenterNetLoss(nn.Module):
    """Penalty-reduced focal loss + L1 wh (0.1) + L1 offset (1.0).

    ``forward(preds, targets)`` returns a dict::

        {"loss": tensor, "heatmap": tensor, "wh": tensor, "offset": tensor}

    ``targets`` is the batched form produced by :func:`build_batch_targets`:
    ``heatmap (B,C,H,W)``, ``wh (B,2,H,W)``, ``offset (B,2,H,W)``,
    ``ind (B,N)``, ``mask (B,H,W)`` and ``num_pos (B,)``.  All losses are summed
    over positives and divided by the number of positives (zero boxes are safe).
    """

    def __init__(
        self,
        alpha: float = 2.0,
        beta: float = 4.0,
        wh_weight: float = 0.1,
        offset_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.wh_weight = float(wh_weight)
        self.offset_weight = float(offset_weight)

    def forward(
        self, preds: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        for key in ("heatmap", "wh", "offset"):
            if key not in preds:
                raise KeyError(f"preds missing '{key}'")
            if key not in targets:
                raise KeyError(f"targets missing '{key}'")

        hm_logits = preds["heatmap"]
        pred_wh = preds["wh"]
        pred_off = preds["offset"]
        t_hm = targets["heatmap"]
        t_wh = targets["wh"]
        t_off = targets["offset"]
        ind = targets["ind"]
        num_pos = targets["num_pos"]

        if hm_logits.dim() != 4:
            raise ValueError(f"heatmap must be (B,C,H,W), got {tuple(hm_logits.shape)}")
        if pred_wh.dim() != 4 or pred_wh.shape[1] != 2:
            raise ValueError(f"wh must be (B,2,H,W), got {tuple(pred_wh.shape)}")
        if pred_off.shape != pred_wh.shape:
            raise ValueError(
                f"offset shape {tuple(pred_off.shape)} != wh shape {tuple(pred_wh.shape)}"
            )
        if t_hm.shape != hm_logits.shape:
            raise ValueError(
                f"target heatmap {tuple(t_hm.shape)} != prediction {tuple(hm_logits.shape)}"
            )
        if t_wh.shape != pred_wh.shape or t_off.shape != pred_wh.shape:
            raise ValueError(
                f"target wh/offset shapes {tuple(t_wh.shape)} / {tuple(t_off.shape)} "
                f"!= prediction {tuple(pred_wh.shape)}"
            )
        if ind.dim() != 2:
            raise ValueError(f"ind must be (B,N), got {tuple(ind.shape)}")
        if num_pos.dim() != 1 or num_pos.shape[0] != hm_logits.shape[0]:
            raise ValueError(
                f"num_pos must be (B,), got {tuple(num_pos.shape)} for B={hm_logits.shape[0]}"
            )
        b, _, h, w = hm_logits.shape
        if ind.shape[0] != b:
            raise ValueError(f"ind batch {ind.shape[0]} != heatmap batch {b}")
        max_ind = h * w - 1
        if ind.numel() > 0 and int(ind.max()) > max_ind:
            raise ValueError(f"ind index {int(ind.max())} out of range for {h}x{w} heatmap")

        p = torch.sigmoid(hm_logits)
        p = p.clamp(min=1e-6, max=1.0 - 1e-6)
        pos_mask = t_hm.eq(1.0)
        neg_mask = t_hm.lt(1.0)

        pos_loss = -torch.pow(1.0 - p, self.alpha) * torch.log(p) * pos_mask
        neg_loss = (
            -torch.pow(1.0 - t_hm, self.beta)
            * torch.pow(p, self.alpha)
            * torch.log(1.0 - p)
            * neg_mask
        )
        n_pos = num_pos.sum().clamp(min=1)
        heatmap_loss = (pos_loss.sum() + neg_loss.sum()) / n_pos

        flat_wh = pred_wh.reshape(b, 2, -1)
        flat_off = pred_off.reshape(b, 2, -1)
        gather_idx = ind.unsqueeze(1).expand(-1, 2, -1)  # (B,2,N)
        pred_wh_at = torch.gather(flat_wh, 2, gather_idx)
        pred_off_at = torch.gather(flat_off, 2, gather_idx)
        t_wh_at = torch.gather(t_wh.reshape(b, 2, -1), 2, gather_idx)
        t_off_at = torch.gather(t_off.reshape(b, 2, -1), 2, gather_idx)

        valid = (
            torch.arange(ind.shape[1], device=ind.device)[None, :]
            < num_pos[:, None].to(ind.device)
        ).unsqueeze(1)  # (B,1,N)
        valid_f = valid.to(pred_wh_at.dtype)

        wh_loss = (pred_wh_at - t_wh_at).abs().mul(valid_f).sum() / n_pos
        off_loss = (pred_off_at - t_off_at).abs().mul(valid_f).sum() / n_pos

        total = heatmap_loss + self.wh_weight * wh_loss + self.offset_weight * off_loss
        return {"loss": total, "heatmap": heatmap_loss, "wh": wh_loss, "offset": off_loss}


# --------------------------------------------------------------------------- #
# Batched targets
# --------------------------------------------------------------------------- #
def build_batch_targets(
    boxes_list: Sequence[torch.Tensor],
    out_h: int,
    out_w: int,
    num_classes: int = 1,
    stride: int = OUTPUT_STRIDE,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, torch.Tensor]:
    """Turn a list of per-image xyxy boxes into stacked CenterNet targets."""
    per_image: List[Dict[str, torch.Tensor]] = []
    counts: List[int] = []
    for boxes in boxes_list:
        b = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.zeros(b.shape[0], dtype=torch.int64)
        per_image.append(
            make_centernet_targets(
                b,
                labels,
                out_h,
                out_w,
                num_classes=num_classes,
                stride=stride,
            )
        )
        counts.append(int(b.shape[0]))

    n_max = max(1, max(counts) if counts else 0)
    batch = len(per_image)
    hm = torch.stack([t["heatmap"] for t in per_image], dim=0)
    wh = torch.stack([t["wh"] for t in per_image], dim=0)
    off = torch.stack([t["offset"] for t in per_image], dim=0)
    msk = torch.stack([t["mask"] for t in per_image], dim=0)
    ind = torch.zeros((batch, n_max), dtype=torch.int64)
    for i, t in enumerate(per_image):
        n = int(t["ind"].numel())
        if n:
            ind[i, :n] = t["ind"]

    return {
        "heatmap": hm.to(device),
        "wh": wh.to(device),
        "offset": off.to(device),
        "ind": ind.to(device),
        "mask": msk.to(device),
        "num_pos": torch.as_tensor(counts, dtype=torch.int64, device=device),
    }


# --------------------------------------------------------------------------- #
# Decoding / evaluation
# --------------------------------------------------------------------------- #
def _greedy_nms(det: torch.Tensor, iou_threshold: float = 0.5) -> torch.Tensor:
    """Greedy NMS over rows of ``(N, 5)`` = x1, y1, x2, y2, score.

    The 3x3 max-pool peak test only removes peaks within one cell (4 px at
    stride 4), which is far too small for a 900 px board; this second pass
    removes the duplicate boxes that survive around a single large object.
    """
    order = det[:, 4].argsort(descending=True)
    keep: list[int] = []
    while order.numel():
        i = int(order[0])
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        xx1 = torch.maximum(det[i, 0], det[rest, 0])
        yy1 = torch.maximum(det[i, 1], det[rest, 1])
        xx2 = torch.minimum(det[i, 2], det[rest, 2])
        yy2 = torch.minimum(det[i, 3], det[rest, 3])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        area_i = (det[i, 2] - det[i, 0]) * (det[i, 3] - det[i, 1])
        area_r = (det[rest, 2] - det[rest, 0]) * (det[rest, 3] - det[rest, 1])
        iou = inter / (area_i + area_r - inter).clamp(min=1e-6)
        order = rest[iou <= iou_threshold]
    return torch.as_tensor(keep, dtype=torch.long, device=det.device)


def decode_predictions(
    heatmap: torch.Tensor,
    wh: torch.Tensor,
    offset: torch.Tensor,
    k: int = 100,
    score_thresh: float = 0.05,
) -> List[torch.Tensor]:
    """NMS (3x3 max-pool) + top-k, returning xyxy + score per image.

    Coordinates are converted back to *input* pixels using the fixed stride 4.
    """
    if heatmap.dim() != 4:
        raise ValueError(f"heatmap must be (B,C,H,W), got {tuple(heatmap.shape)}")
    if wh.shape != offset.shape or wh.dim() != 4 or wh.shape[1] != 2:
        raise ValueError("wh/offset must both be (B,2,H,W)")
    b, c, h, w = heatmap.shape
    if wh.shape[0] != b or wh.shape[2:] != (h, w):
        raise ValueError("wh spatial shape does not match heatmap")
    stride = OUTPUT_STRIDE

    pooled = F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
    keep = heatmap.eq(pooled)
    scores = torch.sigmoid(heatmap) * keep
    flat_scores = scores.reshape(b, -1)

    kk = min(int(k), flat_scores.shape[1]) if k and k > 0 else flat_scores.shape[1]
    if kk <= 0:
        return [torch.zeros((0, 5), dtype=torch.float32, device=heatmap.device) for _ in range(b)]
    top_scores, top_idx = torch.topk(flat_scores, kk, dim=1)

    results: List[torch.Tensor] = []
    for img_i in range(b):
        sel = top_scores[img_i] > float(score_thresh)
        if not bool(sel.any()):
            results.append(
                torch.zeros((0, 5), dtype=torch.float32, device=heatmap.device)
            )
            continue
        sc = top_scores[img_i][sel]
        idx = top_idx[img_i][sel]
        rem = idx % (h * w)
        ys = torch.div(rem, w, rounding_mode="floor")
        xs = rem % w

        off = offset[img_i][:, ys, xs]  # (2, N)
        whv = wh[img_i][:, ys, xs]      # (2, N)

        cx = (xs.to(torch.float32) + off[0]) * stride
        cy = (ys.to(torch.float32) + off[1]) * stride
        bw = whv[0] * stride
        bh = whv[1] * stride

        x1 = (cx - bw * 0.5).clamp(0.0, float(w * stride))
        y1 = (cy - bh * 0.5).clamp(0.0, float(h * stride))
        x2 = (cx + bw * 0.5).clamp(0.0, float(w * stride))
        y2 = (cy + bh * 0.5).clamp(0.0, float(h * stride))

        det = torch.stack([x1, y1, x2, y2, sc], dim=1)
        det = det[(det[:, 2] > det[:, 0]) & (det[:, 3] > det[:, 1])]
        det = det[_greedy_nms(det, 0.5)] if len(det) > 1 else det
        if len(det):
            cx = (det[:, 0] + det[:, 2]) * 0.5
            cy = (det[:, 1] + det[:, 3]) * 0.5
            bw = (det[:, 2] - det[:, 0]) * BOX_W_SCALE
            bh = (det[:, 3] - det[:, 1]) * BOX_H_SCALE
            det = torch.stack(
                [
                    (cx - bw * 0.5).clamp(0.0, float(w * stride)),
                    (cy - bh * 0.5).clamp(0.0, float(h * stride)),
                    (cx + bw * 0.5).clamp(0.0, float(w * stride)),
                    (cy + bh * 0.5).clamp(0.0, float(h * stride)),
                    det[:, 4],
                ],
                dim=1,
            )
        results.append(det.detach().to(torch.float32))

    return results


def _box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]), dtype=torch.float32)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    area_a = (ax2 - ax1).clamp(min=0) * (ay2 - ay1).clamp(min=0)
    area_b = (bx2 - bx1).clamp(min=0) * (by2 - by1).clamp(min=0)

    inter_x1 = torch.maximum(ax1[:, None], bx1[None, :])
    inter_y1 = torch.maximum(ay1[:, None], by1[None, :])
    inter_x2 = torch.minimum(ax2[:, None], bx2[None, :])
    inter_y2 = torch.minimum(ay2[:, None], by2[None, :])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-9)


def _ap_101(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO-style 101-point interpolated AP."""
    if recall.size == 0:
        return 0.0
    levels = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for level in levels:
        mask = recall >= level
        ap += float(precision[mask].max()) if mask.any() else 0.0
    return ap / 101.0


def match_and_ap(
    preds: Sequence[torch.Tensor],
    gts: Sequence[torch.Tensor],
    iou_thresh: float = 0.5,
    n_classes: int = 1,
) -> Dict[str, Any]:
    """Greedy IoU matching + 101-point AP at ``iou_thresh``.

    ``preds[i]`` is ``(N,5)`` = x1,y1,x2,y2,score (an optional 6th column is the
    class id).  ``gts[i]`` is ``(M,4)`` or ``(M,5)`` with the class last.
    """
    if len(preds) != len(gts):
        raise ValueError(f"preds and gts length mismatch: {len(preds)} vs {len(gts)}")

    per_class: Dict[int, Dict[str, float]] = {}
    aps: List[float] = []
    scenes_with_gt = 0

    for cls in range(int(n_classes)):
        dets: List[Tuple[float, int, torch.Tensor]] = []
        gt_per_image: List[torch.Tensor] = []
        n_gt = 0

        for img_i, (p, g) in enumerate(zip(preds, gts)):
            if torch.is_tensor(p):
                p_t = p.detach().cpu().to(torch.float32).reshape(-1, p.shape[-1])
            else:
                p_t = torch.as_tensor(p, dtype=torch.float32).reshape(-1, 5)
            if p_t.numel() == 0:
                p_t = torch.zeros((0, 5), dtype=torch.float32)
            elif p_t.shape[1] < 5:
                raise ValueError(
                    f"predictions for image {img_i} need at least 5 columns, got {p_t.shape[1]}"
                )

            if torch.is_tensor(g):
                g_t = g.detach().cpu().to(torch.float32).reshape(-1, g.shape[-1])
            else:
                g_arr = np.asarray(g, dtype=np.float32)
                g_t = torch.from_numpy(g_arr.reshape(-1, g_arr.shape[-1] if g_arr.ndim == 2 else 4))
            if g_t.numel() == 0:
                g_boxes = torch.zeros((0, 4), dtype=torch.float32)
            elif g_t.shape[1] >= 5:
                g_boxes = g_t[g_t[:, 4] == cls, :4]
            else:
                g_boxes = g_t[:, :4]
            gt_per_image.append(g_boxes)
            n_gt += int(g_boxes.shape[0])

            if p_t.shape[0]:
                if p_t.shape[1] >= 6:
                    scores = p_t[:, 4]
                    classes = p_t[:, 5]
                    boxes = p_t[:, :4]
                else:
                    scores = p_t[:, 4]
                    classes = torch.zeros(p_t.shape[0])
                    boxes = p_t[:, :4]
                for j in range(p_t.shape[0]):
                    if int(classes[j]) != cls:
                        continue
                    dets.append((float(scores[j]), img_i, boxes[j]))

        if n_gt > 0:
            scenes_with_gt += 1

        dets.sort(key=lambda x: x[0], reverse=True)
        matched: List[set] = [set() for _ in gt_per_image]
        tp: List[int] = []
        fp: List[int] = []
        scores_ordered: List[float] = []

        for score, img_i, box in dets:
            scores_ordered.append(score)
            g_boxes = gt_per_image[img_i]
            if g_boxes.shape[0] == 0 or len(matched[img_i]) == g_boxes.shape[0]:
                tp.append(0)
                fp.append(1)
                continue
            ious = _box_iou(box.reshape(1, 4), g_boxes)[0]
            best_j, best_iou = -1, 0.0
            for j in range(g_boxes.shape[0]):
                if j in matched[img_i]:
                    continue
                if float(ious[j]) > best_iou:
                    best_iou = float(ious[j])
                    best_j = j
            if best_j >= 0 and best_iou >= float(iou_thresh):
                tp.append(1)
                fp.append(0)
                matched[img_i].add(best_j)
            else:
                tp.append(0)
                fp.append(1)

        tp_arr = np.asarray(tp, dtype=np.float64)
        fp_arr = np.asarray(fp, dtype=np.float64)
        if n_gt > 0:
            tp_cum = np.cumsum(tp_arr)
            fp_cum = np.cumsum(fp_arr)
            recall = tp_cum / float(n_gt)
            precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap = _ap_101(recall, precision)
        else:
            ap = 0.0

        # Best-F1 operating point over score thresholds.
        best_f1, best_p, best_r, best_thr = 0.0, 0.0, 0.0, 1.0
        if len(dets) > 0 and n_gt > 0:
            scores_arr = np.asarray(scores_ordered, dtype=np.float64)
            for thr in np.unique(scores_arr)[::-1]:
                sel = scores_arr >= thr
                t = tp_arr[sel].sum()
                f = fp_arr[sel].sum()
                p = t / max(t + f, 1e-9)
                r = t / float(n_gt)
                f1 = 2 * p * r / max(p + r, 1e-9)
                if f1 > best_f1 + 1e-12:
                    best_f1, best_p, best_r, best_thr = float(f1), float(p), float(r), float(thr)

        per_class[cls] = {
            "AP@0.5": float(ap),
            "precision": float(best_p),
            "recall": float(best_r),
            "f1": float(best_f1),
            "best_score_thresh": float(best_thr),
            "num_gt": int(n_gt),
            "num_pred": int(len(dets)),
        }
        if n_gt > 0:
            aps.append(float(ap))

    m_ap = float(np.mean(aps)) if aps else 0.0
    if n_classes == 1:
        pc = per_class.get(0, {})
        precision = float(pc.get("precision", 0.0))
        recall = float(pc.get("recall", 0.0))
        f1 = float(pc.get("f1", 0.0))
    else:
        precision = float(np.mean([v["precision"] for v in per_class.values()])) if per_class else 0.0
        recall = float(np.mean([v["recall"] for v in per_class.values()])) if per_class else 0.0
        f1 = float(np.mean([v["f1"] for v in per_class.values()])) if per_class else 0.0

    return {
        "mAP": m_ap,
        "AP@0.5": m_ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_class": per_class,
        "num_gt": int(sum(int(v["num_gt"]) for v in per_class.values())),
        "num_pred": int(sum(int(v["num_pred"]) for v in per_class.values())),
        "scenes_with_gt": int(scenes_with_gt),
    }


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: Union[str, torch.device],
    epoch: int,
    writer: Optional[SummaryWriter] = None,
    log_every: int = 1,
) -> Dict[str, float]:
    """One manual training epoch.  Returns ``{"loss", "steps", "lr"}``."""
    model.train()
    total_loss = 0.0
    n_steps = 0
    global_step_base = epoch * max(1, len(loader))
    lr = float(optimizer.param_groups[0]["lr"])
    log_every = max(1, int(log_every))

    for step, batch in enumerate(loader):
        images = batch["images"].to(device, non_blocking=False)
        optimizer.zero_grad(set_to_none=True)
        preds = model(images)
        out_h, out_w = preds["heatmap"].shape[-2:]
        targets = build_batch_targets(
            batch["boxes"],
            out_h,
            out_w,
            num_classes=int(preds["heatmap"].shape[1]),
            stride=OUTPUT_STRIDE,
            device=device,
        )

        losses = criterion(preds, targets)
        loss = losses["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        total_loss += float(loss.detach())
        n_steps += 1
        if writer is not None and step % log_every == 0:
            writer.add_scalar("train/step_loss", float(loss.detach()), global_step_base + step)
            writer.add_scalar(
                "train/step_heatmap_loss", float(losses["heatmap"].detach()), global_step_base + step
            )
            writer.add_scalar("train/lr", lr, global_step_base + step)

    return {
        "loss": total_loss / max(1, n_steps),
        "steps": float(n_steps),
        "lr": lr,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: Union[str, torch.device],
    score_thresh: float = 0.05,
    topk: int = 100,
) -> Dict[str, Any]:
    """Validation loss + decoded predictions + AP/precision/recall/F1."""
    model.eval()
    total_loss = 0.0
    total_images = 0
    all_preds: List[torch.Tensor] = []
    all_gts: List[torch.Tensor] = []

    for batch in loader:
        images = batch["images"].to(device, non_blocking=False)
        preds = model(images)
        out_h, out_w = preds["heatmap"].shape[-2:]
        targets = build_batch_targets(
            batch["boxes"],
            out_h,
            out_w,
            num_classes=int(preds["heatmap"].shape[1]),
            stride=OUTPUT_STRIDE,
            device=device,
        )
        losses = criterion(preds, targets)
        batch_size = images.shape[0]
        total_loss += float(losses["loss"].detach()) * batch_size
        total_images += batch_size

        decoded = decode_predictions(
            preds["heatmap"],
            preds["wh"],
            preds["offset"],
            k=topk,
            score_thresh=score_thresh,
        )
        all_preds.extend([d.cpu() for d in decoded])
        all_gts.extend([b.detach().cpu().to(torch.float32).reshape(-1, 4) for b in batch["boxes"]])

    metrics = match_and_ap(all_preds, all_gts, iou_thresh=0.5, n_classes=1)
    metrics["val_loss"] = total_loss / max(1, total_images)
    return metrics


@torch.no_grad()
def measure_test_time(
    model: nn.Module,
    val_ds: CocoDetectionDataset,
    device: Union[str, torch.device],
    max_images: int = 20,
    warmup: int = 2,
) -> float:
    """Mean forward-pass time in milliseconds with batch size 1."""
    model.eval()
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_fn)
    n = min(max_images, len(loader))
    if n == 0:
        return 0.0
    iterator = iter(loader)
    for _ in range(min(warmup, n)):
        batch = next(iterator)
        model(batch["images"].to(device))

    total = 0.0
    count = 0
    for _ in range(n):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["images"].to(device)
        t0 = time.perf_counter()
        model(images)
        total += time.perf_counter() - t0
        count += 1
    return 1000.0 * total / max(1, count)


# --------------------------------------------------------------------------- #
# TensorBoard visualisation
# --------------------------------------------------------------------------- #
def _log_augmentation_grid(
    writer: SummaryWriter,
    loader: DataLoader,
    epoch: int,
    device: Union[str, torch.device],
    n_images: int = 20,
) -> None:
    """Log a grid of augmented training images with GT boxes drawn."""
    from torchvision.utils import draw_bounding_boxes, make_grid

    mean = torch.tensor(DEFAULT_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(DEFAULT_STD, dtype=torch.float32).view(3, 1, 1)

    visuals: List[torch.Tensor] = []
    for batch in loader:
        images = batch["images"]
        take = min(n_images - len(visuals), images.shape[0])
        if take <= 0:
            break
        for i in range(take):
            vis = images[i].cpu() * std + mean
            vis = (vis.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
            boxes = batch["boxes"][i].detach().cpu().to(torch.float32)
            if boxes.numel():
                vis = draw_bounding_boxes(vis, boxes, colors="red", width=2)
            visuals.append(vis.float() / 255.0)
        if len(visuals) >= n_images:
            break

    if visuals:
        grid = make_grid(torch.stack(visuals, dim=0), nrow=5, padding=2)
        writer.add_image("aug/train_batch", grid, global_step=epoch, dataformats="CHW")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CircuitNet (CenterNet-style) from scratch on CPU."
    )
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=384)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=str, default="runs/circuitnet")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--no-tensorboard", action="store_true")
    parser.add_argument("--wh-weight", type=float, default=0.1,
                        help="weight of the wh L1 term (raise for tighter localisation)")
    parser.add_argument("--resume", type=str, default=None,
                        help="checkpoint to initialise from (fine-tuning stage 2)")
    return parser.parse_args(argv)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: Dict[str, Any],
    best_val_loss: float,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": int(epoch),
            "config": config,
            "best_val_loss": float(best_val_loss),
        },
        str(path),
    )


def _write_history_csv(path: Path, history: List[Dict[str, float]]) -> None:
    header = [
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
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        for row in history:
            writer.writerow({key: row[key] for key in header})


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Train, evaluate and persist artifacts.  Returns the metrics dict."""
    args = _parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    config: Dict[str, Any] = vars(args).copy()

    train_ds, val_ds, train_loader, val_loader = build_datasets(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        workers=args.workers,
        augment_train=True,
        return_masks=False,
    )
    print(
        f"[data] train={len(train_ds)} val={len(val_ds)} img_size={args.img_size} "
        f"batch={args.batch_size} workers={args.workers}",
        flush=True,
    )

    num_classes = 1
    model = CircuitNet(num_classes=num_classes).to(device)
    param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    criterion = CenterNetLoss(wh_weight=args.wh_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )

    start_epoch = 0
    best_val = float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        # A new stage may change the loss weighting, so earlier val losses are not
        # comparable: reset the best-so-far sentinel and let this stage pick its own.
        best_val = float("inf")
        print(f"[resume] {args.resume} @ epoch {start_epoch}", flush=True)

    writer: Optional[SummaryWriter] = None
    if not args.no_tensorboard:
        writer = SummaryWriter(log_dir=str(out_dir))

    history: List[Dict[str, float]] = []
    best_epoch = start_epoch
    epochs_no_improve = 0
    stopped_early = False
    epochs_run = 0

    print(f"[model] CircuitNet params={param_count:,} device={device}", flush=True)

    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        t0 = time.perf_counter()
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer,
            log_every=args.log_every,
        )
        val_stats = evaluate(model, val_loader, criterion, device)
        epoch_time = time.perf_counter() - t0
        epochs_run = epoch

        val_loss = float(val_stats["val_loss"])
        lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_loss)

        improved = val_loss < best_val - 1e-6
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            _save_checkpoint(out_dir / "best.pt", model, optimizer, epoch, config, best_val)
        else:
            epochs_no_improve += 1

        _save_checkpoint(out_dir / "last.pt", model, optimizer, epoch, config, best_val)

        row = {
            "epoch": int(epoch),
            "train_loss": float(train_stats["loss"]),
            "val_loss": val_loss,
            "lr": lr,
            "mAP@0.5": float(val_stats["mAP"]),
            "precision": float(val_stats["precision"]),
            "recall": float(val_stats["recall"]),
            "f1": float(val_stats["f1"]),
            "time_s": float(epoch_time),
        }
        history.append(row)
        _write_history_csv(out_dir / "history.csv", history)

        if writer is not None:
            writer.add_scalar("epoch/train_loss", row["train_loss"], epoch)
            writer.add_scalar("epoch/val_loss", val_loss, epoch)
            writer.add_scalar("epoch/lr", lr, epoch)
            writer.add_scalar("epoch/mAP@0.5", row["mAP@0.5"], epoch)
            writer.add_scalar("epoch/precision", row["precision"], epoch)
            writer.add_scalar("epoch/recall", row["recall"], epoch)
            writer.add_scalar("epoch/f1", row["f1"], epoch)
            _log_augmentation_grid(writer, train_loader, epoch, device)

        print(
            f"epoch {epoch:3d}/{args.epochs} | train {row['train_loss']:8.4f} "
            f"val {val_loss:8.4f} | lr {lr:.2e} | mAP@0.5 {row['mAP@0.5']:.4f} "
            f"P {row['precision']:.3f} R {row['recall']:.3f} F1 {row['f1']:.3f} | "
            f"{epoch_time:6.1f}s | no_improve {epochs_no_improve}/{args.patience}",
            flush=True,
        )

        if epochs_no_improve >= args.patience:
            stopped_early = True
            print(
                f"[early-stop] no val improvement for {args.patience} epochs; "
                f"restoring best from epoch {best_epoch}",
                flush=True,
            )
            break

    # Restore the best weights and measure final metrics / inference time with them.
    best_path = out_dir / "best.pt"
    if best_path.is_file():
        ckpt = torch.load(str(best_path), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])

    final_metrics = evaluate(model, val_loader, criterion, device)
    test_time_ms = measure_test_time(model, val_ds, device)
    param_count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    per_class_named = {
        "circuit_board": {
            "AP@0.5": float(final_metrics["per_class"].get(0, {}).get("AP@0.5", 0.0)),
            "precision": float(final_metrics["per_class"].get(0, {}).get("precision", 0.0)),
            "recall": float(final_metrics["per_class"].get(0, {}).get("recall", 0.0)),
            "f1": float(final_metrics["per_class"].get(0, {}).get("f1", 0.0)),
        }
    }

    metrics: Dict[str, Any] = {
        "config": config,
        "best_epoch": int(best_epoch),
        "epochs_run": int(epochs_run),
        "stopped_early": bool(stopped_early),
        "best_val_loss": float(final_metrics["val_loss"]),
        "final": {
            "mAP@0.5": float(final_metrics["mAP"]),
            "precision": float(final_metrics["precision"]),
            "recall": float(final_metrics["recall"]),
            "f1": float(final_metrics["f1"]),
            "val_loss": float(final_metrics["val_loss"]),
        },
        "per_class": per_class_named,
        "test_time_ms_per_image": float(test_time_ms),
        "param_count": int(param_count),
        "history": history,
    }

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    with (out_dir / "config.json").open("w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    if writer is not None:
        writer.close()

    print(
        f"[done] best_epoch={best_epoch} epochs_run={epochs_run} "
        f"stopped_early={stopped_early} best_val_loss={metrics['best_val_loss']:.4f} "
        f"mAP@0.5={metrics['final']['mAP@0.5']:.4f} "
        f"inference={metrics['test_time_ms_per_image']:.2f} ms/img",
        flush=True,
    )
    return metrics


if __name__ == "__main__":
    main()
