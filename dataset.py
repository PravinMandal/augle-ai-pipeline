"""Phase 2 data pipeline: OpenCV preprocessing, augmentation and CenterNet targets.

Public API (see SPEC.md §3):

    CocoDetectionDataset, build_datasets, collate_fn, make_centernet_targets,
    letterbox, affine_matrix, transform_image, transform_boxes, transform_mask

Design notes
------------
* Images are decoded with :func:`cv2.imdecode` (never silently skipped) and EXIF
  orientation is applied before anything else.
* All augmentation happens on the BGR uint8 image at (cached) native resolution,
  in the order required by the spec: hflip -> affine -> colour jitter ->
  blur/noise -> letterbox.  The affine matrix is shared by image, mask and boxes.
* Determinism: every sample draws from ``np.random.default_rng(seed + index)``.
  ``augment=False`` never touches the RNG and is a pure deterministic letterbox.
* A bounded, per-process LRU cache stores decoded images downscaled so that their
  long side is at most ``max(512, 2 * img_size)`` (capped at 1024 px).  With the
  200-image corpus this keeps memory well below the 3 GB budget while removing
  repeated JPEG decodes.
"""

from __future__ import annotations

import io
import json
import logging
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import pycocotools.mask as mask_utils

LOGGER = logging.getLogger(__name__)

DEFAULT_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)  # ImageNet, RGB
DEFAULT_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_PAD_VALUE = 114

#: Soft cap for the per-process decoded-image cache.
DEFAULT_CACHE_BYTES = 256 * 1024 * 1024


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _as_hw(size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    """Normalise ``size`` to ``(height, width)``."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"size must be an int or (h, w), got {size!r}")
        h, w = int(size[0]), int(size[1])
    else:
        h = w = int(size)
    if h <= 0 or w <= 0:
        raise ValueError(f"size must be positive, got {(h, w)}")
    return h, w


def _resize_flags(scale: float) -> int:
    """INTER_AREA when shrinking (the common 2048 -> 384 case), else linear."""
    return cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR


class _LRUCache:
    """Byte-bounded LRU cache for decoded images."""

    def __init__(self, max_bytes: int = DEFAULT_CACHE_BYTES) -> None:
        self.max_bytes = int(max_bytes)
        self._data: "OrderedDict[int, Dict[str, Any]]" = OrderedDict()
        self._bytes = 0

    def get(self, key: int) -> Optional[Dict[str, Any]]:
        item = self._data.get(key)
        if item is not None:
            self._data.move_to_end(key)
            return item["value"]
        return None

    def put(self, key: int, value: Dict[str, Any], nbytes: int) -> None:
        if self.max_bytes <= 0 or nbytes > self.max_bytes:
            return
        if key in self._data:
            self._bytes -= self._data[key]["nbytes"]
            del self._data[key]
        self._data[key] = {"value": value, "nbytes": nbytes}
        self._bytes += nbytes
        while self._bytes > self.max_bytes and self._data:
            _, old = self._data.popitem(last=False)
            self._bytes -= old["nbytes"]

    def clear(self) -> None:
        self._data.clear()
        self._bytes = 0


# --------------------------------------------------------------------------- #
# EXIF handling (decode with OpenCV, orient with the EXIF tag)
# --------------------------------------------------------------------------- #
def _read_exif_orientation(buf: bytes) -> int:
    try:
        from PIL import Image  # Pillow ships with torchvision

        with Image.open(io.BytesIO(buf)) as im:
            exif = im.getexif()
            return int(exif.get(0x0112, 1))
    except Exception:  # pragma: no cover - malformed EXIF must not kill training
        return 1


def _apply_exif_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    """Apply the eight EXIF orientation cases to a BGR uint8 array."""
    if orientation == 2:
        return cv2.flip(img, 1)
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(img, 0)
    if orientation == 5:  # transpose over the main diagonal
        return np.ascontiguousarray(img.transpose(1, 0, 2))
    if orientation == 6:  # rotate 90 clockwise
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:  # transpose over the anti-diagonal
        return np.ascontiguousarray(cv2.flip(img.transpose(1, 0, 2), -1))
    if orientation == 8:  # rotate 90 counter-clockwise
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def decode_image(path: Union[str, Path]) -> np.ndarray:
    """Decode a JPEG/PNG with OpenCV, honouring EXIF orientation.

    Raises
    ------
    RuntimeError
        If the file cannot be decoded; corrupt images are never skipped silently.
    """
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.size == 0:
        raise RuntimeError(f"empty image file: {path}")
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(
            f"OpenCV could not decode image: {path} "
            f"({raw.size} bytes read). Check the file is a valid image."
        )
    orientation = _read_exif_orientation(raw.tobytes())
    if orientation != 1:
        img = _apply_exif_orientation(img, orientation)
    return np.ascontiguousarray(img)


# --------------------------------------------------------------------------- #
# Geometry primitives
# --------------------------------------------------------------------------- #
def letterbox(
    img_bgr: np.ndarray,
    new_size: Union[int, Sequence[int]],
    pad_value: int = DEFAULT_PAD_VALUE,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Aspect-preserving resize + centre pad to ``new_size``.

    Parameters
    ----------
    img_bgr:
        HxWx3 image (uint8 or float).
    new_size:
        Target size as ``int`` or ``(height, width)``.
    pad_value:
        Constant fill.  For float images values > 1 are interpreted as 0-255 and
        divided by 255 so ``pad_value=114`` pads with 114/255 in both dtypes.

    Returns
    -------
    (img, scale, (pad_x, pad_y))
        ``img`` is the letterboxed canvas, ``scale`` the resize factor applied to
        the content, and ``pad_x``/``pad_y`` the top-left padding in pixels.
    """
    if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got {img_bgr.shape}")
    new_h, new_w = _as_hw(new_size)
    h, w = img_bgr.shape[:2]

    scale = min(new_h / h, new_w / w)
    resized_w = max(1, int(round(w * scale)))
    resized_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img_bgr, (resized_w, resized_h), interpolation=_resize_flags(scale))

    pad_x = (new_w - resized_w) // 2
    pad_y = (new_h - resized_h) // 2

    if np.issubdtype(img_bgr.dtype, np.floating):
        fill = float(pad_value) / 255.0 if pad_value > 1.0 else float(pad_value)
        canvas = np.full((new_h, new_w, 3), fill, dtype=img_bgr.dtype)
    else:
        canvas = np.full((new_h, new_w, 3), int(pad_value), dtype=img_bgr.dtype)
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
    return canvas, float(scale), (int(pad_x), int(pad_y))


def affine_matrix(
    angle: float,
    scale: float,
    tx: float,
    ty: float,
    shear: float,
    center: Tuple[float, float],
) -> np.ndarray:
    """Build a 2x3 rotation+scale+shear (degrees) + translation matrix.

    The transform is applied around ``center`` and the centring translation is
    compensated so the final translation is exactly ``(tx, ty)``.
    """
    cx, cy = float(center[0]), float(center[1])
    rad = math.radians(float(angle))
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    s = float(scale)

    # Rotation + scale (OpenCV's positive-angle convention) composed with shear.
    rot = s * np.array([[cos_a, sin_a], [-sin_a, cos_a]], dtype=np.float64)
    k = math.tan(math.radians(float(shear)))
    shear_m = np.array([[1.0, k], [0.0, 1.0]], dtype=np.float64)
    lin = shear_m @ rot  # 2x2 linear part

    m = np.zeros((2, 3), dtype=np.float64)
    m[:, :2] = lin
    m[0, 2] = cx + float(tx) - (lin[0, 0] * cx + lin[0, 1] * cy)
    m[1, 2] = cy + float(ty) - (lin[1, 0] * cx + lin[1, 1] * cy)
    return m.astype(np.float32)


def transform_image(
    img_bgr: np.ndarray,
    M: np.ndarray,
    out_size: Union[int, Sequence[int]],
) -> np.ndarray:
    """Warp an image with a 2x3 matrix onto an ``out_size`` canvas."""
    out_h, out_w = _as_hw(out_size)
    return cv2.warpAffine(
        img_bgr,
        np.asarray(M, dtype=np.float32),
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(DEFAULT_PAD_VALUE, DEFAULT_PAD_VALUE, DEFAULT_PAD_VALUE),
    )


def transform_mask(
    mask_u8: np.ndarray,
    M: np.ndarray,
    out_size: Union[int, Sequence[int]],
) -> np.ndarray:
    """Warp a uint8 mask with the *same* matrix using nearest-neighbour."""
    out_h, out_w = _as_hw(out_size)
    return cv2.warpAffine(
        mask_u8,
        np.asarray(M, dtype=np.float32),
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def transform_boxes(
    boxes_xyxy: np.ndarray,
    M: np.ndarray,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    """Transform xyxy boxes by ``M``, re-axis-align and clip to ``[0, out_w/h]``.

    All four corners are transformed; the result is the axis-aligned bounding box
    of those corners, clipped to the canvas.  Invalid (zero-area) rows are kept
    here and filtered by the caller so box/annotation indexing stays aligned.
    """
    boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    if boxes.shape[0] == 0:
        return boxes.reshape(0, 4).copy()

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    corners = np.stack(
        [
            np.stack([x1, y1], axis=1),
            np.stack([x2, y1], axis=1),
            np.stack([x2, y2], axis=1),
            np.stack([x1, y2], axis=1),
        ],
        axis=1,
    )  # (N, 4, 2)
    ones = np.ones((corners.shape[0], corners.shape[1], 1), dtype=np.float32)
    pts = np.concatenate([corners, ones], axis=2)  # (N, 4, 3)
    m = np.asarray(M, dtype=np.float32)
    out = pts @ m.T  # (N, 4, 2)

    xmin = out[..., 0].min(axis=1)
    ymin = out[..., 1].min(axis=1)
    xmax = out[..., 0].max(axis=1)
    ymax = out[..., 1].max(axis=1)

    xmin = np.clip(xmin, 0.0, float(out_w))
    xmax = np.clip(xmax, 0.0, float(out_w))
    ymin = np.clip(ymin, 0.0, float(out_h))
    ymax = np.clip(ymax, 0.0, float(out_h))
    return np.stack([xmin, ymin, xmax, ymax], axis=1).astype(np.float32)


# --------------------------------------------------------------------------- #
# CenterNet target generation
# --------------------------------------------------------------------------- #
def gaussian_radius(det_size: Tuple[float, float], min_overlap: float = 0.7) -> float:
    """Radius of the Gaussian that keeps IoU >= ``min_overlap`` (CenterNet paper)."""
    height, width = float(det_size[0]), float(det_size[1])
    if height <= 0 or width <= 0:
        return 0.0
    a1, b1 = 1.0, height + width
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 * b1 - 4 * a1 * c1))
    r1 = (b1 + sq1) / 2.0

    a2, b2 = 4.0, 2.0 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = math.sqrt(max(0.0, b2 * b2 - 4 * a2 * c2))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = math.sqrt(max(0.0, b3 * b3 - 4 * a3 * c3))
    r3 = (b3 + sq3) / 2.0

    return max(0.0, min(r1, r2, r3))


def _draw_gaussian(heatmap: np.ndarray, center: Tuple[int, int], radius: int) -> None:
    """Max-combine a 2D Gaussian peak into ``heatmap`` (H, W)."""
    ci, cj = int(center[0]), int(center[1])
    out_h, out_w = heatmap.shape
    if not (0 <= ci < out_h and 0 <= cj < out_w):
        return
    radius = max(0, int(radius))
    diameter = 2 * radius + 1
    sigma = diameter / 6.0
    ys, xs = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    gaussian = np.exp(-(xs * xs + ys * ys) / (2.0 * sigma * sigma)).astype(np.float32)

    left = min(cj, radius)
    right = min(out_w - cj - 1, radius)
    top = min(ci, radius)
    bottom = min(out_h - ci - 1, radius)
    patch = gaussian[
        radius - top : radius + bottom + 1,
        radius - left : radius + right + 1,
    ]
    region = heatmap[ci - top : ci + bottom + 1, cj - left : cj + right + 1]
    np.maximum(region, patch, out=region)


def make_centernet_targets(
    boxes: Union[np.ndarray, torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor, Sequence[int]],
    out_h: int,
    out_w: int,
    num_classes: int = 1,
    stride: int = 4,
    min_overlap: float = 0.7,
) -> Dict[str, torch.Tensor]:
    """Build CenterNet heatmap / wh / offset targets for one image.

    ``boxes`` are xyxy in input pixels; ``out_h``/``out_w`` are the head
    resolution.  ``wh`` is stored in output-cell units and ``offset`` is the
    fractional part of the centre cell.
    """
    if isinstance(boxes, torch.Tensor):
        boxes_np = boxes.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        boxes_np = np.asarray(boxes, dtype=np.float32)
    boxes_np = boxes_np.reshape(-1, 4)
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy().astype(np.int64, copy=False)
    else:
        labels_np = np.asarray(labels, dtype=np.int64).reshape(-1)
    if labels_np.shape[0] != boxes_np.shape[0]:
        raise ValueError(
            f"boxes and labels length mismatch: {boxes_np.shape[0]} vs {labels_np.shape[0]}"
        )
    if out_h <= 0 or out_w <= 0:
        raise ValueError(f"invalid output size {(out_h, out_w)}")

    heatmap = np.zeros((num_classes, out_h, out_w), dtype=np.float32)
    wh = np.zeros((2, out_h, out_w), dtype=np.float32)
    offset = np.zeros((2, out_h, out_w), dtype=np.float32)
    mask = np.zeros((out_h, out_w), dtype=np.float32)
    inds: List[int] = []

    for box, label in zip(boxes_np, labels_np):
        x1, y1, x2, y2 = (float(v) for v in box)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0.0 or bh <= 0.0:
            continue

        cx = (x1 + x2) * 0.5 / stride
        cy = (y1 + y2) * 0.5 / stride
        cj = int(math.floor(cx))
        ci = int(math.floor(cy))
        cj = min(max(cj, 0), out_w - 1)
        ci = min(max(ci, 0), out_h - 1)
        cls = min(max(int(label), 0), num_classes - 1)

        w_cells = bw / stride
        h_cells = bh / stride
        radius = int(gaussian_radius((h_cells, w_cells), min_overlap))

        _draw_gaussian(heatmap[cls], (ci, cj), radius)
        wh[:, ci, cj] = (w_cells, h_cells)
        # Keep the offset inside [0, 1) even for boxes whose centre was clamped.
        offset[:, ci, cj] = (
            float(np.clip(cx - cj, 0.0, 1.0 - 1e-6)),
            float(np.clip(cy - ci, 0.0, 1.0 - 1e-6)),
        )
        mask[ci, cj] = 1.0
        inds.append(ci * out_w + cj)

    return {
        "heatmap": torch.from_numpy(heatmap),
        "wh": torch.from_numpy(wh),
        "offset": torch.from_numpy(offset),
        "ind": torch.as_tensor(inds, dtype=torch.int64),
        "mask": torch.from_numpy(mask),
    }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class CocoDetectionDataset(Dataset):
    """Single-class COCO detection dataset for CenterNet training.

    Parameters
    ----------
    annotations_file:
        Path to an ``instances_*.json`` COCO file.
    images_dir:
        Directory containing the image files referenced by ``file_name``.
    img_size:
        Square network input size.
    augment:
        Enable the random augmentation pipeline (disabled for validation).
    return_masks:
        Also return the union instance mask (unused by the CenterNet loss, handy
        for visualisation and tests).
    seed:
        Base RNG seed; sample ``i`` uses ``default_rng(seed + i)``.
    min_box_area:
        Boxes smaller than this area (in final input pixels) are dropped.
    """

    def __init__(
        self,
        annotations_file: Union[str, Path],
        images_dir: Union[str, Path],
        img_size: int = 384,
        augment: bool = False,
        return_masks: bool = False,
        seed: int = 42,
        min_box_area: float = 16.0,
    ) -> None:
        self.annotations_file = Path(annotations_file)
        self.images_dir = Path(images_dir)
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.return_masks = bool(return_masks)
        self.seed = int(seed)
        self.min_box_area = float(min_box_area)
        #: Advanced by ``train.py`` once per epoch so augmentation differs between
        #: epochs while staying reproducible for a given (seed, epoch, index).
        self.epoch = 0

        if not self.annotations_file.is_file():
            raise FileNotFoundError(
                f"annotations file not found: {self.annotations_file}. "
                "Run Phase 1 (collect_and_annotate.py) first."
            )
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"images directory not found: {self.images_dir}")

        with self.annotations_file.open("r", encoding="utf-8") as fh:
            coco = json.load(fh)
        if "images" not in coco or "annotations" not in coco:
            raise ValueError(
                f"{self.annotations_file} is not a COCO detection file "
                "(missing 'images' or 'annotations')."
            )

        self.images: List[Dict[str, Any]] = sorted(
            coco["images"], key=lambda r: int(r["id"])
        )
        self._anns: Dict[int, List[Dict[str, Any]]] = {int(im["id"]): [] for im in self.images}
        skipped_crowd = 0
        for ann in coco["annotations"]:
            image_id = int(ann["image_id"])
            if image_id not in self._anns:
                continue  # annotation for an image not listed in this split
            if int(ann.get("iscrowd", 0)) == 1:
                skipped_crowd += 1
                continue
            self._anns[image_id].append(ann)
        if skipped_crowd:
            LOGGER.info("Skipped %d crowd annotations in %s", skipped_crowd, self.annotations_file)

        # Cache decoded images downscaled enough to stay inside the memory budget.
        self._cache_side = min(1024, max(512, self.img_size * 2))
        self._cache = _LRUCache(DEFAULT_CACHE_BYTES)
        self._warned_no_cache = False

    # -- internals --------------------------------------------------------- #
    def set_epoch(self, epoch: int) -> None:
        """Advance the augmentation stream (call once per training epoch)."""
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.images)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{self.__class__.__name__}(n={len(self)}, img_size={self.img_size}, "
            f"augment={self.augment}, masks={self.return_masks})"
        )

    def _resolve_path(self, file_name: str) -> Path:
        direct = Path(file_name)
        if direct.is_file():
            return direct
        candidates = [
            self.images_dir / file_name,
            self.images_dir.parent / file_name,
            self.images_dir.parent.parent / file_name,
            self.images_dir.parent.parent.parent / file_name,
        ]
        for path in candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(
            f"image listed in annotations is missing: {self.images_dir / file_name} "
            f"(also tried {len(candidates) - 1} alternate roots). "
            "Re-run the download step or fix file_name in the COCO JSON."
        )

    def _build_mask(self, anns: Sequence[Dict[str, Any]], h: int, w: int) -> np.ndarray:
        union = np.zeros((h, w), dtype=np.uint8)
        for ann in anns:
            seg = ann.get("segmentation")
            decoded: Optional[np.ndarray] = None
            if isinstance(seg, dict) and "counts" in seg:
                counts = seg["counts"]
                rle = {
                    "size": list(seg.get("size", [h, w])),
                    "counts": counts.encode("ascii") if isinstance(counts, str) else counts,
                }
                try:
                    decoded = mask_utils.decode(rle)
                except Exception as exc:  # pragma: no cover - corrupt RLE fallback
                    LOGGER.warning("Could not decode RLE for ann %s: %s", ann.get("id"), exc)
            elif isinstance(seg, list) and seg:
                try:
                    rles = mask_utils.frPyObjects(seg, h, w)
                    decoded = mask_utils.decode(mask_utils.merge(rles))
                except Exception as exc:  # pragma: no cover
                    LOGGER.warning("Could not decode polygon for ann %s: %s", ann.get("id"), exc)

            if decoded is None:
                # Fall back to the bounding box rectangle.
                x, y, bw, bh = ann["bbox"]
                x0, y0 = max(0, int(round(x))), max(0, int(round(y)))
                x1 = min(w, int(round(x + bw)))
                y1 = min(h, int(round(y + bh)))
                if x1 > x0 and y1 > y0:
                    union[y0:y1, x0:x1] = 1
                continue
            if decoded.shape != (h, w):
                decoded = cv2.resize(decoded, (w, h), interpolation=cv2.INTER_NEAREST)
            union = np.maximum(union, (decoded > 0).astype(np.uint8))
        return union

    def _get_entry(
        self, index: int, rec: Dict[str, Any], anns: Sequence[Dict[str, Any]]
    ) -> Dict[str, Any]:
        entry = self._cache.get(index)
        if entry is not None:
            return entry

        path = self._resolve_path(str(rec["file_name"]))
        img = decode_image(path)
        native_h, native_w = img.shape[:2]

        scale = 1.0
        long_side = max(native_h, native_w)
        if long_side > self._cache_side:
            scale = self._cache_side / float(long_side)
            new_w = max(1, int(round(native_w * scale)))
            new_h = max(1, int(round(native_h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        mask: Optional[np.ndarray] = None
        if self.return_masks:
            mask = self._build_mask(anns, native_h, native_w)
            if scale != 1.0:
                mask = cv2.resize(
                    mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
                )

        entry = {
            "img": np.ascontiguousarray(img),
            "mask": mask,
            "scale": float(scale),
            "native_hw": (int(native_h), int(native_w)),
        }
        nbytes = img.nbytes + (mask.nbytes if mask is not None else 0)
        self._cache.put(index, entry, nbytes)
        return entry

    def _colour_jitter(self, img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Brightness/contrast/saturation/hue jitter, then optional blur/noise."""
        f = img_u8.astype(np.float32) / 255.0

        brightness = float(rng.uniform(0.8, 1.2))
        contrast = float(rng.uniform(0.8, 1.2))
        saturation = float(rng.uniform(0.75, 1.25))
        hue_deg = float(rng.uniform(-10.0, 10.0))

        f *= brightness
        mean = float(f.mean())
        f = (f - mean) * contrast + mean

        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0] + hue_deg) % 360.0
        hsv[..., 1] = np.clip(hsv[..., 1] * saturation, 0.0, 1.0)
        f = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        if rng.random() < 0.15:
            ksize = int(rng.choice([3, 5]))
            sigma = float(rng.uniform(0.1, 1.5))
            f = cv2.GaussianBlur(f, (ksize, ksize), sigmaX=sigma)

        if rng.random() < 0.15:
            sigma = float(rng.uniform(0.01, 0.03))
            f = f + rng.normal(0.0, sigma, size=f.shape).astype(np.float32)

        np.clip(f, 0.0, 1.0, out=f)
        return np.round(f * 255.0).astype(np.uint8)

    def _augment(
        self,
        img: np.ndarray,
        mask: Optional[np.ndarray],
        boxes: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        h, w = img.shape[:2]

        # 1) horizontal flip
        if rng.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
            if mask is not None:
                mask = np.ascontiguousarray(mask[:, ::-1])
            if boxes.shape[0]:
                x1 = boxes[:, 0].copy()
                x2 = boxes[:, 2].copy()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1

        # 2) random affine: one matrix for image, mask and boxes
        angle = float(rng.uniform(-10.0, 10.0))
        scale = float(rng.uniform(0.85, 1.15))
        shear = float(rng.uniform(-5.0, 5.0))
        tx = float(rng.uniform(-0.05, 0.05) * w)
        ty = float(rng.uniform(-0.05, 0.05) * h)
        M = affine_matrix(angle, scale, tx, ty, shear, (w * 0.5, h * 0.5))
        img = transform_image(img, M, (h, w))
        if mask is not None:
            mask = transform_mask(mask, M, (h, w))
        boxes = transform_boxes(boxes, M, w, h)

        # 2b) random resized crop: zoom/scale jitter is the strongest regulariser
        # when the corpus is small, and it is applied to image, mask and boxes
        # through the same crop window.
        crop_scale = float(rng.uniform(0.55, 1.0))
        crop_ratio = float(np.exp(rng.uniform(np.log(0.75), np.log(1.33))))
        area = float(h * w)
        cw = int(round(np.sqrt(crop_scale * area * crop_ratio)))
        ch = int(round(np.sqrt(crop_scale * area / crop_ratio)))
        cw, ch = max(8, min(cw, w)), max(8, min(ch, h))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        if (cw, ch) != (w, h):
            img = np.ascontiguousarray(img[y0 : y0 + ch, x0 : x0 + cw])
            if mask is not None:
                mask = np.ascontiguousarray(mask[y0 : y0 + ch, x0 : x0 + cw])
            if boxes.shape[0]:
                before = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                boxes[:, [0, 2]] -= x0
                boxes[:, [1, 3]] -= y0
                inter_w = np.clip(np.minimum(boxes[:, 2], cw) - np.maximum(boxes[:, 0], 0), 0, None)
                inter_h = np.clip(np.minimum(boxes[:, 3], ch) - np.maximum(boxes[:, 1], 0), 0, None)
                kept = (inter_w * inter_h) >= 0.35 * np.maximum(before, 1e-6)
                cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
                cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
                kept &= (cx >= 0) & (cx <= cw) & (cy >= 0) & (cy <= ch)
                boxes = boxes[kept]
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, cw)
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, ch)
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
            if mask is not None:
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            if boxes.shape[0]:
                boxes[:, [0, 2]] *= w / float(cw)
                boxes[:, [1, 3]] *= h / float(ch)

        # 3) colour jitter + 4) optional blur / noise
        img = self._colour_jitter(img, rng)
        return np.ascontiguousarray(img), mask, boxes

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        rec = self.images[index]
        image_id = int(rec["id"])
        anns = self._anns.get(image_id, [])
        entry = self._get_entry(index, rec, anns)
        img: np.ndarray = entry["img"]
        mask: Optional[np.ndarray] = entry["mask"] if self.return_masks else None
        scale: float = entry["scale"]
        native_h, native_w = entry["native_hw"]
        h, w = img.shape[:2]

        boxes = np.zeros((0, 4), dtype=np.float32)
        if anns:
            xyxy = np.empty((len(anns), 4), dtype=np.float32)
            for k, ann in enumerate(anns):
                x, y, bw, bh = (float(v) for v in ann["bbox"])
                xyxy[k] = (x, y, x + bw, y + bh)
            boxes = xyxy * scale  # native -> cached resolution

        rng = np.random.default_rng(self.seed + int(index) + int(self.epoch) * 100_003)
        if self.augment:
            img, mask, boxes = self._augment(img, mask, boxes, rng)

        # 5) letterbox to the network input
        img_lb, lb_scale, (pad_x, pad_y) = letterbox(img, self.img_size)
        if boxes.shape[0]:
            boxes = boxes * lb_scale
            boxes[:, [0, 2]] += pad_x
            boxes[:, [1, 3]] += pad_y
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(self.img_size))
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(self.img_size))

            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            keep = (
                (widths >= 2.0)
                & (heights >= 2.0)
                & (widths * heights >= self.min_box_area)
            )
            boxes = boxes[keep]

        mask_out: Optional[np.ndarray] = None
        if self.return_masks:
            if mask is None:
                mask = np.zeros((h, w), dtype=np.uint8)
            mh, mw = mask.shape[:2]
            rw = max(1, int(round(mw * lb_scale)))
            rh = max(1, int(round(mh * lb_scale)))
            resized = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
            canvas = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
            canvas[pad_y : pad_y + rh, pad_x : pad_x + rw] = resized
            mask_out = canvas

        # Normalise BGR uint8 -> RGB float32 (ImageNet stats).
        arr = img_lb.astype(np.float32) / 255.0
        arr = arr[..., ::-1]  # BGR -> RGB
        arr = np.ascontiguousarray(arr.transpose(2, 0, 1))
        mean = np.asarray(DEFAULT_MEAN, dtype=np.float32)[:, None, None]
        std = np.asarray(DEFAULT_STD, dtype=np.float32)[:, None, None]
        arr = (arr - mean) / std

        sample: Dict[str, Any] = {
            "image": torch.from_numpy(arr),
            "boxes": torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)),
            "labels": torch.zeros(len(boxes), dtype=torch.int64),
            "image_id": image_id,
            "orig_size": (int(native_h), int(native_w)),
            "file_name": str(rec["file_name"]),
        }
        if self.return_masks:
            sample["mask"] = torch.from_numpy(mask_out)  # type: ignore[arg-type]
        return sample


# --------------------------------------------------------------------------- #
# Collation / loaders
# --------------------------------------------------------------------------- #
def collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack images, keep per-image boxes/labels as lists (variable N)."""
    if not batch:
        raise ValueError("collate_fn received an empty batch")
    out: Dict[str, Any] = {
        "images": torch.stack([b["image"] for b in batch], dim=0),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "image_id": torch.as_tensor([int(b["image_id"]) for b in batch], dtype=torch.int64),
        "file_name": [str(b["file_name"]) for b in batch],
        "orig_size": [b["orig_size"] for b in batch],
    }
    if "mask" in batch[0]:
        out["masks"] = [b["mask"] for b in batch]
    return out


def _worker_init(worker_id: int) -> None:  # pragma: no cover - process side effect
    # Avoid N workers each spawning N OpenCV threads.
    cv2.setNumThreads(0)


def build_datasets(
    data_dir: Union[str, Path] = "data",
    img_size: int = 384,
    batch_size: int = 8,
    workers: int = 4,
    augment_train: bool = True,
    return_masks: bool = False,
) -> Tuple[CocoDetectionDataset, CocoDetectionDataset, DataLoader, DataLoader]:
    """Build ``(train_ds, val_ds, train_loader, val_loader)`` from a COCO split."""
    data_dir = Path(data_dir)
    ann_dir = data_dir / "annotations"
    images_dir = data_dir / "raw" / "images"
    train_json = ann_dir / "instances_train.json"
    val_json = ann_dir / "instances_val.json"

    train_ds = CocoDetectionDataset(
        train_json,
        images_dir,
        img_size=img_size,
        augment=augment_train,
        return_masks=return_masks,
        seed=42,
    )
    val_ds = CocoDetectionDataset(
        val_json,
        images_dir,
        img_size=img_size,
        augment=False,
        return_masks=return_masks,
        seed=42,
    )

    common = dict(
        batch_size=batch_size,
        num_workers=int(workers),
        collate_fn=collate_fn,
        pin_memory=False,
        persistent_workers=False,
        worker_init_fn=_worker_init if workers > 0 else None,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common)
    return train_ds, val_ds, train_loader, val_loader


__all__ = [
    "DEFAULT_MEAN",
    "DEFAULT_STD",
    "CocoDetectionDataset",
    "build_datasets",
    "collate_fn",
    "make_centernet_targets",
    "gaussian_radius",
    "letterbox",
    "affine_matrix",
    "transform_image",
    "transform_boxes",
    "transform_mask",
    "decode_image",
]
