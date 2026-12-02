# INTERNAL CONTRACT — Augle AI/ML Intern Assignment

Project root: `/home/pravin/Projects/Augle Assignment/augle-pipeline`
Python: `.venv/bin/python` (3.12, torch 2.15 CPU, transformers 5.25, opencv, pycocotools, faiss, sentence-transformers, playwright)

Task: single-class object detection of `circuit_board`.
Dataset: high-resolution images scraped from Wikimedia Commons (license + author + source URL recorded).
Annotations: zero-shot Grounding DINO boxes -> SAM masks -> COCO JSON.

**Do not change the file names / signatures below without updating this file.** Modules are written by
different people in parallel and must compose exactly.

---

## 1. Repository layout

```
collect_and_annotate.py   # Phase 1: Playwright scraper + GroundingDINO/SAM annotator + COCO writer + validator
dataset.py                # Phase 2: OpenCV preprocessing, augmentations, torch Dataset/DataLoader
train.py                  # Phase 2: custom CNN, custom loss, manual loop, LR scheduler, early stop, TB logging
llm_auditor.py            # Phase 3: RAG ingestion + vector store + tool-calling LLM auditor
requirements.txt
README.md
SPEC.md                   # this file (internal; may stay in repo)
data/raw/images/*.jpg
data/annotations/instances_train.json
data/annotations/instances_val.json
data/annotations/instances_all.json      # full, unsplit (writer output)
data/annotations/scrape_manifest.jsonl   # one JSON per downloaded image: url, license, author, title
runs/circuitnet/{best.pt,last.pt,metrics.json,history.csv,config.json,events.out.tfevents.*}
audit/{index.faiss,chunks.jsonl,embeddings.npy,manifest.json}
tests/
scripts/                  # helper scripts, figures
```

## 2. COCO schema (Phase 1 output, Phase 2 input, Phase 3 input)

Standard COCO detection JSON. Required keys exactly:

```json
{
  "info": {"description": "...", "date_created": "ISO8601", "year": 2026,
           "annotator": "IDEA-Research/grounding-dino-tiny + facebook/sam-vit-base",
           "prompt": "circuit board. motherboard. printed circuit board.",
           "score_threshold": 0.30},
  "licenses": [{"id": 1, "name": "CC BY-SA 4.0", "url": "..."}],
  "images": [{"id": 1, "file_name": "000001.jpg", "width": 2048, "height": 1365,
              "license": 1, "source_url": "https://commons.wikimedia.org/wiki/File:...",
              "author": "...", "commons_title": "File:...", "split": "train"}],
  "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                   "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0,
                   "segmentation": {"size": [h, w], "counts": "<compressed RLE str>"},
                   "score": 0.87}],
  "categories": [{"id": 1, "name": "circuit_board", "supercategory": "electronics"}]
}
```

* `bbox` is COCO `[x, y, width, height]`, floats, `x,y >= 0`, `x+w <= width`, `y+h <= height`, `w,h > 0`.
* `segmentation.counts` is a pycocotools compressed RLE **string**; size is `[height, width]`.
* Annotation ids unique across a split; image ids unique across a split.
* Split: 85/15 by image, seed 42, at least 1 box per image, both splits non-empty.
* `instances_all.json` has the same content but ids unique across the whole corpus.

## 3. `dataset.py` public API (must match exactly)

```python
DEFAULT_MEAN = (0.485, 0.456, 0.406)   # ImageNet stats, RGB
DEFAULT_STD  = (0.229, 0.224, 0.225)

class CocoDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, annotations_file, images_dir, img_size=384, augment=False,
                 return_masks=False, seed=42, min_box_area=16.0): ...
    # __len__ -> number of images
    # __getitem__(i) -> dict:
    #   "image":        float32 tensor (3, img_size, img_size), normalized, RGB
    #   "boxes":        float32 tensor (N, 4) xyxy in *augmented input-image pixels*
    #   "labels":       int64 tensor (N,)  (all zeros: single class)
    #   "image_id":     int
    #   "orig_size":    tuple (h, w) of the source image
    #   "mask":         optional uint8 tensor (img_size, img_size) union mask, only if return_masks=True
    #   "file_name":    str
    # N may be 0 -> empty tensors of shape (0,4) / (0,)

def build_datasets(data_dir="data", img_size=384, batch_size=8, workers=4,
                   augment_train=True, return_masks=False):
    """returns (train_ds, val_ds, train_loader, val_loader)"""

def collate_fn(batch):
    """stacks images; returns dict with 'images' (B,3,H,W), 'boxes' list[Tensor],
       'labels' list[Tensor], 'image_id' LongTensor(B), 'file_name' list[str]"""

def make_centernet_targets(boxes, labels, out_h, out_w, num_classes=1,
                           stride=4, min_overlap=0.7):
    """boxes: (N,4) xyxy input-pixel coords. Returns dict of tensors:
       'heatmap' (num_classes,out_h,out_w) gaussian peaks (max 1.0),
       'wh'      (2,out_h,out_w) log-free width/height in output-cell units,
       'offset'  (2,out_h,out_w) sub-cell offset in [0,1),
       'ind'     (N,) flat index of each box centre,
       'mask'    (out_h,out_w) float 1 at centres (for loss masking)."""

def letterbox(img_bgr, new_size, pad_value=114):
    """returns (img, scale, (pad_x, pad_y)) — aspect-preserving resize + pad."""

def affine_matrix(angle, scale, tx, ty, shear, center): ...
def transform_image(img_bgr, M, out_size): ...
def transform_boxes(boxes_xyxy, M, out_w, out_h): ...
def transform_mask(mask_u8, M, out_size): ...
```

Augmentations applied in this order for `augment=True`:
1. random horizontal flip (p=0.5)
2. random affine: angle U(-10,10) deg, scale U(0.85,1.15), shear U(-5,5) deg,
   translate U(-0.05,0.05)*size — one 2x3 matrix, applied to image **and** mask, boxes via corner transform
3. colour jitter on the (still BGR float) image: brightness/contrast/saturation/hue (HSV)
4. optional gaussian blur / gaussian noise (p=0.15 each)
5. letterbox to `img_size`
Boxes are clipped to the valid region and dropped when `area < min_box_area` or after clip `w<2 or h<2`.
Deterministic given `seed` + index (`np.random.default_rng(seed + i)`), so val is deterministic.

## 4. `train.py` public API

```python
class CircuitNet(nn.Module):
    """Custom from-scratch CNN backbone + CenterNet heads. NO torchvision/pretrained weights.
    forward(x: (B,3,H,W)) -> dict:
        'heatmap': (B, num_classes, H//4, W//4) raw logits
        'wh':      (B, 2, H//4, W//4)
        'offset':  (B, 2, H//4, W//4)
    """

class CenterNetLoss(nn.Module):
    """Custom loss: penalty-reduced focal loss (own implementation) + L1 wh + L1 offset."""

def train_one_epoch(model, loader, criterion, optimizer, device, epoch, writer=None) -> dict
def evaluate(model, loader, criterion, device, score_thresh=0.05, topk=100) -> dict
def decode_predictions(heatmap, wh, offset, k=100, score_thresh=0.05) -> list[Tensor(N,5)]  # x1,y1,x2,y2,score
def match_and_ap(preds, gts, iou_thresh=0.5, n_classes=1) -> dict  # mAP, per-class AP, precision/recall/F1
def main(argv=None)  # argparse CLI
```

CLI (exact flags):
`--data-dir data --epochs 60 --batch-size 8 --img-size 384 --lr 3e-3 --weight-decay 1e-4
 --workers 4 --out runs/circuitnet --patience 15 --seed 42 --log-every 10 --no-tensorboard`

Training requirements:
* manual loop (no Lightning/HF Trainer): zero_grad / forward / loss / backward / clip_grad_norm_(5.0) / step
* `ReduceLROnPlateau(mode="min", factor=0.5, patience=4)` on val loss — log LR each epoch
* early stopping on val loss, patience N, restore best weights
* AdamW, cosine-independent warmup optional
* saves `best.pt`, `last.pt` (model+optim+epoch+config+best_val), `metrics.json`, `history.csv`
* TensorBoard: scalars per step/epoch (train_loss, val_loss, lr, mAP@0.5, P, R, F1) and a grid of
  **20 augmented training images with GT boxes drawn** at the end of every epoch (`add_image`, tag `aug/train_batch`).
* `metrics.json` schema:
```json
{"config": {...}, "best_epoch": 41, "epochs_run": 56, "stopped_early": true,
 "best_val_loss": 1.23,
 "final": {"mAP@0.5": 0.71, "precision": 0.78, "recall": 0.66, "f1": 0.71, "val_loss": 1.23},
 "per_class": {"circuit_board": {"AP@0.5": 0.71, "precision": 0.78, "recall": 0.66, "f1": 0.71}},
 "test_time_ms_per_image": 42.0,
 "param_count": 3123456,
 "history": [{"epoch":1,"train_loss":...,"val_loss":...,"lr":...,"mAP@0.5":...,"precision":...,"recall":...,"f1":...}, ...]}
```
`history.csv` = same columns, header row `epoch,train_loss,val_loss,lr,mAP@0.5,precision,recall,f1,time_s`.

## 5. `llm_auditor.py` public API

```python
def build_index(data_dir="data", runs_dir="runs", out_dir="audit", embed_backend="auto", rebuild=False) -> dict
def retrieve(question, k=6) -> list[dict]   # each: {"text","score","source","doc_id","section"}
def get_llm() -> object                     # OpenAI-compatible client or None
TOOLS: list[dict]                           # OpenAI tool schemas
def call_tool(name, args) -> dict           # executes python tool, returns JSON-serialisable dict
def ask(question, k=6, max_tool_rounds=6, verbose=False) -> dict
# -> {"answer": str, "tool_calls": [{"name","arguments","result"}], "retrieved": [...], "mode": "llm"|"offline"}
def main(argv=None)   # subcommands: build | ask "<q>" | chat | eval | tools
```

Tools (all real Python, executed locally, results JSON-serialisable):
1. `query_coco_stats(split="train", group_by="class", top_k=10)` — counts/area stats computed live from COCO.
2. `check_annotation_quality(split="train", iou_threshold=0.7, min_area=64, max_aspect=6.0)` — finds
   overlaps/duplicates, tiny boxes, extreme aspect ratios; returns ids + counts.
3. `plot_training_curve(metric="val_loss", smooth=1)` — reads `runs/circuitnet/history.csv`, saves
   `audit/plots/<metric>.png`, returns best epoch, min/max, overfit gap.
4. `render_annotations(image_id, split="train")` — draws boxes+mask on the image, saves PNG, returns path + box list.
5. `retrieval_eval(k=5)` — evaluates retrieval on the built-in labelled question set, returns hit@k / MRR.

LLM: OpenAI-compatible chat completions. Default base URL `http://127.0.0.1:11434/v1`, model
`qwen2.5:3b-instruct`, tools loop up to `max_tool_rounds`. If unreachable -> deterministic offline
router (`mode="offline"`) that still calls the same tools and cites retrieved chunks; must be clearly
labelled as fallback in output and README.
Embeddings: `sentence-transformers/all-MiniLM-L6-v2` default; `--embed-backend ollama` uses
`nomic-embed-text` via `/api/embed`. FAISS `IndexFlatIP` over L2-normalised vectors.

## 6. Style / quality bar

* Python 3.12, type hints on public functions, module docstrings, `argparse` CLIs, no hard-coded absolute paths.
* No pretrained weights anywhere in `train.py`/`dataset.py` (Phase 1 foundation models are fine and required).
* Every script must run end-to-end from the project root with relative paths.
* Fail loudly with actionable messages; never silently skip corrupt images (log + count them).
* Keep runtime sane on a 12-core CPU with no GPU: Phase 1 <= 30 min for 200 images, Phase 2 <= 30 min for 60 epochs.
