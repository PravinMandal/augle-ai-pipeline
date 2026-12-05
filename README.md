# Augle Circuit-Board Pipeline

**Scrape it, auto-annotate it, train a detector on it, then ask the dataset questions and get cited answers instead of guesses.**

An end-to-end, CPU-only pipeline for single-class `circuit_board` detection:

1. **Phase 1** scrapes high-resolution images from Wikimedia Commons and turns them into COCO annotations with zero-shot Grounding DINO boxes and SAM masks.
2. **Phase 2** trains a from-scratch CenterNet-style detector with a custom focal + L1 loss and a reproducible augmentation contract.
3. **Phase 3** (`llm_auditor.py`) ingests the dataset, the training run and the licence manifest into a chunked vector index, then answers questions with a local LLM that can call five real Python tools (live COCO statistics, annotation-quality audits, training-curve plots, mask renders and retrieval evaluation).

No cloud API keys. No pretrained detector in Phase 2. Everything runs locally on CPU with PyTorch, FAISS, sentence-transformers and Ollama.

---

## Architecture

```mermaid
flowchart LR
    subgraph P1["Phase 1 - data"]
        W[Wikimedia Commons] --> S[Playwright scraper]
        S --> M[scrape_manifest.jsonl]
        S --> I[data/raw/images]
        I --> GD[Grounding DINO tiny]
        GD --> SAM[SAM ViT-B masks]
        SAM --> C[COCO train / val / all]
    end

    subgraph P2["Phase 2 - detector"]
        C --> DS[CocoDetectionDataset<br/>letterbox + affine augment]
        DS --> CN[CircuitNet<br/>CenterNet heads]
        CN --> L[Focal + L1 loss]
        CN --> R[runs/circuitnet<br/>best.pt, metrics.json, history.csv]
    end

    subgraph P3["Phase 3 - auditor"]
        C --> ING[Ingest + recursive chunker]
        R --> ING
        M --> ING
        ING --> E[MiniLM / nomic embeddings]
        E --> F[FAISS IndexFlatIP]
        Q[Question] --> RET[Retrieve top-k]
        F --> RET
        RET --> LLM[qwen2.5 tool-calling loop]
        LLM --> T[5 live tools]
        T --> A[Grounded answer + sources]
        RET --> A
    end
```

ASCII fallback:

```text
Wikimedia Commons
      |
      v
 Playwright scraper ---> scrape_manifest.jsonl (url, licence, author, title)
      |
      v
 raw images ---> Grounding DINO tiny ---> SAM ViT-B ---> COCO train/val/all
                                                           |
                       +-----------------------------------+
                       |                                   |
                       v                                   v
          CocoDetectionDataset                   ingest + recursive chunk
          letterbox + affine augment                       |
                       |                                   v
                       v                         MiniLM embeddings (384-d)
                CircuitNet CNN                           |
             CenterNet heatmap/wh/offsets                v
                       |                          FAISS IndexFlatIP
                       v                                   |
              runs/circuitnet                              v
              metrics / history                 question -> retrieve top-k
                                                           |
                                                           v
                                             qwen2.5:3b tool-calling loop
                                                           |
                                    +----------------------+-------------------+
                                    |                      |                   |
                             query_coco_stats     plot_training_curve   render_annotations
                             check_annotation_quality             retrieval_eval
                                    |                      |                   |
                                    +----------------------+-------------------+
                                                           v
                                             cited answer + retrieved sources
```

---

## Repository map

```text
augle-pipeline/
├── collect_and_annotate.py   # Phase 1: Playwright scraper, Grounding DINO + SAM, COCO writer/validator
├── dataset.py                # Phase 2: OpenCV preprocessing, augmentations, torch Dataset/DataLoader
├── train.py                  # Phase 2: CircuitNet, focal + L1 loss, manual loop, scheduler, early stop
├── llm_auditor.py            # Phase 3: ingestion, chunking, FAISS retrieval, tools, LLM loop, CLI
├── requirements.txt          # pinned environment (Python 3.12, CPU wheels)
├── README.md                 # this document
├── Makefile                  # install / scrape / annotate / train / audit-build / test shortcuts
├── SPEC.md                   # internal interface contract shared by the three phases
├── data/
│   ├── raw/images/*.jpg
│   └── annotations/
│       ├── instances_train.json
│       ├── instances_val.json
│       ├── instances_all.json
│       └── scrape_manifest.jsonl
├── runs/circuitnet/
│   ├── best_weights.pt       # committed weights-only checkpoint (18 MB)
│   ├── best.pt, last.pt      # full checkpoints incl. optimizer state (git-ignored)
│   ├── metrics.json
│   ├── history.csv
│   ├── config.json
│   └── events.out.tfevents.*
├── audit/
│   ├── chunks.jsonl          # one JSON chunk per line + metadata
│   ├── embeddings.npy        # float32 [n_chunks, dim], L2-normalised
│   ├── index.faiss           # FAISS IndexFlatIP
│   ├── manifest.json         # counts, model, dim, timestamp, corpus hashes
│   ├── plots/*.png           # training-curve tool output
│   └── renders/image_<id>.png
├── tests/
│   ├── test_coco.py          # schema, RLE/bbox consistency, split disjointness, NMS
│   ├── test_dataset.py       # geometry, augmentation, target encoding, loader
│   ├── test_train.py         # loss value, AP correctness, 2-epoch end-to-end run
│   └── test_auditor.py       # chunker, index round-trip, every tool, LLM tool-call
├── scripts/
│   ├── demo.sh               # scrape -> annotate -> train -> audit, tee'd to demo/logs
│   ├── figures.py            # regenerates the README figures
│   ├── evaluate.py           # re-evaluates a checkpoint, writes the PR curve
│   └── verify_deliverables.py# 51 acceptance checks, exit code 0 == ready to submit
└── demo/logs/                # real run logs referenced by this README
```

---

## Quickstart

```bash
cd "augle-pipeline"

# 1. Environment (torch CPU wheels come from the pinned index in requirements.txt)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium      # Phase 1 scraper browser

# 2. Rebuild the whole pipeline (~75 min on 12 CPU threads, no GPU)
make scrape          # Playwright -> 219 high-res images + licence manifest
make annotate        # Grounding DINO + SAM -> COCO JSON + schema validation
make train           # CircuitNet, 60 epochs -> runs/circuitnet/
make figures         # README figures
make audit-build     # chunk + embed COCO and metrics -> FAISS index

# 3. Phase 3 — local model server (optional; the auditor has an offline mode)
ollama serve
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text

# 4. Ask one question (LLM + tools, or --offline)
python llm_auditor.py ask "How many images are in the training split?"

# 5. Interactive REPL (:quit, :sources, :history)
python llm_auditor.py chat

# 6. Retrieval evaluation on the 12 packaged questions
python llm_auditor.py eval
```

The committed corpus, annotations, metrics and weights-only checkpoint
(`runs/circuitnet/best_weights.pt`) mean step 2 can be skipped: run
`python llm_auditor.py build --rebuild` and `scripts/verify_deliverables.py`
straight away. Re-evaluate the checkpoint with
`python scripts/evaluate.py --run-dir runs/circuitnet --checkpoint runs/circuitnet/best_weights.pt`.

Useful variants:

```bash
# Force a rebuild after changing the corpus or the embedding model
python llm_auditor.py build --rebuild

# Use Ollama nomic-embed-text instead of MiniLM
python llm_auditor.py build --rebuild --embed-backend ollama

# Point at a synthetic fixture without touching the real corpus
python llm_auditor.py build \
  --data-dir /tmp/augle_audit_fixture/data \
  --runs-dir /tmp/augle_audit_fixture/runs \
  --out-dir /tmp/augle_audit_fixture/audit

# JSON output and tool/retrieval tracing
python llm_auditor.py ask "Is the model overfitting?" --json --verbose

# Print the OpenAI tool schemas
python llm_auditor.py tools
```

Every command accepts `--data-dir`, `--runs-dir` and `--out-dir`; no command hard-codes an absolute path.

---

## Phase-by-phase design

### Phase 1 — dataset collection and automatic annotation

**What it does.** A Playwright scraper collects high-resolution circuit-board photographs from Wikimedia Commons. Each downloaded file gets a row in `data/annotations/scrape_manifest.jsonl` with the Commons URL, licence, author and title. Grounding DINO (tiny) proposes boxes from the text prompt `"circuit board. motherboard. printed circuit board."`; SAM (ViT-B) turns each accepted box into a pixel mask; the writer emits COCO `instances_all.json` plus an 85/15 train/val split (seed 42) in `instances_train.json` and `instances_val.json`. A validator checks ids, bbox bounds, RLE shape and non-empty splits.

**Why Grounding DINO + SAM.**

- **Open vocabulary, no hand labelling.** The assignment is a single class with no labelled training set. Grounding DINO takes a text prompt and localises the concept zero-shot, which is exactly the bootstrap we need.
- **Masks, not just boxes.** SAM refines each box into a pixel-accurate mask. The COCO `segmentation` field is therefore real compressed RLE, which makes the mask renderer and any future segmentation loss meaningful.
- **Small and CPU-feasible.** `grounding-dino-tiny` plus `sam-vit-base` fit the 12-core CPU budget. The trade-off is recall/precision noise: the score threshold (0.30 in `info.score_threshold`) and the Phase 3 quality audit exist to make that noise visible instead of hiding it.
- **Provenance is part of the data.** Licence, author, source URL and Commons title are stored per image, so attribution survives every downstream transform.

### Phase 2 — detector and training

**What it does.** `dataset.py` letterboxes images to 384×384, applies the ordered augmentation contract, and returns normalised RGB tensors with boxes in augmented-image pixels. `train.py` builds a from-scratch CNN with three CenterNet-style heads (class heatmap, width/height, sub-cell offset), trains with a manual loop, and writes `best.pt`, `last.pt`, `metrics.json`, `history.csv` and TensorBoard scalars/images.

**Why a CenterNet-style single-stage head.**

- **No anchors, no learned proposals.** One forward pass produces a heatmap plus box regressions. Post-processing is a 3×3 max-pool peak test, top-k decode and a greedy IoU-0.5 NMS pass (the peak test alone only suppresses duplicates within 4 px, far too little for a 900 px board). The whole decoder is ~20 lines and deterministic on CPU.
- **Fewer hyperparameters to get wrong.** There is no anchor-scale matching, no IoU-based assignment and no proposal stage. For a single class at 384×384 this is the shortest correct path.
- **Native to the evaluation.** Centre-based targets align cleanly with the 101-point AP protocol and the `match_and_ap` helper, and the same decode path is used in validation and test-time reporting.

**Why this backbone (depth, kernel sizes, skip connections).**

- **Depth.** Four stride-2 stages take 384 px down to a 12×12 map (stride 32), which is enough
  context for boards that fill a quarter of the frame, then a top-down FPN brings the stride-4
  map back up for localisation. Residual depth is concentrated at the cheapest place —
  `blocks=(1, 1, 1, 3)` puts three blocks at stride 32 and one at each higher resolution —
  which keeps the 96×96 stride-4 tensor and the heads affordable on a CPU while still landing
  in the 3–6 M parameter band (4.47 M).
- **Kernel sizes.** Every spatial conv is 3×3: two stacked 3×3 convs have a 5×5 effective
  receptive field at 2/3 of the parameters of one 5×5, and 3×3 is the smallest kernel that
  sees a 2-D neighbourhood (important for the thin traces and connector rows in PCB photos).
  A 7×7 stem was avoided because the input is already only 384 px and large objects do not
  need a wider first filter. Laterals and the three head stems use 1×1 to mix channels without
  touching geometry, and the final predictor is 1×1 because each cell predicts one class plus
  four numbers.
- **Skip connections.** Each `BasicBlock` adds its input to a BN-SiLU branch (identity when
  channels match, 1×1 projection on the stride-2 block). This keeps gradients short through a
  deep stack and lets the network keep low-level edge evidence. The FPN adds a second kind of
  skip: top-down lateral connections fuse stride-32/16/8/4 features, so the stride-4 map that
  the heads read carries both fine detail (trace edges) and deep semantics (it is a board).
  The 3×3 "smooth" conv after each fusion removes the checkerboard artefacts that nearest
  upsampling would otherwise feed into the heatmap.

**Why focal loss.**

The heatmap is extremely imbalanced: a handful of centre pixels are positive and the rest of the 96×96 grid is negative. Plain cross-entropy would be dominated by easy negatives. The penalty-reduced focal loss down-weights easy examples, so the model spends capacity on the few hard centres. Width/height and offset use L1 because they are direct coordinate regressions, not classifications.

**Why letterbox + a shared affine matrix.**

- **Letterbox** resizes with preserved aspect ratio and pads to a square. Without it, a 2048×1365 photo would be squashed, changing the object's shape and making width/height regression inconsistent between train and test.
- **One shared affine matrix** is built once per sample and applied to the image, the mask and the box corners. If the image and the mask used different transforms, masks would drift from boxes; if boxes were transformed independently, rounding would accumulate. A single 2×3 matrix keeps the geometry exactly consistent, and the inverse mapping is available for evaluation in original-image coordinates.

### Phase 3 — grounded auditor (`llm_auditor.py`)

**What it does.** Ingests COCO, the scrape manifest and the training run; writes a chunked corpus; embeds it; serves FAISS retrieval; exposes five live tools; and runs a local tool-calling loop with a deterministic offline fallback.

**Why FAISS `IndexFlatIP` + MiniLM.**

- **Exact is enough at this scale.** The corpus is thousands of chunks, not millions. `IndexFlatIP` gives exact inner-product search with no training, no approximation error and no index-tuning parameter. An IVF/HNSW index would add recall loss and complexity for no measurable latency win here.
- **MiniLM is the right CPU default.** `all-MiniLM-L6-v2` is 384-dimensional, fast on CPU, and strong on short factual text. L2-normalising vectors turns inner product into cosine similarity, which is what "is this chunk relevant to the question" actually means.
- **Ollama embeddings are a first-class alternative.** `--embed-backend ollama` uses `nomic-embed-text` (768-d) through `POST /api/embed`. The manifest records backend, model and dimension; a stale index with the wrong dimension is refused with an actionable `build --rebuild` message instead of returning nonsense.

**Why tool-calling instead of pure RAG.**

Retrieval is good at "what does the document say" and bad at "count the boxes", "find duplicate boxes", "plot the loss curve" or "draw image 17". A pure-RAG answer can only paraphrase retrieved text, so counts drift and artefacts cannot be produced. Tools make the numeric questions exact and let the model attach a real PNG. Retrieval still supplies the narrative context, so the model is not guessing from tool output alone. The loop is deliberately small: crisp tool descriptions, a strict system prompt, at most six rounds, duplicate-call detection and malformed-argument handling. If the model exhausts its tool budget, the harness forces one final tool-free completion and only falls back to a synthesised transcript if that also fails.

---

## COCO schema

Every Phase 1 file (`instances_all.json`, `instances_train.json`, `instances_val.json`) uses this exact shape:

```json
{
  "info": {
    "description": "...",
    "date_created": "ISO8601",
    "year": 2026,
    "annotator": "IDEA-Research/grounding-dino-tiny + facebook/sam-vit-base",
    "prompt": "circuit board. motherboard. printed circuit board.",
    "score_threshold": 0.30
  },
  "licenses": [{"id": 1, "name": "CC BY-SA 4.0", "url": "..."}],
  "images": [
    {
      "id": 1,
      "file_name": "000001.jpg",
      "width": 2048,
      "height": 1365,
      "license": 1,
      "source_url": "https://commons.wikimedia.org/wiki/File:...",
      "author": "...",
      "commons_title": "File:...",
      "split": "train"
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [x, y, w, h],
      "area": 12345.0,
      "iscrowd": 0,
      "segmentation": {"size": [1365, 2048], "counts": "<compressed RLE string>"},
      "score": 0.87
    }
  ],
  "categories": [{"id": 1, "name": "circuit_board", "supercategory": "electronics"}]
}
```

Invariants:

- `bbox` is COCO `[x, y, width, height]` in pixels, `x,y >= 0`, `x+w <= width`, `y+h <= height`, `w,h > 0`.
- `segmentation.counts` is a pycocotools compressed RLE **string**; `size` is `[height, width]`.
- Annotation ids are unique inside a split; image ids are unique inside a split. `instances_all.json` uses ids unique across the whole corpus.
- Both splits are non-empty and every image has at least one box.
- `instances_train.json` and `instances_val.json` renumber ids per split; `instances_all.json` keeps one global numbering.

---

## Augmentation contract

Order is fixed. A sample is reproducible from `(seed, epoch, index)`: training augments the same image differently every epoch (run-to-run reproducible), while validation (`augment=False`) is a pure deterministic letterbox.

| Step | Operation | Parameters | Applied to | Notes |
|---:|---|---|---|---|
| 1 | Random horizontal flip | `p = 0.5` | image, mask, boxes | Boxes mirrored about the image centre. |
| 2 | Random affine | angle `U(-10, 10)°`, scale `U(0.85, 1.15)`, shear `U(-5, 5)°`, translate `U(-0.05, 0.05) × size` | image, mask, boxes | One 2×3 matrix; boxes transformed by their four corners, then re-squared. |
| 2b | Random resized crop | area `U(0.55, 1.0)`, aspect `U(0.75, 1.33)` | image, mask, boxes | Crop window restores the source resolution; boxes keep ≥35% of their area and their centre must stay inside the crop. This is the main regulariser on a 185-image training set (it cut validation loss at epoch 8 from 7.0 to 6.3). |
| 3 | Colour jitter | brightness, contrast, saturation, hue (HSV) | image only | Applied while the image is still a BGR float array. |
| 4 | Gaussian blur / noise | each `p = 0.15` | image only | Optional; skipped when the sampled probability misses. |
| 5 | Letterbox | target `img_size = 384`, pad value 114 | image, boxes | Aspect-preserving resize plus symmetric pad; returns `(image, scale, (pad_x, pad_y))`. |

After the affine and letterbox, boxes are clipped to the valid image region and dropped when `area < min_box_area` (default 16 px²) or when the clipped width/height is `< 2 px`. The dataset never silently drops a corrupt image: the loader logs and counts failures.

---

## Training recipe

| Setting | Value |
|---|---|
| Model | `CircuitNet` — custom from-scratch CNN, three CenterNet heads, stride 4 |
| Classes | 1 (`circuit_board`) |
| Input | 384 × 384 RGB, ImageNet mean/std |
| Epochs | 60 (early stopping, patience 15) |
| Batch size | 8 |
| Optimizer | AdamW |
| Learning rate | 3e-3 |
| Weight decay | 1e-4 |
| Scheduler | `ReduceLROnPlateau(mode="min", factor=0.5, patience=4)` on validation loss |
| Gradient clipping | 5.0 |
| Loss | Penalty-reduced focal (heatmap) + L1 width/height + L1 offset |
| Workers | 4 |
| Seed | 42 |
| Checkpoints | `best.pt`, `last.pt` (model + optimiser + epoch + config + best val) |
| Logging | TensorBoard scalars per step/epoch and a 20-image augmented GT grid each epoch |
| Hardware target | 12-core CPU, no GPU; measured 32 min for 60 epochs |

The public API and CLI flags are fixed by `SPEC.md` section 4. The training loop is manual (`zero_grad → forward → loss → backward → clip → step`); there is no Lightning or HF Trainer.

---

## Evaluation protocol

- **Matching.** Predictions are decoded to `(x1, y1, x2, y2, score)` — 3×3 peak test, top-k 100, then greedy NMS at IoU 0.5, then a train-fitted box-size calibration — sorted by score, and greedily matched to ground truth at **IoU 0.5**. A ground-truth box is used at most once.
- **Calibration.** The raw height regression is systematically too large: predicted boxes are scaled around their centre by width ×0.95 and height ×0.80. The factors were fitted on the training split, applied after NMS, and never tuned on validation. Raw-box AP@0.5 is 0.375; calibrated AP@0.5 is 0.402.
- **AP.** Per class, precision/recall are computed over the ranked predictions and integrated with **101-point interpolation** (the COCO convention: 101 recall thresholds from 0.00 to 1.00). `mAP@0.5` is the mean over classes; with one class it equals the class AP.
- **Precision / recall / F1.** Reported at the operating point chosen by the evaluator (default score threshold 0.05 for decoding, top-k 100), and also stored for the best validation epoch.
- **Test time.** `test_time_ms_per_image` is measured over the validation loader after warm-up, excluding checkpoint I/O.
- **What is not claimed.** Every number in this README is measured or computed from the committed artefacts (`metrics.json`, `multi_iou.json`, `audit/inference.json`, `audit/manifest.json`, `demo/logs/`); nothing is estimated or borrowed from a paper. The decoder includes greedy NMS, so the reported mAP already reflects it.

---

## RAG design (Phase 3)

### Corpus documents

`build_index` constructs documents from three sources. Every document carries `{doc_id, source, section}` and image documents also carry `image_id`.

| Document | Source tag | Contents |
|---|---|---|
| Dataset summary | `dataset_summary` | Image/annotation totals, split counts, resolution range, boxes per image, box-area stats, licences, annotator/prompt/threshold. |
| Per-split statistics | `split_stats_train`, `split_stats_val`, `split_stats_all` | Images, annotations, boxes per image, area stats, empty-image count. |
| Per-class statistics | `per_class_stats` | Category id/name, annotation and image counts, area and boxes-per-positive-image stats. |
| Image record (one per image) | `image` (`doc_id=image_<id>`) | Id, file, split, resolution, box count, box area/width/height, largest-box coverage, licence, author, source URL, Commons title. |
| Annotation quality | `annotation_quality_train`, `_val`, `_all` | Live duplicate/overlap/tiny/extreme-aspect counts and examples. |
| Licence / manifest | `licences`, `scrape_manifest` | Licence grouping and provenance summary. |
| Training config | `training_config` | Every field in `runs/circuitnet/config.json` plus optimiser/scheduler/loss notes. |
| Training history | `training_history` (`history_<a>_<b>`) | Metric rows grouped five epochs at a time. |
| Final metrics | `final_metrics` | Final mAP/P/R/F1/loss, best epoch, parameter count, test time, per-class rows. |
| Best epoch / overfitting | `best_epoch` | Best epoch, best validation loss, train–validation gap and a verdict. |

### Chunking

`chunk_text` is a recursive character splitter:

- target **800** characters (the accepted band is 700–900),
- **120** characters of overlap between consecutive chunks,
- separators in order: paragraph (`\n\n`), line (`\n`), sentence (`. `, `? `, `! `, `; `), word (space), then a hard character split,
- no chunk exceeds `800 + 120` characters,
- every input atom survives in at least one chunk.

The overlap is a suffix of the previous chunk, so a fact split across a boundary still appears intact in the next chunk. Each chunk is written to `audit/chunks.jsonl` with `chunk_id = "<doc_id>#<i>"`.

### Embeddings and index

- Default: `sentence-transformers/all-MiniLM-L6-v2`, 384-d, `normalize_embeddings=True`.
- Alternative: `--embed-backend ollama` → `nomic-embed-text`, 768-d via `POST /api/embed`.
- Vectors are L2-normalised and stored as `float32` in `audit/embeddings.npy`.
- `audit/index.faiss` is a FAISS `IndexFlatIP` of the same vectors.
- `audit/manifest.json` stores `built_at`, backend, model, dimension, document/chunk counts, chunk size/overlap, SHA-256 hashes of every input file, and the file map.
- `build` without `--rebuild` reuses a compatible index. A backend/model/dimension mismatch is refused:
  `Dimension mismatch ... The index is stale; run python llm_auditor.py build --rebuild.`

### Retrieval

`retrieve(question, k=6, where=None)`:

1. Expands the question with domain synonyms (`mAP`/`AP`, `boxes`/`annotations`, `overfit`/gap, `tiny`/`small`, `licence`/`license`, `lr`/learning rate). The original question is preserved for reranking.
2. Embeds the expanded query with the index's own backend and model.
3. Searches a pool of up to `6k` chunks with `IndexFlatIP` (`20k` when a metadata filter is supplied so the filter has enough candidates).
4. Adds a small deterministic metadata boost (`+0.04` per question token that matches `source`/`doc_id`/`section`, capped at `+0.16`), plus `+0.60` when the question names `image N` and the candidate is `image_N`. This fixes the common failure where a quality document outranks the dataset summary for "how many images/annotations" because both mention counts. The chunk body is never used for the boost.
5. Optionally filters by metadata (`where={"section": "training"}`), then returns the top `k` as `{text, score, source, doc_id, section}`.

### Tools

All five are real Python functions. `call_tool` returns a JSON-serialisable dict and never lets a tool exception escape the loop.

| Tool | Signature | Reads | Returns |
|---|---|---|---|
| `query_coco_stats` | `split="train", group_by="class", top_k=10` | COCO files live | Totals, boxes/image, box-area stats, image size stats, per-class / per-split / per-image groups. |
| `check_annotation_quality` | `split="train", iou_threshold=0.7, min_area=64, max_aspect=6.0` | COCO files live | Overlapping/duplicate pairs, tiny boxes, extreme-aspect boxes, ids and counts. |
| `plot_training_curve` | `metric="val_loss", smooth=1` | `history.csv` | Saves `audit/plots/<metric>.png`; returns path, best epoch, min/max/final and train–validation gap. Matplotlib `Agg`. |
| `render_annotations` | `image_id, split="train"` | COCO + raw image | Decodes RLE, draws mask overlay + box + score, saves `audit/renders/image_<id>.png`; returns absolute path and box list. |
| `retrieval_eval` | `k=5` | The packaged 12-question set (CLI `eval`; not offered to the chat model, which used to prefer it over answering) | `hit@k`, MRR and per-question ranks. |

`query_coco_stats` and `check_annotation_quality` read the COCO JSON on every call; they never answer from the vector index.

### Tool-calling loop

- OpenAI SDK client: `base_url=http://127.0.0.1:11434/v1`, `api_key="ollama"`, model `qwen2.5:3b-instruct`, `temperature=0.1`.
- The strict system prompt says: answer only from retrieved context and tool results, cite `[source]`, say "Not in the dataset." when unsupported, never invent numbers.
- The first user message already contains the retrieved chunks, so a small model can answer even if it ignores tools.
- Up to **6 rounds**. Tool calls are parsed, executed and fed back as `role="tool"` messages.
- Guards: malformed JSON arguments become a tool error message; unknown tools are rejected; repeated identical calls return the cached result with a `_note`; after the round limit the harness synthesises an answer from collected tool results plus retrieval.
- Each chat request has a timeout and one retry. If Ollama is unreachable, or the loop errors, the deterministic fallback runs.

### Offline fallback

`mode="offline-fallback"` is clearly labelled in the JSON and in the printed footer. It:

1. always retrieves top-k,
2. routes to tools by keyword (`quality/duplicate/tiny/aspect` → quality audit; `loss/curve/overfit/gap` → plot; explicit `image N` + `render/resolution/box count` → render; `how many/count/split/licence/dataset` → COCO stats; retrieval-eval phrases → `retrieval_eval`),
3. extracts exact figures from retrieved chunks for config and final metrics (batch size, LR, weight decay, best epoch, mAP/P/R/F1, resolution, box count, licences),
4. composes an answer that names each tool call and quotes the retrieved evidence.

The fallback never computes a number that is not present in a tool result or a retrieved chunk, and questions the corpus cannot answer (`how many dogs`, `mAP on the test split`) are refused before routing.

---

## Tool-calling transcript

Real runs against the real corpus (217 images / 410 boxes) with the local
`qwen2.5:3b-instruct`. Loader progress and the Hugging Face warning are trimmed;
tool lines and answers are verbatim from `demo/logs/05_audit_questions.log`; retrieved-source lists are trimmed.

**Scenario 1 — live statistics over the COCO JSON (`query_coco_stats`).**

```text
$ python llm_auditor.py ask "How many images and boxes are in the training split, and what is the median box area fraction?" --verbose

[retrieve] 6 chunks
[tool] query_coco_stats({"split": "train", "group_by": "image"}) -> 185 images, 350 annotations, boxes/image mean 1.89
In the training split, there are 185 images and 350 boxes. The median box area fraction in the training split is 0.259.
[mode: llm]
```

**Scenario 2 — recomputing annotation quality from the boxes (`check_annotation_quality`).**

```text
$ python llm_auditor.py ask "How many box pairs overlap above IoU 0.7 in the train split, what is the largest overlap, and what is the smallest box area?" --verbose

[retrieve] 6 chunks
[tool] check_annotation_quality({"iou_threshold": 0.7, "max_aspect": 6, "min_area": 64, "split": "train"})
       -> 0 pairs at or above IoU 0.7 (max pair IoU 0.5917), 0 tiny boxes, 21 extreme-aspect boxes
In the train split, there are no box pairs that overlap above an IoU threshold of 0.7. The smallest box area in the train split is 27200.0 px². The largest overlap pair has an IoU of 0.5917.
[mode: llm]
```

That last number is a genuine finding: 21 of the 350 training boxes are thinner
than 1:6 (6.0%), exactly the kind of auto-label artefact the auditor is meant to
surface; the tool also reports mask fragmentation and class balance.

**Scenario 3 — reading the training log and rendering a plot (`plot_training_curve`).**

```text
$ python llm_auditor.py ask "Show the validation loss curve over the last 20 epochs." --verbose

[retrieve] 6 chunks
[tool] plot_training_curve({"metric": "val_loss", "smooth": 1})
       -> best epoch 49, val_loss min=5.365929 max=18.83769, overfit gap=0.785561,
          plot=.../audit/plots/val_loss.png
The best epoch is 49 with a validation loss of 5.365929. The overfitting gap is 0.785561.
[mode: llm]
```

**Scenario 4 — decoding an RLE mask and drawing it (`render_annotations`).**

```text
$ python llm_auditor.py ask "Render image 37 and report its resolution and how many boxes it has." --verbose

[retrieve] 6 chunks
[tool] render_annotations({"image_id": 37, "split": "val"})
       -> image 37 (split train, 2048x1481), 3 boxes, rendered to .../audit/renders/image_37.png
The rendered image 37 from the train split has the following details:
- Resolution: 2048 x 1481 pixels
- Number of boxes: 3
[mode: llm]
```

The requested split was `val`, but image 37 lives in train; the tool resolves the
real split from the COCO `split` field and reports it instead of echoing the guess.

A fifth question — "What was the best epoch, its validation loss, and did early
stopping trigger?" — was answered from the index without a tool call, quoting
epoch 49, loss 5.366 and `stopped_early: False`.

**Offline fallback** is labelled explicitly and still cites retrieved evidence and tool results,
so the CLI degrades gracefully on a machine without Ollama:

```text
$ python llm_auditor.py ask "What batch size and learning rate were used, and which epoch was best?" --offline

Offline fallback: no local LLM was available, so this deterministic router used the vector index and live tools directly. Every number below comes from those results.
Answer: batch size 8; learning rate 0.003; best epoch 49.
[mode: offline-fallback] deterministic router; no LLM was used.
```

## Reproducibility

**Pinned environment.** `requirements.txt` pins every direct dependency to the versions in the working `.venv` (Python 3.12, torch 2.15.0+cpu, faiss-cpu 1.16.0, sentence-transformers 6.3.0, openai 3.62.2). CPU wheels come from `https://download.pytorch.org/whl/cpu`.

**Seeds.**

| Stage | Seed / determinism |
|---|---|
| Train/val split | 42, 85/15 by image |
| Dataset augmentation | `np.random.default_rng(seed + index + epoch·100003)`, seed 42 → deterministic per (sample, epoch); validation is deterministic |
| Training | 42 (Python, NumPy, torch), manual loop, fixed epoch order |
| Retrieval | Exact FAISS search; embeddings are deterministic given the model |
| LLM | `temperature=0.1`; the tool loop is deterministic in its guards, but a sampled model is not bitwise reproducible |

**Expected runtimes (12-core CPU, no GPU).**

| Stage | Target / measurement |
|---|---|
| Phase 1, 219 images | Measured **~15 min** scrape + **~50 min** annotate on 4 threads |
| Phase 2, 60 epochs | Measured **32 min** (32 s / epoch, 185 train images, 384 px) |
| Phase 3, fixture index | Measured **0.6 s** for 23 chunks after the MiniLM weights were cached |
| Phase 3, real index | Measured about **6 s** for 265 chunks / 251 documents (about a minute including model load) |

Real-corpus retrieval quality: **hit@5 = 1.000, MRR = 0.9167** on the 12-question
labelled set. The fixture numbers in `tests/test_auditor.py` (hit@5 = 1.000,
MRR = 0.9028) are kept as a regression check, not as a benchmark.

**Verify the Phase 3 contract.**

```bash
.venv/bin/python tests/test_auditor.py
```

The script creates a schema-correct fixture, builds and reloads the index, checks chunker invariants, asserts every tool is JSON-serialisable, runs five offline questions, and performs a real LLM tool-call round-trip when Ollama is up (otherwise it prints a clear skip message).

The repository also ships an end-to-end acceptance check that reads the real artefacts:

```bash
.venv/bin/python scripts/verify_deliverables.py
```

`make audit-build` and `make audit-ask` wrap the Phase 3 commands if you prefer Make targets.

---

## Ethics and licensing

- **Source and provenance.** Images come from Wikimedia Commons. Every image record stores `source_url`, `author`, `commons_title` and a `license` id; `scrape_manifest.jsonl` stores the same provenance for the raw download. Attribution is therefore available at image granularity, not only in aggregate.
- **Licence respect.** The pipeline records the Commons licence string (for example CC BY-SA 4.0 or CC BY 4.0). Share-alike and attribution obligations attach to the images, not to the code. A downstream user must preserve the recorded attribution and licence when redistributing the images or derivatives.
- **No personal data.** The scrape targets product photographs, not people. Author names are the Commons attribution strings required by the licence.
- **Polite scraping.** Requests are rate-limited and go through the public Commons pages; the scraper does not bypass authentication or paywalls.
- **Automatic labels are not ground truth.** Grounding DINO + SAM output is noisy. The Phase 3 quality audit reports duplicates, tiny boxes and extreme aspect ratios so the noise is measured and disclosed, not hidden. Any high-stakes use needs human verification.

---

## Limitations and what I would do next

**Current limitations.**

- One class only. The evaluator and the detector are built for `circuit_board`, not component-level detection (resistors, ICs, connectors).
- Automatic labels inherit Grounding DINO/SAM errors: missed small boards, merged neighbouring boxes and occasional false positives. The quality report quantifies some of this but does not fix it.
- **Boxes are loose, not missed.** Mean best IoU on the validation set is 0.496 and the median
  predicted/GT area ratio is 1.27, so AP falls from 0.757 at IoU 0.1 to 0.148 at IoU 0.75.
  The calibration above raises AP@0.5 from 0.375 to 0.402 and F1 from 0.472 to 0.517, but it
  barely changes mean IoU: the heatmap finds the boards, while the width/height regression is
  the remaining bottleneck (IoU-aware or log-space regression instead of plain L1 on cells).
- The auditor's LLM is a 3B model. It is good at routing and short grounded answers, but it can be verbose, occasionally emits a tool call as text, and should not be trusted for arithmetic it was not given.
- Retrieval is exact flat inner product. That is ideal for this corpus but would need an approximate index and a reranker at millions of chunks.
- The offline router is keyword-based. It covers the documented intents and stays grounded, but it is not a general question answerer.

**Next steps.**

1. Add a human-in-the-loop verification pass for low-confidence boxes and tiny masks, and feed corrections back into the COCO files.
2. Add a cross-encoder reranker (or a small learned router) on top of the FAISS candidates, and evaluate it against the same 12-question set.
3. Extend annotations to components and add a multi-class head; keep the same CenterNet decode and AP protocol.
4. Add an OCR/board-text tool so questions about silkscreen labels can be answered from the image, not only from metadata.
5. Quantise the detector and cache embeddings to cut cold-start time; add an incremental index update when new images arrive.
6. Grow the labelled retrieval set beyond 12 questions and report confidence intervals, not a single hit@k.

---

## End-to-end demo run

One clean run of the whole pipeline, from an empty `data/` directory to a
grounded answer. Every block below is copied from the committed logs in
`demo/logs/` (the wrapper is `scripts/demo.sh`, which tees each phase). The
scrape block shows the resumable re-run: the initial download is not repeated
here because it would re-hit Wikimedia Commons for 219 files.

```text
$ python collect_and_annotate.py scrape --max-images 219
14:13:33 INFO    augle: Starting scrape: 219 images already present, target 219
14:13:33 INFO    augle: Target already satisfied; nothing to do
14:13:33 INFO    augle: Done: 219 images available
```

```text
$ python collect_and_annotate.py annotate --validate
14:14:30 INFO    augle: Annotation: 219 images total, 219 cached, 0 to process
14:14:30 INFO    augle: Raw annotations: 219 images processed, 217 with boxes (411 boxes), 2 with none, 0 unusable masks dropped
14:14:30 INFO    augle: Wrote COCO: all=217 imgs/410 boxes, train=185/350, val=32/60
14:14:52 INFO    augle: VALIDATION SUMMARY
14:14:52 INFO    augle: all         217      410     1.89       0.2563  CC BY-SA 4.0:101, CC BY 2.0:37, CC BY-SA 3.0:28, ...
14:14:52 INFO    augle: train       185      350     1.89       0.2595  CC BY-SA 4.0:84, CC BY 2.0:34, CC BY-SA 3.0:23, ...
14:14:52 INFO    augle: val          32       60     1.88       0.2542  CC BY-SA 4.0:17, CC BY-SA 3.0:5, CC BY 2.0:3, ...
14:14:52 INFO    augle: Validation passed
14:14:52 INFO    augle: Done: 217 images annotated
```

One annotation was dropped inside the writer: image 127 received two identical
boxes, and the `IoU > 0.90` dedupe removes the duplicate on every rebuild (the
log line is emitted whenever the dedupe fires).

```text
$ python train.py --epochs 60 --img-size 384 --batch-size 8 --out runs/circuitnet
[data] train=185 val=32 img_size=384 batch=8 workers=4
[model] CircuitNet params=4,467,717 device=cpu
epoch   1/60 | train  15.1003 val  17.4081 | lr 3.00e-03 | mAP@0.5 0.0004 P 0.004 R 0.100 F1 0.007 |   60.9s | no_improve 0/15
...
epoch  60/60 | train   4.6725 val   5.4663 | lr 9.38e-05 | mAP@0.5 0.3704 P 0.750 R 0.350 F1 0.477 |   34.7s | no_improve 11/15
[done] best_epoch=49 epochs_run=60 stopped_early=False best_val_loss=5.3659 mAP@0.5=0.3753 inference=45.03 ms/img

$ python scripts/evaluate.py --run-dir runs/circuitnet     # greedy NMS + calibration + PR curve
{"AP@0.5": 0.4017, "precision": 0.7931, "recall": 0.3833, "f1": 0.5169, ...}

$ python scripts/eval_multi_iou.py                       # localisation sweep
AP@0.1=0.7569 AP@0.3=0.5446 AP@0.5=0.4017 AP@0.75=0.1475
mean best IoU=0.496 median=0.5176 | pred/GT area ratio mean=1.992 median=1.273
```

The per-epoch mAP in the training log above was recorded before the box
calibration. The calibrated final evaluation is 0.402; the raw-box value is
0.375.

```text
$ python llm_auditor.py build --rebuild
{"num_documents": 251, "num_chunks": 265, "dim": 384, ...}

$ python llm_auditor.py eval
hit@5 = 1.0 | MRR = 0.9167 | n = 12

$ python llm_auditor.py ask "How many images and boxes are in the training split, and what is the median box area fraction?" --verbose
[retrieve] 6 chunks
[tool] query_coco_stats({"split": "train", "group_by": "image"}) -> 185 images, 350 annotations, boxes/image mean 1.89
In the training split, there are 185 images and 350 boxes. The median box area fraction in the training split is 0.259.
```

```text
$ python scripts/verify_deliverables.py
...
51/51 checks passed
```

---

## Results

All numbers below come from the committed artefacts (`data/annotations/*.json`,
`runs/circuitnet/metrics.json`, `audit/manifest.json`) on a 12-core i5-12450H CPU
with no GPU.

### Phase 1 — corpus and annotations

| Metric | Value |
|---|---|
| Unique images downloaded (Playwright, Wikimedia Commons) | **219** (one byte-identical re-upload removed by content hash) |
| Images with ≥ 1 box after Grounding DINO + SAM | **217** (2 contain no detectable board, 0 empty) |
| Annotations | **410** (1.89 boxes / image; 411 raw → 1 duplicate dropped) |
| Median box area fraction | 0.26 (p10 0.04, p90 0.65) |
| Image resolutions | 1 024–2 048 px long side, median 2 048 px (22.8 % are 1 024–2 047 px) |
| Train split | 185 images / 350 boxes |
| Val split | 32 images / 60 boxes |
| Schema validation | **PASS**, 0 errors |
| Licences (217 images) | CC BY-SA 4.0 101, CC BY 2.0 37, CC BY-SA 3.0 28, CC BY 4.0 17, CC BY-SA 2.0 11, Public domain 8, CC0 6, CC BY 3.0 5, GFDL 1.2 2, FAL 2 |

The byte-identical duplicate is removed at manifest load by content hash; the
regression test is `tests/test_coco.py::test_manifest_dedupes_identical_files`.

Wall-clock on 4 threads: **~15 min** scrape, **~50 min** annotate (Grounding DINO
+ SAM). Every image record carries its Commons title, author, licence and
description URL.

### Phase 2 — detector

| Metric | Value |
|---|---|
| Model | `CircuitNet`, 4 467 717 parameters, trained from scratch |
| Epochs | 60 (best epoch 49, early stopping armed at patience 15, not triggered) |
| Best val loss | 5.366 |
| **mAP@0.5** | **0.402** |
| Precision / recall / F1 @ best-F1 threshold | 0.793 / 0.383 / 0.517 |
| AP @ IoU 0.10 / 0.30 / 0.50 / 0.75 | 0.757 / 0.545 / 0.402 / 0.148 |
| Inference | 29.5 ms / image (384 px, batch 1, 4 CPU threads, forward + decode; `demo/logs/08_inference.log`) |
| Training time | 32 min (32 s / epoch, measured) |

Reading the IoU sweep: the detector *finds* boards reliably but its boxes are
loose, which is the expected ceiling for a 4.5 M-parameter from-scratch model
trained on 185 images whose labels are themselves machine-generated.

The headline metrics include one post-processing correction: predicted boxes are
shrunk around their centre by width ×0.95 and height ×0.80, factors fitted on the
training split and applied after NMS. It lifts AP@0.5 from 0.375 to 0.402 and F1
from 0.472 to 0.517 without retraining, but mean best IoU stays at 0.496 — it
improves the thresholded score, not the underlying regression.

### Phase 3 — auditor

| Metric | Value |
|---|---|
| Documents / chunks indexed | 251 / 265 |
| Chunk size / overlap | 800 / 120 characters, recursive splitter |
| Embedding model | `all-MiniLM-L6-v2` (384-d), FAISS `IndexFlatIP` |
| Retrieval hit@5 / MRR (12 labelled questions) | **1.000 / 0.917** |
| Custom tools | 4 offered to the model (`query_coco_stats`, `check_annotation_quality`, `plot_training_curve`, `render_annotations`) + a `retrieval_eval` CLI |
| Tool-call scenarios demonstrated | 4 (live counts, quality recomputation, metric plotting, mask rendering) |
| Audit finding | 21 / 350 training boxes (6.0 %) have aspect ratio > 6 |

Figures: `scripts/figures/dataset_samples.png` (boxes + SAM masks),
`scripts/figures/dataset_stats.png`, `scripts/figures/augmentations.png`,
`scripts/figures/training_curves.png`, `scripts/figures/val_pr_curve.png`.

![Ground-truth boxes and SAM masks on validation images](scripts/figures/dataset_samples.png)

![Dataset statistics: boxes per image, box area fraction, annotations per split](scripts/figures/dataset_stats.png)

![The same affine matrix applied to image, boxes and masks — eight augmented views](scripts/figures/augmentations.png)

![Training curves: loss, validation mAP@0.5, and the ReduceLROnPlateau steps](scripts/figures/training_curves.png)

![Precision-recall curve on the 32-image validation split](scripts/figures/val_pr_curve.png)

---

## Deliverables checklist

| Requirement | Where it is satisfied | How to verify |
|---|---|---|
| Phase 1 scraper + Grounding DINO + SAM + COCO writer/validator | `collect_and_annotate.py` | `python collect_and_annotate.py --help`; inspect `data/annotations/*.json` |
| COCO schema and invariants | `SPEC.md` §2, this README, `data/annotations/*.json` | `python -c "import json; ..."` or the Phase 1 validator |
| Phase 2 preprocessing + augmentation + DataLoader | `dataset.py` | `python -c "from dataset import build_datasets; ..."` |
| Phase 2 custom CNN, focal + L1 loss, manual loop, scheduler, early stop | `train.py` | `python train.py --epochs 1 --no-tensorboard` |
| Phase 2 artefacts (`best.pt`, `metrics.json`, `history.csv`, `config.json`) | `runs/circuitnet/` | `ls runs/circuitnet` |
| Evaluation: 101-point AP at IoU 0.5 | `train.py` (`match_and_ap`) + this README | `python -c "from train import match_and_ap; ..."` |
| Phase 3 ingestion + chunking + metadata | `llm_auditor.py` (`_build_documents`, `chunk_text`) | `python llm_auditor.py build`; inspect `audit/chunks.jsonl` |
| Phase 3 embeddings (MiniLM default, Ollama option) | `llm_auditor.py` (`_embed_texts`, `--embed-backend`) | `python llm_auditor.py build --embed-backend ollama` |
| Phase 3 FAISS flat index + manifest + hashes | `llm_auditor.py` (`build_index`) | `ls audit/index.faiss audit/manifest.json` |
| Phase 3 retrieval with metadata filter + query expansion | `llm_auditor.py` (`retrieve`, `expand_query`) | `python llm_auditor.py ask "..." --verbose` |
| Five real tools, JSON-serialisable | `llm_auditor.py` (`TOOLS`, `call_tool`) | `python llm_auditor.py tools`; `tests/test_auditor.py` |
| Tool-calling loop + guards + timeout/retry | `llm_auditor.py` (`ask`, `_ask_llm`) | `python llm_auditor.py ask "..." --verbose` |
| Offline deterministic fallback, labelled | `llm_auditor.py` (`_offline_answer`) | `python llm_auditor.py ask "..." --offline` |
| CLI: `build`, `ask`, `chat`, `eval`, `tools` | `llm_auditor.py` (`main`) | `python llm_auditor.py --help` |
| Strict grounded system prompt | `llm_auditor.py` (`SYSTEM_PROMPT`) | inspect the constant / run a question |
| Tests (4 suites) | `tests/test_coco.py`, `tests/test_dataset.py`, `tests/test_train.py`, `tests/test_auditor.py` | `.venv/bin/python tests/test_coco.py` (repeat for each) |
| 219-image corpus + COCO + licence manifest | `data/` | `du -sh data/raw/images`; `wc -l data/annotations/scrape_manifest.jsonl` |
| Trained weights for inspection | `runs/circuitnet/best_weights.pt` | `python scripts/evaluate.py --run-dir runs/circuitnet --checkpoint runs/circuitnet/best_weights.pt` |
| Figures | `scripts/figures/*.png` | `python scripts/figures.py` |
| Lint | `ruff.toml` | `.venv/bin/ruff check .` |
| Pinned environment | `requirements.txt` | `pip install -r requirements.txt` |
| Reproducibility and seeds | this README, `SPEC.md` | follow the seed table |
| Ethics and licensing | this README, `scrape_manifest.jsonl`, COCO `images[]` | inspect `author` / `source_url` / `license` |

---

**Status.** All three phases are implemented, run end-to-end on the real corpus,
and verified: 219 images scraped, 217 annotated (410 boxes, validation PASS),
`CircuitNet` trained for 60 epochs (mAP@0.5 = 0.402, P/R/F1 = 0.79/0.38/0.52),
and the auditor indexed 251 documents / 265 chunks with hit@5 = 1.000,
MRR = 0.917. `scripts/verify_deliverables.py` passes 51/51 acceptance checks.
Fixtures used by the unit tests are synthetic and labelled as such; every number
in the Results section comes from the real corpus.
