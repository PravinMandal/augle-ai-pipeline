#!/usr/bin/env bash
# End-to-end demo: scrape -> annotate -> train -> audit.
# Every step is tee'd to demo/logs/*.log so the run is auditable.
#
#   bash scripts/demo.sh            # full run (30-50 min on a 12-core CPU)
#   FAST=1 bash scripts/demo.sh     # tiny run for a quick sanity check
set -euo pipefail

cd "$(dirname "$0")/.."
PY=.venv/bin/python
mkdir -p demo/logs

if [[ "${FAST:-0}" == "1" ]]; then
  IMAGES=24; EPOCHS=3; LIMIT="--limit 24"
else
  IMAGES=219; EPOCHS=60; LIMIT=""
fi

step() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }

step "1/4 scrape ($IMAGES images)"
$PY collect_and_annotate.py scrape --max-images "$IMAGES" 2>&1 | tee demo/logs/01_scrape.log

step "2/4 annotate (Grounding DINO + SAM)"
$PY collect_and_annotate.py annotate $LIMIT --validate 2>&1 | tee demo/logs/02_annotate.log

step "3/4 train ($EPOCHS epochs, CPU)"
$PY train.py --epochs "$EPOCHS" --img-size 384 --batch-size 8 --out runs/circuitnet 2>&1 | tee demo/logs/03_train.log

step "4/6 inference benchmark"
$PY scripts/bench_inference.py 2>&1 | tee demo/logs/08_inference.log

step "5/6 localisation sweep (AP at several IoU thresholds)"
$PY scripts/eval_multi_iou.py 2>&1 | tee demo/logs/06_multiiou.log

step "6/6 RAG audit index + demo questions"
$PY llm_auditor.py build --rebuild 2>&1 | tee demo/logs/04_audit_build.log
{
  $PY llm_auditor.py ask "What is the overall health of the dataset? Give counts, class balance and any annotation-quality issues."
  $PY llm_auditor.py ask "Did the model overfit? Compare train and validation loss and tell me the best epoch."
  $PY llm_auditor.py ask "Which images have the largest annotated circuit boards? Render one of them."
} 2>&1 | tee demo/logs/05_audit_questions.log

step "done"
$PY scripts/verify_deliverables.py | tee demo/logs/07_verify.log
