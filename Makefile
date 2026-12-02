PY ?= .venv/bin/python

.PHONY: help install scrape annotate train figures audit-build audit-ask test clean

help:
	@echo "make install      create .venv and install requirements"
	@echo "make scrape       download the image corpus with Playwright"
	@echo "make annotate     zero-shot Grounding DINO + SAM labels -> COCO JSON"
	@echo "make train        train CircuitNet from scratch (CPU, ~20 min)"
	@echo "make figures      regenerate README figures"
	@echo "make audit-build  embed COCO + metrics into the FAISS index"
	@echo "make audit-ask    ask the auditor a question (Q=\"...\")"
	@echo "make test         run the unit-test scripts"

install:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) torch torchvision --index-url https://download.pytorch.org/whl/cpu
	uv pip install --python $(PY) -r requirements.txt
	$(PY) -m playwright install chromium

scrape:
	$(PY) collect_and_annotate.py scrape --max-images 220

annotate:
	$(PY) collect_and_annotate.py annotate --validate

train:
	$(PY) train.py --epochs 60 --img-size 384 --batch-size 8 --out runs/circuitnet

figures:
	$(PY) scripts/figures.py

audit-build:
	$(PY) llm_auditor.py build

audit-ask:
	$(PY) llm_auditor.py ask "$(Q)"

test:
	$(PY) tests/test_coco.py
	$(PY) tests/test_dataset.py
	$(PY) tests/test_train.py
	$(PY) tests/test_auditor.py

clean:
	rm -rf runs/* audit/plots audit/renders
