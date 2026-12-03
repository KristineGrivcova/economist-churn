# Targets get filled in as the modules are built. `make all` must always run end to end.
# Every target runs inside the project environment, created by `make setup`:
#   default:  .venv               (make setup;           make all)
#   conda:    economist-churn env  (make setup ENV=conda; make all ENV=conda)
ENV ?= venv
SEED ?= 42
VENV = .venv
CONDA_ENV = economist-churn

ifeq ($(ENV),conda)
PYTHON = conda run --no-capture-output -n $(CONDA_ENV) python
SETUP_STAMP = .conda-env.installed
else
PYTHON = $(VENV)/bin/python
SETUP_STAMP = $(VENV)/.installed
endif
PY = PYTHONPATH=src $(PYTHON)

.PHONY: all setup data snapshots eda features train predict evaluate explain content test check review clean

all: setup data snapshots eda train evaluate explain

# create the environment and install the pinned requirements (re-runs if they change)
setup: $(SETUP_STAMP)

$(VENV)/.installed: requirements.txt
	test -x $(VENV)/bin/python || python3 -m venv $(VENV)
	$(VENV)/bin/python -m pip install -r requirements.txt
	touch $@

.conda-env.installed: environment.yml requirements.txt
	conda env update -n $(CONDA_ENV) -f environment.yml --prune
	touch $@

# synthetic generator; optional headlines in data/raw/news (see docs/data_sources.md)
data: setup
	$(PY) -m churn.data.generate --seed $(SEED) --news data/raw/news --out data/processed

snapshots: setup
	$(PY) -m churn.data.loader

# Notebooks must run in this project's environment, not Jupyter's default "python3" kernel
# (which can point to another Python), so a kernel for this environment is registered first.
KERNEL = economist-churn
REGISTER_KERNEL = $(PYTHON) -m ipykernel install --sys-prefix --name $(KERNEL) \
	--display-name "Python (economist-churn)" > /dev/null
RUN_NOTEBOOK = $(PY) -m nbconvert --to notebook --execute --inplace \
	--ExecutePreprocessor.kernel_name=$(KERNEL) --ExecutePreprocessor.timeout=600

# engagement EDA (Phases 3 and 3b): re-runs the notebook in place and saves figures to
# docs/figures/ (needs snapshots)
eda: setup
	$(REGISTER_KERNEL)
	$(RUN_NOTEBOOK) notebooks/01_eda.ipynb

# Test is scored once the models, settings and calibration are frozen (Phase 4, 2026-12-02).
# train: a validation run freezes the top-5% cutoffs and a fingerprint of the validation
# predictions; the --score-test run must reproduce that fingerprint before scoring test.
SCORE_TEST ?= --score-test
EVAL_SPLIT ?= test

train: setup
	$(PY) src/train.py
	$(PY) src/train.py $(SCORE_TEST)

# Batch prediction: the ranked risk list for one snapshot date, from the saved LightGBM (no
# refit; needs make train). Latest snapshot by default; SNAPSHOT_DATE=2025-10-01 picks
# another. Writes artifacts/predictions/risk_list_<date>.csv. Not part of `make all`.
SNAPSHOT_DATE ?=
predict: setup
	$(PY) src/predict.py $(if $(SNAPSHOT_DATE),--snapshot-date $(SNAPSHOT_DATE))

evaluate: setup
	$(PY) -m churn.evaluation.evaluator --split validation
	$(PY) -m churn.evaluation.evaluator --split $(EVAL_SPLIT)

# Phase 5 drivers and offer demo: re-runs the notebook in place, saves figures to docs/figures/.
explain: setup
	$(REGISTER_KERNEL)
	$(RUN_NOTEBOOK) notebooks/02_drivers.ipynb

# Phase 6 content comparison: an offline comparison, NOT part of `make all` (decision log:
# "make content stays separate"). Needs the extra packages in requirements-content.txt
# (torch, sentence-transformers; first run downloads the model) and the News Category file
# in data/raw/news/ (stops with a message otherwise). Two passes, as in `make train`: the
# validation pass writes the adoption rule to docs/checks/content_rule.json, then test is
# scored once. Writes artifacts/content/, docs/checks/content_result.json and a figure.
# The headline embeddings are built first in their own process (torch and LightGBM crash
# on macOS when loaded together); the comparison then reads the cache in data/content/.
content: setup
	$(PYTHON) -m pip install -q -r requirements-content.txt
	$(PY) -m churn.data.catalogue
	$(PY) -m churn.pipeline.content
	$(PY) -m churn.pipeline.content --score-test
	$(REGISTER_KERNEL)
	$(RUN_NOTEBOOK) notebooks/03_content.ipynb

test: setup
	$(PY) -m pytest -q

check: setup
	$(PYTHON) -m ruff check src tests && $(PY) -m pytest -q

# headless leakage review, output committed as evidence
review:
	mkdir -p docs/reviews
	claude -p "Use the leakage-reviewer subagent to review src/churn/ and src/train.py. Output its report only." > docs/reviews/leakage_review_$$(date +%Y%m%d_%H%M).md

clean:
	rm -rf data/processed data/snapshots artifacts   # keeps data/raw/news
