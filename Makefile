# Targets get filled in as the modules are built. `make all` must always run end to end.
PY = PYTHONPATH=src python3
SEED ?= 42

.PHONY: all data snapshots features train evaluate test check review clean

all: data snapshots train evaluate

# synthetic generator; optional headlines in data/raw/news (see docs/data_sources.md)
data:
	$(PY) -m churn.generate --seed $(SEED) --news data/raw/news --out data/processed

snapshots:
	$(PY) -m churn.snapshots --data data/processed --out data/snapshots

train:
	$(PY) src/train.py

evaluate:
	$(PY) -m churn.evaluate

test:
	$(PY) -m pytest -q

check:
	ruff check src tests && $(PY) -m pytest -q

# headless leakage review, output committed as evidence
review:
	mkdir -p docs/reviews
	claude -p "Use the leakage-reviewer subagent to review src/churn/ and src/train.py. Output its report only." > docs/reviews/leakage_review_$$(date +%Y%m%d_%H%M).md

clean:
	rm -rf data/processed data/snapshots artifacts   # keeps data/raw/news
