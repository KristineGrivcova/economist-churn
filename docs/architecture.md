# Architecture

How the code is organised, how data flows through it, and where each modelling rule is
enforced. All code is in `src/churn/`. `make all` runs the whole pipeline. `make content`
runs the optional Phase 6 comparison.

## Data flow

```
make data        data/generate.py            synthetic subscribers, terms, events, reads
                       │                      (+ optional News Category headlines)
                       ▼
make snapshots   data/loader.py              ChurnDataLoader.build(): monthly snapshot rows,
                 ├ data/snapshots.py         lapse labels, point-in-time features, strict
                 └ data/features.py          checks → data/snapshots/snapshots.parquet
                       │
                       ▼
make train       pipeline/training.py        TrainingPipeline.run("validate" | "score-test")
                 ├ data/loader.py            ChurnDataLoader.load() → ChurnDataset → DataSplit
                 ├ data/splits.py            TimeSplit: train Apr–Jun | val Aug | test Oct–Nov
                 └ models/                   fit → calibrate → save → predict → freeze / test
                       │
                       ▼
make evaluate    evaluation/evaluator.py     Evaluator: churn-eval for every model, the same way

make predict     pipeline/prediction.py      predict(): load the saved LightGBM + calibrator (no
                 src/predict.py              refit), score one snapshot date, rank, flag top 5%,
                                             grouped SHAP reasons → artifacts/predictions/
                       │
                       ▼
make eda,        analysis/eda.py             notebooks call these and plot; figures go to
make explain     analysis/explain.py         docs/figures/

make content     pipeline/content.py         ContentComparison (offline only): ContentFeatures
                 data/content.py             + the same LightGBMModel with a bigger FeatureSet
```

## Folders

| Folder | What lives there |
|---|---|
| `config.py` | Fixed definitions (seed, split dates, 60-day gap, 90-day look-back) and `PipelineConfig` (paths, seed, split). Defaults are overridden by SageMaker environment variables, and those by `--<setting>` flags. |
| `data/` | Generator, snapshots and labels, features (`FeatureSet`), the article catalogue and embeddings, `TimeSplit`, and the `ChurnDataLoader`. |
| `models/` | `ChurnModel` (base class), the two rules, `LogisticModel`, `LightGBMModel`, `Calibrator` and the registry. |
| `pipeline/` | `TrainingPipeline`, `ContentComparison` and `predict` (batch prediction): the defined sequences of steps. |
| `evaluation/` | `metrics.py` (pure calculations), `plots.py` and `Evaluator`. |
| `analysis/` | EDA, drivers and the offer demo, and the content summaries. These are plain functions that notebooks call. |
| `src/train.py` | Thin SageMaker-compatible entry point for `TrainingPipeline`. |
| `src/predict.py` | Thin entry point for batch prediction (`pipeline/prediction.py`). |

Classes give the structure, and the logic stays in small, tested functions that the
classes call. There is one level of inheritance (`ChurnModel` and its subclasses).

## Adding a model

1. Write a class that extends `ChurnModel`. Implement `_fit(X_train, y_train, X_val, y_val)`
   and `_score(X)`, plus `_save` and `_load` if the model has a file. Set `name`, and set
   `has_probability = False` if it only ranks.
2. Add one line to `MODELS` in `models/registry.py`.

The base class then gives it everything else: the input check, calibration, calibrated
probabilities, saving and loading. `TrainingPipeline` fits it, calibrates it, saves it and
writes its predictions. `Evaluator` scores it exactly like every other model. To give a
model different inputs, pass a different `FeatureSet` (Phase 6 does this).

## Where each rule is enforced

Each guard below is enforced by the code and covered by a test. The leakage review of this
structure is in `docs/reviews/leakage_review_20261203_phase6b.md`.

| Rule | Enforced by |
|---|---|
| Features use only events before the snapshot date | `data/features.py`, `data/content.py`; tested in `tests/test_no_leakage.py` and `tests/test_content.py` |
| Bad data never reaches a model | `check_table` in `data/loader.py`. It stops on missing columns, duplicate keys, labels other than 0/1, blanks outside the allowed columns, negative counts, or shares outside 0–1. |
| A model never sees the label, keys, term dates, audit columns or hidden generator values | `FeatureSet` refuses those columns when it is created, whatever the feature set. `ChurnModel.check_inputs` then requires exactly the model's columns, in order. |
| Time-based split with at least 60 days between periods | `TimeSplit` refuses a minimum gap under 60 days and checks the gaps every time the data is split. The 60 days is not a setting. |
| Preprocessing fitted on training rows only | The logistic pipeline imputes and scales using training rows only. For fitted feature steps such as `ContentFeatures`, the loader passes `fit` only the training rows, then calls `transform` on every row. The loader checks data but never imputes. |
| Settings and calibration chosen on validation, never on test | `fit(train, validation)` and `calibrate(validation)` |
| Test is scored once, by the frozen model | `validate` freezes a fingerprint of the validation predictions and the run settings (split dates, gap, seed, models and their feature sets). `score-test` refits, then scores test only if the fingerprint and settings match. It must also match the committed freeze (`docs/checks/frozen_validation.json`), and once that exists `validate` will not freeze a different model unless `--force-refreeze` is given (to be disclosed). Models are saved only after these checks pass. The content comparison works the same way with `docs/checks/content_rule.json`, and also checks that the Phase 4 predictions it compares against match the committed freeze. |
| Ground truth is never a model input | Only `generate.py`, `snapshots.py` (to refuse it) and `explain.py` (the offer demo) read it; tested in `tests/test_explain.py` |
| Content features stay out of the recommended model | Opt-in only (`ChurnDataLoader.load(steps=[ContentFeatures(...)])`), never in `FEATURE_COLUMNS`; see `docs/privacy_content.md` |

What the guards do not cover: the recommended model was chosen on test under a rule
written before test was scored, so its test numbers are slightly optimistic. The loader
does not yet refuse unexpected extra columns. These limits are stated in the write-up.

## Production gaps

This is a production-style structure, not a deployed system. In particular:

- **Logging.** Progress messages use `print()`, to keep the code simple to read. A
  production system would use Python's `logging` module, with levels, timestamps and a
  route to SageMaker / CloudWatch logs (decision log: "Phase 6b reporting: keep print()").
- **Not built:** model serving, monitoring, scheduled retraining and continuous
  integration. Retraining and monitoring are to be described in the README (write-up).
- **Type hints** are on public methods but are not checked by a tool (no mypy).
