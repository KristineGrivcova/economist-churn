# Leakage review: Phase 6b restructure (config, data, models, pipeline, evaluation)

Reviewer: `leakage-reviewer` subagent, 2026-12-03. No repo files were edited; probes ran in a scratch folder.

**Verdict: PASS with concerns. No blockers.**

The refactor keeps every leakage guard from the function-based code. The validate step re-run from the code on disk gives checksum `b5612a2e…`, matching the committed `docs/checks/frozen_validation.json`. No feature, cohort rule or date filter changed: every moved file was diffed against HEAD. The concerns are about the new structure. Several guards hold only because today's callers use them correctly, so the next caller could get them wrong, and `docs/architecture.md` says more than the code enforces.

`pytest -q`: 149 passed in `.venv`. Use `make test`: with Anaconda's `python`, 4 test files fail to collect because lightgbm is missing.

## Blockers
None.

## Should-fix

**S1. A `FeatureSet` can name the label, keys or audit columns, and the model will train on them.**
- **Where:** `src/churn/data/features.py` (`FeatureSet`, `select`); `src/churn/models/base.py` (`check_inputs`, `fit`).
- **Problem:** `check_inputs` only checks that X has exactly the model's own feature set. Nothing checks *which* names are in a feature set.
- **Probe:** `FeatureSet("oops", (*BASE_FEATURES.columns, "label", "term_number"))` fitted without complaint and reached validation PR-AUC 1.0.
- **Today:** only `BASE_FEATURES` and `CONTENT_FEATURES` exist, and neither contains a forbidden column.
- **Docs:** `docs/architecture.md` ("never the label, keys or audit columns") claims more than the code enforces.
- **Fix:**
  - **Refuse forbidden names:** `FeatureSet` refuses keys, the label, the term columns, audit columns and `latent_*` names. A stricter option is an allowlist: `FEATURE_COLUMNS` plus `CONTENT_COLUMNS`.
  - **Test it:** a feature set containing `"label"` must raise an error.
  - **Extend the leakage test** to cover every feature set.

**S2. Fitting on training rows only is left to each feature step; the loader doesn't enforce it.**
- **Where:** `src/churn/data/loader.py` (`load(steps=...)`); `src/churn/data/content.py` (`ContentFeatures.fit_transform`).
- **Problem:** every step receives the whole table and must pick out the training rows itself. `ContentFeatures` does this correctly today, and a test proves it.
- **What could go wrong:**
  - **A careless future step:** a step that forgets to filter would fit on test, and no general test would catch it.
  - **No gap check in the step itself:** `fit_transform` doesn't check the gaps. A direct caller, as notebook 03 is, could pass a split whose "train" holds later months.
  - **Already-split tables:** a validation-only or test-only table fails with an unclear error, because PCA is fitted on 0 rows.
  - **No way to score new rows:** there's no `transform()`, so new rows mean fitting again.
- **Fix:**
  - **Better:** change the step interface to `fit(train_rows)` then `transform(table)`, with the loader doing the split. A step then can't see later rows while fitting.
  - **At least:** call `time_split.gaps()` at the start of `fit_transform`, and raise a clear error when there are no training rows.

**S3. The two-run guard proves the second run gives the same validation scores as the first, not that test is scored by the reviewed model.**
- **Where:** `src/churn/pipeline/training.py`; `src/churn/pipeline/content.py`; `Makefile` (`train`, `content`).
- **Problem:**
  - **The freeze can always be rewritten:** `validate` overwrites the freeze every time, and `make train` runs both runs back to back. So a changed model freezes itself again and scores test, with no complaint.
  - **Only the uncommitted copy is checked:** the guard compares with `artifacts/model/frozen_validation.json`, which is gitignored, never with the committed `docs/checks/frozen_validation.json`.
  - **No record that test was seen:** after test is scored, running `validate` again overwrites the record that test was already used.
  - **Not new:** this was the same before the refactor. But `docs/architecture.md` ("by the reviewed model") says more than the code does.
- **Overrides between the two runs:**
  - **Seed:** a change is caught.
  - **Train or validation dates:** a change is caught.
  - **Test dates:** a change is **not** caught. Freezing with October and November, then scoring with November only, scored test (12,457 rows). The freeze doesn't record the split, the gap, the seed or the model names.
  - **Who can change them:** split dates and the gap can't be set from the command line, only from Python.
- **Content comparison:**
  - **Better:** `check_rule` does compare with the committed rule file.
  - **Same gap:** `write_rule` still rewrites the file whenever the fingerprint changes.
  - **Phase 4 predictions unchecked:** it never checks that the Phase 4 predictions it reads came from the frozen Phase 4 model.
- **Fix:**
  - **Record more:** store the split dates, gap, seed, model names and feature-set names in the freeze, and check them in score-test.
  - **Check the committed copy:** compare with the committed `docs/checks/frozen_validation.json` as well.
  - **Lock after test:** refuse to overwrite a freeze once test has been scored, unless forced explicitly.

**S4. A refused score-test run still overwrites the saved models.**
- **Where:** `src/churn/pipeline/training.py` saves the models before checking the freeze; `src/churn/pipeline/content.py` does the same.
- **Probe:** freeze with seed 42, then run score-test with seed 7. The run was refused, but `lightgbm.txt` and `logistic.joblib` had been replaced.
- **What could go wrong:** `make explain` would then explain a model that was never reviewed. This was the same before the refactor.
- **Fix:** in score-test mode, save only after the freeze check passes.

**S5. The 60-day gap can be overridden, although `config.py` calls it a fixed definition.**
- **Where:** `src/churn/config.py` (the `min_gap_days` field); `src/churn/data/splits.py`.
- **Probe:** `min_gap_days=0` with validation in July is accepted: a 30-day gap, while June's labels aren't known yet.
- **Fix:**
  - **Fix the gap:** remove `min_gap_days` from `PipelineConfig`, or have `TimeSplit` enforce at least 60 days.
  - **Record it:** write the gap used into `model_info.json`.

## Notes

**N1. Gaps in the loader's checks.** None is a leak today, because models only read their feature set. Each matters if S1 isn't fixed.
- **No column allowlist:** a table with extra columns, such as a cancel date or a stale `content_pc_01`, still passes. Today the table has exactly 8 non-feature columns: `subscriber_id`, `snapshot_date`, `term_number`, `term_start`, `term_end`, `label`, `country` and `age_band`.
- **No cohort date checks:** `term_start < snapshot_date < term_end <= snapshot_date + 30` isn't checked, though it would be cheap to check.
- **No label-maturity check at load:** it's checked only when the table is built.
- **No check for infinite values:** for example, a price change when the price paid is 0. That's a data-quality issue, not a leak.

**N2. Places that still use the default split.** In the pipeline, the split flows consistently from `PipelineConfig`. These places don't follow it:
- **Notebook 03:** it calls `ContentFeatures.fit_transform(..., TimeSplit())` directly. That uses the default split, skips the loader's checks and ignores the configured snapshot path. Fix: use `ChurnDataLoader(config).load(steps=[content])`.
- **`TimeSplit()` with no arguments:** it falls back to the defaults, which makes it easy to bypass a config. Consider making the dates required.
- **Shared split dates:** `split_dates` is a plain dict shared with the loader's split. Changing it after the loader is built changes the split in place.
- **Not the split, but also ignoring the config:**
  - the Evaluator hard-codes `artifacts/figures`;
  - `load_offer_truth` defaults to `data/processed`.

**N3. Two ways to choose model inputs.** `get_xy` is still there and still tested by the leakage tests, but the pipeline uses `DataSplit.inputs`. Notebook 02's text still says inputs come only through `get_xy()`. Fix: drop `get_xy`, or point the leakage tests at `DataSplit.inputs`.

**N4. LightGBM category levels after loading.** A loaded model matches the saved levels to columns by position. A future feature set with the text columns in a different order would swap them silently. This is a correctness risk, not a leak. Fix: match levels by the booster's feature names.

**N5. The recommended model was chosen on test, under a rule written in advance.** This is unchanged from before and logged. The recommended model's test number is therefore slightly optimistic. Mention this in the write-up.

**N6. Test coverage of the new structure.** No test covers:
- a refused run leaving the saved models untouched, since the pipeline test uses the rules only;
- a feature step that fits on all rows;
- test-date or gap changes made after the freeze.

## Checked and fine
- **Moved data code:** apart from imports, the new classes and moved constants, it is unchanged. Every date filter is still "strictly before the snapshot".
- **Model inputs:** `fit` and `score` pass models exactly `FeatureSet.select(rows)`. Prediction files copy keys, label and segments only into their output.
- **Logistic:** imputation, scaling and one-hot encoding are fitted on training rows inside its pipeline. Its penalty is chosen on validation.
- **LightGBM:** its category levels come from training rows. Validation is used only for early stopping and choosing settings.
- **Content features:** the PCA is fitted on training rows only, and a test proves it. The embedding model is pretrained and pinned.
- **Calibration:** it is fitted on validation only, cross-fitted by subscriber.
- **The loader:** it never fills in missing values.
- **The split:** gaps are measured in days (61 and 61), gap months are dropped, and every period must have rows.
- **The guard:** the default config reproduces the committed checksum, and a seed change is refused.
- **Evaluation:** top-k cutoffs are ranks within each split, and the drift cutoff comes from validation. Accuracy is never reported.
- **Ground truth:** it is read only in the offer demo and never reaches a model.
