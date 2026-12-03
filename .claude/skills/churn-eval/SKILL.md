---
name: churn-eval
description: Standard evaluation procedure for churn models in this repo. Use whenever a model (baseline, LightGBM, content-feature variant) is evaluated or compared, so every model is judged identically.
---
# Churn model evaluation

All evaluation goes through `src/churn/evaluation/` (`metrics.py` for the calculations,
`evaluator.py` for the `Evaluator` that runs them for every model). If a function below does not exist yet,
create it there (simple, readable code, with a docstring and a unit test in tests/test_evaluate.py).

## Inputs
- `y_true` (0/1 churn within 30 days), `y_score` (predicted probability), on the TEST period only.
- A `segments` DataFrame for the same rows (plan, country, age_band, acquisition_channel).
- Thresholds or k values must have been chosen on VALIDATION data, never on test.

## Metrics to compute (function `evaluate_model`)
1. Base rate (share of positives).
2. PR-AUC (average precision). ROC-AUC as secondary only.
3. Precision, recall and lift at top k% for k in {1, 5, 10, 20}.
   lift@k = precision@k / base rate.
4. Calibration: Brier score, plus a reliability curve (10 quantile bins).
5. Bootstrap 95% confidence intervals (1,000 resamples, fixed seed) for PR-AUC and precision@5%.

## Comparing two models (function `compare_models`)
- Paired bootstrap on the same test rows: report the difference in PR-AUC and precision@5%
  with a 95% CI. Say whether the CI excludes zero.
- Never call a difference meaningful if its CI includes zero.

## Segment check (function `segment_report`)
- PR-AUC, precision@5% and base rate per segment value. Flag segments with fewer than
  200 rows as unreliable. Note any large gaps for the fairness section.

## Outputs
- Save metrics to `artifacts/output/metrics_<model_name>.json`.
- Save plots to `docs/figures/`: PR curve, lift chart, reliability curve (one file each, model name in filename).
- Print a compact table: model | base rate | PR-AUC [CI] | P@5% [CI] | lift@5% | Brier.

## Reporting rules
- Do not report accuracy.
- If PR-AUC is suspiciously high (> 0.9 on realistic data), stop and flag possible leakage.
- Describe results plainly and include the uncertainty.
