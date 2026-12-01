---
description: Run the full pipeline end to end and report results
---
1. Run `make all`.
2. If anything fails, show the error and the likely cause. Do not fix it until I say so.
3. If it succeeds, show a short table of the key metrics from the latest evaluation
   (baseline vs model: PR-AUC, precision@5%, lift@5%, Brier score), and flag anything
   that changed noticeably since the last run.
