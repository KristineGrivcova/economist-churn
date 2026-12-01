# Implementation plan: Economist subscriber churn prototype (6-hour cap)

Task-level tracker for the build. The overview, workflow and `/start-phase` prompts are in `docs/plan.md`. Phase numbers match it (Phase 6, the content comparison, was cut).

## Context
Build, inside 6 hours of implementation time, a reproducible pipeline that goes:
synthetic raw data → monthly (subscriber_id, snapshot_date) rows → point-in-time features →
30-day lapse-at-renewal label → baseline + LightGBM with a time-based split → evaluation → drivers.
The pipeline also supports engagement EDA, an "engaged subscriber" definition, a product one-pager and README notes.
Repo state: scaffold, Makefile skeleton, `src/churn/__init__.py` only, Claude config (hooks, churn-eval
skill, leakage/stats reviewers), research memos D1–D23. No pipeline code exists yet.

Rules that every step follows (CLAUDE.md):
- Features use events strictly before snapshot_date.
- Exclude subscribers who have cancelled or are in a notice period.
- 60-day gaps train→val and val→test.
- Preprocessing is fit on training data only; thresholds are chosen on validation.
- Headline metrics are PR-AUC and top-k; accuracy is never the headline.
- Drivers are described as associations.
- Fixed seeds; `make all` runs end to end.

---

## Status legend
| Mark | Task | Phase |
|---|---|---|
| ✅ | done | **PHASE COMPLETE**: all tasks done and the checkpoint passed |
| 🟡 | in progress | **IN PROGRESS** |
| ⬜ | to do | **NOT STARTED** |
| ✂️ | cut (moved to the README) | **CUT / REDUCED** |

To update: change a task's mark when it's done. At each checkpoint, change the phase badge in its heading,
fill in the "Phase complete" line (clock time and commit), and update the overview table.

---

## Progress overview

| # | Phase | Budget | Checkpoint | Tasks done | Status |
|---|---|---|---|---|---|
| 0 | Pre-work (outside the box) | — | — | 3 / 3 | ✅ **PHASE COMPLETE** |
| 1 | Synthetic dataset + content layer | 0:50 | 0:50 | 12 / 12 | ✅ **PHASE COMPLETE** (took 2:07) |
| 2 | Snapshots, labels, features, leakage test | 1:00 | 1:50 | 0 / 11 | ⬜ NOT STARTED |
| 3 | EDA + engaged-subscriber definition | 0:35 | 2:25 | 0 / 3 | ⬜ NOT STARTED |
| 4 | Split, baselines, LightGBM, calibration, evaluation | 1:15 | 3:40 | 0 / 9 | ⬜ NOT STARTED |
| 5 | Drivers + confounding demo | 0:35 | 4:15 | 0 / 5 | ⬜ NOT STARTED |
| 6 | Content features comparison | — | — | — | ✂️ **CUT** (README note) |
| 7 | Clean-room reproducibility | 0:15 | 4:30 | 0 / 3 | ⬜ NOT STARTED |
| — | Buffer | 1:00 | 5:30 | — | — |
| W | Write-up (outside the box) | — | — | 0 / 4 | ⬜ NOT STARTED |

**Clock used:** 2:07 / 6:00. Phase 1 ran 1:17 over budget. 3:53 remains; Phases 2–7 need 3:40 as planned, so **0:13 spare** (was 1:00 buffer). See the cut order.

**How each phase runs:**
1. `/start-phase` asks the phase's decisions.
2. Implement one task at a time, stopping for review after each, and mark the task ✅.
3. At the checkpoint, verify the exit criteria and mark the phase ✅ **PHASE COMPLETE**.
4. Update `docs/timelog.md`, commit, then apply the "if behind" rule.

---

## ✅ Phase 0: Pre-work (outside the time box) · PHASE COMPLETE
- ✅ Repo scaffold, Claude config, research memos D1–D23
- ✅ Decision logged: 60-day split gap
- ✅ High-level decisions agreed (below) and logged in `docs/decisions.md`.

### High-level decisions (2026-12-01)
1. **Strict 12-month window.** 90-day look-back → snapshots on the 1st of Apr…Nov (8). Candidate split,
   confirmed in Phase 4: train Apr–May | gap Jun | val Jul–Aug | gap Sep | test Oct–Nov.
2. **Price rise late in training** (it affects renewals from about May). Only ~1 training snapshot is post-rise, so flag it.
3. **Content:** News Category Dataset (CC BY 4.0) if `data/raw/news/` exists, otherwise a synthetic catalogue.
4. **Content/LLM:** coarse section shares only in the model. Embeddings/LLM become a README note, with no experiment.

> **Phase complete:** ✅ 2026-12-01, before the clock started

---

## ✅ Phase 1: Synthetic dataset (0:50) · checkpoint at 0:50 · PHASE COMPLETE
**Decisions to ask**
- ✅ monthly/annual plan mix
- ✅ target monthly churn and engagement calibration
- ✅ noise level / effect sizes
- ✅ the 42-category → ~8 coarse section mapping
- ✅ how headlines are re-dated into the window

> Agreed (logged 15:30): 70/30 monthly/annual · ~3% monthly churn · moderate signal (model ROC-AUC ~0.70–0.78, no single input > ~0.70) · offer cuts lapse ~20% (relative), assigned via noisy risk proxy · 7 coarse sections, identity/religion folded into Society · daily totals + article-level reads table · steady inflow of new subscribers · cancellation request = notice period until term end.

**Tasks (12 / 12)**
1. ✅ `content.py: CATEGORY_TO_SECTION`: 42 categories → 7 coarse sections; identity and religion categories folded into `society`; unknown categories raise an error.
2. ✅ `content.py: load_news_catalogue(path)`: keeps headline, category and date; drops authors, link and short_description; adds section.
3. ✅ `content.py: synthetic_catalogue(n, rng)` + `get_catalogue(path, rng)`: real catalogue if the file is present, otherwise the fallback; logs which one is used.
4. ✅ `generate.py: make_subscribers(...)`: ~20k initial base + steady monthly inflow; 70/30 plan mix; price, start date, channel, discount/promo end, auto-renew, country, age band; latent propensities kept in `latent_*` columns (ground truth only).
5. ✅ `generate.py: latent_risk(...)` + monthly latent engagement paths: one noisy equation for all built-in effects, including the price rise (~May); engagement decline comes from the latent path, never from the future outcome. *(Recalibrated after the engagement change: intercepts −4.0 monthly, −2.1 annual; level −0.3, change −1.2; lasting steps 8%/month each way.)*
6. ✅ `generate.py: simulate_engagement(subs, catalogue, rng)`: daily totals table (active days, section articles, device, newsletter, podcast) + article-level reads table with headlines re-stamped into the window. *(Result: 2.2M daily rows, 6.6M reads; 9.5 active days per subscriber-month; lapsers 6.4 → 5.5 active days before expiry; active-days AUC 0.67, trend AUC 0.60.)*
7. ✅ `generate.py: simulate_terms(subs, rng)`: terms, renewals, cancellation requests (notice period runs to term end), auto-renew toggles; calibrated to ~3% monthly churn. *(Result: 3.1% mean after recalibration; May spike from the price rise.)*
8. ✅ `generate.py: assign_retention_offers(...)`: offers go to subscribers who look at risk via a noisy observed proxy; ~20% relative cut in lapse probability; true effect only in `ground_truth.parquet`. *(Result: 8.8% of renewals offered; naive lapse 6.9% offered vs 4.2% not.)*
9. ✅ `generate.py: main()` (`--seed --news --out --checks-out`); `make data` works. Plus `generator_checks.py`, which writes `docs/checks/generator_checks.md` on every run; separate random streams make subscriber data identical with or without the news file; `make setup` creates the env (venv default, `ENV=conda` option) with pinned requirements. *(Result: 16 pass, 0 fail, 5 informational.)*
10. ✅ `docs/data_dictionary.md`: every column, synthetic vs real, calibration source.
11. ✅ `tests/test_generate.py`: same seed gives the same output, churn in the target range, no PII columns, fallback path works, catalogue doesn't change subscriber data. *(12 tests pass in ~5 s.)*
12. ✅ Sanity check: single-feature AUC against lapse. If any is above ~0.70 (agreed signal strength), add noise. *(Strongest: active days, last 28: 0.672; section shares ≤ 0.53. In the checks report.)*

**Checkpoint 1 exit criteria**
- ✅ `make data` runs from a clean state, with and without the Kaggle file
- ✅ tests are green
- ✅ monthly churn is in the agreed range
- ✅ no feature separates churners too cleanly
- ✅ conda path (`make setup ENV=conda`) verified: 12 tests pass; checks report identical to the venv run

**If behind:** use the synthetic catalogue only for now. Wire up the real headlines in the buffer.

> **Phase complete:** ✅ clock 2:07 (15:17–17:24, budget 0:50) · commit `d53f2ff`

---

## ⬜ Phase 2: Snapshots, labels, features, leakage test (1:00) · checkpoint at 1:50 · NOT STARTED
**Decisions to ask**
- ⬜ what counts as a renewal
- ⬜ the notice-period definition
- ⬜ look-back windows
- ⬜ how to handle auto-renew

**Tasks (0 / 11)**
1. ⬜ `snapshots.py: snapshot_dates(...)`: returns Apr 1 … Nov 1.
2. ⬜ `snapshots.py: renewal_due_cohort(terms, t)`: active, expiry in (t, t+30], not cancelled or in a notice period.
3. ⬜ `snapshots.py: label_lapse(cohort, terms)`: 1 if there is no renewal within 30 days after expiry.
4. ⬜ `snapshots.py: build_snapshots(data_dir)`: writes `data/snapshots/snapshots.parquet`.
5. ⬜ `features.py: engagement_features(events, t, windows)`: only events dated `< t`. Active days, articles, recency, breadth, coarse section shares, newsletter/podcast, 28-day trend.
6. ⬜ `features.py: contract_features(subs, terms, offers, t)`: tenure, plan, price, price change at the next renewal, days since promo end, auto-renew as of t, channel, offers before t.
7. ⬜ `features.py: build_feature_table(snapshots, data_dir)`: label kept in a separate column.
8. ⬜ `tests/test_no_leakage.py`: truncate at t and assert identical features; inject future events and assert unchanged; no label or ground-truth columns.
9. ⬜ `tests/test_snapshots.py`: toy cases for the expiry window, exclusions and labels.
10. ⬜ Makefile: `snapshots` also builds the feature table.
11. ⬜ leakage-reviewer subagent + `make review`. Findings addressed or noted.

**Checkpoint 2 exit criteria**
- ⬜ the leakage test is green
- ⬜ the leakage review has no open blockers
- ⬜ row count and base rate per snapshot date look plausible

**If behind:** this phase is never cut. Take the time from Phase 3 (one engaged definition only).

> **Phase complete:** ⬜ clock ___ · commit ___

---

## ⬜ Phase 3: EDA + engaged definition (0:35) · checkpoint at 2:25 · NOT STARTED
**Decisions to ask**
- ⬜ candidate engaged definitions
- ⬜ which definition to adopt

**Tasks (0 / 3)**
1. ⬜ `features.py: engaged_flag(df, rule)`
2. ⬜ `evaluate.py: rate_with_ci(y, groups, n_boot, seed)`: lapse rate per group with a bootstrap CI.
3. ⬜ `notebooks/01_eda.ipynb`: stayers vs lapsers; churn by month (showing the price-rise step); churn by definition with CIs and month-to-month stability.

**Checkpoint 3 exit criteria**
- ⬜ one engaged definition is chosen, with a CI and stability shown
- ⬜ figures are saved to `docs/figures/`

**If behind:** one definition and one comparison plot.

> **Phase complete:** ⬜ clock ___ · commit ___

---

## ⬜ Phase 4: Split, baselines, model, evaluation (1:15) · checkpoint at 3:40 · NOT STARTED
**Decisions to ask**
- ⬜ final split months
- ⬜ recency rule
- ⬜ logistic regression features
- ⬜ LightGBM grid
- ⬜ calibration method
- ⬜ capacity k

**Tasks (0 / 9)**
1. ⬜ `split.py: time_split(...)` + `check_gaps(..., min_days=60)`: raises an error if a gap is too short.
2. ⬜ `model.py: recency_rule_scores(X)`
3. ⬜ `model.py: fit_logistic(X_train, y_train)`: Pipeline (imputer, scaler, one-hot) fit on training data only.
4. ⬜ `model.py: fit_lightgbm(...)`: early stopping on validation, small fixed grid, fixed seed.
5. ⬜ `model.py: fit_calibrator` / `apply_calibrator` (fit on validation), `save_model` / `load_model`.
6. ⬜ `evaluate.py`: `evaluate_model`, `compare_models`, `segment_report`, `choose_k_on_validation`, `main()` (churn-eval skill).
7. ⬜ `src/train.py`: argparse with defaults from the SageMaker `SM_*` environment variables, falling back to local paths; trains all three models; saves to `artifacts/`.
8. ⬜ `tests/test_split.py`, `tests/test_evaluate.py`
9. ⬜ `/run-pipeline`, then stats-reviewer subagent. Findings addressed or noted.

**Checkpoint 4 exit criteria**
- ⬜ `make all` produces the churn-eval table for all three models with CIs, plus the paired Δ against the baseline
- ⬜ test is scored once
- ⬜ PR-AUC is not suspicious (if > 0.9, stop and look for a leak)

**If behind:** use the buffer here first. Then drop the logistic baseline (keep the recency rule), and cut Phase 5 to its minimum.

> **Phase complete:** ⬜ clock ___ · commit ___

---

## ⬜ Phase 5: Drivers + confounding demo (0:35) · checkpoint at 4:15 · NOT STARTED
**Decisions to ask**
- ⬜ SHAP background sample
- ⬜ example subscribers
- ⬜ confounding comparison method

**Tasks (0 / 5)**
1. ⬜ `explain.py: shap_global(model, X_background, X_test)`: interventional TreeSHAP.
2. ⬜ `explain.py: permutation_check(model, X_val, y_val, seed)`
3. ⬜ `explain.py: dependence_plots(top_n=5)` + `example_explanations(n=3)`
4. ⬜ `explain.py: confounding_demo(df, ground_truth)`: three estimates of the offer effect: naive, within risk deciles, and the planted truth.
5. ⬜ `notebooks/02_drivers.ipynb`; `make explain` added to `all`.

**Checkpoint 5 exit criteria**
- ⬜ global drivers are cross-checked against permutation importance
- ⬜ the confounding demo shows naive vs adjusted vs true
- ⬜ all wording describes associations

**If behind:** global SHAP + the confounding demo only.

> **Phase complete:** ⬜ clock ___ · commit ___

---

## ✂️ Phase 6: Content features comparison · CUT
Cut before starting (logged decision: content/LLM feature scope). The model uses coarse section
shares only; constraint 4 is answered as a README note. See `docs/plan.md`.

---

## ⬜ Phase 7: Clean-room reproducibility (0:15) · checkpoint at 4:30 · NOT STARTED
**Tasks (0 / 3)**
1. ⬜ `make clean && make all && make test` without `data/raw/news/`
2. ⬜ Same, with `data/raw/news/` present
3. ⬜ Fix wiring only. If any analysis changes are needed, report them rather than making them.

**Checkpoint 7 exit criteria**
- ⬜ both runs are green from a clean state
- ⬜ the time log is updated
- ⬜ everything is committed

> **Phase complete:** ⬜ clock ___ · commit ___

---

## ⬜ Write-up (outside the time box) · NOT STARTED
1. ⬜ README sections, including the content/LLM note and risk→uplift/experiment design
2. ⬜ `docs/product_summary.md` (one page)
3. ⬜ stats-reviewer pass on all written claims
4. ⬜ final fresh-clone run; secret scan; no data files committed

> **Write-up complete:** ⬜

---

## Cut order (summary)
1. ✂️ Phase 5 down to global SHAP + the confounding demo.
2. ✂️ Phase 3 down to one engaged definition with a CI.
3. ✂️ Drop the logistic baseline (keep the recency rule).

**Never cut:** leakage test, baseline, two-gap time split, calibration, bootstrap CIs, `make all`.

## Verification
- `make clean && make all` completes from a fresh clone, with and without the Kaggle file.
- `make test` passes: generate, snapshots, no-leakage, split gaps, evaluate.
- churn-eval table for recency rule vs logistic regression vs LightGBM, with CIs.
- leakage-reviewer report in `docs/reviews/`; stats-reviewer findings addressed or noted.

## Next step after approval
`/start-phase` Phase 1 (synthetic dataset).
