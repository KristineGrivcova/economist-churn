# Implementation plan: Economist subscriber churn prototype (6-hour cap)

Task-level tracker for the build. The overview, workflow and `/start-phase` prompts are in `docs/plan.md`. Phase numbers match it. Phase 6, the content comparison, was cut at the start and restored on 2026-12-03; the full EDA (Phase 3b) was added on the same day.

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
| 2 | Snapshots, labels, features, leakage test | 1:00 | 1:50 | 12 / 12 | ✅ **PHASE COMPLETE** (took 2:30) |
| 3 | EDA + engaged-subscriber definition | 0:35 | 2:25 | 3 / 3 | ✅ **PHASE COMPLETE** (took 1:00) |
| 3b | Full EDA: one chart per engagement feature (added 2026-12-03) | ~0:35 | — | 3 / 3 | ✅ **PHASE COMPLETE** (commit 56a66a9; time not yet logged) |
| 4 | Split, baselines, LightGBM, calibration, evaluation | 1:15 | 3:40 | 9 / 9 | ✅ **PHASE COMPLETE** (commit 12b684d; time not yet logged) |
| 5 | Drivers + confounding demo | 0:35 | 4:15 | 6 / 6 | ✅ **PHASE COMPLETE** (commit d0fd1c7; time not yet logged) |
| 6 | Content features comparison (restored 2026-12-03) | ~1:30 | — | 6 / 6 | ✅ **PHASE COMPLETE** (commit fcf735d; time not yet logged) |
| 6b | Restructure: OOP models, data loader, training pipeline (added 2026-12-03) | ~3:30 | — | 7 / 7 | ✅ **PHASE COMPLETE** (commit c7a62b1; time not yet logged) |
| 7 | Clean-room reproducibility | 0:15 | 4:30 | 3 / 3 | 🟡 IN PROGRESS (fix committed 0ece3fc; time log pending) |
| — | Buffer | 1:00 | 5:30 | — | — |
| 7b | Batch prediction, `make predict` (added 2026-12-03) | — | — | 4 / 4 | ✅ **PHASE COMPLETE** (commit 0ece3fc; time not yet logged) |
| W | Write-up (outside the box) | — | — | 2 / 4 | 🟡 IN PROGRESS |

**Clock used:** 5:37 / 6:00. Phase 1 ran 1:17 over budget, Phase 2 1:30 over and Phase 3 0:25 over. **0:23 remains**; Phases 4, 5 and 7 need 2:05 as planned. Decided at Phase 3: no further cuts; finish properly past the cap and disclose the overrun in the README with the time log (decision log: *No further cuts*).

**Scope added 2026-12-03:** the full EDA (Phase 3b) and the full content comparison (Phase 6) are back in. Nothing is cut now. Order: Phase 3b → Phase 6 → Phase 6b (restructure, added 2026-12-03) → Phase 7, so the clean-room check runs last and covers the final code. All of this is past the 6-hour cap and goes in the README with the time log.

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

> **Phase complete:** ✅ clock 2:07 (budget 0:50) · commit `d53f2ff`

---

## ✅ Phase 2: Snapshots, labels, features, leakage test (1:00) · checkpoint at 1:50 · PHASE COMPLETE
**Decisions to ask**
- ✅ what counts as a renewal
- ✅ the notice-period definition (cancellation_request in [term_start, t))
- ✅ look-back windows (7/28/90 from the brief; trend, short history, sections, offers)
- ✅ how to handle auto-renew (feature as of t, from the brief; segment reporting in Phase 4, D4)
- ✅ grace-period subscribers; next-renewal price; output layout; 1st-of-month gap (found during task 2)
- ✅ recency when there's no activity; NaN scope for short history; device feature (found during task 5)
- ✅ no-promo encoding (found during task 6)

> Agreed (logged 18:43, 22:48 and later): exclude subscribers whose term only exists because of a renewal on/after t (grace period, ~7% of due terms) · notice period = cancellation_request in [term_start, t) · label = no `renewal` in [E, E+30], asserted against the next term row · next-renewal price from the published schedule (never the next term's price_paid) · raw counts + `history_days`; only the trend is NaN (when `history_days` < 56) · recency capped at 91 when there's no activity in 90 days · device as `app_share_90d` · no-promo: `days_since_promo_end` NaN + `joined_on_promo` flag · trend = active days last 28 − days 29–56 · 90-day section shares + breadth count · `offers_90d` + `days_since_last_offer` · one output table, X selected only via `FEATURE_COLUMNS` · keep the (t, t+30] rule; monthly subscribers who started on the 1st (~3%) are never scored, documented as a coverage gap.

**Tasks (12 / 12)**
1. ✅ `snapshots.py: snapshot_dates(...)`: returns Apr 1 … Nov 1; raises if any label isn't known by 2025-12-31.
2. ✅ `snapshots.py: due_terms` + `flag_pending_renewal` + `flag_notice_period`: running, expiry in (t, t+30], term existed at t, not in a notice period. `load_tables` reads only the observable allow-list.
3. ✅ `snapshots.py: label_lapse(cohort, terms, events)`: 1 if there is no renewal in [E, E+30]; cross-checked against the next term row (0 mismatches).
4. ✅ `snapshots.py: build_snapshots(data_dir)`: writes `data/snapshots/snapshots.parquet` and prints per-snapshot counts. *(Result: 100,791 rows; 12.4–13.0k per snapshot; lapse 3.2–3.9%, May 5.3% (price rise); excluded per snapshot: 859–1,007 grace, 65–147 notice.)*
5. ✅ `features.py: engagement_features(...)`: only `engagement_daily` dated in [t−90, t). Active days, articles, newsletter/podcast over 7/28/90; recency (capped at 91 when none); 90-day section shares + breadth count; trend (last 28 − days 29–56, NaN if `history_days` < 56); `history_days`; `app_share_90d` (device, added after checking the challenge brief). *(Result: 24 features, ~0.2 s per snapshot; hand-checked one subscriber. app_share AUC 0.52 (no planted effect). Single-feature AUC: active days 28d 0.676 pooled (0.65–0.70 per snapshot), trend 0.60, recency 0.64, section share 0.51, history_days 0.50.)*
6. ✅ `features.py: contract_features(...)`: tenure, plan, price paid, next-renewal price change (published schedule via `scheduled_price`), days since promo end (NaN if no promo) + `joined_on_promo`, auto-renew as of t (`auto_renew_as_of`), channel, `offers_90d`, `days_since_last_offer` (NaN if none in 90 days). Plan and channel stay as strings for Phase 4 encoding. *(Result: 11 columns, 0.3 s for all 8 snapshots. The schedule reproduces the current `price_paid` on 100% of rows and the actual next-term price for 100% of the 96,914 renewers (a check only; never a feature). Lapse: annual 22.0% vs monthly 3.1%; auto-renew off 8.5% vs on 3.0%; offered in the last 90 days → higher lapse (3.6% → 4.6–9.8%; confounded by targeting). Single-feature AUC ≤ 0.61: next price change 0.61, auto-renew 0.60, price paid 0.57, offers 0.53, tenure 0.51.)*
7. ✅ `features.py: build_feature_table(snapshots, data_dir)` + `FEATURE_COLUMNS`: one table; label and audit columns kept out of `FEATURE_COLUMNS` (explicit list of 34; `CATEGORICAL_FEATURES` = plan, channel). Checks: rows line up per snapshot; `check_price_schedule` fails the build if the schedule stops reproducing `price_paid`. *(Result: 100,791 × 42 columns; the 8 non-features are keys, term_number/start/end, label, country, age_band; 0 duplicate keys. NaN: shares/app share 0.8%, trend 5.6%, promo 50.6%, offers 81.9%.)*
8. ✅ `tests/test_no_leakage.py`: truncate at t and assert identical features; inject future events and assert unchanged; no label or ground-truth columns. Covers the **cohort** as well as all 34 features, at 2 snapshot dates, on a ~2,000-subscriber generated dataset. Injection adds activity, all 4 event types, offers and fake terms on t and t+3. *(Result: 5 tests pass. Mutation check: 5 planted leaks (`<=` instead of `<` for engagement, auto-renew and offers; no upper bound on the grace-period renewal; due terms starting on t) each make the suite fail, but the grace-period leak is caught only by the toy tests in `test_snapshots.py`, not by these leakage tests: `_truncate` keeps grace-period terms (they start before t). Found by the leakage review (S1) and **fixed**: `_truncate` now keeps only terms known before t (independent rule: at most first listed term + number of renewals before t), and injection adds grace-period terms (start before t, renewal after t). Re-run of the reviewer's mutation (grace exclusion off) now fails 4 leakage tests. While writing it, the feature `auto_renew` was renamed `auto_renew_at_snapshot`, because ground truth has an `auto_renew` column measured as of expiry.)*
9. ✅ `tests/test_snapshots.py`: toy cases for the expiry window, exclusions and labels. *(Result: 11 tests: window edges at t / t+30 / t+31, grace and notice flags (cancellation on t is not a notice period), labels incl. renewal on E+30 = 0 and E+31 = 1, events/terms mismatch raises, `load_tables` refuses reads/ground_truth/articles. `make check`: 28 pass.)*
10. ✅ Makefile: `snapshots` also builds the feature table. *(No Makefile change needed: `snapshots.main()` now calls `build_feature_table`; `make snapshots` runs in ~3.5 s; the 12 existing tests still pass.)*
11. ✅ leakage-reviewer subagent + `make review`. Findings addressed or noted. *(Run in-session instead of `make review` (avoids a nested headless `claude -p`). Report: `docs/reviews/leakage_review_20261202_0037.md`. Verdict: PASS with concerns, **no blockers**. S1 fixed (see task 8). S2 addressed: `get_xy(table)` in features.py returns exactly `FEATURE_COLUMNS` + label, with a test; the model-side items are Phase 4 tasks: day-based gap check (task 1), no cross-row features (task 3), no CV inside train or subscriber-level target encoding (task 4), column assert in `train.py` (task 7), fitted-model feature-name test (task 8). N4 done: test fails if any single feature has AUC > 0.9 (a disguised label copy is caught). N1, N2, N3, N5, N6 carried to Phases 4–5 and the README. `make check`: 30 pass.)*
12. ✅ `docs/data_dictionary.md`: snapshot table columns, feature list and the 1st-of-month coverage gap (added during task 4). *(Result: new "Snapshot table" section: cohort rules with exclusion counts, label, the 8 non-feature columns, all 34 features with definition and missing-value rule (script-checked against `FEATURE_COLUMNS`), `get_xy` rule. Six new quirks: 1st-of-month gap, notice-period asymmetry, no-op auto-renew events, promo/price features reproduce planted drivers, offer-targeting look-ahead, ground-truth `auto_renew` name. Stale "Phase 2" references updated.)*

**Checkpoint 2 exit criteria**
- ✅ the leakage test is green (5 tests; mutation-checked)
- ✅ the leakage review has no open blockers (S1 fixed, S2 addressed, see task 11)
- ✅ row count and base rate per snapshot date look plausible (see task 4)

**If behind:** this phase is never cut. Take the time from Phase 3 (one engaged definition only).

> **Phase complete:** ✅ clock 2:30 (150 active minutes as reported, budget 1:00) · commit `e605530`

---

## ✅ Phase 3: EDA + engaged definition (0:35) · checkpoint at 2:25 · PHASE COMPLETE
**Decisions to ask**
- ✅ candidate engaged definitions (≥4 / ≥8 / ≥12 days, tiers)
- ✅ which definition to adopt (≥8 of the last 28 days)
- ✅ EDA scope (compact), EDA months (Apr–Sep, test months unseen), CI method (bootstrap), cuts (none)

**Tasks (3 / 3)**
1. ✅ `features.py: engaged_flag(table, min_days=8)` (a day count instead of a general rule)
2. ✅ `evaluate.py: bootstrap_ci` (reused in Phase 4) and `rate_with_ci(y, groups, n_boot, seed)`: lapse rate per group with a bootstrap CI.
3. ✅ `notebooks/01_eda.ipynb` with logic in `eda.py`: stayers vs lapsers; section mix; lapse by active days; churn by month (showing the price-rise step); churn by definition with CIs and month-to-month stability; engaged gap by plan; written conclusion. Re-run with `make eda`.

**Checkpoint 3 exit criteria**
- ✅ one engaged definition is chosen, with a CI and stability shown
- ✅ figures are saved to `docs/figures/`

**If behind:** one definition and one comparison plot.

> **Phase complete:** ✅ clock 1:00 (60 active minutes as reported, budget 0:35) · commit `614bd52`

---

## ✅ Phase 3b: Full EDA (~0:35) · PHASE COMPLETE
Added 2026-12-03: the "full" EDA option from the Phase 3 EDA scope decision (one chart per engagement feature), replacing the compact scope chosen then.

**Decisions (logged 2026-12-03)**
- ✅ features: all 23 engagement features (7/28/90-day counts, days since last read, trend, sections read, app share, 7 section shares)
- ✅ months: April–September only (75,920 rows, 2,957 lapses, 3.9%), as in Phase 3
- ✅ grouping: up to 8 equal-size groups; a value shared by many rows (e.g. zero) is its own group
- ✅ layout: four themed figures (reading volume; newsletter and podcast; recency, trend, sections read, app share; section shares), one y-scale per figure
- ✅ section shares: group lapse rates only, never for individuals or as views (CLAUDE.md privacy rule)
- ✅ plan mix: all rows, plus a monthly-only check for the 5 features with the biggest gap
- ✅ `make eda` joins `make all`
- ✅ small groups: any group with under 1% of rows (about 760 rows, ~30 lapses) joins its smaller neighbour (decided during task 1)

**Tasks (3 / 3)**
1. ✅ `eda.py`: `ENGAGEMENT_THEMES` / `ENGAGEMENT_FEATURES` (23 features, 4 themes), `value_groups` (up to 8 equal-size groups; a value held by ≥ 1 in 8 rows is its own group; groups under 1% of rows merged; error if ranges overlap), `lapse_by_feature` / `lapse_by_all_features` (95% bootstrap range, reuses `rate_with_ci`), `feature_gaps`, `monthly_plan_check` (same groups, monthly rows only). 8 new tests; `make check` 106 pass. *(Result on Apr–Sep: every group ≥ 1,104 rows, 5–8 groups per feature, ~12 s for all 23. Biggest gaps: active days 28d and articles 28d 8.4% → 0.9–1.0%; days since last read 2.4% → 8.9%; active days 7d; articles 7d. All five keep most of their gap among monthly subscribers alone (e.g. active days 28d 7.1% → 0.7%).)*
2. ✅ `notebooks/01_eda.ipynb` section 6 (6a–6f): four themed figures (`eda_lapse_reading_volume`, `eda_lapse_newsletter_podcast`, `eda_lapse_recency_breadth`, `eda_lapse_section_shares`), each titled with its finding; gap ranking; monthly-only check; zero-share check (`eda.py: zero_share_check`, added because zero shares looked risky: zero-share readers read a median of 8–48 articles in 90 days vs 62–75, and within reading-volume quarters the gap shrinks from 0.9–3.2 to 0.1–1.5 points). Labels ">0-0.02" and "-16 to -4". Intro and written conclusion updated. 10 new tests in total; `make check` 108 pass. *(Notebook ~20 s.)*
3. ✅ Tests (10 new in `tests/test_eda.py`, written with tasks 1–2); `make eda` runs in the project environment (shared `REGISTER_KERNEL` / `RUN_NOTEBOOK` in the Makefile, used by `eda` and `explain`); `eda` joins `make all` after `snapshots`. *(`make clean && make all` from scratch: 4 min 37 s, exit 0; all 24 figures in `docs/figures/` byte-identical to before; frozen validation fingerprint unchanged; `make check` 108 pass.)*

**Checkpoint 3b exit criteria**
- ✅ every engagement feature has a chart with uncertainty shown
- ✅ wording describes associations only
- ✅ `make eda` runs in the project environment

> **Phase complete:** ✅ clock ___ (time not yet logged) · commit `56a66a9`

---

## ✅ Phase 4: Split, baselines, model, evaluation (1:15) · checkpoint at 3:40 · PHASE COMPLETE
**Decisions to ask**
- ✅ final split months
- ✅ recency rule
- ✅ logistic regression features
- ✅ LightGBM grid
- ✅ calibration method
- ✅ capacity k
- ✅ confidence-interval method (raised during the phase)

> Agreed (logged 21:29): train Apr–Jun | validate Aug | test Oct–Nov (61-day gaps, checked in days; test model used as trained, production refit and retraining described in the README) · rule baseline = days since last read · logistic = 8 fixed inputs, log counts, L2 tuned on validation · LightGBM = 12 fixed settings, early stopping on validation PR-AUC · calibration = Platt vs isotonic compared by 5-fold cross-fitting within August · headline top 5% (1/10/20% shown), fixed before test · CIs resample whole subscribers.

**Tasks (9 / 9)**
1. ✅ `split.py: time_split(...)` + `check_gaps(..., min_days=60)`: raises an error if a gap is too short. Gaps measured in days between snapshot dates, not counted in months (a one-month gap is only 30–31 days; leakage review S2). *(Result: `SPLIT_DATES` = train Apr/May/Jun 1, validation Aug 1, test Oct/Nov 1; gaps 61 and 61 days. Real data: train 38,458 rows / 1,596 lapses, validation 12,515 / 455, test 24,871 rows (labels not inspected). Gap months Jul and Sep are left out. `tests/test_split.py`: 6 tests, including a Jan 1 → Mar 1 case (59 days) that must fail, proving gaps are counted in days. `make check`: 47 pass.)*
2. ✅ `model.py: recency_rule_scores(X)` *(Result: score = days since last read × 100 + (28 − active days in 28), higher = riskier; the second term only breaks ties. 3 tests in `tests/test_model.py`. Quick look on **validation only** (Aug): base rate 3.6%, PR-AUC 0.064, ROC-AUC 0.64, precision at top 5% 8.9% (lift 2.5×). Full churn-eval numbers come in task 6. `make check`: 50 pass.)*
3. ✅ `model.py: fit_logistic(X_train, y_train)`: Pipeline (imputer, scaler, one-hot) fit on training data only. All model inputs come from `get_xy` only; no features aggregated across a subscriber's snapshot rows (leakage review S2). NaN-heavy columns: promo 51%, offers 82%, trend 6%, shares 1% (N6). *(Result: 8 inputs picked inside the pipeline, which is fitted on all `FEATURE_COLUMNS` (feature names = `FEATURE_COLUMNS`); log(1+x) for days since last read, newsletter opens, tenure; median imputation + missing flag; standardised; plan one-hot; all fitted on training rows only. C tried 0.001–10, best C=10 (0.1–10 all ≈0.190). Validation: PR-AUC 0.190 [0.158–0.231], top 5% precision 23.5%, lift 6.5×. Strongest weights: monthly plan −1.8, active days −0.5, auto-renew −0.4 (associations). Mean prediction 4.1% vs actual 3.6% (over-predicts; calibration next). Saved: `logistic.joblib`, `logistic_tuning.csv`, `logistic_coefficients.csv`. Also added the **LightGBM − logistic** paired comparison (D9): validation difference +0.006 PR-AUC [−0.006, +0.018] and −1.0 pt precision@5% [−2.7, +1.0], both ranges include zero. `make check`: 67 pass.)*
4. ✅ `model.py: fit_lightgbm(...)`: early stopping on validation, small fixed grid, fixed seed. No CV inside the training set (random or GroupKFold) and no subscriber-level target encoding; tuning and early stopping use the fixed validation snapshots only (leakage review S2). *(Result: 12 settings (leaves 7/15/31 × min rows per leaf 50/200 × learning rate 0.05/0.1), PR-AUC as the only metric so early stopping follows it, deterministic, ~10 s. Text columns use category levels learned from training (unseen → missing). Best: 7 leaves, 50 rows, rate 0.05, 146 trees; the 3 smallest-tree settings were best, larger trees did slightly worse. Validation (flattering: used for stopping and choice): PR-AUC 0.196 [0.163–0.237] vs rule 0.064; ROC-AUC 0.775 (within the planted 0.70–0.78 target, i.e. the model recovers the planted signal; not suspicious); top 5% precision 22.5% (lift 6.2×); paired gain over the rule excludes zero. Uncalibrated mean prediction 3.8% vs actual 3.6%. By plan: annual PR-AUC 0.44, monthly 0.08. Tests: feature names = `FEATURE_COLUMNS`, levels from training only, 12 settings. `make check`: 66 pass.)*
5. ✅ `model.py: fit_calibrator` / `apply_calibrator` (fit on validation), `save_model` / `load_model`. *(Calibration built: `fit_platt` / `fit_isotonic`, `cross_fitted_calibration` (5 groups of August subscribers; fit on 4, predict the 5th), `choose_calibrator` (lower Brier wins, refit on all of August), `apply_calibrator`; saved as `calibrator_<model>.joblib` and `calibration.csv`. Outputs keep both `<model>_uncalibrated` and calibrated versions; calibrated validation scores are the held-out ones. **Platt was less bad than isotonic for both models; neither improved validation Brier; Platt is kept only to correct the average level.** It fixes the average level (mean prediction 4.1% / 3.8% → 3.64%, actual 3.64%) but does not improve Brier on validation: uncalibrated 0.03214 / 0.03203 vs Platt 0.03219 / 0.03206 (differences ~0.00005). Plots: two-line titles, calibration label moved. 2 new tests (order kept; over-prediction fixed and lower Brier picked). `make check`: 69 pass. Model saving done via joblib/LightGBM text. Pending: Kristine's go-ahead before test is scored.)*
6. ✅ `evaluate.py`: `evaluate_model`, `compare_models`, `segment_report`, `choose_k_on_validation`, `main()` (churn-eval skill). *(3a done: `bootstrap_ci(groups=...)` resamples whole subscribers; `top_k_mask`, precision/recall/lift at 1/5/10/20%; `reliability_table` (10 equal-size bins); `evaluate_model` (PR-AUC + range, ROC-AUC, top-k, precision@5% range, Brier and reliability only for probabilities, never accuracy); `compare_models` (paired, same resampled subscribers for both models); `segment_report` (flags segments < 200 rows); `validation_cutoff` (frozen top-5% score from validation, used on test as a drift check; replaces `choose_k_on_validation`, since k is fixed at 5%). 10 new tests. Rule on validation only: PR-AUC 0.064 [0.055–0.076], precision@5% 8.9% [6.9–11.2%]. ~3 s per model. 3b done: `plot_pr_curve`, `plot_lift_chart` (top 1–50%, 5% marked), `plot_reliability` (10 groups vs the diagonal), one PNG per model, same style as the Phase 3 figures (one blue series + grey dashed reference, no legend needed); previews checked by eye and two label/axis problems fixed; plot smoke test added. `main()` done: reads saved predictions, writes `metrics_<model>_<split>.json` (NumPy numbers converted), `segments_<model>_<split>.csv`, `comparisons_<split>.csv` (paired vs the rule), plots (validation → `artifacts/figures/`, test → `docs/figures/`), prints the compact table; on test it also reports the share above the frozen validation cutoff.)*
7. ✅ `src/train.py`: argparse with defaults from the SageMaker `SM_*` environment variables, falling back to local paths; trains all three models; saves to `artifacts/`. Asserts `list(X.columns) == FEATURE_COLUMNS` before fitting (leakage review S2). *(Started: SageMaker-style paths (`SM_CHANNEL_TRAINING`, `SM_MODEL_DIR`, `SM_OUTPUT_DATA_DIR`, local defaults); `model_inputs` checks X is exactly `FEATURE_COLUMNS`; writes validation predictions, test only with `--score-test`; `model_info.json` (models, features, split dates, gaps, rows, test_scored). Makefile: `SCORE_TEST` empty and `EVAL_SPLIT=validation` until step 7. `make all` green from scratch in 17 s with the rule only; `tests/test_train.py` (2 tests); `make check`: 63 pass. Still to add: LightGBM, logistic, calibration.)* *(Done: two-pass `make train`: validation run freezes cutoffs + fingerprint, `--score-test` run must reproduce it before writing test predictions; 4 models.)*
8. ✅ `tests/test_split.py`, `tests/test_evaluate.py`: includes a test that each fitted model's feature names equal `FEATURE_COLUMNS`, so no non-feature column can reach a model (leakage review S2). *(Done: test_split 6, test_model 14, test_evaluate 20, test_train 5; full suite 76 pass, including the fitted-model feature-name tests.)*
9. ✅ `/run-pipeline`, then stats-reviewer subagent. Findings addressed or noted. *(Order changed (decision: review before test): stats-reviewer running on split, models, calibration, evaluation and validation results **before** test is scored; findings to be fixed while test is still unseen, then `/run-pipeline` with test. Report: `docs/reviews/stats_review_20261202_2225.md`, verdict CONCERNS, no blockers. Decided (logged 22:3x): pre-set winner rule (S1); plan-aware 2nd rule baseline (S2); ranking from raw scores, calibrated only for probability checks (S3); Platt kept on purpose as a level correction (S7); pre-test extras S4/S5/S6/N4. **Done (items 1–2):** `plan_rule_scores`; predictions now hold `score_<model>` (ranking) and `prob_<model>` (calibrated; held-out on validation); 4 models, 5 paired comparisons, `recommend_model` applies the pre-set rule (validation says: logistic); review wording fixes in train.py / evaluate.py. Validation: plan rule PR-AUC 0.169, top-5% 21.4%; logistic beats it on both (+0.021, +2.1 pts, ranges exclude zero); LightGBM beats it on PR-AUC (+0.027) but not on top-5% precision (+1.1 pts [−0.6, +3.5]). `make check`: 71 pass. **Done (items 3–7):** `segment_report` now measures the overall top-5% contact list per segment (share flagged, recall, rows, lapses, PR-AUC ÷ base rate, average predicted; < 30 lapses = unreliable) and includes `snapshot_month` (Oct vs Nov on test); top-5% calibration in metrics (validation LightGBM: 22.4% predicted vs 22.5% observed); Platt slope/intercept in `calibration.csv` (1.09/0.09 logistic, 1.06/0.11 LightGBM: near identity); `frozen_validation.json` (cutoffs from raw scores, validation share above them: models 5.00%, recency rule 4.87% due to ties, plus a content fingerprint); `--score-test` refuses to score test unless the retrained validation predictions match the fingerprint; test evaluation uses the frozen cutoffs. `make all` from scratch (75 s) reproduces the same fingerprint (b5612a2e…). Tests: 76 pass. **Test scored once (22:50):** fingerprint matched (b5612a2e…); frozen file copied to `docs/checks/frozen_validation.json`. TEST (24,871 rows, base rate 3.7%): recency rule PR-AUC 0.061, top-5% 8.6%; plan rule 0.174, 22.1%; logistic 0.195 [0.170–0.223], 23.0% [20.5–25.3%], lift 6.2×, ROC 0.776; LightGBM 0.191 [0.167–0.220], 22.7%, ROC 0.782. Both models beat both rules on PR-AUC (ranges exclude zero) but not the plan rule on top-5% precision (+0.9 / +0.6 pts, ranges include zero). LightGBM − logistic PR-AUC −0.004 [−0.011, +0.004] → **pre-set rule recommends logistic**. Calibrated average 3.73% vs actual 3.70%; top 5%: 24.0% predicted vs 23.0% observed. Drift: 5.5–6.0% of test rows above the frozen 5% cutoffs. Oct vs Nov: PR-AUC 0.173 vs 0.218 (no decay). `/run-pipeline` (23:0x): clean `make all` from scratch in 2 min 55 s, fingerprint matched again, all test metrics identical to the first scoring run.)*

**Checkpoint 4 exit criteria**
- ✅ `make all` produces the churn-eval table for all three models with CIs, plus the paired Δ against the baseline (four models: two rules, logistic, LightGBM; five paired comparisons)
- ✅ test is scored once (22:50, fingerprint-checked)
- ✅ PR-AUC is not suspicious (test 0.195 logistic / 0.191 LightGBM; ROC 0.78, within the planted range)

**If behind:** use the buffer here first. Then drop the logistic baseline (keep the recency rule), and cut Phase 5 to its minimum.

> **Phase complete:** ✅ clock ___ (time not yet logged) · commit `12b684d`

---

## ✅ Phase 5: Drivers + confounding demo (0:35, re-estimated 1:20 for the full scope) · checkpoint at 4:15 · PHASE COMPLETE
**Decisions (logged 2026-12-02 23:28; scope reversed afterwards)**
- ✅ scope: full phase, nothing cut. Reverses the earlier 23:28 choice to cut LightGBM SHAP (see the update note below)
- ✅ permutation importance, SHAP, risk charts and examples on validation rows (Aug)
- ✅ SHAP method: model-agnostic interventional, 200 training rows as background, ~1,000 sampled Aug rows (interventional TreeSHAP errors on LightGBM's categorical splits)
- ✅ example subscribers by risk rank: top 1%, middle, near bottom 5%
- ✅ offer demo on test rows (Oct–Nov); 10 risk groups by logistic score, weighted by number of offers
- ✅ risk charts: model's predicted risk + actual lapse rate on one chart
- ✅ `make explain` joins `make all`

> Updated 2026-12-02 after Phase 4: the recommended model is the **logistic regression** (pre-set rule on test), so it is explained first. Models are frozen: no refitting or tuning in this phase.
>
> Updated 2026-12-02 23:28 at start-phase: time cap is likely passed (337 / 360 min through Phase 3, Phase 4 not yet logged), so LightGBM SHAP was first cut; that cut was then reversed: the full phase is built, nothing cut. A probe showed interventional TreeSHAP errors on LightGBM's categorical splits; the model-agnostic interventional version worked (500 Aug rows, 43 s) and ranked `articles_28d` and auto-renew first, plan 6th (likely because annual renewals are rare in any one month, so plan's average contribution is small). The two-model comparison must explain this.

**Tasks (6 / 6)**
1. ✅ `explain.py: logistic_drivers(fitted, X_train, X)` + `logistic_contributions` + `top_reasons`: global drivers show weight and average push side by side, ranked by average push on Aug rows (each "was missing" flag grouped with its input); per-subscriber reasons as weight × (value − training average). Tests in `tests/test_explain.py`. (~10 min)
2. ✅ `explain.py: lightgbm_contributions` + `compare_drivers` + `top_n_overlap`: interventional SHAP via the model-agnostic Permutation explainer (TreeSHAP's interventional mode errors on categorical splits), 200 training rows as background, 1,000 sampled Aug rows, seed 42, ~80 s; pushes add up exactly to the model's log-odds. Agreement shown input by input and by 8 groups of related inputs (`INPUT_GROUPS`). No LightGBM per-subscriber reasons; `top_reasons` drops section shares and audit columns. (~20 min)
3. ✅ `explain.py: permutation_importance(score, X, y, shuffle_sets)` + `single_inputs` / `grouped_inputs`: both models, on Aug rows; single inputs and whole groups; 10 repeats, seed 42; average, smallest and largest PR-AUC drop (~8 s for everything). (~10 min)
4. ✅ `explain.py: driver_curve` + `pick_examples` + `example_explanations`, on Aug rows: per top-5 driver, the actual lapse rate per group of values (95% bootstrap range) and the model's calibrated risk with everyone given the group's typical value (partial dependence); missing values left out. Examples at the 99th, 50th and 5th position in the risk order, top 3 reasons each with the subscriber's value; `top_reasons` drops audit columns and section shares. (~15 min)
5. ✅ `explain.py: load_offer_truth` + `offer_demo_rows` + `offer_effects` + `offers_by_risk_group` + `offer_lookahead_counts`, on test rows (Oct–Nov, saved predictions, no re-scoring): naive vs adjusted within 10 logistic-risk groups (weighted by offers) vs planted truth; 95% ranges resample whole subscribers. Ground truth read only here; its `auto_renew` renamed `auto_renew_at_expiry_truth`. Guard test: only generate/snapshots/explain mention ground_truth, and no truth column is a feature. (~15 min)
6. ✅ `notebooks/02_drivers.ipynb` (calls package functions and plots; 6 figures to `docs/figures/`: `drivers_logistic`, `drivers_model_comparison`, `drivers_permutation`, `drivers_risk_curves`, `offer_effect_estimates`, `offer_targeting_by_risk`); `make explain` joins `make all` (runs the notebook with a kernel registered for the project environment; ~1 min 50 s; `make all` 4 min 21 s); guard test that ground truth never reaches model inputs. (~15 min)

**Carried from the Phase 2 leakage review** (`docs/reviews/leakage_review_20261202_0037.md`) **and the Phase 4 stats review** (`docs/reviews/stats_review_20261202_2225.md`): plan dominates (logistic weight −1.8 vs −0.5 next; 60–68% of the top-5% list is annual) · `offers_90d` is confounded by targeting · N1 the generator's offer targeting uses auto-renew as of expiry, not offer date (46 rows; state it in the confounding demo, and expect the adjusted estimate to stay biased) · N2 promo/price features reproduce planted drivers exactly, so present them as recovered, not discovered; `days_since_promo_end` is negative while a promo runs · N5 the notice-period exclusion removes only auto-renew-on lapsers, which strengthens `auto_renew_at_snapshot` · N3 no-op auto-renew events on start date (don't build toggle-count features) · ground truth's `auto_renew` (as of expiry) must never be confused with `auto_renew_at_snapshot`.

**Checkpoint 5 exit criteria**
- ✅ global drivers are cross-checked against permutation importance, and logistic vs LightGBM drivers compared
- ✅ the confounding demo shows naive vs adjusted vs true
- ✅ all wording describes associations

**If behind:** no cuts. All six tasks are built (decided after start-phase, 2026-12-02).

> **Phase complete:** ✅ clock ___ (time not yet logged) · commit `d0fd1c7`

---

## ✅ Phase 6: Content features comparison (~1:30) · PHASE COMPLETE
Restored 2026-12-03 in full. It was cut before starting (decision log: *Content/LLM feature scope*). The full version follows the original `docs/plan.md` prompt and research note D17: compare the current section-share features with section shares + headline embeddings. The recommended model stays the logistic regression; under the privacy decision, embeddings can only be an offline comparison here.

**Known before starting (to state in the results)**
- The generator picks each read's section from the reader's preferences, then a random article within that section, so headlines carry no lapse signal beyond their section. Embeddings are expected to add nothing; the comparison shows the *method*, not a real-world finding (D17).
- The catalogue is the News Category Dataset (209,527 HuffPost headlines, US news; descriptions and authors dropped), not MIND and not Economist content. 6.87 million reads; 209,435 articles read at least once.
- Test has already been scored once (Phase 4). Scoring a new model on test is a second look at it.
- The recommended logistic model has no section shares (8 fixed inputs); only LightGBM uses them.

**Decisions (logged 2026-12-03)**
- ✅ privacy: offline comparison only, in a separate clearly labelled model; never the recommended model or individual reasons; CLAUDE.md not changed (decided at task 5; the exception is in the decision log and the privacy review); the written privacy review states production use would fail the coarse-section rule, so the adoption rule can only end in "not adopted"
- ✅ embedding: all-MiniLM-L6-v2 on headlines (384 numbers each, Apache-2.0); adds torch and sentence-transformers
- ✅ model: LightGBM with section shares (Phase 4) vs LightGBM with shares + embeddings
- ✅ rows: test decides, rule written down before scoring (PR-AUC gain ≥ 0.01, paired 95% range excluding zero, privacy review passes); validation reported too; second look at test disclosed
- ✅ settings: the same 12-setting search with early stopping on August as Phase 4
- ✅ PCA size: 16 components, fitted on training rows only
- ✅ `make content`: separate target with its own `requirements-content.txt`, not in `make all`; results table and figure committed; Phase 7 runs it too
- ✅ no news file: `make content` stops with a clear message
- ✅ default (not asked): subscribers with no reads in the 90 days get missing embedding values, which LightGBM handles

**Tasks (6 / 6)**
1. ✅ `content.py`: `check_real_catalogue` (stops with a message on the placeholder catalogue), `embed_headlines` (all-MiniLM-L6-v2, pinned revision `1110a243…`, CPU, seed 42; torch imported only inside), `article_embeddings` (computed once, cached in `data/content/` with a fingerprint of the headlines + model; gitignored, kept by `make clean`). `requirements-content.txt`: torch 2.15.0, sentence-transformers 6.3.0 (original pins unchanged; `pip check` clean). `tests/test_content.py`: 4 tests, no torch needed; `make check` 112 pass. *(Result: 209,527 headlines × 384 numbers, each scaled to length 1, ~2 min on CPU; re-embedding 500 matches the cache to 1e-7; 6 empty headlines still get a vector.)*
2. ✅ `content_features.py` (new module: `features.py` already imports `content.py`, so the code can't live there without a circular import): `reading_profiles` (average headline vector of reads in [t − 90, t), via a sparse count matrix; no reads → missing), `fit_content_pca` (training rows only, seed 42), `content_components` (`content_pc_01`–`16`, never in `FEATURE_COLUMNS`). 4 new tests, including the date window (day t and day t − 91 excluded) and per-subscriber separation; one bug caught by a test and fixed (column names assumed exactly 16 components). `make check` 116 pass. *(Result on all 100,791 rows, ~8 s: read counts equal `articles_90d` on 100% of rows, so the window matches every other feature; 99.25% of rows have reads; PCA on 38,458 training rows keeps 35% of the variation. The 7 section shares explain 62–83% of components 1–4 but only 1–17% of components 7–16, which carry the within-section topic mix: chance in this generator.)*
3. ✅ `content_compare.py`: `add_content_features` (profiles + PCA on training rows), `content_inputs` (exactly the 34 features + 16 content columns), `fit_content_model` (the Phase 4 `fit_lightgbm`: same 12 settings, early stopping on August, seed), `content_predictions`; `python -m churn.content_compare` writes only to `artifacts/content/` (gitignored): model, tuning table, validation predictions. Test not scored yet (step 4, after the rule file). 2 new tests; `make check` 118 pass. *(Result, ~19 s: best setting 7 leaves, 200 rows per leaf, rate 0.1, 56 trees; validation PR-AUC 0.199 vs 0.196 for Phase 4 (flattering for both: used for early stopping and choice). Content columns get 7.9% of the total split gain; plan, articles 28d and auto-renew still lead. Checks: `artifacts/model/` untouched; the same procedure without content columns reproduces the frozen Phase 4 validation scores exactly, so the only difference is the 16 columns.)*
4. ✅ `content_compare.py`: two passes as in Phase 4. Validation pass writes `docs/checks/content_rule.json` (rule + fingerprint of the content model's August scores; kept as it is on reruns); `--score-test` refits, refuses unless the fingerprint and rule match, scores test once. `paired_comparison` (churn-eval `evaluate_model` + `compare_models` vs the saved Phase 4 predictions, same rows and labels checked, whole-subscriber bootstrap), `apply_rule` (every condition must hold). Ranking metrics only: the content model has no calibrator (it can't be adopted). Result saved to `docs/checks/content_result.json`. 3 new tests; `make check` 121 pass. *(**Result: not adopted, failing all three conditions.** Test (24,871 rows): LightGBM + embeddings PR-AUC 0.186 [0.162–0.214] vs Phase 4 LightGBM 0.191 [0.167–0.220]; difference −0.0048 [−0.0101, +0.0006]; precision top 5% −0.3 pts [−1.2, +0.4]. Validation: +0.0025 [−0.0054, +0.0098]. Phase 4 test PR-AUC 0.191 matches the Phase 4 report.)*
5. ✅ `docs/privacy_content.md`: verdict **does not pass for production use**; what the embeddings could reveal (POLITICS 17% of headlines, 27% of reads, read by 98% of subscribers; RELIGION 1.2%, read by 47%; identity categories 7.5%, read by 73%; inferring these is special category data); safeguards (separate modules and model, never in `FEATURE_COLUMNS`, no individual explanations, per-subscriber profiles never written to disk, local processing); what real use would need. CLAUDE.md **not changed** (decided: the exception is recorded in the decision log and the privacy review only).
6. ✅ `notebooks/03_content.ipynb` (calls `add_content_features`, `explained_by_shares`, `gain_shares`, `load_comparison`; written conclusion) + `docs/figures/content_comparison.png` (paired PR-AUC difference with ranges and the +0.01 line; R² of each component from the 7 shares); `make content` (installs `requirements-content.txt`, validation pass, `--score-test` pass, notebook; not in `make all`); `docs/data_sources.md` credits all-MiniLM-L6-v2 (Apache-2.0, pinned revision, Sentence-BERT citation). 1 new test; `make check` 122 pass. *(`make content` 1 min 50 s with cached embeddings; rerun leaves the rule file and figure byte-identical.)*

**Checkpoint 6 exit criteria**
- ✅ the comparison table with paired ranges is produced by `make content`
- ✅ the pre-agreed rule is applied as written, whatever the result (not adopted)
- ✅ leakage test passes with the new columns; no embeddings in individual reasons

> **Phase complete:** ✅ clock ___ (time not yet logged) · commit `fcf735d`

---

## ✅ Phase 6b: Restructure to production patterns (~3:30) · PHASE COMPLETE
Added 2026-12-03 at Kristine's request, before Phase 7: object-oriented model definitions with an extendable base class and reusable methods, a data loader class that defines the split and runs feature engineering and checks, and the training loop as a defined pipeline. **A pure refactor: no analysis change.**

**Agreed structure (discussed 2026-12-03)**
- `config.py`: `PipelineConfig` (paths, seed, split dates, look-back, k).
- `data/`: `generate.py`, `generator_checks.py`, `snapshots.py` unchanged; `features.py` feature steps (stateless); `content.py` `ContentFeatures` (embeddings + PCA, fitted on train only); `splits.py` `TimeSplit`; `loader.py` `ChurnDataLoader` → `ChurnDataset` → `DataSplit` (X, y, keys, segments).
- `models/`: `base.py` `ChurnModel` (abstract: `fit`/`score`/`predict_proba`/`calibrate`/`save`/`load`, input check in one place; subclasses write only `_fit`/`_score`) + `FeatureSet`; `rules.py`, `logistic.py`, `lightgbm.py` (Phase 6 = same class, bigger `FeatureSet`), `calibration.py`, `registry.py` (a plain dict).
- `pipeline/`: `training.py` `TrainingPipeline` (load → split → fit → calibrate → freeze validation → score test → save), `content.py` `ContentComparison`.
- `evaluation/`: `metrics.py`, `plots.py`, `evaluator.py` (churn-eval as one object).
- `analysis/`: `eda.py`, `explain.py` stay functions, taking a `ChurnModel`.
- `src/train.py`: thin SageMaker entrypoint.

**Agreed principles**
- Missing values stay handled inside each model (logistic imputes with training medians; LightGBM natively); the loader validates, it does not impute.
- Scope: data loading, models, training and evaluation restructured; the generator, snapshots and analysis code stay functions.
- Thin classes, one level of inheritance, existing tested logic kept inside them (CLAUDE.md: simple, explainable code).
- Same saved file formats (`lightgbm.txt`, sklearn pipeline in joblib).
- Acceptance test after every step: frozen validation fingerprint (`b5612a2e…`) and `docs/checks/content_rule.json` match, committed figures and result files byte-identical, all tests pass.

**Decisions (logged 2026-12-03)**
- ✅ logic: classes have short methods that call the existing small, tested functions
- ✅ config: one `PipelineConfig` dataclass, defaults = today's values, overridable from SageMaker env vars and CLI flags
- ✅ old names: every caller (notebooks, tests, Makefile) updated; old module paths removed, no aliases
- ✅ loader checks: strict, stop with a clear error (columns/types, duplicate keys, 0/1 label, blanks only in allowed columns, no negative counts, shares in 0–1)
- ✅ reporting: keep `print()`; architecture doc and README note that production would use `logging`
- ✅ type hints on public methods; no type checker
- ✅ test guard: two runs (`validate`, `score-test`), both in `make train`
- ✅ `docs/architecture.md`, one page

**Tasks (7 / 7)** (each ends with the acceptance check: `make check`, `make all` reproduces fingerprint `b5612a2e…`, committed figures/results byte-identical; from task 5 also `make content`)
1. ✅ Config and data layer. `config.py`: fixed definitions as constants (seed, split dates, 60-day gap, 90-day look-back; the look-back is part of the feature names, so not a run-time option) + `PipelineConfig` (paths, seed, split; defaults → SageMaker env vars → CLI flags). `data/` package via `git mv`: `generate`, `generator_checks`, `snapshots`, `features` (+ `FeatureSet`, `BASE_FEATURES`), `catalogue` (was `content.py`), `splits.py` (`TimeSplit`: `gaps`, `split`, `is_period`). `loader.py`: `ChurnDataLoader` (`build` = `make snapshots`, `load`), `ChurnDataset`, `DataSplit` (`inputs(feature_set)`, `y`, `keys`, `groups`, `segments`), strict `check_table` (columns, date type, numeric features, duplicate keys, 0/1 label, blanks only in shares/app share/trend/promo/offer recency, negatives only in trend/promo recency/price change, shares 0–1). All 35 imports updated (src, tests, notebooks, Makefile); seed now from `config.py` everywhere. 15 new tests (`test_loader.py`, `test_split.py` on `TimeSplit`); `make check` 137 pass. *(Acceptance: `make clean && make all` 5 min 26 s, fingerprint `b5612a2ea02b…` reproduced; no committed figure or check file changed; notebook outputs identical; `content_compare --score-test` passes the rule-file check with unchanged results.)*
2. ✅ Models (`model.py` removed; its functions moved unchanged, apart from an explicit `seed` argument). `models/base.py` `ChurnModel` (abstract; subclasses write `_fit`/`_score` and, if saved, `_save`/`_load`; shared: `check_inputs` (exactly the model's `FeatureSet`, in order), `fit(train, validation)`, `score`, `score_split`, `calibrate`, `predict_proba`, `save`, `load`). `rules.py` `RecencyRule`, `PlanRule` (rank only); `logistic.py` `LogisticModel` (+ `coefficients`); `lightgbm_model.py` `LightGBMModel` (named so it isn't confused with the `lightgbm` package; a loaded model reads its category levels from the saved file); `calibration.py` `Calibrator` (saves the same `{method, model}` dict); `registry.py` `MODELS` + `build_models` (order = prediction column order). `FeatureSet` sits in `data/features.py` (a data concept). Callers moved: `train.py` (uses the registry; becomes `TrainingPipeline` in task 3), `content_compare.py` (content model = `LightGBMModel` with a bigger `FeatureSet`, name `lightgbm_content`), `explain.py`, notebook 02, tests. 6 new tests (input check, rules can't calibrate, save/load round trips, bigger feature set, calibrator file format, registry order); `make check` 143 pass. *(Acceptance: `make clean && make all` 4 min 56 s, fingerprint `b5612a2ea02b…`; every file in `artifacts/model/`, `artifacts/output/` and `artifacts/content/` byte-identical to task 1's run; no committed output changed; notebook outputs identical; content rule check passed.)*
3. ✅ Pipeline. `pipeline/training.py` `TrainingPipeline(config, model_names).run(mode)` with named steps `load_data` → `fit_models` (tuning tables, logistic weights) → `calibrate_models` (every model with probabilities) → `save_models` → validation predictions → `validate` freezes / `score-test` checks the fingerprint and scores test once → `describe` (`model_info.json`). Helpers `predictions_table`, `predictions_checksum`, `freeze_validation`, `check_frozen` moved from `train.py`. `src/train.py` is now a thin entry point (config from defaults → SageMaker env vars → `--<setting>` flags; `--score-test`). `make train` unchanged. Tests: `test_train.py` → `test_pipeline.py`, incl. an end-to-end run of both modes (rules only) and a refusal when the model changed after the freeze; shared toy table in `tests/conftest.py`; 4 new tests; `make check` 147 pass. *(Acceptance: `make clean && make all` 4 min 54 s, fingerprint `b5612a2ea02b…`; every file in `artifacts/model/` and `artifacts/output/` byte-identical to task 1; no committed output changed; notebook outputs identical.)*
4. ✅ Evaluation (`evaluate.py` removed). `evaluation/metrics.py` (pure calculations: bootstrap and rate ranges, top-k, precision/recall/lift, reliability, `evaluate_model`, `compare_models`, `segment_report`, `validation_cutoff`); `plots.py` (PR curve, lift, reliability in the house style); `evaluator.py` `Evaluator(out_dir, figures_dir).evaluate(predictions, models, split, frozen)` → `evaluate_one` per model + `compare` (paired comparisons, pre-set recommendation rule), and the `make evaluate` command (paths from `PipelineConfig`). Callers moved (`eda.py`, `explain.py`, `content_compare.py`, pipeline, tests, Makefile); the churn-eval skill now points to `src/churn/evaluation/`. 1 new test (the Evaluator writes the same files for every model; rules get no Brier); `make check` 148 pass. *(Acceptance: `make clean && make all` 4 min 51 s, fingerprint reproduced; the whole `artifacts/` folder (incl. validation charts, metrics, segments, comparisons) byte-identical to task 1; no committed output changed; notebook outputs identical; recommendation still logistic; content rule check passed, `artifacts/content` identical.)*
5. ✅ Content (`content_features.py` → `data/content.py` via `git mv`; `content_compare.py` removed). `data/content.py`: profile/PCA functions + `CONTENT_FEATURES` (34 base + 16 content columns) + `ContentFeatures.fit_transform(table, time_split)` (PCA fitted on the split's training rows only). `ChurnDataLoader.load(steps=[...])` runs fitted feature steps before splitting (content stays opt-in). `pipeline/content.py` `ContentComparison(config).run(mode)` (`validate` writes the rule, `score-test` checks it and scores test once; content model = `LightGBMModel(CONTENT_FEATURES, name="lightgbm_content")`; paths from `PipelineConfig`); `analysis/content.py` (notebook helpers). `make content` → `python -m churn.pipeline.content`; notebook 03 rewired. New test: changing only the reads behind validation/test rows leaves the fitted PCA and the training rows' components unchanged. `make check` 149 pass. *(Acceptance: `make clean && make all && make content` 6 min 29 s; fingerprint reproduced; the whole `artifacts/` folder incl. `artifacts/content/` byte-identical to task 1; `content_rule.json` (still written 11:17:36), `content_result.json`, all figures unchanged; all three notebooks' outputs identical (one progress line moved from the feature step to the pipeline so the notebook output stays the same).)*
6. ✅ Analysis and wrap-up. `eda.py`, `explain.py` → `analysis/` (`git mv`); explain functions take model objects (`logistic_contributions(model, …)`, `lightgbm_contributions(model, …)`); `load_logistic`, `load_lightgbm`, `load_calibrator`, `logistic_probability`, `lightgbm_risk` replaced by `ChurnModel.load`, `.score`, `.predict_proba`. Notebooks 01–03 rewired (02 loads data via `ChurnDataLoader` and models via `.load()`). Module paths updated in `data_sources.md`, `data_dictionary.md`, `privacy_content.md`, the churn-eval skill. `docs/architecture.md` (data flow, folders, adding a model, where each rule is enforced, production gaps incl. the logging note). `make check` 149 pass. *(Final acceptance: `make clean && make all && make content` 6 min 46 s; fingerprint `b5612a2ea02b…`; the whole `artifacts/` folder byte-identical to task 1; no committed figure or check changed; all three notebooks' outputs identical; recommendation still logistic; content rule check passed.)* Leakage reviewer: PASS with concerns, no blockers (`docs/reviews/leakage_review_20261203_phase6b.md`); fixes in task 7.
7. ✅ Leakage-review fixes (decided 2026-12-03: all should-fix + notes). S1 `FeatureSet` refuses keys, label, term dates, audit columns and `latent_` names. S2 feature steps `fit(train_rows)` / `transform(table)`; the loader checks the gaps and fits on training rows only (`ContentFeatures` rewritten; notebook 03 through the loader). S3 the freeze records split dates, gap, seed and each model's feature set; `score-test` checks them and the committed `docs/checks/frozen_validation.json`; `validate` won't freeze a model that differs from the committed freeze without `--force-refreeze`; the content rule file likewise, and the content comparison checks the Phase 4 predictions against the committed freeze. S4 models saved only after the check. S5 `min_gap_days` removed from `PipelineConfig`; `TimeSplit` refuses under 60 days and copies its dates; gap and seed in `model_info.json`. N2 validation chart folder now a config setting. N3 `get_xy` removed; leakage tests check every feature set and `DataSplit.inputs`. N4 LightGBM levels matched by name. Architecture doc reworded to match the code. 13 new tests; `make check` 162 pass. *(Acceptance: `make clean && make all && make content` 6 min 52 s; fingerprint `b5612a2ea02b…`; only `model_info.json` and the local `frozen_validation.json` differ, by the new `settings` / `min_gap_days` / `seed` fields; every other artifact, all committed figures and checks, and all three notebooks' outputs byte-identical.)*

> **Phase complete:** ✅ clock ___ (time not yet logged) · commit `c7a62b1`

---

## 🟡 Phase 7: Clean-room reproducibility (0:15) · checkpoint at 4:30 · IN PROGRESS
**Tasks (3 / 3)**
1. ✅ `make clean && make all && make test` without `data/raw/news/` (fresh clone, new venv; 5:42; 162 passed; only the catalogue line in generator_checks.md and notebook timestamps differ)
2. ✅ Same, with `data/raw/news/` present, plus `make content` with fresh embeddings (docs/checks and figures byte-identical)
3. ✅ Fix wiring only: `make content` crashed (torch + LightGBM in one process on macOS); embeddings now built in their own step (`python -m churn.data.catalogue`). If any analysis changes are needed, report them rather than making them.

**Checkpoint 7 exit criteria**
- ✅ both runs are green from a clean state
- ⬜ the time log is updated
- ⬜ everything is committed

> **Phase complete:** ⬜ clock ___ · commit ___

---

## ✅ Phase 7b: Batch prediction (added 2026-12-03) · PHASE COMPLETE (commit 0ece3fc)
**Tasks (4 / 4)**
1. ✅ `pipeline/prediction.py` + `src/predict.py`: load the saved LightGBM and calibrator (no refit), score one snapshot date (latest by default), rank, top-5% flag, top-3 grouped SHAP reasons (reading mix never shown)
2. ✅ `make predict` with `SNAPSHOT_DATE` (not part of `make all`)
3. ✅ `tests/test_predict.py` (8 tests; 170 total pass)
4. ✅ README (TL;DR, How to run, Model, metrics table, privacy, AWS, implemented) and `docs/architecture.md`

---

## 🟡 Write-up (outside the time box) · IN PROGRESS
1. 🟡 README sections, including the content comparison result (Phase 6), the LLM note and risk→uplift/experiment design (drafted, commit 0ece3fc; open: Kristine rewrites privacy / risk-to-action / monitoring / next steps, picks the AI overrides, restores Time spent and the honesty note, repo URL)
2. ✅ `docs/product_summary.md` (one page) (commit 60c44fa)
3. 🟡 stats-reviewer pass on all written claims (first pass done: `docs/reviews/stats_review_20261203_writeup.md`, CONCERNS, all 3 blockers, 11 should-fix and 16 notes applied; rerun after Kristine's rewrites)
4. ✅ final fresh-clone run (`make all`, 170 tests, `make predict` green at 60c44fa); secret scan clean (no keys, tokens, emails or local paths in history); no data, model or brief files ever committed

> **Write-up complete:** ⬜

---

## Cuts (summary, revised 2026-12-03)
**Nothing is cut.** The original cut order was never used:
1. ~~Phase 5 down to global SHAP + the confounding demo.~~ Not used: Phase 5 was built in full (2026-12-02).
2. ~~Phase 3 down to one engaged definition with a CI.~~ Not used: Phase 3 kept the definition comparison, and the full EDA is now added as Phase 3b (2026-12-03).
3. ~~Drop the logistic baseline (keep the recency rule).~~ Not used: kept (decision log: *No further cuts*), and it became the recommended model.

**Cuts that were made and later reversed:**
- Phase 6 content comparison: cut before starting (2026-12-01), restored in full (2026-12-03).
- LightGBM SHAP in Phase 5: cut at start-phase (2026-12-02 23:28), reversed five minutes later.
- Phase 3 compact EDA scope (2026-12-02): replaced by the full EDA in Phase 3b (2026-12-03).

**Never cut:** leakage test, baseline, two-gap time split, calibration, bootstrap CIs, `make all`.

## Verification
- `make clean && make all` completes from a fresh clone, with and without the Kaggle file.
- `make test` passes: generate, snapshots, no-leakage, split gaps, evaluate.
- churn-eval table for recency rule vs logistic regression vs LightGBM, with CIs.
- churn-eval paired comparison: section shares vs section shares + headline embeddings (Phase 6).
- leakage-reviewer report in `docs/reviews/`; stats-reviewer findings addressed or noted.

## Next step after approval
`/start-phase` Phase 1 (synthetic dataset).
