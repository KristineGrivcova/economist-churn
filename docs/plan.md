# Work plan

How I planned and ran this exercise: the AI-assisted workflow, the phases and their time budgets, the decisions each phase needed, and what I was prepared to cut. The evidence behind each decision is in `docs/research/decisions/` (D1–D23). What I actually decided, and why, is logged in `docs/decisions.md`; where I corrected the AI is logged in `docs/ai_log.md`.

**Time box:** 6 hours of implementation, tracked in `docs/timelog.md`. Planning, research, setup and the write-up are outside the box, as the brief allows.

---

## 1. Workflow and tooling

**Tool:** Claude Code, configured in this repo:

| Component | Purpose |
|---|---|
| `CLAUDE.md` | Project rules. I make the analytical decisions, and Claude asks me (multiple choice, with trade-offs) before any non-trivial choice. Also: point-in-time features, time-based splits, preprocessing fitted on training data only, no accuracy headline, drivers described as associations |
| `/start-phase` | Starts each phase in planning mode. Claude plans, lists the decisions the phase needs and asks me each one. No code until I approve |
| `/log-decision`, `/log-override` | Record my decisions (`docs/decisions.md`) and the times I redirected the AI (`docs/ai_log.md`) |
| `/run-pipeline` | Runs `make all` and summarises the key metrics |
| `leakage-reviewer` subagent | Independent review, with fresh context, of snapshot, label, feature and split code for leakage |
| `stats-reviewer` subagent | Independent review of metrics, uncertainty, explanations and written claims |
| `churn-eval` skill | One evaluation procedure for every model (PR-AUC, precision/lift@k, calibration, bootstrap CIs, segment breakdown), so comparisons are like-for-like |
| Hook (`.claude/hooks/check.sh`) | Runs lint and tests after every Python edit; failures go back to Claude automatically |
| Permissions (`.claude/settings.json`) | Some commands are allowed freely, some need my approval (commits, pushes, installs) and some are blocked |

**The loop for every phase**
1. `/clear`, then `/start-phase <goal>`. Claude plans and asks the phase's decisions.
2. I answer, then record the important choices with `/log-decision`.
3. Claude implements **one step at a time**. I read each diff; the hook runs tests.
4. A reviewer subagent checks the riskiest phases. I decide what to act on.
5. Corrections are logged with `/log-override`.
6. Commit, and update the time log.

**Why this setup:** the main risks in this task are methodological (leakage, overclaiming, misleading metrics), not volume of code. So the configuration puts its effort into review, guardrails and keeping decisions with me, rather than into autonomous generation.

---

## 2. Before the clock (not counted)

- **Research:** the evidence for each analytical decision, with sources (`docs/research/`).
- **Dataset licensing:** I considered the public KKBox churn dataset, but its competition rules restrict data use to the competition, forums and academic research/education. So I use **synthetic data calibrated to published news-subscription statistics** (D6).
- **Repo, environment and config:** set up and checked (commands, subagents, skill and hook all working).
- **Overall plan:** I prompted Claude in plan mode with the brief's requirements and asked it to propose phases, time budgets and what could be cut, then to ask me the high-level decisions.

---

## 3. Phases (6-hour budget)

| Phase | Budget | Output | Key decisions | Review |
|---|---|---|---|---|
| 1. Dataset | 0:00–0:50 | `generate.py`, `content.py` (headlines + synthetic fallback), data dictionary, `tests/test_generate.py` | D6 | Sanity checks |
| 2. Snapshots, labels, features, leakage test | 0:50–1:50 | `snapshots.py`, `features.py`, `tests/test_snapshots.py`, `tests/test_no_leakage.py` | D1–D5, D8 | **leakage-reviewer** + `make review` |
| 3. EDA, engaged-subscriber definition | 1:50–2:25 | EDA notebook, definition | D7 | — |
| 4. Baselines, model, evaluation | 2:25–3:40 | `split.py`, `model.py`, `evaluate.py`, `train.py` (SageMaker-compatible), metrics | D5, D9–D15 | **stats-reviewer** |
| 5. Drivers and explanations | 3:40–4:15 | `explain.py`, confounding demo, figures | D16 | — |
| 6. Content features comparison | ✂️ cut | README note instead (logged decision: content/LLM scope) | D17 | — |
| 7. Reproducibility check | 4:15–4:30 | clean `make all` + tests, with and without the Kaggle file | — | — |
| Buffer | 4:30–5:30 | spare time, goes to Phase 4 first | — | — |

### Phase 1: Dataset
```
/start-phase Synthetic data generator in src/churn/generate.py and content layer in
src/churn/content.py. ~20k subscribers, strict 12-month window (no warm-up), calibrated to
published news-subscription statistics (monthly churn of a few percent; engagement as active
days per month). Tables: subscribers (plan, price, start date, acquisition channel, discount and
promo end, auto-renew, country, age band), daily engagement (articles by coarse section, device,
newsletter opens, podcast listens), subscription terms and events (renewals, cancellation
requests that start a notice period, auto-renew changes) and a historical retention offer.
Built in, via one noisy latent-risk equation: promo-end churn, auto-renew, channel,
newsletter/podcast use, a price rise affecting renewals from about May (late in the training
window), and a retention offer given non-randomly to at-risk subscribers, with its true effect
saved to a separate ground-truth file that features never read. Effects must be noisy, so the
model can't just recover planted rules. Content: News Category Dataset (CC BY 4.0) from
data/raw/news if present, else a synthetic catalogue; map categories to ~8 coarse sections;
drop authors, link, short_description. CLI: --seed --news --out (make data).
Also docs/data_dictionary.md (synthetic vs real, calibration sources) and tests/test_generate.py.
Use docs/research/decisions/D6.md and docs/decisions.md as the agreed basis.
```
**Check:** monthly churn rate, engagement decline before churn, and how cleanly each synthetic feature separates churners from non-churners. If the separation is too clean, add noise.

### Phase 2: Snapshots, labels and the leakage test (the most important phase)
```
/start-phase Build src/churn/snapshots.py and src/churn/features.py (make snapshots writes both).
Inputs: the observable tables in data/processed/ only (subscribers, terms, events, offers,
engagement_daily); never data/processed/ground_truth/ and never reads.parquet (finer than
section level). Monthly snapshots on the 1st of 2025-04..2025-11 (90-day look-back; label
fully known at snapshot_date + 60 days), one row per (subscriber_id, snapshot_date) for
subscribers active and renewal-due at that date (term_end in (snapshot_date, snapshot_date +
30 days]). Label = lapse at renewal: no `renewal` event within 30 days after term_end, derived
from terms and events. Exclude subscribers already lapsed, or with a cancellation_request
dated before snapshot_date for the current term (notice period). Features (point-in-time,
events strictly before snapshot_date): engagement over 7/28/90-day windows from
engagement_daily (active days, articles, recency, coarse section shares and breadth,
newsletter/podcast, 28-day trend) and contract features (tenure, plan, price paid, price change
at next renewal, days since promo end, auto-renew as of snapshot_date from auto_renew_at_start
plus auto_renew events, channel, offers received before snapshot_date). country and age_band
are audit-only, not features. Label kept in a separate column. Also tests/test_snapshots.py
(expiry window, exclusions, labels on toy data) and tests/test_no_leakage.py (features
identical after dropping events on/after snapshot_date; unchanged when future events are
injected; no label or ground-truth columns among features). Use
docs/research/decisions/D1-D5.md, docs/decisions.md and docs/data_dictionary.md as the
agreed basis.
```
**Decisions:** churn definition (D1), unit and windows (D2), renewal-due cohort (D3), exclusions and auto-renew (D4).
**Review:** leakage-reviewer subagent, plus `make review` (a headless review saved to `docs/reviews/`).

### Phase 3: EDA and the "engaged subscriber" definition
```
/start-phase Engagement EDA in notebooks/01_eda.ipynb, reading data/snapshots/snapshots.parquet
(built in Phase 2) with any new logic in src/churn/ (e.g. engaged_flag in features.py, rate_with_ci
in evaluate.py); the notebook only calls package functions and plots. Compare renewers vs lapsers
(label = lapse at renewal, renewal-due cohort) on active days, recency, articles, coarse section
shares and breadth, newsletter/podcast use, app share and the 28-day trend; show lapse rate by
snapshot month (May price rise). Propose 2-3 candidate definitions of an engaged subscriber from
engagement features only (not contract features), and show the lapse rate for each with bootstrap
confidence intervals and month-to-month stability. Describe differences as associations, keep
section reading at coarse level only, and save figures to docs/figures/. Use
docs/research/decisions/D7.md, docs/decisions.md and docs/data_dictionary.md as the agreed basis.
```
**Decision:** the engaged definition (D7) is a product decision, so I choose it.

### Phase 4: Baselines, model and evaluation
```
/start-phase Phase 4 (split, baselines, model, evaluation). Follow the Phase 4 tasks in
docs/implementation_plan.md, including the leakage-review S2 guards. Read X, y only via
get_xy() on data/snapshots/snapshots.parquet.
Build order, so make all goes green early: (1) src/churn/split.py with time_split() and
check_gaps(min_days=60) between train->val and val->test snapshot dates; (2) recency-rule
baseline in src/churn/model.py; (3) extend src/churn/evaluate.py for the churn-eval skill
(reuse bootstrap_ci for CIs and the paired bootstrap), src/train.py (SageMaker-compatible,
local paths by default) and make train/evaluate; (4) LightGBM without imbalance flags,
early stopping on validation, small fixed grid, fixed seed; (5) logistic regression on ~6-8
features with imputer/scaler/encoder fit on training only; (6) calibration and capacity k on
validation only. Score test once. Extend tests/test_evaluate.py; add tests/test_split.py.
Candidate split: train Apr-May | val Jul-Aug | test Oct-Nov (25,841 training rows, ~1,100
lapses); ask me about alternatives. Risk to check: next_price_change_pct marks every monthly
row in May but almost only annual rows from June, so report test results by plan and flag
the shift. For monthly plans the price effect is learned from May alone (0% of monthly rows
in Apr or Jun-Nov), so it is confounded with the month and won't apply to monthly test rows.
Oct-Nov have not been looked at so far.
```
**Decisions:** split months and gap (D5), baselines (D9), model settings (D10–D11), metrics (D12), calibration (D13), top-k / threshold on validation (D14), uncertainty (D15).
**Review:** `/run-pipeline`, then the stats-reviewer subagent.

### Phase 5: What drives predictions
```
/start-phase Phase 5 (drivers and the confounding demo) in src/churn/explain.py; the notebook
notebooks/02_drivers.ipynb only calls package functions and plots. Use the frozen Phase 4
models in artifacts/model/ (no refitting, no new tuning) and take X only via get_xy(). The
recommended model is the logistic regression (pre-set rule on test), so explain it first:
global drivers from its standardised weights (artifacts/output/logistic_coefficients.csv) and
per-subscriber reasons as weight x standardised value. Use LightGBM as the comparison model:
interventional TreeSHAP with a training background sample, and check whether the two models
agree on the top drivers. Cross-check global importance with permutation importance (ask me
whether on validation or test rows). Show how lapse risk changes with each of the top 5 drivers,
and the top reasons for 3 example subscribers (high, medium, low risk), with no audit columns
(country, age_band) shown. Section shares may appear only in global, aggregate summaries as
coarse engagement signals; never show them as an individual subscriber's reasons and never
interpret them as views. Confounding demo: join the ground-truth offer for each row's current
renewal (data/processed/ground_truth/renewals.parquet, read only here, never as a feature) and
compare three estimates of the offer's effect on lapse: naive (offered vs not offered), adjusted
within deciles of the model's risk score, and the planted truth (about 20% relative reduction).
Word every driver as an association. Say plan, promo-end and price-change effects are planted
drivers the model recovered, not discoveries; plan dominates (logistic weight -1.8); offers_90d
is confounded by targeting; the notice-period exclusion strengthens auto-renew; and the
generator's offer targeting looks ahead to auto-renew at expiry (46 rows). Save figures to
docs/figures/ and ask me whether make explain joins make all. Use docs/research/decisions/D16.md,
D20.md, docs/decisions.md and docs/data_dictionary.md as the agreed basis.
```
**Decisions:** explanation method and wording (D16); permutation rows; example subscribers; confounding adjustment; `make explain` in `make all`.

### Phase 6: Content features comparison ✂️ cut
Cut before starting (logged decision: content/LLM feature scope). Per-subscriber headline
embeddings go beyond the coarse-section privacy rule, and any gain on synthetic data would only
reflect what the generator planted. The model uses coarse section shares only. Constraint 4 is
answered in the README: how embedding/LLM features would be tested on real data (pre-agreed rule:
adopt only if PR-AUC improves by >= 0.01 with a paired-bootstrap CI excluding zero, and a privacy
review passes). Evidence: D17.

### Phase 7: Reproducibility check
```
Delete generated data and artifacts, run make all from scratch, run the full test suite, and
report any failures without changing the analysis. Do this twice: without data/raw/news
(synthetic catalogue fallback) and with it.
```

---

## 4. If I fall behind
- **Never cut:** the leakage test, the baseline, the time-based split (both 60-day gaps),
  calibration, uncertainty reporting and `make all`.
- **Already cut:** Phase 6 (content comparison) is a README note. That frees the 1:00 buffer.
- **Checkpoints:** Phase 2 done by 1:50 (leakage test green); Phase 4 done by 3:40. If Phase 4
  runs late, the buffer goes to Phase 4 before Phase 5.
- **Cut order if behind:**
  1. Phase 5 down to global SHAP importance + the confounding demo.
  2. Phase 3 down to one engaged definition with a CI.
  3. Drop the logistic baseline (keep the recency rule).

---

## 5. Write-up (outside the time box)
- **README:** drafted section by section from `docs/decisions.md`, `docs/ai_log.md` and the metrics. The analytical sections (risk to action, privacy, monitoring, next steps) are written by me.
- **One-page product summary** (`docs/product_summary.md`): plain language, 3–4 actions, and what we don't know yet.
- **Overclaim check:** the stats-reviewer subagent reviews the README and summary.
- **AI usage section:** the configuration above, where it helped, where I overrode it (from `docs/ai_log.md`), and any code I don't fully understand.
- **Final checks:** fresh clone + `make all` + tests; secret scan; no data files committed.
