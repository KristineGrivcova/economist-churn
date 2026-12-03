# AI usage log: corrections and redirections

Entries are added with `/log-override`. Includes cases where a reviewer subagent was wrong.

## Plan written as a document update, not an implementation plan — 2026-12-01
- **AI proposed:** A phase plan framed as refinements to the existing `docs/plan.md`, listing discrepancies and ending with "update docs/plan.md".
- **Problem:** The request was for an implementation plan; the draft described edits to a document rather than what to build.
- **Correction:** I asked for a standalone implementation plan: per phase, the functions in each module, tests, make targets and the decisions to ask.
- **How it was caught:** My review (rejected at plan approval).

## Plan lacked per-phase checkpoints and visible progress tracking — 2026-12-01
- **AI proposed:** An implementation plan with only two global checkpoints and no way to mark progress; the next version used plain `[ ]` checkboxes.
- **Problem:** No exit criteria per phase, and no way to see at a glance which tasks and phases were done.
- **Correction:** I asked for a checkpoint with exit criteria at every phase, then for clearer completion marks: a status emoji per task, a phase status badge, a "Phase complete" line, and an overview table with task counts.
- **How it was caught:** My review (rejected at plan approval, twice).

## Environment handling — 2026-12-01
- **AI proposed:** Three ways to point the hook and Makefile at an existing Python: prefer `.venv` if present else system `python3`; fix the hook only; or install into the system Python.
- **Problem:** All three treated the environment as something that already exists; none made the pipeline reproducible from a fresh clone.
- **Correction:** I asked for the pipeline to set up its own venv or conda environment, install everything there, and for all work (including the AI's) to run inside it.
- **How it was caught:** My review (answered the option question with a different approach).

## Device dropped from features without asking — 2026-12-01
- **AI proposed:** Engagement features without device, reported as "device is left out: it isn't in the brief and has no planted effect".
- **Problem:** The challenge brief (p.2) lists device as an engagement field the dataset should include; the AI had checked only the Phase 2 prompt and dropped the field itself instead of asking.
- **Correction:** I asked whether device was in the brief and to double-check the requirements; after the check I chose one feature, app_share_90d.
- **How it was caught:** My review (I checked the AI's claim against the challenge brief).

## Phase prompt revisions in docs/plan.md — 2026-12-02
The `/start-phase` prompts were drafted during pre-work, then revised before each phase as decisions were made and earlier phases changed what existed. Dates and reasons come from the git history of `docs/plan.md`; the diffs are in the commits named.

### Phase 1 prompt — 2026-12-01 (`6c39d31`, "Align Phase 1 prompt with agreed decisions")
- **Original:** a generator for ~20k subscribers over 12 months with subscriber, daily engagement, event and offer tables; a price rise, promo-end churn and a non-random offer built in; headlines from an openly licensed dataset.
- **Problem:** it predated the Phase 1 scoping decisions (strict 12-month window, price rise late in training, News Category Dataset with a synthetic fallback, section shares only).
- **Change:** added `content.py` and the synthetic-catalogue fallback; strict window with no warm-up; auto-renew; terms and cancellation requests that start a notice period; one noisy latent-risk equation; price rise from about May; the offer's true effect saved to a ground-truth file that features never read; coarse sections; bylines, links and descriptions dropped; the CLI, tests and D6 as the agreed basis.

### Phase 2 and Phase 4 prompts — 2026-12-01 (`447d0c0`, "Align Phase 2 and Phase 4 prompts with CLAUDE.md rules")
- **Original (Phase 2):** snapshots and label only; exclusion of already-cancelled subscribers; a leakage test.
- **Original (Phase 4):** a single 60-day gap "between the last training snapshot and the first test snapshot", with no validation-to-test gap.
- **Problem:** the Phase 4 prompt broke the CLAUDE.md rule requiring a gap of at least 60 days both train→validation and validation→test, and did not say that preprocessing is fitted on training data only or that thresholds are chosen on validation. The Phase 2 prompt had no feature list, no notice-period exclusion and no label-maturity rule.
- **Change (Phase 2):** added `features.py`, snapshot dates Apr–Nov with a 90-day look-back, the label known at t + 60, the notice-period exclusion, the full point-in-time feature list, "ground truth never read", the label in a separate column, and the three leakage checks plus toy snapshot tests.
- **Change (Phase 4):** two 60-day gaps with `check_gaps()`; a candidate split; preprocessing fitted on train only; top-k / threshold on validation; test scored once; paired bootstrap against the baseline; split and evaluate tests; a note that there are only ~2 training snapshots.

### Phase 6 and Phase 7 prompts — 2026-12-01 (`aca2aeb`, "Update plan.md phase table, cut content phase, revise cut order")
- **Original (Phase 6):** compare section shares with headline embeddings (MiniLM, PCA, paired bootstrap).
- **Original (Phase 7):** one clean `make all` run.
- **Change:** the Phase 6 prompt was removed because the phase was cut (logged decision: content/LLM scope), and replaced by a README note with the pre-agreed adoption rule. Phase 7 now runs twice, with and without `data/raw/news`. Phase budgets and the cut order were revised at the same time.

### Phase 2 prompt — 2026-12-01 (`d00d7ea`, "Update the Phase 2 prompt to match the Phase 1 tables and decisions")
- **Problem:** after Phase 1 the prompt still described generic inputs, not the tables Phase 1 actually built.
- **Change:** inputs restricted to the observable tables (never `ground_truth/` and never `reads.parquet`); exact snapshot dates; `term_end` naming; the label derived from `renewal` events and terms; the notice period defined by a `cancellation_request` before the snapshot for the current term; engagement features from `engagement_daily`; auto-renew from `auto_renew_at_start` plus events; `country` and `age_band` audit-only; the data dictionary added to the agreed basis.

### Phase 3 prompt — 2026-12-02 (uncommitted)
- **Original:** EDA "using functions from src/churn/features.py", comparing "stayers vs churners", with candidate engaged definitions and "30-day churn" with CIs and stability.
- **Problem:** it predated Phase 2. The data now comes from `data/snapshots/snapshots.parquet`, the label is lapse at renewal in the renewal-due cohort (not generic 30-day churn), and Phase 2 added features (app share) and review notes (May price rise, coarse sections only).
- **Change:** the AI drafted an update when I asked whether Phase 3 needed a prompt, and I accepted it: read the snapshot table; logic in package functions (`engaged_flag`, `rate_with_ci`) with the notebook only plotting; renewers vs lapsers; app share added; lapse rate by month; definitions from engagement features only; bootstrap CIs and stability; associations only; coarse sections only; figures to `docs/figures/`; D7, the decision log and the data dictionary as the basis.
- **Open:** two points in the new prompt were the AI's choices, flagged to be asked in Phase 3: engaged definitions from engagement features only, and bootstrap CIs.

## Explanations had become too technical to follow — 2026-12-02
- **AI proposed:** Replies, decision questions and documentation written in dense technical language (e.g. "rolling-origin evaluation", "bootstrap CIs", "purging and embargo"), assuming I could follow every term and how the choices connect.
- **Problem:** By this point (after Phases 1–2, with 38 logged decisions and a detailed generator), the implementation choices had become hard to understand. The project needed simplifying, and so did the way choices were explained to me: I must be able to explain every decision in the interview, and the README and product summary are for readers outside data science.
- **Correction:** I asked for a plain-language explanation of the Phase 3 decisions, then made that style the standard. A "How to write" section was added to CLAUDE.md (plain language first, technical terms explained once, concrete numbers from our data, "in plain terms" for each choice, caveats kept), and the `/start-phase` and `/log-decision` commands now point to it.
- **How it was caught:** My review (I couldn't follow the explanations easily, so I asked for them to be rewritten).

## The model would be months out of date when tested, and would need retraining — 2026-12-02
- **AI proposed:** For the Phase 4 split, train on Apr–May, tune on Jul–Aug and test on Oct–Nov. The recommendation was argued only on test cleanliness (Oct–Nov never looked at) and on the size of the validation and test sets.
- **Problem:** The AI had not raised how current the model would be. The newest training snapshot (1 May) is 5–6 months older than the test months, longer than the ~3 months over which churn models were found to lose almost no accuracy (Neslin et al. 2006, S1), and the training months include the May price rise. In real use a model would also need regular retraining, which the plan did not cover.
- **Correction:** I asked why training and validation sit so far ahead of the test months and how the model could stay current. The AI then explained:
  - **Labels arrive about 60 days late.** This is unavoidable: on scoring day t, the newest usable training snapshot is at least 60 days old.
  - **The fixed split adds about two more months** because Jul–Aug are kept for tuning and calibration.
  - **What research says about timing** (D2, D5, D22).
  - **The refit-before-test option**, which conflicts with fitting isotonic calibration on the same Jul–Aug data.
  - **How production would retrain**: monthly scoring, delayed-label checks, quarterly retraining, a triggered retrain after events such as a price change.

  The test result will be described as a cautious estimate from a deliberately stale model, and retraining goes into the README's production note. The split itself is still to be decided at the time of this entry.
  - **Outcome:** I chose train Apr–Jun | validate Aug | test Oct–Nov instead of the recommended Apr–May | Jul–Aug | Oct–Nov, for more training data and a model one month fresher (decision log: *Phase 4 split*).
- **How it was caught:** My review (I questioned the recommended split before answering the decision question).

**Illustrations.** These show how the setup works over time. They are conceptual; the notes under each say where they simplify our actual pipeline.

![Model lifecycle: development, final refit, live scoring and quarterly retraining](illustrations/model_lifecycle_timeline.png)

*Model lifecycle.*
- **Development:** fit on training snapshots, tune on validation, score the test months once. Each step is separated by a 60-day gap, because labels take 60 days to arrive.
- **Final refit:** once the design is fixed, retrain on train + validation so the deployed model is as fresh as possible.
- **Live scoring:** score every month; each run's answers only arrive about two months later.
- **Quarterly retraining:** a rolling window of recent snapshots, with hyperparameters kept frozen.

*Notes:*
- The development row shows one possible layout: train Apr–Jun, validate Aug, test Oct–Nov. The split was still being decided when this was drawn.
- The final refit needs its own calibration step. Isotonic calibration fitted on validation cannot be reused once validation is part of training.

![Production schedule: monthly scoring, delayed holdout checks, scheduled and triggered retraining](illustrations/production_schedule.png)

*A year in production.*
- **Every day:** ingest events and run data-quality checks.
- **On the 1st of each month:** batch-score everyone due for renewal.
- **About two months later:** check precision, lift and calibration on an untreated holdout, once that month's answers are known.
- **Every quarter:** retrain, with a new calibrator.
- **After a known event,** such as a price rise: run an extra calibration check, and retrain early if the model has drifted.
- **Once a year:** re-tune the hyperparameters.

This matches research D22 (quarterly plus triggered retraining; real performance only measurable once labels mature).

*Note:* the price rise is shown in June as an example. In our synthetic data it takes effect on 1 May.

![Anatomy of one snapshot: 90 days of features before the date, the label window after it, and stacked monthly tables](illustrations/snapshot_anatomy.png)

*One snapshot (1 June).*
- **Features:** use only the 90 days before the snapshot date.
- **Label:** asks whether a subscription that expires in the next 30 days is renewed.
- **Confirmation:** the answer is confirmed up to 30 days after that.
- **The table:** each snapshot is one row per renewal-due subscriber. The training set stacks several monthly tables.

*Notes:*
- The exact label rule is: the term expires in (Jun 1, Jul 1], and there is no renewal within 30 days of *that subscriber's own* expiry. "By Jul 31" is the latest possible date, for a term expiring on Jul 1.
- In our features the trend is a difference in active days (last 28 days minus the 28 before), not a percentage.
- The example rows are made up.

## Split and calibration chosen differently from the AI's recommendations — 2026-12-02
- **AI proposed:**
  - **Split:** train Apr–May | validate Jul–Aug | test Oct–Nov.
  - **Calibration:** Platt scaling, a simple 2-number correction.
  - **Calibration, second round:** when the split changed, a switch to Platt.
- **Problem:** The recommended split kept more validation data (893 lapses) but left the model with less to learn from and further out of date. Platt can't fix unusual shapes of miscalibration. The AI had argued mostly for safety, not for what the model needs to be useful.
- **Correction:**
  - **Split:** I chose train Apr–Jun | validate Aug | test Oct–Nov, for 45% more training data and a fresher model.
  - **Calibration:** I first chose isotonic regression. When the smaller validation set made isotonic riskier, I chose to fit both and compare them rather than switch.
  - **The AI's follow-up:** it pointed out that comparing on the same rows used for fitting would almost always favour isotonic, and suggested 5-fold cross-fitting within August. I accepted that.
- **How it was caught:** My review (answered the option questions with non-recommended options).

## Logistic regression inputs were hand-picked with no tuning — 2026-12-02
- **AI proposed:** A logistic regression baseline with a fixed, hand-picked list of 8 inputs. The other options offered were also fixed lists (5 engagement-only inputs, or all 34). None of them chose inputs from the data or tuned the model.
- **Problem:** A fixed list with default settings may undersell what a simple straight-line model can do, which makes LightGBM look better than it is. The question of which inputs work best, and in what form, was never asked.
- **Correction:** I asked whether we could tune which inputs the regression uses, and how they work best. The AI then set out three kinds of tuning:
  - **Which inputs:** a lasso (L1) penalty picks them from all 34.
  - **How strongly:** the L2 penalty strength is chosen on validation.
  - **In what shape:** skewed counts are log-transformed.

  I chose the 8 fixed inputs with log-transformed counts and the L2 strength tuned on validation. A lasso-chosen list would be unstable with only 455 validation lapses (decision log: *Logistic regression baseline*).
- **How it was caught:** My review (I questioned the option list before answering).

## Statistics reviewer caught weaknesses in the AI's evaluation design before test — 2026-12-02
- **AI proposed:** An evaluation with three weaknesses:
  - a single "no model" baseline ranking by days since last read only;
  - a segment report giving precision@5% within each segment;
  - calibrated validation scores used for every metric, including ranking.
- **Problem:**
  - **The baseline ignored plan,** so the models' lift over it (6× vs 2.5×) overstated what they add. A plan-aware rule (annual first, then auto-renew off, then recency) reached 21% top-5% precision on validation, against 22–24% for the models.
  - **The segment metric ranked each segment against itself,** but the team contacts the overall top 5%. It said nothing about who actually gets contacted.
  - **Stitching five cross-fitted calibrators changed the validation ranking slightly,** which would have made validation and test tables inconsistent.
  - **Also flagged:** no pre-set rule for choosing between LightGBM and logistic on test, and Platt was not to be described as "improved calibration".
- **Correction:** I chose to run the stats-reviewer before scoring test, not after as planned. Following its report I decided:
  - a pre-set winner rule;
  - a second, plan-aware rule baseline;
  - ranking metrics from raw scores and calibrated scores only for probability checks;
  - fairness measured on the real contact list;
  - Oct vs Nov reported separately;
  - frozen cutoffs and a fingerprint;
  - calibration inside the top 5%.

  All were fixed while test was still unseen (report: `docs/reviews/stats_review_20261202_2225.md`).
- **How it was caught:** The stats-reviewer subagent, run before test at my request.

## Decision questions written in jargon — 2026-12-02
- **AI proposed:** Phase 5 decision questions using unexplained terms ("deciles", "99th percentile", "weight by offered rows", "model curve", "out-of-sample", "interventional"), and a question about the confounding demo before explaining what the demo is.
- **Problem:** Broke the CLAUDE.md "How to write" rule: plain language, each term explained once, answer first. I could not answer without asking what the demo was.
- **Correction:** I rejected the questions and asked whether the plain-language rule had been followed. The AI rewrote them in everyday words and I answered the rewritten versions.
- **How it was caught:** My review.

## Timestamps added to decision log entries
- **AI proposed:** Decision log entries headed with the date and time, as the log-decision command's format says.
- **Problem:** I didn't want timestamps on the entries.
- **Correction:** I told the AI not to add timestamps; every later entry in `docs/decisions.md` and here has none.
- **How it was caught:** My review.

## Cut list revised before saying what had been cut
- **AI proposed:** A decision question on how to rewrite the cut list in the implementation plan (record what happened, add a Phase 7 fallback, or strike out the old order), with no plain summary first of what had actually been cut.
- **Problem:** I couldn't choose without knowing what had been cut so far, and none of the options was what I wanted.
- **Correction:** I stopped the question and asked what had been cut (Phase 6 only; the Phase 5 LightGBM SHAP cut had been reversed). I then brought back the full EDA (as Phase 3b) and the full Phase 6 content comparison, and had the plan updated so nothing is cut.
- **How it was caught:** My review.

## Phase 7 paused to restructure the code first
- **AI proposed:** Starting Phase 7 (the clean-room reproducibility check) on the function-based code, with decision questions about where and how to run it.
- **Problem:** The code did not follow standard production practices: no object-oriented model definitions with a shared base class, no data loader class owning the split, feature engineering and checks, and no defined training pipeline. Checking reproducibility before restructuring would have checked code that was about to change.
- **Correction:** I stopped the Phase 7 questions and asked for a proposed structure to discuss first. The AI proposed one; I agreed it, and it became Phase 6b (a pure refactor that had to reproduce every result byte for byte), with Phase 7 moved after it.
- **How it was caught:** My review.

## Choices made against the AI's recommendation (Phases 6 and 6b)
- **AI proposed:** (1) Phase 6: add an exception line under the privacy rule in CLAUDE.md allowing headline embeddings in the offline comparison. (2) Phase 6b: replace `print()` with Python's `logging` module.
- **Problem:** (1) I wanted CLAUDE.md left as it is. (2) I wanted the code kept simple to explain, with the production gap stated openly instead.
- **Correction:** (1) CLAUDE.md not changed; the exception is recorded in the decision log and `docs/privacy_content.md` only. (2) `print()` kept; `docs/architecture.md` (and later the README) say that production code would use `logging`.
- **How it was caught:** My review of the decision questions.

## Engagement features miscounted as 22
- **AI proposed:** Phase 3b decision questions and the decision log entry "Phase 3b features: all 22".
- **Problem:** There are 23 engagement features (12 counts over 7/28/90 days, days since last read, trend, sections read, app share, 7 section shares). The wrong number reached the decision log and the implementation plan.
- **Correction:** The AI found the miscount when it wrote the feature list in code (a test checks there are 23), corrected the decision log entry (marked as a correction) and the plan, and told me. The decision itself (chart every engagement feature) did not change.
- **How it was caught:** The AI's own check while implementing (a unit test on the feature list).
