# AI usage log: corrections and redirections

Entries are added with `/log-override`. Includes cases where a reviewer subagent was wrong.

## Plan written as a document update, not an implementation plan — 2026-12-01 15:03
- **AI proposed:** A phase plan framed as refinements to the existing `docs/plan.md`, listing discrepancies and ending with "update docs/plan.md".
- **Problem:** The request was for an implementation plan; the draft described edits to a document rather than what to build.
- **Correction:** I asked for a standalone implementation plan: per phase, the functions in each module, tests, make targets and the decisions to ask.
- **How it was caught:** My review (rejected at plan approval).

## Plan lacked per-phase checkpoints and visible progress tracking — 2026-12-01 15:03
- **AI proposed:** An implementation plan with only two global checkpoints and no way to mark progress; the next version used plain `[ ]` checkboxes.
- **Problem:** No exit criteria per phase, and no way to see at a glance which tasks and phases were done.
- **Correction:** I asked for a checkpoint with exit criteria at every phase, then for clearer completion marks: a status emoji per task, a phase status badge, a "Phase complete" line, and an overview table with task counts.
- **How it was caught:** My review (rejected at plan approval, twice).

## Environment handling — 2026-12-01 17:23
- **AI proposed:** Three ways to point the hook and Makefile at an existing Python: prefer `.venv` if present else system `python3`; fix the hook only; or install into the system Python.
- **Problem:** All three treated the environment as something that already exists; none made the pipeline reproducible from a fresh clone.
- **Correction:** I asked for the pipeline to set up its own venv or conda environment, install everything there, and for all work (including the AI's) to run inside it.
- **How it was caught:** My review (answered the option question with a different approach).

## Device dropped from features without asking — 2026-12-01 23:25
- **AI proposed:** Engagement features without device, reported as "device is left out: it isn't in the brief and has no planted effect".
- **Problem:** The challenge brief (p.2) lists device as an engagement field the dataset should include; the AI had checked only the Phase 2 prompt and dropped the field itself instead of asking.
- **Correction:** I asked whether device was in the brief and to double-check the requirements; after the check I chose one feature, app_share_90d.
- **How it was caught:** My review (I checked the AI's claim against the challenge brief).

## Phase prompt revisions in docs/plan.md — 2026-12-02 12:45
The `/start-phase` prompts were drafted during pre-work, then revised before each phase as decisions were made and earlier phases changed what existed. Dates and reasons come from the git history of `docs/plan.md`; the diffs are in the commits named.

### Phase 1 prompt — 2026-12-01 15:10 (`6c39d31`, "Align Phase 1 prompt with agreed decisions")
- **Original:** a generator for ~20k subscribers over 12 months with subscriber, daily engagement, event and offer tables; a price rise, promo-end churn and a non-random offer built in; headlines from an openly licensed dataset.
- **Problem:** it predated the 15:03 decisions (strict 12-month window, price rise late in training, News Category Dataset with a synthetic fallback, section shares only).
- **Change:** added `content.py` and the synthetic-catalogue fallback; strict window with no warm-up; auto-renew; terms and cancellation requests that start a notice period; one noisy latent-risk equation; price rise from about May; the offer's true effect saved to a ground-truth file that features never read; coarse sections; bylines, links and descriptions dropped; the CLI, tests and D6 as the agreed basis.

### Phase 2 and Phase 4 prompts — 2026-12-01 15:11 (`447d0c0`, "Align Phase 2 and Phase 4 prompts with CLAUDE.md rules")
- **Original (Phase 2):** snapshots and label only; exclusion of already-cancelled subscribers; a leakage test.
- **Original (Phase 4):** a single 60-day gap "between the last training snapshot and the first test snapshot", with no validation-to-test gap.
- **Problem:** the Phase 4 prompt broke the CLAUDE.md rule requiring a gap of at least 60 days both train→validation and validation→test, and did not say that preprocessing is fitted on training data only or that thresholds are chosen on validation. The Phase 2 prompt had no feature list, no notice-period exclusion and no label-maturity rule.
- **Change (Phase 2):** added `features.py`, snapshot dates Apr–Nov with a 90-day look-back, the label known at t + 60, the notice-period exclusion, the full point-in-time feature list, "ground truth never read", the label in a separate column, and the three leakage checks plus toy snapshot tests.
- **Change (Phase 4):** two 60-day gaps with `check_gaps()`; a candidate split; preprocessing fitted on train only; top-k / threshold on validation; test scored once; paired bootstrap against the baseline; split and evaluate tests; a note that there are only ~2 training snapshots.

### Phase 6 and Phase 7 prompts — 2026-12-01 15:15 (`aca2aeb`, "Update plan.md phase table, cut content phase, revise cut order")
- **Original (Phase 6):** compare section shares with headline embeddings (MiniLM, PCA, paired bootstrap).
- **Original (Phase 7):** one clean `make all` run.
- **Change:** the Phase 6 prompt was removed because the phase was cut (logged decision: content/LLM scope), and replaced by a README note with the pre-agreed adoption rule. Phase 7 now runs twice, with and without `data/raw/news`. Phase budgets and the cut order were revised at the same time.

### Phase 2 prompt — 2026-12-01 17:32 (`d00d7ea`, "Update the Phase 2 prompt to match the Phase 1 tables and decisions")
- **Problem:** after Phase 1 the prompt still described generic inputs, not the tables Phase 1 actually built.
- **Change:** inputs restricted to the observable tables (never `ground_truth/` and never `reads.parquet`); exact snapshot dates; `term_end` naming; the label derived from `renewal` events and terms; the notice period defined by a `cancellation_request` before the snapshot for the current term; engagement features from `engagement_daily`; auto-renew from `auto_renew_at_start` plus events; `country` and `age_band` audit-only; the data dictionary added to the agreed basis.

### Phase 3 prompt — 2026-12-02 12:45 (uncommitted)
- **Original:** EDA "using functions from src/churn/features.py", comparing "stayers vs churners", with candidate engaged definitions and "30-day churn" with CIs and stability.
- **Problem:** it predated Phase 2. The data now comes from `data/snapshots/snapshots.parquet`, the label is lapse at renewal in the renewal-due cohort (not generic 30-day churn), and Phase 2 added features (app share) and review notes (May price rise, coarse sections only).
- **Change:** the AI drafted an update when I asked whether Phase 3 needed a prompt, and I accepted it: read the snapshot table; logic in package functions (`engaged_flag`, `rate_with_ci`) with the notebook only plotting; renewers vs lapsers; app share added; lapse rate by month; definitions from engagement features only; bootstrap CIs and stability; associations only; coarse sections only; figures to `docs/figures/`; D7, the decision log and the data dictionary as the basis.
- **Open:** two points in the new prompt were the AI's choices, flagged to be asked in Phase 3: engaged definitions from engagement features only, and bootstrap CIs.

## Explanations had become too technical to follow — 2026-12-02 14:20
- **AI proposed:** Replies, decision questions and documentation written in dense technical language (e.g. "rolling-origin evaluation", "bootstrap CIs", "purging and embargo"), assuming I could follow every term and how the choices connect.
- **Problem:** By this point (after Phases 1–2, with 38 logged decisions and a detailed generator), the implementation choices had become hard to understand. The project needed simplifying, and so did the way choices were explained to me: I must be able to explain every decision in the interview, and the README and product summary are for readers outside data science.
- **Correction:** I asked for a plain-language explanation of the Phase 3 decisions, then made that style the standard. A "How to write" section was added to CLAUDE.md (plain language first, technical terms explained once, concrete numbers from our data, "in plain terms" for each choice, caveats kept), and the `/start-phase` and `/log-decision` commands now point to it.
- **How it was caught:** My review (I couldn't follow the explanations easily, so I asked for them to be rewritten).
