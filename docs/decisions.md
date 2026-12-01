# Analytical decision log

Entries are added with `/log-decision`. Newest at the bottom.

## Train/validation/test split gap — 2026-12-01 14:30
- **Decision:** Split gap: 60 days between snapshot dates (last training snapshot ≥60 days before first validation/test snapshot).
- **Alternatives considered:** 90 days: CLAUDE.md's original wording (30 days after the label window ends) applied to the lapse-at-renewal label, i.e. 60 days for the label to mature plus a 30-day buffer.
- **Why:** Lapse-at-renewal labels are fully known 60 days after the snapshot, so 60 days is the minimum that prevents label overlap, and a 90-day gap would cost a training month and a test month on only 12 months of data.
- **Trade-offs / risks:** No safety buffer beyond the point where labels are fully known. (From discussion: the 90-day option would have added a month of margin.)
- **Revisit if:** Not stated.

## Data window: strict 12 months — 2026-12-01 15:03
- **Decision:** Strict 12-month data window, no warm-up history.
- **Alternatives considered:** 12 months plus a 3-month simulated warm-up (train 5 / val 2 / test 2 snapshots); strict 12 months with a shorter 28–56-day look-back.
- **Why:** It matches the brief literally.
- **Trade-offs / risks:** About 2 training snapshots remain after the 90-day look-back and two 60-day gaps.
- **Revisit if:** Not stated.

## Price rise timing — 2026-12-01 15:03
- **Decision:** The mid-period price rise lands late in the training window.
- **Alternatives considered:** In the gap before validation (training entirely pre-rise); between validation and test (stress test).
- **Why:** The model can learn the price-change effect while drift stays visible in EDA and monitoring, without degrading test.
- **Trade-offs / risks:** (From discussion: with training snapshots Apr–May, only about 1 training snapshot is post-rise, so the price effect is estimated from few rows.)
- **Revisit if:** Not stated.

## Content layer source — 2026-12-01 15:03
- **Decision:** News Category Dataset (CC BY 4.0) when present in `data/raw/news/`, synthetic catalogue fallback otherwise.
- **Alternatives considered:** Synthetic catalogue only; News Category Dataset required.
- **Why:** Keeps real headline semantics while `make all` stays reproducible without the manual download.
- **Trade-offs / risks:** (From discussion: two code paths to test, about 10 minutes.)
- **Revisit if:** Not stated.

## Content/LLM feature scope — 2026-12-01 15:03
- **Decision:** Section shares only in the model; embeddings/LLM features covered as a README note.
- **Alternatives considered:** Optional embedding comparison via a separate `make content` target, first to cut; LLM used only to map headlines to coarse topics; embeddings in the main model.
- **Why:** Per-subscriber embeddings exceed the coarse-section privacy rule, and any gain on synthetic data would only reflect what the generator planted.
- **Trade-offs / risks:** (From discussion: no empirical result for constraint 4.)
- **Revisit if:** Not stated.

## Plan mix — 2026-12-01 15:30
- **Decision:** 70% monthly / 30% annual plans.
- **Alternatives considered:** Monthly only; 50/50.
- **Why:** Realistic for a premium publisher, and gives annual renewals as a distinct, high-stakes segment.
- **Trade-offs / risks:** (From discussion: plan becomes a strong feature, so results need reporting by segment; ~500 annual renewals due per snapshot.)
- **Revisit if:** Not stated.

## Target monthly churn — 2026-12-01 15:30
- **Decision:** Target ~3% monthly churn across the base.
- **Alternatives considered:** ~4–5% (Medill SEI, S64); ~6% (high end of benchmarks).
- **Why:** Closer to top-tier publishers (S65).
- **Trade-offs / risks:** Fewer positives and wider CIs. (From discussion: about 1,100 positives across the two training snapshots.)
- **Revisit if:** Not stated.

## Signal strength — 2026-12-01 15:30
- **Decision:** Moderate signal: target model ROC-AUC ~0.70–0.78, no single input above ~0.70.
- **Alternatives considered:** Weak (ROC-AUC ~0.62–0.68); strong (~0.80–0.88).
- **Why:** Leaves room to beat the baseline without looking like planted rules.
- **Trade-offs / risks:** (From discussion: the targets are AI judgement, not sourced.)
- **Revisit if:** Not stated.

## Retention offer effect and assignment — 2026-12-01 15:30
- **Decision:** Modest constant true effect (~20% relative reduction in lapse probability), assigned mostly to at-risk subscribers via a noisy observed risk proxy. True effect saved only to the ground-truth file.
- **Alternatives considered:** Heterogeneous effect; zero true effect.
- **Why:** Gives a clear confounding demo and is simplest to build and explain.
- **Trade-offs / risks:** (From discussion: no heterogeneous effect, so the uplift story stays conceptual in the README.)
- **Revisit if:** Not stated.

## Coarse sections — 2026-12-01 15:30
- **Decision:** Map the 42 News Category labels to ~7 coarse sections; fold identity and religion categories (QUEER VOICES, BLACK VOICES, LATINO VOICES, RELIGION) into a broad Society section.
- **Alternatives considered:** Drop those categories from the catalogue; Economist-style sections.
- **Why:** Keeps the full catalogue.
- **Trade-offs / risks:** Residual proxy risk: a high Society share could partly proxy for special-category data; the README names it. (From discussion: the generator plants no link between Society share and churn.)
- **Revisit if:** Not stated.

## Engagement storage — 2026-12-01 15:30
- **Decision:** Daily totals table for features, plus an article-level reads table (subscriber, date, article_id) with headlines re-stamped to dates in the window.
- **Alternatives considered:** Daily section counts only; reads table only.
- **Why:** Keeps real content linked while features stay at coarse section level.
- **Trade-offs / risks:** (From discussion: ~2–3M rows; the reads table is finer than section level and must never feed model features directly.)
- **Revisit if:** Not stated.

## New subscribers during the window — 2026-12-01 15:30
- **Decision:** Steady monthly inflow of new subscribers, roughly replacing churners.
- **Alternatives considered:** Closed cohort; inflow with a seasonal promo peak.
- **Why:** Keeps the base near 20k with a realistic tenure mix and promo-end events inside the window.
- **Trade-offs / risks:** (From discussion: short-history rows need handling in Phase 2.)
- **Revisit if:** Not stated.

## Notice period — 2026-12-01 15:30
- **Decision:** A cancellation request switches off renewal; access continues to term end, and that rest-of-term is the notice period.
- **Alternatives considered:** Fixed 30-day notice; no explicit cancellation requests.
- **Why:** Matches how digital subscriptions work, and the request date lets Phase 2 apply the exclusion.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## Latent engagement drift — 2026-12-01 15:44
- **Decision:** Lasting drops in latent engagement are matched by equal-sized recoveries at the same rate (3% per month each, step size 1.0).
- **Alternatives considered:** Keep the downward drift (drops only, no recoveries); make drops more likely only for low-engagement or paid-social subscribers.
- **Why:** Keeps population engagement stable, so the price rise remains the only planted drift.
- **Trade-offs / risks:** (From discussion: individual subscribers still decline before lapsing; without the fix, average engagement fell by ~0.28 over the year.)
- **Revisit if:** Not stated.

## Generator checks log — 2026-12-01 16:00
- **Decision:** Auto-generated report: a `generator_checks()` function computes the generator checks (monthly churn, lapse per plan, offer rate and naive comparison, cancellation timing, no events after a lapse, no latent columns in observable tables), `make data` writes them to `docs/checks/generator_checks.md` (committed as evidence), and tests assert the key ranges.
- **Alternatives considered:** Hand-written "Calibration results" section in `docs/data_dictionary.md`; tests only, with no written record.
- **Why:** It never goes stale and gives reviewers committed evidence.
- **Trade-offs / risks:** (From discussion: about 5 extra minutes, folded into step 5.)
- **Revisit if:** Not stated.

## Section reading and lapse — 2026-12-01 17:07
- **Decision:** No planted link between section preferences and lapse; preferences are drawn independently of risk.
- **Alternatives considered:** Indirect link via engagement (heavier readers lean towards world_politics/business); small direct effect (e.g. business readers lapse slightly less).
- **Why:** Only regularity and volume should carry signal, which is honest, privacy-safe and consistent with the content/LLM README note.
- **Trade-offs / risks:** (From discussion: section-share features should show ~no lift; if they look predictive later, suspect a bug or leakage.)
- **Revisit if:** Not stated.

## Section mix — 2026-12-01 17:07
- **Decision:** Economist-like average section preferences (world_politics 35%, business 20%, science_tech 12%, society 10%, culture 10%, lifestyle 8%, sport 5%), varied per subscriber with a Dirichlet draw.
- **Alternatives considered:** Catalogue frequencies (HuffPost: 38% lifestyle, 4% business); equal mix.
- **Why:** More plausible for the brief than the HuffPost catalogue mix.
- **Trade-offs / risks:** The shares are AI judgement, not sourced, and are marked as such in the data dictionary.
- **Revisit if:** Not stated.

## Engagement signal: level vs change — 2026-12-01 17:07
- **Decision:** Lasting engagement steps 8% per month each way (supersedes the 3% rate in the 15:44 drift entry; recoveries still match drops), with risk weights level −0.3 and change −1.2. Intercepts recalibrated to −4.0 (monthly) and −2.1 (annual).
- **Alternatives considered:** Keep current settings (steps 3%, level −0.6, change −0.5); middle ground (steps 6%, level −0.4, change −1.0).
- **Why:** Gives a clearer decline before lapse and more headroom under the ~0.70 single-input AUC limit.
- **Trade-offs / risks:** (From discussion, seed 42: lapsers 6.42 → 5.53 active days before expiry; active-days AUC 0.67, trend AUC 0.60; churn 3.1%. Engagement levels spread out more over the year.)
- **Revisit if:** Not stated.

## Project environment — 2026-12-01 17:23
- **Decision:** The pipeline creates its own environment via `make setup`, and every make target, the test hook and all development work run inside it.
- **Alternatives considered:** Prefer `.venv` when present, else system `python3`; fix the hook only and rely on manual activation; install into the system Python.
- **Why:** Runs should not depend on the system Python.
- **Trade-offs / risks:** (From discussion: the hook stops with a clear message if the environment is missing.)
- **Revisit if:** Not stated.

## Environment tools — 2026-12-01 17:23
- **Decision:** Support both venv (default, `make setup`) and conda (`make setup ENV=conda`, `environment.yml` installing `requirements.txt` via pip).
- **Alternatives considered:** venv only; conda only.
- **Why:** Reviewers can use either, with one shared package list.
- **Trade-offs / risks:** Two setups to keep working. (From discussion: verified; both pass all tests and produce an identical checks report.)
- **Revisit if:** Not stated.

## Package versions — 2026-12-01 17:23
- **Decision:** Pin exact versions of direct dependencies in `requirements.txt` (tested on Python 3.14.4).
- **Alternatives considered:** Keep unpinned; minimum versions only.
- **Why:** Seeds alone don't guarantee identical results across library versions.
- **Trade-offs / risks:** (From discussion: sub-dependencies are not pinned, so installs work across operating systems.)
- **Revisit if:** Not stated.
