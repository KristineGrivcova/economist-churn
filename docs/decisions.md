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

## Grace-period subscribers excluded from snapshots — 2026-12-01 18:43
- **Decision:** Exclude. A term counts as current at snapshot t only if it began with a renewal dated before t, or it is term 1, or it started before the data window.
- **Alternatives considered:** Score the pending renewal (treat subscribers in their grace period as renewal-due for the expiry that has already passed); use the terms table as-is.
- **Why:** No dependence on the future.
- **Trade-offs / risks:** About 7% fewer rows; exclusion counts reported per snapshot. (From discussion: the terms table contains terms that exist only because of a renewal after the snapshot, ~950–1,370 rows per snapshot, and the matching lapsers don't appear at all.)
- **Revisit if:** Not stated.

## Next-renewal price from the published schedule — 2026-12-01 18:43
- **Decision:** Compute the next price from list_price, the announced +12% rise (terms from 1 May; announced 15 March, before the first snapshot) and promo end.
- **Alternatives considered:** Flags only ("promo ends at this renewal", "first renewal after the rise"); both the % change and the flags.
- **Why:** Known at t.
- **Trade-offs / risks:** Schedule constants defined once in features.py. (From discussion: the next term's price_paid exists only for renewers, so reading it from terms would leak the label.)
- **Revisit if:** Not stated.

## Short engagement history — 2026-12-01 18:43
- **Decision:** Keep raw counts and add history_days = min(90, days since start). Windows that aren't fully observed (e.g. the trend's prior window) are set to NaN.
- **Alternatives considered:** Rates per observed day; exclude rows with under 90 days of history.
- **Why:** Simple; LightGBM handles NaN, and the baseline imputes on training data.
- **Trade-offs / risks:** (From discussion: excluding them would drop first renewals, the high-risk promo-end moment; per-day rates on very few days are noisy.)
- **Revisit if:** Not stated.

## 28-day engagement trend — 2026-12-01 18:43
- **Decision:** Active days in the last 28 days minus active days in days 29–56.
- **Alternatives considered:** Last 28 days minus days 57–84 (matches the generator checks report); ratio of the last 28 days to the prior 28.
- **Why:** Simple, and needs only 56 days of history, so newer subscribers get fewer NaNs.
- **Trade-offs / risks:** (From discussion: the generator checks used days 57–84, AUC upper bound 0.60.)
- **Revisit if:** Not stated.

## What counts as a renewal — 2026-12-01 18:43
- **Decision:** Label 0 if a `renewal` event falls in [E, E+30 days], where E is the term's expiry. Also assert that this agrees with "next term row exists" in terms.
- **Alternatives considered:** Renewal event only, with no cross-check; next term row exists in terms.
- **Why:** Follows D1's advice to re-derive the label from transactions, and catches label bugs.
- **Trade-offs / risks:** A few lines of extra code.
- **Revisit if:** Not stated.

## Section features — 2026-12-01 18:43
- **Decision:** Shares of the 7 coarse sections over 90 days (NaN if no articles), plus breadth = number of sections read in 90 days.
- **Alternatives considered:** 90-day shares + count + entropy; 28 and 90-day shares + count.
- **Why:** Follows D8's "Content" row and half of its "Breadth" row; 8 columns, stable, easy to explain.
- **Trade-offs / risks:** (From discussion: no link between sections and lapse was planted, so these should show ~no lift.)
- **Revisit if:** Not stated.

## Retention offer features — 2026-12-01 18:43
- **Decision:** offers_90d and days_since_last_offer (NaN if no offer), both known at t.
- **Alternatives considered:** Ever-offered flag; count in 90 days only.
- **Why:** Captures frequency and recency; matches the 90-day look-back used elsewhere (D2/D8).
- **Trade-offs / risks:** (From discussion: D8 has no offer feature, so including offers comes from the phase brief; offers were assigned non-randomly and are confounded with risk, so they are described only as associations, per D16 and D20.)
- **Revisit if:** Not stated.

## Snapshot output layout — 2026-12-01 18:43
- **Decision:** One table holding keys, features, label and the audit columns (country, age_band). X is selected through an explicit FEATURE_COLUMNS list.
- **Alternatives considered:** Two files: snapshots.parquet (keys, term_end, plan, label, audit columns) plus features.parquet (keys + FEATURE_COLUMNS only).
- **Why:** Fewer joins.
- **Trade-offs / risks:** Easier to misuse. (From discussion: the safeguard is the FEATURE_COLUMNS list plus a test that it excludes label, audit and ground-truth columns.)
- **Revisit if:** Not stated.

## Subscribers who started on the 1st of a month — 2026-12-01 22:48
- **Decision:** Keep the (t, t+30] window and the grace-period rule unchanged, and document the gap. Monthly subscribers who started on the 1st of a month (831, about 3%) are never scored.
- **Alternatives considered:** Count a renewal dated on t as known at t (adds ~400–445 rows in 30-day months only; 31-day months still miss them); a window up to the next snapshot, (t, next 1st], plus counting a renewal on t (full coverage, but a 30–31-day horizon and CLAUDE.md reworded).
- **Why:** No code change; strictly point-in-time and matches CLAUDE.md exactly. On synthetic data it is a random ~3% of monthly subscribers (nothing is planted on start day), so there is no bias.
- **Trade-offs / risks:** Noted as a production coverage gap in the data dictionary and README. (From discussion: their expiry always lands on a snapshot date, so the due term either starts on t, with its renewal dated t rather than before t, or expires at t+31. Annual subscribers are not affected.)
- **Revisit if:** Not stated.

## Recency when there is no activity — 2026-12-01 23:19
- **Decision:** days_since_last_active is capped at 91 (window + 1) when there is no activity in the 90-day look-back.
- **Alternatives considered:** NaN; look back to the data start (days since last activity anywhere before t).
- **Why:** No activity in 90 days gets 91. Monotone: larger = longer since last read. Works for LightGBM and the logistic baseline without imputation. Same for every snapshot, since the look-back is always 90 days.
- **Trade-offs / risks:** (From discussion: with NaN the baseline must impute, and median-imputing "never active" as typical is misleading; looking back to the data start gives the feature a different range per snapshot (Apr max 90, Nov max ~300), adding drift.)
- **Revisit if:** Not stated.

## Short-history NaN scope — 2026-12-01 23:19
- **Decision:** Only the trend is NaN, when history_days < 56 (its prior window, days 29–56, is incomplete). The 7/28/90-day counts and 90-day shares stay raw, with history_days telling the model how much history it has. This clarifies the 18:43 short-history entry.
- **Alternatives considered:** Every incomplete window NaN (counts for any window longer than history_days are NaN too).
- **Why:** Counts and shares stay raw (understated for new subscribers; history_days tells the model).
- **Trade-offs / risks:** (From discussion: every-incomplete-window NaN would mean many NaNs for first renewals and more imputation in the baseline. On the July snapshot, 688 rows (5.5%) have a NaN trend.)
- **Revisit if:** Not stated.

## Device feature — 2026-12-01 23:25
- **Decision:** One feature, app_share_90d: share of active days on app over 90 days (NaN if no activity).
- **Alternatives considered:** Leave it out (device stays in the dataset and EDA only; README says why); app and web active-day counts over 28/90 days.
- **Why:** Uses the brief's engagement field. With no planted effect it should show ~no lift, a second null check alongside section shares.
- **Trade-offs / risks:** (From discussion: app and web day counts would mostly re-encode active days, the planted signal. On the July snapshot app_share AUC is 0.52.)
- **Revisit if:** Not stated.

## No-promo encoding — 2026-12-01 23:57
- **Decision:** days_since_promo_end is NaN for subscribers who never had a promo, plus a 0/1 joined_on_promo column.
- **Alternatives considered:** NaN only; a sentinel value (e.g. 9999, "ended long ago").
- **Why:** LightGBM handles NaN; the baseline's imputed value is neutralised by the flag. One extra column, honest meaning.
- **Trade-offs / risks:** (From discussion: NaN only would let the baseline's median imputation make no-promo subscribers look like promo subscribers whose promo ended about a year ago; a sentinel distorts the linear baseline and is hard to explain. 51% of snapshot rows have no promo.)
- **Revisit if:** Not stated.

## Leakage review S1: fix the grace-period test gap — 2026-12-02 09:31
- **Decision:** Fix now. The leakage test's truncation keeps a term only if it existed before t (first listed term, or started by a renewal dated before t), and the injection test adds a term that starts before t but whose renewal is dated on/after t. Re-run the "grace exclusion off" mutation to prove it is caught.
- **Alternatives considered:** Note only (rely on the 8-row toy tests in test_snapshots.py and document the gap).
- **Why:** The main leakage test should catch the one leak that is real in this data, not only the toy tests.
- **Trade-offs / risks:** About 10 minutes. (From discussion: the reviewer found that switching the grace-period exclusion off left both leakage tests passing, because the old truncation kept terms that start before t; ~870–1,000 such rows per snapshot on the real data. After the fix the mutation fails 4 leakage tests.)
- **Revisit if:** Not stated.

## Leakage review N4: single-feature AUC guard — 2026-12-02 09:31
- **Decision:** Add a test that fails if any single feature has AUC above 0.9 against the label. The other review notes (N1–N3, N5, N6) are carried to Phases 4–5 and the README.
- **Alternatives considered:** Rename days_since_promo_end (N2); fix the generator's offer proxy to use auto-renew as of offer date (N1); act on no notes now.
- **Why:** The forbidden-columns test checks names only, so a copy of the label under an innocent name would pass; this catches it by its values.
- **Trade-offs / risks:** (From discussion: current maximum single-feature AUC is 0.68; planting the label inside tenure_days makes the test fail.)
- **Revisit if:** Not stated.

## Leakage review S2: model-input guard built now — 2026-12-02 09:31
- **Decision:** Build get_xy(table) now, returning exactly FEATURE_COLUMNS and the label, with a test. The 60-day gap check, measured in days, goes into Phase 4's split task.
- **Alternatives considered:** Build get_xy and the gap check in Phase 4, together with the split and model code.
- **Why:** About 5 minutes now; Phase 4 starts with the guard in place.
- **Trade-offs / risks:** (From discussion: the single table holds label, term_number, snapshot_date, country and age_band next to the features, so drop("label") or select_dtypes would let them reach the model; country and age_band stay in the data for fairness audits but are not model inputs.)
- **Revisit if:** Not stated.

## Leakage review S2: model-side guards added to Phase 4 — 2026-12-02 09:45
- **Decision:** Add the remaining S2 items to the Phase 4 tasks: no CV inside the training set (random or GroupKFold) and no subscriber-level target encoding, with tuning and early stopping on the fixed validation snapshots only (task 4); train.py asserts list(X.columns) == FEATURE_COLUMNS before fitting (task 7); a test that each fitted model's feature names equal FEATURE_COLUMNS (task 8).
- **Alternatives considered:** Leave them as review notes only, relying on Phase 4 to remember them.
- **Why:** Makes the review response complete on paper; every SHOULD-FIX sub-point is either done or a named Phase 4 task.
- **Trade-offs / risks:** (From discussion: a plan edit only, no code or time cost now; these items concern model code that only exists from Phase 4.)
- **Revisit if:** Not stated.

## Engaged subscriber definition (D7) — 2026-12-02 14:21
- **Decision:** Engaged subscriber = active on at least 8 of the last 28 days before the snapshot.
- **Alternatives considered:** Three tiers (dormant 0–3 / occasional 4–11 / habitual 12+ days); at least 4 of 28 days (flags the least-engaged quarter); at least 12 of 28 days (a strict "habit" definition).
- **Why:** Lapse falls smoothly with active days (no knee), so the threshold is a product choice. 8 matches the ~8 days/month benchmark, splits the base 49/51, is stable month to month (46–52%), and separates lapse 2.1% vs 5.5%.
- **Trade-offs / risks:** (From discussion: the numbers come from a rough scratchpad analysis, to be rebuilt in Phase 3 on the real snapshot table; the ~8 days benchmark is a lower-quality industry source, used as a reference point, not evidence. Engaged readers lapsing less is an association, not proof that more reading keeps people.)
- **Revisit if:** (From discussion: the Phase 3 numbers on the real snapshot table differ clearly from these.)

## Phase 3 EDA scope — 2026-12-02 14:27
- **Decision:** Compact EDA: renewers vs lapsers summary table, lapse by active days, lapse by month, and the definition table with ≥4 and ≥12 as comparison rows.
- **Alternatives considered:** Minimum (only the ≥8 definition and the lapse-by-month chart); full (one chart per engagement feature).
- **Why:** It shows the alternatives weighed without taking time from the model phase.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## EDA months — 2026-12-02 14:27
- **Decision:** Phase 3 EDA uses snapshots Apr–Sep only; the test months (Oct–Nov) stay unseen.
- **Alternatives considered:** All months (Apr–Nov); training months only (Apr–May).
- **Why:** Looking at the test months before testing would mean the test set is no longer untouched.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## Confidence interval method — 2026-12-02 14:27
- **Decision:** Confidence intervals (the likely range around a number) by bootstrap: 1,000 resamples with a fixed seed, via `rate_with_ci` in `evaluate.py`.
- **Alternatives considered:** Wilson formula (a standard formula for the range around a percentage).
- **Why:** It is easy to explain, and the same helper is reused for Phase 4 evaluation.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## No further cuts — 2026-12-02 14:27
- **Decision:** No further cuts: keep the logistic baseline, model tuning and the full churn-eval evaluation. Finish properly past the 6-hour cap and disclose the overrun in the README with the time log.
- **Alternatives considered:** Drop the logistic baseline; no model tuning; lighter evaluation (one figure, segments for plan only).
- **Why:** A complete, honestly timed submission is preferred over trimming deliverables.
- **Trade-offs / risks:** (From discussion: the minimum was already ~95 min against ~83 min left, and the kept items add ~35 min, so expect roughly 45–60 min over the cap, more if phases keep running over.)
- **Revisit if:** Not stated.

## Phase 3 notebook completed against the brief — 2026-12-02 16:18
- **Decision:** Fill four gaps in the Phase 3 notebook: a written conclusion (what healthy engagement looks like, and the ≥8-day definition in words), a section-mix table, the engaged gap by plan, and a `make eda` target (kept out of `make all`).
- **Alternatives considered:** Written conclusion only (the one item the brief strictly needs).
- **Why:** The brief asks for a proposed definition and what healthy engagement looks like, and lists sections/topics as engagement data; the plan split shows the gap is not just monthly vs annual.
- **Trade-offs / risks:** (From discussion: the conclusion's numbers are typed in by hand, so they don't update if the data changes; they match the seed-42 run.)
- **Revisit if:** Not stated.
