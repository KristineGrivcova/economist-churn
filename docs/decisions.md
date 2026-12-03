# Analytical decision log

Entries are added with `/log-decision`. Newest at the bottom.

## Train/validation/test split gap — 2026-12-01
- **Decision:** Split gap: 60 days between snapshot dates (last training snapshot ≥60 days before first validation/test snapshot).
- **Alternatives considered:** 90 days: CLAUDE.md's original wording (30 days after the label window ends) applied to the lapse-at-renewal label, i.e. 60 days for the label to mature plus a 30-day buffer.
- **Why:** Lapse-at-renewal labels are fully known 60 days after the snapshot, so 60 days is the minimum that prevents label overlap, and a 90-day gap would cost a training month and a test month on only 12 months of data.
- **Trade-offs / risks:** No safety buffer beyond the point where labels are fully known. (From discussion: the 90-day option would have added a month of margin.)
- **Revisit if:** Not stated.

## Data window: strict 12 months — 2026-12-01
- **Decision:** Strict 12-month data window, no warm-up history.
- **Alternatives considered:** 12 months plus a 3-month simulated warm-up (train 5 / val 2 / test 2 snapshots); strict 12 months with a shorter 28–56-day look-back.
- **Why:** It matches the brief literally.
- **Trade-offs / risks:** About 2 training snapshots remain after the 90-day look-back and two 60-day gaps.
- **Revisit if:** Not stated.

## Price rise timing — 2026-12-01
- **Decision:** The mid-period price rise lands late in the training window.
- **Alternatives considered:** In the gap before validation (training entirely pre-rise); between validation and test (stress test).
- **Why:** The model can learn the price-change effect while drift stays visible in EDA and monitoring, without degrading test.
- **Trade-offs / risks:** (From discussion: with training snapshots Apr–May, only about 1 training snapshot is post-rise, so the price effect is estimated from few rows.)
- **Revisit if:** Not stated.

## Content layer source — 2026-12-01
- **Decision:** News Category Dataset (CC BY 4.0) when present in `data/raw/news/`, synthetic catalogue fallback otherwise.
- **Alternatives considered:** Synthetic catalogue only; News Category Dataset required.
- **Why:** Keeps real headline semantics while `make all` stays reproducible without the manual download.
- **Trade-offs / risks:** (From discussion: two code paths to test, about 10 minutes.)
- **Revisit if:** Not stated.

## Content/LLM feature scope — 2026-12-01
- **Decision:** Section shares only in the model; embeddings/LLM features covered as a README note.
- **Alternatives considered:** Optional embedding comparison via a separate `make content` target, first to cut; LLM used only to map headlines to coarse topics; embeddings in the main model.
- **Why:** Per-subscriber embeddings exceed the coarse-section privacy rule, and any gain on synthetic data would only reflect what the generator planted.
- **Trade-offs / risks:** (From discussion: no empirical result for constraint 4.)
- **Revisit if:** Not stated.

## Plan mix — 2026-12-01
- **Decision:** 70% monthly / 30% annual plans.
- **Alternatives considered:** Monthly only; 50/50.
- **Why:** Realistic for a premium publisher, and gives annual renewals as a distinct, high-stakes segment.
- **Trade-offs / risks:** (From discussion: plan becomes a strong feature, so results need reporting by segment; ~500 annual renewals due per snapshot.)
- **Revisit if:** Not stated.

## Target monthly churn — 2026-12-01
- **Decision:** Target ~3% monthly churn across the base.
- **Alternatives considered:** ~4–5% (Medill SEI, S64); ~6% (high end of benchmarks).
- **Why:** Closer to top-tier publishers (S65).
- **Trade-offs / risks:** Fewer positives and wider CIs. (From discussion: about 1,100 positives across the two training snapshots.)
- **Revisit if:** Not stated.

## Signal strength — 2026-12-01
- **Decision:** Moderate signal: target model ROC-AUC ~0.70–0.78, no single input above ~0.70.
- **Alternatives considered:** Weak (ROC-AUC ~0.62–0.68); strong (~0.80–0.88).
- **Why:** Leaves room to beat the baseline without looking like planted rules.
- **Trade-offs / risks:** (From discussion: the targets are AI judgement, not sourced.)
- **Revisit if:** Not stated.

## Retention offer effect and assignment — 2026-12-01
- **Decision:** Modest constant true effect (~20% relative reduction in lapse probability), assigned mostly to at-risk subscribers via a noisy observed risk proxy. True effect saved only to the ground-truth file.
- **Alternatives considered:** Heterogeneous effect; zero true effect.
- **Why:** Gives a clear confounding demo and is simplest to build and explain.
- **Trade-offs / risks:** (From discussion: no heterogeneous effect, so the uplift story stays conceptual in the README.)
- **Revisit if:** Not stated.

## Coarse sections — 2026-12-01
- **Decision:** Map the 42 News Category labels to ~7 coarse sections; fold identity and religion categories (QUEER VOICES, BLACK VOICES, LATINO VOICES, RELIGION) into a broad Society section.
- **Alternatives considered:** Drop those categories from the catalogue; Economist-style sections.
- **Why:** Keeps the full catalogue.
- **Trade-offs / risks:** Residual proxy risk: a high Society share could partly proxy for special-category data; the README names it. (From discussion: the generator plants no link between Society share and churn.)
- **Revisit if:** Not stated.

## Engagement storage — 2026-12-01
- **Decision:** Daily totals table for features, plus an article-level reads table (subscriber, date, article_id) with headlines re-stamped to dates in the window.
- **Alternatives considered:** Daily section counts only; reads table only.
- **Why:** Keeps real content linked while features stay at coarse section level.
- **Trade-offs / risks:** (From discussion: ~2–3M rows; the reads table is finer than section level and must never feed model features directly.)
- **Revisit if:** Not stated.

## New subscribers during the window — 2026-12-01
- **Decision:** Steady monthly inflow of new subscribers, roughly replacing churners.
- **Alternatives considered:** Closed cohort; inflow with a seasonal promo peak.
- **Why:** Keeps the base near 20k with a realistic tenure mix and promo-end events inside the window.
- **Trade-offs / risks:** (From discussion: short-history rows need handling in Phase 2.)
- **Revisit if:** Not stated.

## Notice period — 2026-12-01
- **Decision:** A cancellation request switches off renewal; access continues to term end, and that rest-of-term is the notice period.
- **Alternatives considered:** Fixed 30-day notice; no explicit cancellation requests.
- **Why:** Matches how digital subscriptions work, and the request date lets Phase 2 apply the exclusion.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## Latent engagement drift — 2026-12-01
- **Decision:** Lasting drops in latent engagement are matched by equal-sized recoveries at the same rate (3% per month each, step size 1.0).
- **Alternatives considered:** Keep the downward drift (drops only, no recoveries); make drops more likely only for low-engagement or paid-social subscribers.
- **Why:** Keeps population engagement stable, so the price rise remains the only planted drift.
- **Trade-offs / risks:** (From discussion: individual subscribers still decline before lapsing; without the fix, average engagement fell by ~0.28 over the year.)
- **Revisit if:** Not stated.

## Generator checks log — 2026-12-01
- **Decision:** Auto-generated report: a `generator_checks()` function computes the generator checks (monthly churn, lapse per plan, offer rate and naive comparison, cancellation timing, no events after a lapse, no latent columns in observable tables), `make data` writes them to `docs/checks/generator_checks.md` (committed as evidence), and tests assert the key ranges.
- **Alternatives considered:** Hand-written "Calibration results" section in `docs/data_dictionary.md`; tests only, with no written record.
- **Why:** It never goes stale and gives reviewers committed evidence.
- **Trade-offs / risks:** (From discussion: about 5 extra minutes, folded into step 5.)
- **Revisit if:** Not stated.

## Section reading and lapse — 2026-12-01
- **Decision:** No planted link between section preferences and lapse; preferences are drawn independently of risk.
- **Alternatives considered:** Indirect link via engagement (heavier readers lean towards world_politics/business); small direct effect (e.g. business readers lapse slightly less).
- **Why:** Only regularity and volume should carry signal, which is honest, privacy-safe and consistent with the content/LLM README note.
- **Trade-offs / risks:** (From discussion: section-share features should show ~no lift; if they look predictive later, suspect a bug or leakage.)
- **Revisit if:** Not stated.

## Section mix — 2026-12-01
- **Decision:** Economist-like average section preferences (world_politics 35%, business 20%, science_tech 12%, society 10%, culture 10%, lifestyle 8%, sport 5%), varied per subscriber with a Dirichlet draw.
- **Alternatives considered:** Catalogue frequencies (HuffPost: 38% lifestyle, 4% business); equal mix.
- **Why:** More plausible for the brief than the HuffPost catalogue mix.
- **Trade-offs / risks:** The shares are AI judgement, not sourced, and are marked as such in the data dictionary.
- **Revisit if:** Not stated.

## Engagement signal: level vs change — 2026-12-01
- **Decision:** Lasting engagement steps 8% per month each way (supersedes the 3% rate in the "Latent engagement drift" entry; recoveries still match drops), with risk weights level −0.3 and change −1.2. Intercepts recalibrated to −4.0 (monthly) and −2.1 (annual).
- **Alternatives considered:** Keep current settings (steps 3%, level −0.6, change −0.5); middle ground (steps 6%, level −0.4, change −1.0).
- **Why:** Gives a clearer decline before lapse and more headroom under the ~0.70 single-input AUC limit.
- **Trade-offs / risks:** (From discussion, seed 42: lapsers 6.42 → 5.53 active days before expiry; active-days AUC 0.67, trend AUC 0.60; churn 3.1%. Engagement levels spread out more over the year.)
- **Revisit if:** Not stated.

## Project environment — 2026-12-01
- **Decision:** The pipeline creates its own environment via `make setup`, and every make target, the test hook and all development work run inside it.
- **Alternatives considered:** Prefer `.venv` when present, else system `python3`; fix the hook only and rely on manual activation; install into the system Python.
- **Why:** Runs should not depend on the system Python.
- **Trade-offs / risks:** (From discussion: the hook stops with a clear message if the environment is missing.)
- **Revisit if:** Not stated.

## Environment tools — 2026-12-01
- **Decision:** Support both venv (default, `make setup`) and conda (`make setup ENV=conda`, `environment.yml` installing `requirements.txt` via pip).
- **Alternatives considered:** venv only; conda only.
- **Why:** Reviewers can use either, with one shared package list.
- **Trade-offs / risks:** Two setups to keep working. (From discussion: verified; both pass all tests and produce an identical checks report.)
- **Revisit if:** Not stated.

## Package versions — 2026-12-01
- **Decision:** Pin exact versions of direct dependencies in `requirements.txt` (tested on Python 3.14.4).
- **Alternatives considered:** Keep unpinned; minimum versions only.
- **Why:** Seeds alone don't guarantee identical results across library versions.
- **Trade-offs / risks:** (From discussion: sub-dependencies are not pinned, so installs work across operating systems.)
- **Revisit if:** Not stated.

## Grace-period subscribers excluded from snapshots — 2026-12-01
- **Decision:** Exclude. A term counts as current at snapshot t only if it began with a renewal dated before t, or it is term 1, or it started before the data window.
- **Alternatives considered:** Score the pending renewal (treat subscribers in their grace period as renewal-due for the expiry that has already passed); use the terms table as-is.
- **Why:** No dependence on the future.
- **Trade-offs / risks:** About 7% fewer rows; exclusion counts reported per snapshot. (From discussion: the terms table contains terms that exist only because of a renewal after the snapshot, ~950–1,370 rows per snapshot, and the matching lapsers don't appear at all.)
- **Revisit if:** Not stated.

## Next-renewal price from the published schedule — 2026-12-01
- **Decision:** Compute the next price from list_price, the announced +12% rise (terms from 1 May; announced 15 March, before the first snapshot) and promo end.
- **Alternatives considered:** Flags only ("promo ends at this renewal", "first renewal after the rise"); both the % change and the flags.
- **Why:** Known at t.
- **Trade-offs / risks:** Schedule constants defined once in features.py. (From discussion: the next term's price_paid exists only for renewers, so reading it from terms would leak the label.)
- **Revisit if:** Not stated.

## Short engagement history — 2026-12-01
- **Decision:** Keep raw counts and add history_days = min(90, days since start). Windows that aren't fully observed (e.g. the trend's prior window) are set to NaN.
- **Alternatives considered:** Rates per observed day; exclude rows with under 90 days of history.
- **Why:** Simple; LightGBM handles NaN, and the baseline imputes on training data.
- **Trade-offs / risks:** (From discussion: excluding them would drop first renewals, the high-risk promo-end moment; per-day rates on very few days are noisy.)
- **Revisit if:** Not stated.

## 28-day engagement trend — 2026-12-01
- **Decision:** Active days in the last 28 days minus active days in days 29–56.
- **Alternatives considered:** Last 28 days minus days 57–84 (matches the generator checks report); ratio of the last 28 days to the prior 28.
- **Why:** Simple, and needs only 56 days of history, so newer subscribers get fewer NaNs.
- **Trade-offs / risks:** (From discussion: the generator checks used days 57–84, AUC upper bound 0.60.)
- **Revisit if:** Not stated.

## What counts as a renewal — 2026-12-01
- **Decision:** Label 0 if a `renewal` event falls in [E, E+30 days], where E is the term's expiry. Also assert that this agrees with "next term row exists" in terms.
- **Alternatives considered:** Renewal event only, with no cross-check; next term row exists in terms.
- **Why:** Follows D1's advice to re-derive the label from transactions, and catches label bugs.
- **Trade-offs / risks:** A few lines of extra code.
- **Revisit if:** Not stated.

## Section features — 2026-12-01
- **Decision:** Shares of the 7 coarse sections over 90 days (NaN if no articles), plus breadth = number of sections read in 90 days.
- **Alternatives considered:** 90-day shares + count + entropy; 28 and 90-day shares + count.
- **Why:** Follows D8's "Content" row and half of its "Breadth" row; 8 columns, stable, easy to explain.
- **Trade-offs / risks:** (From discussion: no link between sections and lapse was planted, so these should show ~no lift.)
- **Revisit if:** Not stated.

## Retention offer features — 2026-12-01
- **Decision:** offers_90d and days_since_last_offer (NaN if no offer), both known at t.
- **Alternatives considered:** Ever-offered flag; count in 90 days only.
- **Why:** Captures frequency and recency; matches the 90-day look-back used elsewhere (D2/D8).
- **Trade-offs / risks:** (From discussion: D8 has no offer feature, so including offers comes from the phase brief; offers were assigned non-randomly and are confounded with risk, so they are described only as associations, per D16 and D20.)
- **Revisit if:** Not stated.

## Snapshot output layout — 2026-12-01
- **Decision:** One table holding keys, features, label and the audit columns (country, age_band). X is selected through an explicit FEATURE_COLUMNS list.
- **Alternatives considered:** Two files: snapshots.parquet (keys, term_end, plan, label, audit columns) plus features.parquet (keys + FEATURE_COLUMNS only).
- **Why:** Fewer joins.
- **Trade-offs / risks:** Easier to misuse. (From discussion: the safeguard is the FEATURE_COLUMNS list plus a test that it excludes label, audit and ground-truth columns.)
- **Revisit if:** Not stated.

## Subscribers who started on the 1st of a month — 2026-12-01
- **Decision:** Keep the (t, t+30] window and the grace-period rule unchanged, and document the gap. Monthly subscribers who started on the 1st of a month (831, about 3%) are never scored.
- **Alternatives considered:** Count a renewal dated on t as known at t (adds ~400–445 rows in 30-day months only; 31-day months still miss them); a window up to the next snapshot, (t, next 1st], plus counting a renewal on t (full coverage, but a 30–31-day horizon and CLAUDE.md reworded).
- **Why:** No code change; strictly point-in-time and matches CLAUDE.md exactly. On synthetic data it is a random ~3% of monthly subscribers (nothing is planted on start day), so there is no bias.
- **Trade-offs / risks:** Noted as a production coverage gap in the data dictionary and README. (From discussion: their expiry always lands on a snapshot date, so the due term either starts on t, with its renewal dated t rather than before t, or expires at t+31. Annual subscribers are not affected.)
- **Revisit if:** Not stated.

## Recency when there is no activity — 2026-12-01
- **Decision:** days_since_last_active is capped at 91 (window + 1) when there is no activity in the 90-day look-back.
- **Alternatives considered:** NaN; look back to the data start (days since last activity anywhere before t).
- **Why:** No activity in 90 days gets 91. Monotone: larger = longer since last read. Works for LightGBM and the logistic baseline without imputation. Same for every snapshot, since the look-back is always 90 days.
- **Trade-offs / risks:** (From discussion: with NaN the baseline must impute, and median-imputing "never active" as typical is misleading; looking back to the data start gives the feature a different range per snapshot (Apr max 90, Nov max ~300), adding drift.)
- **Revisit if:** Not stated.

## Short-history NaN scope — 2026-12-01
- **Decision:** Only the trend is NaN, when history_days < 56 (its prior window, days 29–56, is incomplete). The 7/28/90-day counts and 90-day shares stay raw, with history_days telling the model how much history it has. This clarifies the "Short engagement history" entry.
- **Alternatives considered:** Every incomplete window NaN (counts for any window longer than history_days are NaN too).
- **Why:** Counts and shares stay raw (understated for new subscribers; history_days tells the model).
- **Trade-offs / risks:** (From discussion: every-incomplete-window NaN would mean many NaNs for first renewals and more imputation in the baseline. On the July snapshot, 688 rows (5.5%) have a NaN trend.)
- **Revisit if:** Not stated.

## Device feature — 2026-12-01
- **Decision:** One feature, app_share_90d: share of active days on app over 90 days (NaN if no activity).
- **Alternatives considered:** Leave it out (device stays in the dataset and EDA only; README says why); app and web active-day counts over 28/90 days.
- **Why:** Uses the brief's engagement field. With no planted effect it should show ~no lift, a second null check alongside section shares.
- **Trade-offs / risks:** (From discussion: app and web day counts would mostly re-encode active days, the planted signal. On the July snapshot app_share AUC is 0.52.)
- **Revisit if:** Not stated.

## No-promo encoding — 2026-12-01
- **Decision:** days_since_promo_end is NaN for subscribers who never had a promo, plus a 0/1 joined_on_promo column.
- **Alternatives considered:** NaN only; a sentinel value (e.g. 9999, "ended long ago").
- **Why:** LightGBM handles NaN; the baseline's imputed value is neutralised by the flag. One extra column, honest meaning.
- **Trade-offs / risks:** (From discussion: NaN only would let the baseline's median imputation make no-promo subscribers look like promo subscribers whose promo ended about a year ago; a sentinel distorts the linear baseline and is hard to explain. 51% of snapshot rows have no promo.)
- **Revisit if:** Not stated.

## Leakage review S1: fix the grace-period test gap — 2026-12-02
- **Decision:** Fix now. The leakage test's truncation keeps a term only if it existed before t (first listed term, or started by a renewal dated before t), and the injection test adds a term that starts before t but whose renewal is dated on/after t. Re-run the "grace exclusion off" mutation to prove it is caught.
- **Alternatives considered:** Note only (rely on the 8-row toy tests in test_snapshots.py and document the gap).
- **Why:** The main leakage test should catch the one leak that is real in this data, not only the toy tests.
- **Trade-offs / risks:** About 10 minutes. (From discussion: the reviewer found that switching the grace-period exclusion off left both leakage tests passing, because the old truncation kept terms that start before t; ~870–1,000 such rows per snapshot on the real data. After the fix the mutation fails 4 leakage tests.)
- **Revisit if:** Not stated.

## Leakage review N4: single-feature AUC guard — 2026-12-02
- **Decision:** Add a test that fails if any single feature has AUC above 0.9 against the label. The other review notes (N1–N3, N5, N6) are carried to Phases 4–5 and the README.
- **Alternatives considered:** Rename days_since_promo_end (N2); fix the generator's offer proxy to use auto-renew as of offer date (N1); act on no notes now.
- **Why:** The forbidden-columns test checks names only, so a copy of the label under an innocent name would pass; this catches it by its values.
- **Trade-offs / risks:** (From discussion: current maximum single-feature AUC is 0.68; planting the label inside tenure_days makes the test fail.)
- **Revisit if:** Not stated.

## Leakage review S2: model-input guard built now — 2026-12-02
- **Decision:** Build get_xy(table) now, returning exactly FEATURE_COLUMNS and the label, with a test. The 60-day gap check, measured in days, goes into Phase 4's split task.
- **Alternatives considered:** Build get_xy and the gap check in Phase 4, together with the split and model code.
- **Why:** About 5 minutes now; Phase 4 starts with the guard in place.
- **Trade-offs / risks:** (From discussion: the single table holds label, term_number, snapshot_date, country and age_band next to the features, so drop("label") or select_dtypes would let them reach the model; country and age_band stay in the data for fairness audits but are not model inputs.)
- **Revisit if:** Not stated.

## Leakage review S2: model-side guards added to Phase 4 — 2026-12-02
- **Decision:** Add the remaining S2 items to the Phase 4 tasks: no CV inside the training set (random or GroupKFold) and no subscriber-level target encoding, with tuning and early stopping on the fixed validation snapshots only (task 4); train.py asserts list(X.columns) == FEATURE_COLUMNS before fitting (task 7); a test that each fitted model's feature names equal FEATURE_COLUMNS (task 8).
- **Alternatives considered:** Leave them as review notes only, relying on Phase 4 to remember them.
- **Why:** Makes the review response complete on paper; every SHOULD-FIX sub-point is either done or a named Phase 4 task.
- **Trade-offs / risks:** (From discussion: a plan edit only, no code or time cost now; these items concern model code that only exists from Phase 4.)
- **Revisit if:** Not stated.

## Engaged subscriber definition (D7) — 2026-12-02
- **Decision:** Engaged subscriber = active on at least 8 of the last 28 days before the snapshot.
- **Alternatives considered:** Three tiers (dormant 0–3 / occasional 4–11 / habitual 12+ days); at least 4 of 28 days (flags the least-engaged quarter); at least 12 of 28 days (a strict "habit" definition).
- **Why:** Lapse falls smoothly with active days (no knee), so the threshold is a product choice. 8 matches the ~8 days/month benchmark, splits the base 49/51, is stable month to month (46–52%), and separates lapse 2.1% vs 5.5%.
- **Trade-offs / risks:** (From discussion: the numbers come from a rough scratchpad analysis, to be rebuilt in Phase 3 on the real snapshot table; the ~8 days benchmark is a lower-quality industry source, used as a reference point, not evidence. Engaged readers lapsing less is an association, not proof that more reading keeps people.)
- **Revisit if:** (From discussion: the Phase 3 numbers on the real snapshot table differ clearly from these.)

## Phase 3 EDA scope — 2026-12-02
- **Decision:** Compact EDA: renewers vs lapsers summary table, lapse by active days, lapse by month, and the definition table with ≥4 and ≥12 as comparison rows.
- **Alternatives considered:** Minimum (only the ≥8 definition and the lapse-by-month chart); full (one chart per engagement feature).
- **Why:** It shows the alternatives weighed without taking time from the model phase.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## EDA months — 2026-12-02
- **Decision:** Phase 3 EDA uses snapshots Apr–Sep only; the test months (Oct–Nov) stay unseen.
- **Alternatives considered:** All months (Apr–Nov); training months only (Apr–May).
- **Why:** Looking at the test months before testing would mean the test set is no longer untouched.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## Confidence interval method — 2026-12-02
- **Decision:** Confidence intervals (the likely range around a number) by bootstrap: 1,000 resamples with a fixed seed, via `rate_with_ci` in `evaluate.py`.
- **Alternatives considered:** Wilson formula (a standard formula for the range around a percentage).
- **Why:** It is easy to explain, and the same helper is reused for Phase 4 evaluation.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## No further cuts — 2026-12-02
- **Decision:** No further cuts: keep the logistic baseline, model tuning and the full churn-eval evaluation. Finish properly past the 6-hour cap and disclose the overrun in the README with the time log.
- **Alternatives considered:** Drop the logistic baseline; no model tuning; lighter evaluation (one figure, segments for plan only).
- **Why:** A complete, honestly timed submission is preferred over trimming deliverables.
- **Trade-offs / risks:** (From discussion: the minimum was already ~95 min against ~83 min left, and the kept items add ~35 min, so expect roughly 45–60 min over the cap, more if phases keep running over.)
- **Revisit if:** Not stated.

## Phase 3 notebook completed against the brief — 2026-12-02
- **Decision:** Fill four gaps in the Phase 3 notebook: a written conclusion (what healthy engagement looks like, and the ≥8-day definition in words), a section-mix table, the engaged gap by plan, and a `make eda` target (kept out of `make all`).
- **Alternatives considered:** Written conclusion only (the one item the brief strictly needs).
- **Why:** The brief asks for a proposed definition and what healthy engagement looks like, and lists sections/topics as engagement data; the plan split shows the gap is not just monthly vs annual.
- **Trade-offs / risks:** (From discussion: the conclusion's numbers are typed in by hand, so they don't update if the data changes; they match the seed-42 run.)
- **Revisit if:** Not stated.

## Phase 4 split — 2026-12-02
- **Decision:** Train on Apr–Jun snapshots (38,458 rows, 1,596 lapses), validate on Aug (12,515 rows, 455 lapses), test on Oct–Nov. Gaps Jun 1 → Aug 1 and Aug 1 → Oct 1 are 61 days each, checked in days by `check_gaps`. The tested model is used as trained (no refit before test); a final refit on train + validation and regular retraining are described for production.
- **Alternatives considered:** Apr–May | Jul–Aug | Oct–Nov (the AI's recommendation: 25,841 training rows, 893 validation lapses); Apr–Jun | Sep | Nov (one-month validation and one-month test); Apr–May | Jul | Sep–Nov (September already seen in Phase 3); refit on Apr–Aug before testing.
- **Why:** Train 38,458 rows (1,596 lapses), a month fresher; test still untouched.
- **Trade-offs / risks:** Validation is one month (455 lapses), thin for isotonic calibration and for picking settings, so both are noisier. (From discussion: the tested model's newest training snapshot is 4–5 months older than the test months, so the test result is a cautious estimate; on scoring day t a production model can only train on snapshots at least 60 days old, and would be retrained regularly. See the AI log entry "The model would be months out of date when tested, and would need retraining" and the illustrations in docs/illustrations/.)
- **Revisit if:** Not stated.

## Confidence intervals for Phase 4 — 2026-12-02
- **Decision:** Likely ranges (95% confidence intervals) on test results resample whole subscribers with all their rows, 1,000 times with a fixed seed; the paired model comparison uses the same draws. `bootstrap_ci` gets a group option.
- **Alternatives considered:** Resample rows, as in Phase 3.
- **Why:** Honest about repeats; a small extension of bootstrap_ci (a group option). Same method used for the paired model comparison.
- **Trade-offs / risks:** (From discussion: monthly subscribers appear in both test months, so resampling rows would make the ranges too narrow; research D15 recommends resampling subscribers. Phase 3's row-based ranges are left as they were.)
- **Revisit if:** Not stated.

## Calibration method — 2026-12-02
- **Decision:** Fit both Platt scaling and isotonic regression on validation and keep the one with the better Brier score (average squared error of the probabilities). The comparison uses 5-fold cross-fitting by subscriber within August (fit on 4/5 of subscribers, score on the other 1/5); the winner is then refitted on all of August.
- **Alternatives considered:** Isotonic regression (my first choice, when validation had ~890 lapses); switch to Platt (the AI's recommendation after the split changed); no recalibration.
- **Why:** Fit both and keep the one with the better validation Brier score.
- **Trade-offs / risks:** (From discussion: training has a higher lapse rate (4.2%, inflated by May) than later months, so the model will likely over-predict; with 455 validation lapses isotonic can follow noise. Comparing on the same rows used for fitting would almost always favour isotonic, so the AI suggested the cross-fitting step. Each subscriber appears once in August, so nothing crosses between months, and test stays untouched.)
- **Revisit if:** Not stated.

## Capacity k — 2026-12-02
- **Decision:** Headline results at the top 5% by risk (about 620 people per month), with 1%, 10% and 20% also shown. k is fixed before test is scored.
- **Alternatives considered:** 10% headline; choose k on validation (e.g. by an assumed cost and save rate).
- **Why:** D12's suggested default; the other values are shown so the team can see the trade-off. k is fixed before test is scored.
- **Trade-offs / risks:** (From discussion: a profit-based k would rest on a save rate that only an experiment can measure.)
- **Revisit if:** Not stated.

## Simple-rule baseline — 2026-12-02
- **Decision:** Rank by days since last read (longer = riskier), ties broken by fewer active days in the last 28.
- **Alternatives considered:** Auto-renew off first, then days since last read; no rule (logistic regression as the only baseline).
- **Why:** One number, easy to explain, behaviour only.
- **Trade-offs / risks:** (From discussion: the brief only says "compared against a simple baseline"; this is the D9 heuristic, what a product team could do today without a model. The logistic regression stays as a second, "simple ML" baseline.)
- **Revisit if:** Not stated.

## Logistic regression baseline — 2026-12-02
- **Decision:** 8 fixed inputs (active days in 28, days since last read, 28-day trend, newsletter opens in 28, auto-renew, plan, next price change, tenure); skewed counts log-transformed; L2 penalty strength chosen on validation; imputer, scaler and encoder fitted on training rows only.
- **Alternatives considered:** Lasso (L1) choosing inputs from all 34; 8 inputs with no tuning; engagement-only inputs; all 34 inputs.
- **Why:** Stable and explainable.
- **Trade-offs / risks:** (From discussion: I asked whether the inputs could be tuned; the options were which inputs (lasso), how strongly (L2 penalty) and in what shape (log transforms). A lasso-chosen list could be unstable with 455 validation lapses. Tuning on validation makes validation scores slightly flattering; test stays clean.)
- **Revisit if:** Not stated.

## LightGBM tuning — 2026-12-02
- **Decision:** 12 fixed settings: tree size 7/15/31 leaves × minimum rows per leaf 50/200 × 2 learning rates; early stopping on validation PR-AUC; no imbalance flags; fixed seed.
- **Alternatives considered:** Defaults with early stopping only; random search with 30 tries.
- **Why:** Small, quick, easy to report.
- **Trade-offs / risks:** (From discussion: D10 suggests a small fixed search of 10–20 settings; with 455 validation lapses a wider search mostly picks up luck.)
- **Revisit if:** Not stated.

## Calibrated version for test — 2026-12-02
- **Decision:** Platt-calibrated probabilities are the final version of the logistic and LightGBM models for test; the uncalibrated versions stay in the outputs for comparison.
- **Alternatives considered:** No recalibration.
- **Why:** As decided. Risk numbers then match reality on average, which matters if the team uses them for costs ("20% risk" should mean 20%). Ranking and top-5% list are identical to uncalibrated.
- **Trade-offs / risks:** (From discussion: Platt beat isotonic on cross-fitted Brier for both models, but neither beat leaving the probabilities alone (0.03219 vs 0.03214 logistic, 0.03206 vs 0.03203 LightGBM); Platt's real effect is correcting the average level, 4.1% / 3.8% → 3.6%, because training includes May's higher lapse rate. It must not be described as "improved calibration".)
- **Revisit if:** Not stated.

## Statistics review before test — 2026-12-02
- **Decision:** Run the stats-reviewer on the split, models, calibration, evaluation and validation results before test is scored, instead of after as planned.
- **Alternatives considered:** Score test now, review after.
- **Why:** If it finds a flaw, we fix it without having seen test.
- **Trade-offs / risks:** Costs ~20–30 min before results. (From discussion: test can be scored only once; a flaw found afterwards could only be reported, not fixed. Report: docs/reviews/stats_review_20261202_2225.md, verdict CONCERNS, no blockers.)
- **Revisit if:** Not stated.

## Recommended-model rule — 2026-12-02
- **Decision:** Written down before test: recommend LightGBM only if its paired test advantage over logistic regression on PR-AUC has a 95% range that excludes zero; otherwise recommend logistic regression (simpler, explainable).
- **Alternatives considered:** Logistic fixed now from validation (test only confirms); LightGBM fixed now as primary.
- **Why:** Test decides, but by a pre-set rule, as D9 intends.
- **Trade-offs / risks:** (From discussion: stats review S1; without a pre-set rule, picking the best-looking test result would be model selection on test. On validation the two are tied: LightGBM − logistic PR-AUC +0.006 [−0.006, +0.018].)
- **Revisit if:** Not stated.

## Pre-test evaluation extras — 2026-12-02
- **Decision:** Before test is scored, add: segment fairness measured on the overall top-5% contact list (share flagged, recall among the segment's lapsers, counts; segments with fewer than 30 lapses flagged); Oct and Nov reported separately; the validation top-5% cutoffs and a checksum of the validation predictions frozen now and checked after scoring test; calibration within the top 5%.
- **Alternatives considered:** Any subset of these, or none.
- **Why:** Each makes the one-shot test result more useful or more trustworthy.
- **Trade-offs / risks:** About 35 min. (From discussion: stats review S4, S5, S6, N4. Within-segment precision ranked each segment against itself, while the team contacts the overall top 5%; the model's newest training snapshot is June, so decay between Oct and Nov should be a planned result.)
- **Revisit if:** Not stated.

## Second rule baseline (plan-aware) — 2026-12-02
- **Decision:** Add a second no-model baseline: annual subscribers first, then auto-renew off, then days since last read. Models are compared against both rules.
- **Alternatives considered:** Mention a plan-aware rule in the README only.
- **Why:** Test table shows both rules, so it's clear how much the models add beyond what a team could do with plan and auto-renew alone.
- **Trade-offs / risks:** The rule was designed after seeing validation (but only uses facts from the EDA). (From discussion: stats review S2; annual subscribers lapse at 23% vs 3% monthly and make up 60% of the models' top 5%; on validation this rule reaches 21.4% top-5% precision vs 22.4% LightGBM and 23.5% logistic.)
- **Revisit if:** Not stated.

## Ranking vs calibrated scores in reporting — 2026-12-02
- **Decision:** Ranking metrics (PR-AUC, top-k, paired comparisons, segments) use the raw model scores; calibrated scores are used only for Brier, reliability curves and average predicted vs actual. One row per model.
- **Alternatives considered:** Keep both versions everywhere and explain the differences.
- **Why:** One row per model; consistent across validation and test.
- **Trade-offs / risks:** (From discussion: stats review S3; Platt never changes the ranking, so the small validation differences between calibrated and uncalibrated ranking numbers were an artefact of stitching five fold calibrators. Fits the brief's "metrics that fit the decision" and clear communication.)
- **Revisit if:** Not stated.

## Recommended model: logistic regression — 2026-12-02
- **Decision:** The logistic regression is the recommended model, as the outcome of the recommended-model rule fixed before test.
- **Alternatives considered:** LightGBM (recommended only if its PR-AUC advantage over logistic excluded zero on test).
- **Why:** The pre-set rule: on test, LightGBM − logistic PR-AUC was −0.004 [−0.011, +0.004], which includes zero, so the simpler, explainable model is recommended.
- **Trade-offs / risks:** (From discussion: test, Oct–Nov, 24,871 rows, lapse rate 3.7%: logistic PR-AUC 0.195 [0.170–0.223], top-5% precision 23.0% [20.5–25.3%], lift 6.2×; LightGBM 0.191, 22.7%. Both beat the recency rule and the plan rule on PR-AUC, but not the plan rule on top-5% precision (+0.9 / +0.6 pts, ranges include zero), so most of the top-5% list comes from plan and auto-renew. The model recovers the generator's planted signal (ROC-AUC 0.78); these are not findings about real readers.)
- **Revisit if:** Not stated.

## How test is scored in the pipeline — 2026-12-02
- **Decision:** `make train` runs in two passes: a validation run freezes the top-5% cutoffs and a content fingerprint of the validation predictions; the `--score-test` run must reproduce that fingerprint before it writes test predictions. The Makefile now defaults to scoring and evaluating test. Test figures go to `docs/figures/`; validation figures go to `artifacts/figures/` (not committed). The frozen file is committed as `docs/checks/frozen_validation.json`.
- **Alternatives considered:** One pass with test scored directly; keeping test behind a manual Makefile switch.
- **Why:** The AI chose this while implementing "score test once" and the pre-test extras, so that `make all` works from a fresh clone and any rerun proves it tests the reviewed model.
- **Trade-offs / risks:** (From discussion: chosen by the AI during implementation, not asked beforehand. Training runs twice, so `make all` takes about 3 minutes. Reruns reproduce the same test numbers exactly; they are not a second look at test.)
- **Revisit if:** Not stated.

## Small Phase 4 implementation choices — 2026-12-02
- **Decision:**
  - LightGBM learning rates are 0.05 and 0.1.
  - The logistic regression log-transforms only days since last read, newsletter opens and tenure. Active days (bounded 0–28), the trend (can be negative), the price change (few values) and auto-renew (0/1) are used as they are.
  - `choose_k_on_validation` was replaced by a frozen validation top-5% cutoff, used on test as a drift check, because k is fixed at 5%.
- **Alternatives considered:** Not stated.
- **Why:** The AI made these while implementing the agreed decisions ("2 learning rates", "log-transform skewed counts", "k fixed before test").
- **Trade-offs / risks:** (From discussion: made by the AI without asking, logged so they are on record. The k change was reported at the time and not objected to.)
- **Revisit if:** Not stated.

## No colour validator for figures — 2026-12-02
- **Decision:** No colour-validator tooling is installed. Figures stay single-colour (one blue series plus grey reference lines, matching the Phase 3 figures), with a plain-Python contrast check: blue 4.1:1, grey 5.7:1 on white.
- **Alternatives considered:** Node.js inside `.venv` as dev extras; Homebrew system-wide; a Python colour library in a dev-only extra.
- **Why:** Not sure it is needed; use what is easy for figures.
- **Trade-offs / risks:** (From discussion: the dataviz validator needs Node.js, which is not installed. With one colour per chart there are no colour pairs to test, only contrast. A multi-colour chart would need the palette's pre-checked first three slots.)
- **Revisit if:** Not stated.

## Phase 5 scope — 2026-12-02
- **Decision:** Build logistic drivers, risk charts, 3 example subscribers, the offer (confounding) demo and permutation importance. LightGBM SHAP becomes a README note.
- **Alternatives considered:** Full phase including LightGBM SHAP and a two-model agreement check (~80 min); the plan's fallback, logistic drivers + offer demo only (~40 min).
- **Why:** Covers the brief within about 55 minutes; permutation importance gives an independent check on the logistic weights.
- **Trade-offs / risks:** No check that LightGBM and logistic agree on the drivers. (From discussion: 337 of 360 minutes were used through Phase 3 and Phase 4 is not yet logged, so the 6-hour cap is likely already passed.)
- **Revisit if:** Not stated.

## Rows used for explanations — 2026-12-02
- **Decision:** Permutation importance, risk charts and example subscribers use the validation rows (August).
- **Alternatives considered:** Test rows (Oct–Nov); permutation importance on validation and the rest on test.
- **Why:** Matches D16 and keeps test for the one-time performance result only.
- **Trade-offs / risks:** Only 455 lapses, so permutation results are noisier; shuffles are repeated with a fixed seed to steady them.
- **Revisit if:** Not stated.

## LightGBM SHAP method (if added) — 2026-12-02
- **Decision:** If LightGBM SHAP is added, use the model-agnostic interventional explainer with 200 training rows as background.
- **Alternatives considered:** Path-dependent TreeSHAP; dropping LightGBM SHAP.
- **Why:** Keeps D16's interventional choice.
- **Trade-offs / risks:** Results are an estimate from a sample, about 1.5 minutes for ~1,000 rows. (From discussion: interventional TreeSHAP stops with an error because LightGBM splits on the text columns plan and channel. A test of the model-agnostic version on 500 August rows added up exactly to the model output in 43 seconds. Its top drivers were articles_28d and auto-renew, with plan 6th; this goes in the README note. Not built now, per the Phase 5 scope.)
- **Revisit if:** Not stated.

## Offer demo rows — 2026-12-02
- **Decision:** The confounding demo uses the test rows (Oct–Nov, 24,871 rows, 2,117 offered).
- **Alternatives considered:** All snapshots Apr–Nov (8,418 offered).
- **Why:** The model never learned from these rows, so the risk scores are fair.
- **Trade-offs / risks:** Only about 2,100 offered people, so the numbers are rough. (From discussion: raw lapse rate 6.7% offered vs 3.4% not offered on test.)
- **Revisit if:** Not stated.

## Combining the risk groups in the offer demo — 2026-12-02
- **Decision:** Sort people into 10 equal groups by the logistic risk score, compare offered vs not offered inside each group, and average the 10 results weighted by number of offers.
- **Alternatives considered:** Weight each group by number of people.
- **Why:** Answers "did the offer help the people who got it?", the same question the planted −20% answers.
- **Trade-offs / risks:** Higher-risk groups count more, because they got most offers. (From discussion: the adjusted estimate should still be biased, because offers were targeted on auto-renew status at expiry, which the score cannot see.)
- **Revisit if:** Not stated.

## Driver risk charts — 2026-12-02
- **Decision:** For each of the top 5 logistic drivers, one chart with two lines: the model's predicted risk and the actual lapse rate.
- **Alternatives considered:** Actual lapse rate only.
- **Why:** Shows what the model learned and whether the data agrees.
- **Trade-offs / risks:** A bit busier to read. The "actual" line alone would mix in other differences (e.g. annual subscribers also differ in tenure and price).
- **Revisit if:** Not stated.

## Example subscribers — 2026-12-02
- **Decision:** Pick the 3 examples by risk rank on validation: top 1%, the middle, near the bottom 5%.
- **Alternatives considered:** A random pick in each band with a fixed seed.
- **Why:** Anyone can reproduce it, and nobody chose them by hand.
- **Trade-offs / risks:** Not stated.
- **Revisit if:** Not stated.

## make explain joins make all — 2026-12-02
- **Decision:** `make explain` re-runs notebooks/02_drivers.ipynb, saves its charts to docs/figures/, and is part of `make all`.
- **Alternatives considered:** Keep it separate like `make eda`; add both notebooks to `make all`.
- **Why:** One command rebuilds everything, including the driver charts and the offer demo.
- **Trade-offs / risks:** `make all` takes about 1 minute longer and needs Jupyter to work. The EDA notebook stays separate.
- **Revisit if:** Not stated.

## Phase 5 scope reversed: nothing cut — 2026-12-02
- **Decision:** Build the full Phase 5, including LightGBM SHAP and the comparison of logistic vs LightGBM drivers, with no fallback cuts. Reverses the "Phase 5 scope" entry of 2026-12-02.
- **Alternatives considered:** Keep the "Phase 5 scope" entry (LightGBM SHAP as a README note, ~55 min); the plan's fallback (logistic drivers + offer demo only, ~40 min).
- **Why:** I want as complete a view of the evaluation as possible.
- **Trade-offs / risks:** Adds about 25 minutes (~1 h 20 min for the phase). (From discussion: 337 of 360 minutes were used through Phase 3 and Phase 4 is not yet logged, so this goes further past the 6-hour cap. SHAP uses the method already chosen: model-agnostic interventional, 200 training rows as background.)
- **Revisit if:** Not stated.

## Logistic reasons measured against the average subscriber
- **Decision:** Each subscriber's reasons are measured against the average training subscriber: push = weight × (this person's value − the training average). A "was missing" flag is added to its own input.
- **Alternatives considered:** Plain weight × value, as first planned.
- **Why:** With plain weight × value, every monthly subscriber (97% of rows) gets "plan: −1.72" as their biggest reason, which says nothing about them in particular, and annual subscribers never get plan as a reason.
- **Trade-offs / risks:** (From discussion: plan is a 0/1 switch, not rescaled like the other inputs, so plain weight × value treats it differently from every other input. Measured against the average, an annual subscriber gets +1.73 from plan and a monthly one −0.06. This equals SHAP for a straight-line model, so logistic reasons and LightGBM SHAP are in the same units.)
- **Revisit if:** Not stated.

## Logistic drivers ranked by average push
- **Decision:** The global chart shows the weight and the average push (the average size of an input's push on a subscriber's risk score, on August rows) side by side. The ranking and the top 5 for the risk charts come from the average push.
- **Alternatives considered:** Rank by weight only (plan first, −1.79); rank by average push only.
- **Why:** The average push is the same measure as LightGBM's mean |SHAP|, so the comparison is like for like, and plan's large weight stays visible.
- **Trade-offs / risks:** (From discussion: by average push the order is active days 0.46, auto-renew 0.27, plan 0.13, newsletter 0.12, 28-day trend 0.09. Plan has the largest effect per person but applies to few renewals (3–4% are annual), so the wording "plan dominates" must say "for the subscribers it applies to".)
- **Revisit if:** Not stated.

## Comparing the two models' drivers
- **Decision:** Logistic vs LightGBM agreement is shown both input by input and by groups of related inputs (reading activity, newsletter and podcast habit, auto-renew, plan, price and promo, tenure and channel, offers, reading mix; `INPUT_GROUPS` in `explain.py`).
- **Alternatives considered:** Input by input only; groups only.
- **Why:** LightGBM spreads credit across look-alike inputs (articles and active days over 7/28/90 days), so input by input the models look like they disagree more than they do; the input table still shows exactly what LightGBM relies on.
- **Trade-offs / risks:** One more table to explain. Which group each input belongs to is a judgement call. (From discussion: input by input the models share 2 of their top 5; by group 4 of 5, with reading activity then auto-renew first in both.)
- **Revisit if:** Not stated.

## Permutation importance for both models
- **Decision:** Permutation importance runs for both the logistic regression and LightGBM, on August rows.
- **Alternatives considered:** Logistic only.
- **Why:** The same independent method then checks both the logistic weights and LightGBM's SHAP ranking, at a cost of a few seconds.
- **Trade-offs / risks:** One more table.
- **Revisit if:** Not stated.

## Permutation importance by single inputs and by groups
- **Decision:** Shuffle single inputs and also whole groups of related inputs together (`INPUT_GROUPS`).
- **Alternatives considered:** Single inputs only, as first planned.
- **Why:** Shuffling one look-alike input lets the model lean on the others, so single shuffles can understate the reading signal; group shuffles fix that and match the step 2 group view.
- **Trade-offs / risks:** One more table. (From discussion: both models rank plan, reading activity and auto-renew top; shuffling plan cuts the logistic PR-AUC from 0.19 to about 0.09, because annual subscribers fill about 60% of the top 5%, while by average push plan is only third.)
- **Revisit if:** Not stated.

## Small Phase 5 implementation choices
- **Decision:**
  - Permutation importance repeats each shuffle 10 times with seed 42 and reports the average, smallest and largest drop in PR-AUC.
  - Risk charts group number inputs into up to 8 equal-sized groups; the model line gives every subscriber the group's median value; rows with a missing value (the trend for short history, 691 rows) are left out of that chart.
  - Charts keep one colour (decision "No colour validator for figures"): model in blue, actual lapse rates as black dots with likely ranges; the two models side by side in separate panels. Two-value inputs (auto-renew, plan) are shown as dots, not lines.
  - The offer demo's likely ranges resample whole subscribers (1,000 draws, seed 42), as in Phase 4.
  - `make explain` registers a Jupyter kernel for the project environment and runs `python -m nbconvert` with it.
- **Alternatives considered:** Not stated.
- **Why:** The AI made these while implementing the agreed decisions.
- **Trade-offs / risks:** (From discussion: made by the AI without asking, logged so they are on record. The kernel step fixes a real problem: Jupyter's default "python3" kernel and `python -m jupyter nbconvert` both pointed to Anaconda's Python 3.11, not the pinned project environment. `make eda` still has this problem; it works only because Anaconda has pandas and matplotlib.)
- **Revisit if:** Not stated.

## Full EDA added (Phase 3b)
- **Decision:** Do the full EDA: one chart per engagement feature. This replaces the compact scope chosen in "Phase 3 EDA scope" (2026-12-02) and is added as Phase 3b.
- **Alternatives considered:** Keep the compact EDA (renewers vs lapsers table, lapse by active days, lapse by month, definition table); the minimum (≥8 definition and lapse by month only).
- **Why:** Not stated.
- **Trade-offs / risks:** About 30 more minutes, past the 6-hour cap; disclosed in the README with the time log. (From discussion: the details are asked at Phase 3b start-phase: which features, which months (Apr–Sep as before, or include the test months now that test has been scored), how values are grouped, and how section shares are shown, which must be aggregate only, never as views. The `make eda` kernel fix is folded in.)
- **Revisit if:** Not stated.

## Phase 6 content comparison restored in full
- **Decision:** Bring back the full Phase 6: compare section-share features against section shares + headline embeddings (all-MiniLM-L6-v2, averaged over each subscriber's last 90 days of reading, PCA fitted on training rows only), with churn-eval's paired bootstrap. The pre-agreed rule stays: adopt embeddings only if PR-AUC improves by ≥ 0.01 with a range excluding zero, and a privacy review passes. Reverses "Content/LLM feature scope" (2026-12-01).
- **Alternatives considered:** Keep the cut, with a README note only (the 2026-12-01 "Content/LLM feature scope" decision).
- **Why:** Not stated.
- **Trade-offs / risks:** About 1 hour more, past the 6-hour cap. (From discussion: the generator gives signal only to reading regularity and volume, not to what people read, so embeddings will most likely add nothing and the comparison shows the method, not a real finding. Test has already been scored once, so comparing on test is a second look. Headline embeddings go beyond the CLAUDE.md coarse-section privacy rule, which must be settled at start-phase. Needs a new package, `sentence-transformers`, and a one-time model download, which affects `make all` without internet or without the news file.)
- **Revisit if:** Not stated.

## Phase 3b features: all 23
- **Decision:** Phase 3b charts all 23 engagement features (corrected from 22, a miscount in the decision question): reading days, articles, newsletter opens and podcast listens over 7, 28 and 90 days; days since last read; the 28-day trend; sections read; app share; and the 7 section shares.
- **Alternatives considered:** One window per measure (28-day counts, about 15 charts); all except section shares.
- **Why:** The complete view; every one is a model input.
- **Trade-offs / risks:** Many charts, and the 7/28/90-day versions mostly tell the same story, so they count as one signal, not three. (From discussion: with 22 charts some patterns will be chance, so every chart shows its likely range.)
- **Revisit if:** Not stated.

## Phase 3b months: April–September only
- **Decision:** Phase 3b uses April–September snapshots only (75,920 rows, 2,957 lapses, 3.9%).
- **Alternatives considered:** All months April–November (100,791 rows).
- **Why:** The new charts sit consistently next to the Phase 3 charts, and the test months stay out of exploration.
- **Trade-offs / risks:** About a quarter fewer rows, so slightly wider likely ranges. (From discussion: test has been scored once and the models are frozen.)
- **Revisit if:** Not stated.

## Phase 3b grouping: equal-size groups
- **Decision:** Each feature's values are split into up to 8 equal-size groups; a value shared by many rows, such as zero, becomes its own group.
- **Alternatives considered:** Hand-picked round cut points for each feature.
- **Why:** Automatic and consistent with the Phase 5 risk charts, and every group has enough rows.
- **Trade-offs / risks:** Cut points can look odd (e.g. "13–19 articles"). (From discussion: many features are mostly zero, e.g. 68% of rows have no podcast listens in 28 days.)
- **Revisit if:** Not stated.

## Phase 3b layout: four themed figures
- **Decision:** Four figures: reading volume (days and articles); newsletter and podcast; recency, trend, sections read and app share; section shares. Panels in one figure share a y-scale.
- **Alternatives considered:** One big figure on one scale; one figure per feature.
- **Why:** Within a theme you can see which feature has the biggest gap, and each figure fits the README.
- **Trade-offs / risks:** A feature with a large range can squash the others in its figure.
- **Revisit if:** Not stated.

## Phase 3b plan mix: all rows plus a monthly-only check
- **Decision:** Charts use all rows. For the features with the biggest gaps, a table checks whether the gap also holds among monthly subscribers alone.
- **Alternatives considered:** Monthly subscribers only; every chart split by plan.
- **Why:** Simple charts, with a check where it matters.
- **Trade-offs / risks:** The check covers only a few features. (From discussion: annual subscribers lapse at about 22% vs about 3% monthly but are only 3–4% of rows, so a feature that differs by plan can show a gap that partly comes from plan; monthly-only would drop the highest-risk group, and per-plan lines for annual would have very wide ranges. The AI suggested checking the 5 features with the biggest gap between their highest- and lowest-lapse group.)
- **Revisit if:** Not stated.

## make eda joins make all
- **Decision:** `make eda` becomes part of `make all`, and runs the notebook in the project environment (same kernel fix as `make explain`).
- **Alternatives considered:** Keep `make eda` separate.
- **Why:** One command reproduces every figure in the repo, including the EDA.
- **Trade-offs / risks:** `make all` takes a little longer (likely under a minute). (From discussion: kept separate, the EDA figures could drift from the data and the Phase 7 clean-room check would not cover them.)
- **Revisit if:** Not stated.

## Phase 3b small value groups merged
- **Decision:** Any value group with under 1% of rows (about 760 rows, about 30 lapses at the 3.9% base rate) joins its smaller neighbour.
- **Alternatives considered:** Merge only groups under 200 rows (the Phase 4 small-segment flag); keep every group but mark small ones with a hollow marker.
- **Why:** Every point on every chart is trustworthy; matches the Phase 4 rule that segments with fewer than 30 lapses are unreliable.
- **Trade-offs / risks:** The extreme ends get folded in (newsletter opens in 7 days becomes "4–7"; sections read becomes "0–1"). (From discussion: without merging, "7 newsletter opens in 7 days" had 9 rows and 0 lapses, which would show 0% lapse with a range of 0–0%; a 200-row cut would leave groups with only about 8–27 lapses. After merging, every group has at least 1,104 rows and each feature has 5–8 groups.)
- **Revisit if:** Not stated.

## Phase 6 privacy: offline comparison only
- **Decision:** Headline embeddings are used only in a separate, clearly labelled offline comparison model: never in the recommended model, never in individual reasons, never saved per subscriber outside `data/`. CLAUDE.md gets one line allowing this. The written privacy review states that production use would fail the coarse-section rule.
- **Alternatives considered:** Comparison with politics, religion and identity headlines left out before averaging; don't build it (keep the README note).
- **Why:** Shows the method honestly without breaking the privacy rule.
- **Trade-offs / risks:** The adoption rule can only end in "not adopted" here, whatever the numbers say. (From discussion: CLAUDE.md allows reading behaviour in the model only at coarse section level; an average of headline vectors is a fine-grained reading profile that could encode political leaning, and the catalogue has a POLITICS category.)
- **Revisit if:** Not stated.

## Phase 6 embedding: all-MiniLM-L6-v2
- **Decision:** Embed each catalogue headline once with all-MiniLM-L6-v2 (384 numbers per headline, Apache-2.0), adding sentence-transformers and torch.
- **Alternatives considered:** TF-IDF word counts compressed with SVD (scikit-learn only); shares of the 42 News Category categories (D17 option B).
- **Why:** The agreed D17 plan and original Phase 6 prompt; captures meaning beyond keywords.
- **Trade-offs / risks:** Several hundred MB of new packages, a one-time model download that needs internet, and a few minutes of computing on the first run (then cached). (From discussion: the 42 categories include POLITICS and RELIGION, so that profile would name sensitive topics outright.)
- **Revisit if:** Not stated.

## Phase 6 model: LightGBM
- **Decision:** Compare LightGBM with section shares (the Phase 4 model) against LightGBM with section shares + embeddings.
- **Alternatives considered:** Both LightGBM and logistic; logistic only.
- **Why:** Tests exactly the agreed question: do embeddings add to section shares?
- **Trade-offs / risks:** Says nothing about the recommended logistic model. (From discussion: the logistic model has 8 fixed inputs and no section shares, so it would answer a different question.)
- **Revisit if:** Not stated.

## Phase 6 rows: test decides, rule fixed before scoring
- **Decision:** Test (Oct–Nov) decides the comparison. The adoption rule is written down before any scoring: adopt embeddings only if the PR-AUC gain is ≥ 0.01 with a paired 95% range excluding zero, and the privacy review passes. Validation is reported too.
- **Alternatives considered:** Validation (Aug) decides and test stays untouched.
- **Why:** The most honest estimate of real performance; as in Phase 4, the decision rule is fixed in advance and nothing is tuned on test.
- **Trade-offs / risks:** A second look at test, to be disclosed. (From discussion: August is used by both models for early stopping and choosing settings, so it flatters both.)
- **Revisit if:** Not stated.

## Phase 6 settings: same 12-option search
- **Decision:** The embeddings model goes through the same 12 LightGBM settings and the same early stopping on August as the Phase 4 LightGBM.
- **Alternatives considered:** Reuse the settings Phase 4 picked (7 leaves, 50 rows per leaf, learning rate 0.05) with early stopping only.
- **Why:** Both models get exactly the same chance to fit well, so the comparison is fair.
- **Trade-offs / risks:** About 10 seconds more; the two models may end up with different settings. (From discussion: settings picked without embeddings could make the embeddings look worse than they are.)
- **Revisit if:** Not stated.

## Phase 6 PCA size: 16
- **Decision:** Each subscriber's averaged headline embedding is compressed to 16 PCA components, fitted on training rows only.
- **Alternatives considered:** 8; 32.
- **Why:** As in D17: enough to capture the main topic differences without swamping the 34 existing features.
- **Trade-offs / risks:** Some finer detail is lost. (From discussion: 8 may mostly re-encode the 7 section shares; 32 gives more room to overfit and a finer, more privacy-sensitive profile.)
- **Revisit if:** Not stated.

## make content stays separate
- **Decision:** `make content` is its own target with a separate `requirements-content.txt` (torch, sentence-transformers), not part of `make all`. Its results table and figure are committed, and Phase 7 runs it too.
- **Alternatives considered:** Join `make all`.
- **Why:** `make all` stays light and works offline for reviewers.
- **Trade-offs / risks:** One extra command to reproduce the content result.
- **Revisit if:** Not stated.

## make content without the news file: stop
- **Decision:** `make content` checks for the real News Category file and stops with a clear message if it is missing.
- **Alternatives considered:** Run on the placeholder headlines with a warning.
- **Why:** No misleading result.
- **Trade-offs / risks:** The comparison can't be reproduced without downloading the file from Kaggle. (From discussion: placeholder headlines such as "Synthetic sport story 12" give meaningless embeddings, and a result table from them could be mistaken for a real one.)
- **Revisit if:** Not stated.

## CLAUDE.md not changed for Phase 6
- **Decision:** CLAUDE.md stays as it is. The offline-comparison exception for headline embeddings is recorded only in the decision log and `docs/privacy_content.md`. Partly reverses "Phase 6 privacy", which planned one CLAUDE.md line.
- **Alternatives considered:** Add the exception under the privacy rule as drafted (embeddings only in the separate Phase 6 offline comparison model on synthetic data, never in the recommended model, never in individual reasons, never saved per subscriber); a shorter one-line pointer to `docs/privacy_content.md`.
- **Why:** Rely on the decision log and the privacy review; the project rules file stays as it is.
- **Trade-offs / risks:** CLAUDE.md still says reading behaviour enters the model only at coarse section level, while Phase 6 uses headline embeddings in a separate comparison model; the exception and its limits are only in the decision log and the privacy review.
- **Revisit if:** Not stated.

## Small Phase 6 implementation choices
- **Decision:**
  - Reading profiles and the content model live in new modules `content_features.py` and `content_compare.py`, because `features.py` already imports `content.py` (putting them there would make the two import each other).
  - Headline embeddings are cached in `data/content/` (gitignored, kept by `make clean`) with a fingerprint of the headlines and the pinned model revision; the cache is reused only if the fingerprint matches.
  - The content model has no calibrator, so the comparison reports ranking metrics only (PR-AUC, precision, recall and lift at top k); it cannot be adopted anyway.
  - Two passes as in Phase 4: the validation pass writes the rule and a fingerprint of the content model's August scores to `docs/checks/content_rule.json` (left as it is on reruns, so its timestamp shows when the rule was first fixed); `--score-test` refuses unless both match. The result goes to `docs/checks/content_result.json`.
  - The Phase 4 LightGBM is compared through its saved predictions, after checking that the same procedure without content columns reproduces its validation scores exactly.
- **Alternatives considered:** Not stated.
- **Why:** The AI made these while implementing the agreed decisions.
- **Trade-offs / risks:** (From discussion: made by the AI without asking, logged so they are on record.)
- **Revisit if:** Not stated.

## Phase 6b restructure added before Phase 7
- **Decision:** Restructure the code to production patterns as Phase 6b, before the Phase 7 clean-room check: object-oriented model definitions with an extendable base class and reusable methods, a data loader class that defines the split and runs feature engineering and checks, and the training loop as a defined pipeline. A pure refactor: no analysis change. Structure as agreed in `docs/implementation_plan.md` (Phase 6b).
- **Alternatives considered:** Keep the function-based structure (from discussion: restructure everything including the generator and analysis code was also weighed).
- **Why:** The code needs to follow standard production practices.
- **Trade-offs / risks:** About 3½ hours past the 6-hour cap. (From discussion: missing values stay inside the models and the loader validates rather than imputes, because moving imputation would change logistic results and risk fitting on more than train; the generator, snapshots and analysis code stay functions; acceptance after every step is the frozen fingerprint, the content rule file, byte-identical committed outputs and all tests passing; Phase 7 runs afterwards so it checks the final code.)
- **Revisit if:** Not stated.

## Phase 6b logic: classes call small functions
- **Decision:** Classes have short methods that call the existing small, tested functions, kept in the same module.
- **Alternatives considered:** Move all logic into class methods and delete the functions.
- **Why:** The classes give the structure; the maths stays in small pieces that can be explained line by line, and most current tests keep working.
- **Trade-offs / risks:** Two levels to read (method, then function).
- **Revisit if:** Not stated.

## Phase 6b config: dataclass with environment and command-line overrides
- **Decision:** Settings (paths, seed, split dates, look-back window, top-k) live in one `PipelineConfig` dataclass with today's values as defaults, overridable from SageMaker environment variables and command-line flags.
- **Alternatives considered:** A YAML config file read into the dataclass.
- **Why:** One place to see every setting, with no new file format or package.
- **Trade-offs / risks:** Changing a setting means changing code or passing a flag. (From discussion: YAML would add PyYAML and a second place where values can disagree with the decision log.)
- **Revisit if:** Not stated.

## Phase 6b old names: update every caller
- **Decision:** Notebooks, tests and the Makefile switch to the new classes; old module paths are removed, with no aliases.
- **Alternatives considered:** Keep old function names as aliases that call the new classes.
- **Why:** One way to do each thing, no leftovers.
- **Trade-offs / risks:** Every caller changes in this phase, so more to check.
- **Revisit if:** Not stated.

## Phase 6b loader checks: strict
- **Decision:** The data loader stops with a clear error if expected columns or types are missing, a (subscriber, snapshot) pair appears twice, the label isn't 0/1, a feature is blank outside the columns allowed to be blank (trend, promo, offer, share and app-share columns), counts are negative, or shares fall outside 0–1.
- **Alternatives considered:** Warn and keep going.
- **Why:** Bad data never reaches a model.
- **Trade-offs / risks:** A strict check may need loosening if the data legitimately changes.
- **Revisit if:** Not stated.

## Phase 6b reporting: keep print()
- **Decision:** Keep `print()` for progress messages. `docs/architecture.md` (and the README) note that a production system would use Python's `logging` module.
- **Alternatives considered:** Python `logging` with the same messages at INFO level.
- **Why:** Keep print(), and mention it in the write-up about the set-up.
- **Trade-offs / risks:** (From discussion: logging would add levels, timestamps and a route to SageMaker/CloudWatch logs.)
- **Revisit if:** Not stated.

## Phase 6b type hints on public methods
- **Decision:** Type hints on every class method and public function; no type-checking tool added.
- **Alternatives considered:** Full hints plus a mypy check in `make check`; no hints.
- **Why:** Readers and editors see what goes in and out.
- **Trade-offs / risks:** Hints aren't checked, so they can drift.
- **Revisit if:** Not stated.

## Phase 6b test guard: two separate runs
- **Decision:** `TrainingPipeline` gets two modes, `validate` (freezes the validation fingerprint) and `score-test` (refits and scores test only if the fingerprint matches); `make train` calls both.
- **Alternatives considered:** One run that freezes validation and scores test straight away.
- **Why:** The same proof as today that the model wasn't changed between freezing and scoring test.
- **Trade-offs / risks:** Training runs twice (about 20 seconds more).
- **Revisit if:** Not stated.

## Phase 6b architecture document
- **Decision:** Add a one-page `docs/architecture.md`: folder layout, a diagram of data → loader → models → pipeline → evaluation, how to add a new model, and where each rule (fit on train, test once) is enforced.
- **Alternatives considered:** A README section only, written during the write-up.
- **Why:** A reviewer finds their way in minutes.
- **Trade-offs / risks:** About 15 minutes, and it must be kept in step with the code.
- **Revisit if:** Not stated.

## Small Phase 6b implementation choices
- **Decision:**
  - The 90-day look-back stays a fixed constant in `config.py`, not a run-time setting, because it is part of the feature names (e.g. `articles_90d`).
  - `FeatureSet` lives in `data/features.py` (a data concept), not in `models/base.py` as first sketched; `BASE_FEATURES` is the 34 Phase 4 inputs and `CONTENT_FEATURES` adds the 16 content columns.
  - `make snapshots` now runs `ChurnDataLoader.build()` (`python -m churn.data.loader`); the command line moved out of `snapshots.py`.
  - The loader allows negative values in `next_price_change_pct` as well as the trend and days since promo end, since a price can fall (no row is negative today).
  - The LightGBM module is named `models/lightgbm_model.py`, so it is not confused with the `lightgbm` package it imports. A loaded LightGBM model reads its category levels from its saved file.
  - Fitted feature steps run inside `ChurnDataLoader.load(steps=[...])` before the split; `ContentFeatures` fits its PCA on the split's training rows.
  - Content analysis helpers for the notebook moved to `analysis/content.py`; a progress line was printed by the pipeline rather than the feature step, so the committed notebook output stays the same.
  - `test_train.py` became `test_pipeline.py`; a shared toy snapshot table lives in `tests/conftest.py`.
  - Acceptance after every step compared the whole `artifacts/` folder, the committed figures and checks, and the notebooks' outputs (ignoring run timestamps) with the run before the refactor.
- **Alternatives considered:** Not stated.
- **Why:** The AI made these while implementing the agreed decisions.
- **Trade-offs / risks:** (From discussion: made by the AI without asking, logged so they are on record. Every output was byte-identical after every step, so none of them changed a result.)
- **Revisit if:** Not stated.

## Small Phase 3b implementation choices
- **Decision:**
  - Added a zero-share check (`zero_share_check` in the EDA module) that was not asked for: a zero section share looked riskier (4.3–5.0% vs 2.1–2.6% lapse), and the check shows this comes from reading volume (zero-share readers read a median of 8–48 articles in 90 days vs 62–75; within reading-volume quarters the gap shrinks from 0.9–3.2 to 0.1–1.5 points).
  - Small value groups merge into their smaller neighbour (the agreed 1% rule did not say which neighbour).
  - Group labels read ">0-0.02" for groups starting just above zero and "-16 to -4" for negative ranges.
  - Each figure's title states its finding, as in the Phase 3 charts; the conclusion gained a paragraph on every feature and two caveats (no planted signal in what people read; with 23 charts some bumps are chance).
  - The two Phase 3 figures were redrawn in the project environment (same data and numbers).
- **Alternatives considered:** Not stated.
- **Why:** The AI made these while implementing the agreed decisions.
- **Trade-offs / risks:** (From discussion: made by the AI without asking, logged so they are on record. Without the zero-share check, the section-share chart could be read as "people who skip a section lapse more".)
- **Revisit if:** Not stated.

## Phase 6b leakage-review fixes: all should-fix plus notes — 2026-12-03
- **Decision:** Fix every should-fix finding from the Phase 6b leakage review (`docs/reviews/leakage_review_20261203_phase6b.md`): S1 feature sets refuse forbidden columns; S2 feature steps fit on training rows only (see the next entry); S3 the freeze records the split, gap, seed, models and feature sets, score-test checks them and the committed freeze, and validate refuses to re-freeze after test without forcing; S4 models are saved only after the freeze check passes; S5 the gap can never be under 60 days. Also notes N2–N4 (notebook 03 through the loader, leakage tests on `DataSplit.inputs`, LightGBM levels matched by name) and rewording `docs/architecture.md` to match what the code enforces.
- **Alternatives considered:** The three simplest guards (S1, S4, S5) plus docs, with S2, S3 and the notes as known limits in the README; docs only.
- **Why:** The guards should be enforced by the code, not by careful callers.
- **Trade-offs / risks:** About 45 minutes. (From discussion: none of the findings is a leak today; every fix only adds checks, so results must stay byte-identical, except for the extra fields recorded in `model_info.json` and `frozen_validation.json`.)
- **Revisit if:** Not stated.

## Feature steps split into fit and transform — 2026-12-03
- **Decision:** Feature steps get `fit(train_rows)` and `transform(table)`, with the loader doing the split, replacing `fit_transform(table, time_split)`.
- **Alternatives considered:** Keep `fit_transform`, but check the gaps first and stop with a clear error when there are no training rows.
- **Why:** A step can never see later rows while fitting, and new rows can be scored without refitting.
- **Trade-offs / risks:** A little more code to change (ContentFeatures and its test). (From discussion: with only a quick check, a future step that forgets to filter could still fit on test.)
- **Revisit if:** Not stated.

## Small choices in the Phase 6b leakage-review fixes — 2026-12-03
- **Decision:**
  - Feature sets use a block-list (keys, label, term dates, audit columns, `latent_` names), not an allow-list, so a model can still be given new legitimate inputs (a test relies on an `extra_signal` column).
  - `min_gap_days` was removed from `PipelineConfig` (the gap is a fixed definition); `TimeSplit` accepts a longer gap but never a shorter one.
  - The pipeline reads the committed `docs/checks/frozen_validation.json` but never rewrites it: it stays the record of the model test was scored with. Overriding it needs `--force-refreeze` (training and content).
  - The content comparison checks only the Phase 4 *validation* predictions against the committed freeze (no fingerprint exists for test predictions); a matching validation fingerprint means the same frozen model wrote both files.
  - Not done (note N1): the loader does not yet refuse unexpected extra columns or check cohort dates; stated as a limit in `docs/architecture.md` and for the write-up.
- **Alternatives considered:** Not stated.
- **Why:** The AI made these while implementing the agreed fixes.
- **Trade-offs / risks:** (From discussion: made by the AI without asking, logged so they are on record. Predictions, metrics and every committed output stayed byte-identical; only `model_info.json` and the local freeze gained fields.)
- **Revisit if:** Not stated.

## Phase 7 clean-room setup — 2026-12-03
- **Decision:**
  - Phase 7 runs in a fresh clone with a new venv and no caches.
  - Phase 7 re-creates the headline embeddings instead of reusing the cache.
  - Phase 7 passes if all commands are green and `docs/checks/` files match the committed ones.
- **Alternatives considered:** `make clean` in place; fresh clone plus the conda route. Reuse the cached embeddings. Every output byte-identical; commands succeed only.
- **Why:**
  - `make clean` in place keeps the venv and embedding cache and could hide missing files or packages.
  - It proves the content result still rebuilds from the raw file after the 6b restructure.
  - It catches silent result changes without failing on harmless image or notebook metadata.
- **Trade-offs / risks:** (From discussion: the fresh clone adds ~10 min of install time; re-creating the embeddings adds ~10–15 min of CPU time and a one-off model download; the conda route is not tested; differences in figures and notebooks are not checked.)
- **Revisit if:** Not stated.

## make predict uses LightGBM — 2026-12-03
- **Decision:** `make predict` (batch prediction) ranks subscribers with the saved LightGBM. Each flagged subscriber's top 3 reasons are SHAP pushes added up within groups of related inputs; the reading-mix group (section shares, app use) is never shown. The README gives general reasons why LightGBM suits the list: flexibility, and handling text and missing inputs directly. Logistic stays the reference model named by the pre-set rule.
- **Alternatives considered:** Logistic regression (the pre-set rule's reference, exact reasons from 8 inputs); LightGBM by default with a MODEL option to switch to logistic.
- **Why:** LightGBM is more flexible and handles non-numeric data such as plan and channel directly. On test the two models tied (PR-AUC −0.004, range −0.011 to +0.004).
- **Trade-offs / risks:** (From discussion: chosen after test was scored, so it is a practical choice, not an accuracy gain, and the README says so. SHAP reasons are sample-based estimates and less transparent than logistic weights. The headline precision range, calibration figures and lift chart are the logistic model's.)
- **Revisit if:** Not stated.
