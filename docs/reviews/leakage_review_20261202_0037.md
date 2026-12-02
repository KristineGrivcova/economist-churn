# Leakage review: Phase 2 (snapshots, labels, features, tests)

Reviewer: `leakage-reviewer` subagent (`.claude/agents/leakage-reviewer.md`), run in-session on
2026-12-02 00:37 rather than via `make review` (which starts a nested headless `claude -p`).
Scope: `src/churn/snapshots.py`, `src/churn/features.py`, `tests/test_snapshots.py`,
`tests/test_no_leakage.py`; no split or model code exists yet. The reviewer did not read
`data/processed/ground_truth/` or `reads.parquet` and edited no repo files. Report reproduced as
returned; responses are tracked in `docs/implementation_plan.md` (Phase 2, task 11).

---

**Verdict: PASS with concerns. No blockers.** No feature or cohort rule uses information dated on
or after t, and no feature encodes the label. The concerns are a gap in the leakage tests, one
small look-ahead in the generator, and risks the single-table design creates for Phase 4.

`pytest -q`: 28 passed. To test the tests, the reviewer mutated a scratch copy of the code.

## BLOCKER
None.

## SHOULD-FIX

**S1. The leakage tests do not catch removal of the grace-period exclusion.**
- **Where:** `tests/test_no_leakage.py` `_truncate` (keeps terms with `term_start < t`) and `_inject_future` (injected terms start on t).
- **Problem:** a grace-period term starts on the previous expiry, before t, even though its renewal is dated on or after t. So the "truncated" terms table still contains terms that did not exist at t (872 due terms at 2025-06-01 on the real data).
- **Failure scenario:** replacing `flag_pending_renewal` with all-False leaves both leakage tests passing; only the 8-row toy tests in `test_snapshots.py` catch it.
- **Fix:** in `_truncate`, keep a term only if it is the subscriber's first listed term or its starting `renewal` is dated before t. Add an injection case: a next term with `term_start` = old expiry (before t), `term_end` in (t, t+30], and a `renewal` dated on/after t; assert the cohort is unchanged.

**S2. The single table makes leakage easy in Phase 4.**
- **Where:** `snapshots.py` `main()` and `features.py` `build_feature_table`. The table holds `label`, `term_number`, `term_start`, `term_end`, `snapshot_date`, `country`, `age_band` next to the features.
- **Ways it can go wrong:**
  - `table.drop(columns="label")` silently keeps `term_number` (single-feature AUC 0.60), `snapshot_date` and the audit columns; `select_dtypes("number")` would pull in `label` itself.
  - A monthly subscriber's row at t+1 month exists only if they renewed at t (label 0). Anything computed across snapshot rows leaks the label: rows per subscriber, "previous label", subscriber-level target encoding, GroupKFold/random CV inside train.
  - With snapshots on the 1st, a one-month gap is only 30–31 days; a two-month gap is 61–62 days for every pair in Apr–Nov.
- **Fix:** one helper (e.g. `get_xy(table)`) returning `table[FEATURE_COLUMNS]` and `table[LABEL_COLUMN]`; `train.py` asserts `list(X.columns) == FEATURE_COLUMNS`; a test that fails if any non-feature column reaches the model; split gaps computed from dates and asserted ≥ 60 days; no features aggregating across snapshot rows.

## NOTE

**N1. Generator look-ahead in offer targeting (negligible here).** The offer decision (`generate.py`, `assign_retention_offers` via `_renewal_inputs`) uses auto-renew status as of expiry, but the offer is sent 7–21 days earlier, so an offer dated before t can reflect a toggle between t and expiry. 3,997 rows have an offer for the current renewal dated before t; only 46 also have a toggle in [t, expiry). The feature code itself is strictly before t. Fix if wanted: compute the offer proxy as of `offer_date`; this matters more for the Phase 5 causal story than for leakage.

**N2. `days_since_promo_end` is negative for 5,246 rows** (promo ends after t). It is a contract date fixed at sign-up, so known at t, not a leak. The name is misleading. Together with `next_price_change_pct` and `price_paid` it reproduces the generator's planted `promo_just_ended` and `price_rise_first_renewal` drivers exactly (label rate 0.16 when the promo ends at this expiry vs 0.036 otherwise). Legitimate planted signal; the write-up should not present it as discovered. In production, check that `promo_end_date` is never overwritten on cancellation or extension.

**N3. `auto_renew_at_start` semantics check out.** It is the sign-up value, and no toggles before the window are simulated, so it plus in-window toggles gives the full state. Data quirk: all 7,176 subscribers who joined in 2025 have a no-op `auto_renew_on/off` event dated on `start_date` (the generator keeps the initial-setting rows). `auto_renew_as_of` is unaffected, but a "number of toggles" feature would be inflated. In real data, check this column is not the extraction-time setting.

**N4. Mutations the tests miss, all harmless** (they use only information known at t): tenure measured to `DATA_END`; `history_days` to `term_end`; `days_since_promo_end` relative to `term_end`. The forbidden-columns test checks names only; a copy of the label under an innocent name would pass. Cheap guard: fail if any single feature has AUC above ~0.9 (current max 0.68, `articles_28d`).

**N5. Exclusion asymmetry (not a leak).** The notice-period rule removes only auto-renew-on lapsers who cancelled before t; auto-renew-off lapsers never file a cancellation, so they always stay in. This strengthens `auto_renew_at_snapshot` and ties labels to days-to-expiry. Point-in-time correct; mention when interpreting drivers.

**N6. Phase 4 preprocessing (reminder).** Fit encoders for `plan` and `acquisition_channel`, and imputers, on train only. NaN-heavy columns: `days_since_promo_end` (51%), `days_since_last_offer` (82%), `active_days_trend_28d` (6%), section shares (1%).

## Checked and fine
- **Cohort date filters:** `due_terms` uses `term_start < t`, `term_end > t`, `term_end <= t+30`; renewal and cancellation filters cover [term_start, t); a renewal or cancellation from another term cannot fall in that interval given the generator's timing; the first-listed-term rule uses the minimum `term_number`, which later terms cannot change. No cohort row has a cancellation dated before t; all 2,429 rows with a cancellation in [t, expiry) have label 1.
- **Label:** window [term_end, term_end+30], cross-checked against the next term; labels known by t+60, enforced against `DATA_END`.
- **Features:** engagement uses [t−90, t) with windows [start, t); recency, section shares and app share use the pre-filtered frame; offers [t−90, t); auto-renew toggles strictly before t; `tenure_days` and `history_days` measured to t; `price_paid` is the current term's own price, checked by `check_price_schedule`; the next price comes from the published schedule.
- **Mutations caught by the tests:** `<=` in engagement, offer, renewal and cancellation filters; no upper bound on offers; next-term price; latest term instead of first.
- **Inputs:** only observable tables are read (`load_tables` enforces it); audit columns are not in `FEATURE_COLUMNS`; the subscribers table has no status, end-date or cancel columns.
- **Too-good check:** no single feature exceeds AUC 0.68; lapse rate per snapshot 3.2–5.3%.
