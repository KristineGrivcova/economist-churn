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
