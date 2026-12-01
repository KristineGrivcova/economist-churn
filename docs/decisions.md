# Analytical decision log

Entries are added with `/log-decision`. Newest at the bottom.

## Train/validation/test split gap — 2026-12-01 14:30
- **Decision:** Split gap: 60 days between snapshot dates (last training snapshot ≥60 days before first validation/test snapshot).
- **Alternatives considered:** 90 days: CLAUDE.md's original wording (30 days after the label window ends) applied to the lapse-at-renewal label, i.e. 60 days for the label to mature plus a 30-day buffer.
- **Why:** Lapse-at-renewal labels are fully known 60 days after the snapshot, so 60 days is the minimum that prevents label overlap, and a 90-day gap would cost a training month and a test month on only 12 months of data.
- **Trade-offs / risks:** No safety buffer beyond the point where labels are fully known. (From discussion: the 90-day option would have added a month of margin.)
- **Revisit if:** Not stated.
