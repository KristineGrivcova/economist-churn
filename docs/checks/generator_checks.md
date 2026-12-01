# Generator checks

Written by `make data` (`src/churn/generator_checks.py`); do not edit by hand.
Seed 42; content catalogue: news_category; window 12 months from 2025-01-01.

**16 pass, 0 fail**, 5 informational.

| Check | Value | Target | Status |
|---|---|---|---|
| Monthly churn, mean of 12 months | 3.1% | 2.5%-3.5% | pass |
| Monthly churn by month | 2025-01: 2.5%, 2025-02: 2.2%, 2025-03: 2.8%, 2025-04: 2.8%, 2025-05: 4.7%, 2025-06: 3.3%, 2025-07: 3.0%, 2025-08: 3.0%, 2025-09: 3.1%, 2025-10: 3.2%, 2025-11: 3.1%, 2025-12: 3.0% | stable apart from the price rise | info |
| Price-rise month (May) vs other months | 4.7% vs 2.9% | May higher | pass |
| Lapse rate per renewal, monthly plans | 3.6% | ~3-4% | info |
| Lapse rate per renewal, annual plans | 23.4% | ~20-25% | info |
| Share of renewals offered a retention offer | 8.7% | minority, targeted | info |
| Naive lapse rate: offered vs not offered | 7.2% vs 4.1% | offered higher (confounding visible) | pass |
| True relative effect of the offer (ground truth) | 20% | 20% reduction | pass |
| Cancellation requests inside the expiring term | 100% | 100% | pass |
| Days from cancellation request to expiry (median) | 5 | a few days | info |
| Events after a subscriber lapsed | 0 | 0 | pass |
| Reading activity on or after lapse | 0 | 0 | pass |
| Active days per subscriber-month (when active) | 9.5 | 5.7-10.5 (Medill SEI, S64) | pass |
| Section shares vs agreed mix (largest gap) | 0.003 | < 0.02 | pass |
| Latent engagement drift, month 12 minus month 1 | +0.01 | about 0 | pass |
| Lapsers' active-day change before expiry (mean) | -0.93 days | negative (decline before lapse) | pass |
| Strongest single input (ROC-AUC) | active days, last 28: 0.672 | <= 0.7 | pass |
| Strongest section-share input (ROC-AUC) | 0.529 | about 0.5 (no planted link) | pass |
| Full-price rise after 1 May (monthly / annual) | 12% / 12% | 12% | pass |
| Latent columns in observable tables | none | none | pass |
| Personal or byline columns in observable tables | none | none | pass |

## Single-input ROC-AUC (upper bound)

Each input on its own against lapse, for a sample of renewals from April on.
Engagement is counted up to the day before expiry, closer than Phase 2 features
will be, so these are upper bounds. Direction-free: max(AUC, 1 - AUC).

| Input | ROC-AUC |
|---|---|
| active days, last 28 | 0.672 |
| articles, last 28 | 0.671 |
| newsletter opens, last 28 | 0.615 |
| active-day trend (last 28 minus days 57-84) | 0.596 |
| first renewal after price rise | 0.592 |
| annual plan | 0.580 |
| auto-renew off | 0.578 |
| acquisition channel (lapse rate) | 0.569 |
| podcast listens, last 28 | 0.567 |
| share lifestyle, last 84 | 0.529 |
| promo just ended | 0.525 |
| share culture, last 84 | 0.520 |
| share science_tech, last 84 | 0.516 |
| share world_politics, last 84 | 0.516 |
| share sport, last 84 | 0.514 |
| tenure (years) | 0.511 |
| share society, last 84 | 0.509 |
| share business, last 84 | 0.506 |
