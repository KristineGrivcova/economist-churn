# Churn primer (R1): the fundamentals in one page

Background for the README framing and for the interview. Sources refer to `sources.md`.

## Key definitions
- **Voluntary vs involuntary churn:** cancelling vs being lost to failed payments. Different causes, different fixes [[S7](https://stripe.com/resources/more/customer-churn-101-what-it-is-why-it-happens-and-what-businesses-can-do-about-it)].
- **Hard vs soft churn:** formally leaving vs going quiet while still paying. Soft churn is a leading indicator; news subscribers cite "not using it enough" as a top reason for cancelling, after cost [[S6](https://reutersinstitute.politics.ox.ac.uk/paying-news-price-conscious-consumers-look-value-amid-cost-living-crisis)].
- **Contractual (subscription) setting:** the exit is observed and happens at renewal points [[S4](https://doi.org/10.1002/dir.20074)]. Cohort retention rises over time mainly because the people most likely to leave leave first (heterogeneity), not because individuals become loyal [[S4](https://doi.org/10.1002/dir.20074), [S5](https://brucehardie.com/papers/037)].

## How much churn is normal in news?
- US local news: Medill's Subscriber Engagement Index reports **monthly retention of ~95–96%** (i.e. ~4–5% monthly churn) across newsroom size tiers, with average visit days per month from 5.7 to 10.5 [[S64](https://localnewsinitiative.northwestern.edu/posts/2021/11/15/retention-index/)].
- The Lenfest/Shorenstein playbook (2019) reports a **median monthly retention of 94.4%**, with the top 5% of publishers at about 97% [[S65](https://www.lenfestinstitute.org/reports/digital-pay-meter-playbook/)].
- Across 20 countries, at least a third of news subscribers cancelled or renegotiated in a year; cost and lack of use were the top reasons, and the end of a promotional price is a key trigger [[S6](https://reutersinstitute.politics.ox.ac.uk/paying-news-price-conscious-consumers-look-value-amid-cost-living-crisis)].
- So a **monthly churn rate of a few percent** in your data is realistic. If you go synthetic, aim around 3–6%.

## What predicts churn in news
- **Regularity** (days with reading) predicts retention better than page views [[S43](https://localnewsinitiative.northwestern.edu/posts/2023/12/19/sei-churn-reader-retention-decrease/index.html)]; active days in 28 is a standard metric [[S44](https://reutersinstitute.politics.ox.ac.uk/sites/default/files/2019-05/How_media_companies_use_data.pdf)].
- Industry engagement scores (FT's RFV) combine recency, frequency and volume and correlate with renewal and churn [[S42](https://www.ftstrategies.com/en-gb/insights/how-the-ft-went-from-no-digital-presence-to-over-a-million-paid-digital-subscribers)].
- Contract terms (auto-renew, plan, price/discount) carry much of the early signal; behaviour adds the most for manual renewers [[S3](https://arxiv.org/abs/2607.00473)].

## The Economist's own public statements (context only; don't overclaim)
- Executive VP of marketing Nada Arnot (Press Gazette, Aug 2026) [[S66](https://pressgazette.co.uk/publishers/digital-journalism/subscriber-retention-mastery-tips-for-publishers-from-the-economist/)]:
  - the focus is on building **habit**, mostly by getting readers into the app
  - quality of engagement matters more than volume
  - in-app prompts after **four days of inactivity**
  - weekly monitoring of "digital dormancy" as an early churn warning
  - personalisation through a "For You" tab and personalised newsletters
- A 2025 trade article reports The Economist's data science found **not all content engagement is equal**: a podcast or webinar has a different retention value than an article [S67, T3 secondary].

Use these to frame the README ("consistent with how publishers, including The Economist, describe the problem"). Never imply inside knowledge.
