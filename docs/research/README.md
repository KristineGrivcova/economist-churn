# Research: decisions, evidence and sources

Final version, 1 Dec 2026. **24 decision memos (D1–D23 + primer) and a 70-source log.** Every recommendation is a draft for *you* to confirm, edit and then `/log-decision`.

## Files
```
docs/research/
  README.md      ← this file
  primer.md      ← churn fundamentals, news base rates, The Economist's public statements
  sources.md     ← S1–S69 (+S42b): tier, how much was read, the claim each supports
  decisions/
    _template.md
    D1–D5        churn definition, setup, plan length, exclusions, validation (+ leakage checklist)
    D6–D11       dataset route, engaged definition, features, baselines, model, imbalance
    D12–D15      metrics, calibration, threshold, uncertainty
    D16–D17      explanations/causality, content features
    D18–D19      privacy, fairness
    D20–D21      risk vs uplift targeting, experiment design
    D22–D23      production monitoring (think-only), AWS mapping
```

## Decisions at a glance
| # | Recommendation (to confirm) | Key source |
|---|---|---|
| D1 | Label = lapse at renewal (no renewal within 30 days of expiry), re-derived from transactions | [[S2](https://arxiv.org/abs/1802.03396)], [[S3](https://arxiv.org/abs/2607.00473)] |
| D2 | Monthly (subscriber, snapshot) rows; 7/28/90-day look-backs + trends; a discrete-time hazard model in disguise | [[S8](https://bookdown.org/mpfoley1973/survival/discrete.html)] |
| D3 | Score the renewal-due cohort | [[S2](https://arxiv.org/abs/1802.03396)], [[S4](https://doi.org/10.1002/dir.20074)] |
| D4 | Exclude subscribers who already cancelled; auto-renew as a feature, results reported by segment | [[S3](https://arxiv.org/abs/2607.00473)] |
| D5 | Time split with a ~60-day gap; rolling folds if time | [[S11](https://doi.org/10.1111/ecog.02881)], [[S13](https://catalogimages.wiley.com/images/db/pdf/9781119482086.toc.pdf)] |
| D6 | KKBox licence restricts use to the competition, forums and academic research/education, so **calibrated synthetic data** + openly licensed headlines; data dictionary marks real vs synthetic | [[S68](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules)], [[S64](https://localnewsinitiative.northwestern.edu/posts/2021/11/15/retention-index/)] |
| D7 | Engaged = active ≥ N of last 28 days, N set where churn drops | [[S43](https://localnewsinitiative.northwestern.edu/posts/2023/12/19/sei-churn-reader-retention-decrease/index.html)], [[S44](https://reutersinstitute.politics.ox.ac.uk/sites/default/files/2019-05/How_media_companies_use_data.pdf)] |
| D8 | Contract, regularity, volume, recency, trend, breadth features; demographics audit-only | [[S46](https://arxiv.org/abs/1802.03396)] |
| D9 | Baselines: recency rule + logistic regression | [[S10](https://doi.org/10.1016/j.patter.2023.100804)] |
| D10 | LightGBM, no imbalance flags, early stopping | [[S48](https://arxiv.org/abs/2207.08815)], [[S49](https://lightgbm.readthedocs.io/en/latest/Parameters.html)] |
| D11 | No resampling (see D13) | [[S17](https://doi.org/10.1093/jamia/ocac093)] |
| D12 | Headline precision/lift@capacity; PR-AUC + ROC-AUC secondary | [[S1](https://doi.org/10.1509/jmkr.43.2.204)], [[S14](https://doi.org/10.1371/journal.pone.0118432)], [[S15](https://arxiv.org/abs/2401.06091)] |
| D13 | Check and recalibrate on validation | [[S19](https://www.cs.cornell.edu/~alexn/papers/calibration.icml05.crc.rev3.pdf)], [[S20](https://doi.org/10.1186/s12916-019-1466-7)] |
| D14 | Top-k by capacity; cost/benefit sensitivity table | [[S16](https://doi.org/10.1109/TKDE.2012.50)] |
| D15 | Subscriber-level and paired bootstrap | [[S3](https://arxiv.org/abs/2607.00473)] |
| D16 | Interventional TreeSHAP; association-only wording; retention-offer confounding demo | [[S52](https://christophm.github.io/interpretable-ml-book/shap.html)], [[S53](https://proceedings.mlr.press/v108/janzing20a.html)] |
| D17 | Section shares vs MiniLM embeddings, with a pre-set "worth it" threshold | [[S55](https://doi.org/10.18653/v1/D19-1410)], [[S56](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)] |
| D18 | Coarse sections only; people set offer policy; DPIA | [[S22](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/lawful-basis/special-category-data/what-is-special-category-data/)], [[S23](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/individual-rights/automated-decision-making/what-does-the-uk-gdpr-say-about-adm/)] |
| D19 | Per-segment calibration + recall gaps; model card | [[S25](https://fairmlbook.org/)], [[S26](https://doi.org/10.1145/3287560.3287596)] |
| D20 | Risk scopes an RCT; uplift on incremental profit | [[S27](https://doi.org/10.1509/jmr.16.0163)], [[S28](https://evaascarza.com/papers/ascarza_iyengar_schleicher_16.pdf)], [[S29](https://doi.org/10.1287/mksc.2020.1229)] |
| D21 | Stratified RCT, attention vs discount arms, 90-day retention, CUPED, holdout | [[S33](https://doi.org/10.1145/2433396.2433413)] |
| D22 | Weekly input/score monitoring; monthly delayed-label metrics on the untreated holdout; treatment logging | [[S57](https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)], [[S58](https://proceedings.mlr.press/v119/perdomo20a.html)] |
| D23 | Batch Transform, Feature Store point-in-time joins; **Model Monitor closed to new customers** | [[S61](https://docs.aws.amazon.com/sagemaker/latest/dg/batch-transform.html)], [[S62](https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-create-a-dataset.html)], [[S63](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor.html)] |

## Read before relying on these (honest gaps)
- **Licence (done):** KKBox is restricted to competition, forums, academic research and education ([S68](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/rules)) → synthetic route (D6). Confirm the News Category Dataset licence on Kaggle.
- **Read yourself before quoting:** [S1](https://doi.org/10.1509/jmkr.43.2.204), [S17](https://doi.org/10.1093/jamia/ocac093), [S27](https://doi.org/10.1509/jmr.16.0163), [S28](https://evaascarza.com/papers/ascarza_iyengar_schleicher_16.pdf), [S50](https://doi.org/10.1509/jmkr.43.2.276) (key numbers), [S18](https://doi.org/10.1016/j.ins.2017.04.015) (only the abstract was seen), [S34](https://doi.org/10.1017/9781108653985) (not read), [S21](https://www.routledge.com/An-Introduction-to-the-Bootstrap/Efron-Tibshirani/p/book/9780412042317) (publisher page only).
- **Preprints:** [S3](https://arxiv.org/abs/2607.00473), [S15](https://arxiv.org/abs/2401.06091) and P11 (personalisation notes). Cite as preprints.
- **Secondary or T3 numbers:** [S42b](https://www.audienceengagementforjournalism.com/audience-engagement/measuring-success) (FT 18.2 threshold), [S45](https://www.inma.org/blogs/readers-first/post.cfm/how-netflix-can-help-news-publishers-search-for-their-subscriber-retention-point) (Piano 8+ days), [S67](https://www.marketing-now.co.uk/article/219646/how-the-economist-is-building-engagement-to-reduce-subscriber-churn) (Economist "not all engagement is equal"). Use as reference points only.
- **Draft regulator guidance:** [S23](https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/individual-rights/automated-decision-making/what-does-the-uk-gdpr-say-about-adm/) (ICO ADM, 31 Mar 2026).
- **My own calculations or assumptions:** D14 threshold example, D21 sample sizes.

## How to use with the build (PLAN.md)
In each `/start-phase`, point Claude at the memos, e.g. `Use docs/research/decisions/D1–D5.md as the agreed basis.` After confirming a memo, `/log-decision` your final choice in your own words.
