# Subscriber engagement and 30-day churn prototype

A reproducible prototype that goes from synthetic subscriber data to a 30-day lapse-at-renewal
model, an "engaged subscriber" definition and recommendations for a subscriptions team.
**All subscriber data is synthetic**, so the results show that the method works, not facts
about real readers.

## TL;DR
- **Question 1, healthy engagement:** subscribers who stay read more often and read more (the two
  go together, so we can't say which matters more). Lapse falls from 8.4% at 0–2 active days in
  the last 28 to 0.9% at 17–28 days (Apr–Sep). Proposed definition:
  **engaged = active on at least 8 of the last 28 days** (about half the base; lapse 2.0% vs 5.7%).
- **Question 2, who will cancel in the next 30 days:** a model ranks renewal-due subscribers each
  month. On the untouched test months (Oct–Nov, 24,871 renewals, 3.7% lapse), the top 5% by risk
  holds **about 23% lapsers (likely range 20–25%; 6.1–6.2× the base rate)** and catches 31% of all
  lapsers, mostly annual subscribers (fewer than 1 in 10 monthly lapsers are caught).
  - **The two models tie:** PR-AUC 0.195 (logistic) vs 0.191 (LightGBM), difference −0.004 (range
    −0.011 to +0.004). So, by the rule set before test, the simpler logistic model is the reference.
  - **The team's monthly risk list (`make predict`) uses LightGBM,** chosen after the test results
    for practical reasons, not accuracy (see [Model](#model-baseline-and-validation)).
- **Honest limits:** most of that top-5% list comes from plan and auto-renew. A simple
  plan-aware rule gets 22% (the difference is within noise). LightGBM is no more accurate than
  the logistic model. Headline embeddings showed no measurable gain. In this data, past offers
  could not show whether offers work, even after adjusting for risk.
- **Recommendation:** use the score to decide *who is eligible* for a retention test, and run a
  randomised experiment before scaling any offer. See [docs/product_summary.md](docs/product_summary.md).
- **Time:** I went past the 6-hour cap; see [Time spent](#time-spent). 

## How to run
**One command runs everything:** `make all`. It creates its own environment, so you don't need to
install packages or activate anything first.

**You need:** `git`, `make` and Python 3.14 available as `python3` (the package versions are
pinned and tested on 3.14.4). You also need internet the first time, to install packages.
On macOS, LightGBM needs OpenMP: run `brew install libomp` once.

**Steps, from a fresh clone:**
```bash
git clone <repo-url> economist-churn && cd economist-churn

# 1. Optional: real headlines. Download News_Category_Dataset_v3.json from Kaggle
#    (link and licence in docs/data_sources.md) and place it in data/raw/news/.
#    Without it a synthetic catalogue is used; subscriber data and model results are identical.

# 2. The full pipeline (~6 min)
make all

# 3. The tests (170, including the leakage tests; ~20 s)
make test

# 4. Prediction: the ranked risk list for the latest month from the saved model (~1 min)
make predict                           # or: make predict SNAPSHOT_DATE=2025-10-01

# 5. Optional: the headline-embedding comparison (needs step 1; ~4 min plus a one-time
#    download of torch and a small sentence model)
make content
```

**Run one stage at a time:** `make data` → `make snapshots` → `make train` → `make predict`.
Each stage reads what the previous one wrote, so a stage can be rerun on its own.
- **`make train`** fits the models and saves them to `artifacts/model/`.
- **`make predict`** only loads the saved LightGBM and its calibrator. It never retrains.
  - **Output:** `artifacts/predictions/risk_list_<date>.csv`, with one row per renewal-due
    subscriber: pseudonymous ID, renewal date, calibrated risk, rank, a top-5% flag, and the top
    3 reasons for flagged subscribers.
  - **Reasons** are groups of related inputs that push the risk up, such as "reading activity",
    "auto-renew" or "plan".
  - **Not in the list:** labels, country, age band and section shares.
  - **Drift check:** it also prints the share of scores above the frozen validation cutoff. A
    share far from 5% is a warning that the scores have shifted; a share near 5% is not proof
    that they haven't.
  - **Which months:** the snapshot table only holds months whose labels are known, so the default
    (1 Nov 2025) is a test month. Scoring a truly current month would need snapshots built
    without labels.

**What `make all` runs, in order** (each step can also be run on its own):

| Step | What it does | Writes |
|---|---|---|
| `make setup` | Creates `.venv` and installs `requirements.txt` | `.venv/` |
| `make data` | Generates the synthetic subscribers (seed 42) and checks them | `data/processed/`, `docs/checks/generator_checks.md` |
| `make snapshots` | Builds monthly snapshot rows with labels and point-in-time features | `data/snapshots/snapshots.parquet` |
| `make eda` | Re-runs the EDA notebook | `notebooks/01_eda.ipynb`, `docs/figures/eda_*.png` |
| `make train` | Trains and calibrates on train/validation, then scores test once (two passes, see below) | `artifacts/model/`, `artifacts/output/predictions_*.parquet` |
| `make evaluate` | Scores every model the same way, on validation and test | `artifacts/output/`, `docs/figures/` (test figures) |
| `make explain` | Re-runs the drivers notebook (drivers, SHAP, offer demo) | `notebooks/02_drivers.ipynb`, `docs/figures/drivers_*.png`, `offer_*.png` |

`make train` runs twice on purpose. The first pass freezes the validation results. The second
scores test, but only if it reproduces the frozen validation fingerprint in
`docs/checks/frozen_validation.json`. A rerun therefore proves that the test numbers come from
the reviewed model.

**How to tell it worked:** `make evaluate` prints the results table, ending with
`Recommended model (pre-set rule): logistic`. Logistic test PR-AUC should be 0.195. Afterwards,
`git status` should show only the re-run notebooks as changed: every committed check file and
figure is rebuilt identically. If the news file is absent, one line in `generator_checks.md`
also changes (`content catalogue: synthetic`).

**Other options:**
- **Start again:** `make clean` deletes the generated data and `artifacts/`. It keeps the news
  file, the embedding cache in `data/content/` and the environment.
- **conda instead of venv:** `make all ENV=conda` (and `make test ENV=conda`). The environment
  is `economist-churn`, from `environment.yml`. This uses the same `requirements.txt`, but was
  not re-tested in Phase 7.
- **Lint and tests together:** `make check`.

**Troubleshooting:**
- `Library not loaded: @rpath/libomp.dylib`: run `brew install libomp` (macOS).
- `make content` stops with "needs the real News Category Dataset": do step 1, then run
  `make data` again.

**Reproducibility check (Phase 7):** a fresh clone with a new venv passed `make all && make test`
with and without the news file, and `make content` with freshly computed embeddings. Every file
in `docs/checks/` and every figure matched the committed version. The check found one bug:
`make content` crashed on macOS when torch and LightGBM were loaded in the same process, so the
embeddings are now built in their own step. This was checked on one Mac (Python 3.14.4) only,
not on Linux or SageMaker.

## Dataset
- **What:** synthetic, generated by [src/churn/data/generate.py](src/churn/data/generate.py)
  with seed 42. Covers 12 months of 2025, with 27,176 subscribers (20,000 at the start plus about 600 new a month),
  2.25M daily engagement rows, 6.9M article reads and 178k subscription events.
- **Fields:** plan (70% monthly, 30% annual), price, promo, tenure, acquisition channel,
  auto-renew, retention offers. Reading covers active days, articles, 7 coarse sections, app/web,
  newsletter opens and podcast listens.
- **Content:** headlines and categories from the News Category Dataset (CC BY 4.0, HuffPost US
  news), mapped to 7 coarse sections.
- **Patterns built in:** lapse risk depends on reading regularity and its decline, plan,
  auto-renew, promo end, a +12% price rise from 1 May and acquisition channel. Offers go
  mostly to at-risk subscribers and truly cut lapse by 20%. **No link was planted between
  topics read and lapse.** No single input was allowed above ROC-AUC 0.70. The model can
  only recover these rules, so a good score shows that the pipeline works, not a discovery.
- **Details:** [docs/data_dictionary.md](docs/data_dictionary.md). The generator's own checks
  are rebuilt on every run in [docs/checks/generator_checks.md](docs/checks/generator_checks.md).

## Churn definition and leakage (constraint 1)
- **Definition: lapse at renewal.** Every month (snapshot date *t*), take active subscribers whose
  term expires in the next 30 days. Label = 1 if they don't renew within 30 days after expiry.
  The label is fully known at *t* + 60 days.
- **Why this definition** ([research memo D1](docs/research/decisions/D1.md)):
  - It covers people who actively cancel *and* people who simply don't renew.
  - It matches the economics of renewal, and the standard KKBox churn definition.
  - "Stopped reading" (soft churn) is a *cause* of leaving, so it becomes features, not the label.
    Using it as the label would mean predicting our own features.
  - A cancellation request is used only to exclude people, never as a feature.
- **Excluded:** subscribers already cancelled or in a notice period (they have already
  decided), and subscribers in a grace period whose renewal is only known after *t*.
- **Point-in-time features:** 34 inputs using only events strictly *before t* (90-day
  look-back). The next price comes from the published price schedule, never from the next term,
  which only exists if the subscriber renewed.
- **Time-based split with gaps:** train Apr–Jun, validate Aug, test Oct–Nov, with 61-day
  gaps so every earlier label is known before the next period starts.
- **Naive approaches we recognised and moved past:**
  - **A random train/test split.** The same subscriber lands in both sets, and later months help
    predict earlier ones. **Instead:** a time split, with 60+ days between periods so every
    training label is known before validation starts.
  - **"Cancelled in the next 30 days" as the label.** Most cancellation requests come only days
    before expiry (median 5), and people in their notice period have already decided, so the
    model would "predict" known outcomes. **Instead:** lapse at renewal, with notice-period
    subscribers excluded.
  - **The next term's price as a feature.** A next term exists only if the subscriber renewed,
    so its price leaks the label. **Instead:** the price from the published price schedule.
  - **Taking the terms table as it is.** It holds terms created by renewals dated *after* the
    snapshot (about 950–1,370 rows per month), which quietly reveal who renewed. **Instead:**
    these grace-period rows are excluded. The leakage reviewer found that our first leakage test
    missed this, and the test was fixed.
  - **Tuning or choosing on test.** **Instead:** settings, calibration and the top-5% cutoff are
    chosen on validation. The model choice followed a rule written before test was scored.
- **Guards:** leakage tests check that cutting all data at *t*, or adding fake future events,
  changes no row or feature.
  A test fails if any single input reaches AUC > 0.9. An explicit feature list keeps the label and
  audit columns out. Leakage reviews: [docs/reviews/](docs/reviews/).

![Anatomy of one snapshot](docs/illustrations/snapshot_anatomy.png)

## Engagement analysis and "engaged subscriber" definition
- **Healthy engagement is reading often, and reading more** (Apr–Sep). Stayers average 8.7 active
  days in the last 4 weeks against 5.2 for lapsers, with a last visit 6 days ago against 10, and
  steady rather than falling reading. Active days and articles read show the same gap, so we can't
  say whether regularity or volume matters more (the generator built this link in). For
  newsletter and podcast use, the biggest drop in lapse is between none and some.
- **What doesn't matter here:** which sections people read and app vs web (no pattern, as we built
  the synthetic data; this says nothing about real readers).
- **Definition:** active on ≥ 8 of the last 28 days. Lapse falls smoothly with no natural
  cut-off, so 8 is a product choice. It splits the base about 50/50 (49.5%), is stable month
  to month (48–52%), and matches an industry reference point of about 8 visit days a month. Lapse is
  2.0% for engaged vs 5.7% for not engaged (Apr–Sep).
- **Caveat:** these are associations. People who value the product may read more *and* stay.
- Exploration used Apr–Sep only, so the test months stayed unseen.
  Notebook: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

![Lapse rate by active days](docs/figures/eda_lapse_by_active_days.png)

## Model, baseline and validation
- **Four rankers, all scored the same way** (the `churn-eval` skill):
  - a recency rule (days since last read);
  - a plan-aware rule (annual first, then auto-renew off, then recency);
  - a logistic regression on 8 inputs;
  - LightGBM on all 34 inputs.
- **Tuning and calibration on validation only.** Preprocessing is fitted on training rows only.
  Platt scaling corrects the average risk level (training includes May's price-rise spike).
- **Which model, by a rule set before test:** prefer LightGBM only if its test PR-AUC advantage
  over logistic excludes zero. It didn't (−0.004, range −0.011 to +0.004), so on accuracy the two
  **tie**, and the rule names the simpler logistic regression as the reference model.
- **Which model scores the team's list (`make predict`): LightGBM, chosen after the test results,
  for practical reasons.**
  - **Text inputs** such as plan and acquisition channel are used directly, without one-hot
    encoding.
  - **Missing values,** such as the trend for new subscribers, are handled without imputation.
  - **Curved effects and interactions** are learned without hand-made transforms. Logistic needed
    log transforms and a hand-picked list of 8 inputs.
  - **All 34 inputs** are used, so a new input can be added without redesigning the model.

  **The cost:** this is **not** an accuracy gain on our data. Its reasons are SHAP estimates
  (sample-based, grouped into related inputs), not exact weights, so they are less transparent.
  The headline precision range, calibration figures and lift chart below are the logistic
  model's, which was the reference when test was scored. The logistic model stays as the simple,
  explainable benchmark that a production model must beat.
- **Caveats:**
  - The newest training month (June) is 4–5 months older than the test months, so this is
    probably a cautious estimate (PR-AUC did not fall from October to November: 0.173 → 0.218,
    logistic). Production would retrain regularly.
  - The choice between the two models used the test months (under a rule fixed beforehand), so
    the logistic model's test score may be slightly optimistic. LightGBM's test score was not used
    to pick it. A fresh test month would give a clean number for both.

## Metrics and thresholds (constraint 2)
**PR-AUC** (precision-recall area: how well lapsers are ranked above renewers; the base rate
is 0.037) and **precision, recall and lift in the top 5%** (the people a team could contact,
about 620 a month). Accuracy is not used: "nobody lapses" would be 96% accurate.

| Test, Oct–Nov | PR-AUC [95% range] | Precision top 5% | Lift top 5% | Recall top 5% |
|---|---|---|---|---|
| Recency rule | 0.061 [0.055–0.068] | 8.6% | 2.3× | 12% |
| Plan-aware rule | 0.174 [0.152–0.199] | 22.1% | 6.0× | 30% |
| **Logistic (pre-set rule's reference)** | **0.195 [0.170–0.223]** | **23.0% [20.5–25.3%]** | **6.2×** | **31%** |
| LightGBM (scores the risk list) | 0.191 [0.167–0.220] | 22.7% | 6.1× | 31% |

- Ranges come from resampling whole subscribers, 1,000 times.
- The models beat both rules on PR-AUC. They do **not** clearly beat the plan-aware rule in the
  top 5% (+0.9 points, range includes zero).
- Top-5% figures pool October and November. Per month, logistic precision was 21.3% (Oct) and
  24.4% (Nov).
- **Threshold:** top-k by capacity, not a probability cut-off. k = 5% was fixed before test
  (1/10/20% also reported). The right k depends on offer cost and save rate, which only an
  experiment can measure.
- **Calibration (logistic):** the calibrated risk matches reality on average (3.7% predicted, 3.7%
  actual; 24% vs 23% inside the top 5%). Brier score 0.0326, against 0.0356 for always predicting
  the base rate. LightGBM's calibrated average is 3.8%.
- **Fairness check (LightGBM, the list the team would use):**
  - **Share flagged:** 4.5–5.6% of each age band and region is on the list.
  - **Share of lapsers caught:** ranges from 26% (18–24) to 33% (65+). With six age bands and 69
    lapsers in the smallest, this gap may be chance.
  - **The biggest gap is by plan:** the list catches about 9 in 10 annual lapsers but fewer than
    1 in 10 monthly lapsers, who are 72% of all lapsers. About 2 in 3 people on the list are
    annual subscribers due to renew.
- Full output: [docs/figures/](docs/figures/) and `artifacts/output/` (generated).

![Lift for the logistic model on test](docs/figures/lift_logistic_test.png)

## What drives predictions (associations, not causes)
All figures here are from August, the validation month.
- **Recent reading is most strongly linked to risk across everyone:** lapse is 8.2% at 0–2 active
  days and 0.4% at 18+. Holding the other inputs fixed, the model's risk falls only from 5.9% to
  1.0%, so part of the raw gap comes from other differences between these groups.
- **Auto-renew is next:** 8.0% lapse with it off, 2.8% with it on. This partly comes from how the
  label is defined: people who cancelled before the snapshot are excluded, so auto-renew looks
  stronger than it is.
- **Plan has the biggest weight but applies to few:** annual subscribers lapse at 23% against
  2.9% for monthly, but are only 3–4% of renewals (4.7% in the test months). Plan mostly decides
  who is at the *top* of the list.
- **Two models agree** on the big picture: by average push, reading activity comes first, then
  auto-renew, for both. Permutation importance (shuffle one input, measure the drop in PR-AUC)
  puts plan first for both, because plan decides the top of the list, then reading activity and
  auto-renew.
- **Caveats:** plan, promo and price effects were planted, so finding them is a pipeline check.
  "Lapse falls as reading rises" does **not** mean that getting someone to read more keeps them.
  Notebook: [notebooks/02_drivers.ipynb](notebooks/02_drivers.ipynb).

![Logistic drivers](docs/figures/drivers_logistic.png)

## Privacy and responsible use (constraint 3)
- **Kept out of the model:** names, emails and free text (none exist). Country and age band are
  in the data **only to audit fairness**, never as inputs. Article reads enter the model only as
  counts and 7 coarse section shares.
- **Reading only at coarse section level.** 42 categories are folded into 7 sections, and
  religion and identity categories go into a broad "Society" section. A residual risk remains:
  a high Society share could partly stand in for sensitive traits. Section shares never appear
  as a person's reasons.
- **Headline embeddings fail the privacy review** for production use. They are a fine-grained
  reading profile that could reveal political or religious interest
  ([docs/privacy_content.md](docs/privacy_content.md)).
- **Fairness:** checked on the top-5% list (who gets flagged, and which lapsers are caught), by age
  band, region, channel and plan. Here "unfair" mostly means a group gets fewer retention offers.
  Age and region look similar. Plan does not: monthly lapsers are rarely caught (see Metrics).
  Groups with under 30 lapses are flagged as unreliable. This is measured, not corrected.
- **Explaining to the business:** the risk list gives each flagged subscriber's top 3 reasons as
  groups of related inputs that raise their risk ("reading activity", "auto-renew", "plan").
  It never shows sections, country or age. Reasons are associations, not causes.
- **In production:** pseudonymous IDs, a data-protection impact assessment, a fixed retention
  period for reading logs, and a check that contacts don't single out any group.

## Content and language models (constraint 4)
- **Tried:** each headline is turned into 384 numbers by a small public sentence model
  (all-MiniLM-L6-v2). They are averaged over each reader's last 90 days, compressed to 16
  numbers, and added to LightGBM. This is compared, paired on the same rows, with the same model on 7 section shares.
- **Rule set before test:** adopt only if PR-AUC gains ≥ 0.01, the range excludes zero,
  and the privacy review passes.
- **Result: not adopted.** The change was −0.005 (range −0.010 to +0.001), and privacy failed. This is expected, because
  the generator puts no signal in headlines beyond their section. It shows the method, not a
  finding. Test was looked at a second time here, but the rule was fixed before scoring.
- **An LLM, if I went further:** label *articles* (not people) with an editorial topic list, then
  use coarse topic shares like sections. Judge it by the same paired rule, plus its cost per
  month. Details: [notebooks/03_content.ipynb](notebooks/03_content.ipynb).

## From risk to action: targeting, uplift, experiment design
- **Risk is not the same as persuadability.** High risk means likely to leave, not likely to be
  saved. Some will leave anyway, and some low-risk people would take a discount they didn't need.
- **In this data, past offers could not show whether offers work.** In the test months (Oct–Nov),
  offered subscribers lapse almost twice as often (+96%), although the offer truly cuts lapse by 20%. Even after comparing within
  risk groups, the estimate (−3%, range −19% to +14%) can't confirm a benefit, because offers went to people who
  already looked at risk.
- **So: the score defines who is eligible, and an experiment decides what works.** Randomly split the
  top 5% each month into offer vs no offer. Measure renewal 30 days after expiry, plus
  net revenue after the discount.
- **Rough size** (my calculation): if an offer cuts lapse from 23% to 18.4% (a 20% cut), we need
  about 1,200 per arm (80% power, 5% significance, two-sided). That is about 4 months of top-5%
  lists, plus about 2 months for the last labels to arrive.
  - **The 20% is the effect planted in the generator.** A real offer may do less: a 10% cut would
    need about 5,100 per arm, more than a year of lists.
  - **Randomise by subscriber,** because about 10% of the list repeats from month to month.
- **Then uplift modelling:** once randomised data exists, model who responds to the offer, and
  target by expected saves per £ rather than by risk.
- **What could go wrong:**
  - discounts to people who would have stayed (annual subscribers renew 77% of the time anyway);
  - contacting "sleeping dogs" can remind them to cancel;
  - customers learn to threaten to leave for a discount;
  - treated subscribers change the data the next model learns from.

![Offer effect: naive vs adjusted vs true](docs/figures/offer_effect_estimates.png)

## Measuring impact in production (constraint 5, think only)
- **Model quality vs business impact are separate questions.** A permanent **untreated holdout**
  measures model quality: precision and lift in the top 5% once labels arrive, about 60 days later.
  The randomised offer test measures business impact (renewals and revenue saved).
- **Drift:** monthly checks of input distributions and of predicted vs actual lapse rate.
  Here, training included May's price-rise spike, and uncorrected scores ran high (4.2% predicted for logistic and 3.9% for LightGBM, against 3.7%
  actual).
- **Retraining:** quarterly on a rolling window, plus an extra check after known events such as a
  price change. Re-tune settings yearly.
- **Feedback loop:** once offers follow the score, treated subscribers' outcomes change. Record
  who was treated, and train on the holdout or with a treatment flag.
  See [docs/illustrations/production_schedule.png](docs/illustrations/production_schedule.png).

## AWS mapping
Not run on AWS. Each local step maps to a service:

| Local | AWS |
|---|---|
| `data/` Parquet files | S3 (raw, processed, snapshots, artifacts prefixes) |
| `make data`, `make snapshots` | SageMaker Processing job (or Glue for real event data) |
| `make train` → `src/train.py` | SageMaker Training job: the entry point already reads `SM_CHANNEL_TRAINING`, `SM_MODEL_DIR` and `SM_OUTPUT_DATA_DIR` (untested on SageMaker) |
| `make evaluate`, `make explain` | SageMaker Processing job; reports to S3 |
| `make predict` → `src/predict.py` (monthly scoring) | SageMaker Batch Transform or Processing job, run by SageMaker Pipelines on an EventBridge schedule |
| Model versions | SageMaker Model Registry |
| Drift and delayed-label checks | SageMaker Model Monitor + CloudWatch alarms |
| Notebooks | SageMaker Studio |

## Implemented vs deferred; production approach
- **Implemented:**
  - generator with self-checks;
  - point-in-time snapshots and leakage tests;
  - EDA and engaged definition;
  - two rule baselines, logistic and LightGBM, with calibration;
  - bootstrap ranges and pre-set decision rules;
  - drivers (weights, SHAP, permutation) and the offer confounding demo;
  - embedding comparison and privacy review;
  - a class-based package ([docs/architecture.md](docs/architecture.md));
  - batch prediction (`make predict`): a ranked risk list with reasons from the saved model;
  - `make all`, 170 tests and a clean-room check.
- **Deferred:**
  - **Analysis:**
    - uplift modelling and the retention experiment (the generator gives every subscriber the
      same offer effect, so uplift could not be shown here);
    - a final refit on train + validation (the tested model is used as trained);
    - rolling backtests over several test windows;
    - involuntary churn (failed payments) as its own label;
    - scoring monthly subscribers who started on the 1st of a month (about 3%, never scored today);
    - an LLM topic layer;
    - fairness is measured, not corrected.
  - **Engineering:**
    - running on AWS: `src/train.py` reads SageMaker's settings but was never run there;
    - Docker, orchestration, experiment tracking, monitoring, serving and CI (continuous
      integration: tests run on every push) (see below);
    - `logging` instead of `print()`;
    - stricter loader checks: unexpected columns, cohort dates, label maturity when loading,
      infinite values (leakage review note N1; none is a leak today);
    - the conda route, which was not re-tested after the restructure.
- **Production approach** (not built; [docs/illustrations/](docs/illustrations/)):
  - **Schedule:** monthly batch scoring, a final refit on train + validation, quarterly retraining
    and an untreated holdout.
  - **Docker:** one image with the pinned requirements and the `churn` package, used for every step,
    so training and scoring run the same code everywhere. It is stored in Amazon ECR.
  - **Orchestration:** the `make` steps become a pipeline (data → snapshots → train → evaluate →
    register → batch score). Each step runs in the Docker image, on a schedule, with retries.
    - **SageMaker Pipelines** if we stay on AWS.
    - **Flyte** if we want the same pipeline to run on Kubernetes or across clouds.
  - **Experiment tracking and model registry: MLflow.** Each run logs:
    - its settings, the split dates and the seed;
    - its metrics, with confidence ranges;
    - the frozen validation fingerprint and the figures.

    Each model version is registered with a human approval step before it scores real
    subscribers. SageMaker offers a managed MLflow.
  - **Monitoring: Arize** (or SageMaker Model Monitor):
    - drift in the inputs and in the scores, every month;
    - precision, lift and calibration once the labels arrive (about 60 days later);
    - the same checks for each segment (plan, channel, age band, region) as a fairness check.

    Alerts trigger an early retrain or a review.

## What I'd do next
<!-- DRAFT by AI: Kristine to rewrite in her own words -->
1. Run the randomised retention test on the top 5% (above).
2. Test on real (or more realistic) data, where the signals aren't planted.
3. Rolling-origin backtests (train, then test month after month) for a fuller picture of
   stability than one test window.
4. Add the coverage gap fix: monthly subscribers who started on the 1st of a month (about 3%) are
   never scored today.
5. Deploy the training and scoring steps as a SageMaker pipeline.

## How I used AI tools
- **Tool:** Claude Code (VS Code extension and CLI), used for all coding and drafting.
  <!-- Kristine: add model name(s) if you want them stated. -->
- **Configuration** (all in the repo):
  - [CLAUDE.md](CLAUDE.md): rules (point-in-time features, time split, metrics, privacy, plain language), and that I make every analytical decision.
  - **Commands:** `/start-phase` (plan + decision questions, no code), `/log-decision`,
    `/log-override`, `/run-pipeline` ([.claude/commands/](.claude/commands/)).
  - **Skill:** `churn-eval`, so every model is evaluated the same way ([.claude/skills/](.claude/skills/)).
  - **Subagents:** `leakage-reviewer` and `stats-reviewer` ([.claude/agents/](.claude/agents/)).
  - **Hook:** after every Python edit, lint and tests run, and failures go back to the AI
    ([.claude/hooks/check.sh](.claude/hooks/check.sh)).
  - **Permissions:** commits, pushes and installs need my approval; destructive AWS commands are denied ([.claude/settings.json](.claude/settings.json)).
  - **Research memos:** [docs/research/](docs/research/).
- **Workflow:** one phase at a time. `/start-phase` gave a plan and 2–4 options per decision. I
  chose, then the AI implemented and stopped for review. Every choice is in
  [docs/decisions.md](docs/decisions.md) (110 entries).
- **Where it helped most:** the generator, plumbing and tests, figures, and the reviewer
  subagents, which caught real problems before test.
- **Where I overrode it** (full log: [docs/ai_log.md](docs/ai_log.md), 16 entries):
  <!-- Kristine: pick 4–5 -->
  1. **Split:** it argued for test cleanliness only. I asked how current the model would be
     and chose a fresher, larger training set, plus a retraining plan.
  2. **Evaluation before test:** I ran the stats reviewer *before* scoring test. It showed the
     baseline ignored plan, which overstated the model's lift (6× vs 2.5×), so I added a
     plan-aware rule and a pre-set model-choice rule.
  3. **Logistic baseline:** it offered only fixed input lists. I asked how a simple model could be tuned
     fairly, so it isn't a straw man.
  4. **Reproducibility:** its options all assumed an existing Python. I required the pipeline to
     build its own environment.
  5. **Brief check:** it dropped "device" without asking. I checked the brief and restored it.


