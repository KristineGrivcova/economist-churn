# Stats review: written claims in README.md and docs/product_summary.md

Run by the `stats-reviewer` subagent on 2026-12-03, on the write-up drafts at commit 60c44fa
(README sections marked "DRAFT by AI" included). Read-only review: no files were edited by it.

**Verdict: CONCERNS.** Almost every number matches its source. Three things to fix before
submission:
- the fairness numbers are credited to the wrong model;
- the README gives a selection-bias bound that cannot be justified;
- the product summary's "4 months" experiment size leaves out its assumptions, and its effect
  size is the planted value.

**Checked and correct (no action needed):**
- **Test metrics table:** matches `metrics_*_test.json`, `comparisons_test.csv` and
  `recommendation_test.json`.
- **Calibration:** "3.7% vs 3.7%" and "24% vs 23%" are correct for logistic.
- **EDA figures:** 8.4% / 0.9%; 2.0% vs 5.7%; 49.5% engaged (48–52% by month); 8.7 vs 5.2 active
  days; last visit 6 vs 10 days.
- **Drivers figures (August):** 8.2% / 0.4%; 8.0% vs 2.8%; 23% vs 2.9%; 3–4% annual.
- **Offer demo:** +96%, and −3% [−19%, +14%].
- **Content comparison:** −0.005 [−0.010, +0.001].
- **Dataset counts and repo counts:** 170 tests, 110 decisions, 16 AI-log entries.
- **Validation lifts:** 6.5× vs 2.5×.
- **Sample size:** about 1,217 per arm under the stated assumptions (23% → 18.4%, 80% power,
  alpha 0.05, two-sided). That is about 3.9 months at ~311 per arm per month.
- **LightGBM "practical reasons":** all true of the code. Categoricals use training levels, so no
  one-hot encoding. NaN goes straight in. It uses all 34 features. Logistic uses 8 fixed,
  log-transformed inputs. SHAP is sample-based (Permutation explainer, 200-row background).

## Blockers

**B1. Fairness numbers are the logistic model's, but are presented as the real contact list
(LightGBM).** README fairness bullet and privacy "Fairness" bullet.
- **Logistic:** recall 18–24 is 0.232 and 65+ is 0.366.
- **LightGBM** (`segments_lightgbm_test.csv`): 0.261 and 0.328, so 26% → 33%.
- **Share flagged** is about 4.5–5.6% for both.
- **The biggest gap, by plan, is not mentioned.** The list catches 88% (logistic) / 91% (LightGBM)
  of annual lapsers, but only 8.5% / 6.7% of monthly lapsers.
- **Suggested wording:** "On the LightGBM list the team would use, 4.5–5.6% of each age band and
  region is flagged; recall ranges from 26% (18–24) to 33% (65+), small groups, so possibly
  chance. The biggest gap is by plan: about 9 in 10 annual lapsers are caught but fewer than
  1 in 10 monthly lapsers."

**B2. "Slightly optimistic, by at most the 0.004 gap" is an unjustified bound.**
- Nothing ties the bias to the size of the gap we happened to observe.
- LightGBM was not picked by that rule, so its 0.191 is not affected by this selection.
- **Suggested wording:** "The choice between the two models used the test months (under a rule
  fixed beforehand), so the logistic model's test score may be slightly optimistic. LightGBM's
  test score was not used to pick it. A fresh test month would give a clean number for both."

**B3. "About 4 months" leaves out its assumptions, and 20% is the planted effect.**
- **20% means lapse falls from 23% to 18.4%.** In renewals that is 77% → 81.6%.
- **The 20% is `OFFER_EFFECT = 0.20` in the generator.** Smaller real effects need much more:
  - a 15% cut needs ~2,200 per arm (~7 months);
  - a 10% cut needs ~5,100 per arm (~16 months).
- **Results arrive later.** Labels arrive ~60 days after each list, so the read-out is about
  6 months after the start.
- **People repeat.** 55–62 subscribers appear in both months' top 5%, so randomise by
  subscriber.
- **Suggested wording (summary):** "If an offer cuts leaving from about 23% to about 18% (a 20%
  cut), we need about 1,200 people in each half — about 4 months of lists, plus 2 months for the
  results to come in. The 20% is the effect we built into the synthetic data; a real offer may
  do less, and a 10% cut would need about 5,000 per half, more than a year of lists."
- **Suggested wording (README):** "... about 1,200 per arm (80% power, 5% significance,
  two-sided). The 20% is the planted effect; a 10% cut would need about 5,100 per arm.
  Randomise by subscriber, because about 10% of the list repeats month to month."

## Should-fix

- **S1. "Regular reading" vs reading a lot can't be separated.**
  - Active days and articles show the same gap (8.4% → 0.9% vs 8.4% → 1.0%).
  - LightGBM ranks `articles_28d` first.
  - Suggested: "Subscribers who stay read more often and read more; the two go together, so we
    cannot say which matters more. The generator built this link in."
- **S2. Months are not labelled.**
  - Add "(Apr–Sep)" to the EDA numbers, "(August, validation month)" to the drivers numbers and
    "(Oct–Nov)" to the offer demo.
  - In the summary, add "Engagement figures use April–September; the risk list uses
    October–November."
  - "3–4% annual" is August; in the test months it is 4.7%.
- **S3. Causal verbs and dropped caveats.**
  - "Recent reading moves risk most" → "is most strongly linked to risk". Holding other inputs
    fixed, the model's risk falls only from 5.9% to 1.0%.
  - **Auto-renew:** add that the notice-period exclusion makes it look stronger than it is.
  - "Newsletter and podcast use matter most at the step from none to some" → "the biggest drop in
    lapse is between none and some".
  - Summary "explain most of that list" → "describe most of that list". Add "about 2 in 3 people
    on the list are annual subscribers due to renew" (62–67% per month).
- **S4. "Never" / "always" generalised from one synthetic demo.** Use "In this data, past offers
  could not show whether offers work, even after adjusting for risk" and "is likely to mislead
  us … a fair test is the reliable way to know".
- **S5. Headline recall hides monthly lapsers.**
  - Monthly lapsers are 658 of 920 (72%); the top 5% catches 8.5% (logistic) / 6.7% (LightGBM)
    of them.
  - Summary: "It catches about 3 in 10 people who leave, but mostly annual subscribers; most
    people who leave are on monthly plans, and the list catches fewer than 1 in 10 of them."
- **S6. The summary drops privacy and fairness caveats.**
  - Name the Society-share proxy risk.
  - Say fairness is measured, not corrected, and that recall varies by age and much more by plan.
- **S7. The summary doesn't say reasons are associations.** Add: "Reasons show what the model
  linked to higher risk, not why the person will leave; changing a reason may not change the
  outcome."
- **S8. LightGBM for the list was chosen after test and isn't in the decision log.**
  - `prediction.py` cites an entry that doesn't exist.
  - Log it, and say "chosen after the test results, for practical reasons".
  - Note that LightGBM is not the model behind the headline precision CI or the calibration
    numbers.
- **S9. Permutation importance "confirms" a ranking it actually reorders.** Plan comes first,
  then reading activity, then auto-renew, for both models.
- **S10. Fairness gaps need uncertainty.** With 6 age bands and only 69 lapsers in 18–24, the
  gap may be chance.
- **S11. Synthetic findings presented as settled in the summary.**
  - "Which sections people read made almost no difference (as we built the synthetic data)."
  - "Start with 8+ days in 28, and re-check the cut-off on real data."

## Notes

1. **TL;DR tie:** cite the PR-AUC rule numbers (0.195 vs 0.191, difference −0.004 [−0.011,
   +0.004]).
2. Add the headline range: "about 23% (likely range 20–25%)".
3. "Cautious estimate" → "probably a cautious estimate" (Oct → Nov PR-AUC rose, 0.173 → 0.218).
4. **Drift check:** "a share far from 5% is a warning that scores have shifted". On test,
   LightGBM's share was 5.6%.
5. "4.2% predicted vs 3.7% actual" is logistic; LightGBM was 3.9%.
6. "Industry benchmark of about 8 visit days" → "an industry reference point". It is an INMA
   blog, and the generator was tuned to Medill.
7. "Article-level reads never feed features" → "Article reads enter the model only as counts and
   7 coarse section shares."
8. The `#time-spent` link has no matching section.
9. Top-5% metrics pool Oct and Nov. Per month, logistic precision is 21.3% (Oct) and 24.4% (Nov).
10. **Summary:** "everyone whose subscription renews" → "almost everyone". 831 monthly subscribers
    who started on the 1st are never scored, and notice and grace periods are excluded.
11. **Summary heading:** "What the prototype shows (synthetic data)".
12. "Headline embeddings add nothing" → "showed no measurable gain".
13. `make predict` defaults to 2025-11-01, which already has labels. Scoring a truly current month
    needs unlabelled snapshots.
14. **Optional:** Brier 0.0326 vs 0.0356 for always predicting the base rate.
15. **Notebooks:**
    - `01_eda.ipynb` cell 0 repeats one bullet 4 times.
    - `03_content.ipynb` text says +0.002 but the table shows 0.003 (true value 0.0025).
16. **Summary:** add "the difference could be chance" to 23% vs 22%.
