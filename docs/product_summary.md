# Subscriber engagement and churn: summary for the subscriptions team

**Read this first:** this prototype runs on **synthetic subscribers**, built to behave like a
news subscription. It shows that the method works and what it would tell us. The numbers are
not facts about our readers until the same pipeline runs on real data.

## What the prototype shows (synthetic data)

Engagement figures use April–September. The risk list uses October–November.

**1. Healthy engagement means reading often, and reading more.**
Subscribers who read on more days are far less likely to leave at renewal:
- **0–2 days** out of the last 28: 8.4% did not renew.
- **17 or more days:** 0.9% did not renew.
- **Often vs a lot:** people who read on more days also read more articles, so we can't say
  which of the two matters more.
- **Falling reading** is an early warning sign.
- **Sections made almost no difference.** This is how we built the synthetic data, so it says
  nothing about real readers.

**We propose one simple health measure: an "engaged" subscriber reads on at least 8 of the last
28 days.** About half of subscribers meet it. Engaged subscribers lapsed at 2.0%, against 5.7%
for the rest.

**2. We can rank who is most likely to leave in the next 30 days.** Each month the model scores
almost everyone whose subscription renews in the next 30 days. The exceptions are people
already cancelling and about 3% of monthly subscribers whose dates fall awkwardly.
- **The 5% judged most at risk** is about 620 people a month. Around **23% of them** did not
  renew (likely range 20–25%), against **3.7% on average**, so they are about 6 times as likely
  to leave.
- **Coverage:** the list catches about 3 in 10 people who leave, but mostly annual subscribers.
  Most people who leave are on monthly plans, and the list catches fewer than 1 in 10 of them.

**3. A few facts describe most of that list:**
- **Annual renewals:** about 2 in 3 people on the list are annual subscribers due to renew.
  23% of annual subscribers don't renew, against about 3% of monthly ones.
- **Auto-renew switched off:** 8% don't renew, against 3% with it on. Part of this gap comes
  from how we count leavers, so it looks stronger than it is.
- **Low or falling reading.**

A simple rule ("annual first, then auto-renew off, then least recent reader") does almost as
well as the model: 22% vs 23%, a difference that could be chance. The model mainly adds finer
ranking, and reasons for each person on the list.

**4. Looking back at past retention offers is likely to mislead us.** Subscribers who received
an offer left *twice as often* as those who didn't. Yet in this data we know the offer truly
reduced leaving by 20%. Offers went to people who were already likely to leave, and even a
careful adjustment couldn't untangle that. A fair test is the reliable way to know.

## What we recommend

1. **Track the share of engaged subscribers every month.** Start with 8+ reading days in 28, and
   re-check that cut-off on real data. Also track the share whose reading is falling, by plan and
   acquisition channel.
2. **Use the monthly risk list to decide who is eligible for retention, not who gets a
   discount.** Each person comes with their top reasons, such as "auto-renew" or "reading
   activity". The reasons show what the model linked to higher risk, not why that person will
   leave. Changing a reason may not change the outcome.
3. **Test before scaling.** Randomly split each month's list, by person: half get the offer, half
   don't. Compare renewals and net revenue after the discount.
   - **Size:** if an offer cuts leaving from about 23% to about 18% (a 20% cut), we need about
     1,200 people in each half. That is about 4 months of lists, plus 2 months for the results
     to come in.
   - **The 20% is the effect we built into the synthetic data.** A real offer may do less: a 10%
     cut would need about 5,000 per half, more than a year of lists.
   - Until the test reads out, we cannot say any offer pays for itself.
4. **Try low-cost actions where the signal is clearest, as tests too:**
   - remind people with auto-renew off before their renewal date;
   - nudge low-reading subscribers back with newsletters;
   - pay attention to annual renewals.

## What we don't know yet

- **Whether this holds on real subscribers.** The synthetic data had these patterns built in.
- **Whether more reading *causes* people to stay.** People who value the product may simply
  read more *and* stay. Getting someone to read more may not keep them.
- **Which offers work, for whom, and at what cost.** Only the test in recommendation 3 can
  answer this.
- **How to reach monthly subscribers who leave.** Today's list mostly finds annual ones.
- **How big the list should be.** The 5% is a capacity assumption. The right size depends on
  offer cost and how many people an offer saves.
- **How quickly the model goes stale.** Price changes shift behaviour, so it needs monthly
  checks and regular retraining.

## How we protect subscribers

- **Reading is used only as broad sections** (7, such as Business or Culture), never individual
  articles or headlines.
  - Nothing is used to infer anyone's political or religious views.
  - Section shares could still partly reflect sensitive interests, so they are never shown per
    person.
- **Kept out of the model:** names, emails, country and age. Country and age are used only to
  check the list:
  - The share flagged is similar across age groups and regions.
  - The share of leavers caught varies: somewhat by age band, and much more by plan.
  - We measure this; we have not corrected it.
- **Reasons shown to the team** never include reading topics.
