# Subscriber engagement and churn: summary for the subscriptions team

**Read this first:** this prototype runs on **synthetic subscribers**, built to behave like a
news subscription. It shows that the method works and what it would tell us. The numbers are
not facts about our readers until the same pipeline runs on real data.

## What we found

**1. Healthy engagement means reading regularly, not reading a lot of one thing.**
Subscribers who read on more days are far less likely to leave at renewal:
- **0–2 days** out of the last 28: 8.4% did not renew.
- **17 or more days:** 0.9% did not renew.
- **Falling reading** is an early warning sign. Which sections people read made no difference.

**We propose one simple health measure: an "engaged" subscriber reads on at least 8 of the last
28 days.** About half of subscribers meet it. Engaged subscribers lapsed at 2.0%, against 5.7%
for the rest.

**2. We can rank who is most likely to leave in the next 30 days.** Each month the model scores
everyone whose subscription renews in the next 30 days.
- **The 5% judged most at risk** is about 620 people a month. Around **23% of them** did not
  renew, against **3.7% on average**, so they are about 6 times as likely to leave.
- **Coverage:** this list catches about 3 in 10 of everyone who leaves.

**3. A few facts explain most of that list:**
- **Annual renewals:** 23% of annual subscribers don't renew, against about 3% of monthly ones.
- **Auto-renew switched off:** 8% don't renew, against 3% with it on.
- **Low or falling reading.**

A simple rule ("annual first, then auto-renew off, then least recent reader") does almost as
well as the model (22% vs 23%). The model mainly adds finer ranking, and a reason for each
person on the list.

**4. Past retention offers can't tell us whether offers work.** Subscribers who received an
offer left *twice as often* as those who didn't. Yet in this data we know the offer truly
reduced leaving by 20%. The gap exists because offers went to people who were already likely
to leave. Looking backwards at who got an offer will always mislead us.

## What we recommend

1. **Track the share of engaged subscribers (8+ reading days in 28) every month.** Also track
   the share whose reading is falling, by plan and acquisition channel.
2. **Use the monthly risk list to decide who is eligible for retention, not who gets a
   discount.** Each person comes with their top reasons, such as "auto-renew" or "reading
   activity".
3. **Test before scaling.** Randomly split each month's list: half get the offer, half don't.
   Compare renewals and net revenue after the discount. To detect a 20% improvement we need
   about 1,200 people in each half, so about **4 months**. Until then we cannot say any offer
   pays for itself.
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
- **How big the list should be.** The 5% is a capacity assumption. The right size depends on
  offer cost and how many people an offer saves.
- **How quickly the model goes stale.** Price changes shift behaviour, so it needs monthly
  checks and regular retraining.

## How we protect subscribers

- **Reading is used only as broad sections** (7, such as Business or Culture), never individual
  articles or headlines. Nothing is used to infer anyone's political or religious views.
- **Kept out of the model:** names, emails, country and age. Country and age are used only to
  check that no group is unfairly left off or singled out by the list.
- **Reasons shown to the team** never include reading topics.
