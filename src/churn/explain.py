"""Model drivers and the confounding demo (Phase 5).

Everything here describes what the frozen models rely on. These are associations, not
causes: a driver "is associated with" higher or lower lapse risk. The models are loaded
from artifacts/model/ and never refitted; inputs come only through features.get_xy.
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score

from churn.evaluate import bootstrap_ci, rate_with_ci
from churn.features import FEATURE_COLUMNS
from churn.model import (
    LOGISTIC_INPUTS,
    SEED,
    apply_calibrator,
    as_lightgbm_input,
    logistic_scores,
)

# Never shown as one subscriber's reasons: audit columns (fairness checks only) and section
# shares (allowed only in global summaries, as a coarse engagement signal, never as views).
NOT_INDIVIDUAL_REASONS = ["country", "age_band"]
SECTION_SHARE_PREFIX = "share_"

# ---------------------------------------------------------------------------
# Logistic regression drivers (the recommended model)
# ---------------------------------------------------------------------------
# The pipeline renames its columns, e.g. "log__tenure_days", "text__plan_monthly" and
# "plain__missingindicator_active_days_trend_28d". Each one belongs to one original input.
MISSING_FLAG_PREFIX = "missingindicator_"


def load_logistic(model_dir="artifacts/model"):
    """The frozen logistic regression pipeline from Phase 4."""
    return joblib.load(Path(model_dir) / "logistic.joblib")


def logistic_input_name(column):
    """The original input behind one pipeline column.

    "log__tenure_days" -> "tenure_days"; the "was missing" flag of an input belongs to that
    input; "text__plan_monthly" -> "plan".
    """
    name = column.split("__", 1)[1]                # drop the "log__" / "plain__" / "text__" part
    name = name.removeprefix(MISSING_FLAG_PREFIX)  # a missing flag belongs to its input
    for original in LOGISTIC_INPUTS:
        if name == original or name.startswith(original + "_"):   # "plan_monthly" -> "plan"
            return original
    raise ValueError(f"Unknown pipeline column: {column}")


def logistic_contributions(fitted, X_train, X):
    """How much each input pushes each row's risk score, compared with the average subscriber.

    The risk score here is the model's log-odds (its score before it becomes a probability;
    + means higher lapse risk). For each pipeline column:
        push = weight x (this row's value - the average value in the training rows).
    The training average is the reference, so a monthly subscriber (97% of rows) gets almost
    no push from plan, and an annual subscriber gets a large one. For a straight-line model
    this is exactly what SHAP gives. A "was missing" flag is added to its own input.

    Returns one row per row of X and one column per input (LOGISTIC_INPUTS).
    """
    preprocess, model = fitted[0], fitted[-1]
    weights = model.coef_[0]
    train_average = preprocess.transform(X_train).mean(axis=0)
    values = preprocess.transform(X)

    pushes = pd.DataFrame((values - train_average) * weights,
                          columns=preprocess.get_feature_names_out(), index=X.index)
    inputs = [logistic_input_name(column) for column in pushes.columns]
    by_input = pushes.T.groupby(inputs).sum().T   # add each missing flag to its input
    return by_input[LOGISTIC_INPUTS]


def logistic_base_score(fitted, X_train):
    """The risk score (log-odds) of the average training subscriber.

    base + the sum of a row's pushes = the model's score for that row.
    """
    preprocess, model = fitted[0], fitted[-1]
    train_average = preprocess.transform(X_train).mean(axis=0)
    return model.intercept_[0] + train_average @ model.coef_[0]


def logistic_drivers(fitted, X_train, X):
    """Global drivers: one row per input, ranked by average push on the rows in X.

    Columns:
      weight         the model weight (per standard deviation for numbers; for plan, monthly
                     compared with annual, which is a 0/1 switch, not a standard deviation)
      missing_weight the extra weight when the input was missing (NaN if it never is)
      average_push   the average size of the push on a subscriber's risk score (mean of the
                     absolute push), the same measure as mean |SHAP| for LightGBM
      direction      the sign of the weight: higher value associated with higher or lower risk
    A large weight with a small average push means a strong effect on few subscribers (plan).
    """
    preprocess, model = fitted[0], fitted[-1]
    columns = pd.Series(model.coef_[0], index=preprocess.get_feature_names_out())
    pushes = logistic_contributions(fitted, X_train, X)

    rows = []
    for name in LOGISTIC_INPUTS:
        own = [c for c in columns.index if logistic_input_name(c) == name]
        flags = [c for c in own if MISSING_FLAG_PREFIX in c]
        main = [c for c in own if c not in flags]
        weight = columns[main[0]]
        rows.append({
            "input": name,
            "weight": weight,
            "missing_weight": columns[flags[0]] if flags else np.nan,
            "average_push": pushes[name].abs().mean(),
            "direction": "higher risk" if weight > 0 else "lower risk",
        })
    table = pd.DataFrame(rows).sort_values("average_push", ascending=False)
    table["rank"] = range(1, len(table) + 1)
    return table.reset_index(drop=True)


def top_reasons(pushes_row, n=3):
    """The n inputs that push one subscriber's risk the most (largest absolute push).

    pushes_row: one row of logistic_contributions. Returns input, push and whether it
    raises or lowers this subscriber's risk compared with the average subscriber.
    Audit columns and section shares are never shown as one subscriber's reasons.
    """
    allowed = [name for name in pushes_row.index
               if name not in NOT_INDIVIDUAL_REASONS
               and not name.startswith(SECTION_SHARE_PREFIX)]
    pushes_row = pushes_row[allowed]
    order = pushes_row.abs().sort_values(ascending=False).index[:n]
    reasons = pd.DataFrame({"input": order, "push": pushes_row[order].to_numpy()})
    reasons["effect"] = np.where(reasons["push"] > 0, "raises risk", "lowers risk")
    return reasons


# ---------------------------------------------------------------------------
# LightGBM drivers (the comparison model): interventional SHAP
# ---------------------------------------------------------------------------
# SHAP splits one prediction into a push per input, so that base + the pushes = the score.
# "Interventional" means each input is swapped for values from real training rows, one at a
# time, while the others stay as they are (D16). shap's fast TreeSHAP refuses to do this for
# models with text (categorical) splits, so the general Permutation explainer is used instead.
# It needs many model calls, so it runs on samples.
SHAP_BACKGROUND_ROWS = 200   # training rows used as "typical values"
SHAP_EXPLAIN_ROWS = 1000     # validation rows explained


def load_lightgbm(model_dir="artifacts/model"):
    """The frozen LightGBM model from Phase 4."""
    return lgb.Booster(model_file=str(Path(model_dir) / "lightgbm.txt"))


def sample_rows(X, n, seed=SEED):
    """A fixed random sample of n rows (all rows if X has fewer)."""
    return X.sample(min(n, len(X)), random_state=seed)


def _as_numbers(X, levels):
    """The text columns as numbers (their position in the training levels; NaN if unseen).

    The SHAP explainer swaps values inside a plain number table, so text must be numbers.
    """
    X = as_lightgbm_input(X, levels)
    for column in levels:
        X[column] = X[column].cat.codes.astype(float).replace(-1, np.nan)
    return X


def _from_numbers(values, levels):
    """The reverse of _as_numbers: a number table back to the model's input frame."""
    X = pd.DataFrame(values, columns=FEATURE_COLUMNS)
    for column, categories in levels.items():
        codes = X[column].fillna(-1).astype(int)          # -1 = missing
        X[column] = pd.Categorical.from_codes(codes, categories=categories)
    return X


def lightgbm_contributions(booster, levels, X_background, X, seed=SEED):
    """Interventional SHAP pushes for each row of X, on the log-odds scale.

    levels: the text values seen in training (model.category_levels on the training rows).
    Log-odds is the model's score before it becomes a probability, the same scale as
    logistic_contributions, so the two models can be compared directly.
    Returns (pushes, base): one column per feature; base + a row's pushes = its score.
    """
    def score(values):
        return booster.predict(_from_numbers(values, levels), raw_score=True)

    background = _as_numbers(X_background, levels)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.explainers.Permutation(score, masker, seed=seed)
    result = explainer(_as_numbers(X, levels).to_numpy(), silent=True)
    pushes = pd.DataFrame(result.values, columns=FEATURE_COLUMNS, index=X.index)
    return pushes, float(np.mean(result.base_values))


# ---------------------------------------------------------------------------
# Do the two models agree? Input by input, and by groups of related inputs.
# ---------------------------------------------------------------------------
# Our judgement call: inputs that measure the same kind of thing. LightGBM spreads credit
# across look-alikes (e.g. articles and active days over 7/28/90 days), so comparing single
# inputs alone would overstate the disagreement.
INPUT_GROUPS = {
    "reading activity": ["active_days_7d", "active_days_28d", "active_days_90d",
                         "articles_7d", "articles_28d", "articles_90d",
                         "days_since_last_active", "active_days_trend_28d", "sections_read_90d"],
    "newsletter and podcast habit": ["newsletter_opens_7d", "newsletter_opens_28d",
                                     "newsletter_opens_90d", "podcast_listens_7d",
                                     "podcast_listens_28d", "podcast_listens_90d"],
    "auto-renew": ["auto_renew_at_snapshot"],
    "plan": ["plan"],
    "price and promo": ["price_paid", "next_price_change_pct", "joined_on_promo",
                        "days_since_promo_end"],
    "tenure and channel": ["tenure_days", "history_days", "acquisition_channel"],
    "offers": ["offers_90d", "days_since_last_offer"],
    "reading mix (coarse sections, app use)": ["share_world_politics_90d", "share_business_90d",
                                               "share_science_tech_90d", "share_culture_90d",
                                               "share_lifestyle_90d", "share_society_90d",
                                               "share_sport_90d", "app_share_90d"],
}


def input_group(name):
    """The group an input belongs to."""
    for group, members in INPUT_GROUPS.items():
        if name in members:
            return group
    raise ValueError(f"Input not in any group: {name}")


def average_push(pushes):
    """Mean absolute push per column, largest first, with a rank (1 = largest)."""
    table = pushes.abs().mean().sort_values(ascending=False).rename("average_push").to_frame()
    table["rank"] = range(1, len(table) + 1)
    return table


def group_pushes(pushes):
    """Add up each row's pushes within each group of related inputs.

    Pushes add up exactly, so a group's push is the combined push of its inputs.
    """
    groups = [input_group(name) for name in pushes.columns]
    return pushes.T.groupby(groups).sum().T


def compare_drivers(logistic_pushes, lightgbm_pushes):
    """Side-by-side average push and rank for the two models, on the same rows.

    Returns (by_input, by_group). An input the logistic model does not use has no
    logistic value (NaN). Section shares appear here only as a global, coarse signal.
    """
    def side_by_side(logistic_table, lightgbm_table):
        both = logistic_table.add_suffix("_logistic").join(
            lightgbm_table.add_suffix("_lightgbm"), how="outer")
        return both.sort_values("rank_lightgbm")

    by_input = side_by_side(average_push(logistic_pushes), average_push(lightgbm_pushes))
    by_group = side_by_side(average_push(group_pushes(logistic_pushes)),
                            average_push(group_pushes(lightgbm_pushes)))
    return by_input, by_group


def top_n_overlap(by_table, n=5):
    """How many of the logistic model's top n are also in LightGBM's top n."""
    logistic_top = set(by_table.index[by_table["rank_logistic"] <= n])
    lightgbm_top = set(by_table.index[by_table["rank_lightgbm"] <= n])
    return len(logistic_top & lightgbm_top)


# ---------------------------------------------------------------------------
# Permutation importance: an independent cross-check of both rankings
# ---------------------------------------------------------------------------
# Shuffle an input (or a whole group) across rows, so it no longer lines up with the right
# subscriber, and see how much PR-AUC drops. PR-AUC (area under the precision-recall curve)
# measures how well the model puts lapsers near the top of the list. A big drop means the
# model relies on that input. It describes the model, not what causes lapse.
PERMUTATION_REPEATS = 10   # each shuffle is repeated; the spread shows how much luck matters


def lightgbm_risk(booster, levels, X):
    """LightGBM's raw risk score for each row (for ranking; the order is all PR-AUC uses)."""
    return booster.predict(as_lightgbm_input(X, levels))


def single_inputs(columns):
    """One shuffle set per input: {input: [input]}."""
    return {name: [name] for name in columns}


def grouped_inputs(columns):
    """One shuffle set per group of related inputs, keeping only the inputs in columns."""
    sets = {}
    for group, members in INPUT_GROUPS.items():
        used = [name for name in members if name in columns]
        if used:
            sets[group] = used
    return sets


def _shuffle(X, columns, order):
    """A copy of X with the given columns moved to the rows in order (all with the same order)."""
    shuffled = X.copy()
    for column in columns:   # one at a time, so every column keeps its own type
        shuffled[column] = X[column].to_numpy()[order]
    return shuffled


def permutation_importance(score, X, y, shuffle_sets, repeats=PERMUTATION_REPEATS, seed=SEED):
    """Drop in PR-AUC when each set of inputs is shuffled.

    score: a function X -> risk scores. shuffle_sets: {name: [columns]}, from single_inputs
    or grouped_inputs; columns in one set are shuffled together.
    Returns one row per set: the average drop over the repeats, the smallest and largest
    drop, and a rank (1 = largest average drop). The spread only shows shuffle luck, not
    the uncertainty from having one month (455 lapses) of validation rows.
    """
    rng = np.random.default_rng(seed)
    baseline = average_precision_score(y, score(X))
    rows = []
    for name, columns in shuffle_sets.items():
        drops = []
        for _ in range(repeats):
            order = rng.permutation(len(X))
            drops.append(baseline - average_precision_score(y, score(_shuffle(X, columns, order))))
        rows.append({"input": name, "pr_auc_drop": np.mean(drops),
                     "smallest_drop": np.min(drops), "largest_drop": np.max(drops)})
    table = pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False)
    table["rank"] = range(1, len(table) + 1)
    return table.set_index("input")


# ---------------------------------------------------------------------------
# How risk changes with each top driver, and three example subscribers
# ---------------------------------------------------------------------------
CURVE_BINS = 8                          # up to 8 equal-sized groups for a number input
EXAMPLE_POSITIONS = {"high": 0.99, "medium": 0.50, "low": 0.05}   # positions in the risk order


def load_calibrator(name="logistic", model_dir="artifacts/model"):
    """The frozen Platt calibrator for a model (turns raw scores into realistic risks)."""
    return joblib.load(Path(model_dir) / f"calibrator_{name}.joblib")


def logistic_probability(fitted, calibrator, X):
    """The logistic model's calibrated lapse risk for each row (0 to 1)."""
    return apply_calibrator(calibrator, logistic_scores(fitted, X))


def _driver_bins(values, bins=CURVE_BINS):
    """Group the rows by an input's value: each value for yes/no or text inputs, otherwise
    up to `bins` equal-sized groups (fewer when many rows share a value, e.g. 0 opens)."""
    if values.nunique() <= 2 or not pd.api.types.is_numeric_dtype(values):
        return values
    return pd.qcut(values, q=bins, duplicates="drop")


def driver_curve(probability, X, y, feature, bins=CURVE_BINS):
    """How lapse risk changes with one input, two ways, one row per group of values.

    actual_rate (with ci_low / ci_high, a 95% bootstrap range): the share who really lapsed.
        It mixes in everything else that differs between the groups.
    model_risk: the model's average risk when every row is given the group's typical
        (median) value and everything else is left as it is. This is the model's own view of
        the input on its own (often called partial dependence). It is still an association
        the model learned, not a cause.
    Rows where the input is missing are left out (e.g. the trend for new subscribers).
    probability: a function X -> calibrated lapse risk.
    """
    known = X[feature].notna()
    X, y = X[known], y[known]
    groups = _driver_bins(X[feature], bins)

    curve = rate_with_ci(y, groups).rename(columns={"rate": "actual_rate"})
    if pd.api.types.is_numeric_dtype(X[feature]):
        typical = X[feature].groupby(groups, observed=True, sort=True).median()
    else:
        typical = curve["group"]   # text input (plan): the value itself
    curve["typical_value"] = list(typical)

    model_risk = []
    for value in curve["typical_value"]:
        everyone = X.copy()
        everyone[feature] = value
        model_risk.append(probability(everyone).mean())
    curve["model_risk"] = model_risk
    curve.insert(0, "feature", feature)
    return curve


def pick_examples(risk, positions=EXAMPLE_POSITIONS):
    """The row at each position in the risk order (0.99 = riskier than 99% of rows).

    Picked by rank, not by hand, so anyone can reproduce the choice.
    Returns {label: row index}.
    """
    order = pd.Series(risk).sort_values(kind="stable").index
    return {label: order[round(share * (len(order) - 1))] for label, share in positions.items()}


def example_explanations(pushes, risk, X, examples, n=3):
    """Top reasons for each example subscriber, as one long table.

    pushes: logistic_contributions for the same rows; risk: their calibrated risk;
    examples: {label: row index} from pick_examples. Shows each reason's input, the
    subscriber's value, the push and whether it raises or lowers their risk. Audit columns
    and section shares are never shown (top_reasons drops them).
    """
    tables = []
    for label, row in examples.items():
        reasons = top_reasons(pushes.loc[row], n=n)
        reasons.insert(0, "example", label)
        reasons.insert(1, "risk", pd.Series(risk).loc[row])
        reasons.insert(3, "value", [X.loc[row, name] for name in reasons["input"]])
        tables.append(reasons)
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------------------
# The offer (confounding) demo
# ---------------------------------------------------------------------------
# The generator sent retention offers mostly to subscribers who already looked likely to
# leave, and gave the offer a real benefit: about 20% lower lapse risk for those who got it.
# Comparing offered with not-offered subscribers mixes up "who got it" with "what it did"
# (confounding). The demo compares three estimates of the offer's effect on lapse.
#
# The ground-truth file is read ONLY here, never by feature or model code, and none of its
# columns is ever a model input. Its auto_renew column is measured at expiry (after the
# snapshot), so it is renamed to make that impossible to miss.
TRUTH_COLUMNS = ["subscriber_id", "term_number", "offered", "offer_date", "p_lapse",
                 "p_lapse_no_offer", "auto_renew"]
RISK_GROUPS = 10   # equal-sized groups by the model's risk score (deciles)


def load_offer_truth(data_dir="data/processed"):
    """The generator's hidden record of each renewal: was it offered, and its true risks."""
    truth = pd.read_parquet(Path(data_dir) / "ground_truth" / "renewals.parquet",
                            columns=TRUTH_COLUMNS)
    return truth.rename(columns={"auto_renew": "auto_renew_at_expiry_truth"})


def offer_demo_rows(test_rows, predictions, truth):
    """The test rows with the logistic risk score and the true offer for their current renewal.

    test_rows: snapshot rows of the test months; predictions: the saved Phase 4 test
    predictions (no test row is scored again); truth: load_offer_truth.
    Each row's due term is one renewal, so the join is one to one.
    """
    keys = ["subscriber_id", "snapshot_date"]
    rows = test_rows[keys + ["term_number", "label", "auto_renew_at_snapshot"]].merge(
        predictions[keys + ["score_logistic"]], on=keys, how="inner", validate="one_to_one")
    rows = rows.merge(truth, on=["subscriber_id", "term_number"], how="left",
                      validate="one_to_one")
    if rows["offered"].isna().any():
        raise ValueError("Some test rows have no matching renewal in the ground truth")
    if len(rows) != len(test_rows):
        raise ValueError("Some test rows have no saved prediction")
    return rows


def risk_groups(score, n=RISK_GROUPS):
    """Equal-sized groups by risk score: 1 = lowest risk, n = highest."""
    return pd.qcut(score, q=n, labels=False) + 1


def naive_effect(label, offered):
    """Relative change in lapse rate, offered vs not offered (-0.2 = 20% lower)."""
    return label[offered].mean() / label[~offered].mean() - 1


def adjusted_effect(label, offered, group):
    """Relative change in lapse rate, comparing offered and not offered within risk groups.

    For each group, the offered subscribers' lapses are compared with what they would be at
    the not-offered rate of the same group; groups count by their number of offers. This
    answers "did the offer help the people who got it?". It only removes the part of the
    targeting that the risk score can see.
    """
    observed, expected = 0.0, 0.0
    for value in np.unique(group):
        in_group = group == value
        got_offer, no_offer = in_group & offered, in_group & ~offered
        if got_offer.sum() == 0 or no_offer.sum() == 0:
            continue   # nothing to compare in this group
        observed += label[got_offer].sum()
        expected += got_offer.sum() * label[no_offer].mean()
    return observed / expected - 1


def planted_effect(p_lapse, p_lapse_no_offer, offered):
    """The true effect for the offered rows, from the generator's own risks (no noise)."""
    return p_lapse[offered].mean() / p_lapse_no_offer[offered].mean() - 1


def offer_effects(rows, n_groups=RISK_GROUPS):
    """The three estimates side by side, with 95% likely ranges for the two from data.

    Ranges resample whole subscribers (some appear in both test months), as in Phase 4.
    """
    label = rows["label"].to_numpy(dtype=float)
    offered = rows["offered"].to_numpy(dtype=bool)
    group = risk_groups(rows["score_logistic"], n_groups).to_numpy()
    subscribers = rows["subscriber_id"].to_numpy()

    naive = naive_effect(label, offered)
    naive_range = bootstrap_ci(naive_effect, [label, offered], groups=subscribers)
    adjusted = adjusted_effect(label, offered, group)
    adjusted_range = bootstrap_ci(adjusted_effect, [label, offered, group], groups=subscribers)
    truth = planted_effect(rows["p_lapse"].to_numpy(), rows["p_lapse_no_offer"].to_numpy(),
                           offered)
    return pd.DataFrame([
        {"estimate": "naive: offered vs not offered", "relative_change": naive,
         "ci_low": naive_range[0], "ci_high": naive_range[1]},
        {"estimate": f"adjusted: within {n_groups} risk groups", "relative_change": adjusted,
         "ci_low": adjusted_range[0], "ci_high": adjusted_range[1]},
        {"estimate": "planted truth (generator)", "relative_change": truth,
         "ci_low": np.nan, "ci_high": np.nan},
    ])


def offers_by_risk_group(rows, n_groups=RISK_GROUPS):
    """Per risk group: rows, share offered, and lapse rate with and without an offer."""
    rows = rows.assign(risk_group=risk_groups(rows["score_logistic"], n_groups))
    table = rows.groupby("risk_group").agg(
        rows=("label", "size"),
        offered=("offered", "sum"),
        share_offered=("offered", "mean"))
    table["lapse_offered"] = rows[rows["offered"]].groupby("risk_group")["label"].mean()
    table["lapse_not_offered"] = rows[~rows["offered"]].groupby("risk_group")["label"].mean()
    return table


def offer_lookahead_counts(rows):
    """Rows where offer targeting used something the snapshot could not see.

    The generator decided offers using auto-renew status at expiry, which can differ from
    auto-renew at the snapshot. Counts rows where it changed in between (the risk score
    cannot see the change), how many of those were offered, and how many had the offer
    dated before the snapshot (the narrower count in the Phase 2 leakage review, N1).
    """
    changed = (rows["auto_renew_at_expiry_truth"].astype(int)
               != rows["auto_renew_at_snapshot"].astype(int))
    offered_before = rows["offered"] & (rows["offer_date"] < rows["snapshot_date"])
    return {"rows": len(rows),
            "auto_renew_changed_after_snapshot": int(changed.sum()),
            "changed_and_offered": int((changed & rows["offered"]).sum()),
            "changed_and_offered_before_snapshot": int((changed & offered_before).sum())}
