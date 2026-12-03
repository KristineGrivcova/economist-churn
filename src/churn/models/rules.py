"""The two "no model" baselines: simple rules that only rank subscribers.

decision log: "Simple-rule baseline" and "Second rule baseline (plan-aware)".
"""

import numpy as np
import pandas as pd

from churn.models.base import ChurnModel

# The rule's tie-break term (28 - active days) is at most 28, so multiplying days since
# last read by 100 keeps the days the main ordering; the tie-break only splits equal days.
TIE_BREAK_SCALE = 100


def recency_rule_scores(X):
    """Risk scores for the "no model" baseline (decision log: "Simple-rule baseline").

    Rank by days since the subscriber last read anything (longer = riskier); among equal
    days, fewer active days in the last 28 ranks as riskier. Higher score = riskier.
    The scores only order subscribers; they are not probabilities.
    """
    days_since_read = X["days_since_last_active"].to_numpy(dtype=float)
    inactive_days = 28 - X["active_days_28d"].to_numpy(dtype=float)
    return days_since_read * TIE_BREAK_SCALE + inactive_days


# The recency score is below 10,000 (at most 91 x 100 + 28), so these weights keep the
# order: annual before monthly, then auto-renew off before on, then the recency score.
ANNUAL_WEIGHT = 1_000_000
AUTO_RENEW_OFF_WEIGHT = 100_000


def plan_rule_scores(X):
    """Second "no model" baseline (decision log: "Second rule baseline (plan-aware)").

    Annual subscribers due for renewal first, then those with auto-renew off, then by the
    recency rule. Uses only contract fields a team already has, plus days since last read.
    Note: shaped after looking at validation, using plan and auto-renew effects from the EDA.
    Higher score = riskier; the scores only order subscribers.
    """
    annual = (X["plan"] == "annual").to_numpy(dtype=float)
    auto_renew_off = 1 - X["auto_renew_at_snapshot"].to_numpy(dtype=float)
    return (annual * ANNUAL_WEIGHT + auto_renew_off * AUTO_RENEW_OFF_WEIGHT
            + recency_rule_scores(X))


class RecencyRule(ChurnModel):
    """Rank by days since the last read; nothing to fit, no probabilities."""

    name = "recency_rule"
    has_probability = False

    def _fit(self, X_train, y_train, X_val, y_val) -> None:
        pass

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return recency_rule_scores(X)


class PlanRule(ChurnModel):
    """Annual first, then auto-renew off, then the recency rule; nothing to fit."""

    name = "plan_rule"
    has_probability = False

    def _fit(self, X_train, y_train, X_val, y_val) -> None:
        pass

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        return plan_rule_scores(X)
