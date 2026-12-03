"""Aggregate summaries for the Phase 6 notebook: what the content columns carry, what the
content model leans on, and the saved comparison results. Aggregate only; never per person.
"""

import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LinearRegression

from churn.data.content import CONTENT_COLUMNS
from churn.data.features import FEATURE_COLUMNS

SHARE_COLUMNS = [c for c in FEATURE_COLUMNS if c.startswith("share_")]


def explained_by_shares(table, components=CONTENT_COLUMNS, shares=SHARE_COLUMNS):
    """How much of each content component the 7 section shares already explain.

    R² of a straight-line fit of the component on the shares (1 = fully explained, so the
    component only repeats section information; 0 = unrelated to sections). Rows with any
    missing value are left out. Aggregate only.
    """
    rows = table[components + shares].dropna()
    results = []
    for component in components:
        fit = LinearRegression().fit(rows[shares], rows[component])
        results.append({"component": component, "r2_from_shares": fit.score(rows[shares], rows[component])})
    return pd.DataFrame(results)


def gain_shares(model_path):
    """Share of the model's total split gain per input, largest first.

    Split gain = how much each input improved the trees' fit in training; it shows what
    the model leans on, not cause and effect.
    """
    booster = lgb.Booster(model_file=str(model_path))
    gain = pd.Series(booster.feature_importance("gain"), index=booster.feature_name())
    return (gain / gain.sum()).sort_values(ascending=False)


def load_comparison(out="artifacts/content", result_file="docs/checks/content_result.json"):
    """Validation and test results in two tidy tables: per-model metrics and paired differences."""
    out = Path(out)
    test = json.loads(Path(result_file).read_text())
    per_split = {
        "validation": (json.loads((out / "metrics_validation.json").read_text()),
                       pd.read_csv(out / "comparison_validation.csv")),
        "test": (test["metrics"], pd.DataFrame(test["comparison"])),
    }
    metrics, differences = [], []
    for split, (split_metrics, comparison) in per_split.items():
        for m in split_metrics:
            metrics.append({
                "split": split, "model": m["model"], "rows": m["rows"], "base_rate": m["base_rate"],
                "pr_auc": m["pr_auc"], "pr_auc_low": m["pr_auc_ci"][0], "pr_auc_high": m["pr_auc_ci"][1],
                "precision_at_5%": m["precision_at_k"]["5%"], "lift_at_5%": m["lift_at_k"]["5%"],
            })
        differences.append(comparison.assign(split=split))
    return pd.DataFrame(metrics), pd.concat(differences, ignore_index=True), test["rule_applied"]
