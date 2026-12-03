"""Phase 6: LightGBM with section shares vs LightGBM with section shares + headline embeddings.

Offline comparison only (decision log: "Phase 6 privacy"). The Phase 4 models in
artifacts/model/ are frozen and untouched: this module refits nothing there and writes
only to artifacts/content/. The embeddings model goes through exactly the same steps as
the Phase 4 LightGBM (same split, 12 settings, early stopping on validation, seed); the
only difference is its 16 extra input columns (decision log: "Phase 6 settings").

Run with `make content` (needs requirements-content.txt and the News Category file).
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LinearRegression

from churn.content import article_embeddings
from churn.content_features import (
    CONTENT_COLUMNS,
    content_components,
    fit_content_pca,
    reading_profiles,
)
from churn.evaluate import compare_models, evaluate_model
from churn.features import FEATURE_COLUMNS, LABEL_COLUMN, get_xy
from churn.model import fit_lightgbm, lightgbm_scores
from churn.split import SPLIT_DATES, time_split

CONTENT_INPUTS = FEATURE_COLUMNS + CONTENT_COLUMNS
KEY_COLUMNS = ["subscriber_id", "snapshot_date", LABEL_COLUMN]
CONTENT_MODEL = "lightgbm_content"
PHASE4_MODEL = "lightgbm"

# Written to docs/checks/content_rule.json before test is scored (decision log:
# "Phase 6 rows: test decides, rule fixed before scoring").
ADOPTION_RULE = {
    "comparison": f"{CONTENT_MODEL} - {PHASE4_MODEL}",
    "metric": "pr_auc",
    "min_gain": 0.01,
    "range": "paired 95% bootstrap range (1,000 draws, seed 42, whole subscribers) must exclude zero",
    "decided_on": "test (Oct-Nov 2025); validation (Aug) reported too",
    "privacy_review_passes": False,
    "privacy_reason": ("Offline comparison only (decision log: 'Phase 6 privacy'): headline "
                       "embeddings are a finer reading profile than coarse sections, so production "
                       "use would fail the CLAUDE.md coarse-section rule."),
}
RULE_FILE = Path("docs/checks/content_rule.json")


def add_content_features(table, data_dir, cache_dir):
    """The snapshot table plus the 16 content columns (PCA fitted on training rows only).

    Returns (table_with_content, pca, n_reads).
    """
    data_dir = Path(data_dir)
    articles = pd.read_parquet(data_dir / "articles.parquet")
    article_ids, vectors = article_embeddings(articles, cache_dir)
    reads = pd.read_parquet(data_dir / "reads.parquet")

    profiles, n_reads = reading_profiles(reads, article_ids, vectors,
                                         table[["subscriber_id", "snapshot_date"]])
    train_rows = table["snapshot_date"].isin(SPLIT_DATES["train"]).to_numpy()
    pca = fit_content_pca(profiles[train_rows])
    components = content_components(pca, profiles, index=table.index)
    return pd.concat([table, components], axis=1), pca, n_reads


def content_inputs(part):
    """X (the 34 Phase 4 features + 16 content columns, in that order) and y."""
    X, y = get_xy(part)
    X = pd.concat([X, part[CONTENT_COLUMNS]], axis=1)
    if list(X.columns) != CONTENT_INPUTS:
        raise ValueError("Content model inputs are not exactly FEATURE_COLUMNS + CONTENT_COLUMNS")
    return X, y


def fit_content_model(parts):
    """LightGBM with content columns: same 12 settings and early stopping as Phase 4."""
    X_train, y_train = content_inputs(parts["train"])
    X_val, y_val = content_inputs(parts["validation"])
    return fit_lightgbm(X_train, y_train, X_val, y_val)


def content_predictions(part, fitted):
    """Keys, label and the content model's raw score (used for ranking) for one split."""
    X, _ = content_inputs(part)
    predictions = part[KEY_COLUMNS].copy()
    predictions[f"score_{CONTENT_MODEL}"] = lightgbm_scores(fitted, X)
    return predictions


def predictions_fingerprint(predictions):
    """A fingerprint of the predictions' content: it changes if any row or score changes."""
    row_hashes = pd.util.hash_pandas_object(predictions, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def write_rule(validation_predictions, path=RULE_FILE):
    """Write the adoption rule and the validation fingerprint, before test is scored.

    If the file already holds the same rule and fingerprint, it is left as it is, so its
    "written_at" keeps showing when the rule was first fixed.
    """
    fingerprint = predictions_fingerprint(validation_predictions)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["rule"] == ADOPTION_RULE and saved["validation_fingerprint"] == fingerprint:
            return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "rule": ADOPTION_RULE,
        "validation_fingerprint": fingerprint,
        "written_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2) + "\n")


def check_rule(validation_predictions, path=RULE_FILE):
    """Refuse to score test unless the rule file exists and the model is unchanged.

    The refitted model must give exactly the validation scores recorded with the rule, and
    the rule in the file must be the rule in this code.
    """
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the validation pass first (writes the rule).")
    saved = json.loads(path.read_text())
    if saved["rule"] != ADOPTION_RULE:
        raise SystemExit("The adoption rule in the code differs from the rule written before test.")
    if saved["validation_fingerprint"] != predictions_fingerprint(validation_predictions):
        raise SystemExit("The content model changed since the rule was written; not scoring test.")
    return saved


def paired_comparison(content_preds, phase4_preds):
    """churn-eval metrics for both models and their paired difference, on the same rows.

    `phase4_preds` are the saved Phase 4 predictions (artifacts/output/), so the frozen
    LightGBM is used as it is. Ranking metrics only: the content model has no calibrator.
    Returns (metrics, comparison): one dict per model, and compare_models' table.
    """
    rows = content_preds.merge(
        phase4_preds[["subscriber_id", "snapshot_date", LABEL_COLUMN, f"score_{PHASE4_MODEL}"]],
        on=["subscriber_id", "snapshot_date"], how="inner", validate="one_to_one",
        suffixes=("", "_phase4"))
    if len(rows) != len(content_preds) or len(rows) != len(phase4_preds):
        raise ValueError("The content and Phase 4 predictions cover different rows")
    if not (rows[LABEL_COLUMN] == rows[f"{LABEL_COLUMN}_phase4"]).all():
        raise ValueError("Labels differ between the content and Phase 4 predictions")

    y, groups = rows[LABEL_COLUMN], rows["subscriber_id"]
    metrics = [evaluate_model(y, rows[f"score_{name}"], name, groups=groups)
               for name in (CONTENT_MODEL, PHASE4_MODEL)]
    comparison = compare_models(y, rows[f"score_{CONTENT_MODEL}"], rows[f"score_{PHASE4_MODEL}"],
                                CONTENT_MODEL, PHASE4_MODEL, groups=groups)
    return metrics, comparison


def apply_rule(comparison, rule=ADOPTION_RULE):
    """Apply the adoption rule as written: every condition must hold."""
    row = comparison[comparison["metric"] == rule["metric"]].iloc[0]
    checks = {
        "gain": float(row["difference"]),
        "gain_at_least_min": bool(row["difference"] >= rule["min_gain"]),
        "range": [float(row["ci_low"]), float(row["ci_high"])],
        "range_excludes_zero_and_positive": bool(row["ci_low"] > 0),
        "privacy_review_passes": rule["privacy_review_passes"],
    }
    checks["adopt"] = (checks["gain_at_least_min"] and checks["range_excludes_zero_and_positive"]
                       and checks["privacy_review_passes"])
    return checks


def print_summary(split, metrics, comparison):
    """Compact churn-eval table and the paired differences."""
    print(f"\n{split}: model | base rate | PR-AUC [range] | P@5% [range] | lift@5%")
    for m in metrics:
        print(f"  {m['model']:17s} | {m['base_rate']:.3f} | {m['pr_auc']:.3f} "
              f"[{m['pr_auc_ci'][0]:.3f}-{m['pr_auc_ci'][1]:.3f}] | "
              f"{m['precision_at_k']['5%']:.3f} [{m['precision_at_headline_ci'][0]:.3f}-"
              f"{m['precision_at_headline_ci'][1]:.3f}] | {m['lift_at_k']['5%']:.1f}")
    for row in comparison.itertuples():
        print(f"  {row.comparison} {row.metric}: {row.difference:+.4f} "
              f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}] excludes zero: {row.excludes_zero}")


def save_comparison(split, metrics, comparison, out, checks=None):
    """Save metrics and the paired table under artifacts/content/ (and the result in docs/checks/)."""
    comparison.to_csv(out / f"comparison_{split}.csv", index=False)
    (out / f"metrics_{split}.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n")
    if checks is not None:
        result = {"split": split, "metrics": metrics,
                  "comparison": comparison.to_dict("records"), "rule_applied": checks}
        Path("docs/checks/content_result.json").write_text(
            json.dumps(result, indent=2, default=float) + "\n")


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


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshots", default="data/snapshots")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--cache", default="data/content")
    parser.add_argument("--out", default="artifacts/content")
    parser.add_argument("--phase4", default="artifacts/output",
                        help="folder with the frozen Phase 4 predictions")
    parser.add_argument("--score-test", action="store_true",
                        help="score test (only after the validation pass wrote the rule)")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table = pd.read_parquet(Path(args.snapshots) / "snapshots.parquet")
    table, pca, _ = add_content_features(table, args.data, args.cache)
    print(f"Content features: {len(CONTENT_COLUMNS)} PCA components keep "
          f"{pca.explained_variance_ratio_.sum():.0%} of the variation (fitted on training rows)")
    parts = time_split(table)

    fitted, tuning = fit_content_model(parts)
    tuning.to_csv(out / "lightgbm_content_tuning.csv", index=False)
    fitted["model"].booster_.save_model(str(out / "lightgbm_content.txt"))
    best = tuning.loc[tuning["validation_pr_auc"].idxmax()]
    print(f"LightGBM + content: best of {len(tuning)} settings has {int(best['trees'])} trees, "
          f"validation PR-AUC {best['validation_pr_auc']:.3f}")

    validation = content_predictions(parts["validation"], fitted)
    validation.to_parquet(out / "predictions_validation.parquet")
    phase4 = Path(args.phase4)
    metrics, comparison = paired_comparison(
        validation, pd.read_parquet(phase4 / "predictions_validation.parquet"))
    save_comparison("validation", metrics, comparison, out)
    print_summary("Validation (flattering: used for early stopping and choosing settings)",
                  metrics, comparison)

    if not args.score_test:
        write_rule(validation)
        print(f"\nAdoption rule and validation fingerprint written to {RULE_FILE}; test not scored.")
        return

    saved = check_rule(validation)
    print(f"\nRule file checked (written {saved['written_at']}); scoring test once.")
    test = content_predictions(parts["test"], fitted)
    test.to_parquet(out / "predictions_test.parquet")
    metrics, comparison = paired_comparison(test, pd.read_parquet(phase4 / "predictions_test.parquet"))
    checks = apply_rule(comparison)
    save_comparison("test", metrics, comparison, out, checks)
    print_summary("Test", metrics, comparison)
    print(f"Rule applied: {checks}")


if __name__ == "__main__":
    main()
