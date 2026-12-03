"""Tests for the training pipeline (churn/pipeline/training.py) and the train.py entry point."""

from pathlib import Path

import pandas as pd
import pytest
from conftest import make_snapshot_table

from churn.config import PipelineConfig
from churn.pipeline.training import (
    TrainingPipeline,
    check_frozen,
    freeze_validation,
    predictions_checksum,
)
from train import parse_args


def _toy_predictions():
    return pd.DataFrame({"subscriber_id": ["a", "b", "c", "d"], "label": [0, 1, 0, 0],
                         "score_rule": [1.0, 5.0, 2.0, 2.0], "score_model": [0.1, 0.9, 0.3, 0.2]})


def test_frozen_validation_run_must_be_reproduced_before_test(tmp_path):
    predictions = _toy_predictions()
    frozen = freeze_validation(predictions, ["rule", "model"], tmp_path)
    assert check_frozen(predictions.copy(), tmp_path)["checksum"] == frozen["checksum"]
    changed = predictions.copy()
    changed.loc[0, "score_model"] = 0.11          # a retrained model scoring differently
    with pytest.raises(ValueError, match="not the reviewed one"):
        check_frozen(changed, tmp_path)


def test_test_cannot_be_scored_without_a_frozen_run(tmp_path):
    with pytest.raises(ValueError, match="'validate' mode first"):
        check_frozen(_toy_predictions(), tmp_path)


def test_checksum_depends_on_content_not_on_the_object():
    assert predictions_checksum(_toy_predictions()) == predictions_checksum(_toy_predictions())


# ---------------------------------------------------------------------------
# The pipeline end to end (the two rules only, so it runs in a moment)
# ---------------------------------------------------------------------------
def _config(tmp_path, **overrides):
    return PipelineConfig(snapshots_dir=tmp_path / "snapshots", model_dir=tmp_path / "model",
                          output_dir=tmp_path / "output", checks_dir=tmp_path / "checks", **overrides)


def _write_table(config, table):
    config.snapshots_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.snapshots_file, index=False)


RULES = ("recency_rule", "plan_rule")


def test_pipeline_two_runs_freeze_then_score_test_once(tmp_path):
    config = _config(tmp_path)
    _write_table(config, make_snapshot_table())

    with pytest.raises(ValueError, match="'validate' mode first"):
        TrainingPipeline(config, RULES).run("score-test")     # nothing frozen yet

    info = TrainingPipeline(config, RULES).run("validate")
    assert (config.model_dir / "frozen_validation.json").exists()
    assert (config.output_dir / "predictions_validation.parquet").exists()
    assert not (config.output_dir / "predictions_test.parquet").exists()
    assert info["test_scored"] is False and list(info["models"]) == list(RULES)

    info = TrainingPipeline(config, RULES).run("score-test")
    test = pd.read_parquet(config.output_dir / "predictions_test.parquet")
    assert info["test_scored"] is True
    assert list(test.columns[-2:]) == ["score_recency_rule", "score_plan_rule"]
    assert "country" in test.columns                          # kept for fairness reports only


def test_pipeline_refuses_test_if_the_model_changed_since_the_freeze(tmp_path):
    config = _config(tmp_path)
    table = make_snapshot_table()
    _write_table(config, table)
    TrainingPipeline(config, RULES).run("validate")

    in_validation = table["snapshot_date"] == pd.Timestamp("2025-08-01")
    table.loc[in_validation, "days_since_last_active"] += 10   # different validation scores
    _write_table(config, table)
    with pytest.raises(ValueError, match="not the reviewed one"):
        TrainingPipeline(config, RULES).run("score-test")
    assert not (config.output_dir / "predictions_test.parquet").exists()


def test_pipeline_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="mode must be one of"):
        TrainingPipeline().run("score-everything")


def test_entry_point_flags():
    args = parse_args(["--score-test", "--model-dir", "elsewhere"])
    assert args.score_test is True and args.model_dir == Path("elsewhere")
    assert parse_args([]).score_test is False


def test_score_test_refuses_changed_test_dates_after_the_freeze(tmp_path):
    config = _config(tmp_path)
    _write_table(config, make_snapshot_table())
    TrainingPipeline(config, RULES).run("validate")
    november_only = dict(config.split_dates, test=pd.to_datetime(["2025-11-01"]))
    with pytest.raises(ValueError, match="settings differ"):
        TrainingPipeline(_config(tmp_path, split_dates=november_only), RULES).run("score-test")


def test_committed_freeze_blocks_a_different_model_unless_forced(tmp_path):
    config = _config(tmp_path)
    table = make_snapshot_table()
    _write_table(config, table)
    TrainingPipeline(config, RULES).run("validate")
    config.checks_dir.mkdir()
    (config.checks_dir / "frozen_validation.json").write_text(
        (config.model_dir / "frozen_validation.json").read_text())   # test was scored with this

    in_validation = table["snapshot_date"] == pd.Timestamp("2025-08-01")
    table.loc[in_validation, "days_since_last_active"] += 10       # a different model's scores
    _write_table(config, table)
    with pytest.raises(ValueError, match="committed freeze"):
        TrainingPipeline(config, RULES).run("validate")
    TrainingPipeline(config, RULES).run("validate", force_refreeze=True)   # deliberate override
    with pytest.raises(ValueError, match="committed freeze"):
        TrainingPipeline(config, RULES).run("score-test")                 # still never tested


def test_a_refused_run_leaves_the_saved_models_untouched(tmp_path):
    config = _config(tmp_path)
    _write_table(config, make_snapshot_table(rows_per_month=40))
    TrainingPipeline(config, ("logistic",)).run("validate")
    saved = (config.model_dir / "logistic.joblib").read_bytes()
    with pytest.raises(ValueError):
        TrainingPipeline(_config(tmp_path, seed=7), ("logistic",)).run("score-test")
    assert (config.model_dir / "logistic.joblib").read_bytes() == saved
