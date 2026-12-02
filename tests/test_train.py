"""Tests for the training entry point (src/train.py) and saving evaluation results."""

import json

import numpy as np
import pandas as pd
import pytest

from churn.evaluate import _plain
from churn.features import FEATURE_COLUMNS, LABEL_COLUMN
from train import check_frozen, freeze_validation, model_inputs, predictions_checksum


def test_model_inputs_are_exactly_feature_columns():
    table = pd.DataFrame({column: [0.0, 1.0] for column in FEATURE_COLUMNS})
    table[LABEL_COLUMN] = [0, 1]
    table["country"] = ["UK", "US"]          # audit column: must never reach a model
    table["term_number"] = [3, 4]
    X, y = model_inputs(table)
    assert list(X.columns) == FEATURE_COLUMNS
    assert y.tolist() == [0, 1]


def test_results_with_numpy_numbers_can_be_saved_as_json():
    result = {"pr_auc": np.float64(0.1), "lift_at_k": {"5%": np.float64(2.5)}, "rows": np.int64(10),
              "pr_auc_ci": [np.float64(0.05), np.float64(0.15)]}
    assert json.loads(json.dumps(_plain(result))) == {
        "pr_auc": 0.1, "lift_at_k": {"5%": 2.5}, "rows": 10, "pr_auc_ci": [0.05, 0.15]}


def _toy_predictions():
    return pd.DataFrame({"subscriber_id": ["a", "b", "c", "d"], "label": [0, 1, 0, 0],
                         "score_rule": [1.0, 5.0, 2.0, 2.0], "score_model": [0.1, 0.9, 0.3, 0.2]})


def test_frozen_validation_run_must_be_reproduced_before_test(tmp_path):
    predictions = _toy_predictions()
    frozen = freeze_validation(predictions, {"rule": {}, "model": {}}, tmp_path)
    assert check_frozen(predictions.copy(), tmp_path)["checksum"] == frozen["checksum"]
    changed = predictions.copy()
    changed.loc[0, "score_model"] = 0.11          # a retrained model scoring differently
    with pytest.raises(ValueError, match="not the reviewed one"):
        check_frozen(changed, tmp_path)


def test_test_cannot_be_scored_without_a_frozen_run(tmp_path):
    with pytest.raises(ValueError, match="without --score-test first"):
        check_frozen(_toy_predictions(), tmp_path)


def test_checksum_depends_on_content_not_on_the_object():
    assert predictions_checksum(_toy_predictions()) == predictions_checksum(_toy_predictions())
