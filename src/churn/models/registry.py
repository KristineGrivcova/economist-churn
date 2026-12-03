"""Which models the pipeline trains, by name. To add a model: write its class, add one line.

The order is the column order in the predictions files (and so part of the validation
fingerprint): the two rules first, then the two models.
"""

from churn.config import SEED
from churn.data.features import BASE_FEATURES, FeatureSet
from churn.models.base import ChurnModel
from churn.models.lightgbm_model import LightGBMModel
from churn.models.logistic import LogisticModel
from churn.models.rules import PlanRule, RecencyRule

MODELS = {
    "recency_rule": RecencyRule,
    "plan_rule": PlanRule,
    "logistic": LogisticModel,
    "lightgbm": LightGBMModel,
}


def build_models(names=tuple(MODELS), features: FeatureSet = BASE_FEATURES,
                 seed: int = SEED) -> dict:
    """{name: unfitted model} for the given names, in registry order."""
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise KeyError(f"Unknown models: {unknown}; known: {list(MODELS)}")
    return {name: MODELS[name](features=features, seed=seed) for name in MODELS if name in names}


def model_class(name: str) -> type[ChurnModel]:
    """The class registered under `name`."""
    return MODELS[name]
