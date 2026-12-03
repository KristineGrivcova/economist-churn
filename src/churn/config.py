"""Pipeline settings in one place (decision log: "Phase 6b config").

Two kinds of setting:
- Fixed definitions (module constants below): the seed, the agreed split, the 60-day gap
  and the 90-day look-back. They define the analysis. The gap is never configurable (labels
  need 60 days to be known), and the look-back is part of the feature names (e.g.
  `articles_90d`), so neither is a run-time option.
- Run settings (`PipelineConfig`): where data and outputs live, plus the seed and split
  dates, which a run may override (the split must still keep 60-day gaps). Defaults are today's values; SageMaker environment variables
  override the defaults, and command-line flags override both.
"""

import argparse
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

import pandas as pd

SEED = 42
MIN_GAP_DAYS = 60     # labels take up to 60 days to be known (decision log: "Phase 4 split")
LOOKBACK_DAYS = 90    # longest feature window; also the window for section shares
SPLIT_DATES = {       # decision log: "Phase 4 split"; gap months Jul and Sep belong to no period
    "train": pd.to_datetime(["2025-04-01", "2025-05-01", "2025-06-01"]),
    "validation": pd.to_datetime(["2025-08-01"]),
    "test": pd.to_datetime(["2025-10-01", "2025-11-01"]),
}

# Standard SageMaker training-job variables, mapped to the setting they override.
SAGEMAKER_ENV = {
    "snapshots_dir": "SM_CHANNEL_TRAINING",
    "model_dir": "SM_MODEL_DIR",
    "output_dir": "SM_OUTPUT_DATA_DIR",
}


@dataclass(frozen=True)
class PipelineConfig:
    """Where every input and output lives, and the seed and split for this run."""

    processed_dir: Path = Path("data/processed")      # generator output
    news_dir: Path = Path("data/raw/news")            # optional News Category file
    snapshots_dir: Path = Path("data/snapshots")      # snapshot table with features
    content_cache_dir: Path = Path("data/content")    # cached headline embeddings
    model_dir: Path = Path("artifacts/model")
    output_dir: Path = Path("artifacts/output")
    content_dir: Path = Path("artifacts/content")
    predictions_dir: Path = Path("artifacts/predictions")   # make predict: ranked risk lists
    figures_dir: Path = Path("docs/figures")                    # committed (test) charts
    validation_figures_dir: Path = Path("artifacts/figures")    # validation charts, not committed
    checks_dir: Path = Path("docs/checks")
    seed: int = SEED
    split_dates: dict = field(default_factory=lambda: dict(SPLIT_DATES))

    @property
    def snapshots_file(self) -> Path:
        return self.snapshots_dir / "snapshots.parquet"

    @classmethod
    def from_env(cls, environ=None, **overrides) -> "PipelineConfig":
        """Defaults, then SageMaker environment variables, then explicit overrides."""
        environ = os.environ if environ is None else environ
        settings = {name: Path(environ[var]) for name, var in SAGEMAKER_ENV.items() if var in environ}
        settings.update(overrides)
        return cls(**settings)


PATH_SETTINGS = [f.name for f in fields(PipelineConfig) if f.type is Path]


def add_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add one optional flag per path setting (e.g. --model-dir) and --seed."""
    for name in PATH_SETTINGS:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def config_from_args(args: argparse.Namespace, environ=None) -> PipelineConfig:
    """PipelineConfig from defaults, environment variables and the flags that were given."""
    given = {name: getattr(args, name) for name in [*PATH_SETTINGS, "seed"]
             if getattr(args, name, None) is not None}
    return PipelineConfig.from_env(environ, **given)
