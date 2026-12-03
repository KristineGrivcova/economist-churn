"""Train the churn models and write their predictions (SageMaker-compatible entry point).

Runs locally by default. On SageMaker the same script reads its paths from the standard
environment variables (SM_CHANNEL_TRAINING, SM_MODEL_DIR, SM_OUTPUT_DATA_DIR); any
--<setting> flag overrides both (see churn/config.py). The work itself is the
TrainingPipeline (churn/pipeline/training.py):

    PYTHONPATH=src python src/train.py               # validate: fit, calibrate, freeze validation
    PYTHONPATH=src python src/train.py --score-test  # refit, check the freeze, score test once
"""

import argparse

from churn.config import add_config_arguments, config_from_args
from churn.pipeline.training import TrainingPipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train churn models and write predictions.")
    add_config_arguments(parser)
    parser.add_argument("--score-test", action="store_true",
                        help="refit, check the frozen validation run, then score test (once)")
    parser.add_argument("--force-refreeze", action="store_true",
                        help="let validate freeze a model that differs from the committed freeze "
                             "(a deliberate second look at test; disclose it)")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    mode = "score-test" if args.score_test else "validate"
    TrainingPipeline(config_from_args(args)).run(mode, force_refreeze=args.force_refreeze)


if __name__ == "__main__":
    main()
