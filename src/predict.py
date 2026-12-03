"""Score renewal-due subscribers with the saved model (batch prediction entry point).

Runs locally by default; the same script could run as a SageMaker Batch Transform or
Processing step, with paths given as --<setting> flags (see churn/config.py). The model is
loaded as saved by `make train`; nothing is refitted. The work itself is
churn/pipeline/prediction.py:

    PYTHONPATH=src python src/predict.py                              # latest snapshot
    PYTHONPATH=src python src/predict.py --snapshot-date 2025-10-01   # another month
"""

from churn.pipeline.prediction import main

if __name__ == "__main__":
    main()
