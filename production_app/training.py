"""Create the model, combine it with preprocessing, and fit it on training data."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger
from production_app.preprocessing import build_preprocessor

logger = get_logger(__name__)


def build_model(random_seed: int, max_iter: int) -> LogisticRegression:
    """Create the classifier: a simple, fast and interpretable Logistic Regression."""
    return LogisticRegression(max_iter=max_iter, random_state=random_seed)


def build_pipeline(random_seed: int, max_iter: int) -> Pipeline:
    """Chain preprocessing and model so they are always used together."""
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor()),
            ("model", build_model(random_seed, max_iter)),
        ]
    )


def train_pipeline(
    pipeline: Pipeline, x_train: pd.DataFrame, y_train: pd.Series
) -> Pipeline:
    """Fit the whole pipeline (preprocessing + model) on the training data only."""
    logger.info("Training started on %d rows", len(x_train))
    pipeline.fit(x_train, y_train)
    logger.info("Training finished")
    return pipeline
