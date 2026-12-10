"""Orchestrate the training and prediction workflows by calling the other modules."""

from pathlib import Path

import pandas as pd

from production_app.config import Settings
from production_app.data import (
    CLASS_NAMES,
    load_dataset,
    load_samples_from_csv,
    split_data,
    summarize_dataset,
)
from production_app.evaluation import evaluate_model
from production_app.logging_config import get_logger
from production_app.model_service import load_model, predict, save_model
from production_app.training import build_pipeline, train_pipeline

logger = get_logger(__name__)


def run_training(settings: Settings) -> dict[str, float]:
    """Load -> inspect -> split -> fit -> evaluate -> save. Returns the test metrics."""
    logger.info("Training workflow started (env=%s)", settings.app_env)
    features, labels = load_dataset()
    summarize_dataset(features, labels)
    x_train, x_test, y_train, y_test = split_data(
        features, labels, settings.test_size, settings.random_seed
    )

    pipeline = build_pipeline(settings.random_seed, settings.max_iter)
    train_pipeline(pipeline, x_train, y_train)
    metrics = evaluate_model(pipeline, x_test, y_test, CLASS_NAMES)
    save_model(pipeline, settings.model_path)

    logger.info("Training workflow finished")
    return metrics


def get_demo_samples(settings: Settings, n_samples: int) -> pd.DataFrame:
    """Take a few rows from the test split (rows the model never trained on)."""
    features, labels = load_dataset()
    _, x_test, _, _ = split_data(
        features, labels, settings.test_size, settings.random_seed
    )
    return x_test.head(n_samples)


def run_prediction(
    settings: Settings, input_path: Path | None = None, n_samples: int = 5
) -> pd.DataFrame:
    """Load the saved pipeline and predict, without any retraining."""
    logger.info("Prediction workflow started")
    pipeline = load_model(settings.model_path)
    if input_path is not None:
        samples = load_samples_from_csv(input_path)
    else:
        samples = get_demo_samples(settings, n_samples)
    results = predict(pipeline, samples, CLASS_NAMES)
    logger.info("Prediction workflow finished: %d prediction(s)", len(results))
    return results
