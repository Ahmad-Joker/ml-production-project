"""Orchestrate the training and prediction workflows by calling the other modules."""

from pathlib import Path

import pandas as pd

from production_app.config import Settings
from production_app.data import (
    CLASS_NAMES,
    load_dataset,
    load_holdout_samples,
    load_samples_from_csv,
    save_holdout_samples,
    split_data,
    summarize_dataset,
)
from production_app.evaluation import evaluate_model, log_comparison
from production_app.feature_selection import save_selected_features, select_features
from production_app.logging_config import get_logger
from production_app.model_service import load_model, predict, save_model
from production_app.training import build_pipeline, train_pipeline

logger = get_logger(__name__)


def run_training(settings: Settings) -> dict[str, object]:
    """Train the baseline and the reduced model, compare them, save the reduced one.

    1. split first, so nothing below can see the test rows while fitting;
    2. baseline: the Task 01/02 pipeline on all 30 features (for comparison only);
    3. select features on the training rows only;
    4. final model: same preprocessing + classifier on the selected columns;
    5. evaluate both on the identical test rows, then save only the final model,
       its held-out test rows and its ordered feature list.
    """
    logger.info("Training workflow started (env=%s)", settings.app_env)
    features, labels = load_dataset()
    summarize_dataset(features, labels)
    x_train, x_test, y_train, y_test = split_data(
        features, labels, settings.test_size, settings.random_seed
    )

    baseline = build_pipeline(settings.random_seed, settings.max_iter)
    train_pipeline(baseline, x_train, y_train)
    baseline_metrics = evaluate_model(
        baseline, x_test, y_test, CLASS_NAMES, "baseline, 30 features"
    )

    selected, _ = select_features(x_train, y_train)
    x_train_selected, x_test_selected = x_train[selected], x_test[selected]

    final = build_pipeline(settings.random_seed, settings.max_iter)
    train_pipeline(final, x_train_selected, y_train)
    final_metrics = evaluate_model(
        final,
        x_test_selected,
        y_test,
        CLASS_NAMES,
        f"selected, {len(selected)} features",
    )
    log_comparison(baseline_metrics, final_metrics, x_train.shape[1], len(selected))

    save_model(final, settings.model_path)
    save_holdout_samples(x_test_selected, settings.holdout_path)
    save_selected_features(selected, settings.selected_features_path)

    logger.info("Training workflow finished")
    return {
        "baseline": baseline_metrics,
        "selected": final_metrics,
        "selected_features": selected,
    }


def run_prediction(
    settings: Settings, input_path: Path | None = None, n_samples: int = 5
) -> pd.DataFrame:
    """Load the saved pipeline and predict, without any retraining."""
    logger.info("Prediction workflow started")
    pipeline = load_model(settings.model_path)
    if input_path is not None:
        samples = load_samples_from_csv(input_path)
    else:
        samples = load_holdout_samples(settings.holdout_path, n_samples)
    results = predict(pipeline, samples, CLASS_NAMES)
    logger.info("Prediction workflow finished: %d prediction(s)", len(results))
    return results
