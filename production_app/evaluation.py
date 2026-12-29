"""Calculate and report classification metrics on the test set."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


def evaluate_model(
    pipeline: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    class_names: list[str],
    model_name: str = "model",
) -> dict[str, float]:
    """Score the fitted pipeline on unseen test data and log the results.

    Precision, recall and F1 are macro averages (the mean over both classes),
    so the smaller malignant class counts as much as the benign class.
    malignant_recall treats class 0 (malignant) as the positive class: the share
    of real malignant cases the model finds, the most important error to avoid.
    """
    y_pred = pipeline.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro"),
        "recall": recall_score(y_test, y_pred, average="macro"),
        "f1": f1_score(y_test, y_pred, average="macro"),
        "malignant_recall": recall_score(y_test, y_pred, pos_label=0),
    }
    metrics = {name: round(float(value), 4) for name, value in metrics.items()}

    logger.info("Evaluation metrics (%s): %s", model_name, metrics)
    logger.info(
        "Confusion matrix (%s; rows = true, cols = predicted, order %s):\n%s",
        model_name,
        class_names,
        confusion_matrix(y_test, y_pred),
    )
    logger.info(
        "Classification report:\n%s",
        classification_report(y_test, y_pred, target_names=class_names),
    )
    return metrics


def log_comparison(
    baseline: dict[str, float],
    selected: dict[str, float],
    n_baseline_features: int,
    n_selected_features: int,
) -> None:
    """Log the baseline and the reduced model side by side (same test rows)."""
    lines = [f"{'metric':<18}{'baseline':>10}{'selected':>10}"]
    lines.append(f"{'features':<18}{n_baseline_features:>10}{n_selected_features:>10}")
    for name in baseline:
        lines.append(f"{name:<18}{baseline[name]:>10.4f}{selected[name]:>10.4f}")
    logger.info("Baseline vs selected features:\n%s", "\n".join(lines))
