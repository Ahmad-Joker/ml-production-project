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
) -> dict[str, float]:
    """Score the fitted pipeline on unseen test data and log the results.

    Precision, recall and F1 are macro averages (the mean over both classes),
    so the smaller malignant class counts as much as the benign class.
    """
    y_pred = pipeline.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro"),
        "recall": recall_score(y_test, y_pred, average="macro"),
        "f1": f1_score(y_test, y_pred, average="macro"),
    }
    metrics = {name: round(float(value), 4) for name, value in metrics.items()}

    logger.info("Evaluation metrics: %s", metrics)
    logger.info(
        "Confusion matrix (rows = true, cols = predicted, order %s):\n%s",
        class_names,
        confusion_matrix(y_test, y_pred),
    )
    logger.info(
        "Classification report:\n%s",
        classification_report(y_test, y_pred, target_names=class_names),
    )
    return metrics
