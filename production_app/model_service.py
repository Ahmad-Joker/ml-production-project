"""Save the fitted pipeline, load it again, and predict without retraining."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when no saved model exists yet (training has not been run)."""


class InvalidInputError(ValueError):
    """Raised when prediction input does not match what the model expects."""


def save_model(pipeline: Pipeline, model_path: Path) -> Path:
    """Write the fitted pipeline (preprocessing + model) to disk with joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    logger.info("Saved model to %s", model_path)
    return model_path


def load_model(model_path: Path) -> Pipeline:
    """Load the saved pipeline. Fails with a clear message if it does not exist."""
    if not model_path.exists():
        raise ModelNotFoundError(
            f"No saved model at {model_path}. Run training first: "
            "uv run python run.py train"
        )
    pipeline = joblib.load(model_path)
    logger.info("Loaded model from %s", model_path)
    return pipeline


def validate_input(samples: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """Check that the samples have every expected feature and only numeric values."""
    if samples.empty:
        raise InvalidInputError("Prediction input is empty.")

    missing = [name for name in expected_features if name not in samples.columns]
    if missing:
        raise InvalidInputError(f"Missing {len(missing)} feature(s): {missing}")

    selected = samples[expected_features]  # same columns, same order as training
    non_numeric = [
        name
        for name in expected_features
        if not pd.api.types.is_numeric_dtype(selected[name])
    ]
    if non_numeric:
        raise InvalidInputError(f"Feature(s) must be numeric: {non_numeric}")
    return selected


def predict(
    pipeline: Pipeline, samples: pd.DataFrame, class_names: list[str]
) -> pd.DataFrame:
    """Predict the class and its probability for each sample."""
    features = validate_input(samples, list(pipeline.feature_names_in_))
    predicted = pipeline.predict(features)
    probabilities = pipeline.predict_proba(features).max(axis=1)

    results = pd.DataFrame(
        {
            "prediction": [class_names[label] for label in predicted],
            "probability": probabilities.round(4),
        },
        index=samples.index,
    )
    for index, row in results.iterrows():
        logger.info(
            "Sample %s -> %s (probability %.4f)",
            index,
            row["prediction"],
            row["probability"],
        )
    return results
