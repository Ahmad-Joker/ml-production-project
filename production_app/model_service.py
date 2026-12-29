"""Save the fitted pipeline, load it again, and predict without retraining."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from production_app.logging_config import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when no saved model exists yet (training has not been run)."""


class InvalidInputError(ValueError):
    """Raised when prediction input does not match what the model expects."""


class ModelLoadError(RuntimeError):
    """Raised when the saved model file exists but cannot be used."""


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


def load_checked_model(
    model_path: Path, expected_features: list[str], class_names: list[str]
) -> Pipeline:
    """Load the saved pipeline and check it is the model the API expects.

    Used by the API. Raises ModelNotFoundError if the file is missing, and
    ModelLoadError if it cannot be read or does not fit the expected
    features / classes. The original error is kept as the cause for the logs.
    """
    try:
        pipeline = load_model(model_path)
    except ModelNotFoundError:
        raise
    except Exception as error:  # a damaged file can fail in many different ways
        raise ModelLoadError("The saved model file could not be read.") from error

    if not (hasattr(pipeline, "predict") and hasattr(pipeline, "predict_proba")):
        raise ModelLoadError("The saved object cannot predict probabilities.")
    if list(getattr(pipeline, "feature_names_in_", [])) != expected_features:
        # e.g. an old 30-feature model next to a new 10-name list: never mix them
        raise ModelLoadError(
            "The saved model expects different input features than "
            "selected_features.json. Retrain it with: uv run python run.py train"
        )
    if len(getattr(pipeline, "classes_", [])) != len(class_names):
        raise ModelLoadError("The saved model has a different number of classes.")
    return pipeline


def predict_one(
    pipeline: Pipeline, features: dict[str, float], class_names: list[str]
) -> tuple[int, str, float]:
    """Predict one observation given as {feature name: value}.

    The values are put into a one-row DataFrame with the columns in the same
    order as during training, then the normal predict() function is reused.
    Returns (class number, class label, probability of that class).
    """
    columns = list(pipeline.feature_names_in_)
    sample = pd.DataFrame([[features[name] for name in columns]], columns=columns)
    result = predict(pipeline, sample, class_names).iloc[0]
    label = str(result["prediction"])
    return class_names.index(label), label, float(result["probability"])


def validate_input(samples: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """Check the samples have every expected feature, numeric and not infinite."""
    if samples.empty:
        raise InvalidInputError("Prediction input is empty.")

    missing = [name for name in expected_features if name not in samples.columns]
    if missing:
        shown = ", ".join(missing[:5]) + (", ..." if len(missing) > 5 else "")
        raise InvalidInputError(f"Missing {len(missing)} feature(s): {shown}")

    selected = samples[expected_features]  # same columns, same order as training
    non_numeric = [
        name
        for name in expected_features
        if not pd.api.types.is_numeric_dtype(selected[name])
    ]
    if non_numeric:
        raise InvalidInputError(f"Feature(s) must be numeric: {non_numeric}")

    # Missing values (NaN) are allowed: the pipeline fills them with the median.
    # Infinite values are not: they would break the scaler and the model.
    infinite = [name for name in expected_features if np.isinf(selected[name]).any()]
    if infinite:
        raise InvalidInputError(f"Feature(s) contain infinite values: {infinite}")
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
