"""Load the dataset, inspect it, and split it into train and test sets."""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from production_app.logging_config import get_logger
from production_app.model_service import InvalidInputError

logger = get_logger(__name__)

# Both lists come straight from the dataset, so they always match training.
# In this dataset: 0 = malignant, 1 = benign
CLASS_NAMES: list[str] = [str(name) for name in load_breast_cancer().target_names]
# The 30 feature names, in the exact order the model was trained on
FEATURE_NAMES: list[str] = [str(name) for name in load_breast_cancer().feature_names]


def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """Load Breast Cancer Wisconsin and return features (X) and labels (y)."""
    dataset = load_breast_cancer(as_frame=True)
    features, labels = dataset.data, dataset.target
    logger.info(
        "Loaded dataset: %d rows, %d features", features.shape[0], features.shape[1]
    )
    return features, labels


def summarize_dataset(features: pd.DataFrame, labels: pd.Series) -> dict[str, object]:
    """Return basic facts about the data: shape, missing values, class counts."""
    class_counts = {
        CLASS_NAMES[label]: int(count)
        for label, count in labels.value_counts().sort_index().items()
    }
    summary = {
        "n_rows": features.shape[0],
        "n_features": features.shape[1],
        "missing_values": int(features.isna().sum().sum()),
        "class_counts": class_counts,
    }
    logger.info("Dataset summary: %s", summary)
    return summary


def split_data(
    features: pd.DataFrame, labels: pd.Series, test_size: float, random_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split into train/test sets, keeping the class ratio the same (stratified)."""
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels,
    )
    logger.info("Split data: %d train rows, %d test rows", len(x_train), len(x_test))
    return x_train, x_test, y_train, y_test


def load_samples_from_csv(csv_path: Path) -> pd.DataFrame:
    """Read new samples to predict from a CSV file (one row per sample)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input file not found: {csv_path}")
    try:
        samples = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError:
        raise InvalidInputError(f"Input file is empty: {csv_path}") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as error:
        raise InvalidInputError(
            f"Input file is not a valid CSV: {csv_path} ({str(error).strip()})"
        ) from None
    logger.info("Loaded %d sample(s) from %s", len(samples), csv_path)
    return samples


def save_holdout_samples(x_test: pd.DataFrame, holdout_path: Path) -> None:
    """Save the test rows next to the model, keeping their original row ids.

    Demo predictions read this file, so they always use rows the saved model
    never trained on, even if TEST_SIZE or RANDOM_SEED change later.
    """
    holdout_path.parent.mkdir(parents=True, exist_ok=True)
    x_test.to_csv(holdout_path, index_label="row_id")
    logger.info("Saved %d held-out sample(s) to %s", len(x_test), holdout_path)


def load_holdout_samples(holdout_path: Path, n_samples: int) -> pd.DataFrame:
    """Read the first n held-out test rows that training saved."""
    if not holdout_path.exists():
        raise FileNotFoundError(
            f"No held-out samples at {holdout_path}. Run training first: "
            "uv run python run.py train"
        )
    return load_samples_from_csv(holdout_path).set_index("row_id").head(n_samples)
