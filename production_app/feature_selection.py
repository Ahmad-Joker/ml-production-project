"""Choose the input features (Filter method) and record them in a JSON file.

Method: SelectKBest with the ANOVA F-test (f_classif). It scores every feature
on its own by how well it separates malignant from benign, and keeps the best k.
k = 10 was fixed as a design choice *before* looking at any test results, to keep
the API and the form small. It is not tuned and not claimed to be optimal.

The chosen names are saved to production_app/selected_features.json. That file
is tracked in Git, so the API schema and the Streamlit form know the input
fields even before a model has been trained (the model file itself is not).
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

from production_app.config import SELECTED_FEATURES_FILE
from production_app.data import FEATURE_NAMES
from production_app.logging_config import get_logger

logger = get_logger(__name__)

N_SELECTED_FEATURES = 10
SELECTION_METHOD = "SelectKBest(f_classif)"


class FeatureListError(ValueError):
    """Raised when the selected-features file is missing or not valid."""


def select_features(
    x_train: pd.DataFrame, y_train: pd.Series, k: int = N_SELECTED_FEATURES
) -> tuple[list[str], pd.Series]:
    """Fit the selector on the TRAINING rows only and return the kept names.

    Returns (selected names in the original column order, F score of every feature).
    The test set is never passed here, so it cannot influence the choice.
    """
    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(x_train, y_train)
    # get_support() is a True/False mask in the original column order
    selected = [str(name) for name in x_train.columns[selector.get_support()]]
    scores = pd.Series(selector.scores_, index=x_train.columns, name="f_score")
    logger.info(
        "Selected %d of %d features with %s: %s",
        len(selected),
        x_train.shape[1],
        SELECTION_METHOD,
        selected,
    )
    return selected, scores


def save_selected_features(names: list[str], path: Path) -> None:
    """Write the ordered feature list (and how it was made) to a JSON file."""
    content = {"method": SELECTION_METHOD, "k": len(names), "features": names}
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": the same bytes on Windows and Linux
    path.write_text(
        json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("Saved selected feature list to %s", path)


def load_selected_features(path: Path = SELECTED_FEATURES_FILE) -> list[str]:
    """Read the ordered feature list. The one shared reader for API, UI and tests.

    Checks the list is non-empty, has no duplicates and only uses real
    dataset feature names, so a broken file fails loudly instead of silently.
    """
    try:
        names = json.loads(path.read_text(encoding="utf-8"))["features"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise FeatureListError(f"Cannot read feature list {path}: {error}") from None

    if not isinstance(names, list) or not names:
        raise FeatureListError(f"Feature list in {path} is empty.")
    if len(set(names)) != len(names):
        raise FeatureListError(f"Feature list in {path} has duplicate names.")
    unknown = [name for name in names if name not in FEATURE_NAMES]
    if unknown:
        raise FeatureListError(f"Unknown feature names in {path}: {unknown}")
    return names
