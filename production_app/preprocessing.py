"""Preprocessing steps that are shared by training and prediction."""

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_preprocessor() -> Pipeline:
    """Fill missing values with the median, then standardize every feature.

    The returned steps are *not fitted* here. They are placed inside the full
    model pipeline, so they learn medians/means/stds from the training data only
    when the pipeline is fitted. This prevents data leakage from the test set.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
