"""Small tests for the most important behaviour of the application."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from production_app.config import load_settings
from production_app.data import (
    CLASS_NAMES,
    load_dataset,
    load_samples_from_csv,
    split_data,
)
from production_app.main import run_prediction, run_training
from production_app.model_service import (
    InvalidInputError,
    ModelNotFoundError,
    load_model,
    predict,
    save_model,
)
from production_app.training import build_pipeline, train_pipeline


@pytest.fixture(scope="module")
def split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    features, labels = load_dataset()
    return split_data(features, labels, test_size=0.2, random_seed=42)


@pytest.fixture(scope="module")
def fitted_pipeline(split):
    x_train, _, y_train, _ = split
    return train_pipeline(
        build_pipeline(random_seed=42, max_iter=1000), x_train, y_train
    )


def test_split_is_stratified_and_disjoint(split) -> None:
    x_train, x_test, y_train, y_test = split
    assert len(x_train) + len(x_test) == 569
    assert set(x_train.index).isdisjoint(x_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_scaler_learns_from_training_data_only(split, fitted_pipeline) -> None:
    x_train, _, _, _ = split
    scaler = fitted_pipeline.named_steps["preprocessing"].named_steps["scaler"]
    assert scaler.mean_ == pytest.approx(x_train.mean().to_numpy())


def test_saved_model_predicts_same_as_original(
    tmp_path: Path, split, fitted_pipeline
) -> None:
    _, x_test, _, _ = split
    model_path = save_model(fitted_pipeline, tmp_path / "model.joblib")
    reloaded = load_model(model_path)
    assert (reloaded.predict(x_test) == fitted_pipeline.predict(x_test)).all()


def test_missing_model_raises_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ModelNotFoundError):
        load_model(tmp_path / "does_not_exist.joblib")


def test_invalid_input_is_rejected(split, fitted_pipeline) -> None:
    _, x_test, _, _ = split
    with pytest.raises(InvalidInputError):
        predict(fitted_pipeline, x_test.drop(columns=["mean radius"]), CLASS_NAMES)
    with pytest.raises(InvalidInputError):
        predict(fitted_pipeline, x_test.head(0), CLASS_NAMES)


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_infinite_values_are_rejected(split, fitted_pipeline, bad_value) -> None:
    _, x_test, _, _ = split
    samples = x_test.head(3).copy()
    samples.iloc[0, 0] = bad_value
    with pytest.raises(InvalidInputError, match="infinite"):
        predict(fitted_pipeline, samples, CLASS_NAMES)


def test_missing_values_are_still_imputed(split, fitted_pipeline) -> None:
    _, x_test, _, _ = split
    samples = x_test.head(3).copy()
    samples.iloc[0, 0] = np.nan  # the median imputer fills this in
    assert len(predict(fitted_pipeline, samples, CLASS_NAMES)) == 3


@pytest.mark.parametrize(
    "content",
    [
        "",  # completely empty file
        "a,b\n1,2\n3,4,5,6,7\n",  # a later row has too many values
    ],
)
def test_empty_or_malformed_csv_is_rejected(tmp_path: Path, content: str) -> None:
    csv_path = tmp_path / "input.csv"
    csv_path.write_text(content)
    with pytest.raises(InvalidInputError):
        load_samples_from_csv(csv_path)


def test_csv_with_only_a_header_is_rejected(
    tmp_path: Path, split, fitted_pipeline
) -> None:
    _, x_test, _, _ = split
    csv_path = tmp_path / "input.csv"
    x_test.head(0).to_csv(csv_path, index=False)
    with pytest.raises(InvalidInputError, match="empty"):
        predict(fitted_pipeline, load_samples_from_csv(csv_path), CLASS_NAMES)


def test_demo_uses_saved_holdout_even_if_settings_change(tmp_path: Path) -> None:
    settings = replace(load_settings(), model_path=tmp_path / "model.joblib")
    run_training(settings)
    features, labels = load_dataset()
    x_train, x_test, _, _ = split_data(
        features, labels, settings.test_size, settings.random_seed
    )

    # Change the split settings after training, then ask for every demo row.
    changed = replace(settings, test_size=0.5, random_seed=7)
    results = run_prediction(changed, n_samples=1000)

    assert set(results.index) == set(x_test.index)  # same rows as at training
    assert set(results.index).isdisjoint(x_train.index)  # never trained on
