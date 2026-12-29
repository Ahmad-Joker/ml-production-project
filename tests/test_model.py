"""Tests for feature selection, the saved reduced model and the CLI workflow."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from sklearn.feature_selection import f_classif

from production_app.config import PROJECT_ROOT, load_settings
from production_app.data import (
    CLASS_NAMES,
    FEATURE_NAMES,
    load_dataset,
    load_holdout_samples,
    split_data,
)
from production_app.feature_selection import (
    N_SELECTED_FEATURES,
    FeatureListError,
    load_selected_features,
    select_features,
)
from production_app.main import run_prediction, run_training
from production_app.model_service import (
    ModelLoadError,
    load_checked_model,
    load_model,
    save_model,
)
from production_app.training import build_pipeline, train_pipeline


@pytest.fixture(scope="module")
def split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    features, labels = load_dataset()
    return split_data(features, labels, test_size=0.2, random_seed=42)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory):
    """Run the real training workflow once, writing only to a temp folder."""
    folder = tmp_path_factory.mktemp("trained")
    settings = replace(
        load_settings(),
        model_path=folder / "model.joblib",
        selected_features_path=folder / "selected_features.json",
    )
    results = run_training(settings)
    return settings, results


def test_training_keeps_fewer_features_in_original_order(trained) -> None:
    settings, results = trained
    names = load_selected_features(settings.selected_features_path)
    assert len(names) == N_SELECTED_FEATURES < len(FEATURE_NAMES)
    assert names == [name for name in FEATURE_NAMES if name in names]
    assert names == results["selected_features"]


def test_tracked_feature_list_matches_what_training_produces(trained) -> None:
    # Fails if production_app/selected_features.json is stale: retrain to fix.
    settings, _ = trained
    assert load_selected_features() == load_selected_features(
        settings.selected_features_path
    )


def test_selector_is_fitted_on_training_rows_only(split) -> None:
    x_train, _, y_train, _ = split
    features, labels = load_dataset()

    _, scores = select_features(x_train, y_train)

    train_only_scores, _ = f_classif(x_train, y_train)
    all_rows_scores, _ = f_classif(features, labels)
    assert scores.to_numpy() == pytest.approx(train_only_scores)
    assert scores.to_numpy() != pytest.approx(all_rows_scores)


def test_saved_holdout_rows_are_the_test_rows_with_selected_columns(
    trained, split
) -> None:
    settings, results = trained
    x_train, x_test, _, _ = split
    holdout = load_holdout_samples(settings.holdout_path, n_samples=1000)
    assert list(holdout.columns) == results["selected_features"]
    assert set(holdout.index) == set(x_test.index)
    assert set(holdout.index).isdisjoint(x_train.index)


def test_saved_model_predicts_selected_shape_without_refitting(trained) -> None:
    settings, results = trained
    names = results["selected_features"]
    model_bytes = settings.model_path.read_bytes()

    pipeline = load_checked_model(settings.model_path, names, CLASS_NAMES)
    coefficients = pipeline.named_steps["model"].coef_.copy()
    holdout = load_holdout_samples(settings.holdout_path, n_samples=1000)
    predictions = pipeline.predict(holdout)

    assert list(pipeline.feature_names_in_) == names
    assert len(predictions) == len(holdout)
    assert (pipeline.named_steps["model"].coef_ == coefficients).all()  # no fit
    assert settings.model_path.read_bytes() == model_bytes  # file untouched


def test_predictions_are_identical_after_save_and_load(
    tmp_path: Path, trained, split
) -> None:
    _, results = trained
    names = results["selected_features"]
    x_train, x_test, y_train, _ = split
    pipeline = train_pipeline(build_pipeline(42, 1000), x_train[names], y_train)

    reloaded = load_model(save_model(pipeline, tmp_path / "model.joblib"))

    assert reloaded.predict_proba(x_test[names]) == pytest.approx(
        pipeline.predict_proba(x_test[names])
    )


def test_old_30_feature_model_is_refused(tmp_path: Path, trained, split) -> None:
    _, results = trained
    x_train, _, y_train, _ = split
    old = train_pipeline(build_pipeline(42, 1000), x_train, y_train)
    path = save_model(old, tmp_path / "old.joblib")
    with pytest.raises(ModelLoadError, match="different input features"):
        load_checked_model(path, results["selected_features"], CLASS_NAMES)


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"features": []}',
        '{"features": ["mean radius", "mean radius"]}',
        '{"features": ["mean radius", "made up feature"]}',
        '{"names": ["mean radius"]}',
    ],
)
def test_broken_feature_list_is_rejected(tmp_path: Path, content: str) -> None:
    path = tmp_path / "features.json"
    path.write_text(content)
    with pytest.raises(FeatureListError):
        load_selected_features(path)


def test_missing_feature_list_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(FeatureListError):
        load_selected_features(tmp_path / "nothing.json")


def test_feature_list_file_records_method_and_k(trained) -> None:
    settings, _ = trained
    content = json.loads(settings.selected_features_path.read_text())
    assert content["method"] == "SelectKBest(f_classif)"
    assert content["k"] == len(content["features"])


def test_cli_csv_with_30_or_selected_columns_gives_same_result(trained) -> None:
    settings, _ = trained
    full = run_prediction(settings, PROJECT_ROOT / "data" / "sample_input.csv")
    reduced = run_prediction(
        settings, PROJECT_ROOT / "data" / "sample_input_selected.csv"
    )
    pd.testing.assert_frame_equal(full, reduced)
    assert len(full) == 3
