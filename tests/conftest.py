"""Shared test setup."""

from pathlib import Path

import pytest

from production_app import config


@pytest.fixture(autouse=True)
def keep_tracked_feature_list_safe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Make training inside tests write its feature list to a temp folder.

    The real production_app/selected_features.json is tracked in Git and must
    never be changed by a test run.
    """
    monkeypatch.setattr(
        config, "SELECTED_FEATURES_FILE", tmp_path / "selected_features.json"
    )
