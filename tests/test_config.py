"""Tests for settings validation and the command line entry point."""

import pytest

from production_app.config import ConfigError, load_settings
from run import main, parse_args


def test_default_settings_are_valid() -> None:
    settings = load_settings()
    assert 0 < settings.test_size < 1
    assert settings.max_iter >= 1


@pytest.mark.parametrize(
    ("name", "bad_value"),
    [
        ("TEST_SIZE", "abc"),
        ("TEST_SIZE", "1.5"),
        ("TEST_SIZE", "0"),
        ("TEST_SIZE", "nan"),
        ("RANDOM_SEED", "4.2"),
        ("RANDOM_SEED", "-1"),
        ("MAX_ITER", "ten"),
        ("MAX_ITER", "0"),
        ("LOG_LEVEL", "LOUD"),
    ],
)
def test_invalid_setting_raises_config_error(
    monkeypatch: pytest.MonkeyPatch, name: str, bad_value: str
) -> None:
    monkeypatch.setenv(name, bad_value)
    with pytest.raises(ConfigError, match=name):
        load_settings()


def test_invalid_setting_gives_clean_exit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("TEST_SIZE", "abc")
    assert main(["train"]) == 1  # no traceback, just exit code 1
    assert "Configuration error: TEST_SIZE must be a number" in caplog.text


@pytest.mark.parametrize("bad_value", ["0", "-3", "five"])
def test_invalid_n_samples_is_rejected(bad_value: str) -> None:
    with pytest.raises(SystemExit) as exit_info:
        parse_args(["predict", "--n-samples", bad_value])
    assert exit_info.value.code == 2  # argparse's exit code for bad arguments


def test_valid_n_samples_is_accepted() -> None:
    assert parse_args(["predict", "--n-samples", "3"]).n_samples == 3


def test_prediction_results_are_printed_at_any_log_level(
    monkeypatch: pytest.MonkeyPatch, tmp_path, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "model.joblib"))
    assert main(["train"]) == 0
    monkeypatch.setenv("LOG_LEVEL", "ERROR")
    assert main(["predict", "--n-samples", "2"]) == 0
    printed = capsys.readouterr().out
    assert "prediction" in printed and "probability" in printed
