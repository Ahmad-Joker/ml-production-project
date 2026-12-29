"""Application settings, read from environment variables (and an optional .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Ordered list of the model's input features, written by training (tracked in Git)
SELECTED_FEATURES_FILE = PROJECT_ROOT / "production_app" / "selected_features.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"
VALID_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
MAX_RANDOM_SEED = 2**32 - 1  # the largest seed scikit-learn accepts


class ConfigError(ValueError):
    """Raised when a setting in the environment or .env file is invalid."""


@dataclass(frozen=True)
class Settings:
    """All runtime choices of the application in one place."""

    app_env: str
    log_level: str
    model_path: Path
    test_size: float
    random_seed: int
    max_iter: int
    selected_features_path: Path  # where training writes the feature list

    @property
    def holdout_path(self) -> Path:
        """CSV of the held-out test rows, saved next to the model by training."""
        return self.model_path.with_name(f"{self.model_path.stem}_holdout.csv")


def _resolve_path(raw_path: str) -> Path:
    """Turn a relative path into an absolute path inside the project folder."""
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_float(name: str, default: str) -> float:
    """Read a decimal number setting, with a clear error if it is not a number."""
    raw = os.getenv(name, default)
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None


def _read_int(name: str, default: str) -> int:
    """Read a whole number setting, with a clear error if it is not one."""
    raw = os.getenv(name, default)
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from None


def load_settings() -> Settings:
    """Load settings from the environment, falling back to safe defaults.

    Raises ConfigError with a short, clear message if any value is invalid.
    """
    load_dotenv(PROJECT_ROOT / ".env")

    test_size = _read_float("TEST_SIZE", "0.2")
    if not 0 < test_size < 1:  # also rejects nan and inf
        raise ConfigError(f"TEST_SIZE must be between 0 and 1, got {test_size}")

    random_seed = _read_int("RANDOM_SEED", "42")
    if not 0 <= random_seed <= MAX_RANDOM_SEED:
        raise ConfigError(
            f"RANDOM_SEED must be between 0 and {MAX_RANDOM_SEED}, got {random_seed}"
        )

    max_iter = _read_int("MAX_ITER", "1000")
    if max_iter < 1:
        raise ConfigError(f"MAX_ITER must be 1 or more, got {max_iter}")

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    if log_level not in VALID_LOG_LEVELS:
        allowed = ", ".join(VALID_LOG_LEVELS)
        raise ConfigError(f"LOG_LEVEL must be one of {allowed}, got {log_level!r}")

    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=log_level,
        model_path=_resolve_path(
            os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib")
        ),
        test_size=test_size,
        random_seed=random_seed,
        max_iter=max_iter,
        selected_features_path=SELECTED_FEATURES_FILE,
    )


def load_api_url() -> str:
    """URL of the FastAPI service, used by the Streamlit app (API_URL setting)."""
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("API_URL", DEFAULT_API_URL).strip().rstrip("/")
