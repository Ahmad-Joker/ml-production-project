"""Application settings, read from environment variables (and an optional .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """All runtime choices of the application in one place."""

    app_env: str
    log_level: str
    model_path: Path
    test_size: float
    random_seed: int
    max_iter: int


def _resolve_path(raw_path: str) -> Path:
    """Turn a relative path into an absolute path inside the project folder."""
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings() -> Settings:
    """Load settings from the environment, falling back to safe defaults."""
    load_dotenv(PROJECT_ROOT / ".env")

    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    if not 0 < test_size < 1:
        raise ValueError(f"TEST_SIZE must be between 0 and 1, got {test_size}")

    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        model_path=_resolve_path(
            os.getenv("MODEL_PATH", "models/breast_cancer_pipeline.joblib")
        ),
        test_size=test_size,
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        max_iter=int(os.getenv("MAX_ITER", "1000")),
    )
