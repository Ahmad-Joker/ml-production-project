"""Pydantic schemas: the shape of the API's requests and responses."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model
from sklearn.datasets import load_breast_cancer

from production_app.data import FEATURE_NAMES

# Policy for every feature value:
# - it must be a JSON number (int or float); strict=True rejects strings such as
#   "17.99" and booleans such as true, instead of silently converting them;
# - NaN and Infinity are rejected (allow_inf_nan=False).
FeatureValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]

# A real row from the dataset, used as the example in Swagger UI (/docs)
_EXAMPLE_ROW = load_breast_cancer(as_frame=True).data.iloc[0].to_dict()


def _python_name(feature_name: str) -> str:
    """'mean radius' -> 'mean_radius' (a valid Python attribute name)."""
    return feature_name.replace(" ", "_")


# Build the Features model from the 30 feature names instead of typing 30 fields
# by hand. Each field uses the real name (with spaces) as its JSON key (alias),
# is required, and extra or misspelled keys are rejected (extra="forbid").
Features = create_model(
    "Features",
    __config__=ConfigDict(extra="forbid"),
    **{_python_name(name): (FeatureValue, Field(alias=name)) for name in FEATURE_NAMES},
)


class PredictionRequest(BaseModel):
    """One observation: all 30 features, each exactly once."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"features": _EXAMPLE_ROW}]},
    )

    features: Features  # type: ignore[valid-type]

    def feature_dict(self) -> dict[str, float]:
        """Return {real feature name: value}, e.g. {'mean radius': 17.99, ...}."""
        return self.features.model_dump(by_alias=True)


class PredictionResponse(BaseModel):
    """The result of POST /predict."""

    predicted_class: int = Field(description="0 = malignant, 1 = benign")
    predicted_label: Literal["malignant", "benign"]
    probability: float = Field(
        ge=0, le=1, description="The model's probability for the predicted class"
    )


class HealthResponse(BaseModel):
    """The result of GET /health."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    detail: str


class ErrorResponse(BaseModel):
    """A controlled error message (never a traceback or a file path)."""

    detail: str
