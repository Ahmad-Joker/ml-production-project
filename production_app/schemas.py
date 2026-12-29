"""Pydantic schemas: the shape of the API's requests and responses."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model
from sklearn.datasets import load_breast_cancer

from production_app.feature_selection import load_selected_features

# The model's input features, in training order, from the tracked JSON file.
# Only these are accepted; the 20 removed features are rejected as extras.
INPUT_FEATURES: list[str] = load_selected_features()

# Policy for every feature value:
# - it must be a JSON number (int or float); strict=True rejects strings such as
#   "17.99" and booleans such as true, instead of silently converting them;
# - NaN and Infinity are rejected (allow_inf_nan=False).
FeatureValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]

# A real public row from the dataset (row 0), reduced to the selected features.
# Used as the example in Swagger UI (/docs) and as the Streamlit sample values.
_FIRST_ROW = load_breast_cancer(as_frame=True).data.iloc[0]
EXAMPLE_FEATURES: dict[str, float] = {
    name: float(_FIRST_ROW[name]) for name in INPUT_FEATURES
}


def _python_name(feature_name: str) -> str:
    """'mean radius' -> 'mean_radius' (a valid Python attribute name)."""
    return feature_name.replace(" ", "_")


# Build the Features model from the selected feature names instead of typing
# every field by hand. Each field uses the real name (with spaces) as its JSON
# key (alias), is required, and extra, removed or misspelled keys are rejected
# (extra="forbid").
Features = create_model(
    "Features",
    __config__=ConfigDict(extra="forbid"),
    **{
        _python_name(name): (FeatureValue, Field(alias=name)) for name in INPUT_FEATURES
    },
)


class PredictionRequest(BaseModel):
    """One observation: every selected feature, each exactly once."""

    # The Swagger example is set on the endpoint (api.py, openapi_examples),
    # because Pydantic would sort its keys alphabetically here.
    model_config = ConfigDict(extra="forbid")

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
