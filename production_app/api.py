"""FastAPI application: GET /health and POST /predict.

Start it with:  uv run uvicorn production_app.api:app --host 127.0.0.1 --port 8000
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sklearn.pipeline import Pipeline

from production_app.config import Settings, load_settings
from production_app.data import CLASS_NAMES
from production_app.logging_config import get_logger, setup_logging
from production_app.model_service import (
    ModelLoadError,
    ModelNotFoundError,
    load_checked_model,
    predict_one,
)
from production_app.schemas import (
    EXAMPLE_FEATURES,
    INPUT_FEATURES,
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)

logger = get_logger(__name__)

# Real public example (dataset row 0), keys in the model's feature order
PREDICT_EXAMPLE = {
    "dataset_row_0": {
        "summary": "Dataset row 0 (selected features)",
        "value": {"features": EXAMPLE_FEATURES},
    }
}

MODEL_UNAVAILABLE = (
    "The model is not available. Train it with 'uv run python run.py train' "
    "and check the server logs."
)


class ModelHolder:
    """Keeps the loaded pipeline in memory so requests never reload or retrain it.

    The model is loaded once at startup. If that fails (e.g. training has not
    been run yet), get() tries again on the next request, so the API becomes
    healthy as soon as the model file exists, without a restart. Once a model
    is loaded it is kept; after retraining, restart the server to use the new one.
    A model whose input features differ from selected_features.json (e.g. an
    old 30-feature model) is refused and reported as unavailable (503).
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pipeline: Pipeline | None = None

    def get(self) -> Pipeline | None:
        """Return the loaded pipeline, or None if it cannot be loaded."""
        if self.pipeline is None:
            try:
                self.pipeline = load_checked_model(
                    self.settings.model_path, INPUT_FEATURES, CLASS_NAMES
                )
            except (ModelNotFoundError, ModelLoadError) as error:
                # Full details (path, original error) go to the server log only.
                logger.error("Model unavailable: %s", error, exc_info=error.__cause__)
        return self.pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Runs once when the server starts: read settings and load the model."""
    settings = load_settings()
    setup_logging(settings.log_level)
    app.state.models = ModelHolder(settings)
    app.state.models.get()
    logger.info("API started (env=%s)", settings.app_env)
    yield


app = FastAPI(
    title="Breast Cancer Classifier API",
    description="Serves the saved reduced-feature scikit-learn pipeline. Send the "
    f"{len(INPUT_FEATURES)} selected features to POST /predict. "
    "Educational project, not a medical device.",
    version="0.3.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Return FastAPI's usual 422 body, but safe to encode even for NaN inputs."""
    details = jsonable_encoder(error.errors())
    for item in details:
        item.pop("input", None)  # do not echo raw input (it may be NaN/Infinity)
        item.pop("ctx", None)
    return JSONResponse(status_code=422, content={"detail": details})


@app.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health(request: Request) -> JSONResponse:
    """Report whether the service can load its model (200 = ok, 503 = not)."""
    if request.app.state.models.get() is None:
        body = HealthResponse(
            status="unavailable", model_loaded=False, detail=MODEL_UNAVAILABLE
        )
        return JSONResponse(status_code=503, content=body.model_dump())
    body = HealthResponse(status="ok", model_loaded=True, detail="Model loaded.")
    return JSONResponse(status_code=200, content=body.model_dump())


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={503: {"model": ErrorResponse}},
)
def predict(
    request: Request,
    body: Annotated[PredictionRequest, Body(openapi_examples=PREDICT_EXAMPLE)],
) -> PredictionResponse:
    """Predict one observation with the saved pipeline (no training here)."""
    pipeline = request.app.state.models.get()
    if pipeline is None:
        raise HTTPException(status_code=503, detail=MODEL_UNAVAILABLE)
    class_id, label, probability = predict_one(
        pipeline, body.feature_dict(), CLASS_NAMES
    )
    return PredictionResponse(
        predicted_class=class_id, predicted_label=label, probability=probability
    )
