"""Tests for the FastAPI service and the Streamlit app's HTTP helpers.

No server, Docker or network is needed: FastAPI's TestClient runs the app
in-process (including its startup "lifespan"), and every test trains or saves
its model in a temporary folder.
"""

from dataclasses import replace
from pathlib import Path

import pytest
import requests
from fastapi.testclient import TestClient

import streamlit_app
from production_app.api import app
from production_app.config import load_settings
from production_app.data import CLASS_NAMES, load_dataset, split_data
from production_app.main import run_training
from production_app.model_service import load_checked_model, predict_one, save_model
from production_app.schemas import EXAMPLE_FEATURES, INPUT_FEATURES
from production_app.training import build_pipeline, train_pipeline

LEAK_MARKERS = ("Traceback", "joblib", "\\", "/tmp", "models/")


@pytest.fixture(scope="module")
def model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train the real reduced model once into a temp folder."""
    folder = tmp_path_factory.mktemp("api_model")
    settings = replace(
        load_settings(),
        model_path=folder / "model.joblib",
        selected_features_path=folder / "selected_features.json",
    )
    run_training(settings)
    return settings.model_path


def make_client(monkeypatch: pytest.MonkeyPatch, path: Path) -> TestClient:
    """A client for an app that loads its model from `path` (fresh app state)."""
    monkeypatch.setenv("MODEL_PATH", str(path))
    monkeypatch.setenv("LOG_LEVEL", "WARNING")
    return TestClient(app)


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, model_path: Path):
    with make_client(monkeypatch, model_path) as test_client:  # runs lifespan
        yield test_client


def valid_body() -> dict:
    return {"features": dict(EXAMPLE_FEATURES)}


def test_health_is_ok_when_model_is_loaded(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "detail": "Model loaded.",
    }


def test_valid_request_matches_direct_inference(
    client: TestClient, model_path: Path
) -> None:
    response = client.post("/predict", json=valid_body())

    pipeline = load_checked_model(model_path, INPUT_FEATURES, CLASS_NAMES)
    class_id, label, probability = predict_one(pipeline, EXAMPLE_FEATURES, CLASS_NAMES)
    assert response.status_code == 200
    assert response.json() == {
        "predicted_class": class_id,
        "predicted_label": label,
        "probability": probability,
    }


def test_key_order_does_not_change_the_prediction(client: TestClient) -> None:
    shuffled = dict(reversed(list(EXAMPLE_FEATURES.items())))
    normal = client.post("/predict", json=valid_body()).json()
    reordered = client.post("/predict", json={"features": shuffled}).json()
    assert normal == reordered


def _without_first_feature() -> dict:
    features = dict(EXAMPLE_FEATURES)
    features.pop(INPUT_FEATURES[0])
    return {"features": features}


def _with(name: str, value: object) -> dict:
    return {"features": {**EXAMPLE_FEATURES, name: value}}


INVALID_BODIES = {
    "missing feature": _without_first_feature(),
    "removed original feature": _with("mean texture", 10.38),  # not selected
    "misspelled feature": _with("mean radius typo", 1.0),
    "extra top-level key": {**valid_body(), "patient": "x"},
    "numeric string": _with(INPUT_FEATURES[0], "17.99"),
    "boolean": _with(INPUT_FEATURES[0], True),
    "null": _with(INPUT_FEATURES[0], None),
    "no features object": {},
}


@pytest.mark.parametrize("body", INVALID_BODIES.values(), ids=INVALID_BODIES.keys())
def test_invalid_request_returns_422(client: TestClient, body: dict) -> None:
    response = client.post("/predict", json=body)
    assert response.status_code == 422
    for problem in response.json()["detail"]:
        assert "input" not in problem  # raw input is never echoed back


@pytest.mark.parametrize(
    "raw",
    [
        b'{"features": {"mean radius": NaN}}',
        b'{"features": {"mean radius": Infinity}}',
        b'{"features": ',  # malformed JSON
    ],
)
def test_nonfinite_or_malformed_json_returns_422(
    client: TestClient, raw: bytes
) -> None:
    response = client.post(
        "/predict", content=raw, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def _assert_safe_503(response) -> None:
    assert response.status_code == 503
    text = response.text
    assert not any(marker in text for marker in LEAK_MARKERS)


def test_missing_model_gives_503_without_details(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with make_client(monkeypatch, tmp_path / "no_model.joblib") as test_client:
        health = test_client.get("/health")
        _assert_safe_503(health)
        assert health.json()["model_loaded"] is False
        _assert_safe_503(test_client.post("/predict", json=valid_body()))


def test_incompatible_30_feature_model_gives_503(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    features, labels = load_dataset()
    x_train, _, y_train, _ = split_data(features, labels, 0.2, 42)
    old_model = train_pipeline(build_pipeline(42, 1000), x_train, y_train)
    path = save_model(old_model, tmp_path / "old.joblib")

    with make_client(monkeypatch, path) as test_client:
        _assert_safe_503(test_client.get("/health"))
        _assert_safe_503(test_client.post("/predict", json=valid_body()))


def test_ui_payload_schema_feature_list_and_model_agree(
    client: TestClient, model_path: Path
) -> None:
    payload = streamlit_app.build_payload(dict(EXAMPLE_FEATURES))
    openapi = client.get("/openapi.json").json()
    schema = openapi["components"]["schemas"]
    request_body = openapi["paths"]["/predict"]["post"]["requestBody"]
    pipeline = load_checked_model(model_path, INPUT_FEATURES, CLASS_NAMES)

    assert list(payload["features"]) == INPUT_FEATURES
    assert schema["Features"]["required"] == INPUT_FEATURES
    assert list(pipeline.feature_names_in_) == INPUT_FEATURES
    example = request_body["content"]["application/json"]["examples"]
    example = example["dataset_row_0"]["value"]["features"]  # Swagger example
    assert list(example) == INPUT_FEATURES


def test_ui_does_not_invent_missing_values() -> None:
    values: dict[str, float | None] = dict(EXAMPLE_FEATURES)
    values[INPUT_FEATURES[0]] = None
    with pytest.raises(streamlit_app.PredictionError, match=INPUT_FEATURES[0]):
        streamlit_app.build_payload(values)


def test_ui_sends_payload_over_http_and_reads_result(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = {}

    def fake_post(url: str, json: dict, timeout: float):
        # Route the UI's HTTP call to the in-process API instead of the network
        sent.update(url=url, timeout=timeout)
        return client.post("/predict", json=json)

    monkeypatch.setattr(streamlit_app.requests, "post", fake_post)
    result = streamlit_app.call_predict(
        "http://api.test", streamlit_app.build_payload(dict(EXAMPLE_FEATURES))
    )
    assert sent == {
        "url": "http://api.test/predict",
        "timeout": streamlit_app.TIMEOUT_SECONDS,
    }
    assert result == client.post("/predict", json=valid_body()).json()


def test_ui_reports_422_with_field_names(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        streamlit_app.requests,
        "post",
        lambda url, json, timeout: client.post("/predict", json=json),
    )
    with pytest.raises(streamlit_app.PredictionError, match="Invalid input"):
        streamlit_app.call_predict("http://api.test", _without_first_feature())


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (requests.ConnectionError, "Cannot reach the API"),
        (requests.Timeout, "did not answer"),
    ],
)
def test_ui_reports_unreachable_or_slow_api(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception], message: str
) -> None:
    def failing_post(url: str, json: dict, timeout: float):
        raise error()

    monkeypatch.setattr(streamlit_app.requests, "post", failing_post)
    with pytest.raises(streamlit_app.PredictionError, match=message):
        streamlit_app.call_predict("http://api.test", valid_body())


def test_ui_reports_503_from_api(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with make_client(monkeypatch, tmp_path / "no_model.joblib") as test_client:
        monkeypatch.setattr(
            streamlit_app.requests,
            "post",
            lambda url, json, timeout: test_client.post("/predict", json=json),
        )
        with pytest.raises(streamlit_app.PredictionError, match="not available"):
            streamlit_app.call_predict("http://api.test", valid_body())


class _FakeResponse:
    """A 200 answer whose body is not a prediction (e.g. a wrong service)."""

    status_code = 200

    def json(self) -> dict:
        return {"hello": "world"}


def test_ui_reports_unexpected_backend_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        streamlit_app.requests, "post", lambda url, json, timeout: _FakeResponse()
    )
    with pytest.raises(streamlit_app.PredictionError, match="unexpected format"):
        streamlit_app.call_predict("http://api.test", valid_body())
