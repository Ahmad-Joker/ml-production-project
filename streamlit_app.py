"""Streamlit form: sends the selected features to the FastAPI /predict endpoint.

Run it with:  uv run streamlit run streamlit_app.py
It never loads or trains the model: the FastAPI service (local uvicorn or the
Docker container) is the only place where predictions are made.
"""

import requests
import streamlit as st

from production_app.config import load_api_url
from production_app.schemas import EXAMPLE_FEATURES, INPUT_FEATURES

TIMEOUT_SECONDS = 5  # short, so a stuck API gives a clear message quickly


class PredictionError(Exception):
    """A problem the user should see as a friendly message."""


def build_payload(values: dict[str, float | None]) -> dict[str, dict[str, float]]:
    """Turn the form values into the JSON body for POST /predict.

    Empty fields are NOT filled with zero or any invented value: they are
    reported, so the user can complete the form.
    """
    empty = [name for name in INPUT_FEATURES if values.get(name) is None]
    if empty:
        raise PredictionError("Please fill in: " + ", ".join(empty))
    return {"features": {name: float(values[name]) for name in INPUT_FEATURES}}


def describe_422(body: object) -> str:
    """Turn FastAPI's 422 'detail' list into short 'field: problem' lines."""
    problems = []
    if isinstance(body, dict) and isinstance(body.get("detail"), list):
        for item in body["detail"]:
            field = item.get("loc", ["?"])[-1] if isinstance(item, dict) else "?"
            message = item.get("msg", "invalid") if isinstance(item, dict) else ""
            problems.append(f"{field}: {message}")
    return "; ".join(problems) or "the API rejected the input"


def call_predict(api_url: str, payload: dict) -> dict:
    """Send the payload to {api_url}/predict and return the checked JSON result."""
    try:
        response = requests.post(
            f"{api_url}/predict", json=payload, timeout=TIMEOUT_SECONDS
        )
    except requests.Timeout:
        raise PredictionError(
            f"The API at {api_url} did not answer within {TIMEOUT_SECONDS} s."
        ) from None
    except requests.ConnectionError:
        raise PredictionError(
            f"Cannot reach the API at {api_url}. Is it running? "
            "Check API_URL in .env."
        ) from None

    try:
        body = response.json()
    except ValueError:
        body = None

    if response.status_code == 422:
        raise PredictionError("Invalid input: " + describe_422(body))
    if response.status_code == 503:
        raise PredictionError(
            "The API is running but its model is not available. "
            "Train it with 'uv run python run.py train' and restart the API."
        )
    if response.status_code != 200:
        raise PredictionError(
            f"Unexpected answer from the API (HTTP {response.status_code})."
        )

    expected = {"predicted_class", "predicted_label", "probability"}
    if not isinstance(body, dict) or not expected <= body.keys():
        raise PredictionError("The API sent a response in an unexpected format.")
    return body


def fill_sample_values() -> None:
    """Button callback: put the public example row into the form fields."""
    for name in INPUT_FEATURES:
        st.session_state[name] = EXAMPLE_FEATURES[name]


def clear_values() -> None:
    """Button callback: empty every form field."""
    for name in INPUT_FEATURES:
        st.session_state[name] = None


def main() -> None:
    """Draw the page: instructions, the form and the prediction result."""
    st.set_page_config(page_title="Breast Cancer Classifier")
    st.title("Breast Cancer Classifier")
    st.caption(
        "Educational machine learning project (Route, Production AI Engineering). "
        "Not a medical device and not medical advice."
    )
    st.write(
        f"Enter the **{len(INPUT_FEATURES)} measurements** below, or click "
        "**Use sample values**, then press **Predict**. The values are cell-nucleus "
        "measurements from a digitized image of a breast mass sample (Breast "
        "Cancer Wisconsin dataset). The dataset does not state units, so use values "
        "on the same scale as the dataset."
    )

    api_url = load_api_url()
    st.caption(f"Prediction service: {api_url}")

    for name in INPUT_FEATURES:  # start with empty fields, never zeros
        st.session_state.setdefault(name, None)

    left, right = st.columns(2)
    left.button(
        "Use sample values (dataset row 0)",
        on_click=fill_sample_values,
        use_container_width=True,
    )
    right.button("Clear", on_click=clear_values, use_container_width=True)

    with st.form("features"):
        columns = st.columns(2)
        values: dict[str, float | None] = {}
        for index, name in enumerate(INPUT_FEATURES):
            values[name] = columns[index % 2].number_input(
                name, key=name, format="%.4f", placeholder="enter a value"
            )
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return
    try:
        payload = build_payload(values)
        result = call_predict(api_url, payload)
    except PredictionError as error:
        st.error(str(error))
        return

    st.success(
        f"Prediction: **{result['predicted_label']}** "
        f"(class {result['predicted_class']})"
    )
    st.metric("Model probability for this class", f"{result['probability']:.2%}")
    with st.expander("JSON sent to the API and its answer"):
        st.json({"request": payload, "response": result})


if __name__ == "__main__":  # Streamlit runs the file as __main__; tests do not
    main()
