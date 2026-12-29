# Backend only: the FastAPI service. Streamlit runs on the host and calls it.
# The model is NOT built into the image: train on the host first, then mount
# the models folder read-only (see README, "Docker").

# Same Python version as .python-version; "slim" keeps the image small
FROM python:3.13-slim

# Take the uv binary from the official uv image (same version as used locally)
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

# Copy installed files instead of linking them, and print Python logs at once
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 1) Dependencies first, so Docker can reuse this layer when only code changes.
#    --locked: use exactly the versions in uv.lock;
#    --no-default-groups: skip the dev tools and Streamlit (not needed to serve).
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-default-groups

# 2) The application code, including production_app/selected_features.json
COPY production_app ./production_app

# Run as a normal user instead of root; /app/models is where the
# host's models folder is mounted (read-only) at run time
RUN useradd --create-home appuser && mkdir -p /app/models && chown appuser /app/models
USER appuser

# Defaults; override with "docker run -e NAME=value"
ENV PATH="/app/.venv/bin:$PATH" \
    APP_ENV=docker \
    LOG_LEVEL=INFO \
    MODEL_PATH=models/breast_cancer_pipeline.joblib

EXPOSE 8000

# Listen on all interfaces inside the container so the mapped port works.
# No training happens here: the container only loads the mounted model.
CMD ["uvicorn", "production_app.api:app", "--host", "0.0.0.0", "--port", "8000"]
