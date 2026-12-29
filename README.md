# Breast Cancer Classifier: from notebook to a served, containerized model

An educational machine learning project built in three steps for the Route
Production AI Engineering track. **It is not a medical device and gives no medical
advice.**

| Task | What it added |
|---|---|
| **01** | Notebook experiments moved into a clean Python package: config, logging, CLI `train` / `predict`, tests, Ruff / Black / pre-commit |
| **02** | A FastAPI service (`GET /health`, `POST /predict`) with strict Pydantic validation, serving the saved model |
| **03** | Feature selection (30 -> 10 features, compared with the 30-feature baseline), a Streamlit form that calls the API over HTTP, a Docker image for the API, and pytest tests for the model and the API |

The focus is on **engineering**: clear workflows, no data leakage, one shared list
of input features, and honest results. It is not about getting the highest accuracy.

## Contents

- [Dataset and model](#dataset-and-model)
- [How it works](#how-it-works)
- [Feature selection (Task 03)](#feature-selection-task-03)
- [Results: baseline vs selected features](#results-baseline-vs-selected-features)
- [Folder structure](#folder-structure)
- [Setup](#setup)
- [Train and predict from the command line](#train-and-predict-from-the-command-line)
- [Run the API](#run-the-api)
- [Run the Streamlit app](#run-the-streamlit-app)
- [Run the API in Docker](#run-the-api-in-docker)
- [Tests and code quality](#tests-and-code-quality)
- [Troubleshooting](#troubleshooting)
- [Demo sequence](#demo-sequence)
- [What was verified](#what-was-verified)
- [Limitations](#limitations)

## Dataset and model

**Breast Cancer Wisconsin (Diagnostic)**, shipped with scikit-learn
(`sklearn.datasets.load_breast_cancer`), so nothing is downloaded.

| Property | Value |
|---|---|
| Samples | 569 |
| Features | 30 numeric measurements of cell nuclei from an image of a breast mass sample (10 measurements x mean / standard error / worst). The dataset does not state units. |
| Classes | `0 = malignant` (212), `1 = benign` (357) |
| Missing values | none |
| Split | stratified 80 / 20, seed 42 -> 455 training rows, 114 test rows |

**Model:** one scikit-learn `Pipeline` = median `SimpleImputer` -> `StandardScaler`
-> `LogisticRegression` (`max_iter=1000`). Simple, fast and easy to explain; no tuning.

## How it works

```
TRAIN  (uv run python run.py train)
  load data -> split train/test FIRST
    -> baseline: fit the pipeline on all 30 columns -> evaluate   (comparison only)
    -> SelectKBest(f_classif, k=10) fitted on the TRAINING rows only
    -> final: fit the same pipeline on the 10 selected columns -> evaluate
    -> save the final pipeline           models/breast_cancer_pipeline.joblib
       save its held-out test rows       models/breast_cancer_pipeline_holdout.csv
       save the ordered feature list     production_app/selected_features.json

SERVE
  Streamlit form --HTTP POST JSON--> FastAPI /predict --> Pydantic check (10 fields)
    --> one-row DataFrame in training order --> saved pipeline --> JSON --> Streamlit

RUN (Docker)
  docker image (API code + feature list) + read-only mounted models/ folder
    --> container serves /health, /docs, /predict on a mapped port
```

**One list of input features.** `production_app/selected_features.json` is written by
training and tracked in Git. Everything reads it through one function,
`feature_selection.load_selected_features()`:

- the API schema (`schemas.py`) builds its 10 required fields from it;
- the API (`api.py`) refuses a saved model whose `feature_names_in_` differ from it
  (for example an old 30-feature model): `/health` and `/predict` then return 503;
- the Streamlit form shows exactly these fields, in this order;
- the tests check that the UI payload, the API schema, the list and the fitted model agree.

The saved pipeline contains **no selector**: it is fitted directly on the 10 selected
columns, so serving never needs the 20 removed features.

## Feature selection (Task 03)

### Three families of methods

| | **Filter** | **Wrapper** | **Embedded** |
|---|---|---|---|
| How it works | Scores each feature with a statistic, independent of any model, and keeps the best | Trains a model on many feature subsets and keeps the subset that scores best | The model selects features while it trains (e.g. weights shrunk to zero) |
| Example in scikit-learn | [`SelectKBest`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html) with the ANOVA F-test [`f_classif`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.f_classif.html) | [`RFE`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html), [`SequentialFeatureSelector`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html) | [`SelectFromModel`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html) with an L1-penalized model or tree importances |
| Strength | Very fast, simple, easy to explain | Accounts for how features work together for this model | One training run; selection fits the model |
| Limitation | Looks at one feature at a time, so it can keep redundant (highly correlated) features and miss useful combinations | Slow (many fits); can overfit the selection; needs its own cross-validation | Depends on the model and its settings (e.g. penalty strength); harder to explain |

Sources: scikit-learn user guide, [Feature selection](https://scikit-learn.org/stable/modules/feature_selection.html)
(sections [univariate](https://scikit-learn.org/stable/modules/feature_selection.html#univariate-feature-selection),
[recursive feature elimination](https://scikit-learn.org/stable/modules/feature_selection.html#recursive-feature-elimination),
[SelectFromModel](https://scikit-learn.org/stable/modules/feature_selection.html#feature-selection-using-selectfrommodel),
[sequential](https://scikit-learn.org/stable/modules/feature_selection.html#sequential-feature-selection)),
and [Common pitfalls: data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

### Choice: Filter, `SelectKBest(f_classif, k=10)`

- **Why a filter:** it is the simplest method to implement, run and explain, it adds
  no extra model or tuning, and it fits this assignment's "keep it simple" rule.
- **How `f_classif` works:** for each feature it compares the mean value of the
  malignant group with the benign group, relative to the spread inside each group.
  A large F score means the feature separates the classes well *on its own*.
- **Why k = 10:** fixed as a design choice **before** looking at any test result, to
  make the API and the form small (10 fields instead of 30). It was not tuned and is
  not claimed to be optimal. The test set was never used to choose k or features.

### No data leakage

1. The data is split **first**; the test rows are put aside.
2. The dataset has no missing values (checked and logged), so the F-test can be
   computed directly; imputation stays inside the pipeline, learned from training rows.
3. The selector is fitted on `X_train, y_train` **only**.
4. The selected names are read from the selector's support mask, so they keep the
   **original column order**; both `X_train` and `X_test` are sliced by that list.
5. The final pipeline (imputer, scaler, model) is fitted on the reduced training data.
6. Both models are evaluated on the **same 114 test rows**.

A test (`tests/test_model.py`) checks that the selector's scores equal the F-test on
the training rows and differ from the F-test on all rows.

### Selected features (in model order)

1. `mean radius`
2. `mean perimeter`
3. `mean area`
4. `mean concavity`
5. `mean concave points`
6. `worst radius`
7. `worst perimeter`
8. `worst area`
9. `worst concavity`
10. `worst concave points`

Highest F scores on the training rows: `worst concave points` 795.2,
`worst perimeter` 719.6, `mean concave points` 703.4, `worst radius` 687.4, ...;
the 10th kept feature, `worst concavity`, scored 365.7; the best removed one,
`mean compactness`, scored 269.5. The removed 20 include every *texture*, *smoothness*,
*symmetry* and *fractal dimension* feature and all *error* features.

## Results: baseline vs selected features

Same split (seed 42), same 114 test rows, same model settings. Produced by
`uv run python run.py train` (it logs both models and a comparison table).

| Metric | Baseline (30 features) | Selected (10 features) |
|---|---|---|
| Accuracy | **0.9825** | 0.9474 |
| Precision (macro) | **0.9812** | 0.9403 |
| Recall (macro) | **0.9812** | 0.9484 |
| F1 (macro) | **0.9812** | 0.9440 |
| Malignant recall (class 0 as positive) | **0.9762** (41 / 42) | 0.9524 (40 / 42) |

Confusion matrices (rows = true class, columns = predicted):

| Baseline | pred. malignant | pred. benign | | Selected | pred. malignant | pred. benign |
|---|---|---|---|---|---|---|
| **true malignant** | 41 | 1 | | **true malignant** | 40 | 2 |
| **true benign** | 1 | 71 | | **true benign** | 4 | 68 |

**Honest reading:** the 10-feature model is **worse** on this test set: 6 errors instead
of 2, including one more missed malignant case (the most serious error). The gain is a
smaller, simpler input (10 values instead of 30) for the API and the form. A likely
reason for the drop: the filter scores each feature alone, so it kept six strongly
correlated *size* features (radius, perimeter and area, mean and worst; correlations
0.94 to 0.998), which carry almost the same information, and removed every texture and
smoothness feature, which add different information. With 114 test rows, one sample
changes accuracy by about 0.009, so these numbers are only a rough estimate.

The 30-feature baseline stays reproducible: every `run.py train` trains and evaluates
it again before the final model. Only the 10-feature model is saved and served.

## Folder structure

```
ml-production-project/
|-- notebooks/01_exploration.ipynb   # Task 01 experiments (unchanged)
|-- production_app/
|   |-- config.py                # settings from environment / .env (+ API_URL for the UI)
|   |-- logging_config.py        # logging set up once
|   |-- data.py                  # load, summarize, split; CSV input; held-out rows
|   |-- preprocessing.py         # median imputer + scaler
|   |-- training.py              # Logistic Regression pipeline, fit
|   |-- feature_selection.py     # Task 03: SelectKBest, save / load the feature list
|   |-- selected_features.json   # Task 03: the ordered 10 input features (from training)
|   |-- evaluation.py            # metrics, malignant recall, confusion matrix, comparison
|   |-- model_service.py         # save / load / check the model, validate input, predict
|   |-- main.py                  # training and prediction workflows
|   |-- schemas.py               # Pydantic request / response models (10 fields)
|   `-- api.py                   # FastAPI app: /health, /predict
|-- streamlit_app.py             # Task 03: web form that calls the API over HTTP
|-- run.py                       # CLI: train / predict
|-- data/sample_input.csv            # 3 rows with all 30 columns (extra columns are ignored)
|-- data/sample_input_selected.csv   # the same 3 rows with only the 10 selected columns
|-- models/                      # created by training, not in Git
|-- tests/
|   |-- conftest.py              # keeps the tracked feature list safe during tests
|   |-- test_model.py            # Task 03: selection, saved model, CLI
|   |-- test_api.py              # Task 03: API (TestClient) and Streamlit HTTP helpers
|   |-- test_pipeline.py         # Task 01: split, scaler, inputs, CSV, held-out rows
|   `-- test_config.py           # Task 01: settings and CLI arguments
|-- Dockerfile, .dockerignore    # Task 03: backend image
|-- .env.example                 # documented settings
|-- pyproject.toml, uv.lock      # dependencies (exact versions in uv.lock)
`-- .pre-commit-config.yaml      # Ruff, Black, file checks
```

## Setup

**Prerequisites:** Git; [uv](https://docs.astral.sh/uv/) (Windows PowerShell:
`powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`,
or `pip install uv`); Docker Desktop for the Docker part. uv downloads Python 3.13
itself if needed. VS Code with the Python extension is recommended.

```powershell
git clone https://github.com/Ahmad-Joker/ml-production-project.git
cd ml-production-project
uv sync --locked                 # .venv with exact versions: app, dev tools, Streamlit
copy .env.example .env           # optional (macOS / Linux: cp)
```

| Variable | Meaning | Default |
|---|---|---|
| `APP_ENV` | environment name in the logs | `development` |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` | `INFO` |
| `MODEL_PATH` | where the pipeline is saved / loaded | `models/breast_cancer_pipeline.joblib` |
| `TEST_SIZE` | share of rows for testing (0 to 1) | `0.2` |
| `RANDOM_SEED` | seed for split and model | `42` |
| `MAX_ITER` | Logistic Regression iterations | `1000` |
| `API_URL` | Streamlit only: where the API runs | `http://127.0.0.1:8000` |

Without `.env` these defaults are used; there are no secrets. An invalid value (e.g.
`TEST_SIZE=abc`) stops with one line such as
`Configuration error: TEST_SIZE must be a number, got 'abc'`.

## Train and predict from the command line

```powershell
uv run python run.py train
```

Trains and logs the baseline and the 10-feature model, then writes the model, its
held-out test rows and `production_app/selected_features.json`. The model files are
not in Git, so **run this once after cloning**. With the default settings the feature
list it writes is identical to the tracked one. If you change the selection
(`N_SELECTED_FEATURES`) or the split settings, the list changes: commit the new JSON
and **restart the API and Streamlit**. A model and a list that do not match are never
used together: the API reports 503 until they agree.

```powershell
uv run python run.py predict                    # 5 saved held-out test rows
uv run python run.py predict --n-samples 10     # choose how many (1 or more)
uv run python run.py predict --input data/sample_input_selected.csv   # 10-column CSV
uv run python run.py predict --input data/sample_input.csv            # 30 columns: extra ones are ignored
```

Real output of `uv run python run.py predict` (`row_id` = row number in the dataset):

```
       prediction  probability
row_id
256     malignant       1.0000
428        benign       0.9992
501     malignant       0.6163
363        benign       0.5112
564     malignant       1.0000
```

Prediction never trains or refits. Clear one-line errors (exit code 1): predicting
before training, a missing / empty / invalid CSV, missing selected columns,
non-numeric or infinite values. Empty cells are filled with the training median.

## Run the API

```powershell
uv run uvicorn production_app.api:app --host 127.0.0.1 --port 8000
```

- Swagger UI: <http://127.0.0.1:8000/docs> -> `POST /predict` -> **Try it out** ->
  **Execute** (the body is pre-filled with dataset row 0, selected features only).
- Stop with **Ctrl+C**. After retraining, restart the server to load the new model.

| Request | Status | When | Body |
|---|---|---|---|
| `GET /health` | 200 | model loaded | `{"status":"ok","model_loaded":true,"detail":"Model loaded."}` |
| `GET /health` | 503 | model missing, broken or not matching the feature list | `{"status":"unavailable","model_loaded":false,"detail":"The model is not available. ..."}` |
| `POST /predict` | 200 | valid input | `{"predicted_class":0,"predicted_label":"malignant","probability":1.0}` |
| `POST /predict` | 422 | invalid input (see below) | `{"detail":[{"type":...,"loc":[...],"msg":...}]}` |
| `POST /predict` | 503 | model not available | `{"detail":"The model is not available. Train it with 'uv run python run.py train' and check the server logs."}` |

`predicted_class`: **0 = malignant, 1 = benign**; `probability` is the model's
probability for the predicted class. Errors never contain stack traces, file paths or
your input values; details go to the server log only.

### Request

A complete valid request (dataset row 0, the 10 selected features):

```json
{
  "features": {
    "mean radius": 17.99,
    "mean perimeter": 122.8,
    "mean area": 1001.0,
    "mean concavity": 0.3001,
    "mean concave points": 0.1471,
    "worst radius": 25.38,
    "worst perimeter": 184.6,
    "worst area": 2019.0,
    "worst concavity": 0.7119,
    "worst concave points": 0.2654
  }
}
```

Real response: `{"predicted_class":0,"predicted_label":"malignant","probability":1.0}`

Rules: all 10 names exactly once; JSON numbers only (`"17.99"` as a string, `true`
and `null` are rejected, not converted); no `NaN` / `Infinity`; no other keys. The
20 removed features are **rejected**, so a Task 02 request with all 30 features
now gets 422. Key order does not matter: the API reorders values to the model's order.

Real 422 example, `"mean texture"` (a removed feature) added:

```json
{"detail":[{"type":"extra_forbidden","loc":["body","features","mean texture"],"msg":"Extra inputs are not permitted"}]}
```

Other real 422 messages: missing field -> `"Field required"`; string, boolean or null
-> `"Input should be a valid number"`; NaN / Infinity -> `"Input should be a finite
number"`; broken JSON -> `"JSON decode error"`.

### Example calls (PowerShell, second window)

```powershell
uv run python -c "import json; from production_app.schemas import EXAMPLE_FEATURES; open('request.json', 'w').write(json.dumps({'features': EXAMPLE_FEATURES}, indent=2))"
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -InFile request.json
curl.exe -s -w "  HTTP %{http_code}`n" -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@request.json"
```

The first line writes the valid request above to `request.json` (ignored by Git).
`Invoke-RestMethod` raises an error for 4xx/5xx; `curl.exe` shows any status and body.

## Run the Streamlit app

With the API running (locally or in Docker), in a second window:

```powershell
uv run streamlit run streamlit_app.py
```

Open <http://localhost:8501>. Click **Use sample values (dataset row 0)** (or type
your own values), then **Predict**. The page shows the label, the class and the
probability. Empty fields are reported, never filled with zeros.

The app only talks to the API over HTTP (`POST {API_URL}/predict`, 5-second timeout);
it never loads the model. Set `API_URL` in `.env`, or for one session:

```powershell
$env:API_URL = "http://127.0.0.1:8010"; uv run streamlit run streamlit_app.py
```

It shows a clear message for invalid input (422), an unreachable API, a timeout, a
missing model (503) and an unexpected response.

## Run the API in Docker

The image contains only the API (Python 3.13 slim, runtime packages from `uv.lock`,
`production_app/` with the feature list), no dev tools, Streamlit, tests, notebook,
`.env` or Git files. It does **not** contain the model and never trains: train on the
host first, then mount `models/` **read-only**. Run from the project folder (paths with
spaces work because `${PWD}` is quoted):

```powershell
uv run python run.py train                                   # once, on the host
docker build -t breast-cancer-api:task03 .
docker run -d --init --name bc-api -p 8010:8000 -v "${PWD}\models:/app/models:ro" breast-cancer-api:task03
docker logs bc-api                                           # "Loaded model from /app/models/..."
Invoke-RestMethod http://127.0.0.1:8010/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8010/predict -ContentType 'application/json' -InFile request.json
```

- `-p 8010:8000`: host port 8010 -> container port 8000 (Uvicorn listens on `0.0.0.0:8000`
  inside). Swagger: <http://127.0.0.1:8010/docs>.
- `MODEL_PATH` defaults to `models/breast_cancer_pipeline.joblib`, resolved from `/app`,
  which is exactly where the volume is mounted.
- `--init` lets the container stop cleanly.
- Point Streamlit at it: `$env:API_URL = "http://127.0.0.1:8010"; uv run streamlit run streamlit_app.py`.
- Without a mounted model, `/health` and `/predict` return 503.

Stop and remove the container:

```powershell
docker stop bc-api
docker rm bc-api
```

## Tests and code quality

```powershell
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run black --check .
uv run pre-commit run --all-files
```

The tests need no server, Docker, network or existing model: each test trains or
saves into a temporary folder, and FastAPI's `TestClient` runs the app in-process with
its startup code. Covered: fewer, ordered features; the selector sees training rows only;
the tracked feature list matches training; the saved model reloads and predicts the
10-column shape without refitting, with identical predictions; an old 30-feature model
is refused; broken feature lists are rejected; 30- and 10-column CSVs give the same
result; `/health` 200; valid `/predict` 200 equal to direct inference; shuffled keys;
422 for missing, removed, misspelled, extra, string, boolean, null, NaN, Infinity and
broken JSON; missing or incompatible model -> 503 without internal details; UI payload,
API schema, feature list and model agree; Streamlit HTTP helper for 200, 422, 503,
unreachable, timeout and unexpected responses; plus the Task 01 / 02 tests.

## Troubleshooting

| Problem | Fix |
|---|---|
| `/health` returns 503 | Run `uv run python run.py train`, check `MODEL_PATH`, read the server log (it says if the model is missing or does not match the feature list). Restart the API after retraining. |
| `uv` is not recognized | Install uv, or use `python -m uv ...` if installed with pip. |
| Port 8000 / 8010 / 8501 in use | Choose another port (`--port 8001`, `-p 8011:8000`, `--server.port 8502`) and update `API_URL`. |
| Streamlit: "Cannot reach the API" | Start the API or container and check `API_URL`. |
| 422 with `extra_forbidden` for a feature | That feature was removed by feature selection; send only the 10 listed features. |
| Docker: `docker` not found / cannot connect | Start Docker Desktop. |
| Container 503 | Train on the host first and check the `-v` mount path; see `docker logs bc-api`. |
| `Configuration error` at startup | Fix the named value in `.env`. |

## Demo sequence

1. `uv run python run.py train`: show the baseline vs selected table in the log.
2. `docker run ...` (above), `docker logs bc-api`, open <http://127.0.0.1:8010/health>.
3. `$env:API_URL = "http://127.0.0.1:8010"; uv run streamlit run streamlit_app.py`:
   sample values -> **Predict** -> *malignant (class 0), 100.00 %*.
4. Swagger `/docs` on port 8010: send the example, then add `"mean texture"` -> 422.
5. Explain the architecture (How it works) and the honest results.
6. `docker stop bc-api` and `docker rm bc-api`.

## What was verified

Checked on Windows 11 on 2026-12-29 (Python 3.13, uv 0.13.13, Docker Desktop 29.9.2):

- Task 02 baseline reproduced before any change: 455 / 114 rows, accuracy 0.9825,
  macro F1 0.9812, confusion `[[41, 1], [1, 71]]`; starting test suite 28 passed.
- `run.py train` -> the metrics and 10 features above; retraining writes an identical
  `selected_features.json`.
- CLI `predict` (held-out rows, 10-column and 30-column CSVs) in a new process.
- Local API: `/health` 200, Swagger example 200, the PowerShell `Invoke-RestMethod`
  and `curl.exe` commands above.
- Docker: image built; container `/health` 200, `/docs` 200, valid `/predict` 200;
  shuffled keys 200 with the same result; missing, removed, extra, string, boolean,
  null, NaN, all-30-features and broken-JSON requests 422 with no leaked details;
  a container without a model answered 503 on both endpoints; the read-only mount
  refused writes; the model file's SHA-256 was unchanged after predictions.
- Streamlit against the local API and against the container: dataset row 0 ->
  malignant (class 0), 100.00 %; the request appeared in the container log; empty
  form and a stopped API gave clear messages.
- The same sample gives the same answer everywhere: row 0 -> malignant, 1.0 in CLI,
  API, container and Streamlit; held-out row 501 -> malignant, 0.6163 in CLI and API.
- `uv sync --locked`, `pytest` (67 passed), `ruff check`, `black --check`,
  `pre-commit run --all-files` all pass.

## Limitations

- Educational project on a small public dataset; not validated for clinical use.
- The 10-feature model is less accurate than the 30-feature baseline on this split.
- k = 10 is a fixed design choice; the filter can keep redundant features.
- One random split of 114 test rows; no cross-validation or confidence intervals.
- The API loads the model once; restart it after retraining.
