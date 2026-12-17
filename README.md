# Breast Cancer Classifier: From Notebook to Production Python

## Project goal

The goal of this project is to show how a machine learning experiment grows into a clean,
reproducible Python application. I first explored the data and tried every step in a
Jupyter notebook, and then moved the tested logic into small Python modules with
configuration, logging, error handling, tests and code-quality checks.

The focus is on **engineering and organization**, not on getting the highest accuracy.

**Task 02** extends the same project with a FastAPI web API that serves the saved
model; see [Task 02: serving the saved model with FastAPI](#task-02-serving-the-saved-model-with-fastapi).

## Dataset

**Breast Cancer Wisconsin (Diagnostic)**, which ships with scikit-learn
(`sklearn.datasets.load_breast_cancer`), so nothing has to be downloaded.

| Property | Value |
|---|---|
| Samples | 569 |
| Features | 30 numeric measurements of cell nuclei (radius, texture, area, ...) |
| Classes | `0 = malignant` (212), `1 = benign` (357) |
| Missing values | none |

## ML pipeline

```
Load data -> Inspect -> Split train/test (80/20, stratified)
          -> Preprocess (median imputer + StandardScaler)
          -> Fit Logistic Regression -> Evaluate on the test set
          -> Save the fitted pipeline (joblib) -> Reload -> Predict
```

The imputer, the scaler and the model are joined in one scikit-learn `Pipeline`.
Because the whole pipeline is fitted with `fit(X_train, y_train)`, the scaler learns its
means and standard deviations **from the training data only**, so no information from
the test set leaks into training. The same fitted pipeline is saved, so prediction uses
exactly the same preprocessing.

## Model choice

**Logistic Regression.** It is simple, fast, easy to explain, and works very well on this
dataset once the features are standardized. The assignment asks for a straightforward
model without advanced tuning, so I kept the default settings (only `max_iter` is raised
so the solver always converges).

## Evaluation results

Test set: 114 samples (20 %), random seed 42.

| Metric (macro average) | Score |
|---|---|
| Accuracy | 0.9825 |
| Precision | 0.9812 |
| Recall | 0.9812 |
| F1 | 0.9812 |

Confusion matrix (rows = true class, columns = predicted class):

|  | predicted malignant | predicted benign |
|---|---|---|
| **true malignant** | 41 | 1 |
| **true benign** | 1 | 71 |

For comparison, always guessing "benign" would only reach about 0.63 accuracy.

## Folder structure

```
ml-production-project/
|-- notebooks/
|   `-- 01_exploration.ipynb   # Stage A: experiments and the validated baseline
|-- production_app/            # Stage B: the real application (source of truth)
|   |-- __init__.py            # marks the folder as a package
|   |-- config.py              # reads settings from environment / .env
|   |-- logging_config.py      # sets up logging once, gives loggers to modules
|   |-- data.py                # loads, summarizes and splits the data; reads CSV input
|   |-- preprocessing.py       # imputer + scaler (fitted only on training data)
|   |-- training.py            # builds the model + pipeline and fits it
|   |-- evaluation.py          # accuracy, precision, recall, F1, confusion matrix
|   |-- model_service.py       # save / load with joblib, validate input, predict
|   |-- main.py                # runs the training and prediction workflows
|   |-- schemas.py             # Task 02: Pydantic request / response models
|   `-- api.py                 # Task 02: FastAPI app (/health, /predict)
|-- models/                    # saved pipeline + held-out test rows (created by training)
|-- data/sample_input.csv      # 3 example rows for trying prediction from a CSV
|-- tests/                     # small pytest checks (pipeline, inputs, config, CLI)
|-- run.py                     # command line entry point (train / predict)
|-- .env.example               # documented settings with safe example values
|-- .gitignore
|-- .pre-commit-config.yaml    # Ruff + Black + basic file checks
|-- pyproject.toml             # dependencies and tool settings
|-- uv.lock                    # exact versions for a reproducible environment
`-- README.md
```

The trained model and the held-out rows file are not committed to Git; running training
recreates both.

## Installation and execution guide

### 1. Prerequisites

- **Git**
- **uv** (Python package and project manager). Install it with one of:
  - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
  - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - or, if you already have Python: `pip install uv`
- **Python 3.13** - you do not need to install it yourself; uv downloads it automatically
  if it is missing (the version is pinned in `.python-version`).
- **VS Code** (recommended) with the Python and Jupyter extensions.

### 2. Get the code

```bash
git clone https://github.com/Ahmad-Joker/ml-production-project.git
cd ml-production-project
```

### 3. Create the virtual environment and install dependencies

```bash
uv sync --locked
```

This creates `.venv/` and installs the exact versions from `uv.lock`
(`--locked` stops with an error instead of silently changing the lock file)
(runtime packages plus the dev tools: Ruff, Black, pre-commit, pytest, Jupyter kernel).
In VS Code, choose the interpreter `.venv` (Ctrl+Shift+P -> "Python: Select Interpreter").

### 4. Configure environment variables

Copy the example file and change values if you want to:

```bash
cp .env.example .env          # macOS / Linux / Git Bash
copy .env.example .env        # Windows cmd / PowerShell
```

| Variable | Meaning | Default |
|---|---|---|
| `APP_ENV` | environment name, shown in the logs | `development` |
| `LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` | `INFO` |
| `MODEL_PATH` | where the pipeline is saved/loaded | `models/breast_cancer_pipeline.joblib` |
| `TEST_SIZE` | share of data used for testing (between 0 and 1) | `0.2` |
| `RANDOM_SEED` | seed for a reproducible split/model (0 or more) | `42` |
| `MAX_ITER` | max iterations of Logistic Regression (1 or more) | `1000` |

If there is no `.env` file, these defaults are used. There are no secrets in this project.
Every value is checked when the app starts. An invalid value (for example `TEST_SIZE=abc`)
stops the app with one clear line such as
`Configuration error: TEST_SIZE must be a number, got 'abc'` and exit code 1.

### 5. Train the model

```bash
uv run python run.py train
```

This loads and inspects the data, splits it, fits the pipeline, logs the evaluation
metrics, and saves the fitted pipeline to `models/breast_cancer_pipeline.joblib`.
It also saves the held-out test rows to `models/breast_cancer_pipeline_holdout.csv`,
so later demo predictions always use rows this model never trained on, even if
`TEST_SIZE` or `RANDOM_SEED` are changed afterwards.

### 6. Predict with the saved model (no retraining)

```bash
# predict 5 rows from the saved held-out test set (default)
uv run python run.py predict

# choose how many demo rows (must be 1 or more)
uv run python run.py predict --n-samples 10

# predict rows from your own CSV file (it must contain the 30 feature columns)
uv run python run.py predict --input data/sample_input.csv
```

The results are printed as a table (shown at any `LOG_LEVEL`); the `row_id` is the
row's number in the original dataset:

```
       prediction  probability
row_id
256     malignant       1.0000
428        benign       1.0000
501     malignant       0.9936
363        benign       0.5335
564     malignant       1.0000
```

Expected problems are reported with one clear error line and exit code 1:

- running `predict` before `train` ("No saved model ... Run training first")
- a CSV file that does not exist, is empty, or is not valid CSV
- a CSV that is missing feature columns, has non-numeric values, or contains
  infinite values (`inf` / `-inf`)

Empty cells (missing values) are allowed: the pipeline fills them with the median
learned from the training data. `--n-samples` must be a whole number of 1 or more.

### 7. Run the notebook (optional)

Open `notebooks/01_exploration.ipynb` in VS Code, select the `.venv` kernel, and run all
cells. The notebook is only the experimentation record; the application does not depend
on it.

### 8. Tests and code quality

```bash
uv run pytest                         # run the tests
uv run ruff check .                   # lint
uv run black --check .                # formatting check
uv run pre-commit install             # run the hooks automatically before each commit
uv run pre-commit run --all-files     # run all hooks now
```

## Engineering notes

- **Configuration:** no runtime choice is hardcoded; everything goes through `config.py`.
- **Logging:** dataset loading, training start/end, metrics, save/load, every prediction
  and every expected failure are logged. The only `print()` is the final prediction
  table, because that is the program's output rather than an operational event.
- **Exceptions:** expected problems (invalid configuration, missing model, missing or
  broken input file, invalid input) are caught in `run.py` and logged as one line;
  unexpected errors are not caught, so real bugs are never hidden.
- **Serialization:** the complete fitted pipeline (preprocessing + model) is saved with
  joblib, and prediction loads that same file.

---

## Task 02: serving the saved model with FastAPI

### What Task 02 adds to Task 01

Task 01 trains the pipeline and predicts from the command line. Task 02 keeps all of
that unchanged and adds a small **web API**, so other programs can send one
observation as JSON over HTTP and get a prediction back.

| New / changed file | What it does |
|---|---|
| `production_app/schemas.py` (new) | Pydantic models: the request (all 30 features) and the responses |
| `production_app/api.py` (new) | FastAPI app with `GET /health` and `POST /predict` |
| `production_app/model_service.py` (extended) | `load_checked_model()` loads and checks the saved pipeline; `predict_one()` predicts one observation by reusing the existing `predict()` |
| `production_app/data.py` (extended) | `FEATURE_NAMES`: the 30 feature names in training order, taken from the dataset |
| `pyproject.toml`, `uv.lock` | new dependencies: `fastapi` and `uvicorn` (the server that runs the app) |

The API uses the **same saved pipeline**, settings (`MODEL_PATH` in `config.py`),
feature names, feature order and class labels as Task 01. It never trains, refits or
splits data during a request.

### How a request flows through the API

```
HTTP/JSON request
  -> FastAPI endpoint (api.py)
  -> Pydantic validation (schemas.py): 30 features, numbers only, finite
  -> one-row DataFrame in training feature order (model_service.predict_one)
  -> saved fitted pipeline: imputer -> scaler -> Logistic Regression
  -> JSON response {predicted_class, predicted_label, probability}
```

Because the saved object is the whole fitted pipeline, the API applies exactly the
same preprocessing (median imputer and scaler learned on the training data) as
training did.

### Run the API (fresh clone, Windows PowerShell)

```powershell
git clone https://github.com/Ahmad-Joker/ml-production-project.git
cd ml-production-project
uv sync --locked
copy .env.example .env               # optional: only if you want to change settings
uv run python run.py train           # once: creates models/breast_cancer_pipeline.joblib
uv run uvicorn production_app.api:app --host 127.0.0.1 --port 8000
```

The trained model is not stored in Git, so `run.py train` must be run **once** after
cloning. On macOS / Linux use `cp` instead of `copy`; the other commands are the same.

- Interactive documentation (Swagger UI): <http://127.0.0.1:8000/docs>. Open
  `POST /predict`, click **Try it out** and **Execute**: the example body is
  already filled with a real row from the dataset.
- Stop the server with **Ctrl+C** in the terminal where it runs.
- The API reads `MODEL_PATH` (and `LOG_LEVEL`) from `.env` / environment variables,
  just like the CLI. Without a `.env` file the default
  `models/breast_cancer_pipeline.joblib` is used.

### Endpoints and status codes

| Request | Status | When | JSON body |
|---|---|---|---|
| `GET /health` | **200** | the model is loaded | `{"status": "ok", "model_loaded": true, "detail": "Model loaded."}` |
| `GET /health` | **503** | the model file is missing or cannot be used | `{"status": "unavailable", "model_loaded": false, "detail": "The model is not available. ..."}` |
| `POST /predict` | **200** | valid input | `{"predicted_class": 0, "predicted_label": "malignant", "probability": 1.0}` |
| `POST /predict` | **422** | missing, extra, non-numeric, NaN or infinite feature, or broken JSON | `{"detail": [{"type": ..., "loc": [...], "msg": ...}]}` |
| `POST /predict` | **503** | the model is not available | `{"detail": "The model is not available. Train it with 'uv run python run.py train' and check the server logs."}` |

Error responses never contain stack traces, file paths or internal error messages;
those details are written only to the server log.

Class labels: `predicted_class` **0 = `malignant`**, **1 = `benign`**.
`probability` is the model's probability (0 to 1) for the predicted class.
Logistic Regression supports `predict_proba`, so this score is real model output.

### Request format

The body is one JSON object with a `features` object holding **all 30 features,
each exactly once**, using the exact names from the dataset (they contain spaces):

```json
{
  "features": {
    "mean radius": 17.99,
    "mean texture": 10.38,
    "...": "... all 30 features ...",
    "worst fractal dimension": 0.1189
  }
}
```

The 30 required feature names (10 measurements x 3 statistics):

| Measurement | Mean | Standard error | Worst |
|---|---|---|---|
| radius | `mean radius` | `radius error` | `worst radius` |
| texture | `mean texture` | `texture error` | `worst texture` |
| perimeter | `mean perimeter` | `perimeter error` | `worst perimeter` |
| area | `mean area` | `area error` | `worst area` |
| smoothness | `mean smoothness` | `smoothness error` | `worst smoothness` |
| compactness | `mean compactness` | `compactness error` | `worst compactness` |
| concavity | `mean concavity` | `concavity error` | `worst concavity` |
| concave points | `mean concave points` | `concave points error` | `worst concave points` |
| symmetry | `mean symmetry` | `symmetry error` | `worst symmetry` |
| fractal dimension | `mean fractal dimension` | `fractal dimension error` | `worst fractal dimension` |

Validation rules (checked by Pydantic before the model is used):

- every one of the 30 names is required; an unknown or misspelled name is rejected;
- values must be JSON numbers (`17.99` or `18`). Strings such as `"17.99"` and
  booleans such as `true` are rejected on purpose instead of being converted;
- `NaN` and `Infinity` are rejected.

The order of the keys in the JSON does not matter: the API always puts the values
into the order the model was trained with.

### Example requests (Windows PowerShell)

Create a complete, valid `request.json` from the first row of the dataset, so you do
not have to type 30 values (run in the project folder; works in PowerShell and bash):

```powershell
uv run python -c "import json; from sklearn.datasets import load_breast_cancer; row = load_breast_cancer(as_frame=True).data.iloc[0]; open('request.json', 'w').write(json.dumps({'features': row.to_dict()}, indent=2))"
```

`request.json` is listed in `.gitignore`. With the server running, in a **second**
PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -InFile request.json
```

`Invoke-RestMethod` shows only successful answers (for 4xx/5xx it raises an error).
To see the status code and the JSON of any answer, use `curl.exe` (built into
Windows 11):

```powershell
curl.exe -s -w "  HTTP %{http_code}`n" -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@request.json"
```

Real output: `{"predicted_class":0,"predicted_label":"malignant","probability":1.0}  HTTP 200`

On macOS / Linux: `curl -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary @request.json`.

### Validation error examples (real responses, HTTP 422)

Missing `mean radius`:

```json
{"detail":[{"type":"missing","loc":["body","features","mean radius"],"msg":"Field required"}]}
```

`"mean texture": "abc"` (also returned for `"17.5"` as a string, or `true`):

```json
{"detail":[{"type":"float_type","loc":["body","features","mean texture"],"msg":"Input should be a valid number"}]}
```

`"mean area": NaN` or `Infinity`:

```json
{"detail":[{"type":"finite_number","loc":["body","features","mean area"],"msg":"Input should be a finite number"}]}
```

Misspelled name `"mean radiuss"`:

```json
{"detail":[{"type":"extra_forbidden","loc":["body","features","mean radiuss"],"msg":"Extra inputs are not permitted"}]}
```

### When is the model loaded?

- The pipeline is loaded **once, when the server starts**, and kept in memory. Every
  request reuses it; a request never reads, writes, trains or refits the model.
- On loading, the API checks that the file is the expected model: it can predict
  probabilities, expects exactly the 30 features in the training order, and has 2 classes.
- If the model is missing or broken at startup, the server **still starts**: `/health`
  answers 503 and `/predict` answers 503. Each new request tries to load the model
  again, so as soon as you run `uv run python run.py train`, the API becomes healthy
  **without a restart**.
- Once a model is loaded it is kept. If you retrain while the server is running,
  **restart the server** (Ctrl+C, then start it again) to use the new model.

### Troubleshooting

| Problem | Fix |
|---|---|
| `/health` returns 503 | Run `uv run python run.py train`, check `MODEL_PATH` in `.env`, then read the server log for the exact reason. |
| `uv` is not recognized | Install uv (see Prerequisites) or, if you installed it with pip, use `python -m uv ...` instead of `uv ...`. |
| Port 8000 is already in use | Start on another port, e.g. `--port 8001`, and use that port in the URLs. |
| 422 response | Read `loc` and `msg`: they name the exact feature and the problem. |
| `Invoke-RestMethod` shows a red error | That is how it reports 4xx/5xx; use the `curl.exe` command above to see the JSON body. |
| The server does not start and logs `Configuration error` / `ConfigError` | A value in `.env` is invalid (e.g. `TEST_SIZE=abc`); fix it as described in Task 01 step 4. |
