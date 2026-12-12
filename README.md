# Breast Cancer Classifier: From Notebook to Production Python

## Project goal

The goal of this project is to show how a machine learning experiment grows into a clean,
reproducible Python application. I first explored the data and tried every step in a
Jupyter notebook, and then moved the tested logic into small Python modules with
configuration, logging, error handling, tests and code-quality checks.

The focus is on **engineering and organization**, not on getting the highest accuracy.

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
|   `-- main.py                # runs the training and prediction workflows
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
