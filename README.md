# Multivariate Classification

This repository started as a single Colab notebook for comparing multiclass classifiers on handwritten digit recognition. It now includes a reusable Python package that keeps the original MNIST workflow, but makes the project easier to run, extend, and benchmark outside the notebook.

The original coursework notebook is still here:
- `Multiclass_Classification.ipynb`

The optimized project code now lives here:
- `multivariate_classification/`

## What Changed

- Moved the experiment logic out of the notebook into reusable Python modules.
- Added reproducible data loading with stratified train, validation, and test splits.
- Added an offline `digits` dataset option for smoke tests when OpenML access is unavailable.
- Replaced duplicated notebook code with shared evaluation utilities.
- Added faster and cleaner model wrappers with stronger defaults.
- Added a vectorized NumPy neural network with mini-batch training and early stopping.
- Added a configurable Keras model with dropout and early stopping.
- Added a command-line runner for benchmarking multiple models in one place.

## Project Structure

```text
.
├── Multiclass_Classification.ipynb
├── multivariate_classification
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── data.py
│   ├── evaluation.py
│   └── models.py
└── pyproject.toml
```

## Models Included

- Logistic Regression
- RBF SVM
- PCA + RBF SVM
- Random Forest
- Vectorized NumPy DNN
- Keras Feedforward DNN

## Quick Start

Install the core dependencies:

```bash
python3 -m pip install -e .
```

Install deep-learning support too:

```bash
python3 -m pip install -e '.[deep]'
```

List available models:

```bash
python3 -m multivariate_classification --list-models
```

Run a fast offline smoke test:

```bash
python3 -m multivariate_classification --dataset digits --fast --models logistic svm-pca random-forest numpy-dnn
```

Run MNIST experiments and save plots and JSON metrics:

```bash
python3 -m multivariate_classification --dataset mnist --models logistic svm svm-pca random-forest keras-dnn --save-plots --json
```

## Notes

- `digits` is built into scikit-learn, so it works without downloading anything.
- `mnist` uses OpenML and caches data under `./data` by default.
- The notebook remains useful for the original homework narrative, while the package is the cleaner path for future experimentation.
