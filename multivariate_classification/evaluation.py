"""Evaluation utilities for the multivariate classification project."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_cache_root = Path(tempfile.gettempdir()) / "multivariate_classification_cache"
_cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root))
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .models import BaseLearningAlgorithm


@dataclass(frozen=True)
class EvaluationResult:
    """Structured experiment output."""

    model_name: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    fit_time_seconds: float
    predict_time_seconds: float
    confusion: np.ndarray
    report: dict[str, Any]
    y_true: np.ndarray
    y_pred: np.ndarray
    params: dict[str, Any]


def evaluate_model(
    learning_algo: BaseLearningAlgorithm,
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
) -> EvaluationResult:
    """Fits a model and returns standardized evaluation metrics."""

    fit_start = time.perf_counter()
    learning_algo.fit(x_train, y_train, x_val, y_val)
    fit_time_seconds = time.perf_counter() - fit_start

    predict_start = time.perf_counter()
    y_pred = learning_algo.predict(x_test)
    predict_time_seconds = time.perf_counter() - predict_start

    return EvaluationResult(
        model_name=learning_algo.name,
        accuracy=float(accuracy_score(y_test, y_pred)),
        macro_f1=float(f1_score(y_test, y_pred, average="macro")),
        weighted_f1=float(f1_score(y_test, y_pred, average="weighted")),
        fit_time_seconds=fit_time_seconds,
        predict_time_seconds=predict_time_seconds,
        confusion=confusion_matrix(y_test, y_pred),
        report=classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        y_true=y_test,
        y_pred=np.asarray(y_pred),
        params=learning_algo.get_params(),
    )


def summarize_results(results: list[EvaluationResult]) -> str:
    """Builds a compact text table for experiment summaries."""

    if not results:
        return "No results available."

    headers = ("Model", "Accuracy", "Macro F1", "Fit (s)", "Predict (s)")
    rows = [
        (
            result.model_name,
            f"{result.accuracy:.4f}",
            f"{result.macro_f1:.4f}",
            f"{result.fit_time_seconds:.2f}",
            f"{result.predict_time_seconds:.2f}",
        )
        for result in results
    ]

    widths = [
        max(len(str(value)) for value in (header, *(row[column] for row in rows)))
        for column, header in enumerate(headers)
    ]
    lines = [
        "  ".join(str(value).ljust(widths[index]) for index, value in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    for row in rows:
        lines.append("  ".join(str(value).ljust(widths[index]) for index, value in enumerate(row)))
    return "\n".join(lines)


def save_confusion_matrix(
    result: EvaluationResult,
    *,
    class_names: tuple[str, ...],
    output_path: str | Path,
) -> Path:
    """Saves a confusion-matrix heatmap."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(8, 8))
    image = axis.imshow(result.confusion, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(class_names)))
    axis.set_yticks(range(len(class_names)))
    axis.set_xticklabels(class_names)
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(result.model_name)

    threshold = result.confusion.max() / 2 if result.confusion.size else 0
    for row_index in range(result.confusion.shape[0]):
        for column_index in range(result.confusion.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(result.confusion[row_index, column_index]),
                ha="center",
                va="center",
                color="white" if result.confusion[row_index, column_index] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output


def save_pca_explained_variance_plot(
    x_train: np.ndarray,
    *,
    output_path: str | Path,
) -> Path:
    """Saves a cumulative explained-variance plot for PCA."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    max_components = max(1, min(x_train.shape[0], x_train.shape[1]) - 1)
    pca = PCA(n_components=max_components, svd_solver="randomized", random_state=42)
    pca.fit(x_train)
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(cumulative_variance, marker="o", linestyle="--", color="tab:red")
    axis.set_xlabel("Number of Components")
    axis.set_ylabel("Cumulative Explained Variance")
    axis.set_title("PCA Explained Variance")
    axis.axhline(0.80, color="tab:green", linestyle=":", linewidth=1)
    axis.axhline(0.90, color="tab:blue", linestyle=":", linewidth=1)
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output
