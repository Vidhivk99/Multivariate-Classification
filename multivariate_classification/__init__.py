"""Utilities for benchmarking multivariate classifiers on digit datasets."""

from .data import DatasetSplit, load_dataset
from .evaluation import EvaluationResult, evaluate_model, save_confusion_matrix, summarize_results
from .models import (
    BaseLearningAlgorithm,
    KerasDnnLearningAlgorithm,
    LogisticRegressionLearningAlgorithm,
    NumpyDnnLearningAlgorithm,
    RandomForestLearningAlgorithm,
    RadialBasisSvmLearningAlgorithm,
    RadialBasisSvmPcaLearningAlgorithm,
)

__all__ = [
    "BaseLearningAlgorithm",
    "DatasetSplit",
    "EvaluationResult",
    "KerasDnnLearningAlgorithm",
    "LogisticRegressionLearningAlgorithm",
    "NumpyDnnLearningAlgorithm",
    "RandomForestLearningAlgorithm",
    "RadialBasisSvmLearningAlgorithm",
    "RadialBasisSvmPcaLearningAlgorithm",
    "evaluate_model",
    "load_dataset",
    "save_confusion_matrix",
    "summarize_results",
]
