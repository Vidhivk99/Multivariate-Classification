"""Command-line entry point for running optimized classification experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

from .data import DatasetSplit, load_dataset
from .evaluation import EvaluationResult
from .evaluation import evaluate_model, save_confusion_matrix, save_pca_explained_variance_plot, summarize_results
from .models import (
    BaseLearningAlgorithm,
    KerasDnnLearningAlgorithm,
    LogisticRegressionLearningAlgorithm,
    NumpyDnnLearningAlgorithm,
    RandomForestLearningAlgorithm,
    RadialBasisSvmLearningAlgorithm,
    RadialBasisSvmPcaLearningAlgorithm,
)


ModelFactory = Callable[[bool, DatasetSplit], BaseLearningAlgorithm]


def build_model_registry() -> dict[str, ModelFactory]:
    """Returns the supported experiment registry."""

    return {
        "logistic": lambda fast, dataset: LogisticRegressionLearningAlgorithm(max_iter=600 if fast else 1000),
        "svm": lambda fast, dataset: RadialBasisSvmLearningAlgorithm(cost=5.0 if fast else 10.0),
        "svm-pca": lambda fast, dataset: RadialBasisSvmPcaLearningAlgorithm(
            num_pca_components=min(43 if fast else 87, dataset.input_dim),
            cost=5.0 if fast else 10.0,
        ),
        "random-forest": lambda fast, dataset: RandomForestLearningAlgorithm(
            n_estimators=150 if fast else 300,
            max_depth=18 if fast else None,
        ),
        "numpy-dnn": lambda fast, dataset: NumpyDnnLearningAlgorithm(
            hidden_layers=(64, 32)
            if dataset.name == "digits"
            else ((128, 64) if fast else (256, 128)),
            epochs=40 if dataset.name == "digits" else (15 if fast else 30),
            learning_rate=0.05 if dataset.name == "digits" else (0.02 if fast else 0.01),
            batch_size=32 if dataset.name == "digits" else (128 if fast else 256),
            patience=6 if dataset.name == "digits" else (4 if fast else 6),
            verbose=not fast,
        ),
        "keras-dnn": lambda fast, dataset: KerasDnnLearningAlgorithm(
            hidden_layers=(128, 64) if fast else (256, 128),
            epochs=12 if fast else 40,
            patience=3 if fast else 5,
            batch_size=64 if fast else 128,
            dropout_rate=0.1 if fast else 0.2,
            verbose=0,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parses CLI arguments."""

    parser = argparse.ArgumentParser(
        description="Run optimized multivariate classification experiments.",
    )
    parser.add_argument(
        "--dataset",
        choices=("digits", "mnist"),
        default="mnist",
        help="Dataset to benchmark. 'digits' is built in and works offline.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic", "svm-pca", "random-forest", "numpy-dnn"],
        help="Subset of models to run.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use smaller models and optional subsampling for faster iteration.",
    )
    parser.add_argument(
        "--data-home",
        default="./data",
        help="Cache directory for OpenML downloads.",
    )
    parser.add_argument(
        "--output-dir",
        default="./outputs",
        help="Directory for metrics and plots.",
    )
    parser.add_argument(
        "--save-plots",
        action="store_true",
        help="Persist confusion matrices and the PCA variance chart.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Also save a machine-readable metrics file.",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print available models and exit.",
    )
    return parser.parse_args()


def main() -> None:
    """Runs the experiment driver."""

    args = parse_args()
    registry = build_model_registry()

    if args.list_models:
        print("\n".join(sorted(registry)))
        return

    unknown_models = sorted(set(args.models) - set(registry))
    if unknown_models:
        raise SystemExit(f"Unknown models requested: {', '.join(unknown_models)}")

    dataset = load_dataset(
        args.dataset,
        data_home=args.data_home,
        max_train_samples=4000 if args.fast and args.dataset == "mnist" else None,
        max_val_samples=1000 if args.fast and args.dataset == "mnist" else None,
        max_test_samples=1000 if args.fast and args.dataset == "mnist" else None,
    )
    results = run_experiments(dataset, args.models, args.fast)
    print(summarize_results(results))

    output_dir = Path(args.output_dir)
    if args.save_plots:
        save_artifacts(output_dir=output_dir, dataset=dataset, results=results)
    if args.json:
        save_metrics_json(output_dir=output_dir, dataset=dataset, results=results)


def run_experiments(
    dataset: DatasetSplit,
    selected_models: list[str],
    fast: bool,
) -> list[EvaluationResult]:
    """Evaluates each requested model in order."""

    registry = build_model_registry()
    results: list[EvaluationResult] = []
    for model_name in selected_models:
        learning_algo = registry[model_name](fast, dataset)
        result = evaluate_model(
            learning_algo,
            x_train=dataset.x_train,
            y_train=dataset.y_train,
            x_val=dataset.x_val,
            y_val=dataset.y_val,
            x_test=dataset.x_test,
            y_test=dataset.y_test,
        )
        results.append(result)
    return results


def save_artifacts(*, output_dir: Path, dataset: DatasetSplit, results: list[EvaluationResult]) -> None:
    """Saves plots to disk."""

    dataset_dir = output_dir / dataset.name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    save_pca_explained_variance_plot(
        dataset.x_train,
        output_path=dataset_dir / "pca_explained_variance.png",
    )
    for result in results:
        safe_name = result.model_name.lower().replace(" ", "_")
        save_confusion_matrix(
            result,
            class_names=dataset.class_names,
            output_path=dataset_dir / f"{safe_name}_confusion_matrix.png",
        )


def save_metrics_json(*, output_dir: Path, dataset: DatasetSplit, results: list[EvaluationResult]) -> None:
    """Writes structured metrics to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": dataset.name,
        "results": [
            {
                "model_name": result.model_name,
                "accuracy": result.accuracy,
                "macro_f1": result.macro_f1,
                "weighted_f1": result.weighted_f1,
                "fit_time_seconds": result.fit_time_seconds,
                "predict_time_seconds": result.predict_time_seconds,
                "params": result.params,
                "report": result.report,
            }
            for result in results
        ],
    }
    metrics_path = output_dir / f"{dataset.name}_metrics.json"
    metrics_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
