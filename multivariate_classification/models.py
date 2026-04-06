"""Reusable model wrappers for the multivariate classification project."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


class BaseLearningAlgorithm(ABC):
    """Common interface for project models."""

    @abstractmethod
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        """Fits the model on the supplied training split."""

    @abstractmethod
    def predict(self, x_test: np.ndarray) -> np.ndarray:
        """Runs inference on the supplied features."""

    @property
    @abstractmethod
    def name(self) -> str:
        """User-facing algorithm name."""

    def get_params(self) -> dict[str, Any]:
        """Returns model parameters for experiment reporting."""
        return {}


@dataclass
class SklearnLearningAlgorithm(BaseLearningAlgorithm):
    """Thin adapter around a scikit-learn estimator or pipeline."""

    estimator_factory: Callable[[], BaseEstimator]
    display_name: str
    reported_params: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        self._model = self.estimator_factory()

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        del x_val, y_val
        self._model.fit(x_train, y_train)

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        return self._model.predict(x_test)

    @property
    def name(self) -> str:
        return self.display_name

    def get_params(self) -> dict[str, Any]:
        if self.reported_params is not None:
            return dict(self.reported_params)
        return self._model.get_params(deep=False)


class LogisticRegressionLearningAlgorithm(SklearnLearningAlgorithm):
    """Multinomial logistic regression with feature standardization."""

    def __init__(
        self,
        *,
        max_iter: int = 1000,
        c: float = 1.0,
        random_state: int = 42,
    ) -> None:
        def build_estimator() -> Pipeline:
            return Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            C=c,
                            max_iter=max_iter,
                            solver="lbfgs",
                            random_state=random_state,
                        ),
                    ),
                ]
            )

        super().__init__(
            estimator_factory=build_estimator,
            display_name="Logistic Regression",
            reported_params={
                "max_iter": max_iter,
                "C": c,
                "solver": "lbfgs",
                "random_state": random_state,
            },
        )


class RadialBasisSvmLearningAlgorithm(SklearnLearningAlgorithm):
    """RBF-kernel SVM with scaling and a larger cache for faster repeats."""

    def __init__(
        self,
        *,
        cost: float = 10.0,
        gamma: float | str = "scale",
        cache_size: int = 512,
    ) -> None:
        def build_estimator() -> Pipeline:
            return Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        SVC(
                            C=cost,
                            kernel="rbf",
                            gamma=gamma,
                            cache_size=cache_size,
                        ),
                    ),
                ]
            )

        super().__init__(
            estimator_factory=build_estimator,
            display_name="Radial Basis SVM",
            reported_params={
                "C": cost,
                "gamma": gamma,
                "cache_size": cache_size,
            },
        )


class RadialBasisSvmPcaLearningAlgorithm(SklearnLearningAlgorithm):
    """PCA + RBF-kernel SVM pipeline."""

    def __init__(
        self,
        *,
        num_pca_components: int = 87,
        cost: float = 10.0,
        gamma: float | str = "scale",
        cache_size: int = 512,
        random_state: int = 42,
    ) -> None:
        def build_estimator() -> Pipeline:
            return Pipeline(
                steps=[
                    ("scaler", StandardScaler()),
                    (
                        "pca",
                        PCA(
                            n_components=num_pca_components,
                            svd_solver="randomized",
                            random_state=random_state,
                        ),
                    ),
                    (
                        "classifier",
                        SVC(
                            C=cost,
                            kernel="rbf",
                            gamma=gamma,
                            cache_size=cache_size,
                        ),
                    ),
                ]
            )

        super().__init__(
            estimator_factory=build_estimator,
            display_name="Radial Basis SVM with PCA",
            reported_params={
                "n_components": num_pca_components,
                "C": cost,
                "gamma": gamma,
                "cache_size": cache_size,
                "random_state": random_state,
            },
        )


class RandomForestLearningAlgorithm(SklearnLearningAlgorithm):
    """Random forest tuned for stronger out-of-the-box performance."""

    def __init__(
        self,
        *,
        n_estimators: int = 300,
        criterion: str = "entropy",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        max_features: str | int | float | None = "sqrt",
        random_state: int = 42,
    ) -> None:
        def build_estimator() -> RandomForestClassifier:
            return RandomForestClassifier(
                n_estimators=n_estimators,
                criterion=criterion,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                max_features=max_features,
                n_jobs=-1,
                random_state=random_state,
            )

        super().__init__(
            estimator_factory=build_estimator,
            display_name="Random Forest",
            reported_params={
                "n_estimators": n_estimators,
                "criterion": criterion,
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "max_features": max_features,
                "random_state": random_state,
            },
        )


class NumpyDnnLearningAlgorithm(BaseLearningAlgorithm):
    """Vectorized NumPy DNN with mini-batch training and early stopping."""

    def __init__(
        self,
        hidden_layers: Sequence[int] = (256, 128),
        *,
        epochs: int = 25,
        learning_rate: float = 0.01,
        batch_size: int = 256,
        activation: str = "relu",
        patience: int = 5,
        l2: float = 1e-4,
        random_state: int = 42,
        verbose: bool = False,
    ) -> None:
        if activation not in {"relu", "sigmoid"}:
            raise ValueError("activation must be 'relu' or 'sigmoid'")
        self.hidden_layers = tuple(hidden_layers)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.activation = activation
        self.patience = patience
        self.l2 = l2
        self.random_state = random_state
        self.verbose = verbose
        self.training_history: list[dict[str, float]] = []
        self._weights: list[np.ndarray] = []
        self._biases: list[np.ndarray] = []
        self._classes: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "Vectorized NumPy DNN"

    def get_params(self) -> dict[str, Any]:
        return {
            "hidden_layers": self.hidden_layers,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "batch_size": self.batch_size,
            "activation": self.activation,
            "patience": self.patience,
            "l2": self.l2,
            "random_state": self.random_state,
        }

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        rng = np.random.default_rng(self.random_state)
        self._classes = np.unique(y_train)
        output_dim = len(self._classes)
        self._weights, self._biases = self._initialize_parameters(
            input_dim=x_train.shape[1],
            output_dim=output_dim,
            rng=rng,
        )

        y_train_encoded = self._encode_labels(y_train)
        best_accuracy = -np.inf
        best_state: tuple[list[np.ndarray], list[np.ndarray]] | None = None
        epochs_without_improvement = 0
        self.training_history = []

        for epoch in range(1, self.epochs + 1):
            indices = rng.permutation(len(x_train))
            for start in range(0, len(indices), self.batch_size):
                batch_indices = indices[start : start + self.batch_size]
                batch_x = x_train[batch_indices]
                batch_y = y_train_encoded[batch_indices]
                activations, pre_activations = self._forward(batch_x)
                gradients_w, gradients_b = self._backward(
                    batch_x,
                    batch_y,
                    activations,
                    pre_activations,
                )
                self._apply_gradients(gradients_w, gradients_b)

            val_accuracy = self._accuracy(x_val, y_val)
            train_accuracy = self._accuracy(x_train, y_train)
            self.training_history.append(
                {
                    "epoch": float(epoch),
                    "train_accuracy": float(train_accuracy),
                    "val_accuracy": float(val_accuracy),
                }
            )
            if self.verbose:
                print(
                    f"Epoch {epoch:02d}/{self.epochs}: "
                    f"train_acc={train_accuracy:.4f} val_acc={val_accuracy:.4f}"
                )

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_state = (
                    [weight.copy() for weight in self._weights],
                    [bias.copy() for bias in self._biases],
                )
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is not None:
            self._weights, self._biases = best_state

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("Model has not been fitted yet.")
        activations, _ = self._forward(x_test)
        predictions = np.argmax(activations[-1], axis=1)
        return self._classes[predictions]

    def _initialize_parameters(
        self,
        *,
        input_dim: int,
        output_dim: int,
        rng: np.random.Generator,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        layer_sizes = (input_dim, *self.hidden_layers, output_dim)
        weights: list[np.ndarray] = []
        biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            scale = np.sqrt(2.0 / fan_in) if self.activation == "relu" else np.sqrt(1.0 / fan_in)
            weights.append(rng.standard_normal((fan_in, fan_out)).astype(np.float32) * scale)
            biases.append(np.zeros((1, fan_out), dtype=np.float32))
        return weights, biases

    def _forward(
        self,
        x_batch: np.ndarray,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        activations = [x_batch.astype(np.float32, copy=False)]
        pre_activations: list[np.ndarray] = []
        current = activations[0]

        for weight, bias in zip(self._weights[:-1], self._biases[:-1]):
            z_value = current @ weight + bias
            current = self._activate(z_value)
            pre_activations.append(z_value)
            activations.append(current)

        logits = current @ self._weights[-1] + self._biases[-1]
        probabilities = self._softmax(logits)
        pre_activations.append(logits)
        activations.append(probabilities)
        return activations, pre_activations

    def _backward(
        self,
        x_batch: np.ndarray,
        y_batch: np.ndarray,
        activations: list[np.ndarray],
        pre_activations: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        del x_batch
        gradients_w: list[np.ndarray] = [np.empty(0)] * len(self._weights)
        gradients_b: list[np.ndarray] = [np.empty(0)] * len(self._biases)
        delta = (activations[-1] - y_batch) / y_batch.shape[0]

        gradients_w[-1] = activations[-2].T @ delta + self.l2 * self._weights[-1]
        gradients_b[-1] = np.sum(delta, axis=0, keepdims=True)

        for layer_index in range(len(self._weights) - 2, -1, -1):
            delta = (delta @ self._weights[layer_index + 1].T) * self._activation_derivative(
                pre_activations[layer_index]
            )
            gradients_w[layer_index] = activations[layer_index].T @ delta + self.l2 * self._weights[layer_index]
            gradients_b[layer_index] = np.sum(delta, axis=0, keepdims=True)

        return gradients_w, gradients_b

    def _apply_gradients(
        self,
        gradients_w: list[np.ndarray],
        gradients_b: list[np.ndarray],
    ) -> None:
        for index, (gradient_w, gradient_b) in enumerate(zip(gradients_w, gradients_b)):
            self._weights[index] -= self.learning_rate * gradient_w
            self._biases[index] -= self.learning_rate * gradient_b

    def _encode_labels(self, labels: np.ndarray) -> np.ndarray:
        if self._classes is None:
            raise RuntimeError("Classes have not been initialized.")
        mapping = {label: index for index, label in enumerate(self._classes)}
        encoded = np.zeros((labels.shape[0], len(self._classes)), dtype=np.float32)
        for row_index, label in enumerate(labels):
            encoded[row_index, mapping[int(label)]] = 1.0
        return encoded

    def _accuracy(self, features: np.ndarray, labels: np.ndarray) -> float:
        predictions = self.predict(features)
        return float(np.mean(predictions == labels))

    def _activate(self, values: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return np.maximum(values, 0.0)
        return 1.0 / (1.0 + np.exp(-np.clip(values, -250, 250)))

    def _activation_derivative(self, values: np.ndarray) -> np.ndarray:
        if self.activation == "relu":
            return (values > 0.0).astype(np.float32)
        sigma = 1.0 / (1.0 + np.exp(-np.clip(values, -250, 250)))
        return sigma * (1.0 - sigma)

    @staticmethod
    def _softmax(values: np.ndarray) -> np.ndarray:
        stabilized = values - np.max(values, axis=1, keepdims=True)
        exponentials = np.exp(stabilized)
        return exponentials / np.sum(exponentials, axis=1, keepdims=True)


class KerasDnnLearningAlgorithm(BaseLearningAlgorithm):
    """Configurable Keras DNN with dropout and early stopping."""

    def __init__(
        self,
        hidden_layers: Sequence[int] = (256, 128),
        *,
        epochs: int = 40,
        learning_rate: float = 1e-3,
        activation: str = "relu",
        patience: int = 5,
        dropout_rate: float = 0.2,
        batch_size: int = 128,
        random_state: int = 42,
        verbose: int = 0,
    ) -> None:
        self.hidden_layers = tuple(hidden_layers)
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.activation = activation
        self.patience = patience
        self.dropout_rate = dropout_rate
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose
        self._model: Any | None = None
        self._classes: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "Keras Feedforward Neural Network"

    def get_params(self) -> dict[str, Any]:
        return {
            "hidden_layers": self.hidden_layers,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "activation": self.activation,
            "patience": self.patience,
            "dropout_rate": self.dropout_rate,
            "batch_size": self.batch_size,
            "random_state": self.random_state,
        }

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        tf, keras, layers = _import_tensorflow()
        tf.keras.utils.set_random_seed(self.random_state)

        self._classes = np.unique(y_train)
        input_dim = x_train.shape[1]
        output_dim = len(self._classes)
        self._model = keras.Sequential(name="keras_dnn")
        self._model.add(keras.Input(shape=(input_dim,)))
        for units in self.hidden_layers:
            self._model.add(layers.Dense(units, activation=self.activation))
            if self.dropout_rate > 0.0:
                self._model.add(layers.Dropout(self.dropout_rate))
        self._model.add(layers.Dense(output_dim, activation="softmax"))
        self._model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=self.patience,
                restore_best_weights=True,
            )
        ]
        self._model.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=self.verbose,
        )

    def predict(self, x_test: np.ndarray) -> np.ndarray:
        if self._model is None or self._classes is None:
            raise RuntimeError("Model has not been fitted yet.")
        probabilities = self._model.predict(x_test, verbose=0)
        predictions = np.argmax(probabilities, axis=1)
        return self._classes[predictions]


def _import_tensorflow() -> tuple[Any, Any, Any]:
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for KerasDnnLearningAlgorithm. "
            "Install the 'deep' project extra or add tensorflow manually."
        ) from exc
    return tf, keras, layers
