"""Dataset helpers for the multivariate classification project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.datasets import fetch_openml, load_digits
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplit:
    """Train/validation/test splits plus metadata used by experiments."""

    name: str
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    class_names: tuple[str, ...]

    @property
    def input_dim(self) -> int:
        """Returns the flattened feature width."""
        return int(self.x_train.shape[1])

    @property
    def num_classes(self) -> int:
        """Returns the number of distinct output classes."""
        return len(self.class_names)


def load_dataset(
    name: str = "mnist",
    *,
    random_state: int = 42,
    test_size: float = 0.10,
    validation_size: float = 0.10,
    normalize: bool = True,
    data_home: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    max_test_samples: Optional[int] = None,
) -> DatasetSplit:
    """Loads a supported digit dataset and returns reproducible splits."""

    dataset_name = name.lower()
    if dataset_name == "mnist":
        x, y = _load_mnist(data_home=data_home, normalize=normalize)
    elif dataset_name == "digits":
        x, y = _load_sklearn_digits(normalize=normalize)
    else:
        raise ValueError(f"Unsupported dataset '{name}'. Choose from: digits, mnist.")

    x_trainval, x_test, y_trainval, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_trainval,
        y_trainval,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_trainval,
    )

    x_train, y_train = _limit_split(x_train, y_train, max_train_samples, random_state)
    x_val, y_val = _limit_split(x_val, y_val, max_val_samples, random_state)
    x_test, y_test = _limit_split(x_test, y_test, max_test_samples, random_state)

    class_names = tuple(str(label) for label in sorted(np.unique(y)))
    return DatasetSplit(
        name=dataset_name,
        x_train=x_train.astype(np.float32, copy=False),
        x_val=x_val.astype(np.float32, copy=False),
        x_test=x_test.astype(np.float32, copy=False),
        y_train=y_train.astype(np.int64, copy=False),
        y_val=y_val.astype(np.int64, copy=False),
        y_test=y_test.astype(np.int64, copy=False),
        class_names=class_names,
    )


def _load_mnist(*, data_home: Optional[str], normalize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Loads MNIST from OpenML and returns dense arrays."""

    resolved_data_home = None
    if data_home is not None:
        resolved_data_home = Path(data_home).expanduser()
        resolved_data_home.mkdir(parents=True, exist_ok=True)

    x_raw, y_raw = fetch_openml(
        "mnist_784",
        version=1,
        return_X_y=True,
        as_frame=False,
        data_home=None if resolved_data_home is None else str(resolved_data_home),
    )
    x = x_raw.astype(np.float32, copy=False)
    if normalize:
        x /= 255.0
    y = y_raw.astype(np.int64, copy=False)
    return x, y


def _load_sklearn_digits(*, normalize: bool) -> tuple[np.ndarray, np.ndarray]:
    """Loads the built-in handwritten digits dataset for offline smoke tests."""

    dataset = load_digits()
    x = dataset.data.astype(np.float32, copy=False)
    if normalize:
        x /= 16.0
    y = dataset.target.astype(np.int64, copy=False)
    return x, y


def _limit_split(
    x: np.ndarray,
    y: np.ndarray,
    max_samples: Optional[int],
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Subsamples a split while preserving class balance when requested."""

    if max_samples is None or max_samples >= len(y):
        return x, y
    x_limited, _, y_limited, _ = train_test_split(
        x,
        y,
        train_size=max_samples,
        random_state=random_state,
        stratify=y,
    )
    return x_limited, y_limited
