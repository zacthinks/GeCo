"""Algorithm-independent fitted probability execution shared by committees and exports."""
from __future__ import annotations

from typing import Any

import numpy as np

from geometric_coder.geometry.base import Matrix


def probability_class_index(
    estimator: Any, positive_class: int, *, name: str, allow_single_class: bool = False,
) -> tuple[int, int]:
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ValueError(f"{name} requires a fitted estimator exposing predict_proba.")
    classes = np.asarray(getattr(estimator, "classes_", None))
    if classes.ndim != 1 or len(classes) not in ((1, 2) if allow_single_class else (2,)):
        raise ValueError(f"{name} requires one-dimensional binary fitted classes_.")
    if len(classes) == 2 and classes[0] == classes[1]:
        raise ValueError(f"{name} positive_class must occur once in distinct classes_.")
    positions = np.flatnonzero(classes == positive_class)
    if positions.size != 1:
        raise ValueError(f"{name} positive_class {positive_class!r} must occur once in classes_.")
    return int(positions[0]), len(classes)


def validate_estimator_width(estimator: Any, width: int | None, *, name: str) -> None:
    fitted_width = getattr(estimator, "n_features_in_", None)
    if width is not None and fitted_width is not None and fitted_width != width:
        raise ValueError(f"{name} requires {fitted_width} features, but received {width}.")


def validate_probability_values(values: np.ndarray, *, name: str) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} probabilities must be finite.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError(f"{name} probabilities must lie in [0, 1].")


def estimator_probabilities(
    estimator: Any, matrix: Matrix, *, positive_class: int = 1,
    name: str = "Estimator", allow_single_class: bool = False,
) -> np.ndarray:
    """Execute a fitted probability estimator, including validated empty batches."""
    if len(matrix.shape) != 2:
        raise ValueError(f"{name} requires a two-dimensional input matrix.")
    index, count = probability_class_index(
        estimator, positive_class, name=name, allow_single_class=allow_single_class,
    )
    validate_estimator_width(estimator, int(matrix.shape[1]), name=name)
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=float)
    values = np.asarray(estimator.predict_proba(matrix), dtype=float)
    if values.shape != (int(matrix.shape[0]), count):
        raise ValueError(
            f"{name} predict_proba must return one row per observation "
            "and one column per fitted class."
        )
    validate_probability_values(values, name=name)
    return values[:, index]
