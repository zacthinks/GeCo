"""First-class classifier configurations, fitting, tuning helpers, and scoring for GeCo."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real
from typing import Any, Literal, Protocol

import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from geometric_coder.geometry.base import Matrix
from geometric_coder.preprocessing import FeatureScaleNormalizer

ClassifierAlgorithm = Literal[
    "logistic_l2",
    "logistic_l1",
    "logistic_elasticnet",
    "complement_nb",
    "linear_svm",
    "rbf_svm",
    "decision_tree",
    "random_forest",
    "knn",
]

FEATURE_SCALING_ALGORITHMS = frozenset({
    "logistic_l1", "logistic_l2", "logistic_elasticnet", "linear_svm",
})

SUPPORTED_CLASSIFIER_ALGORITHMS: tuple[ClassifierAlgorithm, ...] = (
    "logistic_l2",
    "logistic_l1",
    "logistic_elasticnet",
    "complement_nb",
    "linear_svm",
    "rbf_svm",
    "decision_tree",
    "random_forest",
    "knn",
)



def _sklearn_uses_l1_ratio_penalty_api() -> bool:
    """Return whether installed scikit-learn uses the post-1.8 penalty API."""
    parts: list[int] = []
    for piece in sklearn_version.split(".")[:2]:
        digits = "".join(character for character in piece if character.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts) >= (1, 8)


_SKLEARN_NEW_LOGISTIC_API = _sklearn_uses_l1_ratio_penalty_api()

CLASSIFIER_ALGORITHM_LABELS: dict[str, str] = {
    "logistic_l2": "Logistic regression · L2",
    "logistic_l1": "Logistic regression · L1",
    "logistic_elasticnet": "Logistic regression · elastic net",
    "complement_nb": "Complement Naive Bayes",
    "linear_svm": "Linear SVM",
    "rbf_svm": "RBF-kernel SVM",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "knn": "k-nearest neighbors",
}


class ProbabilisticEstimator(Protocol):
    """Minimal persisted-estimator interface used by current GeCo classifiers."""

    def predict(self, matrix: Matrix) -> np.ndarray: ...

    def predict_proba(self, matrix: Matrix) -> np.ndarray: ...

    def decision_function(self, matrix: Matrix) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class ClassifierCapabilities:
    """Stable capability metadata used by UI and training orchestration."""

    supports_sparse: bool
    supports_dense: bool
    requires_nonnegative: bool
    probability_output: bool
    decision_score_output: bool
    uncertainty_kind: str
    tunable_parameters: tuple[str, ...]


_CLASSIFIER_CAPABILITIES: dict[str, ClassifierCapabilities] = {
    "logistic_l2": ClassifierCapabilities(
        True, True, False, True, True, "probability_distance", ("regularization",)
    ),
    "logistic_l1": ClassifierCapabilities(
        True, True, False, True, True, "probability_distance", ("regularization",)
    ),
    "logistic_elasticnet": ClassifierCapabilities(
        True,
        True,
        False,
        True,
        True,
        "probability_distance",
        ("regularization", "l1_ratio"),
    ),
    "complement_nb": ClassifierCapabilities(
        True, True, True, True, False, "probability_distance", ("alpha",)
    ),
    "linear_svm": ClassifierCapabilities(
        True, True, False, True, True, "probability_distance", ("regularization",)
    ),
    "rbf_svm": ClassifierCapabilities(
        True, True, False, True, True, "probability_distance", ("regularization", "gamma")
    ),
    "decision_tree": ClassifierCapabilities(
        True,
        True,
        False,
        True,
        False,
        "probability_distance",
        ("max_depth", "min_samples_leaf"),
    ),
    "random_forest": ClassifierCapabilities(
        True, True, False, True, False, "probability_distance",
        ("max_depth", "min_samples_leaf", "max_features"),
    ),
    "knn": ClassifierCapabilities(
        True,
        True,
        False,
        True,
        False,
        "probability_distance",
        ("n_neighbors", "weights"),
    ),
}


def classifier_capabilities(algorithm: str) -> ClassifierCapabilities:
    """Return explicit capabilities for one supported classifier family."""
    try:
        return _CLASSIFIER_CAPABILITIES[str(algorithm)]
    except KeyError as error:
        raise ValueError(f"Unsupported classifier algorithm: {algorithm!r}") from error


@dataclass(frozen=True, slots=True)
class ClassifierOutputs:
    """Parallel prediction outputs for a fitted classifier."""

    predicted_labels: np.ndarray
    probabilities: np.ndarray | None
    decision_scores: np.ndarray | None
    uncertainty: np.ndarray
    score_kind: str


@dataclass(frozen=True, slots=True)
class FittedClassifier:
    """One fitted estimator and its outputs on a requested observation matrix."""

    estimator: Any
    outputs: ClassifierOutputs


def classifier_algorithm_label(algorithm: str) -> str:
    """Return the stable user-facing label for one classifier family."""
    try:
        return CLASSIFIER_ALGORITHM_LABELS[str(algorithm)]
    except KeyError as error:
        raise ValueError(f"Unsupported classifier algorithm: {algorithm!r}") from error


def default_hyperparameters(algorithm: str) -> dict[str, Any]:
    """Return stable defaults for one supported classifier algorithm."""
    common_logistic = {
        "regularization": 1.0,
        "class_weight": "balanced",
        "max_iter": 2_000,
        "random_state": 0,
        "threshold": 0.5,
    }
    if algorithm == "logistic_l2":
        return dict(common_logistic)
    if algorithm == "logistic_l1":
        return dict(common_logistic)
    if algorithm == "logistic_elasticnet":
        return {**common_logistic, "l1_ratio": 0.5}
    if algorithm == "complement_nb":
        return {"alpha": 1.0, "fit_prior": True, "threshold": 0.5}
    if algorithm in {"linear_svm", "rbf_svm"}:
        return {
            "regularization": 1.0,
            "class_weight": "balanced",
            "probability": True,
            "random_state": 0,
            "threshold": 0.5,
            **({"gamma": "scale"} if algorithm == "rbf_svm" else {}),
        }
    if algorithm == "decision_tree":
        return {
            "max_depth": 4,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "random_state": 0,
            "threshold": 0.5,
        }
    if algorithm == "random_forest":
        return {
            "n_estimators": 100,
            "max_depth": 8,
            "min_samples_leaf": 1,
            "max_features": "sqrt",
            "class_weight": "balanced",
            "random_state": 0,
            "threshold": 0.5,
        }
    if algorithm == "knn":
        return {
            "n_neighbors": 1,
            "weights": "distance",
            "metric": "cosine",
            "threshold": 0.5,
        }
    raise ValueError(f"Unsupported classifier algorithm: {algorithm!r}")


def _forest_integer(value: Any, *, name: str, minimum: int) -> int:
    """Reject fractional values and booleans rather than silently truncating."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def normalize_hyperparameters(
    algorithm: str, hyperparameters: dict[str, Any] | None
) -> dict[str, Any]:
    """Merge and validate user hyperparameters for a supported algorithm."""
    values = default_hyperparameters(algorithm)
    values.update(dict(hyperparameters or {}))

    # Keep legacy configurations byte-for-byte compatible when no scaling key
    # was supplied. RBF kernel gamma is deliberately a separate parameter.
    scale_mode = values.get("feature_scaling", "off")
    if scale_mode not in {"off", "fixed", "tune"}:
        raise ValueError("feature_scaling must be 'off', 'fixed', or 'tune'.")
    if scale_mode != "off" and algorithm not in FEATURE_SCALING_ALGORITHMS:
        raise ValueError(
            f"Feature-column scaling is not supported for {classifier_algorithm_label(algorithm)}."
        )
    if scale_mode == "tune":
        exponent = float(values.get("feature_scale_gamma", 1.0))
        if not np.isfinite(exponent) or not 0.0 <= exponent <= 1.0:
            raise ValueError("feature_scale_gamma must be finite and in [0, 1].")
        values["feature_scale_gamma"] = exponent
    elif scale_mode == "fixed":
        values.pop("feature_scale_gamma", None)
    else:
        values.pop("feature_scale_gamma", None)

    try:
        threshold = float(values.get("threshold", 0.5))
    except (TypeError, ValueError) as error:
        raise ValueError("threshold must be a number in [0, 1]") from error
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in the closed interval [0, 1]")
    values["threshold"] = threshold

    if algorithm in {
        "logistic_l2",
        "logistic_l1",
        "logistic_elasticnet",
        "linear_svm",
        "rbf_svm",
    }:
        regularization = float(values["regularization"])
        if regularization <= 0:
            raise ValueError("regularization lambda must be greater than zero")
        values["regularization"] = regularization
        values["random_state"] = int(values.get("random_state", 0))
        class_weight = values.get("class_weight", "balanced")
        if class_weight not in {"balanced", None}:
            raise ValueError("class_weight must be 'balanced' or null")
        values["class_weight"] = class_weight
        if algorithm.startswith("logistic_"):
            values["max_iter"] = int(values.get("max_iter", 2_000))
            if values["max_iter"] <= 0:
                raise ValueError("max_iter must be positive")
        if algorithm == "logistic_elasticnet":
            ratio = float(values.get("l1_ratio", 0.5))
            if not 0.0 <= ratio <= 1.0:
                raise ValueError("l1_ratio must lie in the closed interval [0, 1]")
            values["l1_ratio"] = ratio
        if algorithm in {"linear_svm", "rbf_svm"}:
            values["probability"] = bool(values.get("probability", True))
        if algorithm == "rbf_svm":
            gamma = values.get("gamma", "scale")
            if isinstance(gamma, str):
                if gamma not in {"scale", "auto"}:
                    raise ValueError("RBF gamma must be positive, scale, or auto.")
            else:
                gamma = float(gamma)
                if not np.isfinite(gamma) or gamma <= 0:
                    raise ValueError("RBF gamma must be finite and positive.")
            values["gamma"] = gamma
        return values

    if algorithm == "complement_nb":
        alpha = float(values.get("alpha", 1.0))
        if alpha < 0:
            raise ValueError("alpha must be nonnegative")
        values["alpha"] = alpha
        values["fit_prior"] = bool(values.get("fit_prior", True))
        return values

    if algorithm == "decision_tree":
        depth = values.get("max_depth", 4)
        if depth is not None:
            depth = int(depth)
            if depth <= 0:
                raise ValueError("max_depth must be positive or null")
        leaf = int(values.get("min_samples_leaf", 1))
        if leaf <= 0:
            raise ValueError("min_samples_leaf must be positive")
        class_weight = values.get("class_weight", "balanced")
        if class_weight not in {"balanced", None}:
            raise ValueError("class_weight must be 'balanced' or null")
        values.update(
            {
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "class_weight": class_weight,
                "random_state": int(values.get("random_state", 0)),
            }
        )
        return values

    if algorithm == "random_forest":
        depth = values["max_depth"]
        if depth is not None:
            depth = _forest_integer(depth, name="max_depth", minimum=1)
        features = values["max_features"]
        if features is None or (
            isinstance(features, str) and features in {"sqrt", "log2"}
        ):
            pass
        elif isinstance(features, (bool, np.bool_)):
            raise ValueError("max_features must not be a boolean.")
        elif isinstance(features, Integral):
            features = _forest_integer(features, name="max_features", minimum=1)
        elif isinstance(features, Real) and np.isfinite(features) and 0 < features <= 1:
            features = float(features)
        else:
            raise ValueError(
                "max_features must be sqrt, log2, null, a positive integer, "
                "or a fraction in (0, 1]."
            )
        class_weight = values["class_weight"]
        if class_weight is not None and class_weight != "balanced":
            raise ValueError("class_weight must be 'balanced' or null")
        seed = _forest_integer(values["random_state"], name="random_state", minimum=0)
        if seed >= 2**32:
            raise ValueError("random_state must be less than 2**32.")
        values.update(
            n_estimators=_forest_integer(values["n_estimators"], name="n_estimators", minimum=1),
            max_depth=depth,
            min_samples_leaf=_forest_integer(values["min_samples_leaf"], name="min_samples_leaf", minimum=1),
            max_features=features,
            class_weight=class_weight,
            random_state=seed,
        )
        return values

    if algorithm == "knn":
        neighbors = int(values.get("n_neighbors", 1))
        if neighbors <= 0:
            raise ValueError("n_neighbors must be positive")
        weights = str(values.get("weights", "distance"))
        if weights not in {"uniform", "distance"}:
            raise ValueError("weights must be 'uniform' or 'distance'")
        metric = str(values.get("metric", "cosine"))
        if metric not in {"cosine", "euclidean", "manhattan"}:
            raise ValueError("metric must be cosine, euclidean, or manhattan")
        values.update(
            {"n_neighbors": neighbors, "weights": weights, "metric": metric}
        )
        return values

    raise ValueError(f"Unsupported classifier algorithm: {algorithm!r}")


def effective_hyperparameters(
    algorithm: str,
    hyperparameters: dict[str, Any] | None,
    *,
    training_rows: int,
) -> dict[str, Any]:
    """Return normalized parameters adjusted only for hard sample-size constraints."""
    values = normalize_hyperparameters(algorithm, hyperparameters)
    if algorithm == "knn":
        values["n_neighbors"] = min(int(values["n_neighbors"]), max(1, int(training_rows)))
    return values


def _stratified_candidates(*, count: int, dimensions: int) -> np.ndarray:
    """Deterministic, bounded space-filling samples without a Cartesian grid.

    Each continuous parameter receives one sample in every equally sized
    interval of its search range. Shuffling dimensions independently covers
    joint spaces without multiplying the evaluation budget.
    """
    rng = np.random.default_rng(0)
    samples = np.empty((count, dimensions), dtype=float)
    for dimension in range(dimensions):
        values = (np.arange(count) + rng.random(count)) / count
        rng.shuffle(values)
        samples[:, dimension] = values
    return samples


def tuning_candidates(
    algorithm: str,
    hyperparameters: dict[str, Any] | None,
    *,
    max_neighbors: int | None = None,
    training_matrix: Matrix | None = None,
) -> list[dict[str, Any]]:
    """Return a bounded family-specific cross-validation candidate plan.

    Continuous parameters use reproducible stratified sampling; small finite
    categorical/integer spaces use exhaustive combinations. The current saved
    configuration is always included as a candidate.
    """
    base = normalize_hyperparameters(algorithm, hyperparameters)

    if algorithm in {"logistic_l2", "logistic_l1", "linear_svm"}:
        return [
            base,
            *[
                normalize_hyperparameters(
                    algorithm, {**base, "regularization": float(10.0 ** (-3 + 6 * value))}
                )
                for value in _stratified_candidates(count=12, dimensions=1)[:, 0]
            ],
        ]
    if algorithm == "rbf_svm":
        # Joint 2D search, with gamma centered on the representation's
        # scale when its actual training feature matrix is available.
        if training_matrix is not None:
            dims = int(training_matrix.shape[1])
            if sparse.issparse(training_matrix):
                mean = float(training_matrix.mean())
                variance = max(0.0, float(training_matrix.power(2).mean()) - mean**2)
            else:
                variance = float(np.var(training_matrix))
            baseline_gamma = (
                1.0 / (dims * variance) if variance > 0 else 1.0 / max(1, dims)
            )
        else:
            baseline_gamma = 1.0
        candidates = [base]
        for first, second in _stratified_candidates(count=24, dimensions=2):
            candidates.append(normalize_hyperparameters(
                algorithm, {
                    **base,
                    "regularization": float(10.0 ** (-3.0 + 6.0 * first)),
                    "gamma": float(baseline_gamma * 10.0 ** (-2.0 + 4.0 * second)),
                },
            ))
        return candidates
    if algorithm == "logistic_elasticnet":
        candidates = [base]
        for first, second in _stratified_candidates(count=24, dimensions=2):
            candidates.append(normalize_hyperparameters(
                algorithm, {
                    **base,
                    "regularization": float(10.0 ** (-3.0 + 6.0 * first)),
                    "l1_ratio": float(0.05 + 0.9 * second),
                },
            ))
        return candidates
    if algorithm == "complement_nb":
        return [
            base,
            *[
                normalize_hyperparameters(
                    algorithm, {**base, "alpha": float(10.0 ** (-3.0 + 4.0 * value))}
                )
                for value in _stratified_candidates(count=12, dimensions=1)[:, 0]
            ],
        ]
    if algorithm == "decision_tree":
        return [
            normalize_hyperparameters(
                algorithm,
                {**base, "max_depth": depth, "min_samples_leaf": leaf},
            )
            for depth, leaf in product((2, 3, 4, 6, None), (1, 2, 4))
        ]
    if algorithm == "random_forest":
        # A compact, deterministic joint design, not a Cartesian product.
        # Include both regularized and flexible trees, with each of the four
        # feature sampling choices represented at two depths/leaf settings.
        candidates = [base]
        for depth, leaf, features in (
            (4, 1, "sqrt"),
            (4, 4, 0.5),
            (8, 2, "log2"),
            (8, 4, None),
            (16, 1, 0.5),
            (16, 2, "sqrt"),
            (None, 1, None),
            (None, 4, "log2"),
        ):
            candidate = normalize_hyperparameters(
                algorithm, {**base, "max_depth": depth,
                            "min_samples_leaf": leaf, "max_features": features}
            )
            # Integer 1 and float 1.0 represent different sklearn semantics.
            if not any(
                candidate == previous
                and type(candidate["max_features"]) is type(previous["max_features"])
                for previous in candidates
            ):
                candidates.append(candidate)
        return candidates
    if algorithm == "knn":
        maximum = max(1, int(max_neighbors or 1))
        neighbor_values = [value for value in (1, 3, 5, 7, 11) if value <= maximum]
        if maximum not in neighbor_values and maximum <= 11:
            neighbor_values.append(maximum)
        neighbor_values = sorted(set(neighbor_values))
        return [
            normalize_hyperparameters(
                algorithm,
                {**base, "n_neighbors": neighbors, "weights": weights},
            )
            for neighbors, weights in product(neighbor_values, ("uniform", "distance"))
        ]
    raise ValueError(f"Unsupported classifier algorithm: {algorithm!r}")


def hyperparameter_summary(algorithm: str, hyperparameters: dict[str, Any] | None) -> str:
    """Return compact user-facing detail for the selected family parameters."""
    values = normalize_hyperparameters(algorithm, hyperparameters)
    scale_mode = values.get("feature_scaling", "off")
    suffix = (
        "" if scale_mode == "off"
        else " · column scale γ=1" if scale_mode == "fixed"
        else f" · column scale tuned γ={float(values['feature_scale_gamma']):g}"
    )
    if algorithm in {"logistic_l2", "logistic_l1", "linear_svm"}:
        return f"λ={float(values['regularization']):g}{suffix}"
    if algorithm == "rbf_svm":
        gamma = values["gamma"]
        gamma_label = gamma if isinstance(gamma, str) else f"{gamma:.3g}"
        return f"λ={float(values['regularization']):g} · γ={gamma_label}"
    if algorithm == "logistic_elasticnet":
        return (
            f"λ={float(values['regularization']):g} · "
            f"L1 ratio={float(values['l1_ratio']):g}{suffix}"
        )
    if algorithm == "complement_nb":
        return f"α={float(values['alpha']):g}"
    if algorithm == "decision_tree":
        depth = values["max_depth"]
        return f"depth={'unlimited' if depth is None else depth} · leaf≥{values['min_samples_leaf']}"
    if algorithm == "random_forest":
        depth = values["max_depth"]
        features = values["max_features"]
        weight = values["class_weight"] or "none"
        return (
            f"trees={values['n_estimators']} · depth={'unlimited' if depth is None else depth}"
            f" · leaf≥{values['min_samples_leaf']} · features={'all' if features is None else features}"
            f" · weight={weight} · seed={values['random_state']} · threshold={values['threshold']:g}"
        )
    if algorithm == "knn":
        return f"k={values['n_neighbors']} · {values['weights']} · {values['metric']}"
    return ""


def _require_nonnegative(matrix: Matrix, *, algorithm: str) -> None:
    if sparse.issparse(matrix):
        if matrix.data.size and float(np.nanmin(matrix.data)) < 0.0:
            raise ValueError(
                f"{classifier_algorithm_label(algorithm)} requires a nonnegative geometry."
            )
        return
    values = np.asarray(matrix)
    if values.size and float(np.nanmin(values)) < 0.0:
        raise ValueError(
            f"{classifier_algorithm_label(algorithm)} requires a nonnegative geometry."
        )


def _build_estimator(
    *, algorithm: str, parameters: dict[str, Any], training_rows: int
) -> Any:
    if algorithm in {"logistic_l2", "logistic_l1", "logistic_elasticnet"}:
        if algorithm == "logistic_l2":
            solver = "liblinear"
            l1_ratio = 0.0
            legacy_penalty = "l2"
        elif algorithm == "logistic_l1":
            solver = "liblinear"
            l1_ratio = 1.0
            legacy_penalty = "l1"
        else:
            solver = "saga"
            l1_ratio = float(parameters["l1_ratio"])
            legacy_penalty = "elasticnet"
        kwargs: dict[str, Any] = {
            "C": 1.0 / float(parameters["regularization"]),
            "solver": solver,
            "class_weight": parameters["class_weight"],
            "max_iter": int(parameters["max_iter"]),
            "random_state": int(parameters["random_state"]),
        }
        if _SKLEARN_NEW_LOGISTIC_API:
            kwargs["l1_ratio"] = l1_ratio
        else:
            kwargs["penalty"] = legacy_penalty
            if algorithm == "logistic_elasticnet":
                kwargs["l1_ratio"] = l1_ratio
        return LogisticRegression(**kwargs)
    if algorithm == "complement_nb":
        return ComplementNB(
            alpha=float(parameters["alpha"]),
            fit_prior=bool(parameters["fit_prior"]),
        )
    if algorithm in {"linear_svm", "rbf_svm"}:
        return SVC(
            C=1.0 / float(parameters["regularization"]),
            kernel="linear" if algorithm == "linear_svm" else "rbf",
            gamma=parameters.get("gamma", "scale"),
            class_weight=parameters["class_weight"],
            probability=False,
            random_state=int(parameters["random_state"]),
        )
    if algorithm == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=parameters["max_depth"],
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            class_weight=parameters["class_weight"],
            random_state=int(parameters["random_state"]),
        )
    if algorithm == "random_forest":
        return RandomForestClassifier(
            n_estimators=parameters["n_estimators"],
            max_depth=parameters["max_depth"],
            min_samples_leaf=parameters["min_samples_leaf"],
            max_features=parameters["max_features"],
            class_weight=parameters["class_weight"],
            random_state=parameters["random_state"],
            n_jobs=1,
        )
    if algorithm == "knn":
        return KNeighborsClassifier(
            n_neighbors=min(int(parameters["n_neighbors"]), max(1, int(training_rows))),
            weights=str(parameters["weights"]),
            metric=str(parameters["metric"]),
            algorithm="brute",
        )
    raise ValueError(f"Unsupported classifier algorithm: {algorithm!r}")



class CalibratedMarginEstimator:
    """Persistable margin model retaining native margins and probability estimates."""

    def __init__(
        self, margin_model: Any, calibrator: Any | None, *,
        method: str, fallback_scale: float = 1.0,
    ) -> None:
        self.margin_model = margin_model
        self.calibrator = calibrator
        self.calibration_method = method
        self.fallback_scale = float(fallback_scale)
        self.classes_ = np.asarray(margin_model.classes_)

    @property
    def n_features_in_(self) -> int:
        """Preserve the fitted feature-width contract for frozen exports."""
        return int(self.margin_model.n_features_in_)

    def decision_function(self, matrix: Matrix) -> np.ndarray:
        return np.asarray(self.margin_model.decision_function(matrix), dtype=float)

    def predict_proba(self, matrix: Matrix) -> np.ndarray:
        if self.calibrator is not None:
            return np.asarray(self.calibrator.predict_proba(matrix), dtype=float)
        margins = self.decision_function(matrix)
        positive = expit(margins / self.fallback_scale)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, matrix: Matrix) -> np.ndarray:
        return np.where(self.predict_proba(matrix)[:, 1] >= 0.5, 1, 0)


def _fit_calibrated_svm(
    estimator: SVC, matrix: Matrix, labels: np.ndarray, *, seed: int
) -> CalibratedMarginEstimator:
    """Fit a monotone probability mapping without scoring-set leakage.

    When two stratified folds are impossible, the logistic fallback is an
    unvalidated bounded estimate, not a claim of successful CV calibration.
    """
    folds = min(3, int(np.bincount(labels, minlength=2).min()))
    if folds >= 2:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        calibrated = CalibratedClassifierCV(
            estimator=clone(estimator), method="sigmoid", cv=splitter,
            ensemble=False,
        )
        calibrated.fit(matrix, labels)
        margin = calibrated.calibrated_classifiers_[0].estimator
        training_margins = np.asarray(margin.decision_function(matrix), dtype=float)
        if np.ptp(training_margins) > 0:
            probes = np.asarray(
                [np.argmin(training_margins), np.argmax(training_margins)]
            )
            ordered = calibrated.predict_proba(matrix[probes])[:, 1]
            if ordered[1] > ordered[0] + 1e-12:
                return CalibratedMarginEstimator(
                    margin, calibrated, method="sigmoid_cv",
                )
        # Preserve original margin ordering if a tiny-label CV sigmoid inverts it.
        estimator = margin
    else:
        estimator.fit(matrix, labels)
    training_margins = np.asarray(estimator.decision_function(matrix), dtype=float)
    scale = max(1.0, float(np.std(training_margins)))
    return CalibratedMarginEstimator(
        estimator, None, method="monotone_sigmoid_fallback",
        fallback_scale=scale,
    )


def fit_classifier(
    *,
    algorithm: str,
    hyperparameters: dict[str, Any] | None,
    training_matrix: Matrix,
    labels: list[int] | np.ndarray,
    scoring_matrix: Matrix,
) -> FittedClassifier:
    """Fit one supported classifier and score the supplied observation matrix."""
    y = np.asarray(labels, dtype=int)
    if y.ndim != 1 or training_matrix.shape[0] != y.size:
        raise ValueError("training_matrix and labels must contain parallel rows")
    if y.size < 2 or set(y.tolist()) != {0, 1}:
        raise ValueError("Classifiers require at least one positive and one negative label")

    parameters = effective_hyperparameters(
        algorithm, hyperparameters, training_rows=int(y.size)
    )
    if classifier_capabilities(algorithm).requires_nonnegative:
        _require_nonnegative(training_matrix, algorithm=algorithm)
        _require_nonnegative(scoring_matrix, algorithm=algorithm)

    estimator = _build_estimator(
        algorithm=algorithm, parameters=parameters, training_rows=int(y.size)
    )
    mode = parameters.get("feature_scaling", "off")
    if mode in {"fixed", "tune"}:
        gamma = 1.0 if mode == "fixed" else float(parameters["feature_scale_gamma"])
        estimator = Pipeline([
            ("scale", FeatureScaleNormalizer(gamma=gamma)),
            ("classifier", estimator),
        ])
    if algorithm in {"linear_svm", "rbf_svm"} and parameters["probability"]:
        estimator = _fit_calibrated_svm(
            estimator, training_matrix, y, seed=int(parameters["random_state"])
        )
    else:
        estimator.fit(training_matrix, y)
    return FittedClassifier(
        estimator=estimator,
        outputs=score_classifier(
            estimator=estimator,
            algorithm=algorithm,
            hyperparameters=parameters,
            matrix=scoring_matrix,
        ),
    )


def score_classifier(
    *,
    estimator: Any,
    algorithm: str,
    hyperparameters: dict[str, Any] | None,
    matrix: Matrix,
) -> ClassifierOutputs:
    """Produce explicit labels, probabilities, decision scores, and uncertainty."""
    parameters = normalize_hyperparameters(algorithm, hyperparameters)
    if classifier_capabilities(algorithm).requires_nonnegative:
        _require_nonnegative(matrix, algorithm=algorithm)

    probabilities: np.ndarray | None = None
    if hasattr(estimator, "predict_proba"):
        raw_probabilities = np.asarray(estimator.predict_proba(matrix), dtype=float)
        classes = np.asarray(getattr(estimator, "classes_", [0, 1]))
        positive_positions = np.where(classes == 1)[0]
        if raw_probabilities.ndim == 2 and positive_positions.size == 1:
            probabilities = np.asarray(
                raw_probabilities[:, int(positive_positions[0])], dtype=float
            )

    decision_scores: np.ndarray | None = None
    if hasattr(estimator, "decision_function"):
        decision_scores = np.asarray(estimator.decision_function(matrix), dtype=float)
        if decision_scores.ndim > 1 and decision_scores.shape[1] == 1:
            decision_scores = decision_scores[:, 0]

    if probabilities is not None:
        threshold = float(parameters["threshold"])
        labels = np.where(probabilities >= threshold, 1, 0).astype(int)
        uncertainty = 1.0 - np.minimum(1.0, np.abs(probabilities - 0.5) * 2.0)
        score_kind = "probability"
    else:
        labels = np.asarray(estimator.predict(matrix), dtype=int)
        if decision_scores is None:
            uncertainty = np.full(labels.shape, 0.5, dtype=float)
            score_kind = "label"
        else:
            uncertainty = 1.0 / (1.0 + np.abs(np.asarray(decision_scores, dtype=float)))
            score_kind = "decision_score"

    return ClassifierOutputs(
        predicted_labels=np.asarray(labels, dtype=int),
        probabilities=(
            np.asarray(probabilities, dtype=float) if probabilities is not None else None
        ),
        decision_scores=(
            np.asarray(decision_scores, dtype=float) if decision_scores is not None else None
        ),
        uncertainty=np.asarray(uncertainty, dtype=float),
        score_kind=score_kind,
    )


def primary_scores(outputs: ClassifierOutputs) -> np.ndarray:
    """Return probability-like scores used for recommendation and geometry views."""
    if outputs.probabilities is not None:
        return np.asarray(outputs.probabilities, dtype=float)
    if outputs.decision_scores is None:
        raise ValueError("Classifier exposes neither probabilities nor decision scores.")
    values = np.asarray(outputs.decision_scores, dtype=float)
    if values.size == 0:
        return values
    lower = float(np.nanmin(values))
    upper = float(np.nanmax(values))
    if upper <= lower:
        return np.full(values.shape, 0.5, dtype=float)
    return (values - lower) / (upper - lower)
