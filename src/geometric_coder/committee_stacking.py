"""Cross-fitted probability features for GeCo's learned classifier committees.

Each member receives its own representation and selected fitted configuration.
Temporary fold estimators are discarded; only held-out probabilities are returned.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold

from geometric_coder.classifiers import fit_classifier, normalize_hyperparameters
from geometric_coder.configuration import configurations_equal
from geometric_coder.geometry.base import Matrix


@dataclass(frozen=True)
class MemberTrainingData:
    """Geometry-specific labeled evidence for one committee member."""

    algorithm: str
    hyperparameters: Mapping[str, Any]
    observation_ids: tuple[int, ...]
    labels: np.ndarray
    matrix: Matrix


def out_of_fold_probabilities(
    *,
    observation_ids: Sequence[int],
    labels: np.ndarray,
    members: Sequence[MemberTrainingData],
    n_splits: int,
    random_state: int,
) -> np.ndarray:
    """Return rows-by-members held-out positive-class probabilities.

    Shared stratified folds are defined over jointly represented labeled IDs. Each
    member can have additional eligible labeled IDs outside that intersection.
    Every held-out ID is excluded from *all* of that member's training data, including
    the scaler fit and any inner SVM probability calibration. Hyperparameters are
    previously selected and are not tuned within these folds (not nested CV).
    """
    ids = tuple(int(value) for value in observation_ids)
    y = np.asarray(labels, dtype=int)
    if not members or not ids or len(set(ids)) != len(ids):
        raise ValueError("OOF stacking requires members and unique labeled observation IDs.")
    if y.ndim != 1 or y.size != len(ids) or not np.isin(y, (0, 1)).all():
        raise ValueError("OOF stacking requires parallel binary observation labels.")
    counts = np.bincount(y, minlength=2)
    if int(counts.min()) < 2 or n_splits < 2 or n_splits > int(counts.min()):
        raise ValueError(
            "OOF committee training requires at least two Present and two Absent "
            "jointly represented examples, with a feasible stratified fold count."
        )

    folds = list(
        StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state,
        ).split(np.zeros(len(ids), dtype=int), y)
    )
    result = np.full((len(ids), len(members)), np.nan, dtype=float)
    for member_index, member in enumerate(members):
        member_ids = tuple(int(value) for value in member.observation_ids)
        member_y = np.asarray(member.labels, dtype=int)
        if len(member_ids) != len(set(member_ids)) or (
            member_y.shape != (len(member_ids),)
            or member.matrix.shape[0] != len(member_ids)
        ):
            raise ValueError("Committee member training rows must have unique, aligned IDs.")
        position = {value: idx for idx, value in enumerate(member_ids)}
        if any(value not in position or member_y[position[value]] != y[idx]
               for idx, value in enumerate(ids)):
            raise ValueError("Committee members must cover all shared labels consistently.")

        for _, held_out in folds:
            held_ids = {ids[int(idx)] for idx in held_out}
            train_positions = np.asarray(
                [idx for idx, value in enumerate(member_ids) if value not in held_ids],
                dtype=int,
            )
            score_positions = np.asarray([position[ids[int(i)]] for i in held_out], dtype=int)
            train_y = member_y[train_positions]
            if np.unique(train_y).size != 2:
                raise ValueError(
                    "A committee member has insufficient training examples after "
                    "excluding the shared held-out fold."
                )
            fitted = fit_classifier(
                algorithm=member.algorithm,
                hyperparameters=dict(member.hyperparameters),
                training_matrix=member.matrix[train_positions],
                labels=train_y,
                scoring_matrix=member.matrix[score_positions],
            )
            probabilities = fitted.outputs.probabilities
            if probabilities is None:
                raise ValueError(
                    f"Committee member {member.algorithm!r} must provide probabilities; "
                    "decision margins cannot be used as stacking probabilities."
                )
            probabilities = np.asarray(probabilities, dtype=float)
            if probabilities.shape != (len(held_out),) or (
                not np.isfinite(probabilities).all()
                or np.any((probabilities < 0.0) | (probabilities > 1.0))
            ):
                raise ValueError("Committee member produced invalid held-out probabilities.")
            result[held_out, member_index] = probabilities

    if not np.isfinite(result).all():
        raise RuntimeError("OOF stacking did not score every eligible observation and member.")
    return result


# This catalog governs authoring/training only. Frozen inference does not
# need to know which algorithm trained a compatible probability estimator.
FIXED_COMMITTEE_AGGREGATIONS = frozenset({
    "mean", "median", "minimum", "maximum", "harmonic_mean", "geometric_mean",
})


@dataclass(frozen=True)
class LearnedAggregation:
    label: str
    algorithm: str
    defaults: Mapping[str, Any]
    configurable: tuple[str, ...] = ()
    tuning_grid: tuple[tuple[int, int], ...] = ()


LEARNED_AGGREGATIONS = {
    "logistic_stack": LearnedAggregation(
        "Logistic stacking", "logistic_l2", {"regularization": 1.0},
    ),
    "decision_tree_stack": LearnedAggregation(
        "Decision tree stacking", "decision_tree",
        {"max_depth": 3, "min_samples_leaf": 2, "class_weight": None,
         "random_state": 0, "threshold": 0.5},
        configurable=("max_depth", "min_samples_leaf", "class_weight"),
        tuning_grid=tuple((depth, leaf) for depth in (2, 3, 5) for leaf in (1, 2, 4)),
    ),
}
TRAINABLE_COMMITTEE_AGGREGATIONS = frozenset(LEARNED_AGGREGATIONS)
COMMITTEE_AGGREGATIONS = FIXED_COMMITTEE_AGGREGATIONS | TRAINABLE_COMMITTEE_AGGREGATIONS


def normalize_aggregation_hyperparameters(
    aggregation: str, requested: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    values = dict(requested or {})
    if aggregation in FIXED_COMMITTEE_AGGREGATIONS:
        if values:
            raise ValueError("Arithmetic aggregations do not have hyperparameters.")
        return {}
    try:
        choice = LEARNED_AGGREGATIONS[aggregation]
    except KeyError as error:
        raise ValueError(f"Unknown classifier-committee aggregation: {aggregation!r}") from error
    # A complete normalized configuration may be read back from persistence;
    # immutable parameters must still match the registered defaults.
    defaults = normalize_hyperparameters(choice.algorithm, dict(choice.defaults))
    if set(values) - set(defaults):
        raise ValueError("Unsupported committee aggregation hyperparameters.")
    for key, value in values.items():
        if key not in choice.configurable and value != defaults[key]:
            raise ValueError(f"Committee aggregation parameter {key!r} is fixed.")
    return normalize_hyperparameters(choice.algorithm, {**defaults, **values})


def committee_snapshot_matches(stored: Mapping[str, Any], current: Mapping[str, Any]) -> bool:
    """Compare the requested procedure, not its fitted selection diagnostics."""
    def normalized(snapshot: Mapping[str, Any]) -> dict[str, Any]:
        value = dict(snapshot)
        value.pop("aggregation_fit", None)
        aggregation = str(value.get("aggregation", ""))
        if "aggregation_hyperparameters" in value or aggregation == "logistic_stack":
            value["aggregation_hyperparameters"] = normalize_aggregation_hyperparameters(
                aggregation, value.get("aggregation_hyperparameters")
            )
        return value
    return configurations_equal(normalized(stored), normalized(current))


def select_aggregation_hyperparameters(
    aggregation: str, requested: Mapping[str, Any], matrix: np.ndarray,
    labels: np.ndarray, *, tune: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bounded, heuristic meta-model CV using the already-built OOF matrix."""
    choice = LEARNED_AGGREGATIONS[aggregation]
    anchor = normalize_aggregation_hyperparameters(aggregation, requested)
    if not tune or not choice.tuning_grid:
        return anchor, {"method": "fixed", "reason": "tuning_disabled" if not tune else "not_tunable"}
    folds = min(5, int(np.bincount(labels, minlength=2).min()))
    if folds < 2:
        return anchor, {"method": "fixed", "reason": "insufficient_classes"}
    candidates = [anchor]
    for depth, leaf in choice.tuning_grid:
        candidate = {**anchor, "max_depth": depth, "min_samples_leaf": leaf}
        if not any(configurations_equal(candidate, previous) for previous in candidates):
            candidates.append(candidate)
    splits = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=0).split(matrix, labels))
    results = []
    for candidate in candidates:
        losses = []
        for train, held in splits:
            fitted = fit_classifier(
                algorithm=choice.algorithm, hyperparameters=candidate,
                training_matrix=matrix[train], labels=labels[train],
                scoring_matrix=matrix[held],
            )
            probabilities = fitted.outputs.probabilities
            if probabilities is None:
                raise ValueError("Learned aggregation requires probability output.")
            losses.append(float(log_loss(labels[held], probabilities, labels=[0, 1])))
        results.append({"hyperparameters": candidate, "mean_log_loss": float(np.mean(losses))})
    # Stable ties favor the saved/requested configuration.
    selected = min(results, key=lambda row: row["mean_log_loss"])["hyperparameters"]
    return dict(selected), {"method": "oof_matrix_cv", "metric": "log_loss",
                            "folds": folds, "seed": 0, "results": results}


def estimator_probabilities(estimator: Any, matrix: Matrix, *, positive_class: int = 1) -> np.ndarray:
    """Execute a binary fitted probability estimator without algorithm dispatch."""
    width = getattr(estimator, "n_features_in_", None)
    if width is not None and int(width) != matrix.shape[1]:
        raise ValueError("Estimator feature width does not match committee inputs.")
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ValueError("Learned aggregation requires a fitted probability estimator.")
    classes = np.asarray(getattr(estimator, "classes_", []))
    if classes.shape != (2,) or len(np.unique(classes)) != 2:
        raise ValueError("Learned aggregation requires two fitted estimator classes.")
    index = np.flatnonzero(classes == positive_class)
    if index.size != 1:
        raise ValueError("Positive class is absent from estimator classes.")
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=float)
    raw = np.asarray(estimator.predict_proba(matrix), dtype=float)
    if raw.shape != (matrix.shape[0], 2) or not np.isfinite(raw).all() or np.any((raw < 0) | (raw > 1)):
        raise ValueError("Estimator returned invalid probabilities.")
    return raw[:, int(index[0])]
