"""Neutral frozen predictor exports for GeCo -> external-system handoff.

The objects in this module deliberately know nothing about TeAL.  GeCo freezes the
prediction procedure it fitted; an integration layer may then translate this neutral
representation into its own durable execution abstraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence, cast

import numpy as np
from scipy import sparse

from geometric_coder.apply import ApplyAggregation, aggregate_probabilities
from geometric_coder.classifiers import score_classifier
from geometric_coder.geometry.base import Matrix

PredictorKind = Literal["classifier", "committee"]
AggregationKind = Literal["single", "arithmetic", "estimator"]

_ARITHMETIC_AGGREGATIONS = frozenset(
    {"mean", "median", "minimum", "maximum", "harmonic_mean", "geometric_mean"}
)


def _resolve_aggregation_kind(
    aggregation: str | None, kind: AggregationKind | None
) -> AggregationKind:
    """Infer only legacy v1 identifiers; explicit kind governs new exports."""
    name = "single" if aggregation is None else aggregation
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Frozen predictor aggregation must be a nonempty identifier.")
    if kind is None:
        if name == "single":
            kind = "single"
        elif name in _ARITHMETIC_AGGREGATIONS:
            kind = "arithmetic"
        elif name == "logistic_stack":
            kind = "estimator"
        else:
            raise ValueError(f"Unknown aggregation {name!r} without aggregation_kind.")
    if kind == "single":
        valid = name == "single"
    elif kind == "arithmetic":
        valid = name in _ARITHMETIC_AGGREGATIONS
    elif kind == "estimator":
        valid = name != "single" and name not in _ARITHMETIC_AGGREGATIONS
    else:
        raise ValueError(f"Unknown aggregation_kind {kind!r}.")
    if not valid:
        raise ValueError(f"Aggregation {name!r} contradicts aggregation_kind {kind!r}.")
    return kind


def _positive_class_index(estimator: Any, positive_class: int, *, name: str) -> tuple[int, int]:
    if not callable(getattr(estimator, "predict_proba", None)):
        raise ValueError(f"{name} requires a fitted estimator exposing predict_proba.")
    classes = np.asarray(getattr(estimator, "classes_", None))
    if classes.ndim != 1 or not 1 <= len(classes) <= 2:
        raise ValueError(f"{name} requires one-dimensional binary fitted classes_.")
    positions = np.flatnonzero(classes == positive_class)
    if positions.size != 1:
        raise ValueError(f"{name} positive_class {positive_class!r} must occur once in classes_.")
    return int(positions[0]), len(classes)


def _validate_width(estimator: Any, width: int | None, *, name: str) -> None:
    fitted_width = getattr(estimator, "n_features_in_", None)
    if width is not None and fitted_width is not None and fitted_width != width:
        raise ValueError(f"{name} requires {fitted_width} features, but received {width}.")


def _validate_probabilities(values: np.ndarray, *, name: str) -> None:
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} probabilities must be finite.")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError(f"{name} probabilities must lie in [0, 1].")


def _positive_probability(
    estimator: Any, matrix: Matrix, positive_class: int, *, name: str
) -> np.ndarray:
    index, count = _positive_class_index(estimator, positive_class, name=name)
    _validate_width(estimator, int(matrix.shape[1]), name=name)
    values = np.asarray(estimator.predict_proba(matrix), dtype=float)
    if values.shape != (int(matrix.shape[0]), count):
        raise ValueError(
            f"{name} predict_proba must return one row per observation "
            "and one column per fitted class."
        )
    _validate_probabilities(values, name=name)
    return values[:, index]



@dataclass(frozen=True, slots=True)
class GeCoPredictorRef:
    """Stable reference to one active GeCo object that can become a predictor."""

    kind: PredictorKind
    id: int
    code_id: int
    name: str


@dataclass(frozen=True, slots=True)
class PredictorSourceSpec:
    """One ordered unique geometry required by a frozen predictor."""

    source_index: int
    geometry_id: int
    geometry_name: str
    n_features: int | None
    storage_kind: str
    external_ref: Any | None = None


@dataclass(frozen=True, slots=True)
class FrozenPredictorMember:
    """One fitted classifier member plus its routing and scoring semantics."""

    classifier_spec_id: int
    classifier_fit_id: int
    classifier_name: str
    fit_classifier_name: str
    source_index: int
    algorithm: str
    hyperparameters: Mapping[str, Any]
    score_kind: str
    positive_class: int
    estimator: Any


@dataclass(frozen=True, slots=True)
class PredictorBatchOutput:
    """Canonical batch output of a frozen GeCo predictor."""

    prediction: np.ndarray
    probability: np.ndarray | None


@dataclass(frozen=True, slots=True)
class FrozenPredictorExport:
    """A fitted GeCo prediction procedure independent of any external runtime.

    ``inputs`` are always an ordered sequence whose positions correspond exactly to
    ``sources``.  Sparse and dense matrices remain separate; members route directly to
    the source they consume.  Repeated member use of one geometry therefore does not
    duplicate the input matrix.
    """

    format_version: int
    ref: GeCoPredictorRef
    code_name: str
    sources: tuple[PredictorSourceSpec, ...]
    members: tuple[FrozenPredictorMember, ...]
    aggregation: str | None
    stacker: Any | None
    stacker_fit_id: int | None
    positive_class: int
    threshold: float
    output_fields: tuple[str, ...]
    stale_at_export: bool
    provenance: Mapping[str, Any]
    # Append fields to preserve the positional v1 constructor.
    aggregation_kind: AggregationKind | None = None
    stacker_positive_class: int | None = None

    def __post_init__(self) -> None:
        if self.format_version != 1:
            raise ValueError(f"Unsupported frozen predictor format_version={self.format_version}.")
        kind = _resolve_aggregation_kind(self.aggregation, self.aggregation_kind)
        object.__setattr__(self, "aggregation_kind", kind)
        if self.ref.kind not in ("classifier", "committee"):
            raise ValueError(f"Unsupported predictor reference kind {self.ref.kind!r}.")
        if (kind == "single") != (self.ref.kind == "classifier"):
            raise ValueError("Predictor reference kind contradicts aggregation_kind.")
        if not self.members or (kind == "single" and len(self.members) != 1):
            raise ValueError("A single predictor requires exactly one member; committees need members.")
        if kind == "estimator":
            if self.stacker is None:
                raise ValueError("Estimator aggregation requires a fitted stacker.")
            _positive_class_index(self.stacker, self._stacker_class(), name="Stacker")
            _validate_width(self.stacker, len(self.members), name="Stacker")
        elif self.stacker is not None or self.stacker_fit_id is not None:
            raise ValueError("A non-estimator aggregation cannot contain a stacker asset or fit ID.")
        if not np.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Frozen predictor threshold must lie in [0, 1].")
        if not self.sources:
            raise ValueError("Frozen predictor requires at least one source.")
        if [source.source_index for source in self.sources] != list(range(len(self.sources))):
            raise ValueError("Frozen predictor sources must have contiguous ordered indices.")
        if len({source.geometry_id for source in self.sources}) != len(self.sources):
            raise ValueError("Frozen predictor sources must be unique geometries.")
        if {member.source_index for member in self.members} != set(range(len(self.sources))):
            raise ValueError("Frozen predictor member routing must cover its exact source list.")
        for member in self.members:
            name = f"Member {member.classifier_name!r}"
            if kind != "single" and member.score_kind != "probability":
                raise ValueError(f"{name} requires probability scores for committee aggregation.")
            if member.score_kind == "probability":
                _positive_class_index(member.estimator, member.positive_class, name=name)
            _validate_width(
                member.estimator, self.sources[member.source_index].n_features, name=name
            )

    def _stacker_class(self) -> int:
        return (
            self.positive_class
            if self.stacker_positive_class is None
            else self.stacker_positive_class
        )

    def _validated_inputs(self, inputs: Sequence[Matrix]) -> tuple[Matrix, ...]:
        matrices = tuple(inputs)
        if len(matrices) != len(self.sources):
            raise ValueError(
                f"Predictor requires {len(self.sources)} source matrix/matrices, "
                f"but received {len(matrices)}."
            )

        row_count: int | None = None
        for source, matrix in zip(self.sources, matrices, strict=True):
            if not hasattr(matrix, "shape") or len(matrix.shape) != 2:
                raise ValueError(
                    f"Source {source.source_index} ({source.geometry_name!r}) must be a 2D matrix."
                )
            rows = int(matrix.shape[0])
            columns = int(matrix.shape[1])
            if row_count is None:
                row_count = rows
            elif rows != row_count:
                raise ValueError("All predictor source matrices must contain the same number of rows.")
            if source.n_features is not None and columns != int(source.n_features):
                raise ValueError(
                    f"Source {source.source_index} ({source.geometry_name!r}) requires "
                    f"{source.n_features} features, but received {columns}."
                )
        return matrices

    @staticmethod
    def _member_probability(member: FrozenPredictorMember, matrix: Matrix) -> np.ndarray:
        return _positive_probability(
            member.estimator, matrix, member.positive_class,
            name=f"Member {member.classifier_name!r}",
        )

    def predict_batch(self, inputs: Sequence[Matrix]) -> PredictorBatchOutput:
        """Apply the frozen predictor to one row-aligned batch of source matrices."""
        matrices = self._validated_inputs(inputs)

        if self.aggregation_kind == "single":
            member = self.members[0]
            matrix = matrices[member.source_index]
            if member.score_kind != "probability":
                # Keep GeCo-local label/margin semantics; do not promote margins
                # to probabilities or impose a probability threshold on native labels.
                _validate_width(member.estimator, int(matrix.shape[1]), name="Member")
                outputs = score_classifier(
                    estimator=member.estimator,
                    algorithm=str(member.algorithm),
                    hyperparameters=dict(member.hyperparameters),
                    matrix=matrix,
                )
                return PredictorBatchOutput(
                    prediction=np.asarray(outputs.predicted_labels, dtype=int),
                    probability=outputs.probabilities,
                )
            probabilities = self._member_probability(member, matrix)
        else:
            member_scores = [
                self._member_probability(member, matrices[member.source_index])
                for member in self.members
            ]
            if self.aggregation_kind == "estimator":
                probabilities = _positive_probability(
                    self.stacker, np.column_stack(member_scores), self._stacker_class(),
                    name="Stacker",
                )
            elif self.aggregation_kind == "arithmetic":
                probabilities = aggregate_probabilities(
                    {f"member_{index}": values for index, values in enumerate(member_scores)},
                    aggregation=cast(ApplyAggregation, self.aggregation),
                )
            else:  # Defensive; construction resolves every permitted structural kind.
                raise ValueError(f"Unknown aggregation_kind {self.aggregation_kind!r}.")

        _validate_probabilities(probabilities, name="Final")
        predictions = np.where(probabilities >= float(self.threshold), 1, 0).astype(int)
        return PredictorBatchOutput(prediction=predictions, probability=probabilities)

    def predict(self, inputs: Sequence[Matrix]) -> np.ndarray:
        """Return canonical fitted predictions for one batch."""
        return self.predict_batch(inputs).prediction

    def predict_proba(self, inputs: Sequence[Matrix]) -> np.ndarray:
        """Return positive-class probabilities where the frozen predictor defines them."""
        output = self.predict_batch(inputs)
        if output.probability is None:
            raise ValueError("This frozen predictor does not define probability output.")
        return output.probability

    def manifest(self) -> dict[str, Any]:
        """Return JSON-round-trippable structural/provenance state without fitted assets."""
        return {
            "format_version": int(self.format_version),
            "ref": {
                "kind": str(self.ref.kind),
                "id": int(self.ref.id),
                "code_id": int(self.ref.code_id),
                "name": str(self.ref.name),
            },
            "code_name": str(self.code_name),
            "sources": [
                {
                    "source_index": int(source.source_index),
                    "geometry_id": int(source.geometry_id),
                    "geometry_name": str(source.geometry_name),
                    "n_features": (
                        int(source.n_features) if source.n_features is not None else None
                    ),
                    "storage_kind": str(source.storage_kind),
                    "external_ref": source.external_ref,
                }
                for source in self.sources
            ],
            "members": [
                {
                    "classifier_spec_id": int(member.classifier_spec_id),
                    "classifier_fit_id": int(member.classifier_fit_id),
                    "classifier_name": str(member.classifier_name),
                    "fit_classifier_name": str(member.fit_classifier_name),
                    "source_index": int(member.source_index),
                    "algorithm": str(member.algorithm),
                    "hyperparameters": dict(member.hyperparameters),
                    "score_kind": str(member.score_kind),
                    "positive_class": int(member.positive_class),
                }
                for member in self.members
            ],
            "aggregation": self.aggregation,
            "aggregation_kind": self.aggregation_kind,
            "stacker_positive_class": (
                int(self._stacker_class()) if self.aggregation_kind == "estimator" else None
            ),
            "stacker_fit_id": self.stacker_fit_id,
            "positive_class": int(self.positive_class),
            "threshold": float(self.threshold),
            "output_fields": list(self.output_fields),
            "stale_at_export": bool(self.stale_at_export),
            "provenance": dict(self.provenance),
        }


def estimator_feature_width(estimator: Any) -> int | None:
    """Return a fitted estimator's expected feature width when it exposes one."""
    width = getattr(estimator, "n_features_in_", None)
    if width is None:
        return None
    try:
        return int(width)
    except (TypeError, ValueError):
        return None


def matrix_kind(matrix: Matrix) -> str:
    """Small debugging helper retained for integration tests."""
    return "sparse" if sparse.issparse(matrix) else "dense"
