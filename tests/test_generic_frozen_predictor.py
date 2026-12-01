"""Independent neutral-v1 frozen execution regressions; no project training registry."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from geometric_coder.predictors import (
    FrozenPredictorExport,
    FrozenPredictorMember,
    GeCoPredictorRef,
    PredictorSourceSpec,
)


class ColumnProbability:
    classes_ = np.array([1, 0])
    n_features_in_ = 1

    def predict_proba(self, matrix):
        x = matrix.toarray() if sparse.issparse(matrix) else matrix
        p = np.asarray(x)[:, 0]
        return np.column_stack([p, 1 - p])

    def fit(self, *args, **kwargs):
        raise AssertionError("Frozen prediction must not fit")


class FutureStacker:
    classes_ = np.array([1, 0])
    n_features_in_ = 2

    def predict_proba(self, matrix):
        p = 0.8 * matrix[:, 0] + 0.2 * matrix[:, 1]
        return np.column_stack([p, 1 - p])

    def predict(self, matrix):
        raise AssertionError("Frozen threshold, not estimator.predict, defines labels")

    def fit(self, *args, **kwargs):
        raise AssertionError("Frozen prediction must not fit")


class BadStacker(FutureStacker):
    def __init__(self, problem):
        self.problem = problem

    def predict_proba(self, matrix):
        p = super().predict_proba(matrix)
        if self.problem == "extra_column":
            return np.column_stack([p, p[:, 0]])
        if self.problem == "short_rows":
            return p[:-1]
        if self.problem == "flat":
            return p[:, 0]
        if self.problem == "nan":
            p[0, 1] = np.nan
        if self.problem == "inf":
            p[0, 1] = np.inf
        if self.problem == "range":
            p[0, 1] = -0.1
        return p


def member(source_index, fit_id, estimator=None, **changes):
    values = dict(
        classifier_spec_id=fit_id + 100, classifier_fit_id=fit_id,
        classifier_name=f"member {fit_id}", fit_classifier_name=f"member {fit_id}",
        source_index=source_index, algorithm="unregistered_probability_member",
        hyperparameters={"threshold": 0.5}, score_kind="probability",
        positive_class=1, estimator=ColumnProbability() if estimator is None else estimator,
    )
    values.update(changes)
    return FrozenPredictorMember(**values)


def committee(**changes):
    values = dict(
        format_version=1, ref=GeCoPredictorRef("committee", 3, 4, "committee"),
        code_name="code", sources=(
            PredictorSourceSpec(0, 7, "sparse", 1, "external"),
            PredictorSourceSpec(1, 8, "dense", 1, "external"),
        ),
        members=(member(1, 21), member(0, 11)),
        aggregation="future_weighted", stacker=FutureStacker(), stacker_fit_id=42,
        positive_class=1, threshold=0.65, output_fields=("prediction", "probability"),
        stale_at_export=False, provenance={"member_fit_ids": [21, 11]},
        aggregation_kind="estimator",
    )
    values.update(changes)
    return FrozenPredictorExport(**values)


def matrices():
    return [sparse.csr_matrix([[0.9], [0.1], [0.0]]), np.array([[0.1], [0.9], [0.7]])]


def test_unknown_estimator_preserves_order_positive_class_and_threshold():
    export = committee()
    inputs = matrices()
    expected = 0.8 * inputs[1][:, 0] + 0.2 * inputs[0].toarray()[:, 0]
    actual = export.predict_batch(inputs)
    np.testing.assert_allclose(actual.probability, expected)
    np.testing.assert_array_equal(actual.prediction, expected >= 0.65)
    assert export.aggregation_kind == "estimator"
    manifest = json.loads(json.dumps(export.manifest()))
    assert manifest["aggregation_kind"] == "estimator"
    assert manifest["aggregation"] == "future_weighted"
    assert manifest["stacker_positive_class"] == 1
    assert [m["classifier_fit_id"] for m in manifest["members"]] == [21, 11]
    assert manifest["stacker_fit_id"] == 42
    assert manifest["provenance"] == {"member_fit_ids": [21, 11]}


@pytest.mark.parametrize("stacker_class,final_class", [(None, 0), (0, 1), (1, 0)])
def test_stacker_positive_class_fallback_and_override(stacker_class, final_class):
    export = committee(stacker_positive_class=stacker_class, positive_class=final_class)
    resolved = final_class if stacker_class is None else stacker_class
    inputs = matrices()
    p = 0.8 * inputs[1][:, 0] + 0.2 * inputs[0].toarray()[:, 0]
    np.testing.assert_allclose(export.predict_proba(inputs), p if resolved == 1 else 1 - p)
    assert export.manifest()["stacker_positive_class"] == resolved


@pytest.mark.parametrize("estimator,identifier,kind", [
    (LogisticRegression(random_state=0), "logistic_stack", None),
    (DecisionTreeClassifier(random_state=0), "decision_tree_stack", "estimator"),
    (RandomForestClassifier(n_estimators=7, random_state=0), "future_forest", "estimator"),
])
def test_fitted_sklearn_aggregator_parity(estimator, identifier, kind, monkeypatch):
    X = np.array([[0.1, 0.9], [0.9, 0.1], [0.7, 0.0], [0.2, 0.3]])
    estimator.fit(X, [0, 1, 1, 0])
    inputs = matrices()
    member_matrix = np.column_stack([inputs[1][:, 0], inputs[0].toarray()[:, 0]])
    expected = estimator.predict_proba(member_matrix)[:, 1]

    def no_fit(*args, **kwargs):
        raise AssertionError("Frozen prediction must not fit")

    monkeypatch.setattr(type(estimator), "fit", no_fit)
    export = committee(aggregation=identifier, aggregation_kind=kind, stacker=estimator)
    assert export.aggregation_kind == "estimator"
    np.testing.assert_allclose(export.predict_proba(inputs), expected)
    np.testing.assert_array_equal(export.predict(inputs), expected >= 0.65)


@pytest.mark.parametrize("rule,expected", [
    ("mean", [0.5, 0.5, 0.35]),
    ("median", [0.5, 0.5, 0.35]),
    ("minimum", [0.1, 0.1, 0.0]),
    ("maximum", [0.9, 0.9, 0.7]),
    ("harmonic_mean", [0.18, 0.18, 0.0]),
    ("geometric_mean", [0.3, 0.3, 0.0]),
])
@pytest.mark.parametrize("kind", [None, "arithmetic"])
def test_fixed_arithmetic_legacy_and_explicit(rule, expected, kind):
    export = committee(aggregation=rule, aggregation_kind=kind, stacker=None, stacker_fit_id=None)
    assert export.aggregation_kind == "arithmetic"
    np.testing.assert_allclose(export.predict_proba(matrices()), expected)


@pytest.mark.parametrize("aggregation", [None, "single"])
@pytest.mark.parametrize("kind", [None, "single"])
def test_legacy_positional_single_and_declared_positive_class(aggregation, kind):
    # The original 13 positional fields remain unchanged.
    export = FrozenPredictorExport(
        1, GeCoPredictorRef("classifier", 1, 2, "single"), "code",
        (PredictorSourceSpec(0, 7, "dense", 1, "local"),),
        (member(0, 11, positive_class=0),), aggregation, None, None, 0, 0.7,
        ("prediction", "probability"), False, {}, kind,
    )
    result = export.predict_batch([np.array([[0.1], [0.9], [0.3]])])
    np.testing.assert_allclose(result.probability, [0.9, 0.1, 0.7])
    np.testing.assert_array_equal(result.prediction, [1, 0, 1])
    assert export.manifest()["aggregation_kind"] == "single"


def test_standalone_margin_only_uses_native_labels():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = LinearSVC(random_state=0).fit(X, [0, 0, 1, 1])
    margin = member(
        0, 11, model, algorithm="linear_svm", score_kind="decision_score",
        hyperparameters={"probability": False, "threshold": 0.99},
    )
    export = FrozenPredictorExport(
        1, GeCoPredictorRef("classifier", 1, 2, "margin"), "code",
        (PredictorSourceSpec(0, 7, "dense", 1, "local"),), (margin,),
        None, None, None, 1, 0.99, ("prediction",), False, {},
    )
    actual = export.predict_batch([X])
    assert actual.probability is None
    np.testing.assert_array_equal(actual.prediction, model.predict(X))
    with pytest.raises(ValueError, match="does not define probability"):
        export.predict_proba([X])
    with pytest.raises(ValueError, match="requires probability scores"):
        committee(members=(member(1, 21), margin))


@pytest.mark.parametrize("problem", ["extra_column", "short_rows", "flat", "nan", "inf", "range"])
def test_invalid_stacker_probabilities_rejected(problem):
    export = committee(stacker=BadStacker(problem))
    with pytest.raises(ValueError, match="predict_proba|probabilities"):
        export.predict_proba(matrices())


@pytest.mark.parametrize("overrides,match", [
    ({"aggregation_kind": None}, "without aggregation_kind"),
    ({"aggregation_kind": "invalid"}, "Unknown aggregation_kind"),
    ({"aggregation": "mean"}, "contradicts"),
    ({"aggregation": "single"}, "contradicts"),
    ({"aggregation": ""}, "nonempty"),
    ({"aggregation_kind": "arithmetic", "aggregation": "mean"}, "stacker asset"),
    ({"stacker": None}, "fitted stacker"),
    ({"stacker": object()}, "predict_proba"),
    ({"threshold": float("nan")}, "threshold"),
    ({"format_version": 2}, "format_version"),
])
def test_structural_contradictions_rejected(overrides, match):
    with pytest.raises(ValueError, match=match):
        committee(**overrides)


def test_validate_classes_width_source_order_and_member_mapping():
    stacker = FutureStacker()
    stacker.classes_ = np.array([0, 0])
    with pytest.raises(ValueError, match="positive_class"):
        committee(stacker=stacker)
    stacker = FutureStacker()
    stacker.n_features_in_ = 3
    with pytest.raises(ValueError, match="requires 3 features"):
        committee(stacker=stacker)
    export = committee()
    with pytest.raises(ValueError, match="ordered indices"):
        replace(export, sources=export.sources[::-1])
    with pytest.raises(ValueError, match="exact source list"):
        replace(export, members=(member(0, 21), member(0, 11)))
    with pytest.raises(ValueError, match="same number of rows"):
        export.predict_proba([matrices()[0][:-1], matrices()[1]])
    with pytest.raises(ValueError, match="requires 1 features"):
        export.predict_proba([matrices()[0], np.zeros((3, 2))])


def test_shared_source_is_used_once_and_invalid_member_output_rejected():
    export = committee()
    source = export.sources[0]
    shared = replace(export, sources=(source,), members=(member(0, 21), member(0, 11)))
    np.testing.assert_allclose(shared.predict_proba([matrices()[0]]), [0.9, 0.1, 0.0])
    bad = ColumnProbability()
    bad.classes_ = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="binary fitted classes"):
        committee(members=(member(1, 21, bad), member(0, 11)))
    with pytest.raises(ValueError, match="probabilities"):
        export.predict_proba([matrices()[0], np.array([[0.1], [1.1], [0.5]])])


def test_shared_helper_preserves_empty_estimator_batch(monkeypatch):
    from geometric_coder.committee_stacking import estimator_probabilities
    from geometric_coder.probability import estimator_probabilities as shared

    assert estimator_probabilities is shared
    export = committee()

    def no_predict(*args, **kwargs):
        raise AssertionError("Empty batches must not call sklearn")

    monkeypatch.setattr(FutureStacker, "predict_proba", no_predict)
    monkeypatch.setattr(ColumnProbability, "predict_proba", no_predict)
    output = export.predict_batch([sparse.csr_matrix((0, 1)), np.empty((0, 1))])
    assert output.probability.shape == output.prediction.shape == (0,)
    with pytest.raises(ValueError, match="requires 2 features"):
        shared(export.stacker, np.empty((0, 3)))
