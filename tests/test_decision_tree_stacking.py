"""Decision-tree stacker acceptance using real member fits and Dash callbacks."""

from __future__ import annotations

import inspect
import json

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.tree import DecisionTreeClassifier

import geometric_coder.committee_stacking as stacking
import geometric_coder.project as project_module
from geometric_coder.ui.app import create_app
from test_committee_lazy_readiness import _ranking_recommend, _trained_committee
from test_committee_oof import _project as _oof_project
from test_predictor_export import _label_training_examples, _project as _mixed_project


TREE = "decision_tree_stack"


def _train(project, code, committee, **kwargs):
    return project.train_classifier_committee(
        code_id=code, committee_id=committee, **kwargs
    )


def _status(project, code, committee):
    return project.classifier_committee_status(
        code_id=code, committee_id=committee
    )["status"]


def _tree_selection(fit):
    return fit["training_snapshot"]["aggregation_fit"]


def _draft(project, code, committee):
    return project.apply_run(project.create_apply_run(
        code_id=code, source_kind="committee", source_id=committee,
    ))


@pytest.mark.parametrize("tune", [False, True])
def test_tree_stacker_consumes_real_oof_once_and_scores_frozen_members(
    tmp_path, monkeypatch, tune,
):
    project, code, committee = _oof_project(tmp_path)
    definition = project.database.get_classifier_committee(committee)
    specs = [int(row["classifier_spec_id"]) for row in definition["members"]]
    project.update_classifier_committee(
        committee, name=definition["name"], classifier_spec_ids=specs,
        aggregation=TREE, aggregation_hyperparameters={"max_depth": 4},
    )
    builds = []
    member_calls = []
    meta_calls = []
    final_calls = []
    original_oof = project_module.out_of_fold_probabilities
    original_member = stacking.fit_classifier
    original_final = project_module.fit_classifier

    def oof(**kwargs):
        matrix = original_oof(**kwargs)
        builds.append((list(kwargs["observation_ids"]), matrix.copy()))
        return matrix

    def member_or_candidate(**kwargs):
        if kwargs["algorithm"] == "decision_tree" and kwargs["training_matrix"].shape[1] == 2:
            meta_calls.append(kwargs["training_matrix"].copy())
        else:
            member_calls.append(kwargs)
        return original_member(**kwargs)

    def final(**kwargs):
        final_calls.append(kwargs)
        return original_final(**kwargs)

    monkeypatch.setattr(project_module, "out_of_fold_probabilities", oof)
    monkeypatch.setattr(stacking, "fit_classifier", member_or_candidate)
    monkeypatch.setattr(project_module, "fit_classifier", final)
    fit = _train(project, code, committee, tune=tune)
    assert len(builds) == 1
    assert len(member_calls) == 10
    assert len(final_calls) == 1
    ids, oof_matrix = builds[0]
    np.testing.assert_array_equal(final_calls[0]["training_matrix"], oof_matrix)
    maps = project.database.classifier_score_maps(fit["member_fit_ids"])
    cached = np.column_stack([
        [maps[fit_id][oid] for oid in ids] for fit_id in fit["member_fit_ids"]
    ])
    assert np.max(np.abs(oof_matrix - cached)) > 1e-6
    selection = _tree_selection(fit)
    assert selection["algorithm"] == "decision_tree"
    requested = fit["training_snapshot"]["aggregation_hyperparameters"]
    assert requested["max_depth"] == 4
    assert requested["min_samples_leaf"] == 2
    if tune:
        diagnostics = selection["selection"]
        assert diagnostics["method"] == "oof_matrix_cv"
        assert diagnostics["metric"] == "log_loss"
        assert diagnostics["seed"] == 0
        assert diagnostics["folds"] == 5
        assert len(diagnostics["results"]) == 10  # custom anchor + nine grid points
        assert len(meta_calls) == 50
        assert selection["selected_hyperparameters"] == min(
            diagnostics["results"], key=lambda row: row["mean_log_loss"]
        )["hyperparameters"]
    else:
        assert not meta_calls
        assert selection["selection"]["method"] == "fixed"
        assert selection["selected_hyperparameters"] == requested
    estimator = project.artifacts.load_model(project.project_dir, fit["artifact_path"])
    assert isinstance(estimator, DecisionTreeClassifier)
    assert estimator.n_features_in_ == 2
    rows = project.database.classifier_committee_predictions(fit["committee_fit_id"])
    expected = estimator.predict_proba(np.column_stack([
        [maps[fit_id][int(row["observation_id"])] for row in rows]
        for fit_id in fit["member_fit_ids"]
    ]))[:, list(estimator.classes_).index(1)]
    np.testing.assert_allclose([row["probability"] for row in rows], expected)
    assert _status(project, code, committee) == "current"


def test_tree_tuning_is_deterministic_bounded_and_anchor_first(monkeypatch):
    matrix = np.asarray([[i / 12, ((i * 7) % 12) / 12] for i in range(12)])
    labels = np.asarray([0, 1] * 6)
    requested = {"max_depth": 4, "min_samples_leaf": 3}
    original = stacking.fit_classifier
    calls = []

    def record(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(stacking, "fit_classifier", record)
    first = stacking.select_aggregation_hyperparameters(
        TREE, requested, matrix, labels, tune=True,
    )
    assert len(calls) == 50
    assert first[1]["results"][0]["hyperparameters"]["max_depth"] == 4
    assert first[1]["results"][0]["hyperparameters"]["min_samples_leaf"] == 3
    second = stacking.select_aggregation_hyperparameters(
        TREE, requested, matrix, labels, tune=True,
    )
    assert first == second
    assert len(calls) == 100
    assert all(call["training_matrix"].shape[1] == 2 for call in calls)
    assert all(call["scoring_matrix"].shape[0] < len(matrix) for call in calls)
    # A tie on a constant matrix must favor the requested configuration.
    selected, _ = stacking.select_aggregation_hyperparameters(
        TREE, requested, np.zeros_like(matrix), labels, tune=True,
    )
    assert selected["max_depth"] == 4
    assert selected["min_samples_leaf"] == 3


def test_tree_current_fit_reused_unless_explicitly_retuned(tmp_path, monkeypatch):
    project, code, _, _, committee, _ = _trained_committee(tmp_path, TREE)
    first = _train(project, code, committee)
    original = project_module.out_of_fold_probabilities
    builds = []

    def record(**kwargs):
        builds.append(1)
        return original(**kwargs)

    monkeypatch.setattr(project_module, "out_of_fold_probabilities", record)
    assert _train(project, code, committee)["committee_fit_id"] == first["committee_fit_id"]
    assert _train(project, code, committee, tune=True, retune_current=False)[
        "committee_fit_id"
    ] == first["committee_fit_id"]
    assert not builds
    tuned = _train(project, code, committee, tune=True)
    assert tuned["committee_fit_id"] != first["committee_fit_id"]
    assert _tree_selection(tuned)["selection"]["method"] == "oof_matrix_cv"
    assert len(builds) == 1
    assert _train(project, code, committee)["committee_fit_id"] == tuned["committee_fit_id"]
    assert len(builds) == 1


def test_tree_insufficient_evidence_then_automatic_training(tmp_path, monkeypatch):
    project = _mixed_project(tmp_path)
    code = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code)
    specs = [int(row["classifier_spec_id"]) for row in project.classifier_specs(code_id=code)]
    rows = project.database.list_observations()
    for i, label in [(0, "positive"), (3, "negative")]:
        project.annotate(int(rows[i]["observation_id"]), code, label)
    project.train_classifiers(code_id=code, classifier_spec_ids=specs)
    committee = project.create_classifier_committee(
        code_id=code, name="tree", classifier_spec_ids=specs, aggregation=TREE,
    )
    with pytest.raises(ValueError, match="at least two jointly represented"):
        _train(project, code, committee)
    assert project.train_committee_after_evidence_change(
        code_id=code, committee_id=committee, tune=True,
    )["status"] == "awaiting_evidence"
    assert _status(project, code, committee) == "not_trained"
    for i, label in [(1, "positive"), (4, "negative")]:
        project.annotate(int(rows[i]["observation_id"]), code, label)
    project.train_classifiers(code_id=code, classifier_spec_ids=specs)
    result = project.train_committee_after_evidence_change(
        code_id=code, committee_id=committee, tune=True,
    )
    assert result["status"] == "trained"
    assert _status(project, code, committee) == "current"

    def forbid(*args, **kwargs):
        raise AssertionError("Current automatic training must not fit again.")

    monkeypatch.setattr(project, "train_classifier_committee", forbid)
    assert project.train_committee_after_evidence_change(
        code_id=code, committee_id=committee, tune=True,
    ) == {"status": "already_current", "committee_fit_id": result["committee_fit_id"]}


def test_tree_mixed_sparse_dense_members_and_prediction_extension(tmp_path, monkeypatch):
    project = _mixed_project(tmp_path, multi_geometry=True)
    code = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code)
    _label_training_examples(project, code)
    specs = {str(row["geometry_name"]): row for row in project.classifier_specs(code_id=code)}
    ids = [int(specs[name]["classifier_spec_id"]) for name in ("lexical", "svd")]
    project.train_classifiers(code_id=code, classifier_spec_ids=ids)
    committee = project.create_classifier_committee(
        code_id=code, name="mixed tree", classifier_spec_ids=ids, aggregation=TREE,
    )
    original = project_module.out_of_fold_probabilities

    def mixed(**kwargs):
        members = kwargs["members"]
        assert sparse.issparse(members[0].matrix)
        assert not sparse.issparse(members[1].matrix)
        return original(**kwargs)

    monkeypatch.setattr(project_module, "out_of_fold_probabilities", mixed)
    fit = _train(project, code, committee)
    fit_id = fit["committee_fit_id"]
    before = project.database.classifier_committee_predictions(fit_id)
    project.ingest(pd.DataFrame({"row_id": [8, 9], "text": ["excellent helpful", "bad weak"]}))

    def forbid(*args, **kwargs):
        raise AssertionError("Extending predictions must not refit any model.")

    monkeypatch.setattr(project_module, "out_of_fold_probabilities", forbid)
    monkeypatch.setattr(project_module, "fit_classifier", forbid)
    reused = _train(project, code, committee)
    assert reused["committee_fit_id"] == fit_id
    after = project.database.classifier_committee_predictions(fit_id)
    assert len(after) == len(before) + 2
    prior = {row["observation_id"]: row["probability"] for row in before}
    assert all(row["probability"] == prior[row["observation_id"]]
               for row in after if row["observation_id"] in prior)
    maps = project.database.classifier_score_maps(fit["member_fit_ids"])
    estimator = project.artifacts.load_model(project.project_dir, fit["artifact_path"])
    matrix = np.column_stack([
        [maps[fid][int(row["observation_id"])] for row in after]
        for fid in fit["member_fit_ids"]
    ])
    np.testing.assert_allclose(
        [row["probability"] for row in after], estimator.predict_proba(matrix)[:, 1],
    )


def test_tree_stale_transitions_and_frozen_recommendation_apply_provenance(tmp_path, monkeypatch):
    project, code, specs, _, committee, _ = _trained_committee(tmp_path, TREE)
    frozen = _train(project, code, committee)
    fit_id = frozen["committee_fit_id"]
    member_ids = frozen["member_fit_ids"]

    def change(aggregation):
        project.update_classifier_committee(
            committee, name="quality committee", classifier_spec_ids=specs,
            aggregation=aggregation,
        )

    def forbid(*args, **kwargs):
        raise AssertionError("Recommendation and Apply must not train.")

    monkeypatch.setattr(project, "train_classifier_committee", forbid)
    assert _status(project, code, committee) == "current"
    change("mean")
    assert _status(project, code, committee) == "current"
    assert _ranking_recommend(project, code, committee)
    fixed = _draft(project, code, committee)
    assert fixed["aggregation"] == "mean"
    assert fixed["committee_fit_id"] is None
    change("logistic_stack")
    assert _status(project, code, committee) == "stale"
    candidate = _ranking_recommend(project, code, committee)
    assert candidate["stale_committee"]
    assert candidate["committee_fit_id"] == fit_id
    assert candidate["committee_aggregation"] == TREE
    draft = _draft(project, code, committee)
    assert draft["aggregation"] == TREE
    assert draft["committee_fit_id"] == fit_id
    assert sorted(draft["classifier_fit_ids"]) == sorted(member_ids)
    change(TREE)
    assert _status(project, code, committee) == "stale"
    assert _draft(project, code, committee)["committee_fit_id"] == fit_id


def test_legacy_oof_logistic_snapshot_without_new_metadata_reuses_fit(tmp_path, monkeypatch):
    project, code, _, _, committee, _ = _trained_committee(tmp_path, "logistic_stack")
    fit = _train(project, code, committee)
    snapshot = dict(fit["training_snapshot"])
    snapshot.pop("aggregation_fit")
    snapshot.pop("aggregation_hyperparameters")
    with project.database.connect() as connection:
        connection.execute(
            "UPDATE classifier_committee_fits SET training_snapshot_json = ? "
            "WHERE committee_fit_id = ?",
            (json.dumps(snapshot), fit["committee_fit_id"]),
        )
    assert _status(project, code, committee) == "current"

    def forbid(*args, **kwargs):
        raise AssertionError("Legacy OOF logistic fits must remain reusable.")

    monkeypatch.setattr(project_module, "out_of_fold_probabilities", forbid)
    assert _train(project, code, committee, tune=True)["committee_fit_id"] == fit["committee_fit_id"]


def test_actual_committee_callbacks_create_configure_train_and_tune(tmp_path, monkeypatch):
    from dash._callback_context import context_value
    from dash._utils import AttributeDict

    project, code, specs, _, _, _ = _trained_committee(tmp_path, "mean")
    app = create_app(project)

    def callback(name, output):
        # Dash also registers clientside callbacks, which have no Python
        # callback entry. Select only registered server-side functions.
        matches = [
            inspect.unwrap(entry["callback"])
            for key, entry in app.callback_map.items()
            if "callback" in entry
            and output in key
            and inspect.unwrap(entry["callback"]).__name__ == name
        ]
        assert len(matches) == 1, (name, output, matches)
        return matches[0]

    manager = callback("manage_committee_modal", "committee-create-modal.style")
    configure = callback("configure_committee_train_button", "focus-train-committee.disabled")
    train = callback("train_selected_committee", "focus-committee-train-status.children")
    token = context_value.set(AttributeDict(
        triggered_inputs=[{"prop_id": "committee-save.n_clicks", "value": 1}],
    ))
    try:
        result = manager(0, 0, 0, 0, 1, 0, 0, code, "UI tree", list(specs),
                         TREE, [], [], None, 0)
    finally:
        context_value.reset(token)
    assert result[6] == "Committee saved."
    assert result[7] == 1
    committee = next(row for row in project.classifier_committees(code)
                     if row["name"] == "UI tree")
    cid = int(committee["committee_id"])
    assert committee["aggregation"] == TREE
    assert configure(cid, 1) == ({}, False)
    assert configure(None, 1) == ({"display": "none"}, True)
    assert _status(project, code, cid) == "not_trained"
    member_calls = []
    original_train = project.train_classifier

    def record_member(**kwargs):
        member_calls.append(kwargs)
        return original_train(**kwargs)

    monkeypatch.setattr(project, "train_classifier", record_member)
    message, refresh = train(1, code, cid, 0, [])
    assert refresh == 1
    assert member_calls == []
    first = project.database.latest_classifier_committee_fit(committee_id=cid, code_id=code)
    assert message == f"Committee members are current; learned aggregation #{first['committee_fit_id']} is ready."
    assert _tree_selection(first)["selection"]["method"] == "fixed"
    assert _status(project, code, cid) == "current"
    message, refresh = train(2, code, cid, refresh, ["tune"])
    assert refresh == 2
    assert [call["classifier_spec_id"] for call in member_calls] == list(specs)
    assert all(call["tune"] and call["retune_current"] for call in member_calls)
    second = project.database.latest_classifier_committee_fit(committee_id=cid, code_id=code)
    assert message == f"Committee members are current; learned aggregation #{second['committee_fit_id']} is ready."
    assert second["committee_fit_id"] != first["committee_fit_id"]
    assert _tree_selection(second)["selection"]["method"] == "oof_matrix_cv"
