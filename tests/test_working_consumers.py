"""Scientific-state regressions for real working-overlay consumers.

Small local geometries and deterministic injected boundaries, no model downloads.
"""
from __future__ import annotations

import inspect
import sqlite3

import numpy as np
import pandas as pd
import pytest

from geometric_coder import CountGeometry, GeometricCoder
from geometric_coder.ui.working import OperationCancelled, WorkingController


def project_fixture(tmp_path):
    project = GeometricCoder.create(
        project_dir=tmp_path / "consumers.geco",
        data=pd.DataFrame({"id": list(range(8)), "text": [
            "clear useful helpful", "clear excellent", "helpful great", "useful clear",
            "bad confusing weak", "bad terrible", "weak poor", "confusing unclear",
        ]}),
        keys=["id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    gid = int(project.database.get_geometry_by_name("lexical")["geometry_id"])
    return project, gid


def trained_fixture(project):
    code = project.create_code("Quality")
    project.ensure_default_classifier_specs(code_id=code)
    spec = int(project.classifier_specs(code_id=code)[0]["classifier_spec_id"])
    observations = project.database.list_observations()
    for index in (0, 1, 4, 5):
        project.annotate(int(observations[index]["observation_id"]), code,
                         "positive" if index < 4 else "negative")
    fit = project.train_classifier(code_id=code, classifier_spec_id=spec)
    return code, spec, fit


def key(number):
    return f"{number:032x}"


def files(project):
    return {p.name: p.read_bytes() for p in project.artifacts.view_dir.iterdir() if p.is_file()}


def test_view_cancel_commit_and_failed_registration_preserve_artifacts(tmp_path, monkeypatch):
    from geometric_coder import project as project_module

    project, gid = project_fixture(tmp_path)
    prior = project.create_view(geometry_id=gid, name="retained", method="pca")
    before = files(project)
    coords = project.view_coordinates(prior).copy()
    rows = project.views(gid)
    controller = WorkingController()
    original_fit = project_module.fit_view

    def abort_after_fit(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        assert controller.status(key(1))["stage"] == "Fitting view"
        assert controller.abort(key(1))["state"] == "stopping"
        return result

    monkeypatch.setattr(project_module, "fit_view", abort_after_fit)
    with pytest.raises(OperationCancelled):
        with controller.operation(key(1), progress=True, cancellable=True) as op:
            project.create_view(geometry_id=gid, name="canceled", method="pca", operation=op)
    assert controller.status(key(1))["state"] == "canceled"
    assert project.views(gid) == rows
    assert files(project) == before

    monkeypatch.setattr(project_module, "fit_view", original_fit)
    with pytest.raises(sqlite3.IntegrityError):
        with controller.operation(key(2), progress=True, cancellable=True) as op:
            project.create_view(geometry_id=gid, name="retained", method="pca", operation=op)
    assert controller.status(key(2))["state"] == "failed"
    assert project.views(gid) == rows
    assert files(project) == before
    np.testing.assert_array_equal(project.view_coordinates(prior), coords)

    original_register = project.database.register_view
    def abort_during_registration(**kwargs):
        assert controller.abort(key(3))["state"] == "committing"
        return original_register(**kwargs)

    monkeypatch.setattr(project.database, "register_view", abort_during_registration)
    with controller.operation(key(3), progress=True, cancellable=True) as op:
        created = project.create_view(geometry_id=gid, name="success", method="pca", operation=op)
    assert controller.status(key(3))["state"] == "succeeded"
    assert created != prior
    np.testing.assert_allclose(project.view_coordinates(created), coords)
    assert all(files(project)[name] == value for name, value in before.items())


def test_apply_cancel_evidence_revalidation_and_commit_wins(tmp_path, monkeypatch):
    from geometric_coder import project as project_module

    project, _ = project_fixture(tmp_path)
    code, spec, fit = trained_fixture(project)
    args = dict(code_id=code, source_kind="classifier", source_id=spec)
    prior = project.create_apply_run(**args)
    proposals = project.apply_proposals(prior)
    runs = project.apply_runs(code_id=code)
    evidence = project.current_annotations(code)
    controller = WorkingController()
    original_build = project_module.build_apply_proposals

    def abort_after_proposals(*args, **kwargs):
        result = original_build(*args, **kwargs)
        assert controller.status(key(1))["stage"] == "Building reviewable proposals"
        assert controller.abort(key(1))["state"] == "stopping"
        return result

    monkeypatch.setattr(project_module, "build_apply_proposals", abort_after_proposals)
    with pytest.raises(OperationCancelled):
        with controller.operation(key(1), progress=True, cancellable=True) as op:
            project.create_apply_run(**args, operation=op)
    assert project.apply_runs(code_id=code) == runs
    assert project.apply_proposals(prior) == proposals
    assert project.current_annotations(code) == evidence

    def change_evidence(*args, **kwargs):
        result = original_build(*args, **kwargs)
        project.annotate(project.observation_id_for_unit(int(proposals[0]["unit_id"])),
                         code, "positive")
        return result

    monkeypatch.setattr(project_module, "build_apply_proposals", change_evidence)
    with pytest.raises(ValueError, match="Human evidence changed"):
        with controller.operation(key(2), progress=True, cancellable=True) as op:
            project.create_apply_run(**args, operation=op)
    assert project.apply_runs(code_id=code) == runs
    assert project.apply_proposals(prior) == proposals
    assert len(project.current_annotations(code)) == len(evidence) + 1

    monkeypatch.setattr(project_module, "build_apply_proposals", original_build)
    original_register = project.database.register_apply_run

    def abort_during_registration(**kwargs):
        assert controller.abort(key(3))["state"] == "committing"
        assert kwargs["classifier_fit_ids"] == [int(fit["classifier_fit_id"])]
        return original_register(**kwargs)

    monkeypatch.setattr(project.database, "register_apply_run", abort_during_registration)
    with controller.operation(key(3), progress=True, cancellable=True) as op:
        result = project.create_apply_run(**args, operation=op)
    assert controller.status(key(3))["state"] == "succeeded"
    assert result != prior
    assert project.apply_proposals(prior) == proposals
    assert len(project.apply_proposals(result)) == len(proposals) - 1


def callback(app, name):
    return next(inspect.unwrap(row["callback"]) for row in app.callback_map.values()
                if "callback" in row and inspect.unwrap(row["callback"]).__name__ == name)


def test_cosine_abort_generation_race_and_retry(tmp_path, monkeypatch):
    from geometric_coder.ui.app import create_app

    project, gid = project_fixture(tmp_path)
    cache = project.saved_semantic_searches
    qid = cache.register("clear")
    model = "fixture-model"
    cache.store_rerank(cache.capture_rerank("clear", model), [0], [0.7], provenance={})
    prior_rerank = cache.find_rerank("clear", model)
    identity = cache.cosine_identity("clear")
    app = create_app(project, device="cpu")
    compute = callback(app, "display_active_semantic")
    controller = app._geco_working
    original_transform = project.transform_query

    def cancel_transform(*args, **kwargs):
        vector = original_transform(*args, **kwargs)
        assert controller.status(key(1))["stage"] == "Transforming query"
        assert controller.abort(key(1))["state"] == "stopping"
        return vector

    monkeypatch.setattr(project, "transform_query", cancel_transform)
    controller.register(key(1))
    result = compute("clear", gid, {"id": key(1)})
    assert result["status"] == "Cosine search canceled."
    assert not result.get("token")
    assert cache.find("clear", gid) is None
    assert cache.cosine_identity("clear") == identity
    assert cache.find_rerank("clear", model) == prior_rerank

    def replace_registration(*args, **kwargs):
        vector = original_transform(*args, **kwargs)
        cache.delete_cosine(qid)
        assert cache.register("clear") == qid  # reranking retains shared row
        return vector

    monkeypatch.setattr(project, "transform_query", replace_registration)
    controller.register(key(2))
    result = compute("clear", gid, {"id": key(2)})
    assert "deleted" in result["status"]
    assert not result.get("token")
    assert cache.find("clear", gid) is None
    assert cache.cosine_identity("clear") != identity
    assert cache.find_rerank("clear", model) == prior_rerank

    monkeypatch.setattr(project, "transform_query", original_transform)
    controller.register(key(3))
    result = compute("clear", gid, {"id": key(3)})
    assert result["cosine_generation"] == cache.cosine_identity("clear")[1]
    assert result["token"]
    expected = project.semantic_search("clear", geometry_names=["lexical"])["lexical"]
    np.testing.assert_allclose(cache.find("clear", gid)["scores"], expected)
    assert controller.status(key(3))["state"] == "succeeded"

    def forbidden(*args, **kwargs):
        raise AssertionError("Cached cosine scores must not be recomputed")

    monkeypatch.setattr(project, "transform_query", forbidden)
    controller.register(key(4))
    cached = compute("clear", gid, {"id": key(4)})
    assert cached["token"] and cached["cosine_generation"] == result["cosine_generation"]
    assert controller.status(key(4))["state"] == "succeeded"


def test_teaching_assessment_and_training_are_progress_only(tmp_path):
    project, _ = project_fixture(tmp_path)
    code, spec, fit = trained_fixture(project)
    controller = WorkingController()
    stages = []
    with controller.operation(key(1), progress=True) as op:
        def report(stage):
            stages.append(stage)
            op.report(stage)
            assert controller.abort(key(1))["state"] == "running"
        observation = project.create_teaching_example(
            code_id=code, text="clear helpful example", label="positive",
            assess_before_training=True, progress=report,
        )
    assert "Saving human teaching example" in stages
    assert "Transforming missing derived observations" in stages
    assert "Assessing example using retained fits" in stages
    assert any(row["observation_id"] == observation and row["value"] == "positive"
               for row in project.current_annotations(code))
    assert controller.status(key(1))["state"] == "succeeded"
    evidence = project.current_annotations(code)
    stages.clear()
    with controller.operation(key(2), progress=True) as op:
        def report_training(stage):
            stages.append(stage)
            op.report(stage)
            assert controller.abort(key(2))["state"] == "running"
        result = project.train_classifiers(code_id=code, classifier_spec_ids=[spec],
                                           progress=report_training)
    assert any("Fitting classifier" in stage for stage in stages)
    assert result[spec]["classifier_fit_id"] != fit["classifier_fit_id"]
    assert project.current_annotations(code) == evidence


def test_prediction_geometry_cancel_keeps_prior_result(tmp_path, monkeypatch):
    from dash import no_update
    from geometric_coder.ui.app import create_app

    project, _ = project_fixture(tmp_path)
    code, spec, fit = trained_fixture(project)
    app = create_app(project, device="cpu")
    refresh = callback(app, "refresh_prediction_geometry")
    controller = app._geco_working
    controller.register(key(1))
    prior, status = refresh({"id": key(1)}, "probability", code, [spec])
    assert prior["cache_key"] and "Refreshed" in status
    assert controller.status(key(1))["state"] == "succeeded"
    original = project.classifier_prediction_geometry
    evidence = project.current_annotations(code)
    predictions = project.database.classifier_predictions(int(fit["classifier_fit_id"]))

    def abort_after_projection(*args, **kwargs):
        result = original(*args, **kwargs)
        assert controller.abort(key(2))["state"] == "stopping"
        return result

    monkeypatch.setattr(project, "classifier_prediction_geometry", abort_after_projection)
    controller.register(key(2))
    result, status = refresh({"id": key(2)}, "probability", code, [spec])
    assert result is no_update and "canceled" in status
    assert controller.status(key(2))["state"] == "canceled"
    assert project.current_annotations(code) == evidence
    assert project.database.classifier_predictions(int(fit["classifier_fit_id"])) == predictions

    monkeypatch.setattr(project, "classifier_prediction_geometry", original)
    controller.register(key(3))
    result, status = refresh({"id": key(3)}, "probability", code, [spec])
    assert result["cache_key"] != prior["cache_key"]
    assert controller.status(key(3))["state"] == "succeeded"


@pytest.mark.parametrize("status", ["inactive", "deleted"])
def test_apply_teaching_eligibility_change_preserves_draft_and_retry(tmp_path, monkeypatch, status):
    from geometric_coder import project as project_module

    project, gid = project_fixture(tmp_path)
    code = project.create_code("Quality")
    spec = project.create_classifier_spec(code_id=code, name="lexical", geometry_id=gid)
    observations = project.database.list_observations()
    for index in (4, 5):
        project.annotate(int(observations[index]["observation_id"]), code, "negative")
    teaching = project.create_teaching_example(
        code_id=code, text="clear useful helpful", label="positive",
    )
    fit = project.train_classifier(code_id=code, classifier_spec_id=spec)
    args = dict(code_id=code, source_kind="classifier", source_id=spec)
    prior = project.create_apply_run(**args)
    runs = project.apply_runs(code_id=code)
    proposals = project.apply_proposals(prior)
    evidence = project.current_annotations(code)
    original_build = project_module.build_apply_proposals

    def deactivate_after_calculation(*args, **kwargs):
        result = original_build(*args, **kwargs)
        project.set_teaching_example_status(teaching, status)
        return result

    monkeypatch.setattr(project_module, "build_apply_proposals", deactivate_after_calculation)
    with pytest.raises(ValueError, match="Human evidence eligibility changed"):
        project.create_apply_run(**args)
    assert project.apply_runs(code_id=code) == runs
    assert project.apply_proposals(prior) == proposals
    assert project.current_annotations(code) == evidence
    assert project.teaching_examples(code, include_deleted=True)[0]["teaching_status"] == status
    assert project.training_label_counts(code) == {"positive": 0, "negative": 2}

    monkeypatch.setattr(project_module, "build_apply_proposals", original_build)
    with pytest.raises(ValueError, match="human-reviewed positive"):
        project.create_apply_run(**args)
    project.set_teaching_example_status(teaching, "active")
    retry = project.create_apply_run(**args)
    assert retry != prior
    assert project.apply_run(retry)["classifier_fit_ids"] == [int(fit["classifier_fit_id"])]
    assert project.apply_proposals(prior) == proposals
    assert project.current_annotations(code) == evidence


def trained_committee_fixture(project, gid, aggregation):
    code, first, first_fit = trained_fixture(project)
    second = project.create_classifier_spec(
        code_id=code, name="second lexical", geometry_id=gid,
        hyperparameters={"regularization": 2.0},
    )
    second_fit = project.train_classifier(code_id=code, classifier_spec_id=second)
    committee = project.create_classifier_committee(
        code_id=code, name="committee", classifier_spec_ids=[first, second],
        aggregation=aggregation,
    )
    return code, first, second, first_fit, second_fit, committee


@pytest.mark.parametrize("change", ["membership", "aggregation"])
def test_apply_fixed_committee_definition_change_rejects_publication(tmp_path, monkeypatch, change):
    from geometric_coder import project as project_module

    project, gid = project_fixture(tmp_path)
    code, first, second, _, _, committee = trained_committee_fixture(project, gid, "mean")
    args = dict(code_id=code, source_kind="committee", source_id=committee)
    prior = project.create_apply_run(**args)
    before_run = project.apply_run(prior)
    runs = project.apply_runs(code_id=code)
    proposals = project.apply_proposals(prior)
    evidence = project.current_annotations(code)
    original_build = project_module.build_apply_proposals
    members = [first] if change == "membership" else [first, second]
    aggregation = "maximum" if change == "aggregation" else "mean"

    def change_after_calculation(*args, **kwargs):
        result = original_build(*args, **kwargs)
        project.update_classifier_committee(
            committee, name="committee", classifier_spec_ids=members,
            aggregation=aggregation,
        )
        return result

    monkeypatch.setattr(project_module, "build_apply_proposals", change_after_calculation)
    with pytest.raises(ValueError, match="committee membership changed"):
        project.create_apply_run(**args)
    assert project.apply_runs(code_id=code) == runs
    assert project.apply_run(prior) == before_run
    assert project.apply_proposals(prior) == proposals
    assert project.current_annotations(code) == evidence
    changed = project.database.get_classifier_committee(committee)
    assert changed["aggregation"] == aggregation
    assert [row["classifier_spec_id"] for row in changed["members"]] == members

    monkeypatch.setattr(project_module, "build_apply_proposals", original_build)
    retry = project.create_apply_run(**args)
    assert retry != prior
    result = project.apply_run(retry)
    assert result["aggregation"] == aggregation
    expected = [
        project.database.latest_classifier_fit(
            classifier_spec_id=spec, code_id=code,
        )["classifier_fit_id"]
        for spec in members
    ]
    assert sorted(result["classifier_fit_ids"]) == sorted(expected)
    assert project.apply_run(prior) == before_run
    assert project.apply_proposals(prior) == proposals


def test_apply_retains_learned_committee_fit_members_despite_new_member_fit(tmp_path, monkeypatch):
    project, gid = project_fixture(tmp_path)
    code, first, second, first_fit, second_fit, committee = trained_committee_fixture(
        project, gid, "logistic_stack",
    )
    learned = project.train_classifier_committee(code_id=code, committee_id=committee)
    frozen = [int(first_fit["classifier_fit_id"]), int(second_fit["classifier_fit_id"])]
    assert learned["training_snapshot"]["member_fit_ids"] == frozen
    args = dict(code_id=code, source_kind="committee", source_id=committee)
    prior = project.create_apply_run(**args)
    before_run = project.apply_run(prior)
    proposals = project.apply_proposals(prior)
    evidence = project.current_annotations(code)

    # Explicitly refit one member without changing human evidence or the
    # learned stacker's fitted state. Apply must use the old stacker scores.
    spec = project.database.get_classifier_spec(first)
    project.update_classifier_spec(
        first, name=spec["name"],
        hyperparameters={**spec["hyperparameters"], "regularization": 3.0},
    )
    newer = project.train_classifier(code_id=code, classifier_spec_id=first)
    newer_id = int(newer["classifier_fit_id"])
    assert newer_id != frozen[0]
    assert project.current_annotations(code) == evidence

    retry = project.create_apply_run(**args)
    run = project.apply_run(retry)
    assert run["committee_fit_id"] == int(learned["committee_fit_id"])
    assert sorted(run["classifier_fit_ids"]) == sorted(frozen)
    by_unit = {row["unit_id"]: row["probability"] for row in proposals}
    assert {row["unit_id"]: row["probability"] for row in project.apply_proposals(retry)} == by_unit

    # Direct guard fixture: substitute the newer component identity at the
    # publication boundary. This must not masquerade as the retained fit.
    runs = project.apply_runs(code_id=code)
    register = project.database.register_apply_run

    def wrong_member(**kwargs):
        assert kwargs["classifier_fit_ids"] == frozen
        return register(**{**kwargs, "classifier_fit_ids": [newer_id, frozen[1]]})

    monkeypatch.setattr(project.database, "register_apply_run", wrong_member)
    with pytest.raises(ValueError, match="retained committee fit changed"):
        project.create_apply_run(**args)
    assert project.apply_runs(code_id=code) == runs
    assert project.apply_run(prior) == before_run
    assert project.apply_proposals(prior) == proposals
    assert project.current_annotations(code) == evidence


@pytest.mark.parametrize("mismatch", ["order", "membership"])
def test_apply_atomic_universe_snapshot_mismatch_rejects_publication(tmp_path, monkeypatch, mismatch):
    project, _ = project_fixture(tmp_path)
    code, spec, fit = trained_fixture(project)
    args = dict(code_id=code, source_kind="classifier", source_id=spec)
    prior = project.create_apply_run(**args)
    before_run = project.apply_run(prior)
    runs = project.apply_runs(code_id=code)
    proposals = project.apply_proposals(prior)
    evidence = project.current_annotations(code)
    units = [int(row["unit_id"]) for row in project.units()]
    register = project.database.register_apply_run

    # There is no supported corpus reorder/removal during a running Apply.
    # Exercise the real transaction guard with a mismatched captured snapshot,
    # not a destructive edit to the project corpus or its aligned geometry.
    def stale_universe(**kwargs):
        assert kwargs["expected_unit_ids"] == units
        changed = units[::-1] if mismatch == "order" else units[:-1]
        return register(**{**kwargs, "expected_unit_ids": changed})

    monkeypatch.setattr(project.database, "register_apply_run", stale_universe)
    with pytest.raises(ValueError, match="atomic observation universe changed"):
        project.create_apply_run(**args)
    assert project.apply_runs(code_id=code) == runs
    assert project.apply_run(prior) == before_run
    assert project.apply_proposals(prior) == proposals
    assert project.current_annotations(code) == evidence
    assert [int(row["unit_id"]) for row in project.units()] == units

    monkeypatch.setattr(project.database, "register_apply_run", register)
    retry = project.create_apply_run(**args)
    assert retry != prior
    assert project.apply_run(retry)["classifier_fit_ids"] == [int(fit["classifier_fit_id"])]
    assert project.apply_proposals(prior) == proposals
