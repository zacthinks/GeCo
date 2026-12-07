"""Regression witnesses for committee acquisition, freshness and probability eligibility."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import geometric_coder.project as project_module
from test_committee_lazy_readiness import _trained_committee


LEARNED = ("decision_tree_stack", "logistic_stack")


def _train(project, code, committee, **kwargs):
    return project.train_classifier_committee(
        code_id=code, committee_id=committee, **kwargs
    )


def _latest(project, code, committee):
    return project.database.latest_classifier_committee_fit(
        code_id=code, committee_id=committee
    )


def _recommend(project, code, committee, strategy, *, source="committee"):
    return project.focus_recommendation(
        code_id=code, session_id=project.create_session("committee regression"),
        strategy=strategy, recommendation_source=source, committee_id=committee,
        auto_retrain=False,
    )


def _forbid_training(*args, **kwargs):
    raise AssertionError("Frozen recommendation/cache extension must not train.")


def _assert_acquisition(project, result, member_fits, eligible_units):
    fit_ids = {
        fit["classifier_name"]: int(fit["classifier_fit_id"]) for fit in member_fits
    }
    maps = project.database.classifier_atomic_score_vectors(list(fit_ids.values()))
    unit = result["unit_id"]
    assert unit in eligible_units
    assert result["classifier_fit_ids"] == fit_ids
    assert result["probabilities"] == pytest.approx({
        name: maps[fit_id][unit] for name, fit_id in fit_ids.items()
    })
    expected = {
        uid: np.ptp([maps[fit_id][uid] for fit_id in fit_ids.values()])
        for uid in eligible_units
    }
    assert result["score"] == pytest.approx(expected[unit])
    assert result["score"] == pytest.approx(max(expected.values()))


@pytest.mark.parametrize("aggregation", LEARNED)
@pytest.mark.parametrize("strategy", ["classifier_disagreement", "geometry_disagreement"])
def test_disagreement_provenance_across_member_refit_and_method_change(
    tmp_path, monkeypatch, aggregation, strategy,
):
    project, code, specs, members, committee, observations = _trained_committee(
        tmp_path, aggregation
    )
    frozen = _train(project, code, committee)
    fit_id = frozen["committee_fit_id"]
    original_ids = frozen["member_fit_ids"]

    def eligible():
        judged = {row["unit_id"] for row in project.database.current_annotations(code)}
        return {int(row["unit_id"]) for row in project.units()} - judged

    def check_aggregate(result, *, stale, probability_expected):
        assert result["stale_committee"] is stale
        assert result["committee_fit_id"] == fit_id
        assert result["committee_aggregation"] == aggregation
        assert result["committee_member_fit_ids"] == original_ids
        if probability_expected:
            assert result["committee_probability"] == pytest.approx(
                project.database.classifier_committee_probability_for_unit(
                    fit_id, result["unit_id"]
                )
            )
        else:
            assert result["committee_probability"] is None

    with monkeypatch.context() as guard:
        guard.setattr(project, "train_classifier_committee", _forbid_training)
        guard.setattr(project, "train_classifier", _forbid_training)
        guard.setattr(project, "train_classifiers", _forbid_training)
        # Learned disagreement is the nonindexed acquisition path. Indexed
        # likely-positive selection instead uses the fitted aggregate itself.
        current = _recommend(project, code, committee, strategy)
        _assert_acquisition(project, current, members, eligible())
        assert not current["stale_classifiers"]
        check_aggregate(current, stale=False, probability_expected=True)
        indexed = _recommend(project, code, committee, "likely_positive")
        check_aggregate(indexed, stale=False, probability_expected=True)
        assert indexed["score"] == pytest.approx(indexed["committee_probability"])

        project.annotate(int(observations[2]["observation_id"]), code, "positive")
        stale = _recommend(project, code, committee, strategy)
        _assert_acquisition(project, stale, members, eligible())
        assert set(stale["stale_classifiers"]) == {
            fit["classifier_name"] for fit in members
        }
        check_aggregate(stale, stale=True, probability_expected=True)

    refreshed = [
        project.train_classifier(code_id=code, classifier_spec_id=spec)
        for spec in specs
    ]
    assert not set(original_ids).intersection(
        fit["classifier_fit_id"] for fit in refreshed
    )
    other = next(method for method in LEARNED if method != aggregation)
    with monkeypatch.context() as guard:
        guard.setattr(project, "train_classifier_committee", _forbid_training)
        guard.setattr(project, "train_classifier", _forbid_training)
        guard.setattr(project, "train_classifiers", _forbid_training)
        disagreement = _recommend(project, code, committee, strategy)
        _assert_acquisition(project, disagreement, refreshed, eligible())
        assert disagreement["stale_classifiers"] == []
        check_aggregate(disagreement, stale=True, probability_expected=False)

        project.update_classifier_committee(
            committee, name="changed method", classifier_spec_ids=specs,
            aggregation=other,
        )
        changed = _recommend(project, code, committee, strategy)
        _assert_acquisition(project, changed, refreshed, eligible())
        check_aggregate(changed, stale=True, probability_expected=False)
        # Aggregate-based acquisition still reads the original frozen scores
        # and must not attach the newly fitted member probabilities.
        indexed = _recommend(project, code, committee, "likely_positive")
        check_aggregate(indexed, stale=True, probability_expected=True)
        assert indexed["classifier_fit_ids"] == {}
        assert indexed["probabilities"] == {}
        assert indexed["score"] == pytest.approx(indexed["committee_probability"])
        draft = project.apply_run(project.create_apply_run(
            code_id=code, source_kind="committee", source_id=committee,
        ))
        assert draft["aggregation"] == aggregation
        assert draft["committee_fit_id"] == fit_id
        assert sorted(draft["classifier_fit_ids"]) == sorted(original_ids)
        assert _latest(project, code, committee)["committee_fit_id"] == fit_id


@pytest.mark.parametrize("aggregation", LEARNED)
def test_disagreement_same_members_changed_aggregation_is_stale(tmp_path, monkeypatch, aggregation):
    project, code, specs, members, committee, _ = _trained_committee(tmp_path, aggregation)
    frozen = _train(project, code, committee)
    other = next(method for method in LEARNED if method != aggregation)
    project.update_classifier_committee(
        committee, name="new method", classifier_spec_ids=specs, aggregation=other,
    )
    monkeypatch.setattr(project, "train_classifier_committee", _forbid_training)
    result = _recommend(project, code, committee, "classifier_disagreement")
    assert result["stale_committee"] is True
    assert result["stale_classifiers"] == []
    assert result["committee_aggregation"] == aggregation
    assert result["committee_fit_id"] == frozen["committee_fit_id"]
    assert result["committee_member_fit_ids"] == frozen["member_fit_ids"]
    assert list(result["classifier_fit_ids"].values()) == frozen["member_fit_ids"]
    assert result["committee_probability"] == pytest.approx(
        project.database.classifier_committee_probability_for_unit(
            frozen["committee_fit_id"], result["unit_id"]
        )
    )


@pytest.mark.parametrize("aggregation", LEARNED)
@pytest.mark.parametrize("change", ["evidence", "configuration"])
def test_explicit_committee_training_refreshes_scientifically_stale_members(
    tmp_path, monkeypatch, aggregation, change,
):
    project, code, specs, members, committee, observations = _trained_committee(
        tmp_path, aggregation
    )
    frozen = _train(project, code, committee)
    fit_id = frozen["committee_fit_id"]
    before = project.database.classifier_committee_predictions(fit_id)
    if change == "evidence":
        project.annotate(int(observations[2]["observation_id"]), code, "positive")
    else:
        spec = project.database.get_classifier_spec(specs[0])
        project.update_classifier_spec(
            specs[0], name=spec["name"],
            hyperparameters={**spec["hyperparameters"], "regularization": 2.0},
        )

    with monkeypatch.context() as guard:
        guard.setattr(project_module, "out_of_fold_probabilities", _forbid_training)
        guard.setattr(project_module, "fit_classifier", _forbid_training)
        guard.setattr(project, "train_classifier", _forbid_training)

        assert _latest(project, code, committee)["committee_fit_id"] == fit_id
        assert project.database.classifier_committee_predictions(fit_id) == before
        assert project.train_committee_after_evidence_change(
            code_id=code, committee_id=committee
        )["status"] == "awaiting_evidence"

    fit = _train(project, code, committee)
    assert fit["committee_fit_id"] != fit_id
    assert fit["member_fit_ids"] == [
        project.database.latest_classifier_fit(code_id=code, classifier_spec_id=spec)["classifier_fit_id"]
        for spec in specs
    ]
    if change == "configuration":
        assert fit["member_fit_ids"][1] == members[1]["classifier_fit_id"]
    assert project.classifier_committee_status(
        code_id=code, committee_id=committee
    )["status"] == "current"


@pytest.mark.parametrize("aggregation", LEARNED)
def test_cache_only_extension_keeps_member_and_committee_fit_identity(
    tmp_path, monkeypatch, aggregation,
):
    project, code, specs, members, committee, _ = _trained_committee(tmp_path, aggregation)
    frozen = _train(project, code, committee)
    fit_id = frozen["committee_fit_id"]
    before = project.database.classifier_committee_predictions(fit_id)
    project.ingest(pd.DataFrame({
        "row_id": [12, 13], "text": ["excellent helpful", "bad weak"],
    }))
    assert project.classifier_committee_status(
        code_id=code, committee_id=committee
    )["status"] == "stale"
    monkeypatch.setattr(project_module, "out_of_fold_probabilities", _forbid_training)
    monkeypatch.setattr(project_module, "fit_classifier", _forbid_training)
    monkeypatch.setattr(project, "train_classifier", _forbid_training)
    reused = _train(project, code, committee)
    assert reused["committee_fit_id"] == fit_id
    assert reused["member_fit_ids"] == frozen["member_fit_ids"]
    assert [
        project.database.latest_classifier_fit(code_id=code, classifier_spec_id=spec)[
            "classifier_fit_id"
        ] for spec in specs
    ] == frozen["member_fit_ids"]
    after = project.database.classifier_committee_predictions(fit_id)
    assert len(after) == len(before) + 2
    assert after[:len(before)] == before
    maps = project.database.classifier_score_maps(frozen["member_fit_ids"])
    matrix = np.column_stack([
        [maps[member_id][row["observation_id"]] for row in after]
        for member_id in frozen["member_fit_ids"]
    ])
    estimator = project.artifacts.load_model(project.project_dir, frozen["artifact_path"])
    np.testing.assert_allclose(
        [row["probability"] for row in after],
        estimator.predict_proba(matrix)[:, list(estimator.classes_).index(1)],
    )
    assert project.classifier_committee_status(
        code_id=code, committee_id=committee
    )["status"] == "current"


@pytest.mark.parametrize("aggregation", ["mean", *LEARNED])
def test_probability_committee_rejects_margin_member_even_with_bounded_scores(
    tmp_path, monkeypatch, aggregation,
):
    project, code, _, _, _, _ = _trained_committee(tmp_path, "mean")
    geometry = int(project.geometries(public_only=True)[0]["geometry_id"])
    forest = project.create_classifier_spec(
        code_id=code, name="forest", geometry_id=geometry,
        algorithm="random_forest", hyperparameters={"n_estimators": 7},
    )
    margin = project.create_classifier_spec(
        code_id=code, name="margin only", geometry_id=geometry,
        algorithm="linear_svm", hyperparameters={"probability": False},
    )
    fits = project.train_classifiers(code_id=code, classifier_spec_ids=[forest, margin])
    forest_fit = fits[forest]
    margin_fit = fits[margin]
    assert forest_fit["score_kind"] == "probability"
    assert margin_fit["score_kind"] == "decision_score"
    margin_id = margin_fit["classifier_fit_id"]
    rows = project.database.classifier_predictions(margin_id, atomic_only=True)
    assert all(row["probability"] is None for row in rows)
    # A real margin model's scores need not be outside [0,1]. Force a fully
    # bounded persisted vector so range validation alone cannot catch the error.
    with project.database.connect() as connection:
        connection.execute(
            "UPDATE classifier_predictions SET decision_score = 0.25 "
            "WHERE classifier_fit_id = ?", (margin_id,),
        )
    scores = project.database.classifier_atomic_score_vectors([margin_id])[margin_id]
    assert len(scores) == len(rows)
    assert set(scores.values()) == {0.25}
    committee = project.create_classifier_committee(
        code_id=code, name="invalid probability committee",
        classifier_spec_ids=[forest, margin], aggregation=aggregation,
    )
    status = project.classifier_committee_status(code_id=code, committee_id=committee)
    assert status["status"] == "not_trained"
    assert status["nonprobability_members"] == ["margin only"]
    error = "probability-output"
    if aggregation == "mean":
        with pytest.raises(ValueError, match=error):
            project.prepare_selected_committee(code_id=code, committee_id=committee)
        assert project.database.prepared_committee_ranking(committee) is None
        # Indexed fixed recommendation and nonindexed disagreement resolution
        # must both refuse bounded margins, not merely reject their numeric range.
        for strategy in ("likely_positive", "classifier_disagreement"):
            with pytest.raises(ValueError, match=error):
                _recommend(project, code, committee, strategy)
        with pytest.raises(ValueError, match=error):
            _recommend(project, code, committee, "classifier_disagreement", source="classifier")
        with pytest.raises(ValueError, match=error):
            project.create_apply_run(code_id=code, source_kind="committee", source_id=committee)
        ref = next(ref for ref in project.predictors(code)
                   if ref.kind == "committee" and ref.id == committee)
        with pytest.raises(ValueError, match=error):
            project.export_predictor(ref)
    else:
        monkeypatch.setattr(project_module, "out_of_fold_probabilities", _forbid_training)
        with pytest.raises(ValueError, match=error):
            _train(project, code, committee)
        assert _latest(project, code, committee) is None
        with pytest.raises(ValueError, match=error):
            _recommend(project, code, committee, "classifier_disagreement")

    # Standalone margin classifiers retain legitimate decision-score and label
    # semantics; committee validation does not alter generic score retrieval.
    ref = next(ref for ref in project.predictors(code)
               if ref.kind == "classifier" and ref.id == margin)
    exported = project.export_predictor(ref)
    matrix = project.geometry_matrix(geometry)
    output = exported.predict_batch([matrix])
    assert output.probability is None
    np.testing.assert_array_equal(
        output.prediction, exported.members[0].estimator.predict(matrix)
    )
    with pytest.raises(ValueError, match="does not define probability"):
        exported.predict_proba([matrix])
    assert project.database.classifier_atomic_score_vectors([margin_id])[margin_id] == scores
    before = project.apply_runs(code_id=code)
    with pytest.raises(ValueError, match="probability-output"):
        project.create_apply_run(code_id=code, source_kind="classifier", source_id=margin)
    assert project.apply_runs(code_id=code) == before


@pytest.mark.parametrize("aggregation", ["mean", *LEARNED])
def test_committee_readiness_callbacks_explain_and_include_incompatible_members(
    tmp_path, aggregation,
):
    import inspect

    from dash import no_update
    from geometric_coder.ui.app import create_app

    project, code, specs, _, committee, _ = _trained_committee(tmp_path, aggregation)
    geometry = int(project.geometries(public_only=True)[0]["geometry_id"])
    margin = project.create_classifier_spec(
        code_id=code, name="margin only", geometry_id=geometry,
        algorithm="linear_svm", hyperparameters={"probability": False},
    )
    project.train_classifier(code_id=code, classifier_spec_id=margin)
    untrained = project.create_classifier_spec(
        code_id=code, name="untrained member", geometry_id=geometry,
    )
    missing_fixed = project.create_classifier_committee(
        code_id=code, name="missing fixed", classifier_spec_ids=[untrained], aggregation="mean",
    )
    valid_fixed = project.create_classifier_committee(
        code_id=code, name="valid fixed", classifier_spec_ids=specs, aggregation="mean",
    )
    app = create_app(project)

    def callback(name, output):
        matches = [
            inspect.unwrap(entry["callback"])
            for key, entry in app.callback_map.items()
            if "callback" in entry and output in key
            and inspect.unwrap(entry["callback"]).__name__ == name
        ]
        assert len(matches) == 1
        return matches[0]

    status = callback("update_focus_committee_status", "focus-committee-status.children")
    sources = callback("refresh_apply_sources", "apply-source-dropdown.options")
    value = f"committee:{committee}"
    fixed_value = f"committee:{valid_fixed}"

    def focus():
        return status(code, committee, 0, 0, 0, 0, 0, 0, "focus")

    def apply(selected=value):
        options, selected = sources(code, 0, 0, 0, 0, 0, "apply", selected)
        return {option["value"]: option["label"] for option in options}, selected

    assert status(code, committee, 0, 0, 0, 0, 0, 0, "apply") == (
        no_update, no_update, no_update,
    )
    assert sources(code, 0, 0, 0, 0, 0, "focus", value) == (no_update, no_update)

    if aggregation in LEARNED:
        frozen = _train(project, code, committee)
    else:
        frozen = None
    detail, badge, css = focus()
    assert badge == "Current"
    assert "status-current" in css
    assert "without probability output" not in detail
    options, selected = apply()
    assert value in options and selected == value
    assert fixed_value in options
    assert "current" in options[fixed_value]
    assert "not trained" in options[f"classifier:{untrained}"]
    assert "untrained member" in options[f"committee:{missing_fixed}"]
    assert apply(f"committee:{missing_fixed}")[1] == f"committee:{missing_fixed}"
    before = project.apply_runs(code_id=code)
    with pytest.raises(ValueError, match="untrained member"):
        project.create_apply_run(code_id=code, source_kind="committee", source_id=missing_fixed)
    assert project.apply_runs(code_id=code) == before

    # A committee whose current members include a margin-only fit cannot
    # train a probability aggregation or rank member disagreement.
    project.update_classifier_committee(
        committee, name="changed members", classifier_spec_ids=[*specs, margin],
        aggregation=aggregation,
    )
    detail, badge, css = focus()
    assert "margin only" in detail
    assert "without probability output" in detail
    assert "Train probability-enabled classifiers or use compatible members" in detail
    options, selected = apply()
    assert fixed_value in options
    assert f"classifier:{margin}" in options  # Standalone selector unchanged.
    if frozen is None:
        assert badge == "Not trained"
        assert "status-not-trained" in css
        assert "unavailable" in options[value]
        assert selected == value
    else:
        # A compatible frozen learned fit must remain selectable even
        # though the newly configured membership cannot train or disagree.
        assert badge == "Stale"
        assert "status-stale" in css
        assert "retained learned fit remains selectable" in detail
        assert "training and disagreement require probability-output members" in detail
        assert value in options and "stale" in options[value]
        assert selected == value
        draft = project.apply_run(project.create_apply_run(
            code_id=code, source_kind="committee", source_id=committee,
        ))
        assert draft["committee_fit_id"] == frozen["committee_fit_id"]
        assert sorted(draft["classifier_fit_ids"]) == sorted(frozen["member_fit_ids"])

    # A newly created learned committee with invalid members has no
    # usable retained fit, unlike the stale committee above.
    invalid = project.create_classifier_committee(
        code_id=code, name="unfitted incompatible", classifier_spec_ids=[margin],
        aggregation=aggregation,
    )
    invalid_value = f"committee:{invalid}"
    detail, badge, css = status(code, invalid, 0, 0, 0, 0, 0, 0, "focus")
    assert badge == "Not trained" and "margin only" in detail
    options, selected = apply(invalid_value)
    assert "not trained" in options[invalid_value]
    assert selected == invalid_value

@pytest.mark.parametrize("aggregation", LEARNED)
def test_automatic_training_reports_incompatible_members_not_evidence_scarcity(
    tmp_path, aggregation,
):
    import inspect

    from geometric_coder.ui.app import create_app

    project, code, specs, _, committee, observations = _trained_committee(
        tmp_path, aggregation
    )
    geometry = int(project.geometries(public_only=True)[0]["geometry_id"])
    margin = project.create_classifier_spec(
        code_id=code, name="margin only", geometry_id=geometry,
        algorithm="linear_svm", hyperparameters={"probability": False},
    )
    project.train_classifier(code_id=code, classifier_spec_id=margin)
    project.update_classifier_committee(
        committee, name="incompatible learned committee",
        classifier_spec_ids=[*specs, margin], aggregation=aggregation,
    )
    # The fixture already has two examples of each class and current members.
    assert project.train_committee_after_evidence_change(
        code_id=code, committee_id=committee
    ) == {
        "status": "incompatible_members",
        "nonprobability_members": ["margin only"],
    }
    app = create_app(project)
    callbacks = [
        inspect.unwrap(entry["callback"])
        for key, entry in app.callback_map.items()
        if "callback" in entry and "focus-auto-training-status.children" in key
        and inspect.unwrap(entry["callback"]).__name__ == "train_after_develop_judgment"
    ]
    assert len(callbacks) == 1
    callback = callbacks[0]
    inbox = inspect.getclosurevars(callback).nonlocals["training_inbox"]

    # A new saved judgment triggers real member training; incompatibility
    # must not hide successful member training or suppress the model refresh.
    project.annotate(int(observations[2]["observation_id"]), code, "positive")
    nonce = inbox.enqueue({
        "code_id": code, "classifier_spec_ids": [*specs, margin],
        "committee_id": committee, "tune": False, "origin": "develop",
    })
    message, refresh, *_ = callback(nonce, 10)
    assert "trained 3 selected classifier(s)" in message
    assert "margin only" in message
    assert "without probability output" in message
    assert "Train probability-enabled classifiers or use compatible members" in message
    assert "awaits sufficient shared evidence" not in message
    assert refresh == 11
    assert _latest(project, code, committee) is None


@pytest.mark.parametrize("aggregation", ["mean", *LEARNED])
def test_selected_committee_trains_mixed_members_and_reuses_current(tmp_path, monkeypatch, aggregation):
    project, code, specs, members, committee, _ = _trained_committee(tmp_path, aggregation)
    geometry = int(project.geometries(public_only=True)[0]["geometry_id"])
    new = project.create_classifier_spec(
        code_id=code, name="new forest", geometry_id=geometry,
        algorithm="random_forest", hyperparameters={"n_estimators": 7},
    )
    unrelated = project.create_classifier_spec(code_id=code, name="unrelated", geometry_id=geometry)
    spec = project.database.get_classifier_spec(specs[0])
    project.update_classifier_spec(
        specs[0], name=spec["name"],
        hyperparameters={**spec["hyperparameters"], "regularization": 2.0},
    )
    project.update_classifier_committee(
        committee, name="mixed", classifier_spec_ids=[*specs, new], aggregation=aggregation,
    )
    stages = []
    fit = _train(project, code, committee, progress=stages.append)
    assert fit["member_fit_ids"][0] != members[0]["classifier_fit_id"]
    assert fit["member_fit_ids"][1] == members[1]["classifier_fit_id"]
    assert fit["member_fit_ids"][2] == project.database.latest_classifier_fit(
        code_id=code, classifier_spec_id=new
    )["classifier_fit_id"]
    assert project.database.latest_classifier_fit(code_id=code, classifier_spec_id=unrelated) is None
    assert any("Member 1 of 2" in stage for stage in stages)
    assert project.classifier_committee_status(code_id=code, committee_id=committee)["status"] == "current"
    if aggregation == "mean":
        assert fit["committee_fit_id"] is None
        assert _latest(project, code, committee) is None
    else:
        assert fit["committee_fit_id"] is not None
    monkeypatch.setattr(project, "train_classifier", _forbid_training)
    monkeypatch.setattr(project_module, "out_of_fold_probabilities", _forbid_training)
    assert _train(project, code, committee)["member_fit_ids"] == fit["member_fit_ids"]
