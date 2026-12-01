from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from geometric_coder import CountGeometry, GeCoPredictorRef, GeometricCoder, SVDGeometry


def _data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_id": list(range(8)),
            "text": [
                "excellent clear helpful",
                "excellent useful strong",
                "helpful clear useful",
                "bad confusing weak",
                "terrible unclear weak",
                "bad difficult confusing",
                "excellent clear",
                "bad weak",
            ],
        }
    )


def _project(tmp_path: Path, *, multi_geometry: bool = False) -> GeometricCoder:
    lexical = CountGeometry(lemmatize=False, weighting="tfidf")
    geometries = {"lexical": lexical}
    if multi_geometry:
        geometries["svd"] = SVDGeometry(lexical, n_components=2)
    return GeometricCoder.create(
        project_dir=tmp_path / "predictor.geco",
        data=_data(),
        keys=["row_id"],
        text="text",
        metadata=[],
        geometries=geometries,
    )


def _label_training_examples(project: GeometricCoder, code_id: int) -> None:
    observations = project.database.list_observations()
    for position in (0, 1, 2):
        project.annotate(int(observations[position]["observation_id"]), code_id, "positive")
    for position in (3, 4, 5):
        project.annotate(int(observations[position]["observation_id"]), code_id, "negative")


def _classifier_ref(project: GeometricCoder, classifier_spec_id: int) -> GeCoPredictorRef:
    return next(
        ref
        for ref in project.predictors()
        if ref.kind == "classifier" and int(ref.id) == int(classifier_spec_id)
    )


def _committee_ref(project: GeometricCoder, committee_id: int) -> GeCoPredictorRef:
    return next(
        ref
        for ref in project.predictors()
        if ref.kind == "committee" and int(ref.id) == int(committee_id)
    )


def test_predictor_discovery_unifies_classifiers_and_committees(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    classifier_id = int(project.classifier_specs(code_id=code_id)[0]["classifier_spec_id"])
    committee_id = project.create_classifier_committee(
        code_id=code_id,
        name="quality committee",
        classifier_spec_ids=[classifier_id],
        aggregation="mean",
    )

    refs = project.predictors(code_id)
    assert [(ref.kind, ref.id, ref.name) for ref in refs] == [
        ("classifier", classifier_id, project.database.get_classifier_spec(classifier_id)["name"]),
        ("committee", committee_id, "quality committee"),
    ]



def test_classifier_and_committee_names_share_one_project_wide_active_namespace(
    tmp_path: Path,
) -> None:
    project = _project(tmp_path)
    code_a = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_a)
    code_b = project.create_code("relevance")
    project.ensure_default_classifier_specs(code_id=code_b)
    classifier_a = project.classifier_specs(code_id=code_a)[0]
    classifier_b = project.classifier_specs(code_id=code_b)[0]
    classifier_a_id = int(classifier_a["classifier_spec_id"])
    classifier_b_id = int(classifier_b["classifier_spec_id"])

    with pytest.raises(
        ValueError, match=r"active predictor named .* already exists \(classifier\)"
    ):
        project.create_classifier_committee(
            code_id=code_b,
            name=str(classifier_a["name"]),
            classifier_spec_ids=[classifier_b_id],
            aggregation="mean",
        )

    committee_a = project.create_classifier_committee(
        code_id=code_a,
        name="shared predictor name",
        classifier_spec_ids=[classifier_a_id],
        aggregation="mean",
    )
    with pytest.raises(
        ValueError, match=r"active predictor named 'shared predictor name' already exists \(committee\)"
    ):
        project.rename_classifier_spec(classifier_b_id, name="shared predictor name")

    with pytest.raises(
        ValueError, match=r"active predictor named 'shared predictor name' already exists \(committee\)"
    ):
        project.create_classifier_spec(
            code_id=code_b,
            name="shared predictor name",
            geometry_id=int(classifier_b["geometry_id"]),
            algorithm="decision_tree",
        )

    with pytest.raises(
        ValueError, match=r"active predictor named .* already exists \(classifier\)"
    ):
        project.rename_classifier_committee(committee_a, name=str(classifier_a["name"]))

    with pytest.raises(
        ValueError, match=r"active predictor named 'shared predictor name' already exists \(committee\)"
    ):
        project.create_classifier_committee(
            code_id=code_b,
            name="shared predictor name",
            classifier_spec_ids=[classifier_b_id],
            aggregation="mean",
        )


def test_deleting_predictor_frees_name_for_other_predictor_kind(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    classifier = project.classifier_specs(code_id=code_id)[0]
    classifier_id = int(classifier["classifier_spec_id"])

    committee_id = project.create_classifier_committee(
        code_id=code_id,
        name="reusable predictor",
        classifier_spec_ids=[classifier_id],
        aggregation="mean",
    )
    project.delete_classifier_committee(committee_id)
    project.rename_classifier_spec(classifier_id, name="reusable predictor")
    assert project.database.get_classifier_spec(classifier_id)["name"] == "reusable predictor"


def test_predictor_discovery_rejects_legacy_active_name_collision(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    classifier = project.classifier_specs(code_id=code_id)[0]
    classifier_id = int(classifier["classifier_spec_id"])
    now = project.database.get_classifier_spec(classifier_id)["created_at"]

    # Simulate a pre-0.8.14 workspace whose code-local committee constraint allowed
    # an active committee to reuse an active classifier name. Normal APIs no longer
    # permit this state.
    with project.database.connect() as connection:
        connection.execute(
            """
            INSERT INTO classifier_committees(
                code_id, name, aggregation, status, created_at, updated_at
            ) VALUES (?, ?, 'mean', 'active', ?, ?)
            """,
            (code_id, str(classifier["name"]), now, now),
        )

    with pytest.raises(ValueError, match="Active predictor names must be unique project-wide"):
        project.predictors()

@pytest.mark.parametrize("algorithm", ["logistic_l2", "random_forest"])
def test_single_classifier_export_reproduces_retained_predictions(tmp_path: Path, algorithm: str) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    _label_training_examples(project, code_id)
    classifier = project.classifier_specs(code_id=code_id)[0]
    classifier_id = int(classifier["classifier_spec_id"])
    if algorithm == "random_forest":
        classifier_id = project.create_classifier_spec(
            code_id=code_id, name="forest", geometry_id=int(classifier["geometry_id"]),
            algorithm=algorithm, hyperparameters={"n_estimators": 17, "threshold": 0.7},
        )
    fit = project.train_classifier(code_id=code_id, classifier_spec_id=classifier_id)

    exported = project.export_predictor(_classifier_ref(project, classifier_id))
    assert exported.ref.kind == "classifier"
    assert exported.stale_at_export is False
    assert exported.output_fields == ("prediction", "probability")
    assert len(exported.sources) == 1
    assert len(exported.members) == 1
    assert exported.members[0].source_index == 0
    assert exported.members[0].positive_class == 1

    matrix = project.geometry_matrix(int(fit["geometry_id"]))
    actual = exported.predict_proba([matrix])
    expected_rows = project.database.classifier_predictions(
        int(fit["classifier_fit_id"]), atomic_only=True
    )
    expected = np.asarray([row["probability"] for row in expected_rows], dtype=float)
    np.testing.assert_allclose(actual, expected)
    json.dumps(exported.manifest())


def test_export_rejects_stale_by_default_and_allows_explicit_freeze(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    _label_training_examples(project, code_id)
    classifier_id = int(project.classifier_specs(code_id=code_id)[0]["classifier_spec_id"])
    project.train_classifier(code_id=code_id, classifier_spec_id=classifier_id)

    observations = project.database.list_observations()
    project.annotate(int(observations[6]["observation_id"]), code_id, "positive")
    ref = _classifier_ref(project, classifier_id)

    with pytest.raises(ValueError, match="stale retained fit"):
        project.export_predictor(ref)
    exported = project.export_predictor(ref, allow_stale=True)
    assert exported.stale_at_export is True
    assert exported.provenance["classifier_fit_id"] == exported.members[0].classifier_fit_id


@pytest.mark.parametrize("member_algorithm", ["decision_tree", "random_forest"])
def test_fixed_committee_deduplicates_shared_geometry_source(tmp_path: Path, member_algorithm: str) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    _label_training_examples(project, code_id)
    geometry_id = int(project.database.list_geometries(public_only=True)[0]["geometry_id"])
    first_id = int(project.classifier_specs(code_id=code_id)[0]["classifier_spec_id"])
    second_id = project.create_classifier_spec(
        code_id=code_id,
        name="quality tree",
        geometry_id=geometry_id,
        algorithm=member_algorithm,
    )
    project.train_classifiers(code_id=code_id, classifier_spec_ids=[first_id, second_id])
    committee_id = project.create_classifier_committee(
        code_id=code_id,
        name="shared geometry mean",
        classifier_spec_ids=[first_id, second_id],
        aggregation="mean",
    )

    exported = project.export_predictor(_committee_ref(project, committee_id))
    assert len(exported.sources) == 1
    assert [member.source_index for member in exported.members] == [0, 0]

    matrix = project.geometry_matrix(geometry_id)
    member_probabilities = [
        project.database.classifier_predictions(member.classifier_fit_id, atomic_only=True)
        for member in exported.members
    ]
    expected = np.mean(
        np.column_stack(
            [
                np.asarray([row["probability"] for row in rows], dtype=float)
                for rows in member_probabilities
            ]
        ),
        axis=1,
    )
    np.testing.assert_allclose(exported.predict_proba([matrix]), expected)


@pytest.mark.parametrize("member_algorithm", ["logistic_l2", "random_forest"])
def test_learned_committee_export_uses_separate_sparse_dense_sources_and_matches_geco(
    tmp_path: Path, member_algorithm: str,
) -> None:
    project = _project(tmp_path, multi_geometry=True)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    _label_training_examples(project, code_id)
    specs = {str(row["geometry_name"]): row for row in project.classifier_specs(code_id=code_id)}
    lexical_id = int(specs["lexical"]["classifier_spec_id"])
    svd_id = int(specs["svd"]["classifier_spec_id"])
    if member_algorithm == "random_forest":
        svd_id = project.create_classifier_spec(
            code_id=code_id, name="dense forest", geometry_id=int(specs["svd"]["geometry_id"]),
            algorithm=member_algorithm, hyperparameters={"n_estimators": 17},
        )
    project.train_classifiers(code_id=code_id, classifier_spec_ids=[lexical_id, svd_id])
    committee_id = project.create_classifier_committee(
        code_id=code_id,
        name="mixed learned",
        classifier_spec_ids=[lexical_id, svd_id],
        aggregation="logistic_stack",
    )
    committee_fit = project.train_classifier_committee(
        code_id=code_id, committee_id=committee_id
    )

    exported = project.export_predictor(_committee_ref(project, committee_id))
    assert exported.aggregation == "logistic_stack"
    # Legacy consumers use the export attribute directly, not the manifest fallback.
    assert exported.stacker_positive_class == exported.positive_class == 1
    assert exported.manifest()["stacker_positive_class"] == 1
    assert exported.stacker is not None
    assert exported.stacker_fit_id == int(committee_fit["committee_fit_id"])
    assert len(exported.sources) == 2
    assert [member.source_index for member in exported.members] == [0, 1]

    inputs = [project.geometry_matrix(source.geometry_id) for source in exported.sources]
    assert sparse.issparse(inputs[0])
    assert not sparse.issparse(inputs[1])
    actual = exported.predict_proba(inputs)
    expected_rows = project.database.classifier_committee_predictions(
        int(committee_fit["committee_fit_id"])
    )
    expected = np.asarray(
        [row["probability"] for row in expected_rows if row["unit_id"] is not None],
        dtype=float,
    )
    np.testing.assert_allclose(actual, expected)


def test_learned_committee_stale_export_never_substitutes_new_member_fit(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    _label_training_examples(project, code_id)
    geometry_id = int(project.database.list_geometries(public_only=True)[0]["geometry_id"])
    first_id = int(project.classifier_specs(code_id=code_id)[0]["classifier_spec_id"])
    second_id = project.create_classifier_spec(
        code_id=code_id,
        name="tree member",
        geometry_id=geometry_id,
        algorithm="decision_tree",
    )
    project.train_classifiers(code_id=code_id, classifier_spec_ids=[first_id, second_id])
    committee_id = project.create_classifier_committee(
        code_id=code_id,
        name="learned",
        classifier_spec_ids=[first_id, second_id],
        aggregation="logistic_stack",
    )
    project.train_classifier_committee(code_id=code_id, committee_id=committee_id)

    # New evidence followed by member retraining retires the exact estimator fit that
    # the old stacker consumed.  Export must fail rather than pairing that old stacker
    # with the newer member estimator and silently changing the prediction procedure.
    observations = project.database.list_observations()
    project.annotate(int(observations[6]["observation_id"]), code_id, "positive")
    project.train_classifier(code_id=code_id, classifier_spec_id=first_id)

    ref = _committee_ref(project, committee_id)
    with pytest.raises(ValueError, match="exact frozen predictor cannot be exported"):
        project.export_predictor(ref, allow_stale=True)


def test_export_validates_source_count_row_alignment_and_feature_width(tmp_path: Path) -> None:
    project = _project(tmp_path, multi_geometry=True)
    code_id = project.create_code("quality")
    project.ensure_default_classifier_specs(code_id=code_id)
    _label_training_examples(project, code_id)
    specs = project.classifier_specs(code_id=code_id)
    project.train_classifiers(
        code_id=code_id,
        classifier_spec_ids=[int(row["classifier_spec_id"]) for row in specs],
    )
    committee_id = project.create_classifier_committee(
        code_id=code_id,
        name="multi",
        classifier_spec_ids=[int(row["classifier_spec_id"]) for row in specs],
        aggregation="mean",
    )
    exported = project.export_predictor(_committee_ref(project, committee_id))
    inputs = [project.geometry_matrix(source.geometry_id) for source in exported.sources]

    with pytest.raises(ValueError, match="requires 2 source matrix"):
        exported.predict_proba(inputs[:1])
    with pytest.raises(ValueError, match="same number of rows"):
        exported.predict_proba([inputs[0][:-1], inputs[1]])

    wrong_width = np.zeros((inputs[1].shape[0], inputs[1].shape[1] + 1), dtype=float)
    with pytest.raises(ValueError, match="requires .* features"):
        exported.predict_proba([inputs[0], wrong_width])

def test_rbf_export_retains_calibrated_proba_and_native_margin(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code_id = project.create_code("quality")
    _label_training_examples(project, code_id)
    geometry_id = int(project.database.list_geometries(public_only=True)[0]["geometry_id"])
    spec_id = project.create_classifier_spec(
        code_id=code_id, name="rbf quality",
        geometry_id=geometry_id, algorithm="rbf_svm",
    )
    fit = project.train_classifier(code_id=code_id, classifier_spec_id=spec_id)
    exported = project.export_predictor(_classifier_ref(project, spec_id))
    assert exported.sources[0].n_features == project.geometry_matrix(geometry_id).shape[1]
    assert exported.output_fields == ("prediction", "probability")
    matrix = project.geometry_matrix(geometry_id)
    expected = np.asarray([
        row["probability"]
        for row in project.database.classifier_predictions(
            int(fit["classifier_fit_id"]), atomic_only=True
        )
    ], dtype=float)
    np.testing.assert_allclose(exported.predict_proba([matrix]), expected)
    margins = exported.members[0].estimator.decision_function(matrix)
    assert np.all(np.isfinite(margins))
    json.dumps(exported.manifest())


@pytest.mark.parametrize("geometry_name", ["lexical", "svd"])
def test_forest_prediction_extension_and_stale_identity(tmp_path, monkeypatch, geometry_name):
    import geometric_coder.project as module

    project = _project(tmp_path, multi_geometry=True)
    code = project.create_code("quality")
    other_code = project.create_code("other")
    geometry = next(int(row["geometry_id"]) for row in project.geometries(public_only=True)
                    if row["name"] == geometry_name)
    _label_training_examples(project, code)
    spec = project.create_classifier_spec(
        code_id=code, name="forest", geometry_id=geometry,
        algorithm="random_forest", hyperparameters={"n_estimators": 17, "threshold": 0.7},
    )
    fit = project.train_classifier(code_id=code, classifier_spec_id=spec)
    fit_id = int(fit["classifier_fit_id"])
    old = project.export_predictor(_classifier_ref(project, spec))
    original_rows = project.database.classifier_predictions(fit_id)
    matrix = project.geometry_matrix(geometry)
    old_probabilities = old.predict_proba([matrix])
    # A span labeled for another code changes coverage, not this fit's evidence.
    units = project.units()
    span, _ = project.annotate_span(
        [int(units[0]["unit_id"]), int(units[1]["unit_id"])], other_code, "positive"
    )
    project.materialize_derived_vectors(geometry, [span])
    assert project.database.missing_classifier_prediction_observation_ids(fit_id) == [span]
    calls = []
    score = module.score_classifier
    def record_score(**kwargs):
        calls.append(kwargs["matrix"].shape[0])
        return score(**kwargs)
    def reject_fit(**kwargs):
        pytest.fail("A current forest must not refit to extend predictions")
    with monkeypatch.context() as patch:
        patch.setattr(module, "score_classifier", record_score)
        patch.setattr(module, "fit_classifier", reject_fit)
        retained = project.train_classifier(code_id=code, classifier_spec_id=spec)
        assert retained["classifier_fit_id"] == fit_id
        assert calls == [1]
        assert project.train_classifier(code_id=code, classifier_spec_id=spec)["classifier_fit_id"] == fit_id
        assert calls == [1]
    assert project.database.classifier_predictions_complete(fit_id)
    extended = project.database.classifier_predictions(fit_id)
    assert extended[:-1] == original_rows
    assert extended[-1]["observation_id"] == span
    vector = project.observation_vector(span, geometry)
    probability = old.predict_proba([vector])[0]
    assert extended[-1]["probability"] == pytest.approx(probability)
    assert extended[-1]["predicted_label"] == ("positive" if probability >= 0.7 else "negative")
    assert extended[-1]["decision_score"] is None
    assert extended[-1]["uncertainty"] == pytest.approx(1 - 2 * abs(probability - 0.5))

    run = project.create_apply_run(code_id=code, source_kind="classifier", source_id=spec, threshold=0.7)
    proposals = project.database.list_apply_proposals(run)
    assert proposals
    for row in proposals:
        expected = next(item["probability"] for item in extended
                        if item["unit_id"] == row["unit_id"])
        assert row["probability"] == pytest.approx(expected)
        assert row["proposed_label"] == ("positive" if expected >= 0.7 else "negative")

    params = dict(project.database.get_classifier_spec(spec)["hyperparameters"])
    project.update_classifier_spec(spec, name="forest", hyperparameters={**params, "threshold": 0.2})
    reopened = GeometricCoder.open(project.project_dir)
    assert reopened.classifier_status(code_id=code, classifier_spec_ids=[spec])["classifiers"][0]["status"] == "stale"
    with pytest.raises(ValueError, match="stale retained fit"):
        reopened.export_predictor(_classifier_ref(reopened, spec))
    frozen = reopened.export_predictor(_classifier_ref(reopened, spec), allow_stale=True)
    assert frozen.threshold == 0.7
    assert frozen.provenance["classifier_fit_id"] == fit_id
    np.testing.assert_allclose(frozen.predict_proba([matrix]), old_probabilities)
    new_fit = reopened.train_classifier(code_id=code, classifier_spec_id=spec)
    assert int(new_fit["classifier_fit_id"]) != fit_id
    assert reopened.export_predictor(_classifier_ref(reopened, spec)).threshold == 0.2
    assert reopened.database.list_apply_proposals(run) == proposals
    # An additional human judgment independently invalidates the new fit.
    reopened.annotate(int(units[6]["observation_id"]), code, "positive")
    assert reopened.classifier_status(code_id=code, classifier_spec_ids=[spec])["classifiers"][0]["status"] == "stale"


def test_forest_numeric_type_transitions_preserve_fit_identity(tmp_path, monkeypatch):
    import geometric_coder.project as module
    from geometric_coder.configuration import configurations_equal

    project = _project(tmp_path)
    code = project.create_code("quality")
    _label_training_examples(project, code)
    geometry = int(project.geometries(public_only=True)[0]["geometry_id"])
    spec = project.create_classifier_spec(
        code_id=code, name="forest", geometry_id=geometry,
        algorithm="random_forest", hyperparameters={"n_estimators": 17, "max_features": 1},
    )
    committee = project.create_classifier_committee(
        code_id=code, name="forest mean", classifier_spec_ids=[spec], aggregation="mean",
    )
    session = project.create_session("Numeric identity")
    fit = project.train_classifier(code_id=code, classifier_spec_id=spec)

    def recommendation(committee_source=False):
        return project.focus_recommendation(
            code_id=code, session_id=session, strategy="likely_positive",
            active_classifier_spec_id=spec, committee_id=committee if committee_source else None,
            recommendation_source="committee" if committee_source else "classifier",
        )

    def assert_current():
        assert project.classifier_status(code_id=code, classifier_spec_ids=[spec])["classifiers"][0]["status"] == "current"
        status = project.classifier_committee_status(code_id=code, committee_id=committee)
        assert status["status"] == "current"
        assert status["member_counts"]["current"] == 1
        assert recommendation()["stale_classifiers"] == []
        assert recommendation(True)["stale_classifiers"] == []

    assert_current()  # Populate recommendation freshness cache before changing the spec.
    for next_value in (1.0, 1):
        old_fit_id = int(fit["classifier_fit_id"])
        old = project.export_predictor(_classifier_ref(project, spec))
        member = old.members[0]
        previous = member.hyperparameters["max_features"]
        assert type(previous) is not type(next_value)
        assert type(member.estimator.max_features) is type(previous)
        matrix = project.geometry_matrix(geometry)
        scores = old.predict_proba([matrix])
        params = dict(project.database.get_classifier_spec(spec)["hyperparameters"])
        project.update_classifier_spec(spec, name="forest", hyperparameters={**params, "max_features": next_value})
        # Same live instance and unchanged evidence revision must invalidate the cached freshness.
        assert recommendation()["stale_classifiers"] == ["forest"]
        assert recommendation(True)["stale_classifiers"] == ["forest"]
        project = GeometricCoder.open(project.project_dir)
        assert type(project.database.get_classifier_spec(spec)["hyperparameters"]["max_features"]) is type(next_value)
        assert project.classifier_status(code_id=code, classifier_spec_ids=[spec])["classifiers"][0]["status"] == "stale"
        status = project.classifier_committee_status(code_id=code, committee_id=committee)
        assert status["status"] == "stale"
        assert status["member_counts"]["stale"] == 1
        assert recommendation()["stale_classifiers"] == ["forest"]
        assert recommendation(True)["stale_classifiers"] == ["forest"]
        for ref in (_classifier_ref(project, spec), _committee_ref(project, committee)):
            with pytest.raises(ValueError, match="stale"):
                project.export_predictor(ref)
            retained = project.export_predictor(ref, allow_stale=True)
            assert retained.stale_at_export
            assert retained.members[0].classifier_fit_id == old_fit_id
            assert configurations_equal(retained.members[0].hyperparameters, member.hyperparameters)
            assert type(retained.members[0].estimator.max_features) is type(previous)
            np.testing.assert_allclose(retained.predict_proba([matrix]), scores)
        fit = project.train_classifier(code_id=code, classifier_spec_id=spec)
        assert int(fit["classifier_fit_id"]) != old_fit_id
        project = GeometricCoder.open(project.project_dir)
        new = project.export_predictor(_classifier_ref(project, spec))
        assert type(new.members[0].estimator.max_features) is type(next_value)
        assert type(new.members[0].hyperparameters["max_features"]) is type(next_value)
        # Each tree actually receives one feature or the full feature width.
        expected_width = 1 if type(next_value) is int else matrix.shape[1]
        assert all(tree.max_features_ == expected_width for tree in new.members[0].estimator.estimators_)
        assert_current()

    reordered = dict(reversed(list(project.database.get_classifier_spec(spec)["hyperparameters"].items())))
    project.update_classifier_spec(spec, name="forest", hyperparameters=reordered)
    def reject_fit(**kwargs):
        pytest.fail("Identical normalized configuration must reuse the current fit")
    monkeypatch.setattr(module, "fit_classifier", reject_fit)
    assert project.train_classifier(code_id=code, classifier_spec_id=spec)["classifier_fit_id"] == fit["classifier_fit_id"]
    assert_current()


def test_forest_cv_type_only_selection_persists(tmp_path, monkeypatch):
    import geometric_coder.project as module
    project = _project(tmp_path)
    code = project.create_code("quality")
    _label_training_examples(project, code)
    geometry = int(project.geometries(public_only=True)[0]["geometry_id"])
    spec = project.create_classifier_spec(
        code_id=code, name="forest", geometry_id=geometry,
        algorithm="random_forest", hyperparameters={"n_estimators": 7, "max_features": 1},
    )
    original = project.train_classifier(code_id=code, classifier_spec_id=spec)
    # Exercise the actual CV evaluation/selection path with a single forced
    # candidate; the production candidate plan is not changed by this test.
    def candidate(algorithm, base, **kwargs):
        return [{**base, "max_features": 1.0}]
    monkeypatch.setattr(module, "tuning_candidates", candidate)
    fit = project.train_classifier(code_id=code, classifier_spec_id=spec,
                                   tune=True, retune_current=True, folds=2)
    assert fit["training_selection"]["tuned"]
    assert fit["classifier_fit_id"] != original["classifier_fit_id"]
    project = GeometricCoder.open(project.project_dir)
    params = project.database.get_classifier_spec(spec)["hyperparameters"]
    assert type(params["max_features"]) is float
    assert type(fit["hyperparameters"]["max_features"]) is float
    assert project.classifier_status(code_id=code, classifier_spec_ids=[spec])["classifiers"][0]["status"] == "current"
    assert type(project.export_predictor(_classifier_ref(project, spec)).members[0].estimator.max_features) is float
    assert project.train_classifier(code_id=code, classifier_spec_id=spec)["classifier_fit_id"] == fit["classifier_fit_id"]
