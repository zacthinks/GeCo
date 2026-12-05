"""Migration acceptance using the original schema-21 parent table definitions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3
import threading

import pandas as pd
import pytest

from geometric_coder import CountGeometry, GeometricCoder
from geometric_coder.storage import database as db

# DDL copied from schema 21, not derived from the migration being tested.
_V21_DDL = """CREATE TABLE classifier_committees (
    committee_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    aggregation TEXT NOT NULL CHECK (aggregation IN ('mean', 'median', 'minimum', 'maximum', 'harmonic_mean', 'geometric_mean', 'logistic_stack')),
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(code_id, name)
);

CREATE TABLE classifier_committee_fits (
    committee_fit_id INTEGER PRIMARY KEY,
    committee_id INTEGER NOT NULL REFERENCES classifier_committees(committee_id),
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    aggregation TEXT NOT NULL CHECK (aggregation IN ('logistic_stack')),
    member_fit_ids_json TEXT NOT NULL,
    training_snapshot_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE apply_runs (
    apply_run_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    aggregation TEXT NOT NULL CHECK (aggregation IN ('mean', 'median', 'minimum', 'maximum', 'harmonic_mean', 'geometric_mean', 'logistic_stack')),
    source_kind TEXT NOT NULL CHECK (source_kind IN ('classifier', 'committee')),
    source_id INTEGER NOT NULL,
    committee_fit_id INTEGER REFERENCES classifier_committee_fits(committee_fit_id),
    threshold REAL NOT NULL CHECK (threshold >= 0.0 AND threshold <= 1.0),
    eligibility TEXT NOT NULL CHECK (eligibility IN ('unreviewed')),
    status TEXT NOT NULL CHECK (status IN ('draft', 'committed', 'discarded')),
    created_at TEXT NOT NULL,
    committed_at TEXT,
    discarded_at TEXT
);"""
_PARENTS = ("classifier_committees", "classifier_committee_fits", "apply_runs")
_DEPENDENTS = (
    "classifier_committee_members", "classifier_committee_predictions",
    "classifier_committee_atomic_prediction_coverage", "prepared_committee_rankings",
    "prepared_committee_scores", "apply_run_fits", "apply_commit_operations",
    "apply_proposals", "annotation_event_retractions", "annotation_events",
    "classifier_fits", "classifier_predictions",
)


def _rows(con, table, columns="*"):
    return sorted(con.execute(f"SELECT {columns} FROM {table}").fetchall(), key=repr)


def _schema(con):
    result = {}
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        result[name] = (
            con.execute(f"PRAGMA table_info({name})").fetchall(),
            con.execute(f"PRAGMA foreign_key_list({name})").fetchall(),
            sorted(
                (unique, origin, partial, con.execute(f"PRAGMA index_xinfo('{idx}')").fetchall())
                for _, idx, unique, origin, partial in con.execute(f"PRAGMA index_list({name})")
            ),
        )
    return result


def _downgrade_fixture(path):
    # Only these three tables differ between v21 and v22. Reconstruct the
    # original v21 schema around real research data, preserving dependent rows.
    with sqlite3.connect(path) as con:
        con.execute("PRAGMA foreign_keys=OFF")
        con.execute("BEGIN IMMEDIATE")
        for table, ddl in zip(_PARENTS, _V21_DDL.strip().split(";")[:3], strict=True):
            columns = ", ".join(
                row[1] for row in con.execute(f"PRAGMA table_info({table})")
                if row[1] != "aggregation_hyperparameters_json"
            )
            con.execute(ddl.strip().replace(f"CREATE TABLE {table} (", f"CREATE TABLE {table}_old (", 1))
            con.execute(f"INSERT INTO {table}_old ({columns}) SELECT {columns} FROM {table}")
            con.execute(f"DROP TABLE {table}")
            con.execute(f"ALTER TABLE {table}_old RENAME TO {table}")
        con.execute("CREATE INDEX classifier_committee_fits_committee_code_idx "
                    "ON classifier_committee_fits(committee_id, code_id, committee_fit_id)")
        con.execute("UPDATE project SET schema_version=21")
        assert not con.execute("PRAGMA foreign_key_check").fetchall()


@pytest.fixture
def populated(tmp_path):
    project = GeometricCoder.create(
        project_dir=tmp_path / "migration.geco",
        data=pd.DataFrame({"id": range(8), "text": [
            "bright clear", "bright good", "helpful clear", "bad weak",
            "bad unclear", "poor weak", "bright helpful", "poor unclear",
        ]}), keys=["id"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False)},
    )
    code = project.create_code("quality")
    geometry = project.geometries(public_only=True)[0]["geometry_id"]
    specs = [project.create_classifier_spec(code_id=code, name=name, geometry_id=geometry)
             for name in ("member a", "member b")]
    obs = project.database.list_observations()
    for i in (0, 1, 3, 4):
        project.annotate(obs[i]["observation_id"], code, "positive" if i < 3 else "negative")
    project.train_classifiers(code_id=code, classifier_spec_ids=specs)
    learned = project.create_classifier_committee(
        code_id=code, name="learned", classifier_spec_ids=specs, aggregation="logistic_stack")
    fit = project.train_classifier_committee(code_id=code, committee_id=learned)
    fixed = project.create_classifier_committee(
        code_id=code, name="fixed", classifier_spec_ids=specs, aggregation="mean")
    project.prepare_selected_committee(code_id=code, committee_id=fixed)
    deleted = project.create_classifier_committee(
        code_id=code, name="deleted", classifier_spec_ids=specs, aggregation="mean")
    project.delete_classifier_committee(deleted)
    run = project.create_apply_run(code_id=code, source_kind="committee", source_id=learned)
    with project.database.connect() as con:
        unit = con.execute("SELECT unit_id FROM apply_proposals WHERE apply_run_id=? ORDER BY unit_id",
                           (run,)).fetchone()[0]
    project.review_apply_proposal(apply_run_id=run, unit_id=unit, decision="accept")
    project.commit_apply_run(run)
    project.undo_last_apply_commit(run)
    path = project.project_dir / project.DATABASE_FILENAME
    with sqlite3.connect(path) as con:
        fresh_schema = _schema(con)
        for table in _DEPENDENTS:
            assert _rows(con, table), table
    _downgrade_fixture(path)
    return project, path, fresh_schema, code, learned, fit


def _snapshot(path):
    with sqlite3.connect(path) as con:
        tables = [name for (name,) in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {table: _rows(con, table) for table in tables}


def test_populated_21_preserves_rows_constraints_and_fits(populated):
    project, path, fresh_schema, code, learned, fit = populated
    before = _snapshot(path)
    with sqlite3.connect(path) as con:
        columns = ", ".join(row[1] for row in con.execute("PRAGMA table_info(classifier_committees)"))
        annotations = _rows(con, "current_annotations")
    reopened = GeometricCoder.open(project.project_dir)
    with sqlite3.connect(path) as con:
        assert _schema(con) == fresh_schema
        assert not con.execute("PRAGMA foreign_key_check").fetchall()
        for table, rows in before.items():
            if table == "project":
                assert con.execute("SELECT schema_version FROM project").fetchone()[0] == 23
            else:
                assert _rows(con, table, columns if table == "classifier_committees" else "*") == rows, table
        assert _rows(con, "current_annotations") == annotations
    assert reopened.train_classifier_committee(code_id=code, committee_id=learned)["committee_fit_id"] == fit["committee_fit_id"]


def test_21_rebuild_failure_rolls_back(populated, monkeypatch):
    _, path, _, _, _, _ = populated
    before = _snapshot(path)
    original = db._MIGRATIONS[21]
    def fail(con):
        original(con)
        raise RuntimeError("injected after rebuild")
    monkeypatch.setitem(db._MIGRATIONS, 21, fail)
    with pytest.raises(RuntimeError, match="injected"):
        db.ProjectDatabase(path).ensure_current_schema()
    assert _snapshot(path) == before
    with db.ProjectDatabase(path).connect() as con:
        assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert not con.execute("PRAGMA foreign_key_check").fetchall()


def test_21_foreign_key_validation_rolls_back(populated, monkeypatch):
    _, path, _, _, _, _ = populated
    before = _snapshot(path)
    original = db._MIGRATIONS[21]
    def invalid(con):
        original(con)
        # Corrupt just one membership so the composite uniqueness constraint
        # remains valid and only the final foreign-key check can reject it.
        cursor = con.execute(
            "UPDATE classifier_committee_members SET classifier_spec_id=-1 "
            "WHERE committee_id=(SELECT MIN(committee_id) FROM classifier_committee_members) "
            "AND member_order=0"
        )
        assert cursor.rowcount == 1
        assert con.execute("PRAGMA foreign_keys").fetchone()[0] == 0
        assert len(con.execute("PRAGMA foreign_key_check").fetchall()) == 1
    monkeypatch.setitem(db._MIGRATIONS, 21, invalid)
    with pytest.raises(RuntimeError, match="[Ff]oreign key"):
        db.ProjectDatabase(path).ensure_current_schema()
    assert _snapshot(path) == before


def test_concurrent_21_open_rebuilds_once(populated, monkeypatch):
    _, path, _, _, _, _ = populated
    original = db._MIGRATIONS[21]
    calls = []
    barrier = threading.Barrier(2)
    def counted(con):
        calls.append(1)
        original(con)
    monkeypatch.setitem(db._MIGRATIONS, 21, counted)
    def open_schema():
        barrier.wait(timeout=10)
        db.ProjectDatabase(path).ensure_current_schema()
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(open_schema) for _ in range(2)]
        for future in futures:
            future.result(timeout=15)
    assert calls == [1]
    with sqlite3.connect(path) as con:
        assert con.execute("SELECT schema_version FROM project").fetchone()[0] == 23
        assert not con.execute("PRAGMA foreign_key_check").fetchall()


def test_historical_chain_fk_on_off_equivalence(populated, tmp_path):
    _, path, _, _, _, _ = populated
    # Reconstruct schema 13: reverse only the additive historical changes.
    with sqlite3.connect(path) as con:
        for table in (
            "scale_acquisition_pairs", "scale_acquisition_runs", "scaler_fits",
            "scaler_specs", "scale_comparison_events", "scale_versions", "scales",
            "constructs", "saved_analyses", "semantic_search_results", "semantic_queries",
            "representation_legacy_refs", "representations", "topic_models",
        ):
            con.execute(f"DROP TABLE {table}")
        con.execute("UPDATE project SET schema_version=13")
    other = tmp_path / "historical.sqlite3"
    with sqlite3.connect(path) as source, sqlite3.connect(other) as target:
        source.backup(target)
    # Compare historical 13->21 with enforcement enabled to the same steps
    # with enforcement disabled, before applying the new migration.
    for file, enabled in ((path, True), (other, False)):
        with db.ProjectDatabase(file).connect() as con:
            con.execute(f"PRAGMA foreign_keys={'ON' if enabled else 'OFF'}")
            con.execute("BEGIN IMMEDIATE")
            for version in range(13, 21):
                db._MIGRATIONS[version](con)
                con.execute("UPDATE project SET schema_version=?", (version + 1,))
            assert not con.execute("PRAGMA foreign_key_check").fetchall()
    assert _snapshot(path) == _snapshot(other)
    db.ProjectDatabase(path).ensure_current_schema()
    db.ProjectDatabase(other).ensure_current_schema()
    assert _snapshot(path) == _snapshot(other)
