"""Partial reranking snapshots and transactional persistence."""
import sqlite3
import zlib

import numpy as np
import pandas as pd
import pytest

from geometric_coder import GeometricCoder
from geometric_coder.storage import database as storage


@pytest.fixture
def project(tmp_path):
    return GeometricCoder.create(
        project_dir=tmp_path / "sample.geco",
        data=pd.DataFrame({"id": [9, 3, 77], "text": ["a", "b", "c"]}),
        keys=["id"], text="text", geometries=None,
    )


def geometry(project, name):
    return project.database.register_geometry(
        name=name, class_name="CountGeometry", modality="text", public=True,
        config={}, dependency_names=[], matrix_path="", matrix_sparse=False,
        state_path=None, supports_query=True, supports_text_transform=True,
    )


def test_coexistence_and_atomic_replacement(project):
    cache = project.saved_semantic_searches
    a, b = geometry(project, "a"), geometry(project, "b")
    qid = cache.store("q", a, [.1, .2, .3])
    cache.store("q", b, [.3, .2, .1])
    rid = cache.store_rerank(cache.capture_rerank("q", "org/model"),
                             [2, 0], [0., -5.], provenance={"seed": 4})
    other = cache.store_rerank(cache.capture_rerank("q", "org/other"),
                               [1], [8.], provenance={})
    reopened = GeometricCoder.open(project.project_dir).saved_semantic_searches
    result = reopened.find_rerank("q", "org/model")
    assert result["positions"] == [0, 2]
    assert result["scores"] == [-5., 0.]
    assert result["unit_count"] == 3
    assert result["provenance"] == {"seed": 4}
    assert reopened.find("q", a)["scores"] == [.1, .2, .3]
    assert reopened.find("q", b)["scores"] == [.3, .2, .1]
    snapshot = reopened.capture_rerank("q", "org/model")
    new_id = reopened.store_rerank(snapshot, [1], [3.], provenance={})
    assert new_id != rid
    assert reopened.find_rerank("q", "org/model", expected_result_id=rid) is None
    assert reopened.find_rerank("q", "org/model")["positions"] == [1]
    reopened.delete_rerank(new_id)
    assert reopened.find_rerank("q", "org/other")["result_id"] == other
    assert reopened.find("q", a) is not None
    reopened.delete_cosine(qid)
    assert reopened.queries() == []
    assert reopened.find("q", b) is None
    assert reopened.find_rerank("q", "org/other") is not None
    reopened.delete_query(qid)
    assert reopened.rerank_results() == []


def test_rerank_only_and_generation_guards(project):
    cache = project.saved_semantic_searches
    old = cache.capture_rerank("q", "org/model")
    rid = cache.store_rerank(old, [0], [0.], provenance={})
    assert cache.queries() == []
    assert cache.query_id("q") is None
    with pytest.raises(ValueError, match="changed|deleted"):
        cache.store_rerank(old, [1], [1.], provenance={})
    current = cache.capture_rerank("q", "org/model")
    for pos, val in [([1, 1], [1., 2.]), ([3], [1.]), ([0], [np.nan]),
                     ([0], [np.inf]), ([1.5], [1.]), ([0], [])]:
        with pytest.raises(ValueError):
            cache.store_rerank(current, pos, val, provenance={})
        assert cache.find_rerank("q", "org/model")["result_id"] == rid
    cache.delete_rerank(rid)
    for snap in (old, current):
        with pytest.raises(ValueError, match="changed|deleted"):
            cache.store_rerank(snap, [1], [2.], provenance={})
    assert cache.find_rerank("q", "org/model") is None


def test_corrupt_coverage_and_source_edit(project):
    cache = project.saved_semantic_searches
    rid = cache.store_rerank(cache.capture_rerank("q", "org/model"),
                             [1], [2.], provenance={})
    with project.database.connect() as con:
        con.execute("UPDATE semantic_search_results SET coverage_blob=? WHERE result_id=?",
                    (zlib.compress(np.asarray([3], dtype="<i8").tobytes()), rid))
    with pytest.raises(ValueError, match="corrupt"):
        cache.find_rerank("q", "org/model")
    pending = cache.capture_rerank("q", "org/model")
    with project.database.connect() as con:
        con.execute("UPDATE units SET text='changed' WHERE row_position=0")
    with pytest.raises(ValueError, match="source changed"):
        cache.store_rerank(pending, [1], [2.], provenance={})
    with pytest.raises(ValueError, match="stale"):
        cache.find_rerank("q", "org/model")


def test_v22_preserves_bytes_identity_and_high_water_mark(project):
    cache = project.saved_semantic_searches
    gid = geometry(project, "a")
    qid = cache.store("q", gid, [.1, .2, .3], range_values=[.1, .2])
    path = project.project_dir / project.DATABASE_FILENAME
    columns = "result_id,query_id,geometry_id,signature,unit_count,scores_blob,range_json,created_at"
    with sqlite3.connect(path) as con:
        result = con.execute(f"SELECT {columns} FROM semantic_search_results").fetchone()
        query = con.execute("SELECT query_id,query,created_at FROM semantic_queries").fetchone()
        con.execute("DROP TABLE semantic_search_results")
        con.execute("DROP TABLE semantic_queries")
        for sql in storage._QUERY_SEARCH_SQL:
            con.execute(sql)
        con.execute("INSERT INTO semantic_queries VALUES (?,?,?)", query)
        con.execute(f"INSERT INTO semantic_search_results ({columns}) VALUES (?,?,?,?,?,?,?,?)", result)
        con.execute("UPDATE sqlite_sequence SET seq=100 WHERE name='semantic_search_results'")
        con.execute("UPDATE project SET schema_version=22")
    reopened = GeometricCoder.open(project.project_dir)
    assert reopened.database.project_metadata()["schema_version"] == 23
    with reopened.database.connect() as con:
        assert tuple(con.execute(f"SELECT {columns} FROM semantic_search_results").fetchone()) == result
        assert con.execute("SELECT method FROM semantic_search_results").fetchone()[0] == "cosine"
        assert con.execute("PRAGMA foreign_key_check").fetchall() == []
    saved = reopened.saved_semantic_searches
    assert saved.query_id("q") == qid
    assert saved.find("q", gid)["range"] == [.1, .2]
    assert saved.store_rerank(saved.capture_rerank("q", "org/model"),
                              [0], [1.], provenance={}) > 100


def test_cosine_delete_reregister_preserves_rerank_but_rejects_old_generation(project):
    cache = project.saved_semantic_searches
    gid = geometry(project, "a")
    qid = cache.store("q", gid, [.1, .2, .3])
    rid = cache.store_rerank(cache.capture_rerank("q", "org/model"), [1], [2.], provenance={})
    identity = cache.cosine_identity("q")
    cache.delete_cosine(qid)
    assert cache.cosine_identity("q") is None
    assert cache.register("q") == qid
    assert cache.cosine_identity("q") == (qid, identity[1] + 1)
    with pytest.raises(KeyError, match="deleted"):
        cache.store("q", gid, [.9, .9, .9], expected_query_id=qid,
                    expected_generation=identity[1])
    assert cache.find("q", gid) is None
    cache.store("q", gid, [.3, .2, .1], expected_query_id=qid,
                expected_generation=identity[1] + 1)
    assert cache.find("q", gid, expected_query_id=qid,
                      expected_generation=identity[1]) is None
    assert cache.find_rerank("q", "org/model")["result_id"] == rid


def test_v22_rewrite_rolls_back_ddl_and_scores_on_failure(project, monkeypatch):
    cache = project.saved_semantic_searches
    gid = geometry(project, "a")
    cache.store("q", gid, [.1, .2, .3], range_values=[.1, .2])
    path = project.project_dir / project.DATABASE_FILENAME
    columns = "result_id,query_id,geometry_id,signature,unit_count,scores_blob,range_json,created_at"
    with sqlite3.connect(path) as con:
        result = con.execute(f"SELECT {columns} FROM semantic_search_results").fetchone()
        query = con.execute("SELECT query_id,query,created_at FROM semantic_queries").fetchone()
        con.execute("DROP TABLE semantic_search_results")
        con.execute("DROP TABLE semantic_queries")
        for sql in storage._QUERY_SEARCH_SQL:
            con.execute(sql)
        con.execute("INSERT INTO semantic_queries VALUES (?,?,?)", query)
        con.execute(f"INSERT INTO semantic_search_results ({columns}) VALUES (?,?,?,?,?,?,?,?)", result)
        con.execute("UPDATE sqlite_sequence SET seq=100 WHERE name='semantic_search_results'")
        con.execute("UPDATE project SET schema_version=22")
        before = con.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
    original = storage._MIGRATIONS[22]

    def fail_after_rewrite(con):
        original(con)
        raise RuntimeError("injected migration failure")

    monkeypatch.setitem(storage._MIGRATIONS, 22, fail_after_rewrite)
    with pytest.raises(RuntimeError, match="injected migration failure"):
        GeometricCoder.open(project.project_dir)
    with sqlite3.connect(path) as con:
        assert con.execute("SELECT schema_version FROM project").fetchone()[0] == 22
        assert con.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall() == before
        assert con.execute(f"SELECT {columns} FROM semantic_search_results").fetchone() == result
        assert con.execute("SELECT seq FROM sqlite_sequence WHERE name='semantic_search_results'").fetchone()[0] == 100
    monkeypatch.setitem(storage._MIGRATIONS, 22, original)
    reopened = GeometricCoder.open(project.project_dir)
    assert reopened.saved_semantic_searches.find("q", gid)["scores"] == [.1, .2, .3]
