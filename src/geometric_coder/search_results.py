"""Durable, identity-checked GeCo semantic-search results.

Search scores are immutable snapshots until an explicit new Search. The database
stores compressed float64 arrays so rows, metadata, and vectors commit atomically.
"""
from __future__ import annotations

import hashlib
import json
import zlib
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from geometric_coder.exceptions import ConfigurationError

if TYPE_CHECKING:
    from geometric_coder.project import GeometricCoder


@dataclass(frozen=True)
class RerankSnapshot:
    """Source and result-slot identity captured before model evaluation."""

    query: str
    model_id: str
    query_id: int | None
    result_id: int | None
    result_revision: int
    signature: str
    unit_count: int


class SavedSemanticSearches:
    """Project-local semantic-search results; never mutate provider artifacts."""

    def __init__(self, project: GeometricCoder) -> None:
        self.project = project

    def _signature(self, geometry_id: int) -> tuple[str, int, str]:
        """Fingerprint immutable resource identity and ordered atomic source keys.

        External resources must use stable immutable references. This cannot
        detect provider-side mutation behind an unchanged opaque reference.
        """
        db = self.project.database
        record = db.get_geometry(int(geometry_id))
        if not bool(record["public"]):
            raise ConfigurationError("Saved search requires a public geometry.")
        source = {
            "geometry_id": int(geometry_id),
            "class_name": record["class_name"],
            "storage_kind": record["storage_kind"],
            "config": record["config"],
            "dependencies": record["dependency_names"],
            "matrix_path": record["matrix_path"],
            "state_path": record["state_path"],
            "created_at": record["created_at"],
            "external_ref": record["external_ref"],
        }
        # Renames are intentionally not part of the signature.
        if record["storage_kind"] == "local":
            for field in ("matrix_path", "state_path"):
                relative = record[field]
                if relative:
                    path = self.project.project_dir / relative
                    try:
                        stat = path.stat()
                    except FileNotFoundError:
                        source[field + "_file"] = None
                    else:
                        source[field + "_file"] = [stat.st_size, stat.st_mtime_ns]
        hasher = hashlib.sha256(
            json.dumps(source, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
        )
        count = 0
        # Hash the ordered universe in batches, without loading all source texts.
        with db.connect() as connection:
            cursor = connection.execute(
                "SELECT row_position, unit_id, user_key_json FROM units ORDER BY row_position"
            )
            for row in cursor:
                hasher.update(json.dumps(
                    [int(row["row_position"]), int(row["unit_id"]), json.loads(row["user_key_json"])],
                    sort_keys=True, separators=(",", ":"),
                ).encode("utf-8"))
                hasher.update(b"\\n")
                count += 1
        return hasher.hexdigest(), count, str(record["name"])

    def register(self, query: str) -> int:
        """Register a query once, independently of geometry and session."""
        clean = str(query).strip()
        if not clean:
            raise ValueError("Search query must not be empty.")
        with self.project.database.connect() as con:
            con.execute(
                "INSERT OR IGNORE INTO semantic_queries(query, created_at) "
                "VALUES (?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))", (clean,),
            )
            con.execute("UPDATE semantic_queries SET cosine_registered=1 WHERE query=?", (clean,))
            return int(con.execute(
                "SELECT query_id FROM semantic_queries WHERE query = ?", (clean,),
            ).fetchone()[0])

    def query_id(self, query: str) -> int | None:
        """Return an existing query identity without registering or reviving it."""
        with self.project.database.connect() as con:
            row = con.execute(
                "SELECT query_id FROM semantic_queries WHERE query = ? AND cosine_registered=1",
                (str(query).strip(),),
            ).fetchone()
        return int(row[0]) if row is not None else None

    def cosine_identity(self, query: str) -> tuple[int, int] | None:
        """Capture both shared query identity and its cosine registration generation."""
        with self.project.database.connect() as con:
            row = con.execute(
                "SELECT query_id, cosine_generation FROM semantic_queries "
                "WHERE query=? AND cosine_registered=1", (str(query).strip(),),
            ).fetchone()
        return (int(row[0]), int(row[1])) if row is not None else None

    def queries(self) -> list[dict[str, Any]]:
        with self.project.database.connect() as con:
            return [dict(x) for x in con.execute(
                "SELECT query_id, query, created_at FROM semantic_queries "
                "WHERE cosine_registered=1 ORDER BY created_at DESC, query_id DESC"
            )]

    def delete_query(self, query_id: int) -> None:
        with self.project.database.connect() as con:
            result = con.execute(
                "DELETE FROM semantic_queries WHERE query_id = ?", (int(query_id),),
            )
            if result.rowcount != 1:
                raise KeyError(f"Unknown saved query: {query_id}")

    def find(self, query: str, geometry_id: int, *,
             expected_query_id: int | None = None,
             expected_generation: int | None = None) -> dict[str, Any] | None:
        clean = str(query).strip()
        with self.project.database.connect() as con:
            row = con.execute(
                """SELECT r.*, q.query FROM semantic_search_results r
                   JOIN semantic_queries q ON q.query_id=r.query_id
                   WHERE q.query=? AND r.method='cosine' AND r.geometry_id=?
                   AND (? IS NULL OR q.query_id=?)
                   AND (? IS NULL OR q.cosine_generation=?) AND q.cosine_registered=1""",
                (clean, int(geometry_id), expected_query_id, expected_query_id,
                 expected_generation, expected_generation),
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        try:
            signature, count, name = self._signature(int(geometry_id))
        except (KeyError, ConfigurationError) as error:
            raise ValueError("Saved search is stale: geometry unavailable.") from error
        if signature != record["signature"] or count != int(record["unit_count"]):
            raise ValueError("Saved search is stale: geometry or ordered keys changed.")
        try:
            values = np.frombuffer(zlib.decompress(record["scores_blob"]), dtype="<f8")
        except (zlib.error, ValueError) as error:
            raise ValueError("Saved search scores are unreadable.") from error
        if values.size != count or not np.isfinite(values).all():
            raise ValueError("Saved search scores are corrupt or misaligned.")
        return {"query": clean, "geometry_id": int(geometry_id), "geometry_name": name,
                "scores": values.astype(float).tolist(),
                "range": json.loads(record["range_json"])}

    def store(self, query: str, geometry_id: int, scores: Sequence[float],
              range_values: Sequence[float] | None = None, *,
              expected_query_id: int | None = None,
              expected_generation: int | None = None) -> int:
        signature, count, _ = self._signature(int(geometry_id))
        vector = np.asarray(scores, dtype=np.float64)
        if vector.ndim != 1 or vector.size != count or not np.isfinite(vector).all():
            raise ValueError("Saved similarity scores must match the atomic universe.")
        clean = str(query).strip()
        if not clean:
            raise ValueError("Search query must not be empty.")
        chosen = None
        if range_values is not None:
            chosen = [float(x) for x in range_values]
            if len(chosen) != 2 or not all(np.isfinite(chosen)):
                raise ValueError("Invalid saved similarity range.")
        blob = zlib.compress(vector.astype("<f8", copy=False).tobytes())
        with self.project.database.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if expected_generation is not None and expected_query_id is None:
                raise ValueError("A cosine generation requires a query ID.")
            if expected_query_id is None:
                # The programmatic API may create an automatically saved query.
                con.execute(
                    "INSERT OR IGNORE INTO semantic_queries(query, created_at) "
                    "VALUES (?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))",
                    (clean,),
                )
                con.execute("UPDATE semantic_queries SET cosine_registered=1 WHERE query=?", (clean,))
                qid = int(con.execute(
                    "SELECT query_id FROM semantic_queries WHERE query=?", (clean,),
                ).fetchone()[0])
            else:
                # UI requests capture query identity *before* computation.
                # If deletion won the race, never register a replacement row.
                row = con.execute(
                    "SELECT query_id FROM semantic_queries WHERE query_id=? AND query=? "
                    "AND cosine_registered=1 AND (? IS NULL OR cosine_generation=?)",
                    (int(expected_query_id), clean, expected_generation, expected_generation),
                ).fetchone()
                if row is None:
                    raise KeyError("Semantic search was deleted while calculating scores.")
                qid = int(row[0])
            con.execute(
                """INSERT INTO semantic_search_results
                   (query_id, geometry_id, signature, unit_count, scores_blob, range_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                   ON CONFLICT(query_id,geometry_id) DO UPDATE SET
                   signature=excluded.signature,unit_count=excluded.unit_count,
                   scores_blob=excluded.scores_blob,range_json=excluded.range_json,
                   created_at=excluded.created_at""",
                (qid, int(geometry_id), signature, count, blob, json.dumps(chosen)),
            )
            return qid


    @staticmethod
    def _rerank_source(con) -> tuple[str, int]:
        """Fingerprint ordered keys and immutable local source-text revision."""
        revision = con.execute(
            "SELECT source_revision FROM semantic_search_revisions WHERE singleton=1"
        ).fetchone()[0]
        hasher = hashlib.sha256(str(revision).encode("ascii") + b"\n")
        count = 0
        for row in con.execute(
            "SELECT row_position, unit_id, user_key_json FROM units ORDER BY row_position"
        ):
            if int(row["row_position"]) != count:
                raise ValueError("Atomic corpus positions are not contiguous.")
            hasher.update(json.dumps(
                [count, int(row["unit_id"]), json.loads(row["user_key_json"])],
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8"))
            hasher.update(b"\n")
            count += 1
        return hasher.hexdigest(), count

    @staticmethod
    def _rerank_identity(query: str, model_id: str) -> tuple[str, str]:
        clean, model = str(query).strip(), str(model_id).strip()
        if not clean or not model:
            raise ValueError("A nonempty query and model identifier are required.")
        return clean, model

    @staticmethod
    def _rerank_slot(con, query: str, model_id: str):
        return con.execute(
            """SELECT q.query_id, r.result_id FROM semantic_queries q
               LEFT JOIN semantic_search_results r ON r.query_id=q.query_id
               AND r.method='rerank' AND r.model_id=?
               WHERE q.query=?""",
            (model_id, query),
        ).fetchone()

    def capture_rerank(self, query: str, model_id: str) -> RerankSnapshot:
        """Capture source and result generation without registering a query."""
        clean, model = self._rerank_identity(query, model_id)
        with self.project.database.connect() as con:
            con.execute("BEGIN")
            signature, count = self._rerank_source(con)
            row = self._rerank_slot(con, clean, model)
            revision = int(con.execute(
                "SELECT result_revision FROM semantic_search_revisions WHERE singleton=1"
            ).fetchone()[0])
        return RerankSnapshot(
            clean, model, int(row["query_id"]) if row else None,
            int(row["result_id"]) if row and row["result_id"] is not None else None,
            revision, signature, count,
        )

    def store_rerank(self, snapshot: RerankSnapshot, positions: Sequence[int],
                     scores: Sequence[float], *, provenance: dict[str, Any]) -> int:
        """Atomically publish complete sampled scores; never merge coverage.

        Positions refer to canonical zero-based corpus positions, not unit IDs.
        The caller must arbitrate cancellation before entering publication.
        """
        if any(not isinstance(p, Integral) or isinstance(p, bool) for p in positions):
            raise ValueError("Reranking positions must be integers.")
        indices = np.asarray(positions, dtype=np.int64)
        values = np.asarray(scores, dtype=np.float64)
        if (indices.ndim != 1 or values.ndim != 1 or indices.size != values.size
                or not indices.size or not np.isfinite(values).all()
                or np.any(indices < 0) or np.any(indices >= snapshot.unit_count)
                or np.unique(indices).size != indices.size):
            raise ValueError("Reranking scores or coverage are invalid or misaligned.")
        if not isinstance(provenance, dict):
            raise ValueError("Reranking provenance must be a mapping.")
        metadata = json.dumps(provenance, allow_nan=False, sort_keys=True)
        order = np.argsort(indices)
        coverage_blob = zlib.compress(indices[order].astype("<i8", copy=False).tobytes())
        scores_blob = zlib.compress(values[order].astype("<f8", copy=False).tobytes())
        with self.project.database.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if self._rerank_source(con) != (snapshot.signature, snapshot.unit_count):
                raise ValueError("Reranking source changed during evaluation.")
            row = self._rerank_slot(con, snapshot.query, snapshot.model_id)
            qid = int(row["query_id"]) if row else None
            rid = int(row["result_id"]) if row and row["result_id"] is not None else None
            revision = int(con.execute(
                "SELECT result_revision FROM semantic_search_revisions WHERE singleton=1"
            ).fetchone()[0])
            # For an absent slot, a conservative project-wide revision also
            # detects a result created and deleted since the snapshot.
            if (qid != snapshot.query_id or rid != snapshot.result_id
                    or revision != snapshot.result_revision):
                raise ValueError("Saved reranking changed or was deleted during evaluation.")
            if qid is None:
                qid = int(con.execute(
                    "INSERT INTO semantic_queries(query, created_at, cosine_registered) "
                    "VALUES (?, strftime('%Y-%m-%dT%H:%M:%fZ','now'), 0)",
                    (snapshot.query,),
                ).lastrowid)
            if rid is not None:
                con.execute("DELETE FROM semantic_search_results WHERE result_id=?", (rid,))
            return int(con.execute(
                """INSERT INTO semantic_search_results
                   (query_id, method, model_id, signature, unit_count, scores_blob,
                    coverage_blob, scored_count, provenance_json, created_at)
                   VALUES (?, 'rerank', ?, ?, ?, ?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ','now'))""",
                (qid, snapshot.model_id, snapshot.signature, snapshot.unit_count, scores_blob,
                 coverage_blob, int(indices.size), metadata),
            ).lastrowid)

    def rerank_results(self) -> list[dict[str, Any]]:
        """List cached rerank metadata without reading score vectors or models."""
        with self.project.database.connect() as con:
            return [dict(row) for row in con.execute(
                """SELECT r.result_id, r.query_id, q.query, r.method, r.model_id,
                          r.scored_count, r.unit_count, r.created_at
                   FROM semantic_search_results r JOIN semantic_queries q USING(query_id)
                   WHERE r.method='rerank' ORDER BY r.created_at DESC, r.result_id DESC"""
            )]

    def find_rerank(self, query: str, model_id: str, *,
                    expected_result_id: int | None = None) -> dict[str, Any] | None:
        """Load a validated sparse snapshot without model initialization."""
        clean, model = self._rerank_identity(query, model_id)
        with self.project.database.connect() as con:
            con.execute("BEGIN")
            row = con.execute(
                """SELECT r.*, q.query FROM semantic_search_results r
                   JOIN semantic_queries q USING(query_id)
                   WHERE r.method='rerank' AND q.query=? AND r.model_id=?
                   AND (? IS NULL OR r.result_id=?)""",
                (clean, model, expected_result_id, expected_result_id),
            ).fetchone()
            if row is None:
                return None
            signature, count = self._rerank_source(con)
            if (signature, count) != (row["signature"], int(row["unit_count"])):
                raise ValueError("Saved reranking is stale: atomic source changed.")
            try:
                positions = np.frombuffer(zlib.decompress(row["coverage_blob"]), dtype="<i8")
                scores = np.frombuffer(zlib.decompress(row["scores_blob"]), dtype="<f8")
                provenance = json.loads(row["provenance_json"])
                json.dumps(provenance, allow_nan=False)
            except (TypeError, ValueError, zlib.error) as error:
                raise ValueError("Saved reranking scores or coverage are unreadable.") from error
            if (not positions.size or positions.size != int(row["scored_count"])
                    or scores.size != positions.size or not np.isfinite(scores).all()
                    or positions[0] < 0 or positions[-1] >= count
                    or np.any(positions[1:] <= positions[:-1]) or not isinstance(provenance, dict)):
                raise ValueError("Saved reranking scores or coverage are corrupt or misaligned.")
            return {
                "method": "rerank", "query": clean, "model_id": model,
                "query_id": int(row["query_id"]), "result_id": int(row["result_id"]),
                "signature": signature, "unit_count": count,
                "source_revision": int(con.execute("SELECT source_revision FROM semantic_search_revisions WHERE singleton=1").fetchone()[0]),
                "positions": positions.tolist(), "scores": scores.tolist(),
                "provenance": provenance, "created_at": row["created_at"],
            }

    def rerank_is_current(self, result_id: int, source_revision: int) -> bool:
        """Cheap cache-hit guard; replacement allocates a new result ID."""
        with self.project.database.connect() as con:
            return con.execute(
                """SELECT 1 FROM semantic_search_results, semantic_search_revisions
                   WHERE result_id=? AND method='rerank' AND singleton=1
                   AND source_revision=?""", (result_id, source_revision),
            ).fetchone() is not None

    def delete_rerank(self, result_id: int) -> None:
        """Delete only the selected result generation, not other models."""
        with self.project.database.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute(
                "SELECT query_id FROM semantic_search_results WHERE method='rerank' AND result_id=?",
                (int(result_id),),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown saved reranking: {result_id}")
            con.execute("DELETE FROM semantic_search_results WHERE result_id=?", (int(result_id),))
            con.execute(
                """DELETE FROM semantic_queries WHERE query_id=? AND cosine_registered=0
                   AND NOT EXISTS (SELECT 1 FROM semantic_search_results WHERE query_id=?)""",
                (row[0], row[0]),
            )

    def delete_cosine(self, query_id: int) -> None:
        """Remove cosine caches for one query, preserving reranking results."""
        with self.project.database.connect() as con:
            con.execute("BEGIN IMMEDIATE")
            changed = con.execute(
                "UPDATE semantic_queries SET cosine_registered=0, cosine_generation=cosine_generation+1 "
                "WHERE query_id=? AND cosine_registered=1",
                (int(query_id),),
            )
            if changed.rowcount != 1:
                raise KeyError(f"Unknown saved cosine query: {query_id}")
            con.execute(
                "DELETE FROM semantic_search_results WHERE query_id=? AND method='cosine'",
                (int(query_id),),
            )
            con.execute(
                """DELETE FROM semantic_queries WHERE query_id=?
                   AND NOT EXISTS (SELECT 1 FROM semantic_search_results WHERE query_id=?)""",
                (int(query_id), int(query_id)),
            )
