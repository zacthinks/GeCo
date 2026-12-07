"""SQLite schema and data import for GeCo projects."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from array import array
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from numbers import Integral
from pathlib import Path
from typing import Any

import pandas as pd

from geometric_coder.committee_stacking import (
    COMMITTEE_AGGREGATIONS, FIXED_COMMITTEE_AGGREGATIONS,
    TRAINABLE_COMMITTEE_AGGREGATIONS, normalize_aggregation_hyperparameters,
)

SCHEMA_VERSION = 23

_SAVED_SEARCH_SQL = (
    """CREATE TABLE semantic_search_results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        kind TEXT NOT NULL CHECK (kind IN ('named', 'auto')),
        name TEXT COLLATE NOCASE,
        session_id INTEGER REFERENCES sessions(session_id) ON DELETE CASCADE,
        geometry_id INTEGER NOT NULL,
        query TEXT NOT NULL,
        signature TEXT NOT NULL,
        unit_count INTEGER NOT NULL,
        scores_blob BLOB NOT NULL,
        range_json TEXT,
        created_at TEXT NOT NULL,
        CHECK ((kind='named' AND name IS NOT NULL AND session_id IS NULL)
            OR (kind='auto' AND name IS NULL AND session_id IS NOT NULL))
    )""",
    "CREATE UNIQUE INDEX semantic_search_name_idx ON semantic_search_results(name) WHERE kind='named'",
    "CREATE UNIQUE INDEX semantic_search_auto_idx ON semantic_search_results(session_id, geometry_id) WHERE kind='auto'",
)


# Project-level queries own their geometry-specific cached similarity vectors.
_QUERY_SEARCH_SQL = (
    """CREATE TABLE semantic_queries (
        query_id INTEGER PRIMARY KEY AUTOINCREMENT,
        query TEXT NOT NULL UNIQUE CHECK (length(trim(query)) > 0),
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE semantic_search_results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id INTEGER NOT NULL REFERENCES semantic_queries(query_id) ON DELETE CASCADE,
        geometry_id INTEGER NOT NULL,
        signature TEXT NOT NULL,
        unit_count INTEGER NOT NULL,
        scores_blob BLOB NOT NULL,
        range_json TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(query_id, geometry_id)
    )""",
    "CREATE INDEX semantic_search_results_geometry_idx ON semantic_search_results(geometry_id)",
)


# Kept as one DDL definition for both fresh projects and the 18 -> 19 migration.
# This is an additive identity layer: legacy Code tables and foreign keys stay put.
_CONSTRUCT_SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS constructs (
        construct_id INTEGER PRIMARY KEY,
        type TEXT NOT NULL CHECK (type IN ('code', 'scale')),
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS scales (
        scale_id INTEGER PRIMARY KEY REFERENCES constructs(construct_id),
        eligibility_spec_json TEXT NOT NULL DEFAULT '{"kind":"all"}',
        eligibility_revision INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS scale_versions (
        scale_version_id INTEGER PRIMARY KEY,
        scale_id INTEGER NOT NULL REFERENCES scales(scale_id),
        version_number INTEGER NOT NULL,
        name TEXT NOT NULL,
        description_markdown TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        UNIQUE(scale_id, version_number)
    )""",
    """CREATE TABLE IF NOT EXISTS scale_comparison_events (
        comparison_event_id INTEGER PRIMARY KEY,
        scale_version_id INTEGER NOT NULL REFERENCES scale_versions(scale_version_id),
        observation_low_id INTEGER NOT NULL REFERENCES observations(observation_id),
        observation_high_id INTEGER NOT NULL REFERENCES observations(observation_id),
        presented_first_id INTEGER NOT NULL REFERENCES observations(observation_id),
        presented_second_id INTEGER NOT NULL REFERENCES observations(observation_id),
        outcome TEXT NOT NULL CHECK (outcome IN (
            'first_higher', 'second_higher', 'parity', 'unsure'
        )),
        origin TEXT NOT NULL,
        reviewer_key TEXT,
        session_id INTEGER REFERENCES sessions(session_id),
        selection_provenance_json TEXT NOT NULL DEFAULT '{}',
        supersedes_event_id INTEGER REFERENCES scale_comparison_events(comparison_event_id),
        submission_key TEXT UNIQUE,
        created_at TEXT NOT NULL,
        CHECK (observation_low_id < observation_high_id),
        CHECK (
            (presented_first_id = observation_low_id AND presented_second_id = observation_high_id)
            OR
            (presented_first_id = observation_high_id AND presented_second_id = observation_low_id)
        )
    )""",
    """CREATE INDEX IF NOT EXISTS scale_comparison_events_pair_idx
        ON scale_comparison_events(
            scale_version_id, observation_low_id, observation_high_id, comparison_event_id
        )""",
    """CREATE INDEX IF NOT EXISTS scale_comparison_events_version_idx
        ON scale_comparison_events(scale_version_id, comparison_event_id)""",
    """CREATE INDEX IF NOT EXISTS scale_comparison_events_supersedes_idx
        ON scale_comparison_events(supersedes_event_id)""",
)

_SCALER_SCHEMA_SQL = (
    """CREATE TABLE IF NOT EXISTS scaler_specs (
        scaler_spec_id INTEGER PRIMARY KEY,
        scale_id INTEGER NOT NULL UNIQUE REFERENCES scales(scale_id),
        representation_id INTEGER NOT NULL REFERENCES representations(representation_id),
        estimator_family TEXT NOT NULL,
        hyperparameters_json TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS scaler_fits (
        scaler_fit_id INTEGER PRIMARY KEY,
        scaler_spec_id INTEGER NOT NULL REFERENCES scaler_specs(scaler_spec_id),
        scale_id INTEGER NOT NULL REFERENCES scales(scale_id),
        scale_version_id INTEGER NOT NULL REFERENCES scale_versions(scale_version_id),
        snapshot_fingerprint TEXT NOT NULL,
        snapshot_json TEXT NOT NULL,
        artifact_path TEXT NOT NULL,
        diagnostics_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(scaler_spec_id, snapshot_fingerprint)
    )""",
    """CREATE INDEX IF NOT EXISTS scaler_fits_scale_idx
        ON scaler_fits(scale_id, scaler_fit_id DESC)""",
)

_SCALE_ACQUISITION_SQL = (
    """CREATE TABLE IF NOT EXISTS scale_acquisition_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        scale_id INTEGER NOT NULL REFERENCES scales(scale_id),
        scaler_fit_id INTEGER NOT NULL REFERENCES scaler_fits(scaler_fit_id),
        scale_version_id INTEGER NOT NULL REFERENCES scale_versions(scale_version_id),
        scaler_spec_id INTEGER NOT NULL REFERENCES scaler_specs(scaler_spec_id),
        selection_fingerprint TEXT NOT NULL,
        provenance_json TEXT NOT NULL,
        diagnostics_json TEXT NOT NULL,
        strategy TEXT NOT NULL CHECK (strategy IN ('eig', 'random')),
        reason TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(scale_id, scaler_fit_id, selection_fingerprint)
    )""",
    """CREATE TABLE IF NOT EXISTS scale_acquisition_pairs (
        run_id INTEGER NOT NULL REFERENCES scale_acquisition_runs(run_id) ON DELETE CASCADE,
        observation_low_id INTEGER NOT NULL REFERENCES observations(observation_id),
        observation_high_id INTEGER NOT NULL REFERENCES observations(observation_id),
        acquisition_score REAL,
        ranking_position INTEGER NOT NULL,
        PRIMARY KEY(run_id, observation_low_id, observation_high_id),
        UNIQUE(run_id, ranking_position),
        CHECK(observation_low_id < observation_high_id)
    )""",
    """CREATE INDEX IF NOT EXISTS scale_acquisition_pairs_ranking_idx
       ON scale_acquisition_pairs(run_id, ranking_position)""",
    """CREATE INDEX IF NOT EXISTS scale_acquisition_runs_scale_idx
       ON scale_acquisition_runs(scale_id, run_id DESC)""",
)

_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE project (
    project_id INTEGER PRIMARY KEY CHECK (project_id = 1),
    schema_version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    modality TEXT NOT NULL,
    text_column TEXT NOT NULL,
    key_columns_json TEXT NOT NULL,
    metadata_columns_json TEXT NOT NULL,
    external_backed INTEGER NOT NULL DEFAULT 0 CHECK (external_backed IN (0, 1))
);

CREATE TABLE hierarchy_levels (
    level_index INTEGER PRIMARY KEY,
    column_name TEXT NOT NULL UNIQUE
);

CREATE TABLE groups (
    group_id INTEGER PRIMARY KEY,
    level_index INTEGER NOT NULL REFERENCES hierarchy_levels(level_index),
    parent_group_id INTEGER REFERENCES groups(group_id),
    position_within_parent INTEGER NOT NULL,
    user_value_json TEXT NOT NULL
);
CREATE INDEX groups_level_parent_idx
ON groups(level_index, parent_group_id, position_within_parent);

CREATE TABLE observations (
    observation_id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('atomic', 'span', 'teaching_example')),
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE units (
    unit_id INTEGER PRIMARY KEY,
    observation_id INTEGER NOT NULL UNIQUE REFERENCES observations(observation_id),
    row_position INTEGER NOT NULL UNIQUE,
    text TEXT NOT NULL,
    user_key_json TEXT NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE unit_groups (
    unit_id INTEGER NOT NULL REFERENCES units(unit_id) ON DELETE CASCADE,
    level_index INTEGER NOT NULL REFERENCES hierarchy_levels(level_index),
    group_id INTEGER NOT NULL REFERENCES groups(group_id),
    PRIMARY KEY (unit_id, level_index)
);
CREATE INDEX unit_groups_group_unit_idx ON unit_groups(level_index, group_id, unit_id);

CREATE TABLE span_members (
    span_observation_id INTEGER NOT NULL REFERENCES observations(observation_id) ON DELETE CASCADE,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    member_order INTEGER NOT NULL,
    PRIMARY KEY (span_observation_id, member_order),
    UNIQUE (span_observation_id, unit_id)
);
CREATE INDEX span_members_unit_idx ON span_members(unit_id);

CREATE TABLE codes (
    code_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    definition TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE code_versions (
    code_version_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    name TEXT NOT NULL,
    description_markdown TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(code_id, version_number)
);

CREATE TABLE code_version_hashtags (
    code_version_id INTEGER NOT NULL REFERENCES code_versions(code_version_id) ON DELETE CASCADE,
    hashtag TEXT NOT NULL,
    PRIMARY KEY (code_version_id, hashtag)
);

CREATE TABLE teaching_examples (
    observation_id INTEGER PRIMARY KEY REFERENCES observations(observation_id) ON DELETE CASCADE,
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    label TEXT NOT NULL CHECK (label IN ('positive', 'negative')),
    status TEXT NOT NULL CHECK (status IN ('active', 'inactive', 'deleted')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX teaching_examples_code_status_idx
ON teaching_examples(code_id, status, observation_id);

CREATE TABLE geometries (
    geometry_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    class_name TEXT NOT NULL,
    modality TEXT NOT NULL,
    public INTEGER NOT NULL CHECK (public IN (0, 1)),
    config_json TEXT NOT NULL,
    dependency_names_json TEXT NOT NULL,
    matrix_path TEXT NOT NULL,
    matrix_sparse INTEGER NOT NULL CHECK (matrix_sparse IN (0, 1)),
    state_path TEXT,
    supports_query INTEGER NOT NULL CHECK (supports_query IN (0, 1)),
    supports_text_transform INTEGER NOT NULL CHECK (supports_text_transform IN (0, 1)),
    storage_kind TEXT NOT NULL DEFAULT 'local' CHECK (storage_kind IN ('local', 'external')),
    external_ref_json TEXT,
    created_at TEXT NOT NULL
);

-- Unified representation identity. Legacy registries remain available only
-- during the compatibility transition; callers must not infer parenthood from
-- shared document keys or arbitrary TeAL basis lineage.
CREATE TABLE representations (
    representation_id INTEGER PRIMARY KEY,
    legacy_kind TEXT NOT NULL CHECK (legacy_kind IN ('geometry', 'view')),
    legacy_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    dimensions INTEGER CHECK (dimensions IS NULL OR dimensions > 0),
    analytic_enabled INTEGER NOT NULL CHECK (analytic_enabled IN (0, 1)),
    parent_representation_id INTEGER REFERENCES representations(representation_id),
    storage_kind TEXT NOT NULL CHECK (storage_kind IN ('local', 'external')),
    external_ref_json TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(legacy_kind, legacy_id),
    CHECK (parent_representation_id IS NULL OR parent_representation_id != representation_id)
);
CREATE INDEX representations_parent_idx ON representations(parent_representation_id);
-- Compatibility references can point to one canonical numerical representation.
-- A provider artifact registered for analysis and display has one identity.
CREATE TABLE representation_legacy_refs (
    legacy_kind TEXT NOT NULL CHECK (legacy_kind IN ('geometry', 'view')),
    legacy_id INTEGER NOT NULL,
    representation_id INTEGER NOT NULL REFERENCES representations(representation_id) ON DELETE CASCADE,
    PRIMARY KEY (legacy_kind, legacy_id)
);
CREATE INDEX representation_legacy_refs_target_idx
ON representation_legacy_refs(representation_id);

CREATE TABLE observation_geometry_vectors (
    observation_id INTEGER NOT NULL REFERENCES observations(observation_id) ON DELETE CASCADE,
    geometry_id INTEGER NOT NULL REFERENCES geometries(geometry_id) ON DELETE CASCADE,
    artifact_path TEXT NOT NULL,
    matrix_sparse INTEGER NOT NULL CHECK (matrix_sparse IN (0, 1)),
    created_at TEXT NOT NULL,
    PRIMARY KEY (observation_id, geometry_id)
);

CREATE TABLE views (
    view_id INTEGER PRIMARY KEY,
    geometry_id INTEGER NOT NULL REFERENCES geometries(geometry_id),
    name TEXT NOT NULL UNIQUE,
    method TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    state_path TEXT,
    supports_transform INTEGER NOT NULL DEFAULT 0 CHECK (supports_transform IN (0, 1)),
    storage_kind TEXT NOT NULL DEFAULT 'local' CHECK (storage_kind IN ('local', 'external')),
    external_ref_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE topic_models (
    topic_model_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    membership_artifact_id TEXT NOT NULL CHECK (length(trim(membership_artifact_id)) > 0),
    dominant_artifact_id TEXT NOT NULL CHECK (length(trim(dominant_artifact_id)) > 0),
    description_artifact_id TEXT,
    topic_labels_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE sessions (
    session_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_active_at TEXT NOT NULL,
    state_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE navigation_events (
    event_id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(session_id),
    event_index INTEGER NOT NULL,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    visited_at TEXT NOT NULL,
    navigation_method TEXT NOT NULL,
    source_unit_id INTEGER REFERENCES units(unit_id),
    geometry_id INTEGER REFERENCES geometries(geometry_id),
    active_code_id INTEGER,
    classifier_fit_id INTEGER REFERENCES classifier_fits(classifier_fit_id),
    UNIQUE(session_id, event_index)
);
CREATE INDEX navigation_session_unit_idx ON navigation_events(session_id, unit_id);
CREATE INDEX navigation_random_cursor_idx ON navigation_events(session_id, active_code_id, event_index DESC) WHERE navigation_method = 'focus_random';

CREATE TABLE annotation_events (
    annotation_event_id INTEGER PRIMARY KEY,
    observation_id INTEGER NOT NULL REFERENCES observations(observation_id),
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    value TEXT NOT NULL CHECK (value IN ('positive', 'negative', 'unsure')),
    origin TEXT NOT NULL,
    created_at TEXT NOT NULL,
    classifier_fit_id INTEGER REFERENCES classifier_fits(classifier_fit_id)
);
CREATE INDEX annotation_observation_code_idx
ON annotation_events(observation_id, code_id, annotation_event_id);

CREATE TABLE memos (
    memo_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    body_markdown TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE memo_hashtags (
    memo_id INTEGER NOT NULL REFERENCES memos(memo_id) ON DELETE CASCADE,
    hashtag TEXT NOT NULL,
    PRIMARY KEY (memo_id, hashtag)
);
CREATE TABLE memo_unit_references (
    reference_id INTEGER PRIMARY KEY,
    memo_id INTEGER NOT NULL REFERENCES memos(memo_id) ON DELETE CASCADE,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    token TEXT NOT NULL
);
CREATE TABLE memo_versions (
    memo_version_id INTEGER PRIMARY KEY,
    memo_id INTEGER NOT NULL REFERENCES memos(memo_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    title TEXT NOT NULL,
    body_markdown TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(memo_id, version_number)
);
CREATE TABLE memo_version_hashtags (
    memo_version_id INTEGER NOT NULL REFERENCES memo_versions(memo_version_id) ON DELETE CASCADE,
    hashtag TEXT NOT NULL,
    PRIMARY KEY (memo_version_id, hashtag)
);
CREATE TABLE memo_version_unit_references (
    reference_id INTEGER PRIMARY KEY,
    memo_version_id INTEGER NOT NULL REFERENCES memo_versions(memo_version_id) ON DELETE CASCADE,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    token TEXT NOT NULL
);

CREATE TABLE classifier_specs (
    classifier_spec_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id) ON DELETE CASCADE,
    name TEXT NOT NULL UNIQUE,
    geometry_id INTEGER NOT NULL REFERENCES geometries(geometry_id),
    algorithm TEXT NOT NULL,
    hyperparameters_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    created_at TEXT NOT NULL
);
CREATE INDEX classifier_specs_geometry_idx
ON classifier_specs(geometry_id, classifier_spec_id);
CREATE INDEX classifier_specs_code_idx
ON classifier_specs(code_id, classifier_spec_id);

CREATE TABLE classifier_fits (
    classifier_fit_id INTEGER PRIMARY KEY,
    classifier_spec_id INTEGER NOT NULL REFERENCES classifier_specs(classifier_spec_id),
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    classifier_name TEXT NOT NULL,
    geometry_id INTEGER NOT NULL REFERENCES geometries(geometry_id),
    algorithm TEXT NOT NULL,
    hyperparameters_json TEXT NOT NULL,
    training_snapshot_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    score_kind TEXT NOT NULL CHECK (score_kind IN ('probability', 'decision_score')),
    created_at TEXT NOT NULL
);
CREATE INDEX classifier_fits_spec_code_idx
ON classifier_fits(classifier_spec_id, code_id, classifier_fit_id);

CREATE TABLE classifier_predictions (
    classifier_fit_id INTEGER NOT NULL REFERENCES classifier_fits(classifier_fit_id)
        ON DELETE CASCADE,
    observation_id INTEGER NOT NULL REFERENCES observations(observation_id),
    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('positive', 'negative')),
    probability REAL,
    decision_score REAL,
    uncertainty REAL NOT NULL,
    PRIMARY KEY (classifier_fit_id, observation_id)
);
CREATE INDEX classifier_predictions_observation_idx
ON classifier_predictions(observation_id, classifier_fit_id);
-- Frozen fit scores can be traversed from either end of the same B-tree.
CREATE INDEX classifier_predictions_probability_rank_idx
ON classifier_predictions(classifier_fit_id, probability, observation_id);
CREATE INDEX classifier_predictions_probability_desc_rank_idx
ON classifier_predictions(classifier_fit_id, probability DESC, observation_id ASC);
CREATE INDEX classifier_predictions_uncertainty_rank_idx
ON classifier_predictions(classifier_fit_id, uncertainty DESC, observation_id ASC);

-- Fit-specific, atomically refreshed counts avoid a corpus-wide coverage probe
-- on each recommendation click. Counts are refreshed when predictions are saved.
CREATE TABLE classifier_atomic_prediction_coverage (
    classifier_fit_id INTEGER PRIMARY KEY REFERENCES classifier_fits(classifier_fit_id),
    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0)
);
CREATE INDEX annotation_events_code_revision_idx
ON annotation_events(code_id, annotation_event_id);
CREATE INDEX teaching_examples_code_revision_idx
ON teaching_examples(code_id, updated_at);

CREATE TABLE classifier_committees (
    committee_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    aggregation TEXT NOT NULL CHECK (length(trim(aggregation)) > 0),
    aggregation_hyperparameters_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(code_id, name)
);

CREATE TABLE classifier_committee_members (
    committee_id INTEGER NOT NULL REFERENCES classifier_committees(committee_id)
        ON DELETE CASCADE,
    classifier_spec_id INTEGER NOT NULL REFERENCES classifier_specs(classifier_spec_id),
    member_order INTEGER NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0 CHECK (weight > 0.0),
    PRIMARY KEY (committee_id, classifier_spec_id),
    UNIQUE(committee_id, member_order)
);

CREATE TABLE classifier_committee_fits (
    committee_fit_id INTEGER PRIMARY KEY,
    committee_id INTEGER NOT NULL REFERENCES classifier_committees(committee_id),
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    aggregation TEXT NOT NULL CHECK (length(trim(aggregation)) > 0),
    member_fit_ids_json TEXT NOT NULL,
    training_snapshot_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX classifier_committee_fits_committee_code_idx
ON classifier_committee_fits(committee_id, code_id, committee_fit_id);

CREATE TABLE classifier_committee_predictions (
    committee_fit_id INTEGER NOT NULL REFERENCES classifier_committee_fits(committee_fit_id)
        ON DELETE CASCADE,
    observation_id INTEGER NOT NULL REFERENCES observations(observation_id),
    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('positive', 'negative')),
    probability REAL NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    uncertainty REAL NOT NULL,
    PRIMARY KEY (committee_fit_id, observation_id)
);
CREATE INDEX classifier_committee_predictions_observation_idx
ON classifier_committee_predictions(observation_id, committee_fit_id);
CREATE INDEX classifier_committee_predictions_probability_rank_idx
ON classifier_committee_predictions(committee_fit_id, probability, observation_id);
CREATE INDEX classifier_committee_predictions_probability_desc_rank_idx
ON classifier_committee_predictions(committee_fit_id, probability DESC, observation_id ASC);
CREATE INDEX classifier_committee_predictions_uncertainty_rank_idx
ON classifier_committee_predictions(committee_fit_id, uncertainty DESC, observation_id ASC);

-- Learned committee prediction coverage is updated with score writes.
CREATE TABLE classifier_committee_atomic_prediction_coverage (
    committee_fit_id INTEGER PRIMARY KEY
        REFERENCES classifier_committee_fits(committee_fit_id) ON DELETE CASCADE,
    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0)
);


-- Cached selector scores for one explicitly prepared committee at a time.
-- Scientific classifier/committee fits and Apply snapshots remain elsewhere.
CREATE TABLE prepared_committee_rankings (
    committee_id INTEGER PRIMARY KEY REFERENCES classifier_committees(committee_id),
    aggregation TEXT NOT NULL,
    committee_updated_at TEXT NOT NULL,
    member_fit_ids_json TEXT NOT NULL,
    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0),
    prepared_at TEXT NOT NULL
);
CREATE TABLE prepared_committee_scores (
    committee_id INTEGER NOT NULL
        REFERENCES prepared_committee_rankings(committee_id) ON DELETE CASCADE,
    observation_id INTEGER NOT NULL REFERENCES observations(observation_id),
    probability REAL,
    uncertainty REAL,
    disagreement REAL NOT NULL,
    PRIMARY KEY (committee_id, observation_id)
);
CREATE INDEX prepared_committee_probability_asc_idx
ON prepared_committee_scores(committee_id, probability, observation_id);
CREATE INDEX prepared_committee_probability_desc_idx
ON prepared_committee_scores(committee_id, probability DESC, observation_id ASC);
CREATE INDEX prepared_committee_uncertainty_idx
ON prepared_committee_scores(committee_id, uncertainty DESC, observation_id ASC);
CREATE INDEX prepared_committee_disagreement_idx
ON prepared_committee_scores(committee_id, disagreement DESC, observation_id ASC);

CREATE TABLE classifier_evaluation_events (
    evaluation_event_id INTEGER PRIMARY KEY,
    event_type TEXT NOT NULL CHECK (
        event_type IN ('teaching_example_pretraining', 'random_probe')
    ),
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    classifier_fit_id INTEGER NOT NULL REFERENCES classifier_fits(classifier_fit_id),
    observation_id INTEGER REFERENCES observations(observation_id),
    human_label TEXT NOT NULL CHECK (human_label IN ('positive', 'negative')),
    predicted_label TEXT NOT NULL CHECK (predicted_label IN ('positive', 'negative')),
    probability REAL,
    decision_score REAL,
    added_to_training INTEGER NOT NULL CHECK (added_to_training IN (0, 1)),
    created_at TEXT NOT NULL
);
CREATE INDEX classifier_evaluation_code_idx
ON classifier_evaluation_events(code_id, evaluation_event_id);

CREATE TABLE classifier_tuning_runs (
    tuning_run_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    classifier_spec_id INTEGER NOT NULL REFERENCES classifier_specs(classifier_spec_id),
    metric TEXT NOT NULL CHECK (metric IN ('log_loss', 'brier', 'accuracy')),
    folds INTEGER NOT NULL CHECK (folds >= 2),
    candidate_lambdas_json TEXT NOT NULL,
    results_json TEXT NOT NULL,
    selected_lambda REAL NOT NULL CHECK (selected_lambda > 0.0),
    created_at TEXT NOT NULL
);
CREATE INDEX classifier_tuning_code_spec_idx
ON classifier_tuning_runs(code_id, classifier_spec_id, tuning_run_id);

CREATE TABLE apply_runs (
    apply_run_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    aggregation TEXT NOT NULL CHECK (length(trim(aggregation)) > 0),
    source_kind TEXT NOT NULL CHECK (source_kind IN ('classifier', 'committee')),
    source_id INTEGER NOT NULL,
    committee_fit_id INTEGER REFERENCES classifier_committee_fits(committee_fit_id),
    threshold REAL NOT NULL CHECK (threshold >= 0.0 AND threshold <= 1.0),
    eligibility TEXT NOT NULL CHECK (eligibility IN ('unreviewed')),
    status TEXT NOT NULL CHECK (status IN ('draft', 'committed', 'discarded')),
    created_at TEXT NOT NULL,
    committed_at TEXT,
    discarded_at TEXT
);
CREATE TABLE apply_run_fits (
    apply_run_id INTEGER NOT NULL REFERENCES apply_runs(apply_run_id) ON DELETE CASCADE,
    classifier_fit_id INTEGER NOT NULL REFERENCES classifier_fits(classifier_fit_id),
    PRIMARY KEY (apply_run_id, classifier_fit_id)
);
CREATE TABLE apply_commit_operations (
    commit_operation_id INTEGER PRIMARY KEY,
    apply_run_id INTEGER NOT NULL REFERENCES apply_runs(apply_run_id) ON DELETE CASCADE,
    scope TEXT NOT NULL CHECK (scope IN ('all_reviewed', 'current_page', 'explicit')),
    created_at TEXT NOT NULL,
    undone_at TEXT
);
CREATE INDEX apply_commit_operations_run_idx
ON apply_commit_operations(apply_run_id, commit_operation_id);

CREATE TABLE annotation_event_retractions (
    annotation_event_id INTEGER PRIMARY KEY REFERENCES annotation_events(annotation_event_id),
    commit_operation_id INTEGER NOT NULL REFERENCES apply_commit_operations(commit_operation_id),
    retracted_at TEXT NOT NULL
);
CREATE INDEX annotation_event_retractions_revision_idx
ON annotation_event_retractions(commit_operation_id);

CREATE TABLE apply_proposals (
    apply_run_id INTEGER NOT NULL REFERENCES apply_runs(apply_run_id) ON DELETE CASCADE,
    unit_id INTEGER NOT NULL REFERENCES units(unit_id),
    probability REAL NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    proposed_label TEXT NOT NULL CHECK (proposed_label IN ('positive', 'negative')),
    decision TEXT NOT NULL DEFAULT 'pending'
        CHECK (decision IN ('pending', 'accept', 'positive', 'negative', 'unsure', 'unreviewed')),
    review_mode TEXT CHECK (review_mode IN ('individual', 'bulk')),
    reviewed_at TEXT,
    committed_annotation_event_id INTEGER REFERENCES annotation_events(annotation_event_id),
    commit_operation_id INTEGER REFERENCES apply_commit_operations(commit_operation_id),
    removed_at TEXT,
    PRIMARY KEY (apply_run_id, unit_id)
);
CREATE INDEX apply_proposals_run_label_idx
ON apply_proposals(apply_run_id, proposed_label, decision);
CREATE INDEX apply_proposals_active_probability_rank_idx
ON apply_proposals(apply_run_id, probability DESC, unit_id ASC)
WHERE removed_at IS NULL AND committed_annotation_event_id IS NULL;

CREATE TABLE saved_analyses (
    analysis_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (length(trim(name)) > 0),
    spec_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE VIEW current_annotations AS
SELECT latest.annotation_event_id,
       latest.observation_id,
       u.unit_id,
       latest.code_id,
       latest.value,
       latest.origin,
       latest.created_at,
       latest.classifier_fit_id
FROM (
    SELECT ae.*,
           ROW_NUMBER() OVER (
               PARTITION BY ae.observation_id, ae.code_id
               ORDER BY ae.annotation_event_id DESC
           ) AS row_number
    FROM annotation_events AS ae
    LEFT JOIN annotation_event_retractions AS aer
      ON aer.annotation_event_id = ae.annotation_event_id
    WHERE aer.annotation_event_id IS NULL
) AS latest
LEFT JOIN units AS u ON u.observation_id = latest.observation_id
WHERE latest.row_number = 1;
"""

def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


def _migrate_13_to_14(connection: sqlite3.Connection) -> None:
    """Add the Topic Model registry without touching existing project data."""
    connection.execute(
        """CREATE TABLE IF NOT EXISTS topic_models (
    topic_model_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    membership_artifact_id TEXT NOT NULL CHECK (length(trim(membership_artifact_id)) > 0),
    dominant_artifact_id TEXT NOT NULL CHECK (length(trim(dominant_artifact_id)) > 0),
    description_artifact_id TEXT,
    topic_labels_json TEXT NOT NULL DEFAULT '{}'
);"""
    )



def _migrate_14_to_15(connection: sqlite3.Connection) -> None:
    """Backfill unified IDs without discarding any legacy registration.

    Parent relationships are recorded only where legacy GeCo directly
    recorded numerical sources. Imported provider lineage is deliberately
    unresolved until a provider provenance reconciliation pass. Keeping legacy
    identity columns makes the transitional reader deterministic and reversible.
    """
    connection.execute("""CREATE TABLE representations (
        representation_id INTEGER PRIMARY KEY,
        legacy_kind TEXT NOT NULL CHECK (legacy_kind IN ('geometry', 'view')),
        legacy_id INTEGER NOT NULL,
        name TEXT NOT NULL,
        dimensions INTEGER CHECK (dimensions IS NULL OR dimensions > 0),
        analytic_enabled INTEGER NOT NULL CHECK (analytic_enabled IN (0, 1)),
        parent_representation_id INTEGER REFERENCES representations(representation_id),
        storage_kind TEXT NOT NULL CHECK (storage_kind IN ('local', 'external')),
        external_ref_json TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(legacy_kind, legacy_id),
        CHECK (parent_representation_id IS NULL OR parent_representation_id != representation_id)
    )""")
    connection.execute(
        "CREATE INDEX representations_parent_idx ON representations(parent_representation_id)"
    )
    connection.execute("""CREATE TABLE representation_legacy_refs (
        legacy_kind TEXT NOT NULL CHECK (legacy_kind IN ('geometry', 'view')),
        legacy_id INTEGER NOT NULL,
        representation_id INTEGER NOT NULL REFERENCES representations(representation_id) ON DELETE CASCADE,
        PRIMARY KEY (legacy_kind, legacy_id)
    )""")
    connection.execute(
        "CREATE INDEX representation_legacy_refs_target_idx "
        "ON representation_legacy_refs(representation_id)"
    )
    geometries = connection.execute(
        "SELECT geometry_id, name, dependency_names_json, storage_kind, "
        "external_ref_json, created_at FROM geometries ORDER BY geometry_id"
    ).fetchall()
    geometry_to_rep: dict[int, int] = {}
    name_to_geometry = {str(g["name"]): int(g["geometry_id"]) for g in geometries}
    for g in geometries:
        cursor = connection.execute(
            "INSERT INTO representations(legacy_kind, legacy_id, name, analytic_enabled, "
            "storage_kind, external_ref_json, created_at) VALUES ('geometry', ?, ?, 1, ?, ?, ?)",
            (int(g["geometry_id"]), str(g["name"]), str(g["storage_kind"]),
             g["external_ref_json"], g["created_at"]),
        )
        geometry_to_rep[int(g["geometry_id"])] = int(cursor.lastrowid)
        connection.execute(
            "INSERT INTO representation_legacy_refs VALUES ('geometry', ?, ?)",
            (int(g["geometry_id"]), int(cursor.lastrowid)),
        )
    for g in geometries:
        deps = json.loads(g["dependency_names_json"])
        if len(deps) == 1 and deps[0] in name_to_geometry:
            # Single numerical source is the only permissible parent edge.
            source_id = name_to_geometry[deps[0]]
            target_id = int(g["geometry_id"])
            if source_id != target_id:
                connection.execute(
                    "UPDATE representations SET parent_representation_id = ? "
                    "WHERE representation_id = ?",
                    (geometry_to_rep[source_id], geometry_to_rep[target_id]),
                )
    for v in connection.execute(
        "SELECT view_id, geometry_id, name, method, storage_kind, external_ref_json, "
        "created_at FROM views ORDER BY view_id"
    ).fetchall():
        parent_rep = geometry_to_rep[int(v["geometry_id"])]
        shared_rep = None
        if v["external_ref_json"] is not None:
            matches = [
                geometry_to_rep[int(g["geometry_id"])] for g in geometries
                if g["external_ref_json"] is not None
                and json.loads(g["external_ref_json"]) == json.loads(v["external_ref_json"])
            ]
            if len(set(matches)) == 1:
                shared_rep = matches[0]
        elif str(v["method"]).lower() == "identity":
            # Legacy native identity views display the same fitted geometry.
            shared_rep = parent_rep
        if shared_rep is None:
            cursor = connection.execute(
                "INSERT INTO representations(legacy_kind, legacy_id, name, dimensions, "
                "analytic_enabled, parent_representation_id, storage_kind, "
                "external_ref_json, created_at) "
                "VALUES ('view', ?, ?, 2, 0, ?, ?, ?, ?)",
                (int(v["view_id"]), str(v["name"]), parent_rep,
                 str(v["storage_kind"]), v["external_ref_json"], v["created_at"]),
            )
            shared_rep = int(cursor.lastrowid)
        else:
            connection.execute(
                "UPDATE representations SET dimensions = 2 "
                "WHERE representation_id = ? AND dimensions IS NULL",
                (shared_rep,),
            )
        connection.execute(
            "INSERT INTO representation_legacy_refs VALUES ('view', ?, ?)",
            (int(v["view_id"]), shared_rep),
        )


def _migrate_15_to_16(connection: sqlite3.Connection) -> None:
    """Install project-local saved-search metadata and compressed score storage."""
    for statement in _SAVED_SEARCH_SQL:
        connection.execute(statement)


def _migrate_16_to_17(connection: sqlite3.Connection) -> None:
    """Consolidate old named/session caches into project-wide query identities.

    Keep the most recent valid saved vector for a query/geometry. No provider
    artifacts are touched and migration runs in one transaction.
    """
    connection.execute("ALTER TABLE semantic_search_results RENAME TO semantic_search_results_legacy")
    for statement in _QUERY_SEARCH_SQL:
        connection.execute(statement)
    old_rows = connection.execute(
        "SELECT * FROM semantic_search_results_legacy "
        "ORDER BY created_at, result_id"
    ).fetchall()
    for row in old_rows:
        query = str(row["query"]).strip()
        if not query:
            continue
        connection.execute(
            "INSERT OR IGNORE INTO semantic_queries(query, created_at) VALUES (?, ?)",
            (query, row["created_at"]),
        )
        query_id = connection.execute(
            "SELECT query_id FROM semantic_queries WHERE query = ?", (query,),
        ).fetchone()[0]
        connection.execute(
            """INSERT INTO semantic_search_results
               (query_id, geometry_id, signature, unit_count, scores_blob, range_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(query_id, geometry_id) DO UPDATE SET
               signature=excluded.signature, unit_count=excluded.unit_count,
               scores_blob=excluded.scores_blob, range_json=excluded.range_json,
               created_at=excluded.created_at""",
            (query_id, row["geometry_id"], row["signature"], row["unit_count"],
             row["scores_blob"], row["range_json"], row["created_at"]),
        )
    connection.execute("DROP TABLE semantic_search_results_legacy")


def _migrate_17_to_18(connection: sqlite3.Connection) -> None:
    """Add persisted configuration-only exploratory analyses."""
    connection.execute("""
        CREATE TABLE saved_analyses (
            analysis_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE COLLATE NOCASE CHECK (length(trim(name)) > 0),
            spec_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)



def _migrate_20_to_21(connection: sqlite3.Connection) -> None:
    """Install bounded Scale recommendation rankings transactionally."""
    for statement in _SCALE_ACQUISITION_SQL:
        connection.execute(statement)


def _migrate_19_to_20(connection: sqlite3.Connection) -> None:
    """Add Scale model configuration and immutable fit records transactionally."""
    for statement in _SCALER_SCHEMA_SQL:
        connection.execute(statement)


def _migrate_18_to_19(connection: sqlite3.Connection) -> None:
    """Add typed Construct identities without rewriting any existing Code rows.

    Executed inside ensure_current_schema's write transaction. In particular,
    never use executescript() here: it can commit an in-progress transaction.
    """
    for statement in _CONSTRUCT_SCHEMA_SQL:
        connection.execute(statement)
    connection.execute(
        """INSERT INTO constructs(construct_id, type, created_at)
           SELECT code_id, 'code', created_at FROM codes
           WHERE NOT EXISTS (
               SELECT 1 FROM constructs WHERE constructs.construct_id = codes.code_id
           )"""
    )
    mismatch = connection.execute(
        """SELECT code_id FROM codes
           LEFT JOIN constructs ON constructs.construct_id = codes.code_id
           WHERE constructs.type IS NOT 'code'
           LIMIT 1"""
    ).fetchone()
    if mismatch is not None:
        raise RuntimeError("Existing Code identity conflicts with a Construct.")


_AGGREGATION_V22_TABLES = {
    "classifier_committees": """CREATE TABLE classifier_committees (
    committee_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    aggregation TEXT NOT NULL CHECK (length(trim(aggregation)) > 0),
    aggregation_hyperparameters_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(code_id, name)
)""",
    "classifier_committee_fits": """CREATE TABLE classifier_committee_fits (
    committee_fit_id INTEGER PRIMARY KEY,
    committee_id INTEGER NOT NULL REFERENCES classifier_committees(committee_id),
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    aggregation TEXT NOT NULL CHECK (length(trim(aggregation)) > 0),
    member_fit_ids_json TEXT NOT NULL,
    training_snapshot_json TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    created_at TEXT NOT NULL
)""",
    "apply_runs": """CREATE TABLE apply_runs (
    apply_run_id INTEGER PRIMARY KEY,
    code_id INTEGER NOT NULL REFERENCES codes(code_id),
    aggregation TEXT NOT NULL CHECK (length(trim(aggregation)) > 0),
    source_kind TEXT NOT NULL CHECK (source_kind IN ('classifier', 'committee')),
    source_id INTEGER NOT NULL,
    committee_fit_id INTEGER REFERENCES classifier_committee_fits(committee_fit_id),
    threshold REAL NOT NULL CHECK (threshold >= 0.0 AND threshold <= 1.0),
    eligibility TEXT NOT NULL CHECK (eligibility IN ('unreviewed')),
    status TEXT NOT NULL CHECK (status IN ('draft', 'committed', 'discarded')),
    created_at TEXT NOT NULL,
    committed_at TEXT,
    discarded_at TEXT
)""",
}


def _migrate_21_to_22(connection: sqlite3.Connection) -> None:
    """Rebuild aggregation parents without cascading deletion of children."""
    for table, ddl in _AGGREGATION_V22_TABLES.items():
        temporary = f"{table}_v22"
        connection.execute(ddl.replace(f"CREATE TABLE {table} (",
                                       f"CREATE TABLE {temporary} (", 1))
        columns = ", ".join(row["name"] for row in
                            connection.execute(f"PRAGMA table_info({table})"))
        connection.execute(f"INSERT INTO {temporary} ({columns}) SELECT {columns} FROM {table}")
        connection.execute(f"DROP TABLE {table}")
        connection.execute(f"ALTER TABLE {temporary} RENAME TO {table}")
    connection.execute(
        "CREATE INDEX classifier_committee_fits_committee_code_idx "
        "ON classifier_committee_fits(committee_id, code_id, committee_fit_id)"
    )


# Keep _QUERY_SEARCH_SQL unchanged for the historical 16 -> 17 migration.
_TYPED_SEARCH_SQL = (
    """CREATE TABLE semantic_search_results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        query_id INTEGER NOT NULL REFERENCES semantic_queries(query_id) ON DELETE CASCADE,
        method TEXT NOT NULL DEFAULT 'cosine' CHECK (method IN ('cosine', 'rerank')),
        geometry_id INTEGER,
        model_id TEXT,
        signature TEXT NOT NULL,
        unit_count INTEGER NOT NULL,
        scores_blob BLOB NOT NULL,
        coverage_blob BLOB,
        scored_count INTEGER,
        provenance_json TEXT,
        range_json TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(query_id, geometry_id),
        CHECK ((method='cosine' AND geometry_id IS NOT NULL AND model_id IS NULL
                AND coverage_blob IS NULL AND scored_count IS NULL AND provenance_json IS NULL)
            OR (method='rerank' AND geometry_id IS NULL AND model_id IS NOT NULL
                AND length(trim(model_id)) > 0 AND coverage_blob IS NOT NULL
                AND scored_count IS NOT NULL AND scored_count BETWEEN 1 AND unit_count
                AND provenance_json IS NOT NULL))
    )""",
    "CREATE INDEX semantic_search_results_geometry_idx ON semantic_search_results(geometry_id)",
    """CREATE UNIQUE INDEX semantic_search_results_model_idx
       ON semantic_search_results(query_id, model_id) WHERE method='rerank'""",
)


def _migrate_22_to_23(connection: sqlite3.Connection) -> None:
    """Preserve cosine identities and score bytes; add typed partial results."""
    query_columns = {r["name"] for r in connection.execute("PRAGMA table_info(semantic_queries)")}
    if "cosine_registered" not in query_columns:
        connection.execute(
            "ALTER TABLE semantic_queries ADD COLUMN cosine_registered INTEGER NOT NULL "
            "DEFAULT 1 CHECK (cosine_registered IN (0, 1))"
        )
    if "cosine_generation" not in query_columns:
        connection.execute(
            "ALTER TABLE semantic_queries ADD COLUMN cosine_generation INTEGER NOT NULL DEFAULT 0"
        )
    columns = {r["name"] for r in connection.execute("PRAGMA table_info(semantic_search_results)")}
    # Tests that simulate historical schemas may retain unrelated current tables.
    if "method" not in columns:
        sequence = connection.execute(
            "SELECT seq FROM sqlite_sequence WHERE name='semantic_search_results'"
        ).fetchone()
        connection.execute("ALTER TABLE semantic_search_results RENAME TO semantic_search_results_v22")
        connection.execute("DROP INDEX semantic_search_results_geometry_idx")
        for statement in _TYPED_SEARCH_SQL:
            connection.execute(statement)
        connection.execute("""INSERT INTO semantic_search_results
            (result_id, query_id, geometry_id, signature, unit_count, scores_blob, range_json, created_at)
            SELECT result_id, query_id, geometry_id, signature, unit_count, scores_blob, range_json, created_at
            FROM semantic_search_results_v22""")
        connection.execute("DROP TABLE semantic_search_results_v22")
        if sequence is not None:
            connection.execute(
                "UPDATE sqlite_sequence SET seq=max(seq, ?) WHERE name='semantic_search_results'",
                (sequence[0],),
            )
            connection.execute(
                "INSERT INTO sqlite_sequence(name, seq) SELECT 'semantic_search_results', ? "
                "WHERE NOT EXISTS (SELECT 1 FROM sqlite_sequence WHERE name='semantic_search_results')",
                (sequence[0],),
            )
    connection.execute("""CREATE TABLE IF NOT EXISTS semantic_search_revisions (
        singleton INTEGER PRIMARY KEY CHECK (singleton=1),
        source_revision INTEGER NOT NULL DEFAULT 0,
        result_revision INTEGER NOT NULL DEFAULT 0
    )""")
    connection.execute("INSERT OR IGNORE INTO semantic_search_revisions(singleton) VALUES (1)")
    # Local atomic texts are immutable via ordinary APIs, including linked
    # projects. A revision detects direct edits without reading all texts.
    for suffix, event in (
        ("insert", "INSERT"), ("delete", "DELETE"),
        ("update", "UPDATE OF row_position, unit_id, user_key_json, text, observation_id"),
    ):
        connection.execute(f"""CREATE TRIGGER IF NOT EXISTS semantic_source_{suffix}
            AFTER {event} ON units BEGIN
                UPDATE semantic_search_revisions SET source_revision=source_revision+1;
            END""")
    for suffix, event, row in (
        ("insert", "INSERT", "NEW"), ("delete", "DELETE", "OLD"), ("update", "UPDATE", "NEW"),
    ):
        connection.execute(f"""CREATE TRIGGER IF NOT EXISTS semantic_rerank_{suffix}
            AFTER {event} ON semantic_search_results WHEN {row}.method='rerank' BEGIN
                UPDATE semantic_search_revisions SET result_revision=result_revision+1;
            END""")
    connection.execute("""CREATE TRIGGER IF NOT EXISTS semantic_query_delete
        AFTER DELETE ON semantic_queries BEGIN
            UPDATE semantic_search_revisions SET result_revision=result_revision+1;
        END""")


# Each forward step is a fixed historical change, not a rewrite of old schemas.
# Add a new entry whenever SCHEMA_VERSION increases.
_MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {
    13: _migrate_13_to_14,
    14: _migrate_14_to_15,
    15: _migrate_15_to_16,
    16: _migrate_16_to_17,
    17: _migrate_17_to_18,
    18: _migrate_18_to_19,
    19: _migrate_19_to_20,
    20: _migrate_20_to_21,
    21: _migrate_21_to_22,
    22: _migrate_22_to_23,
}


class ProjectDatabase:
    """Thin SQLite access layer for one GeCo project."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open, transact with, and explicitly close a SQLite connection.

        ``sqlite3.Connection`` commits or rolls back when used as a context
        manager, but it does *not* close itself. Explicit closure matters on
        Windows, where an open handle prevents failed project directories from
        being removed.
        """
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
        except BaseException:
            connection.rollback()
            raise
        else:
            connection.commit()
        finally:
            connection.close()

    def initialize(
        self,
        *,
        modality: str,
        text_column: str,
        key_columns: Sequence[str],
        metadata_columns: Sequence[str],
        external_backed: bool = False,
    ) -> None:
        """Create the schema and project metadata."""
        with self.connect() as connection:
            connection.executescript(_SCHEMA)
            for statement in _QUERY_SEARCH_SQL:
                connection.execute(statement)
            _migrate_22_to_23(connection)
            for statement in _CONSTRUCT_SCHEMA_SQL:
                connection.execute(statement)
            for statement in _SCALER_SCHEMA_SQL:
                connection.execute(statement)
            for statement in _SCALE_ACQUISITION_SQL:
                connection.execute(statement)
            connection.execute(
                """
                INSERT INTO project (
                    project_id, schema_version, created_at, modality,
                    text_column, key_columns_json, metadata_columns_json, external_backed
                ) VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    SCHEMA_VERSION,
                    utc_now(),
                    modality,
                    text_column,
                    json.dumps(list(key_columns)),
                    json.dumps(list(metadata_columns)),
                    int(bool(external_backed)),
                ),
            )
            connection.executemany(
                "INSERT INTO hierarchy_levels(level_index, column_name) VALUES (?, ?)",
                enumerate(key_columns),
            )
            now = utc_now()
            connection.execute(
                """
                INSERT INTO sessions(title, created_at, last_active_at, state_json)
                VALUES (?, ?, ?, '{}')
                """,
                ("Default session", now, now),
            )

    def ensure_current_schema(self) -> None:
        """Apply sequential forward migrations on project open, if necessary.

        An already-current database takes the read-only fast path. For an old
        schema, acquire SQLite's write lock and recheck the version, so two
        processes opening the same project cannot race the migration.
        DDL and each schema_version update commit together or roll back.
        """
        with self.connect() as connection:
            row = connection.execute(
                "SELECT schema_version FROM project WHERE project_id = 1"
            ).fetchone()
            if row is None:
                raise RuntimeError("Project metadata is missing.")
            version = int(row["schema_version"])
            if version == SCHEMA_VERSION:
                return
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"This GeCo build supports project schema {SCHEMA_VERSION}, but "
                    f"the workspace uses newer schema {version}. Open it with a "
                    "compatible newer GeCo version."
                )

            # Foreign key enforcement must be changed outside the transaction.
            connection.execute("PRAGMA foreign_keys = OFF")
            try:
                connection.execute("BEGIN IMMEDIATE")
                # A concurrent opener may already have upgraded while we waited.
                row = connection.execute(
                    "SELECT schema_version FROM project WHERE project_id = 1"
                ).fetchone()
                if row is None:
                    raise RuntimeError("Project metadata is missing.")
                version = int(row["schema_version"])
                while version < SCHEMA_VERSION:
                    upgrade = _MIGRATIONS.get(version)
                    if upgrade is None:
                        raise RuntimeError(
                            f"No supported GeCo schema migration from version {version} "
                            f"to {SCHEMA_VERSION}. The workspace was not modified."
                        )
                    upgrade(connection)
                    updated = connection.execute(
                        """
                        UPDATE project SET schema_version = ?
                        WHERE project_id = 1 AND schema_version = ?
                        """,
                        (version + 1, version),
                    )
                    if updated.rowcount != 1:
                        raise RuntimeError("Project schema version changed during migration.")
                    version += 1
                if version > SCHEMA_VERSION:
                    raise RuntimeError(
                        f"This GeCo build supports schema {SCHEMA_VERSION}, "
                        f"but the workspace uses newer schema {version}."
                    )
                violations = connection.execute("PRAGMA foreign_key_check").fetchall()
                if violations:
                    raise RuntimeError(f"Foreign key violations during migration: {violations!r}")
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
            finally:
                connection.execute("PRAGMA foreign_keys = ON")
                if connection.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
                    raise RuntimeError("Could not restore foreign key enforcement.")


    def ensure_recommendation_indexes(self) -> None:
        """Install additive ranking indexes in already supported schema-13 databases.

        Index definitions also live in _SCHEMA for newly created projects. Existing
        same-schema projects can gain them idempotently without replacing user data
        or invoking a general project-file migration. A first open may take longer
        while SQLite builds each B-tree; repeated opens do not rebuild it.
        """
        with self.connect() as connection:
            # Existing workspaces gain the covering group-membership lookup index
            # without a schema-version bump. Fresh workspaces create it in _SCHEMA.
            connection.execute(
                "CREATE INDEX IF NOT EXISTS unit_groups_group_unit_idx "
                "ON unit_groups(level_index, group_id, unit_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS navigation_random_cursor_idx "
                "ON navigation_events(session_id, active_code_id, event_index DESC) "
                "WHERE navigation_method = 'focus_random'"
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS apply_proposals_active_probability_rank_idx
                ON apply_proposals(apply_run_id, probability DESC, unit_id ASC)
                WHERE removed_at IS NULL AND committed_annotation_event_id IS NULL
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS classifier_predictions_probability_rank_idx
                ON classifier_predictions(classifier_fit_id, probability, observation_id)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS classifier_predictions_probability_desc_rank_idx
                ON classifier_predictions(classifier_fit_id, probability DESC, observation_id ASC)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS classifier_predictions_uncertainty_rank_idx
                ON classifier_predictions(classifier_fit_id, uncertainty DESC, observation_id ASC)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS classifier_atomic_prediction_coverage (
                    classifier_fit_id INTEGER PRIMARY KEY REFERENCES classifier_fits(classifier_fit_id),
                    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS annotation_events_code_revision_idx
                ON annotation_events(code_id, annotation_event_id)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS teaching_examples_code_revision_idx
                ON teaching_examples(code_id, updated_at)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS annotation_event_retractions_revision_idx
                ON annotation_event_retractions(commit_operation_id)
                """
            )
            # Backfill retained fits from existing schema-13 workspaces once.
            # Normal fit and extension writes update this count in their own
            # transaction; subsequent project opens do not rescan predictions.
            connection.execute(
                """
                INSERT INTO classifier_atomic_prediction_coverage(
                    classifier_fit_id, prediction_count
                )
                SELECT cf.classifier_fit_id,
                       (SELECT COUNT(*)
                        FROM classifier_predictions AS cp
                        JOIN units AS u ON u.observation_id = cp.observation_id
                        WHERE cp.classifier_fit_id = cf.classifier_fit_id)
                FROM classifier_fits AS cf
                WHERE cf.artifact_path != ''
                  AND NOT EXISTS (
                      SELECT 1 FROM classifier_atomic_prediction_coverage AS capc
                      WHERE capc.classifier_fit_id = cf.classifier_fit_id
                  )
                """
            )

            # Phase 1C: older schema-13 projects also need learned committee rankings.
            for name, columns in (
                ("classifier_committee_predictions_probability_rank_idx",
                 "committee_fit_id, probability, observation_id"),
                ("classifier_committee_predictions_probability_desc_rank_idx",
                 "committee_fit_id, probability DESC, observation_id ASC"),
                ("classifier_committee_predictions_uncertainty_rank_idx",
                 "committee_fit_id, uncertainty DESC, observation_id ASC"),
            ):
                connection.execute(
                    f"CREATE INDEX IF NOT EXISTS {name} "
                    f"ON classifier_committee_predictions({columns})"
                )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS classifier_committee_atomic_prediction_coverage (
                    committee_fit_id INTEGER PRIMARY KEY
                        REFERENCES classifier_committee_fits(committee_fit_id) ON DELETE CASCADE,
                    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0)
                )
                """
            )
            # Backfill only retained learned fits, once. Reopening does not rescan.
            connection.execute(
                """
                INSERT INTO classifier_committee_atomic_prediction_coverage(
                    committee_fit_id, prediction_count
                )
                SELECT ccf.committee_fit_id,
                       (SELECT COUNT(*)
                        FROM classifier_committee_predictions AS ccp
                        JOIN units AS u ON u.observation_id = ccp.observation_id
                        WHERE ccp.committee_fit_id = ccf.committee_fit_id)
                FROM classifier_committee_fits AS ccf
                WHERE NOT EXISTS (
                    SELECT 1 FROM classifier_committee_atomic_prediction_coverage AS capc
                    WHERE capc.committee_fit_id = ccf.committee_fit_id
                )
                """
            )

            # Phase 1C-B: selected-committee prepared ranking caches.
            # These are additive tables on an already-supported schema-13 project.
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prepared_committee_rankings (
                    committee_id INTEGER PRIMARY KEY REFERENCES classifier_committees(committee_id),
                    aggregation TEXT NOT NULL,
                    committee_updated_at TEXT NOT NULL,
                    member_fit_ids_json TEXT NOT NULL,
                    prediction_count INTEGER NOT NULL CHECK (prediction_count >= 0),
                    prepared_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prepared_committee_scores (
                    committee_id INTEGER NOT NULL
                        REFERENCES prepared_committee_rankings(committee_id) ON DELETE CASCADE,
                    observation_id INTEGER NOT NULL REFERENCES observations(observation_id),
                    probability REAL,
                    uncertainty REAL,
                    disagreement REAL NOT NULL,
                    PRIMARY KEY (committee_id, observation_id)
                )
                """
            )
            for name, columns in (
                ("prepared_committee_probability_asc_idx",
                 "committee_id, probability, observation_id"),
                ("prepared_committee_probability_desc_idx",
                 "committee_id, probability DESC, observation_id ASC"),
                ("prepared_committee_uncertainty_idx",
                 "committee_id, uncertainty DESC, observation_id ASC"),
                ("prepared_committee_disagreement_idx",
                 "committee_id, disagreement DESC, observation_id ASC"),
            ):
                connection.execute(
                    f"CREATE INDEX IF NOT EXISTS {name} "
                    f"ON prepared_committee_scores({columns})"
                )

    def recommendation_revision(self, code_id: int) -> tuple[int, str, int]:
        """Cheap cross-connection revision for exactly checking snapshot only on change.

        Annotation IDs increase monotonically; teaching status changes update
        updated_at; apply retractions may change effective historical assignments.
        The append-only retraction row count advances even when an older Apply\n        operation is undone after a newer one; it is deliberately project-wide.
        """
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT
                  COALESCE((
                    SELECT MAX(annotation_event_id) FROM annotation_events
                    WHERE code_id = ?
                  ), 0) AS annotation_revision,
                  COALESCE((
                    SELECT MAX(updated_at) FROM teaching_examples
                    WHERE code_id = ?
                  ), '') AS teaching_revision,
                  COALESCE((
                    SELECT COUNT(*) FROM annotation_event_retractions
                  ), 0) AS retraction_revision
                """,
                (int(code_id), int(code_id)),
            ).fetchone()
        return (
            int(row["annotation_revision"]),
            str(row["teaching_revision"]),
            int(row["retraction_revision"]),
        )

    def has_missing_atomic_classifier_predictions(self, classifier_fit_id: int) -> bool:
        """Constant-size coverage check against an atomic fit prediction count.

        Atomic rows are append-only and row_position is contiguous from zero.
        Every fit and extension refreshes this count atomically alongside scores;
        the count cannot match the unit universe if an atomic score is missing.
        """
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT (
                    COALESCE((
                        SELECT prediction_count
                        FROM classifier_atomic_prediction_coverage
                        WHERE classifier_fit_id = ?
                    ), -1) !=
                    COALESCE((SELECT MAX(row_position) + 1 FROM units), 0)
                ) AS missing
                """,
                (int(classifier_fit_id),),
            ).fetchone()
        return bool(row["missing"])

    def import_dataframe(
        self,
        data: pd.DataFrame,
        *,
        key_columns: Sequence[str],
        text_column: str,
        metadata_columns: Sequence[str],
        external_backed: bool = False,
    ) -> None:
        """Import rows and construct first-seen integer group indices."""
        group_id_counter = 0
        group_lookup: dict[tuple[int, int | None, str], int] = {}
        child_positions: dict[tuple[int, int | None], int] = {}

        with self.connect() as connection:
            for row_position, (_, row) in enumerate(data.iterrows()):
                unit_id = row_position + 1
                user_key = {column: _json_value(row[column]) for column in key_columns}
                metadata = {column: _json_value(row[column]) for column in metadata_columns}
                text_value = str(row[text_column])
                connection.execute(
                    "INSERT INTO observations(observation_id, kind, text, created_at) "
                    "VALUES (?, 'atomic', ?, ?)",
                    (unit_id, text_value, utc_now()),
                )
                connection.execute(
                    """
                    INSERT INTO units(
                        unit_id, observation_id, row_position, text, user_key_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        unit_id,
                        unit_id,
                        row_position,
                        text_value,
                        json.dumps(user_key, ensure_ascii=False),
                        json.dumps(metadata, ensure_ascii=False),
                    ),
                )

                parent_group_id: int | None = None
                for level_index, column in enumerate(key_columns):
                    value_json = json.dumps(_json_value(row[column]), ensure_ascii=False)
                    lookup_key = (level_index, parent_group_id, value_json)
                    group_id = group_lookup.get(lookup_key)
                    if group_id is None:
                        group_id_counter += 1
                        group_id = group_id_counter
                        group_lookup[lookup_key] = group_id
                        position_key = (level_index, parent_group_id)
                        position = child_positions.get(position_key, 0)
                        child_positions[position_key] = position + 1
                        connection.execute(
                            """
                            INSERT INTO groups(
                                group_id, level_index, parent_group_id,
                                position_within_parent, user_value_json
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                group_id,
                                level_index,
                                parent_group_id,
                                position,
                                value_json,
                            ),
                        )
                    connection.execute(
                        """
                        INSERT INTO unit_groups(unit_id, level_index, group_id)
                        VALUES (?, ?, ?)
                        """,
                        (unit_id, level_index, group_id),
                    )
                    parent_group_id = group_id

    def append_dataframe(
        self,
        data: pd.DataFrame,
        *,
        key_columns: Sequence[str],
        text_column: str,
        metadata_columns: Sequence[str],
        geometry_artifacts: Mapping[int, tuple[str, bool]],
        view_artifacts: Mapping[int, str],
    ) -> list[dict[str, int]]:
        """Append atomic rows and atomically switch matrix/view artifact pointers.

        The numerical artifacts are written before this transaction begins. If the
        relational append fails, SQLite rolls back and the project continues to
        reference its previous artifacts; newly written files are merely orphaned.
        """
        if data.empty:
            return []

        with self.connect() as connection:
            existing_key_rows = connection.execute(
                "SELECT user_key_json FROM units"
            ).fetchall()
            existing_keys = {str(row["user_key_json"]) for row in existing_key_rows}

            incoming_keys: list[str] = []
            incoming_key_set: set[str] = set()
            for _, row in data.iterrows():
                user_key = {column: _json_value(row[column]) for column in key_columns}
                serialized = json.dumps(user_key, ensure_ascii=False)
                if serialized in existing_keys:
                    raise ValueError(
                        "Incremental ingestion would duplicate an existing key: "
                        f"{user_key}"
                    )
                if serialized in incoming_key_set:
                    raise ValueError(
                        "Incremental ingestion contains duplicate keys: "
                        f"{user_key}"
                    )
                incoming_keys.append(serialized)
                incoming_key_set.add(serialized)

            counters = connection.execute(
                """
                SELECT
                    COALESCE((SELECT MAX(unit_id) FROM units), 0) AS max_unit_id,
                    COALESCE((SELECT MAX(observation_id) FROM observations), 0)
                        AS max_observation_id,
                    COALESCE((SELECT MAX(row_position) FROM units), -1) AS max_row_position,
                    COALESCE((SELECT MAX(group_id) FROM groups), 0) AS max_group_id
                """
            ).fetchone()
            if counters is None:
                raise RuntimeError("Could not initialize append counters.")
            max_unit_id = int(counters["max_unit_id"])
            max_observation_id = int(counters["max_observation_id"])
            max_row_position = int(counters["max_row_position"])
            group_id_counter = int(counters["max_group_id"])

            group_rows = connection.execute(
                """
                SELECT group_id, level_index, parent_group_id,
                       position_within_parent, user_value_json
                FROM groups
                ORDER BY group_id
                """
            ).fetchall()
            group_lookup: dict[tuple[int, int | None, str], int] = {}
            child_positions: dict[tuple[int, int | None], int] = {}
            for group in group_rows:
                level_index = int(group["level_index"])
                parent_group_id = (
                    int(group["parent_group_id"])
                    if group["parent_group_id"] is not None
                    else None
                )
                group_lookup[
                    (level_index, parent_group_id, str(group["user_value_json"]))
                ] = int(group["group_id"])
                position_key = (level_index, parent_group_id)
                child_positions[position_key] = max(
                    child_positions.get(position_key, 0),
                    int(group["position_within_parent"]) + 1,
                )

            appended: list[dict[str, int]] = []
            for offset, (_, row) in enumerate(data.iterrows(), start=1):
                unit_id = max_unit_id + offset
                observation_id = max_observation_id + offset
                row_position = max_row_position + offset
                user_key_json = incoming_keys[offset - 1]
                metadata = {
                    column: _json_value(row[column]) for column in metadata_columns
                }
                text_value = str(row[text_column])
                connection.execute(
                    "INSERT INTO observations(observation_id, kind, text, created_at) "
                    "VALUES (?, 'atomic', ?, ?)",
                    (observation_id, text_value, utc_now()),
                )
                connection.execute(
                    """
                    INSERT INTO units(
                        unit_id, observation_id, row_position, text,
                        user_key_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        unit_id,
                        observation_id,
                        row_position,
                        text_value,
                        user_key_json,
                        json.dumps(metadata, ensure_ascii=False),
                    ),
                )

                parent_group_id: int | None = None
                for level_index, column in enumerate(key_columns):
                    value_json = json.dumps(_json_value(row[column]), ensure_ascii=False)
                    lookup_key = (level_index, parent_group_id, value_json)
                    group_id = group_lookup.get(lookup_key)
                    if group_id is None:
                        group_id_counter += 1
                        group_id = group_id_counter
                        group_lookup[lookup_key] = group_id
                        position_key = (level_index, parent_group_id)
                        position = child_positions.get(position_key, 0)
                        child_positions[position_key] = position + 1
                        connection.execute(
                            """
                            INSERT INTO groups(
                                group_id, level_index, parent_group_id,
                                position_within_parent, user_value_json
                            ) VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                group_id,
                                level_index,
                                parent_group_id,
                                position,
                                value_json,
                            ),
                        )
                    connection.execute(
                        """
                        INSERT INTO unit_groups(unit_id, level_index, group_id)
                        VALUES (?, ?, ?)
                        """,
                        (unit_id, level_index, group_id),
                    )
                    parent_group_id = group_id

                appended.append(
                    {
                        "unit_id": unit_id,
                        "observation_id": observation_id,
                        "row_position": row_position,
                    }
                )

            for geometry_id, (artifact_path, matrix_sparse) in geometry_artifacts.items():
                cursor = connection.execute(
                    """
                    UPDATE geometries
                    SET matrix_path = ?, matrix_sparse = ?
                    WHERE geometry_id = ?
                    """,
                    (str(artifact_path), int(bool(matrix_sparse)), int(geometry_id)),
                )
                if cursor.rowcount != 1:
                    raise KeyError(f"Unknown geometry_id: {geometry_id}")

            for view_id, artifact_path in view_artifacts.items():
                cursor = connection.execute(
                    "UPDATE views SET artifact_path = ? WHERE view_id = ?",
                    (str(artifact_path), int(view_id)),
                )
                if cursor.rowcount != 1:
                    raise KeyError(f"Unknown view_id: {view_id}")

            return appended

    def register_geometry(
        self,
        *,
        name: str,
        class_name: str,
        modality: str,
        public: bool,
        config: dict[str, Any],
        dependency_names: Iterable[str],
        matrix_path: str,
        matrix_sparse: bool,
        state_path: str | None,
        supports_query: bool,
        supports_text_transform: bool,
        storage_kind: str = "local",
        external_ref: Any | None = None,
        analytic_enabled: bool = True,
    ) -> int:
        """Register a local or externally backed geometry and return its ID.

        A second legacy alias for the same artifact may grant analytic
        eligibility, but must never revoke it from the existing identity.
        Only the explicit eligibility operation can demote an artifact.
        """
        if storage_kind not in {"local", "external"}:
            raise ValueError("storage_kind must be 'local' or 'external'")
        deps = list(dependency_names)
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO geometries(
                    name, class_name, modality, public, config_json,
                    dependency_names_json, matrix_path, matrix_sparse,
                    state_path, supports_query, supports_text_transform, storage_kind, external_ref_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name,
                    class_name,
                    modality,
                    int(public),
                    json.dumps(config, sort_keys=True),
                    json.dumps(deps),
                    matrix_path,
                    int(matrix_sparse),
                    state_path,
                    int(supports_query),
                    int(supports_text_transform),
                    storage_kind,
                    (json.dumps(external_ref) if external_ref is not None else None),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a geometry ID.")
            geometry_id = int(cursor.lastrowid)
            parent = None
            if len(deps) == 1:
                parent_row = connection.execute(
                    "SELECT r.representation_id FROM representations r "
                    "JOIN geometries g ON r.legacy_kind='geometry' "
                    "AND r.legacy_id=g.geometry_id WHERE g.name=?",
                    (deps[0],),
                ).fetchone()
                if parent_row is not None:
                    parent = int(parent_row["representation_id"])
            ref_json = json.dumps(external_ref) if external_ref is not None else None
            shared = None
            if storage_kind == "external" and ref_json is not None:
                matches = connection.execute(
                    "SELECT representation_id FROM representations "
                    "WHERE storage_kind='external' AND external_ref_json=?",
                    (ref_json,),
                ).fetchall()
                if len(matches) == 1:
                    shared = int(matches[0]["representation_id"])
            if shared is not None:
                connection.execute(
                    "UPDATE representations SET legacy_kind='geometry', legacy_id=?, "
                    "name=?, analytic_enabled=MAX(analytic_enabled, ?) "
                    "WHERE representation_id=?",
                    (geometry_id, name, int(bool(analytic_enabled)), shared),
                )
                rep_id = shared
            else:
                result = connection.execute(
                    "INSERT INTO representations(legacy_kind, legacy_id, name, "
                    "analytic_enabled, parent_representation_id, storage_kind, "
                    "external_ref_json, created_at) "
                    "VALUES ('geometry', ?, ?, ?, ?, ?, ?, ?)",
                    (geometry_id, name, int(bool(analytic_enabled)), parent,
                     storage_kind, ref_json, utc_now()),
                )
                rep_id = int(result.lastrowid)
            connection.execute(
                "INSERT INTO representation_legacy_refs VALUES ('geometry', ?, ?)",
                (geometry_id, rep_id),
            )
            return geometry_id

    def register_view(
        self,
        *,
        geometry_id: int,
        name: str,
        method: str,
        parameters: dict[str, Any],
        artifact_path: str,
        state_path: str | None = None,
        supports_transform: bool = False,
        storage_kind: str = "local",
        external_ref: Any | None = None,
        expected_geometry: tuple[Any, ...] | None = None,
    ) -> int:
        """Register a local or externally backed two-dimensional view."""
        if storage_kind not in {"local", "external"}:
            raise ValueError("storage_kind must be 'local' or 'external'")
        with self.connect() as connection:
            if expected_geometry is not None:
                connection.execute("BEGIN IMMEDIATE")
                source = connection.execute(
                    "SELECT created_at, matrix_path, state_path FROM geometries WHERE geometry_id=?",
                    (int(geometry_id),),
                ).fetchone()
                if source is None or tuple(source) != expected_geometry:
                    raise ValueError("Source geometry changed; recreate the view.")
            cursor = connection.execute(
                """
                INSERT INTO views(
                    geometry_id, name, method, parameters_json,
                    artifact_path, state_path, supports_transform, storage_kind,
                    external_ref_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    geometry_id,
                    name,
                    method,
                    json.dumps(parameters, sort_keys=True),
                    artifact_path,
                    state_path,
                    int(supports_transform),
                    storage_kind,
                    (json.dumps(external_ref) if external_ref is not None else None),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a view ID.")
            view_id = int(cursor.lastrowid)
            parent = connection.execute(
                "SELECT representation_id FROM representations "
                "WHERE legacy_kind='geometry' AND legacy_id=?",
                (int(geometry_id),),
            ).fetchone()
            if parent is None:
                raise RuntimeError("Cannot register a view without its analytic parent.")
            parent_id = int(parent["representation_id"])
            ref_json = json.dumps(external_ref) if external_ref is not None else None
            shared = None
            if storage_kind == "external" and ref_json is not None:
                matches = connection.execute(
                    "SELECT representation_id FROM representations "
                    "WHERE storage_kind='external' AND external_ref_json=?",
                    (ref_json,),
                ).fetchall()
                if len(matches) == 1:
                    shared = int(matches[0]["representation_id"])
            elif method.lower() == "identity":
                shared = parent_id
            if shared is not None:
                connection.execute(
                    "UPDATE representations SET dimensions=2 "
                    "WHERE representation_id=? AND dimensions IS NULL",
                    (shared,),
                )
                rep_id = shared
            else:
                result = connection.execute(
                    "INSERT INTO representations(legacy_kind, legacy_id, name, dimensions, "
                    "analytic_enabled, parent_representation_id, storage_kind, "
                    "external_ref_json, created_at) "
                    "VALUES ('view', ?, ?, 2, 0, ?, ?, ?, ?)",
                    (view_id, name, parent_id, storage_kind, ref_json, utc_now()),
                )
                rep_id = int(result.lastrowid)
            connection.execute(
                "INSERT INTO representation_legacy_refs VALUES ('view', ?, ?)",
                (view_id, rep_id),
            )
            return view_id


    def register_topic_model(
        self,
        *,
        name: str,
        membership_artifact_id: str,
        dominant_artifact_id: str,
        description_artifact_id: str | None = None,
        topic_labels: Mapping[str, str] | None = None,
        if_exists: str = "error",
    ) -> int:
        """Register TeAL artifact IDs; preserve user labels on idempotent reuse.

        Numerical matrices, argmax tables and topic descriptions remain TeAL
        artifacts. No provider calls or scientific data are stored in SQLite.
        """
        if if_exists not in {"error", "reuse"}:
            raise ValueError("if_exists must be 'error' or 'reuse'")
        identity = (
            membership_artifact_id, dominant_artifact_id, description_artifact_id
        )
        with self.connect() as connection:
            existing = connection.execute(
                "SELECT * FROM topic_models WHERE name = ?", (name,)
            ).fetchone()
            if existing is not None:
                if if_exists == "reuse":
                    current = (
                        existing["membership_artifact_id"],
                        existing["dominant_artifact_id"],
                        existing["description_artifact_id"],
                    )
                    if current == identity:
                        return int(existing["topic_model_id"])
                    raise ValueError(
                        f"Topic Model {name!r} already exists with a different artifact registration."
                    )
                raise ValueError(f"Topic Model {name!r} is already registered.")

            cursor = connection.execute(
                """
                INSERT INTO topic_models (
                    name, membership_artifact_id, dominant_artifact_id,
                    description_artifact_id, topic_labels_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    name, membership_artifact_id, dominant_artifact_id,
                    description_artifact_id, json.dumps(dict(topic_labels or {})),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a Topic Model ID.")
            return int(cursor.lastrowid)

    def list_topic_models(self) -> list[dict[str, Any]]:
        """List GeCo-owned Topic Model metadata, without fetching artifacts."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM topic_models ORDER BY topic_model_id"
            ).fetchall()
        return [_topic_model_row(row) for row in rows]

    def get_topic_model(self, topic_model_id: int) -> dict[str, Any]:
        """Read one model registration by its stable local ID."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM topic_models WHERE topic_model_id = ?",
                (topic_model_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown Topic Model ID: {topic_model_id}")
        return _topic_model_row(row)

    def get_topic_model_by_name(self, name: str) -> dict[str, Any]:
        """Read one model registration by local name."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM topic_models WHERE name = ?", (name,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown Topic Model name: {name!r}")
        return _topic_model_row(row)

    def rename_topic_model(self, topic_model_id: int, name: str) -> None:
        """Rename a local model without modifying provider artifacts."""
        with self.connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM topic_models WHERE topic_model_id = ?",
                (topic_model_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown Topic Model ID: {topic_model_id}")
            connection.execute(
                "UPDATE topic_models SET name = ? WHERE topic_model_id = ?",
                (name, topic_model_id),
            )

    def rename_topic(self, topic_model_id: int, component_id: str, name: str) -> None:
        """Save a label override under its original TeAL feature identifier."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT topic_labels_json FROM topic_models WHERE topic_model_id = ?",
                (topic_model_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown Topic Model ID: {topic_model_id}")
            labels = json.loads(row["topic_labels_json"])
            labels[component_id] = name
            connection.execute(
                "UPDATE topic_models SET topic_labels_json = ? WHERE topic_model_id = ?",
                (json.dumps(labels, sort_keys=True), topic_model_id),
            )

    def list_representations(self) -> list[dict[str, Any]]:
        """Unified numerical registry; IDs are independent of legacy view/geometry IDs."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM representations ORDER BY representation_id"
            ).fetchall()
        return [self._representation_row(row) for row in rows]

    @staticmethod
    def _representation_row(row: sqlite3.Row) -> dict[str, Any]:
        value = dict(row)
        value["representation_id"] = int(value["representation_id"])
        value["legacy_id"] = int(value["legacy_id"])
        value["analytic_enabled"] = bool(value["analytic_enabled"])
        if value["parent_representation_id"] is not None:
            value["parent_representation_id"] = int(value["parent_representation_id"])
        if value["dimensions"] is not None:
            value["dimensions"] = int(value["dimensions"])
        value["external_ref"] = (
            json.loads(value.pop("external_ref_json"))
            if value["external_ref_json"] is not None else None
        )
        return value

    def get_representation(self, representation_id: int) -> dict[str, Any]:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM representations WHERE representation_id = ?",
                (int(representation_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown representation_id: {representation_id}")
        return self._representation_row(row)

    def representation_for_legacy(self, kind: str, identifier: int) -> dict[str, Any]:
        if kind not in {"geometry", "view"}:
            raise ValueError("Legacy representation kind must be geometry or view.")
        with self.connect() as connection:
            row = connection.execute(
                "SELECT r.* FROM representations r "
                "JOIN representation_legacy_refs l "
                "ON l.representation_id = r.representation_id "
                "WHERE l.legacy_kind = ? AND l.legacy_id = ?",
                (kind, int(identifier)),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown {kind} representation ID: {identifier}")
        return self._representation_row(row)

    def legacy_view_ids_for_representations(self, representation_ids: Sequence[int]) -> set[int]:
        if not representation_ids:
            return set()
        placeholders = ",".join("?" for _ in representation_ids)
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT legacy_id FROM representation_legacy_refs "
                f"WHERE legacy_kind='view' AND representation_id IN ({placeholders})",
                tuple(int(value) for value in representation_ids),
            ).fetchall()
        return {int(row["legacy_id"]) for row in rows}

    def record_representation_dimensions(self, representation_id: int, dimensions: int) -> None:
        """Cache validated numerical shape; a later shape change is an error."""
        if isinstance(dimensions, bool) or int(dimensions) < 1 or int(dimensions) != dimensions:
            raise ValueError("Representation dimensions must be a positive integer.")
        with self.connect() as connection:
            result = connection.execute(
                "UPDATE representations SET dimensions = ? "
                "WHERE representation_id = ? AND (dimensions IS NULL OR dimensions = ?)",
                (int(dimensions), int(representation_id), int(dimensions)),
            )
            if result.rowcount != 1:
                raise ValueError(
                    "Representation is missing or its recorded feature dimensions differ."
                )

    def assign_representation_parent(
        self, representation_id: int, parent_representation_id: int,
        *, allow_refinement: bool = False,
    ) -> None:
        """Link numerical ancestry without cycles.

        Refinement is allowed only when the proposed closer parent is already
        a descendant of the old one. A provider integration must separately
        establish the single-input numerical source chain.
        """
        child = int(representation_id)
        parent = int(parent_representation_id)
        if child == parent:
            raise ValueError("A representation cannot parent itself.")
        with self.connect() as connection:
            records = connection.execute(
                "SELECT representation_id, parent_representation_id "
                "FROM representations"
            ).fetchall()
            by_id = {
                int(row["representation_id"]): (
                    int(row["parent_representation_id"])
                    if row["parent_representation_id"] is not None else None
                )
                for row in records
            }
            if child not in by_id or parent not in by_id:
                raise KeyError("Unknown representation in parent assignment.")
            existing_parent = by_id[child]
            if existing_parent is not None:
                if existing_parent == parent:
                    return
                if not allow_refinement:
                    raise ValueError("A representation already has a numerical parent.")
                # The new parent must demonstrably lie beneath the old parent
                # in the persisted GeCo graph; arbitrary rewiring is forbidden.
                ancestor = parent
                known_ancestors: set[int] = set()
                while ancestor is not None and ancestor not in known_ancestors:
                    if ancestor == existing_parent:
                        break
                    known_ancestors.add(ancestor)
                    ancestor = by_id[ancestor]
                else:
                    raise ValueError("A refined parent must descend from the previous parent.")
                if ancestor != existing_parent:
                    raise ValueError("A refined parent must descend from the previous parent.")
            visited = set()
            current: int | None = parent
            while current is not None:
                if current == child or current in visited:
                    raise ValueError("Numerical parent assignment would create a cycle.")
                visited.add(current)
                current = by_id[current]
            connection.execute(
                "UPDATE representations SET parent_representation_id = ? "
                "WHERE representation_id = ?",
                (parent, child),
            )

    def eligible_view_representations(
        self, analytic_representation_id: int, *, dimensions: tuple[int, ...] = (1, 2)
    ) -> list[dict[str, Any]]:
        """Return self/descendants that can be displayed, at any lineage depth."""
        if not dimensions or any(d < 1 for d in dimensions):
            raise ValueError("Supported display dimensions must be positive.")
        # The recursive graph follows numerical parent links only, not
        # TeAL computational provenance or coincident document identifiers.
        placeholders = ",".join("?" for _ in dimensions)
        query = f"""WITH RECURSIVE descendants(representation_id) AS (
            SELECT representation_id FROM representations WHERE representation_id = ?
            UNION
            SELECT child.representation_id FROM representations child
            JOIN descendants ancestor
              ON child.parent_representation_id = ancestor.representation_id
        )
        SELECT r.* FROM representations r
        JOIN descendants d ON d.representation_id = r.representation_id
        WHERE r.dimensions IN ({placeholders})
        ORDER BY r.name COLLATE NOCASE, r.representation_id"""
        with self.connect() as connection:
            root = connection.execute(
                "SELECT 1 FROM representations WHERE representation_id = ?",
                (int(analytic_representation_id),),
            ).fetchone()
            if root is None:
                raise KeyError(f"Unknown representation_id: {analytic_representation_id}")
            rows = connection.execute(
                query, (int(analytic_representation_id), *dimensions)
            ).fetchall()
        return [self._representation_row(row) for row in rows]

    def list_geometries(self, *, public_only: bool = False) -> list[dict[str, Any]]:
        """List persisted geometries in computation order."""
        query = "SELECT * FROM geometries"
        parameters: tuple[Any, ...] = ()
        if public_only:
            query += " WHERE public = ?"
            parameters = (1,)
        query += " ORDER BY geometry_id"
        with self.connect() as connection:
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [_geometry_row(row) for row in rows]

    def get_geometry(self, geometry_id: int) -> dict[str, Any]:
        """Return one persisted geometry registry row."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM geometries WHERE geometry_id = ?",
                (geometry_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown geometry_id: {geometry_id}")
        return _geometry_row(row)

    def get_geometry_by_name(self, name: str) -> dict[str, Any]:
        """Return one persisted geometry by public or hidden registry name."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM geometries WHERE name = ?",
                (name,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown geometry name: {name!r}")
        return _geometry_row(row)

    def list_views(self, *, geometry_id: int | None = None) -> list[dict[str, Any]]:
        """List persisted two-dimensional views."""
        query = "SELECT * FROM views"
        parameters: tuple[Any, ...] = ()
        if geometry_id is not None:
            query += " WHERE geometry_id = ?"
            parameters = (geometry_id,)
        query += " ORDER BY view_id"
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [_view_row(row) for row in rows]

    def get_view(self, view_id: int) -> dict[str, Any]:
        """Return one persisted view."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM views WHERE view_id = ?",
                (view_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown view_id: {view_id}")
        return _view_row(row)

    def hierarchy_levels(self) -> list[dict[str, Any]]:
        """Return hierarchy levels from broadest to most specific."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM hierarchy_levels ORDER BY level_index"
            ).fetchall()
        return [
            {
                "level_index": int(row["level_index"]),
                "column_name": str(row["column_name"]),
            }
            for row in rows
        ]

    def hierarchy_level_counts(self) -> list[dict[str, Any]]:
        """Return hierarchy levels and the number of full-prefix groups at each level."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT hl.level_index, hl.column_name, COUNT(g.group_id) AS group_count
                FROM hierarchy_levels AS hl
                LEFT JOIN groups AS g ON g.level_index = hl.level_index
                GROUP BY hl.level_index, hl.column_name
                ORDER BY hl.level_index
                """
            ).fetchall()
        return [
            {
                "level_index": int(row["level_index"]),
                "column_name": str(row["column_name"]),
                "count": int(row["group_count"]),
            }
            for row in rows
        ]

    def filtered_unit_count(
        self,
        filters: Sequence[dict[str, Any]],
        *,
        operator: str | None = "and",
        uncoded_only: bool = False,
    ) -> int:
        """Count matches in SQLite without fetching or decoding document rows."""
        from geometric_coder.storage.metadata_queries import (
            compile_filter_sql, register_filter_functions,
        )

        predicate, params = compile_filter_sql(
            filters, operator=operator, uncoded_only=uncoded_only,
        )
        with self.connect() as connection:
            register_filter_functions(connection)
            return int(connection.execute(
                f"SELECT COUNT(*) FROM units AS u WHERE {predicate}", params,
            ).fetchone()[0])

    def filtered_unit_page(
        self,
        filters: Sequence[dict[str, Any]],
        *,
        operator: str | None = "and",
        uncoded_only: bool = False,
        page_size: int = 5000,
        page_number: int = 1,
    ) -> tuple[list[int], int, int]:
        """Return only the selected metadata-filtered page and match count.

        Filtered pages use stable canonical row order. Unlike the old Python
        filter, no all-corpus Python array or metadata JSON decoding is needed.
        The page result returns (row_positions, total_matches, bounded_page).
        """
        from geometric_coder.storage.metadata_queries import (
            compile_filter_sql, register_filter_functions,
        )

        if page_size < 1:
            raise ValueError("page_size must be positive")
        predicate, params = compile_filter_sql(
            filters, operator=operator, uncoded_only=uncoded_only,
        )
        with self.connect() as connection:
            register_filter_functions(connection)
            count = int(connection.execute(
                f"SELECT COUNT(*) FROM units AS u WHERE {predicate}", params,
            ).fetchone()[0])
            pages = max(1, (count + page_size - 1) // page_size)
            selected = min(max(1, int(page_number)), pages)
            rows = connection.execute(
                f"SELECT u.row_position FROM units AS u WHERE {predicate} "
                "ORDER BY u.row_position LIMIT ? OFFSET ?",
                [*params, page_size, (selected - 1) * page_size],
            ).fetchall()
        return [int(row[0]) for row in rows], count, selected

    def unit_count(self) -> int:
        """Count atomic rows without decoding the corpus."""
        with self.connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM units").fetchone()[0])

    def unit_rows_at_positions(self, positions: Sequence[int]) -> list[dict[str, Any]]:
        """Fetch only requested zero-based corpus rows, preserving input order.

        row_position is immutable and contiguous from zero, including after
        append-only ingestion. Batching keeps queries under SQLite's variable
        limit and avoids fetching any other document text or metadata.
        """
        requested = [int(position) for position in positions]
        if not requested:
            return []
        if min(requested) < 0:
            raise IndexError("Corpus position must be nonnegative")
        found: dict[int, dict[str, Any]] = {}
        unique = list(dict.fromkeys(requested))
        with self.connect() as connection:
            for start in range(0, len(unique), 900):
                batch = unique[start : start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT * FROM units WHERE row_position IN ({placeholders})",
                    batch,
                ).fetchall()
                for row in rows:
                    found[int(row["row_position"])] = _unit_row(row)
        if len(found) != len(unique):
            raise IndexError("Corpus position is out of range")
        return [found[position] for position in requested]

    def unit_keys_at_positions(self, positions: Sequence[int]) -> list[dict[str, Any]]:
        """Fetch only stable keys for requested positions, retaining order and duplicates.

        External TeAL providers can resolve these keys to artifact-local matrix
        positions. This avoids loading document text and metadata (or a complete
        key universe) just to render one page.
        """
        requested = [int(position) for position in positions]
        if not requested:
            return []
        if min(requested) < 0:
            raise IndexError("Corpus position must be nonnegative")
        unique = list(dict.fromkeys(requested))
        found: dict[int, dict[str, Any]] = {}
        with self.connect() as connection:
            for start in range(0, len(unique), 900):
                batch = unique[start:start + 900]
                placeholders = ",".join("?" for _ in batch)
                for row in connection.execute(
                    f"SELECT row_position, user_key_json FROM units "
                    f"WHERE row_position IN ({placeholders})",
                    batch,
                ):
                    found[int(row["row_position"])] = json.loads(row["user_key_json"])
        if len(found) != len(unique):
            raise IndexError("Corpus position is out of range")
        return [dict(found[position]) for position in requested]

    def unit_metadata_at_positions(self, positions: Sequence[int]) -> list[dict[str, Any]]:
        """Sample metadata without reading source texts or user keys."""
        requested = list(dict.fromkeys(int(position) for position in positions))
        if not requested:
            return []
        if min(requested) < 0:
            raise IndexError("Corpus position must be nonnegative")
        found: dict[int, dict[str, Any]] = {}
        with self.connect() as connection:
            for start in range(0, len(requested), 900):
                batch = requested[start : start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT row_position, metadata_json FROM units "
                    f"WHERE row_position IN ({placeholders})",
                    batch,
                ).fetchall()
                for row in rows:
                    found[int(row["row_position"])] = {
                        "metadata": json.loads(row["metadata_json"])
                    }
        if len(found) != len(requested):
            raise IndexError("Corpus position is out of range")
        return [found[position] for position in requested]

    def unit_positions_for_ids(self, unit_ids: Iterable[int]) -> dict[int, int]:
        """Resolve IDs to zero-based stable corpus positions, in batches."""
        unique = list(dict.fromkeys(int(unit_id) for unit_id in unit_ids))
        result: dict[int, int] = {}
        with self.connect() as connection:
            for start in range(0, len(unique), 900):
                batch = unique[start : start + 900]
                if not batch:
                    continue
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT unit_id, row_position FROM units "
                    f"WHERE unit_id IN ({placeholders})",
                    batch,
                ).fetchall()
                result.update(
                    (int(row["unit_id"]), int(row["row_position"])) for row in rows
                )
        return result

    def unit_position_for_id(self, unit_id: int) -> int | None:
        """Find one corpus position without constructing an ID-to-row map."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT row_position FROM units WHERE unit_id = ?", (int(unit_id),)
            ).fetchone()
        return None if row is None else int(row["row_position"])

    def iter_unit_metadata(self) -> Iterator[dict[str, Any]]:
        """Stream just the fields needed by metadata/coverage predicates."""
        with self.connect() as connection:
            for row in connection.execute(
                "SELECT unit_id, metadata_json FROM units ORDER BY row_position"
            ):
                yield {
                    "unit_id": int(row["unit_id"]),
                    "metadata": json.loads(row["metadata_json"]),
                }

    def iter_unit_texts(self) -> Iterator[str]:
        """Stream text only when a literal search actually needs it."""
        with self.connect() as connection:
            for row in connection.execute(
                "SELECT text FROM units ORDER BY row_position"
            ):
                yield str(row["text"])

    def list_units(self) -> list[dict[str, Any]]:
        """Return all atomic units in canonical row order."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM units ORDER BY row_position"
            ).fetchall()
        return [_unit_row(row) for row in rows]

    def unit_keys_for_ids(self, unit_ids: Sequence[int]) -> dict[int, dict[str, Any]]:
        """Read only requested atomic user keys, in SQLite-sized batches."""
        unique_ids = list(dict.fromkeys(int(value) for value in unit_ids))
        if not unique_ids:
            return {}
        found: dict[int, dict[str, Any]] = {}
        with self.connect() as connection:
            for start in range(0, len(unique_ids), 900):
                batch = unique_ids[start : start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT unit_id, user_key_json FROM units WHERE unit_id IN ({placeholders})",
                    batch,
                ).fetchall()
                for row in rows:
                    found[int(row["unit_id"])] = json.loads(row["user_key_json"])
        return found

    def missing_unit_ids(self, unit_ids: Sequence[int]) -> list[int]:
        """Validate only requested atomic unit IDs without reading all units.

        Batch indexed PRIMARY KEY lookups under SQLite's historical 999-variable
        limit. Preserve the original input order and repeated missing IDs, which
        matches the previous full-corpus Focus validation error semantics.
        """
        requested = [int(value) for value in unit_ids]
        if not requested:
            return []
        unique_ids = list(dict.fromkeys(requested))
        present: set[int] = set()
        with self.connect() as connection:
            for start in range(0, len(unique_ids), 900):
                batch = unique_ids[start : start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"SELECT unit_id FROM units WHERE unit_id IN ({placeholders})",
                    batch,
                ).fetchall()
                present.update(int(row["unit_id"]) for row in rows)
        return [unit_id for unit_id in requested if unit_id not in present]

    def get_unit(self, unit_id: int) -> dict[str, Any]:
        """Return one atomic unit."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM units WHERE unit_id = ?", (unit_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown unit_id: {unit_id}")
        return _unit_row(row)

    def context_units(
        self,
        *,
        unit_id: int,
        level_index: int,
        window: int = 1,
        max_units: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return a total window of groups around the focal group.

        ``window`` includes the focal group. Odd windows are balanced around the
        focal group. For even windows, the extra group is placed before the focal
        group, so a window of 6 yields 3 groups above, the focal group, and 2 below.
        """
        if window < 1:
            raise ValueError("window must be at least 1")
        if max_units is not None and (
            isinstance(max_units, bool)
            or not isinstance(max_units, Integral)
            or max_units < 1
        ):
            raise ValueError("max_units must be a positive integer or None")
        with self.connect() as connection:
            focal = connection.execute(
                """
                SELECT g.group_id, g.parent_group_id, g.position_within_parent
                FROM unit_groups AS ug
                JOIN groups AS g ON g.group_id = ug.group_id
                WHERE ug.unit_id = ? AND ug.level_index = ?
                """,
                (unit_id, level_index),
            ).fetchone()
            if focal is None:
                raise KeyError(
                    f"No hierarchy level {level_index} for unit_id {unit_id}."
                )
            # A context window only needs the sibling count, not every sibling
            # row; the subsequent bounded query fetches the selected groups.
            if focal["parent_group_id"] is None:
                sibling_count = int(connection.execute(
                    """
                    SELECT COUNT(*) FROM groups
                    WHERE level_index = ? AND parent_group_id IS NULL
                    """,
                    (level_index,),
                ).fetchone()[0])
            else:
                sibling_count = int(connection.execute(
                    """
                    SELECT COUNT(*) FROM groups
                    WHERE level_index = ? AND parent_group_id = ?
                    """,
                    (level_index, focal["parent_group_id"]),
                ).fetchone()[0])
            desired = min(int(window), sibling_count)
            focal_position = int(focal["position_within_parent"])
            surrounding = desired - 1
            preferred_before = (surrounding + 1) // 2
            lower = focal_position - preferred_before
            lower = min(max(0, lower), max(0, sibling_count - desired))
            upper = lower + desired - 1

            if focal["parent_group_id"] is None:
                group_rows = connection.execute(
                    """
                    SELECT group_id FROM groups
                    WHERE level_index = ?
                      AND parent_group_id IS NULL
                      AND position_within_parent BETWEEN ? AND ?
                    ORDER BY position_within_parent
                    """,
                    (level_index, lower, upper),
                ).fetchall()
            else:
                group_rows = connection.execute(
                    """
                    SELECT group_id FROM groups
                    WHERE level_index = ?
                      AND parent_group_id = ?
                      AND position_within_parent BETWEEN ? AND ?
                    ORDER BY position_within_parent
                    """,
                    (level_index, focal["parent_group_id"], lower, upper),
                ).fetchall()
            group_ids = [int(row["group_id"]) for row in group_rows]
            if not group_ids:
                return []
            placeholders = ",".join("?" for _ in group_ids)
            if max_units is None:
                # Preserve the existing unlimited public API and row ordering.
                rows = connection.execute(
                    f"""
                    SELECT DISTINCT u.*
                    FROM units AS u
                    JOIN unit_groups AS ug ON ug.unit_id = u.unit_id
                    WHERE ug.level_index = ?
                      AND ug.group_id IN ({placeholders})
                    ORDER BY u.row_position
                    """,
                    (level_index, *group_ids),
                ).fetchall()
            else:
                focal_position = int(connection.execute(
                    "SELECT row_position FROM units WHERE unit_id = ?",
                    (int(unit_id),),
                ).fetchone()[0])
                # A capped covering-index probe chooses the efficient plan without
                # counting or loading the full group. For modest groups, sorting
                # eligible positions is cheaper than scanning the rest of a large
                # corpus when either side has fewer than max_units members.
                # Large groups keep the existing row-position probes, preserving
                # bounded reads and their fast central-neighbor performance.
                group_probe_limit = 8 * int(max_units)
                probe = connection.execute(
                    f"""
                    SELECT 1 FROM unit_groups AS ug
                    WHERE ug.level_index = ?
                      AND ug.group_id IN ({placeholders})
                    LIMIT ?
                    """,
                    (level_index, *group_ids, group_probe_limit + 1),
                ).fetchall()
                use_group_index = len(probe) <= group_probe_limit
                candidates: list[int] = []
                for comparison, direction in (("<=", "DESC"), (">", "ASC")):
                    if use_group_index:
                        # Only positions enter SQLite's bounded-size sort; text
                        # and metadata are fetched after selecting final positions.
                        sql = f"""
                            SELECT u.row_position
                            FROM unit_groups AS ug
                            JOIN units AS u ON u.unit_id = ug.unit_id
                            WHERE ug.level_index = ?
                              AND ug.group_id IN ({placeholders})
                              AND u.row_position {comparison} ?
                            ORDER BY u.row_position {direction}
                            LIMIT ?
                        """
                        params = (level_index, *group_ids, focal_position, int(max_units))
                    else:
                        sql = f"""
                            SELECT u.row_position
                            FROM units AS u
                            WHERE u.row_position {comparison} ?
                              AND EXISTS (
                                  SELECT 1 FROM unit_groups AS ug
                                  WHERE ug.unit_id = u.unit_id
                                    AND ug.level_index = ?
                                    AND ug.group_id IN ({placeholders})
                              )
                            ORDER BY u.row_position {direction}
                            LIMIT ?
                        """
                        params = (focal_position, level_index, *group_ids, int(max_units))
                    nearby = connection.execute(sql, params).fetchall()
                    candidates.extend(int(row[0]) for row in nearby)
                # A tie favors the preceding source row. Include the focal row
                # (always the closest eligible row), then restore source order.
                positions = sorted(
                    sorted(candidates, key=lambda pos: (
                        abs(pos - focal_position), pos,
                    ))[:int(max_units)]
                )
                rows = []
                for start in range(0, len(positions), 900):
                    chunk = positions[start:start + 900]
                    row_placeholders = ",".join("?" for _ in chunk)
                    rows.extend(connection.execute(
                        f"SELECT * FROM units WHERE row_position IN ({row_placeholders}) "
                        "ORDER BY row_position",
                        chunk,
                    ).fetchall())
        return [_unit_row(row) for row in rows]

    def get_observation(self, observation_id: int) -> dict[str, Any]:
        """Return one atomic, span, or teaching-example observation."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT o.observation_id, o.kind, o.text, o.created_at,
                       u.unit_id, u.row_position, u.user_key_json, u.metadata_json,
                       te.code_id AS teaching_code_id, te.label AS teaching_label,
                       te.status AS teaching_status, te.note AS teaching_note
                FROM observations o
                LEFT JOIN units u ON u.observation_id = o.observation_id
                LEFT JOIN teaching_examples te ON te.observation_id = o.observation_id
                WHERE o.observation_id = ?
                """,
                (observation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown observation_id: {observation_id}")
            result = _observation_row(row)
            if result["kind"] == "span":
                result["member_unit_ids"] = [
                    int(item["unit_id"])
                    for item in connection.execute(
                        "SELECT unit_id FROM span_members WHERE span_observation_id = ? "
                        "ORDER BY member_order",
                        (observation_id,),
                    ).fetchall()
                ]
            return result

    def list_plot_observations(self) -> list[dict[str, Any]]:
        """Enumerate plot identities and labels without fetching text or metadata.

        The order and deleted-teaching-example exclusion match list_observations.
        Span display labels use only the first/last member source keys, avoiding
        per-span get_observation/get_unit calls (which also decode full text).
        """
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT o.observation_id, o.kind, u.unit_id, u.user_key_json
                FROM observations AS o
                LEFT JOIN units AS u ON u.observation_id = o.observation_id
                LEFT JOIN teaching_examples AS te ON te.observation_id = o.observation_id
                WHERE o.kind != 'teaching_example' OR te.status != 'deleted'
                ORDER BY CASE o.kind
                           WHEN 'atomic' THEN 0 WHEN 'span' THEN 1 ELSE 2 END,
                         COALESCE(u.row_position, o.observation_id), o.observation_id
                """
            ).fetchall()
            bounds = connection.execute(
                """
                SELECT edges.span_observation_id,
                       first_u.user_key_json AS first_key_json,
                       last_u.user_key_json AS last_key_json
                FROM (
                    SELECT span_observation_id,
                           MIN(member_order) AS first_order,
                           MAX(member_order) AS last_order
                    FROM span_members
                    GROUP BY span_observation_id
                ) AS edges
                JOIN span_members AS first_m
                  ON first_m.span_observation_id = edges.span_observation_id
                 AND first_m.member_order = edges.first_order
                JOIN span_members AS last_m
                  ON last_m.span_observation_id = edges.span_observation_id
                 AND last_m.member_order = edges.last_order
                JOIN units AS first_u ON first_u.unit_id = first_m.unit_id
                JOIN units AS last_u ON last_u.unit_id = last_m.unit_id
                """
            ).fetchall()

        span_labels: dict[int, str] = {}
        for bound in bounds:
            first = list(json.loads(bound["first_key_json"]).items())
            last = json.loads(bound["last_key_json"])
            if not first:
                label = "Span"
            else:
                parent = " · ".join(f"{name}: {value}" for name, value in first[:-1])
                name, start = first[-1]
                stop = last.get(name, start)
                interval = f"{name}: {start}" if start == stop else f"{name}: {start}–{stop}"
                label = f"{parent} · {interval}" if parent else interval
            span_labels[int(bound["span_observation_id"])] = label

        result: list[dict[str, Any]] = []
        for row in rows:
            kind = str(row["kind"])
            observation_id = int(row["observation_id"])
            user_key = (
                json.loads(row["user_key_json"])
                if row["user_key_json"] is not None else {}
            )
            if kind == "atomic":
                display_key = " · ".join(f"{key}: {value}" for key, value in user_key.items())
            elif kind == "span":
                display_key = span_labels.get(observation_id, "Span")
            else:
                display_key = "Teaching example"
            result.append({
                "observation_id": observation_id,
                "kind": kind,
                "unit_id": int(row["unit_id"]) if row["unit_id"] is not None else None,
                "user_key": user_key,
                "display_key": display_key,
            })
        return result

    def list_observations(
        self,
        *,
        kinds: Sequence[str] | None = None,
        include_deleted_teaching_examples: bool = False,
    ) -> list[dict[str, Any]]:
        """List observations in stable analytic order."""
        clauses: list[str] = []
        parameters: list[Any] = []
        if kinds:
            normalized = [str(kind) for kind in kinds]
            placeholders = ",".join("?" for _ in normalized)
            clauses.append(f"o.kind IN ({placeholders})")
            parameters.extend(normalized)
        if not include_deleted_teaching_examples:
            clauses.append("(o.kind != 'teaching_example' OR te.status != 'deleted')")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT o.observation_id, o.kind, o.text, o.created_at,
                       u.unit_id, u.row_position, u.user_key_json, u.metadata_json,
                       te.code_id AS teaching_code_id, te.label AS teaching_label,
                       te.status AS teaching_status, te.note AS teaching_note
                FROM observations AS o
                LEFT JOIN units AS u ON u.observation_id = o.observation_id
                LEFT JOIN teaching_examples AS te ON te.observation_id = o.observation_id
                {where}
                ORDER BY CASE o.kind
                           WHEN 'atomic' THEN 0 WHEN 'span' THEN 1 ELSE 2 END,
                         COALESCE(u.row_position, o.observation_id), o.observation_id
                """,
                parameters,
            ).fetchall()
        return [_observation_row(row) for row in rows]

    def observation_for_unit(self, unit_id: int) -> int:
        """Return the atomic observation identity for one imported unit."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT observation_id FROM units WHERE unit_id = ?", (unit_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown unit_id: {unit_id}")
        return int(row["observation_id"])

    def find_span(self, member_unit_ids: Sequence[int]) -> dict[str, Any] | None:
        """Find a persistent span by its exact ordered member signature."""
        members = [int(value) for value in member_unit_ids]
        if len(members) < 2:
            return None
        with self.connect() as connection:
            observation_id = _find_span_id(connection, members)
        return self.get_observation(observation_id) if observation_id is not None else None

    def validate_span_members(self, member_unit_ids: Sequence[int]) -> None:
        """Validate canonical order, contiguity, and immediate-parent membership."""
        members = [int(value) for value in member_unit_ids]
        if len(members) < 2:
            raise ValueError("A span must contain at least two atomic units.")
        with self.connect() as connection:
            _validate_contiguous_span(connection, members)

    def create_span_with_annotation(
        self,
        *,
        member_unit_ids: Sequence[int],
        text: str,
        code_id: int,
        value: str,
        origin: str,
        geometry_vectors: Mapping[int, tuple[str, bool]],
        classifier_fit_id: int | None = None,
    ) -> tuple[int, int]:
        """Create one span, its vectors, and first assignment in one transaction."""
        members = [int(value) for value in member_unit_ids]
        if len(members) < 2:
            raise ValueError("A span must contain at least two atomic units.")
        if value not in {"positive", "negative", "unsure"}:
            raise ValueError("value must be 'positive', 'negative', or 'unsure'")
        with self.connect() as connection:
            existing = _find_span_id(connection, members)
            if existing is not None:
                cursor = connection.execute(
                    """INSERT INTO annotation_events(
                        observation_id, code_id, value, origin, created_at, classifier_fit_id
                    ) VALUES (?, ?, ?, ?, ?, ?)""",
                    (existing, code_id, value, origin, utc_now(), classifier_fit_id),
                )
                return existing, int(cursor.lastrowid)
            _validate_contiguous_span(connection, members)
            cursor = connection.execute(
                "INSERT INTO observations(kind, text, created_at) VALUES ('span', ?, ?)",
                (text, utc_now()),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a span observation ID.")
            observation_id = int(cursor.lastrowid)
            connection.executemany(
                "INSERT INTO span_members(span_observation_id, unit_id, member_order) "
                "VALUES (?, ?, ?)",
                ((observation_id, unit_id, order) for order, unit_id in enumerate(members)),
            )
            connection.executemany(
                """INSERT INTO observation_geometry_vectors(
                    observation_id, geometry_id, artifact_path, matrix_sparse, created_at
                ) VALUES (?, ?, ?, ?, ?)""",
                (
                    (observation_id, int(geometry_id), path, int(is_sparse), utc_now())
                    for geometry_id, (path, is_sparse) in geometry_vectors.items()
                ),
            )
            event = connection.execute(
                """INSERT INTO annotation_events(
                    observation_id, code_id, value, origin, created_at, classifier_fit_id
                ) VALUES (?, ?, ?, ?, ?, ?)""",
                (observation_id, code_id, value, origin, utc_now(), classifier_fit_id),
            )
            if event.lastrowid is None:
                raise RuntimeError("SQLite did not return an annotation event ID.")
            return observation_id, int(event.lastrowid)

    def create_teaching_example(
        self,
        *,
        code_id: int,
        text: str,
        label: str,
        note: str,
        geometry_vectors: Mapping[int, tuple[str, bool]],
    ) -> int:
        """Create an active teaching-example observation and assignment."""
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Teaching-example text may not be empty.")
        if label not in {"positive", "negative"}:
            raise ValueError("Teaching-example label must be positive or negative.")
        now = utc_now()
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO observations(kind, text, created_at) VALUES ('teaching_example', ?, ?)",
                (clean_text, now),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a teaching-example ID.")
            observation_id = int(cursor.lastrowid)
            connection.execute(
                """INSERT INTO teaching_examples(
                    observation_id, code_id, label, status, note, created_at, updated_at
                ) VALUES (?, ?, ?, 'active', ?, ?, ?)""",
                (observation_id, code_id, label, note, now, now),
            )
            connection.executemany(
                """INSERT INTO observation_geometry_vectors(
                    observation_id, geometry_id, artifact_path, matrix_sparse, created_at
                ) VALUES (?, ?, ?, ?, ?)""",
                (
                    (observation_id, int(geometry_id), path, int(is_sparse), now)
                    for geometry_id, (path, is_sparse) in geometry_vectors.items()
                ),
            )
            connection.execute(
                """INSERT INTO annotation_events(
                    observation_id, code_id, value, origin, created_at
                ) VALUES (?, ?, ?, 'teaching_example', ?)""",
                (observation_id, code_id, label, now),
            )
            return observation_id

    def list_teaching_examples(
        self, code_id: int, *, include_deleted: bool = False
    ) -> list[dict[str, Any]]:
        """List teaching examples for a code."""
        clause = "" if include_deleted else " AND te.status != 'deleted'"
        with self.connect() as connection:
            rows = connection.execute(
                f"""SELECT o.observation_id, o.kind, o.text, o.created_at,
                           te.code_id AS teaching_code_id, te.label AS teaching_label,
                           te.status AS teaching_status, te.note AS teaching_note
                    FROM teaching_examples te
                    JOIN observations o ON o.observation_id = te.observation_id
                    WHERE te.code_id = ?{clause}
                    ORDER BY o.observation_id""",
                (code_id,),
            ).fetchall()
        return [_observation_row(row) for row in rows]

    def set_teaching_example_status(self, observation_id: int, status: str) -> None:
        """Activate, deactivate, or soft-delete a teaching example."""
        if status not in {"active", "inactive", "deleted"}:
            raise ValueError("Unknown teaching-example status.")
        with self.connect() as connection:
            cursor = connection.execute(
                "UPDATE teaching_examples SET status = ?, updated_at = ? WHERE observation_id = ?",
                (status, utc_now(), observation_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown teaching-example observation_id: {observation_id}")

    def set_teaching_example_label(self, observation_id: int, label: str) -> int:
        """Relabel a teaching example and append a matching assignment event."""
        if label not in {"positive", "negative"}:
            raise ValueError("Teaching-example label must be positive or negative.")
        now = utc_now()
        with self.connect() as connection:
            row = connection.execute(
                "SELECT code_id, label FROM teaching_examples WHERE observation_id = ?",
                (observation_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown teaching-example observation_id: {observation_id}")
            if str(row["label"]) == label:
                current = connection.execute(
                    "SELECT annotation_event_id FROM current_annotations "
                    "WHERE observation_id = ? AND code_id = ?",
                    (observation_id, int(row["code_id"])),
                ).fetchone()
                return int(current["annotation_event_id"]) if current is not None else 0
            connection.execute(
                "UPDATE teaching_examples SET label = ?, updated_at = ? "
                "WHERE observation_id = ?",
                (label, now, observation_id),
            )
            event = connection.execute(
                """INSERT INTO annotation_events(
                    observation_id, code_id, value, origin, created_at
                ) VALUES (?, ?, ?, 'teaching_example_relabel', ?)""",
                (observation_id, int(row["code_id"]), label, now),
            )
            if event.lastrowid is None:
                raise RuntimeError("SQLite did not return an annotation event ID.")
            return int(event.lastrowid)

    def unrepresented_derived_observation_ids(self, geometry_id: int) -> set[int]:
        """Identify unsupported derived IDs without loading the corpus or text."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT o.observation_id FROM observations AS o
                LEFT JOIN observation_geometry_vectors AS ogv
                  ON ogv.observation_id = o.observation_id AND ogv.geometry_id = ?
                WHERE o.kind != 'atomic' AND ogv.observation_id IS NULL
                """,
                (int(geometry_id),),
            ).fetchall()
        return {int(row["observation_id"]) for row in rows}

    def derived_observation_ids_for_geometry(self, geometry_id: int) -> set[int]:
        """Return derived observations having a persisted vector in this geometry."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT observation_id FROM observation_geometry_vectors WHERE geometry_id = ?",
                (int(geometry_id),),
            ).fetchall()
        return {int(row["observation_id"]) for row in rows}

    def persist_derived_geometry_vectors(
        self, geometry_id: int, vectors: Mapping[int, tuple[str, bool]]
    ) -> None:
        """Publish completed derived vectors atomically; never replace existing ones."""
        if not vectors:
            return
        with self.connect() as connection:
            connection.executemany(
                """INSERT OR IGNORE INTO observation_geometry_vectors(
                    observation_id, geometry_id, artifact_path, matrix_sparse, created_at
                ) VALUES (?, ?, ?, ?, ?)""",
                [
                    (int(observation_id), int(geometry_id), path, int(is_sparse), utc_now())
                    for observation_id, (path, is_sparse) in vectors.items()
                ],
            )

    def observation_vector_record(
        self, observation_id: int, geometry_id: int
    ) -> dict[str, Any] | None:
        """Return a derived observation's persisted vector record."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM observation_geometry_vectors "
                "WHERE observation_id = ? AND geometry_id = ?",
                (observation_id, geometry_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "observation_id": int(row["observation_id"]),
            "geometry_id": int(row["geometry_id"]),
            "artifact_path": str(row["artifact_path"]),
            "matrix_sparse": bool(row["matrix_sparse"]),
            "created_at": str(row["created_at"]),
        }

    def create_session(self, title: str, state: dict[str, Any] | None = None) -> int:
        """Create a persistent named session."""
        clean_title = title.strip()
        if not clean_title:
            raise ValueError("Session title may not be empty.")
        now = utc_now()
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO sessions(title, created_at, last_active_at, state_json)
                VALUES (?, ?, ?, ?)
                """,
                (clean_title, now, now, json.dumps(state or {})),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a session ID.")
            return int(cursor.lastrowid)

    def list_sessions(self) -> list[dict[str, Any]]:
        """List all resumable sessions."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM sessions ORDER BY session_id"
            ).fetchall()
        return [
            {
                "session_id": int(row["session_id"]),
                "title": row["title"],
                "created_at": row["created_at"],
                "last_active_at": row["last_active_at"],
                "state": json.loads(row["state_json"]),
            }
            for row in rows
        ]

    def get_session(self, session_id: int) -> dict[str, Any]:
        """Return one resumable session."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown session_id: {session_id}")
        return {
            "session_id": int(row["session_id"]),
            "title": str(row["title"]),
            "created_at": str(row["created_at"]),
            "last_active_at": str(row["last_active_at"]),
            "state": json.loads(row["state_json"]),
        }

    def update_session_state(self, session_id: int, state: dict[str, Any]) -> None:
        """Replace resumable interface state for a session."""
        with self.connect() as connection:
            cursor = connection.execute(
                """
                UPDATE sessions
                SET state_json = ?, last_active_at = ?
                WHERE session_id = ?
                """,
                (json.dumps(state), utc_now(), session_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown session_id: {session_id}")

    def patch_session_state(self, session_id: int, patch: dict[str, Any]) -> None:
        """Merge a small interface-state patch without replacing unrelated state."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?",
                (int(session_id),),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown session_id: {session_id}")
            state = json.loads(row["state_json"])
            state.update(dict(patch))
            connection.execute(
                """
                UPDATE sessions
                SET state_json = ?, last_active_at = ?
                WHERE session_id = ?
                """,
                (json.dumps(state), utc_now(), int(session_id)),
            )

    def record_visit(
        self,
        *,
        session_id: int,
        unit_id: int,
        navigation_method: str,
        source_unit_id: int | None = None,
        geometry_id: int | None = None,
        active_code_id: int | None = None,
        classifier_fit_id: int | None = None,
    ) -> int:
        """Append one focal-unit navigation event."""
        with self.connect() as connection:
            next_index = connection.execute(
                """
                SELECT COALESCE(MAX(event_index), 0) + 1
                FROM navigation_events
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchone()[0]
            cursor = connection.execute(
                """
                INSERT INTO navigation_events(
                    session_id, event_index, unit_id, visited_at,
                    navigation_method, source_unit_id, geometry_id,
                    active_code_id, classifier_fit_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    next_index,
                    unit_id,
                    utc_now(),
                    navigation_method,
                    source_unit_id,
                    geometry_id,
                    active_code_id,
                    classifier_fit_id,
                ),
            )
            connection.execute(
                "UPDATE sessions SET last_active_at = ? WHERE session_id = ?",
                (utc_now(), session_id),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a navigation event ID.")
            return int(cursor.lastrowid)

    def random_available_unit(
        self, *, code_id: int, session_id: int, random_seed: int | None = None,
    ) -> int | None:
        """Advance a stable pseudorandom ordering using indexed row-position reads.

        A session/code pair follows the same permutation across calls and process
        restarts. No shuffle is materialized, and no random probes are repeated.
        The latest *recorded* random visit is the persisted traversal cursor.
        Eligibility still excludes every visit in this session and all effective
        annotations under this code, regardless of how either was created.

        Corpus append changes the permutation modulus; visited/annotated rows
        remain excluded, so existing projects require no migration or backfill.
        """
        from geometric_coder.explore import (
            deterministic_page_permutation_parameters,
            deterministic_page_rank,
        )

        with self.connect() as connection:
            total = int(connection.execute("SELECT COUNT(*) FROM units").fetchone()[0])
            if total == 0:
                return None

            # Stable once per session/code; explicit seeds are supported for
            # programmatic reproducibility and small test projects.
            seed = (
                int(random_seed)
                if random_seed is not None
                else (
                    (int(session_id) * 2654435761)
                    ^ (int(code_id) * 2246822519)
                ) & 0xFFFFFFFF
            )
            multiplier, shift = deterministic_page_permutation_parameters(total, seed)

            # Session navigation is already durable. Recover the current
            # random-order cursor from its last recorded random visit rather
            # than storing N random ranks or adding a new cursor table.
            last = connection.execute(
                """
                SELECT u.row_position
                FROM navigation_events AS nav
                JOIN units AS u ON u.unit_id = nav.unit_id
                WHERE nav.session_id = ? AND nav.active_code_id = ?
                  AND nav.navigation_method = 'focus_random'
                ORDER BY nav.event_index DESC
                LIMIT 1
                """,
                (int(session_id), int(code_id)),
            ).fetchone()
            start_rank = (
                (deterministic_page_rank(
                    total, int(last["row_position"]), seed=seed,
                ) + 1) % total
                if last is not None else 0
            )

            eligibility = """
                NOT EXISTS (
                    SELECT 1 FROM navigation_events AS nv
                    WHERE nv.session_id = ? AND nv.unit_id = u.unit_id
                )
                AND NOT EXISTS (
                    SELECT 1 FROM annotation_events AS ae
                    WHERE ae.observation_id = u.observation_id AND ae.code_id = ?
                      AND NOT EXISTS (
                          SELECT 1 FROM annotation_event_retractions AS aer
                          WHERE aer.annotation_event_id = ae.annotation_event_id
                      )
                )
            """
            # Most clicks require one indexed read. Start with individual
            # probes so a common sparse-history session is not forced to check
            # a whole batch of 64 candidates.
            one = (
                "SELECT u.unit_id FROM units AS u "
                f"WHERE u.row_position = ? AND {eligibility} LIMIT 1"
            )
            first = min(total, 8)
            for offset in range(first):
                rank = (start_rank + offset) % total
                position = (multiplier * rank + shift) % total
                row = connection.execute(
                    one, (position, int(session_id), int(code_id)),
                ).fetchone()
                if row is not None:
                    return int(row["unit_id"])

            # When few candidates remain, amortize SQLite calls with a bounded
            # VALUES probe. All lookups still hit the row_position unique index.
            # Ordering by ordinal preserves the stable random traversal.
            batch_size = 64
            for begin in range(first, total, batch_size):
                count = min(batch_size, total - begin)
                pairs = [
                    ((multiplier * ((start_rank + begin + j) % total) + shift) % total, j)
                    for j in range(count)
                ]
                values = ", ".join("(?, ?)" for _ in pairs)
                parameters = [
                    part for pair in pairs for part in pair
                ]
                row = connection.execute(
                    f"WITH candidates(row_position, ordinal) AS (VALUES {values}) "
                    "SELECT u.unit_id FROM candidates AS c "
                    "JOIN units AS u ON u.row_position = c.row_position "
                    f"WHERE {eligibility} "
                    "ORDER BY c.ordinal LIMIT 1",
                    (*parameters, int(session_id), int(code_id)),
                ).fetchone()
                if row is not None:
                    return int(row["unit_id"])
        return None

    def seen_unit_ids(self, session_id: int) -> set[int]:
        """Return units focalized at least once in a session."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT unit_id
                FROM navigation_events
                WHERE session_id = ?
                """,
                (session_id,),
            ).fetchall()
        return {int(row["unit_id"]) for row in rows}


    def _validated_scale_eligibility(
        self, eligibility: Mapping[str, Any] | None, connection: sqlite3.Connection,
    ) -> dict[str, Any]:
        """Validate a small self-contained subset of GeCo's metadata predicates."""
        from geometric_coder.storage.metadata_queries import (
            compile_filter_sql, register_filter_functions,
        )

        if eligibility is None:
            return {"kind": "all"}
        if not isinstance(eligibility, Mapping):
            raise TypeError("Scale eligibility must be a mapping or None.")
        raw = dict(eligibility)
        # Preserve the original creation API's TypeError for non-JSON values,
        # while rejecting unsupported but serializable eligibility settings.
        try:
            json.dumps(raw, allow_nan=False)
        except TypeError as error:
            raise TypeError("Scale eligibility must contain JSON-compatible values.") from error
        except ValueError as error:
            raise ValueError("Scale eligibility must contain finite JSON values.") from error
        kind = raw.get("kind")
        if kind == "all":
            if set(raw) != {"kind"}:
                raise ValueError("Unrestricted Scale eligibility accepts only 'kind'.")
            return {"kind": "all"}
        if kind != "filtered":
            raise ValueError("Scale eligibility kind must be 'all' or 'filtered'.")
        if set(raw) - {"kind", "metadata_clauses", "metadata_operator", "code_filters"}:
            raise ValueError("Unsupported Scale eligibility settings.")
        metadata_clauses = raw.get("metadata_clauses", [])
        code_filters = raw.get("code_filters", [])
        operator = raw.get("metadata_operator", "and")
        if operator not in {"and", "or", "xor"}:
            raise ValueError("metadata_operator must be and, or, or xor.")
        if (not isinstance(metadata_clauses, list)
                or not isinstance(code_filters, list)
                or not (metadata_clauses or code_filters)):
            raise ValueError("A filtered Scale requires nonempty predicate lists.")
        columns = set(json.loads(connection.execute(
            "SELECT metadata_columns_json FROM project WHERE project_id = 1"
        ).fetchone()[0]))
        permitted = {
            "numeric": {"lt", "lte", "gt", "gte", "eq", "neq", "between", "missing", "not_missing"},
            "datetime": {"lt", "lte", "gt", "gte", "eq", "between", "missing", "not_missing"},
            "text": {"contains", "excludes", "eq", "neq", "starts", "ends", "regex", "missing", "not_missing"},
            "categorical": {"in", "not_in", "missing", "not_missing"},
            "boolean": {"true", "false", "missing", "not_missing"},
        }
        clauses: list[dict[str, Any]] = []
        for raw_clause in metadata_clauses:
            if not isinstance(raw_clause, Mapping):
                raise ValueError("Metadata filters must be mappings.")
            clause = dict(raw_clause)
            if set(clause) - {"field", "type", "operator", "value", "value2", "id"}:
                raise ValueError("Unsupported metadata filter field.")
            field = clause.get("field")
            dtype = clause.get("type")
            condition = clause.get("operator")
            if field not in columns or not isinstance(field, str):
                raise ValueError(f"Unknown metadata field: {field!r}")
            if not isinstance(dtype, str) or condition not in permitted.get(dtype, set()):
                raise ValueError("Unsupported metadata filter type or operator.")
            clean = {"field": field, "type": dtype, "operator": condition}
            if condition not in {"missing", "not_missing", "true", "false"}:
                if "value" not in clause:
                    raise ValueError("Metadata filter value is required.")
                clean["value"] = clause["value"]
                if condition == "between":
                    if "value2" not in clause:
                        raise ValueError("Between filters require value2.")
                    clean["value2"] = clause["value2"]
            clauses.append(clean)
        # Compile with the same metadata semantics as Explore; run once to catch
        # malformed numeric/date/regex values without ever scanning the corpus.
        predicate, params = compile_filter_sql(clauses, operator=operator)
        register_filter_functions(connection)
        connection.execute(
            f"SELECT 1 FROM units AS u WHERE {predicate} LIMIT 0", params,
        ).fetchall()
        codes: list[dict[str, Any]] = []
        for raw_filter in code_filters:
            if not isinstance(raw_filter, Mapping) or set(raw_filter) != {
                "code_id", "value", "source"
            }:
                raise ValueError("Code filters require code_id, value, and source.")
            if raw_filter["value"] != "positive" or raw_filter["source"] != "human":
                raise ValueError("Only current human-positive Code filters are supported.")
            code_id = raw_filter["code_id"]
            if isinstance(code_id, bool) or not isinstance(code_id, int):
                raise ValueError("Code filter IDs must be integers.")
            if connection.execute(
                "SELECT 1 FROM codes WHERE code_id = ?", (code_id,),
            ).fetchone() is None:
                raise KeyError(f"Unknown code_id: {code_id}")
            codes.append({"code_id": code_id, "value": "positive", "source": "human"})
        result = {
            "kind": "filtered",
            "metadata_clauses": clauses,
            "metadata_operator": operator,
            "code_filters": codes,
        }
        # Reject unserializable, nonfinite and non-JSON primitives before mutation.
        try:
            json.dumps(result, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Scale eligibility must contain JSON-compatible values.") from error
        return result

    def scale_eligibility(self, scale_id: int) -> dict[str, Any]:
        """Read the current Scale eligibility and human-Code dependencies."""
        scale = self.get_scale(scale_id)
        specification = scale["eligibility"]
        dependencies: dict[int, dict[str, Any]] = {}
        for item in specification.get("code_filters", []):
            code_id = int(item["code_id"])
            annotation_revision, teaching_revision, retraction_revision = (
                self.recommendation_revision(code_id)
            )
            dependencies[code_id] = {
                "code_version_id": int(self.get_code(code_id)["code_version_id"]),
                "annotation_revision": annotation_revision,
                "teaching_revision": teaching_revision,
                "retraction_revision": retraction_revision,
            }
        return {
            "scale_id": int(scale_id),
            "eligibility": specification,
            "eligibility_revision": scale["eligibility_revision"],
            "code_revisions": dependencies,
        }

    def update_scale_eligibility(
        self, scale_id: int, eligibility: Mapping[str, Any] | None,
    ) -> int:
        """Advance the eligibility revision without revising the Scale definition."""
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT eligibility_spec_json, eligibility_revision FROM scales "
                "WHERE scale_id = ?", (int(scale_id),),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown scale_id: {scale_id}")
            normalized = self._validated_scale_eligibility(eligibility, connection)
            old = json.loads(row["eligibility_spec_json"])
            if old == normalized:
                return int(row["eligibility_revision"])
            next_revision = int(row["eligibility_revision"]) + 1
            connection.execute(
                """UPDATE scales
                   SET eligibility_spec_json = ?, eligibility_revision = ?,
                       updated_at = ?
                   WHERE scale_id = ?""",
                (json.dumps(normalized, sort_keys=True, allow_nan=False),
                 next_revision, utc_now(), int(scale_id)),
            )
            return next_revision

    def eligible_scale_observation_ids(
        self, scale_id: int, observation_ids: Sequence[int],
    ) -> list[int]:
        """Select eligible atomic observation IDs using bounded SQLite queries."""
        from geometric_coder.storage.metadata_queries import (
            compile_filter_sql, register_filter_functions,
        )

        scale = self.get_scale(scale_id)
        spec = scale["eligibility"]
        wanted = list(dict.fromkeys(int(i) for i in observation_ids))
        if not wanted:
            return []
        clauses = spec.get("metadata_clauses", [])
        predicate, params = compile_filter_sql(
            clauses, operator=spec.get("metadata_operator", "and"),
        )
        code_filters = spec.get("code_filters", [])
        extra = ""
        extra_params: list[Any] = []
        for item in code_filters:
            extra += """ AND EXISTS (
                SELECT 1 FROM current_annotations AS ca
                WHERE ca.observation_id = u.observation_id
                  AND ca.code_id = ? AND ca.value = 'positive'
                  AND substr(ca.origin, 1, 6) = 'human_'
            )"""
            extra_params.append(int(item["code_id"]))
        selected: set[int] = set()
        with self.connect() as connection:
            register_filter_functions(connection)
            for start in range(0, len(wanted), 900):
                batch = wanted[start:start + 900]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(
                    f"""SELECT u.observation_id FROM units AS u
                        JOIN observations AS o ON o.observation_id = u.observation_id
                        WHERE o.kind = 'atomic'
                          AND u.observation_id IN ({placeholders})
                          AND ({predicate}) {extra}""",
                    [*batch, *params, *extra_params],
                ).fetchall()
                selected.update(int(row[0]) for row in rows)
        return [value for value in wanted if value in selected]

    def acquisition_eligible_atomic_ids(
        self, construct_type: str, construct_id: int, *,
        eligibility_spec: Mapping[str, Any] | None = None,
        session_id: int | None = None,
    ) -> array:
        """Stream stable atomic IDs into a compact array (no text or pair arrays).

        Scale filtering uses the same predicates and human-positive Code
        eligibility as eligible_scale_observation_ids. Code excludes effective
        assignments, plus session visits if a session is supplied.
        """
        from array import array
        from geometric_coder.storage.metadata_queries import (
            compile_filter_sql, register_filter_functions,
        )

        ids = array("q")
        if construct_type not in {"code", "scale"}:
            raise ValueError("Unknown acquisition construct type.")
        if construct_type == "scale":
            spec = dict(eligibility_spec or {"kind": "all"})
            predicate, params = compile_filter_sql(
                spec.get("metadata_clauses", []),
                operator=spec.get("metadata_operator", "and"),
            )
            extra = ""
            extra_params: list[Any] = []
            for item in spec.get("code_filters", []):
                extra += """ AND EXISTS (
                    SELECT 1 FROM current_annotations AS ca
                    WHERE ca.observation_id = u.observation_id
                      AND ca.code_id = ? AND ca.value = 'positive'
                      AND substr(ca.origin, 1, 6) = 'human_'
                )"""
                extra_params.append(int(item["code_id"]))
            query = (
                "SELECT u.observation_id FROM units AS u "
                "JOIN observations AS o ON o.observation_id = u.observation_id "
                "WHERE o.kind = 'atomic' AND (" + predicate + ")" + extra +
                " ORDER BY u.observation_id"
            )
            query_params: tuple[Any, ...] = (*params, *extra_params)
        else:
            query = """
                SELECT u.observation_id FROM units AS u
                JOIN observations AS o ON o.observation_id = u.observation_id
                WHERE o.kind = 'atomic'
                AND NOT EXISTS (
                    SELECT 1 FROM annotation_events AS ae
                    WHERE ae.observation_id = u.observation_id AND ae.code_id = ?
                      AND NOT EXISTS (
                          SELECT 1 FROM annotation_event_retractions AS aer
                          WHERE aer.annotation_event_id = ae.annotation_event_id
                      )
                )
            """
            query_params = (int(construct_id),)
            if session_id is not None:
                query += """ AND NOT EXISTS (
                    SELECT 1 FROM navigation_events AS nv
                    WHERE nv.session_id = ? AND nv.unit_id = u.unit_id
                )"""
                query_params += (int(session_id),)
            query += " ORDER BY u.observation_id"
        with self.connect() as connection:
            if construct_type == "scale":
                register_filter_functions(connection)
            for row in connection.execute(query, query_params):
                ids.append(int(row[0]))
        return ids

    def scale_judgment_revision(self, scale_id: int) -> tuple[int, int]:
        """Cheap append-only evidence revision across all definition versions."""
        with self.connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*), COALESCE(MAX(e.comparison_event_id), 0)
                   FROM scale_comparison_events AS e
                   JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id
                   WHERE v.scale_id = ?""",
                (int(scale_id),),
            ).fetchone()
        return int(row[0]), int(row[1])

    def scale_judged_candidate_pairs(
        self, scale_id: int, pairs: Sequence[tuple[int, int]],
    ) -> set[tuple[int, int]]:
        """Indexed batched membership of exact canonical pairs, all versions."""
        if not pairs:
            return set()
        if len(pairs) > 256:
            raise ValueError("Candidate membership checks require at most 256 pairs.")
        if any(low >= high for low, high in pairs):
            raise ValueError("Candidate pair identities must be canonical.")
        values = ", ".join("(?, ?)" for _ in pairs)
        parameters = [part for pair in pairs for part in pair]
        with self.connect() as connection:
            rows = connection.execute(
                f"""WITH candidates(low, high) AS (VALUES {values})
                    SELECT DISTINCT c.low, c.high
                    FROM candidates AS c
                    WHERE EXISTS (
                        SELECT 1 FROM scale_comparison_events AS e
                        JOIN scale_versions AS v
                          ON v.scale_version_id = e.scale_version_id
                        WHERE v.scale_id = ? AND e.observation_low_id = c.low
                          AND e.observation_high_id = c.high
                    )""",
                (*parameters, int(scale_id)),
            ).fetchall()
        return {(int(row[0]), int(row[1])) for row in rows}

    def record_scale_comparison(
        self, scale_id: int, first_observation_id: int,
        second_observation_id: int, outcome: str, *,
        origin: str = "human_direct", reviewer_key: str | None = None,
        session_id: int | None = None,
        selection_provenance: Mapping[str, Any] | None = None,
        supersedes_event_id: int | None = None,
        submission_key: str | None = None,
    ) -> int:
        """Atomically append a human pair judgment; never collapse independent repeats."""
        first, second = int(first_observation_id), int(second_observation_id)
        if first == second:
            raise ValueError("Cannot compare an observation with itself.")
        if outcome not in {"first_higher", "second_higher", "parity", "unsure"}:
            raise ValueError("Unknown Scale comparison outcome.")
        if not isinstance(origin, str) or not origin.strip():
            raise ValueError("A comparison origin is required.")
        if reviewer_key is not None and (
            not isinstance(reviewer_key, str) or not reviewer_key.strip()
        ):
            raise ValueError("reviewer_key must be a nonempty string or None.")
        if submission_key is not None and (
            not isinstance(submission_key, str) or not submission_key.strip()
        ):
            raise ValueError("submission_key must be a nonempty string or None.")
        if selection_provenance is not None and not isinstance(selection_provenance, Mapping):
            raise TypeError("selection_provenance must be a mapping.")
        provenance = dict(selection_provenance or {})
        if not all(isinstance(key, str) for key in provenance):
            raise ValueError("Selection provenance keys must be strings.")
        try:
            provenance_json = json.dumps(provenance, sort_keys=True, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ValueError("Selection provenance must be JSON-compatible.") from error
        if len(provenance_json) > 16384:
            raise ValueError("Selection provenance is too large.")
        # Compare the same canonical values that are written to SQLite.
        # JSON roundtripping converts accepted tuples to lists, for example.
        normalized_provenance = json.loads(provenance_json)
        normalized_origin = origin.strip()
        low, high = sorted((first, second))
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            # Check idempotency first: a network retry after the Scale has been
            # revised still returns the original saved event.
            if submission_key is not None:
                previous = connection.execute(
                    "SELECT e.*, v.scale_id FROM scale_comparison_events AS e "
                    "JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id "
                    "WHERE e.submission_key = ?", (submission_key,),
                ).fetchone()
                if previous is not None:
                    payload_matches = (
                        int(previous["scale_id"]) == int(scale_id)
                        and int(previous["presented_first_id"]) == first
                        and int(previous["presented_second_id"]) == second
                        and str(previous["outcome"]) == outcome
                        and str(previous["origin"]) == normalized_origin
                        and previous["reviewer_key"] == reviewer_key
                        and previous["session_id"] == session_id
                        and json.loads(previous["selection_provenance_json"]) == normalized_provenance
                        and previous["supersedes_event_id"] == supersedes_event_id
                    )
                    if not payload_matches:
                        raise ValueError("submission_key was reused with a different judgment.")
                    return int(previous["comparison_event_id"])
            version = connection.execute(
                """SELECT scale_version_id FROM scale_versions
                   WHERE scale_id = ? ORDER BY version_number DESC LIMIT 1""",
                (int(scale_id),),
            ).fetchone()
            if version is None:
                raise KeyError(f"Unknown scale_id: {scale_id}")
            version_id = int(version[0])
            for observation_id in (low, high):
                item = connection.execute(
                    "SELECT kind FROM observations WHERE observation_id = ?",
                    (observation_id,),
                ).fetchone()
                if item is None:
                    raise KeyError(f"Unknown observation_id: {observation_id}")
                # Span comparisons require explicit representation eligibility,
                # which is not yet part of this evidence-only API.
                if item["kind"] != "atomic":
                    raise ValueError("Only stable atomic observations are currently comparable.")
            if session_id is not None and connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (int(session_id),),
            ).fetchone() is None:
                raise KeyError(f"Unknown session_id: {session_id}")
            if supersedes_event_id is not None:
                prior = connection.execute(
                    "SELECT * FROM scale_comparison_events WHERE comparison_event_id = ?",
                    (int(supersedes_event_id),),
                ).fetchone()
                if prior is None:
                    raise KeyError(f"Unknown supersedes_event_id: {supersedes_event_id}")
                if (int(prior["scale_version_id"]) != version_id
                        or int(prior["observation_low_id"]) != low
                        or int(prior["observation_high_id"]) != high):
                    raise ValueError("Corrections must retain the Scale version and canonical pair.")
                if prior["reviewer_key"] != reviewer_key:
                    raise ValueError("A correction must retain the original reviewer identity.")
                branched = connection.execute(
                    "SELECT 1 FROM scale_comparison_events WHERE supersedes_event_id = ?",
                    (int(supersedes_event_id),),
                ).fetchone()
                if branched is not None:
                    raise ValueError("An already corrected judgment cannot be corrected again; correct its terminal event.")
            cursor = connection.execute(
                """INSERT INTO scale_comparison_events (
                    scale_version_id, observation_low_id, observation_high_id,
                    presented_first_id, presented_second_id, outcome, origin,
                    reviewer_key, session_id, selection_provenance_json,
                    supersedes_event_id, submission_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (version_id, low, high, first, second, outcome, normalized_origin,
                 reviewer_key, session_id, provenance_json,
                 supersedes_event_id, submission_key, utc_now()),
            )
            return int(cursor.lastrowid)

    def scale_comparisons(
        self, scale_id: int, *, version_number: int | None = None,
        effective_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Read full history or unsuperseded judgments.

        The event-level outcome_usable flag means only that a judgment is
        not a skip. Use scale_training_comparisons to apply supersession,
        definition-version, and current-eligibility restrictions.
        """
        with self.connect() as connection:
            if connection.execute(
                "SELECT 1 FROM scales WHERE scale_id = ?", (int(scale_id),),
            ).fetchone() is None:
                raise KeyError(f"Unknown scale_id: {scale_id}")
            where = ["v.scale_id = ?"]
            params: list[Any] = [int(scale_id)]
            if version_number is not None:
                if connection.execute(
                    "SELECT 1 FROM scale_versions WHERE scale_id = ? AND version_number = ?",
                    (int(scale_id), int(version_number)),
                ).fetchone() is None:
                    raise KeyError(f"Unknown scale version: {scale_id}/{version_number}")
                where.append("v.version_number = ?")
                params.append(int(version_number))
            if effective_only:
                where.append(
                    "NOT EXISTS (SELECT 1 FROM scale_comparison_events AS correction "
                    "WHERE correction.supersedes_event_id = e.comparison_event_id)"
                )
            rows = connection.execute(
                """SELECT e.*, v.scale_id, v.version_number
                   FROM scale_comparison_events AS e
                   JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id
                   WHERE """ + " AND ".join(where) +
                " ORDER BY e.comparison_event_id", params,
            ).fetchall()
        return [_scale_comparison_row(row) for row in rows]

    def scale_comparison_history_page(
        self, scale_id: int, *, page: int = 1, page_size: int = 60,
    ) -> tuple[list[dict[str, Any]], int, int]:
        """Page complete, immutable comparison history, including superseded events."""
        if page_size < 1 or page_size > 200:
            raise ValueError("History page size must be between 1 and 200.")
        with self.connect() as connection:
            if connection.execute(
                "SELECT 1 FROM scales WHERE scale_id = ?", (int(scale_id),),
            ).fetchone() is None:
                raise KeyError(f"Unknown scale_id: {scale_id}")
            total = int(connection.execute(
                "SELECT COUNT(*) FROM scale_comparison_events AS e "
                "JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id "
                "WHERE v.scale_id = ?", (int(scale_id),),
            ).fetchone()[0])
            pages = max(1, (total + page_size - 1) // page_size)
            current_page = max(1, min(int(page), pages))
            rows = connection.execute(
                """SELECT e.*, v.scale_id, v.version_number,
                          EXISTS (
                              SELECT 1 FROM scale_comparison_events AS correction
                              WHERE correction.supersedes_event_id = e.comparison_event_id
                          ) AS is_superseded
                   FROM scale_comparison_events AS e
                   JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id
                   WHERE v.scale_id = ?
                   ORDER BY e.comparison_event_id DESC LIMIT ? OFFSET ?""",
                (int(scale_id), int(page_size), (current_page - 1) * page_size),
            ).fetchall()
        return [
            {**_scale_comparison_row(row), "is_superseded": bool(row["is_superseded"])}
            for row in rows
        ], total, current_page

    def scale_comparison_event(
        self, scale_id: int, event_id: int,
    ) -> dict[str, Any] | None:
        """Get one historical event for correction without scanning a large batch."""
        with self.connect() as connection:
            row = connection.execute(
                """SELECT e.*, v.scale_id, v.version_number,
                          EXISTS (
                              SELECT 1 FROM scale_comparison_events AS correction
                              WHERE correction.supersedes_event_id = e.comparison_event_id
                          ) AS is_superseded
                   FROM scale_comparison_events AS e
                   JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id
                   WHERE v.scale_id = ? AND e.comparison_event_id = ?""",
                (int(scale_id), int(event_id)),
            ).fetchone()
        return (
            {**_scale_comparison_row(row), "is_superseded": bool(row["is_superseded"])}
            if row is not None else None
        )

    def scale_existing_pairs(
        self, scale_id: int, observation_ids: Sequence[int],
    ) -> set[tuple[int, int]]:
        """Find previously compared canonical pairs within a small candidate batch."""
        ids = list(dict.fromkeys(int(item) for item in observation_ids))
        if len(ids) < 2:
            return set()
        if len(ids) > 400:
            raise ValueError("Pair candidate lookup requires at most 400 observations.")
        placeholders = ", ".join("?" for _ in ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"""SELECT DISTINCT e.observation_low_id, e.observation_high_id
                    FROM scale_comparison_events AS e
                    WHERE e.scale_version_id IN (
                        SELECT scale_version_id FROM scale_versions WHERE scale_id = ?
                    )
                    AND e.observation_low_id IN ({placeholders})
                    AND e.observation_high_id IN ({placeholders})""",
                (int(scale_id), *ids, *ids),
            ).fetchall()
        return {(int(row[0]), int(row[1])) for row in rows}

    def scale_pair_history_count(
        self, scale_id: int, first: int, second: int,
    ) -> int:
        low, high = sorted((int(first), int(second)))
        with self.connect() as connection:
            row = connection.execute(
                """SELECT COUNT(*) FROM scale_comparison_events AS e
                   JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id
                   WHERE v.scale_id = ? AND e.observation_low_id = ?
                     AND e.observation_high_id = ?""",
                (int(scale_id), low, high),
            ).fetchone()
        return int(row[0])

    def scale_training_comparisons(self, scale_id: int) -> list[dict[str, Any]]:
        """Return current, eligible human judgments for later Scale fitting.

        The stored history may include nonhuman origins for provenance. Only
        explicitly human-prefixed origins (human_direct, human_imported, etc.)
        contribute human evidence; skips are never training judgments.
        """
        current = self.get_scale(scale_id)
        events = [
            item for item in self.scale_comparisons(
                scale_id, version_number=current["version_number"], effective_only=True,
            )
            if item["outcome_usable"]
            and item["origin"].startswith("human_")
            and len(item["origin"]) > len("human_")
        ]
        ids = list(dict.fromkeys(
            obs for item in events
            for obs in (item["observation_low_id"], item["observation_high_id"])
        ))
        eligible = set(self.eligible_scale_observation_ids(scale_id, ids))
        return [
            item for item in events
            if item["observation_low_id"] in eligible
            and item["observation_high_id"] in eligible
        ]

    # A hard cap prevents an accidental many-million-row batch. Above the cap
    # the researcher can create an ordinary Scale instead; nothing is truncated.
    _MAX_CODE_BOOTSTRAP_COMPARISONS = 100_000

    def _human_code_bootstrap_snapshot(
        self, connection: sqlite3.Connection, code_id: int,
    ) -> tuple[dict[str, Any], list[int], list[int]]:
        """Current effective human labels on atomic observations, in stable order."""
        code_version = connection.execute(
            "SELECT version_number FROM code_versions WHERE code_id = ? "
            "ORDER BY version_number DESC LIMIT 1", (int(code_id),),
        ).fetchone()
        if code_version is None:
            raise KeyError(f"Unknown code_id: {code_id}")
        present: list[int] = []
        absent: list[int] = []
        digest = hashlib.sha256(f"code:{code_id}:v{code_version[0]}|".encode())
        rows = connection.execute(
            """SELECT ca.observation_id, ca.value, ca.annotation_event_id
               FROM current_annotations AS ca
               JOIN observations AS o ON o.observation_id = ca.observation_id
               WHERE ca.code_id = ? AND o.kind = 'atomic'
                 AND ca.value IN ('positive', 'negative')
                 AND substr(ca.origin, 1, 6) = 'human_'
                 AND length(ca.origin) > 6
               ORDER BY ca.observation_id""",
            (int(code_id),),
        )
        for row in rows:
            observation_id = int(row["observation_id"])
            if row["value"] == "positive":
                present.append(observation_id)
            else:
                absent.append(observation_id)
            digest.update(
                f"{observation_id}:{row['value']}:{row['annotation_event_id']}|".encode()
            )
        comparisons = len(present) * len(absent)
        preview = {
            "code_id": int(code_id),
            "code_version": int(code_version[0]),
            "present": len(present),
            "absent": len(absent),
            "comparisons": comparisons,
            "fingerprint": digest.hexdigest(),
            "limit": self._MAX_CODE_BOOTSTRAP_COMPARISONS,
        }
        return preview, present, absent

    def code_scale_bootstrap_preview(self, code_id: int) -> dict[str, Any]:
        """Preview the full human Present x Absent Cartesian product."""
        with self.connect() as connection:
            preview, _, _ = self._human_code_bootstrap_snapshot(connection, int(code_id))
        return preview

    def bootstrap_existing_scale_from_code(
        self, scale_id: int, code_id: int, *,
        expected_preview: Mapping[str, Any], submission_key: str,
        session_id: int | None = None, expected_scale_version: int | None = None,
    ) -> dict[str, Any]:
        """Atomically add an entire Code-derived Cartesian batch to an existing Scale.

        This uses normal human comparison events and the same snapshot/cap policy
        as creation-time bootstrapping. No independent evidence category is added.
        """
        if (not isinstance(submission_key, str) or len(submission_key) != 32
                or any(letter not in "0123456789abcdef" for letter in submission_key)):
            raise ValueError("A valid bootstrap submission key is required.")
        if not isinstance(expected_preview, Mapping):
            raise ValueError("Review the Code comparison counts before confirming.")
        scale_id, code_id = int(scale_id), int(code_id)
        prefix = f"scale-bootstrap-{submission_key}-{scale_id}-{code_id}-"
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute(
                "SELECT scale_version_id, version_number FROM scale_versions WHERE scale_id = ? "
                "ORDER BY version_number DESC LIMIT 1", (scale_id,),
            ).fetchone()
            if version is None:
                raise KeyError(f"Unknown scale_id: {scale_id}")
            version_id = int(version["scale_version_id"])
            previous = connection.execute(
                "SELECT v.scale_id, e.scale_version_id, e.session_id, e.submission_key "
                "FROM scale_comparison_events AS e "
                "JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id "
                "WHERE e.submission_key LIKE ? LIMIT 1",
                (f"scale-bootstrap-{submission_key}-%",),
            ).fetchone()
            if previous is not None:
                if (not str(previous["submission_key"]).startswith(prefix)
                        or int(previous["scale_id"]) != scale_id
                        or previous["session_id"] != session_id):
                    raise ValueError("Bootstrap submission key was reused with different details.")
                total = int(connection.execute(
                    "SELECT COUNT(*) FROM scale_comparison_events "
                    "WHERE submission_key LIKE ?", (f"{prefix}%",),
                ).fetchone()[0])
                if total != int(expected_preview.get("comparisons", -1)):
                    raise ValueError("Bootstrap retry count differs from the original batch.")
                return {"scale_id": scale_id, "comparisons_created": total, "retried": True}
            if (expected_scale_version is not None
                    and int(version["version_number"]) != int(expected_scale_version)):
                raise ValueError(
                    "The Scale definition changed after preview. Review the bootstrap again."
                )
            snapshot, present, absent = self._human_code_bootstrap_snapshot(
                connection, code_id,
            )
            if snapshot != dict(expected_preview):
                raise ValueError(
                    "The Code's human annotations changed after preview. "
                    "Review the counts again before bootstrapping."
                )
            if not present or not absent:
                raise ValueError("Bootstrapping requires human Present and Absent observations.")
            total = int(snapshot["comparisons"])
            if total > self._MAX_CODE_BOOTSTRAP_COMPARISONS:
                raise ValueError(
                    f"Bootstrapping would create {total:,} comparisons, above the "
                    f"{self._MAX_CODE_BOOTSTRAP_COMPARISONS:,} safety limit."
                )
            if session_id is not None and connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (int(session_id),),
            ).fetchone() is None:
                raise ValueError("The active session is no longer available.")
            now = utc_now()
            connection.executemany(
                """INSERT INTO scale_comparison_events (
                    scale_version_id, observation_low_id, observation_high_id,
                    presented_first_id, presented_second_id, outcome, origin,
                    reviewer_key, session_id, selection_provenance_json,
                    supersedes_event_id, submission_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (version_id, min(first, second), max(first, second),
                     first, second, "first_higher", "human_direct",
                     None, session_id, "{}", None, f"{prefix}{index}", now)
                    for index, (first, second) in enumerate(
                        (first, second) for first in present for second in absent
                    )
                ),
            )
            written = int(connection.execute(
                "SELECT COUNT(*) FROM scale_comparison_events "
                "WHERE submission_key LIKE ?", (f"{prefix}%",),
            ).fetchone()[0])
            if written != total:
                raise RuntimeError("Incomplete bootstrap batch; rolling back.")
            return {"scale_id": scale_id, "comparisons_created": written, "retried": False}

    def create_scale_from_code(
        self, name: str, description: str, code_id: int, *,
        expected_preview: Mapping[str, Any], submission_key: str,
        session_id: int | None = None,
    ) -> dict[str, Any]:
        """Commit the independent Scale and every normal human comparison atomically.

        The opaque submission key uses existing event idempotency. No new evidence
        type, weight, or provenance field is created. No partial batch is committed.
        """
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Scale name may not be empty.")
        if (not isinstance(submission_key, str) or len(submission_key) != 32
                or any(letter not in "0123456789abcdef" for letter in submission_key)):
            raise ValueError("A valid creation submission key is required.")
        if not isinstance(expected_preview, Mapping):
            raise ValueError("Review the Code comparison counts before confirming.")
        code_id = int(code_id)
        prefix = f"scale-init-{submission_key}-{code_id}-"
        now = utc_now()
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            previous = connection.execute(
                """SELECT v.scale_id, e.submission_key
                   FROM scale_comparison_events AS e
                   JOIN scale_versions AS v ON v.scale_version_id = e.scale_version_id
                   WHERE e.submission_key LIKE ? LIMIT 1""",
                (f"scale-init-{submission_key}-%",),
            ).fetchone()
            if previous is not None:
                if not str(previous["submission_key"]).startswith(prefix):
                    raise ValueError("This creation key was already used for a different Code.")
                scale_id = int(previous["scale_id"])
                version = connection.execute(
                    "SELECT name, description_markdown FROM scale_versions "
                    "WHERE scale_id = ? AND version_number = 1",
                    (scale_id,),
                ).fetchone()
                count = int(connection.execute(
                    "SELECT COUNT(*) FROM scale_comparison_events AS e "
                    "JOIN scale_versions AS v ON e.scale_version_id = v.scale_version_id "
                    "WHERE v.scale_id = ? AND e.submission_key LIKE ?",
                    (scale_id, f"{prefix}%"),
                ).fetchone()[0])
                first_session = connection.execute(
                    "SELECT session_id FROM scale_comparison_events "
                    "WHERE submission_key = ?", (f"{prefix}0",),
                ).fetchone()
                if (version is None or version["name"] != clean_name
                        or version["description_markdown"] != description
                        or count != expected_preview.get("comparisons")
                        or first_session is None
                        or first_session["session_id"] != session_id):
                    raise ValueError("Creation key was reused with different Scale details.")
                return {
                    "scale_id": scale_id, "comparisons_created": count, "retried": True,
                }

            snapshot, present, absent = self._human_code_bootstrap_snapshot(
                connection, code_id,
            )
            if snapshot != dict(expected_preview):
                raise ValueError(
                    "The Code's effective human annotations changed after preview. "
                    "Review the counts again before creating this Scale."
                )
            if not present or not absent:
                raise ValueError(
                    "Bootstrapping requires at least one human Present and one human Absent "
                    "atomic observation. Create the Scale without bootstrapping instead."
                )
            total = snapshot["comparisons"]
            if total > self._MAX_CODE_BOOTSTRAP_COMPARISONS:
                raise ValueError(
                    f"Bootstrapping would create {total:,} comparisons, above the "
                    f"{self._MAX_CODE_BOOTSTRAP_COMPARISONS:,} safety limit. "
                    "No Scale or comparisons were created."
                )
            if session_id is not None and connection.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?", (int(session_id),),
            ).fetchone() is None:
                raise ValueError("The active session is no longer available.")
            identity = connection.execute(
                "INSERT INTO constructs(type, created_at) VALUES ('scale', ?)",
                (now,),
            )
            scale_id = int(identity.lastrowid)
            connection.execute(
                "INSERT INTO scales(scale_id, eligibility_spec_json, "
                "eligibility_revision, updated_at) VALUES (?, ?, 1, ?)",
                (scale_id, '{"kind":"all"}', now),
            )
            version = connection.execute(
                "INSERT INTO scale_versions(scale_id, version_number, name, "
                "description_markdown, created_at) VALUES (?, 1, ?, ?, ?)",
                (scale_id, clean_name, description, now),
            )
            version_id = int(version.lastrowid)
            connection.executemany(
                """INSERT INTO scale_comparison_events(
                    scale_version_id, observation_low_id, observation_high_id,
                    presented_first_id, presented_second_id, outcome, origin,
                    reviewer_key, session_id, selection_provenance_json,
                    supersedes_event_id, submission_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (version_id, min(first, second), max(first, second),
                     first, second, "first_higher", "human_direct",
                     None, session_id, "{}", None,
                     f"{prefix}{index}", now)
                    for index, (first, second) in enumerate(
                        (first, second)
                        for first in present for second in absent
                    )
                ),
            )
            written = int(connection.execute(
                "SELECT COUNT(*) FROM scale_comparison_events WHERE scale_version_id = ?",
                (version_id,),
            ).fetchone()[0])
            if written != total:
                raise RuntimeError(
                    f"Expected {total} comparisons but wrote {written}; "
                    "rolling back the entire bootstrap."
                )
            return {
                "scale_id": scale_id, "comparisons_created": written, "retried": False,
            }

    def create_scale(
        self, name: str, description: str = "",
        eligibility: Mapping[str, Any] | None = None,
    ) -> int:
        """Create an independent Scale with its first immutable definition version."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Scale name may not be empty.")
        if eligibility is not None and not isinstance(eligibility, Mapping):
            raise TypeError("Scale eligibility must be a JSON object or None.")
        now = utc_now()
        with self.connect() as connection:
            eligibility_spec = self._validated_scale_eligibility(eligibility, connection)
            eligibility_json = json.dumps(
                eligibility_spec, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            identity = connection.execute(
                "INSERT INTO constructs(type, created_at) VALUES ('scale', ?)",
                (now,),
            )
            if identity.lastrowid is None:
                raise RuntimeError("SQLite did not return a construct ID.")
            scale_id = int(identity.lastrowid)
            connection.execute(
                """INSERT INTO scales(
                    scale_id, eligibility_spec_json, eligibility_revision, updated_at
                ) VALUES (?, ?, 1, ?)""",
                (scale_id, eligibility_json, now),
            )
            connection.execute(
                """INSERT INTO scale_versions(
                    scale_id, version_number, name, description_markdown, created_at
                ) VALUES (?, 1, ?, ?, ?)""",
                (scale_id, clean_name, description, now),
            )
            return scale_id

    def update_scale(self, scale_id: int, name: str, description: str) -> int:
        """Append a Scale definition revision; retain every previous version."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Scale name may not be empty.")
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT 1 FROM scales WHERE scale_id = ?", (int(scale_id),)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown scale_id: {scale_id}")
            version_number = int(connection.execute(
                """SELECT COALESCE(MAX(version_number), 0) + 1
                   FROM scale_versions WHERE scale_id = ?""", (int(scale_id),)
            ).fetchone()[0])
            now = utc_now()
            cursor = connection.execute(
                """INSERT INTO scale_versions(
                    scale_id, version_number, name, description_markdown, created_at
                ) VALUES (?, ?, ?, ?, ?)""",
                (int(scale_id), version_number, clean_name, description, now),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a Scale version ID.")
            connection.execute(
                "UPDATE scales SET updated_at = ? WHERE scale_id = ?",
                (now, int(scale_id)),
            )
            return int(cursor.lastrowid)

    def list_scales(self) -> list[dict[str, Any]]:
        """Return the latest definition of each Scale, in identity order."""
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT s.scale_id, c.created_at, s.eligibility_spec_json,
                          s.eligibility_revision, s.updated_at,
                          sv.scale_version_id, sv.version_number, sv.name,
                          sv.description_markdown, sv.created_at AS version_created_at
                   FROM scales AS s
                   JOIN constructs AS c ON c.construct_id = s.scale_id
                   JOIN scale_versions AS sv ON sv.scale_version_id = (
                       SELECT sv2.scale_version_id FROM scale_versions AS sv2
                       WHERE sv2.scale_id = s.scale_id
                       ORDER BY sv2.version_number DESC LIMIT 1
                   )
                   ORDER BY s.scale_id"""
            ).fetchall()
        return [_scale_version_row(row) for row in rows]

    def get_scale(
        self, scale_id: int, version_number: int | None = None
    ) -> dict[str, Any]:
        """Read a Scale definition version and its current eligibility settings."""
        query = """SELECT s.scale_id, c.created_at, s.eligibility_spec_json,
                          s.eligibility_revision, s.updated_at,
                          sv.scale_version_id, sv.version_number, sv.name,
                          sv.description_markdown, sv.created_at AS version_created_at
                   FROM scales AS s
                   JOIN constructs AS c ON c.construct_id = s.scale_id
                   JOIN scale_versions AS sv ON sv.scale_id = s.scale_id
                   WHERE s.scale_id = ?"""
        parameters: tuple[Any, ...] = (int(scale_id),)
        if version_number is not None:
            query += " AND sv.version_number = ?"
            parameters = (int(scale_id), int(version_number))
        query += " ORDER BY sv.version_number DESC LIMIT 1"
        with self.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        if row is None:
            raise KeyError(f"Unknown scale/version: {scale_id}/{version_number}")
        return _scale_version_row(row)

    def scale_versions(self, scale_id: int) -> list[dict[str, Any]]:
        """Return every immutable definition revision of a Scale."""
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT s.scale_id, c.created_at, s.eligibility_spec_json,
                          s.eligibility_revision, s.updated_at,
                          sv.scale_version_id, sv.version_number, sv.name,
                          sv.description_markdown, sv.created_at AS version_created_at
                   FROM scales AS s
                   JOIN constructs AS c ON c.construct_id = s.scale_id
                   JOIN scale_versions AS sv ON sv.scale_id = s.scale_id
                   WHERE s.scale_id = ? ORDER BY sv.version_number""",
                (int(scale_id),),
            ).fetchall()
        if not rows:
            raise KeyError(f"Unknown scale_id: {scale_id}")
        return [_scale_version_row(row) for row in rows]

    def list_constructs(self) -> list[dict[str, Any]]:
        """Union the two authoritative definition histories without copying them."""
        records = [
            _construct_record(row, "code") for row in self.list_codes()
        ] + [
            _construct_record(row, "scale") for row in self.list_scales()
        ]
        return sorted(records, key=lambda row: int(row["construct_id"]))

    def get_construct(
        self, construct_id: int, version_number: int | None = None
    ) -> dict[str, Any]:
        """Resolve a shared ID through the appropriate type-specific version table."""
        with self.connect() as connection:
            identity = connection.execute(
                "SELECT type FROM constructs WHERE construct_id = ?",
                (int(construct_id),),
            ).fetchone()
        if identity is None:
            raise KeyError(f"Unknown construct_id: {construct_id}")
        kind = str(identity["type"])
        record = (
            self.get_code(int(construct_id), version_number)
            if kind == "code"
            else self.get_scale(int(construct_id), version_number)
        )
        return _construct_record(record, kind)

    def create_code(self, name: str, definition: str = "") -> int:
        """Create a code and its first append-only description version."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Code name may not be empty.")
        now = utc_now()
        with self.connect() as connection:
            identity = connection.execute(
                "INSERT INTO constructs(type, created_at) VALUES ('code', ?)",
                (now,),
            )
            if identity.lastrowid is None:
                raise RuntimeError("SQLite did not return a construct ID.")
            code_id = int(identity.lastrowid)
            connection.execute(
                "INSERT INTO codes(code_id, name, definition, created_at) VALUES (?, ?, ?, ?)",
                (code_id, clean_name, definition, now),
            )
            version_cursor = connection.execute(
                """
                INSERT INTO code_versions(
                    code_id, version_number, name, description_markdown, created_at
                ) VALUES (?, 1, ?, ?, ?)
                """,
                (code_id, clean_name, definition, now),
            )
            if version_cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a code version ID.")
            version_id = int(version_cursor.lastrowid)
            connection.executemany(
                "INSERT INTO code_version_hashtags(code_version_id, hashtag) VALUES (?, ?)",
                ((version_id, tag) for tag in _extract_hashtags(definition)),
            )
            return code_id

    def update_code(self, code_id: int, *, name: str, description: str) -> int:
        """Append a new code label/description version without rewriting history."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Code name may not be empty.")
        with self.connect() as connection:
            exists = connection.execute(
                "SELECT 1 FROM codes WHERE code_id = ?", (code_id,)
            ).fetchone()
            if exists is None:
                raise KeyError(f"Unknown code_id: {code_id}")
            version_number = int(connection.execute(
                "SELECT COALESCE(MAX(version_number), 0) + 1 FROM code_versions WHERE code_id = ?",
                (code_id,),
            ).fetchone()[0])
            cursor = connection.execute(
                """
                INSERT INTO code_versions(
                    code_id, version_number, name, description_markdown, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (code_id, version_number, clean_name, description, utc_now()),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a code version ID.")
            version_id = int(cursor.lastrowid)
            connection.executemany(
                "INSERT INTO code_version_hashtags(code_version_id, hashtag) VALUES (?, ?)",
                ((version_id, tag) for tag in _extract_hashtags(description)),
            )
            # Keep the legacy columns as a latest-version cache while the
            # append-only code_versions table remains authoritative.
            connection.execute(
                "UPDATE codes SET name = ?, definition = ? WHERE code_id = ?",
                (clean_name, description, code_id),
            )
            return version_id

    def list_codes(self) -> list[dict[str, Any]]:
        """List codes with their latest version in creation order."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT c.code_id, c.created_at, cv.code_version_id, cv.version_number,
                       cv.name, cv.description_markdown, cv.created_at AS version_created_at
                FROM codes c
                JOIN code_versions cv ON cv.code_version_id = (
                    SELECT cv2.code_version_id FROM code_versions cv2
                    WHERE cv2.code_id = c.code_id
                    ORDER BY cv2.version_number DESC LIMIT 1
                )
                ORDER BY c.code_id
                """
            ).fetchall()
        return [_code_version_row(row) for row in rows]

    def get_code(self, code_id: int, version_number: int | None = None) -> dict[str, Any]:
        """Return one code version; latest when no version is requested."""
        query = """
            SELECT c.code_id, c.created_at, cv.code_version_id, cv.version_number,
                   cv.name, cv.description_markdown, cv.created_at AS version_created_at
            FROM codes c JOIN code_versions cv ON cv.code_id = c.code_id
            WHERE c.code_id = ?
        """
        parameters: tuple[Any, ...] = (code_id,)
        if version_number is not None:
            query += " AND cv.version_number = ?"
            parameters = (code_id, int(version_number))
        query += " ORDER BY cv.version_number DESC LIMIT 1"
        with self.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
            if row is None:
                raise KeyError(f"Unknown code/version: {code_id}/{version_number}")
            result = _code_version_row(row)
            result["hashtags"] = [
                str(item["hashtag"]) for item in connection.execute(
                    "SELECT hashtag FROM code_version_hashtags WHERE code_version_id = ? ORDER BY hashtag",
                    (int(row["code_version_id"]),),
                ).fetchall()
            ]
        return result

    def code_versions(self, code_id: int) -> list[dict[str, Any]]:
        """Return every immutable version for one code."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT c.code_id, c.created_at, cv.code_version_id, cv.version_number,
                       cv.name, cv.description_markdown, cv.created_at AS version_created_at
                FROM codes c JOIN code_versions cv ON cv.code_id = c.code_id
                WHERE c.code_id = ? ORDER BY cv.version_number
                """,
                (code_id,),
            ).fetchall()
        if not rows:
            raise KeyError(f"Unknown code_id: {code_id}")
        return [_code_version_row(row) for row in rows]

    def code_hashtags(self) -> list[str]:
        """Return hashtags attached to latest code descriptions."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT cvh.hashtag
                FROM codes c
                JOIN code_versions cv ON cv.code_version_id = (
                    SELECT cv2.code_version_id FROM code_versions cv2
                    WHERE cv2.code_id = c.code_id ORDER BY cv2.version_number DESC LIMIT 1
                )
                JOIN code_version_hashtags cvh ON cvh.code_version_id = cv.code_version_id
                ORDER BY cvh.hashtag COLLATE NOCASE
                """
            ).fetchall()
        return [str(row["hashtag"]) for row in rows]

    def search_codes(
        self, *, query: str = "", scope: str = "full", hashtags: Iterable[str] = ()
    ) -> list[dict[str, Any]]:
        """Search current code versions with one batched hashtag lookup."""
        if scope not in {"full", "label"}:
            raise ValueError("scope must be 'full' or 'label'")
        needle = query.strip().casefold()
        selected = {str(tag).strip().lstrip("#").casefold() for tag in hashtags if str(tag).strip().lstrip("#")}
        versions = self.list_codes()
        with self.connect() as connection:
            tags = connection.execute(
                """
                SELECT cvh.code_version_id, cvh.hashtag
                FROM codes c
                JOIN code_versions cv ON cv.code_version_id = (
                    SELECT cv2.code_version_id FROM code_versions cv2
                    WHERE cv2.code_id = c.code_id
                    ORDER BY cv2.version_number DESC LIMIT 1
                )
                JOIN code_version_hashtags cvh ON cvh.code_version_id = cv.code_version_id
                ORDER BY cvh.code_version_id, cvh.hashtag
                """
            ).fetchall()
        tags_by_version: dict[int, list[str]] = {}
        for row in tags:
            tags_by_version.setdefault(int(row["code_version_id"]), []).append(str(row["hashtag"]))
        results: list[dict[str, Any]] = []
        for version in versions:
            code = dict(version)
            code["hashtags"] = tags_by_version.get(int(code["code_version_id"]), [])
            haystack = str(code["name"])
            if scope == "full":
                haystack += "\n" + str(code["description"])
            if needle and needle not in haystack.casefold():
                continue
            if selected and not selected.issubset({str(tag).casefold() for tag in code["hashtags"]}):
                continue
            results.append(code)
        return results

    def positive_observations_for_code(self, code_id: int) -> list[dict[str, Any]]:
        """Return all observations currently labeled positive for one code."""
        return self.observations_for_code_judgment(code_id, "positive")

    def observations_for_code_judgment(
        self, code_id: int, value: str
    ) -> list[dict[str, Any]]:
        """Return observations with the requested effective human judgment."""
        if value not in {"positive", "negative", "unsure"}:
            raise ValueError("Unknown code judgment.")
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT o.observation_id, o.kind, o.text, o.created_at,
                       u.unit_id, u.row_position, u.user_key_json, u.metadata_json,
                       te.code_id AS teaching_code_id,
                       te.label AS teaching_label,
                       te.status AS teaching_status, te.note AS teaching_note
                FROM current_annotations ca
                JOIN observations o ON o.observation_id = ca.observation_id
                LEFT JOIN units u ON u.observation_id = o.observation_id
                LEFT JOIN teaching_examples te ON te.observation_id = o.observation_id
                WHERE ca.code_id = ? AND ca.value = ?
                  AND (o.kind != 'teaching_example' OR te.status != 'deleted')
                ORDER BY CASE o.kind WHEN 'atomic' THEN 0 WHEN 'span' THEN 1 ELSE 2 END,
                         COALESCE(u.row_position, o.observation_id), o.observation_id
                """,
                (code_id, value),
            ).fetchall()
        return [_observation_row(row) for row in rows]

    def positive_units_for_code(self, code_id: int) -> list[dict[str, Any]]:
        """Return atomic observations currently labeled positive for one code."""
        return [
            row for row in self.positive_observations_for_code(code_id)
            if row["kind"] == "atomic"
        ]

    def annotate(
        self,
        *,
        observation_id: int,
        code_id: int,
        value: str,
        origin: str = "human_direct",
        classifier_fit_id: int | None = None,
    ) -> int:
        """Append a positive, negative, or unsure assignment event."""
        if value not in {"positive", "negative", "unsure"}:
            raise ValueError("value must be 'positive', 'negative', or 'unsure'")
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO annotation_events(
                    observation_id, code_id, value, origin, created_at, classifier_fit_id
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (observation_id, code_id, value, origin, utc_now(), classifier_fit_id),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an annotation event ID.")
            return int(cursor.lastrowid)

    def current_annotation(
        self, *, observation_id: int, code_id: int
    ) -> dict[str, Any] | None:
        """Return the current assignment for one observation-code pair."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM current_annotations
                WHERE observation_id = ? AND code_id = ?
                """,
                (int(observation_id), int(code_id)),
            ).fetchone()
        if row is None:
            return None
        return {
            "annotation_event_id": int(row["annotation_event_id"]),
            "observation_id": int(row["observation_id"]),
            "unit_id": int(row["unit_id"]) if row["unit_id"] is not None else None,
            "code_id": int(row["code_id"]),
            "value": str(row["value"]),
            "origin": str(row["origin"]),
            "created_at": str(row["created_at"]),
            "classifier_fit_id": (
                int(row["classifier_fit_id"])
                if row["classifier_fit_id"] is not None
                else None
            ),
        }

    def current_annotations_for_observation(
        self, observation_id: int
    ) -> list[dict[str, Any]]:
        """Return all current code assignments for one observation in one query."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM current_annotations
                WHERE observation_id = ?
                ORDER BY code_id
                """,
                (int(observation_id),),
            ).fetchall()
        return [
            {
                "annotation_event_id": int(row["annotation_event_id"]),
                "observation_id": int(row["observation_id"]),
                "unit_id": int(row["unit_id"]) if row["unit_id"] is not None else None,
                "code_id": int(row["code_id"]),
                "value": str(row["value"]),
                "origin": str(row["origin"]),
                "created_at": str(row["created_at"]),
                "classifier_fit_id": (
                    int(row["classifier_fit_id"])
                    if row["classifier_fit_id"] is not None
                    else None
                ),
            }
            for row in rows
        ]

    def current_annotations(self, code_id: int | None = None) -> list[dict[str, Any]]:
        """Return current assignment states, optionally for one code."""
        query = "SELECT * FROM current_annotations"
        parameters: tuple[Any, ...] = ()
        if code_id is not None:
            query += " WHERE code_id = ?"
            parameters = (code_id,)
        query += " ORDER BY observation_id, code_id"
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {
                "annotation_event_id": int(row["annotation_event_id"]),
                "observation_id": int(row["observation_id"]),
                "unit_id": int(row["unit_id"]) if row["unit_id"] is not None else None,
                "code_id": int(row["code_id"]),
                "value": str(row["value"]),
                "origin": str(row["origin"]),
                "created_at": str(row["created_at"]),
                "classifier_fit_id": (
                    int(row["classifier_fit_id"]) if row["classifier_fit_id"] is not None else None
                ),
            }
            for row in rows
        ]

    def annotation_counts(self, code_id: int) -> dict[str, int]:
        """Count current assignment states for one code across all observations."""
        counts = {"positive": 0, "negative": 0, "unsure": 0}
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT value, COUNT(*) AS count
                FROM current_annotations
                WHERE code_id = ?
                GROUP BY value
                """,
                (code_id,),
            ).fetchall()
        for row in rows:
            counts[str(row["value"])] = int(row["count"])
        return counts

    def create_classifier_spec(
        self,
        *,
        code_id: int,
        name: str,
        geometry_id: int,
        algorithm: str,
        hyperparameters: Mapping[str, Any],
    ) -> int:
        """Create one code-owned classifier in the project-wide active predictor namespace."""
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Classifier name may not be empty.")
        with self.connect() as connection:
            _free_classifier_name(connection, clean_name)
            cursor = connection.execute(
                """
                INSERT INTO classifier_specs(
                    code_id, name, geometry_id, algorithm, hyperparameters_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(code_id),
                    clean_name,
                    int(geometry_id),
                    str(algorithm),
                    json.dumps(dict(hyperparameters), sort_keys=True),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a classifier ID.")
            return int(cursor.lastrowid)

    def list_classifier_specs(
        self,
        *,
        code_id: int | None = None,
        geometry_id: int | None = None,
        include_deleted: bool = False,
    ) -> list[dict[str, Any]]:
        """List code-owned classifiers."""
        query = """
            SELECT cs.*, g.name AS geometry_name, c.name AS code_name
            FROM classifier_specs AS cs
            JOIN geometries AS g ON g.geometry_id = cs.geometry_id
            JOIN codes AS c ON c.code_id = cs.code_id
        """
        clauses: list[str] = []
        parameters: list[Any] = []
        if code_id is not None:
            clauses.append("cs.code_id = ?")
            parameters.append(int(code_id))
        if geometry_id is not None:
            clauses.append("cs.geometry_id = ?")
            parameters.append(int(geometry_id))
        if not include_deleted:
            clauses.append("cs.status = 'active'")
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY cs.classifier_spec_id"
        with self.connect() as connection:
            rows = connection.execute(query, tuple(parameters)).fetchall()
        return [_classifier_spec_row(row) for row in rows]

    def get_classifier_spec(self, classifier_spec_id: int) -> dict[str, Any]:
        """Return one code-owned classifier."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT cs.*, g.name AS geometry_name, c.name AS code_name
                FROM classifier_specs AS cs
                JOIN geometries AS g ON g.geometry_id = cs.geometry_id
                JOIN codes AS c ON c.code_id = cs.code_id
                WHERE cs.classifier_spec_id = ?
                """,
                (int(classifier_spec_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown classifier_spec_id: {classifier_spec_id}")
        return _classifier_spec_row(row)

    def get_classifier_spec_by_name(
        self, name: str, *, include_deleted: bool = False
    ) -> dict[str, Any]:
        """Return one classifier by exact project-wide name."""
        query = """
            SELECT cs.*, g.name AS geometry_name, c.name AS code_name
            FROM classifier_specs AS cs
            JOIN geometries AS g ON g.geometry_id = cs.geometry_id
            JOIN codes AS c ON c.code_id = cs.code_id
            WHERE cs.name = ?
        """
        parameters: list[Any] = [str(name)]
        if not include_deleted:
            query += " AND cs.status = 'active'"
        with self.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        if row is None:
            raise KeyError(f"Unknown active classifier name: {name!r}")
        return _classifier_spec_row(row)

    def rename_classifier_spec(self, classifier_spec_id: int, *, name: str) -> None:
        """Rename one active classifier without changing its fitted/configured state."""
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Classifier name may not be empty.")
        with self.connect() as connection:
            current = connection.execute(
                "SELECT status FROM classifier_specs WHERE classifier_spec_id = ?",
                (int(classifier_spec_id),),
            ).fetchone()
            if current is None:
                raise KeyError(f"Unknown classifier_spec_id: {classifier_spec_id}")
            if str(current["status"]) != "active":
                raise ValueError("Deleted classifiers cannot be renamed.")
            _free_classifier_name(
                connection, clean_name, exclude_classifier_spec_id=int(classifier_spec_id)
            )
            connection.execute(
                "UPDATE classifier_specs SET name = ? WHERE classifier_spec_id = ?",
                (clean_name, int(classifier_spec_id)),
            )

    def update_classifier_spec(
        self,
        classifier_spec_id: int,
        *,
        name: str,
        hyperparameters: Mapping[str, Any],
    ) -> None:
        """Update one classifier for its next explicit training run."""
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Classifier name may not be empty.")
        with self.connect() as connection:
            current = connection.execute(
                "SELECT status FROM classifier_specs WHERE classifier_spec_id = ?",
                (int(classifier_spec_id),),
            ).fetchone()
            if current is None:
                raise KeyError(f"Unknown classifier_spec_id: {classifier_spec_id}")
            if str(current["status"]) != "active":
                raise ValueError("Deleted classifiers cannot be edited.")
            _free_classifier_name(
                connection, clean_name, exclude_classifier_spec_id=int(classifier_spec_id)
            )
            connection.execute(
                """
                UPDATE classifier_specs
                SET name = ?, hyperparameters_json = ?
                WHERE classifier_spec_id = ?
                """,
                (
                    clean_name,
                    json.dumps(dict(hyperparameters), sort_keys=True),
                    int(classifier_spec_id),
                ),
            )

    def delete_classifier_spec(self, classifier_spec_id: int) -> str:
        """Soft-delete one classifier, archiving its name so the original is reusable."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT name, status FROM classifier_specs WHERE classifier_spec_id = ?",
                (int(classifier_spec_id),),
            ).fetchone()
            if row is None or str(row["status"]) != "active":
                raise KeyError(f"Unknown active classifier_spec_id: {classifier_spec_id}")
            archived_name = _next_classifier_deleted_name(
                connection, str(row["name"]), exclude_classifier_spec_id=int(classifier_spec_id)
            )
            connection.execute(
                """
                UPDATE classifier_specs
                SET name = ?, status = 'deleted'
                WHERE classifier_spec_id = ?
                """,
                (archived_name, int(classifier_spec_id)),
            )
            connection.execute(
                "DELETE FROM classifier_committee_members WHERE classifier_spec_id = ?",
                (int(classifier_spec_id),),
            )
            connection.execute(
                """
                UPDATE classifier_committees
                SET status = 'deleted', updated_at = ?
                WHERE status = 'active'
                  AND NOT EXISTS (
                    SELECT 1
                    FROM classifier_committee_members AS members
                    WHERE members.committee_id = classifier_committees.committee_id
                )
                """,
                (utc_now(),),
            )
            return archived_name

    def find_classifier_fit(
        self,
        *,
        code_id: int,
        classifier_spec_id: int,
        geometry_id: int,
        algorithm: str,
        hyperparameters: Mapping[str, Any],
        training_snapshot: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Find an immutable fit matching both specification and training state."""
        snapshot_json = json.dumps(training_snapshot, sort_keys=True)
        hyperparameters_json = json.dumps(dict(hyperparameters), sort_keys=True)
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT cf.*, g.name AS geometry_name
                FROM classifier_fits AS cf
                JOIN geometries AS g ON g.geometry_id = cf.geometry_id
                WHERE cf.code_id = ? AND cf.classifier_spec_id = ?
                  AND cf.geometry_id = ? AND cf.algorithm = ?
                  AND cf.hyperparameters_json = ?
                  AND cf.training_snapshot_json = ?
                  AND cf.artifact_path != ''
                ORDER BY cf.classifier_fit_id DESC
                LIMIT 1
                """,
                (
                    int(code_id), int(classifier_spec_id), int(geometry_id),
                    str(algorithm), hyperparameters_json, snapshot_json,
                ),
            ).fetchone()
        return _classifier_fit_row(row) if row is not None else None

    def latest_classifier_fit(
        self, *, code_id: int, classifier_spec_id: int
    ) -> dict[str, Any] | None:
        """Return the newest fit for a code/specification pair."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT cf.*, g.name AS geometry_name
                FROM classifier_fits AS cf
                JOIN geometries AS g ON g.geometry_id = cf.geometry_id
                WHERE cf.code_id = ? AND cf.classifier_spec_id = ?
                  AND cf.artifact_path != ''
                ORDER BY cf.classifier_fit_id DESC
                LIMIT 1
                """,
                (int(code_id), int(classifier_spec_id)),
            ).fetchone()
        return _classifier_fit_row(row) if row is not None else None

    def list_classifier_fits(
        self,
        *,
        code_id: int | None = None,
        classifier_spec_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """List immutable classifier fits, newest first."""
        clauses: list[str] = []
        parameters: list[Any] = []
        if code_id is not None:
            clauses.append("cf.code_id = ?")
            parameters.append(int(code_id))
        if classifier_spec_id is not None:
            clauses.append("cf.classifier_spec_id = ?")
            parameters.append(int(classifier_spec_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT cf.*, g.name AS geometry_name
                FROM classifier_fits AS cf
                JOIN geometries AS g ON g.geometry_id = cf.geometry_id
                {where}
                ORDER BY cf.classifier_fit_id DESC
                """,
                parameters,
            ).fetchall()
        return [_classifier_fit_row(row) for row in rows]

    def register_classifier_fit(
        self,
        *,
        code_id: int,
        classifier_spec_id: int,
        classifier_name: str,
        geometry_id: int,
        algorithm: str,
        hyperparameters: Mapping[str, Any],
        training_snapshot: dict[str, Any],
        artifact_path: str,
        score_kind: str,
        predictions: Sequence[Mapping[str, Any]],
    ) -> int:
        """Persist an immutable classifier fit and observation-level predictions."""
        if score_kind not in {"probability", "decision_score"}:
            raise ValueError("Unknown classifier score kind.")
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO classifier_fits(
                    classifier_spec_id, code_id, classifier_name, geometry_id,
                    algorithm, hyperparameters_json, training_snapshot_json,
                    artifact_path, score_kind, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(classifier_spec_id),
                    int(code_id),
                    str(classifier_name),
                    int(geometry_id),
                    str(algorithm),
                    json.dumps(dict(hyperparameters), sort_keys=True),
                    json.dumps(training_snapshot, sort_keys=True),
                    str(artifact_path),
                    str(score_kind),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a classifier fit ID.")
            classifier_fit_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO classifier_predictions(
                    classifier_fit_id, observation_id, predicted_label,
                    probability, decision_score, uncertainty
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        classifier_fit_id,
                        int(row["observation_id"]),
                        str(row["predicted_label"]),
                        (
                            float(row["probability"])
                            if row.get("probability") is not None
                            else None
                        ),
                        (
                            float(row["decision_score"])
                            if row.get("decision_score") is not None
                            else None
                        ),
                        float(row["uncertainty"]),
                    )
                    for row in predictions
                ),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO classifier_atomic_prediction_coverage(
                    classifier_fit_id, prediction_count
                )
                SELECT ?, COUNT(*)
                FROM classifier_predictions AS cp
                JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id = ?
                """,
                (classifier_fit_id, classifier_fit_id),
            )
            # A new fitted member supersedes the numeric inputs for every
            # fixed committee containing it. Drop only the disposable ranking
            # cache, never an immutable learned committee fit. Evidence edits
            # without refitting do not reach this path.
            connection.execute(
                """
                DELETE FROM prepared_committee_scores
                WHERE committee_id IN (
                    SELECT committee_id FROM classifier_committee_members
                    WHERE classifier_spec_id = ?
                )
                """,
                (int(classifier_spec_id),),
            )
            connection.execute(
                """
                DELETE FROM prepared_committee_rankings
                WHERE committee_id IN (
                    SELECT committee_id FROM classifier_committee_members
                    WHERE classifier_spec_id = ?
                )
                """,
                (int(classifier_spec_id),),
            )
            return classifier_fit_id

    def get_classifier_fit(self, classifier_fit_id: int) -> dict[str, Any]:
        """Return one persisted classifier fit."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT cf.*, g.name AS geometry_name
                FROM classifier_fits AS cf
                JOIN geometries AS g ON g.geometry_id = cf.geometry_id
                WHERE cf.classifier_fit_id = ?
                """,
                (int(classifier_fit_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown classifier_fit_id: {classifier_fit_id}")
        return _classifier_fit_row(row)

    def classifier_predictions(
        self,
        classifier_fit_id: int,
        *,
        atomic_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Return fit predictions in stable observation order."""
        atomic_clause = "AND o.kind = 'atomic'" if atomic_only else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT cp.*, o.kind, o.text, u.unit_id, u.row_position
                FROM classifier_predictions AS cp
                JOIN observations AS o ON o.observation_id = cp.observation_id
                LEFT JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id = ? {atomic_clause}
                ORDER BY CASE WHEN u.row_position IS NULL THEN 1 ELSE 0 END,
                         u.row_position, cp.observation_id
                """,
                (int(classifier_fit_id),),
            ).fetchall()
        return [_classifier_prediction_row(row) for row in rows]

    def classifier_prediction_count(self, classifier_fit_id: int) -> int:
        """Return the number of persisted predictions for one classifier fit."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS n FROM classifier_predictions WHERE classifier_fit_id = ?",
                (int(classifier_fit_id),),
            ).fetchone()
        return int(row["n"]) if row is not None else 0

    def classifier_predictions_complete(self, classifier_fit_id: int) -> bool:
        """Check active prediction coverage without materializing missing IDs."""
        with self.connect() as connection:
            missing = connection.execute(
                """
                SELECT 1
                FROM observations AS o
                LEFT JOIN teaching_examples AS te ON te.observation_id = o.observation_id
                LEFT JOIN classifier_predictions AS cp
                  ON cp.observation_id = o.observation_id
                 AND cp.classifier_fit_id = ?
                LEFT JOIN observation_geometry_vectors AS ogv
                  ON ogv.observation_id = o.observation_id
                 AND ogv.geometry_id = (
                   SELECT geometry_id FROM classifier_fits
                   WHERE classifier_fit_id = ?
                 )
                WHERE (o.kind != 'teaching_example' OR te.status != 'deleted')
                  AND (o.kind = 'atomic' OR ogv.observation_id IS NOT NULL)
                  AND cp.observation_id IS NULL
                LIMIT 1
                """,
                (int(classifier_fit_id), int(classifier_fit_id)),
            ).fetchone()
        return missing is None

    def missing_classifier_prediction_observation_ids(
        self, classifier_fit_id: int
    ) -> list[int]:
        """Return active observations lacking a prediction for one classifier fit."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT o.observation_id
                FROM observations AS o
                LEFT JOIN teaching_examples AS te ON te.observation_id = o.observation_id
                LEFT JOIN classifier_predictions AS cp
                  ON cp.observation_id = o.observation_id
                 AND cp.classifier_fit_id = ?
                LEFT JOIN observation_geometry_vectors AS ogv
                  ON ogv.observation_id = o.observation_id
                 AND ogv.geometry_id = (
                   SELECT geometry_id FROM classifier_fits
                   WHERE classifier_fit_id = ?
                 )
                WHERE (o.kind != 'teaching_example' OR te.status != 'deleted')
                  AND (o.kind = 'atomic' OR ogv.observation_id IS NOT NULL)
                  AND cp.observation_id IS NULL
                ORDER BY o.observation_id
                """,
                (int(classifier_fit_id), int(classifier_fit_id)),
            ).fetchall()
        return [int(row["observation_id"]) for row in rows]

    def classifier_score_maps(
        self, classifier_fit_ids: Sequence[int]
    ) -> dict[int, dict[int, float]]:
        """Return lean observation->score maps for several fits in one SQLite query."""
        fit_ids = list(dict.fromkeys(int(value) for value in classifier_fit_ids))
        if not fit_ids:
            return {}
        placeholders = ",".join("?" for _ in fit_ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT classifier_fit_id, observation_id, probability, decision_score
                FROM classifier_predictions
                WHERE classifier_fit_id IN ({placeholders})
                ORDER BY observation_id, classifier_fit_id
                """,
                fit_ids,
            ).fetchall()
        result: dict[int, dict[int, float]] = {fit_id: {} for fit_id in fit_ids}
        for row in rows:
            score = row["probability"]
            if score is None:
                score = row["decision_score"]
            if score is not None:
                result[int(row["classifier_fit_id"])][int(row["observation_id"])] = float(score)
        return result

    def classifier_atomic_score_vectors(
        self, classifier_fit_ids: Sequence[int]
    ) -> dict[int, dict[int, float]]:
        """Return lean unit->score maps for several fits in one SQLite query."""
        fit_ids = list(dict.fromkeys(int(value) for value in classifier_fit_ids))
        if not fit_ids:
            return {}
        placeholders = ",".join("?" for _ in fit_ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT cp.classifier_fit_id, u.unit_id, cp.probability, cp.decision_score
                FROM classifier_predictions AS cp
                JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id IN ({placeholders})
                ORDER BY u.row_position, cp.classifier_fit_id
                """,
                fit_ids,
            ).fetchall()
        result: dict[int, dict[int, float]] = {fit_id: {} for fit_id in fit_ids}
        for row in rows:
            score = row["probability"]
            if score is None:
                score = row["decision_score"]
            if score is not None:
                result[int(row["classifier_fit_id"])][int(row["unit_id"])] = float(score)
        return result

    def ranked_budgeted_code_recommendation(
        self, *, source: str, source_id: int, code_id: int,
        session_id: int, strategy: str, budget: int,
    ) -> dict[str, Any] | None:
        """Rank a stable bounded sample of frozen Code prediction rows.

        Sample identities depend only on the fit/prepared source and budget,
        not on navigation or subsequent annotations. The live SQL predicates
        exclude judged/visited cases without resampling or widening the scored
        candidate set. Default/Exhaustive retain the original indexed queries.
        """
        from geometric_coder.explore import deterministic_page_permutation_parameters

        sources = {
            "classifier": ("classifier_predictions", "classifier_fit_id",
                           "probability", "uncertainty"),
            "learned_committee": ("classifier_committee_predictions", "committee_fit_id",
                                  "probability", "uncertainty"),
            "fixed_committee": ("prepared_committee_scores", "committee_id",
                                "probability", "uncertainty"),
        }
        if source not in sources:
            raise ValueError("Unknown Code recommendation source.")
        if type(budget) is not int or budget < 1:
            raise ValueError("Finite candidate budget must be a positive integer.")
        if strategy not in {"likely_positive", "likely_negative",
                            "classifier_uncertainty", "committee_uncertainty",
                            "classifier_disagreement"}:
            raise ValueError("Unsupported Code recommendation strategy.")
        if strategy == "classifier_disagreement" and source != "fixed_committee":
            raise ValueError("Disagreement requires prepared fixed committee scores.")
        table, id_column, _, _ = sources[source]
        score_column = (
            "disagreement" if strategy == "classifier_disagreement"
            else "uncertainty" if strategy in {"classifier_uncertainty", "committee_uncertainty"}
            else "probability"
        )
        ascending = strategy == "likely_negative"
        with self.connect() as connection:
            total = int(connection.execute("SELECT COUNT(*) FROM units").fetchone()[0])
            if total == 0:
                return None
            # A budget covering every atomic unit is equivalent to Exhaustive.
            # Use the existing frozen-score indexes instead of scanning the
            # entire corpus in 128-position batches on every Next click.
            if budget >= total:
                if source == "classifier":
                    return self.ranked_classifier_recommendation(
                        classifier_fit_id=source_id, code_id=code_id,
                        session_id=session_id, strategy=strategy,
                    )
                if source == "learned_committee":
                    return self.ranked_classifier_committee_recommendation(
                        committee_fit_id=source_id, code_id=code_id,
                        session_id=session_id, strategy=strategy,
                    )
                return self.ranked_prepared_committee_recommendation(
                    committee_id=source_id, code_id=code_id,
                    session_id=session_id, strategy=strategy,
                )
            # Freeze this sampling order for a particular fit/configuration.
            seed = (int(source_id) * 2654435761 + int(code_id) * 2246822519
                    + {"classifier": 1, "learned_committee": 2,
                       "fixed_committee": 3}[source]) & 0xFFFFFFFF
            multiplier, shift = deterministic_page_permutation_parameters(total, seed)
            best: dict[str, Any] | None = None
            best_key: tuple[float, int] | None = None
            # A fixed sample of at most 'budget' frozen prediction rows is
            # reused on subsequent clicks. Live exclusions may reduce the
            # number actually scored; they never cause the window to grow.
            evaluated = 0
            inspected = 0
            fixed_window = min(total, budget)
            batch_size = 128
            while inspected < fixed_window:
                count = min(batch_size, fixed_window - inspected)
                positions = [
                    (multiplier * rank + shift) % total
                    for rank in range(inspected, inspected + count)
                ]
                inspected += count
                values = ", ".join("(?)" for _ in positions)
                rows = connection.execute(
                    f"""WITH positions(row_position) AS (VALUES {values})
                        SELECT u.unit_id, p.observation_id, p.probability,
                               p.uncertainty,
                               {("p.disagreement" if source == "fixed_committee" else "NULL")} AS disagreement
                        FROM positions AS selected
                        JOIN units AS u ON u.row_position = selected.row_position
                        JOIN {table} AS p ON p.observation_id = u.observation_id
                        WHERE p.{id_column} = ? AND p.probability IS NOT NULL
                          AND NOT EXISTS (
                              SELECT 1 FROM navigation_events AS nav
                              WHERE nav.session_id = ? AND nav.unit_id = u.unit_id
                          )
                          AND NOT EXISTS (
                              SELECT 1 FROM annotation_events AS ae
                              WHERE ae.observation_id = u.observation_id AND ae.code_id = ?
                                AND NOT EXISTS (
                                    SELECT 1 FROM annotation_event_retractions AS aer
                                    WHERE aer.annotation_event_id = ae.annotation_event_id
                                )
                          )""",
                    (*positions, int(source_id), int(session_id), int(code_id)),
                ).fetchall()
                for row in rows:
                    evaluated += 1
                    score = float(row[score_column])
                    identity = int(row["observation_id"])
                    key = (score if ascending else -score, identity)
                    if best_key is None or key < best_key:
                        best_key = key
                        best = {
                            "unit_id": int(row["unit_id"]),
                            "observation_id": identity,
                            "probability": float(row["probability"]),
                            "uncertainty": float(row["uncertainty"]),
                        }
                        if source == "fixed_committee":
                            best["disagreement"] = float(row["disagreement"])
            return best

    def ranked_classifier_recommendation(
        self,
        *,
        classifier_fit_id: int,
        code_id: int,
        session_id: int,
        strategy: str,
    ) -> dict[str, Any] | None:
        """Select one eligible atomic unit directly from a frozen indexed score order.

        No whole-corpus score arrays, Python reranking, or session-specific ranked
        tables are involved. Navigation and human annotations remain live filters.
        """
        if strategy not in {"likely_positive", "likely_negative", "classifier_uncertainty"}:
            raise ValueError(f"Unsupported indexed classifier strategy: {strategy!r}")
        ranking = {
            "likely_positive": "cp.probability DESC, cp.observation_id ASC",
            "likely_negative": "cp.probability ASC, cp.observation_id ASC",
            "classifier_uncertainty": "cp.uncertainty DESC, cp.observation_id ASC",
        }[strategy]
        with self.connect() as connection:
            row = connection.execute(
                f"""
                SELECT u.unit_id, cp.observation_id, cp.probability,
                       cp.uncertainty, cp.decision_score
                FROM classifier_predictions AS cp
                JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id = ?
                  AND cp.probability IS NOT NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM navigation_events AS ne
                      WHERE ne.session_id = ? AND ne.unit_id = u.unit_id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM annotation_events AS ae
                      WHERE ae.observation_id = cp.observation_id
                        AND ae.code_id = ?
                        AND NOT EXISTS (
                            SELECT 1 FROM annotation_event_retractions AS aer
                            WHERE aer.annotation_event_id = ae.annotation_event_id
                        )
                  )
                ORDER BY {ranking}
                LIMIT 1
                """,
                (int(classifier_fit_id), int(session_id), int(code_id)),
            ).fetchone()
        if row is None:
            return None
        return {
            "unit_id": int(row["unit_id"]),
            "observation_id": int(row["observation_id"]),
            "probability": float(row["probability"]),
            "uncertainty": float(row["uncertainty"]),
        }

    def classifier_scores_for_unit(
        self, classifier_fit_ids: Sequence[int], unit_id: int
    ) -> dict[int, float]:
        """Return probability-like scores for several classifier fits at one unit."""
        fit_ids = list(dict.fromkeys(int(value) for value in classifier_fit_ids))
        if not fit_ids:
            return {}
        placeholders = ",".join("?" for _ in fit_ids)
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT cp.classifier_fit_id, cp.probability, cp.decision_score
                FROM classifier_predictions AS cp
                JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id IN ({placeholders}) AND u.unit_id = ?
                """,
                [*fit_ids, int(unit_id)],
            ).fetchall()
        result: dict[int, float] = {}
        for row in rows:
            score = row["probability"]
            if score is None:
                score = row["decision_score"]
            if score is not None:
                result[int(row["classifier_fit_id"])] = float(score)
        return result

    def classifier_score_for_unit(
        self, classifier_fit_id: int, unit_id: int
    ) -> float | None:
        """Return one classifier probability-like score for one atomic unit."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT cp.probability, cp.decision_score
                FROM classifier_predictions AS cp
                JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id = ? AND u.unit_id = ?
                """,
                (int(classifier_fit_id), int(unit_id)),
            ).fetchone()
        if row is None:
            return None
        score = row["probability"]
        if score is None:
            score = row["decision_score"]
        return float(score) if score is not None else None

    def append_classifier_predictions(
        self,
        classifier_fit_id: int,
        predictions: Sequence[Mapping[str, Any]],
    ) -> None:
        """Append scores for newly ingested observations to an existing fit."""
        if not predictions:
            return
        self.get_classifier_fit(int(classifier_fit_id))
        with self.connect() as connection:
            connection.executemany(
                """
                INSERT INTO classifier_predictions(
                    classifier_fit_id, observation_id, predicted_label,
                    probability, decision_score, uncertainty
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        int(classifier_fit_id),
                        int(row["observation_id"]),
                        str(row["predicted_label"]),
                        (
                            float(row["probability"])
                            if row.get("probability") is not None
                            else None
                        ),
                        (
                            float(row["decision_score"])
                            if row.get("decision_score") is not None
                            else None
                        ),
                        float(row["uncertainty"]),
                    )
                    for row in predictions
                ),
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO classifier_atomic_prediction_coverage(
                    classifier_fit_id, prediction_count
                )
                SELECT ?, COUNT(*)
                FROM classifier_predictions AS cp
                JOIN units AS u ON u.observation_id = cp.observation_id
                WHERE cp.classifier_fit_id = ?
                """,
                (int(classifier_fit_id), int(classifier_fit_id)),
            )

    def retire_classifier_fit_states(
        self,
        classifier_spec_id: int,
        *,
        keep_classifier_fit_id: int | None = None,
    ) -> list[str]:
        """Discard superseded estimator/prediction state while retaining fit provenance."""
        clauses = ["classifier_spec_id = ?", "artifact_path != ''"]
        parameters: list[Any] = [int(classifier_spec_id)]
        if keep_classifier_fit_id is not None:
            clauses.append("classifier_fit_id != ?")
            parameters.append(int(keep_classifier_fit_id))
        where = " AND ".join(clauses)
        with self.connect() as connection:
            rows = connection.execute(
                f"SELECT classifier_fit_id, artifact_path FROM classifier_fits WHERE {where}",
                parameters,
            ).fetchall()
            fit_ids = [int(row["classifier_fit_id"]) for row in rows]
            if fit_ids:
                placeholders = ",".join("?" for _ in fit_ids)
                connection.execute(
                    f"DELETE FROM classifier_predictions WHERE classifier_fit_id IN ({placeholders})",
                    fit_ids,
                )
                connection.execute(
                    f"UPDATE classifier_fits SET artifact_path = '' WHERE classifier_fit_id IN ({placeholders})",
                    fit_ids,
                )
        return [str(row["artifact_path"]) for row in rows if str(row["artifact_path"])]

    def create_classifier_committee(
        self,
        *,
        code_id: int,
        name: str,
        classifier_spec_ids: Sequence[int],
        aggregation: str = "mean",
        aggregation_hyperparameters: Mapping[str, Any] | None = None,
    ) -> int:
        """Create a named classifier committee in the shared active predictor namespace."""
        clean_name = str(name).strip()
        members = list(dict.fromkeys(int(value) for value in classifier_spec_ids))
        if not clean_name:
            raise ValueError("Committee name may not be empty.")
        if not members:
            raise ValueError("A committee requires at least one classifier.")
        parameters = normalize_aggregation_hyperparameters(aggregation, aggregation_hyperparameters)
        now = utc_now()
        with self.connect() as connection:
            _free_committee_name(connection, int(code_id), clean_name)
            cursor = connection.execute(
                """
                INSERT INTO classifier_committees(
                    code_id, name, aggregation, aggregation_hyperparameters_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (int(code_id), clean_name, aggregation, json.dumps(parameters, sort_keys=True), now, now),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a committee ID.")
            committee_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO classifier_committee_members(
                    committee_id, classifier_spec_id, member_order, weight
                ) VALUES (?, ?, ?, 1.0)
                """,
                (
                    (committee_id, classifier_spec_id, position)
                    for position, classifier_spec_id in enumerate(members)
                ),
            )
            return committee_id

    def update_classifier_committee(
        self,
        committee_id: int,
        *,
        name: str,
        classifier_spec_ids: Sequence[int],
        aggregation: str,
        aggregation_hyperparameters: Mapping[str, Any] | None = None,
    ) -> None:
        """Replace a committee's name, aggregation, and ordered membership."""
        clean_name = str(name).strip()
        members = list(dict.fromkeys(int(value) for value in classifier_spec_ids))
        if not clean_name:
            raise ValueError("Committee name may not be empty.")
        if not members:
            raise ValueError("A committee requires at least one classifier.")
        parameters = normalize_aggregation_hyperparameters(aggregation, aggregation_hyperparameters)
        with self.connect() as connection:
            current = connection.execute(
                "SELECT code_id, status, aggregation, aggregation_hyperparameters_json FROM classifier_committees WHERE committee_id = ?",
                (int(committee_id),),
            ).fetchone()
            if current is None:
                raise KeyError(f"Unknown committee_id: {committee_id}")
            if str(current["status"]) != "active":
                raise ValueError("Deleted committees cannot be edited.")
            if aggregation_hyperparameters is None and aggregation == current["aggregation"]:
                parameters = normalize_aggregation_hyperparameters(
                    aggregation, json.loads(current["aggregation_hyperparameters_json"])
                )
            _free_committee_name(
                connection, int(current["code_id"]), clean_name,
                exclude_committee_id=int(committee_id),
            )
            cursor = connection.execute(
                """
                UPDATE classifier_committees
                SET name = ?, aggregation = ?, aggregation_hyperparameters_json = ?, updated_at = ?
                WHERE committee_id = ?
                """,
                (clean_name, aggregation, json.dumps(parameters, sort_keys=True), utc_now(), int(committee_id)),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Unknown committee_id: {committee_id}")
            connection.execute(
                "DELETE FROM classifier_committee_members WHERE committee_id = ?",
                (int(committee_id),),
            )
            connection.executemany(
                """
                INSERT INTO classifier_committee_members(
                    committee_id, classifier_spec_id, member_order, weight
                ) VALUES (?, ?, ?, 1.0)
                """,
                (
                    (int(committee_id), classifier_spec_id, position)
                    for position, classifier_spec_id in enumerate(members)
                ),
            )
            # The old aggregation or ordered member set no longer defines a
            # reusable fixed ranking. Never touch historical learned fits.
            connection.execute(
                "DELETE FROM prepared_committee_scores WHERE committee_id = ?",
                (int(committee_id),),
            )
            connection.execute(
                "DELETE FROM prepared_committee_rankings WHERE committee_id = ?",
                (int(committee_id),),
            )

    def rename_classifier_committee(self, committee_id: int, *, name: str) -> None:
        """Rename one active committee without changing its definition or fitted state."""
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("Committee name may not be empty.")
        with self.connect() as connection:
            current = connection.execute(
                "SELECT code_id, status FROM classifier_committees WHERE committee_id = ?",
                (int(committee_id),),
            ).fetchone()
            if current is None:
                raise KeyError(f"Unknown committee_id: {committee_id}")
            if str(current["status"]) != "active":
                raise ValueError("Deleted committees cannot be renamed.")
            _free_committee_name(
                connection, int(current["code_id"]), clean_name,
                exclude_committee_id=int(committee_id),
            )
            # Deliberately do not touch updated_at: that timestamp is part of the
            # learned-committee training snapshot and a cosmetic rename must not
            # invalidate a fitted stacker.
            connection.execute(
                "UPDATE classifier_committees SET name = ? WHERE committee_id = ?",
                (clean_name, int(committee_id)),
            )

    def list_classifier_committees(
        self, *, code_id: int | None = None, include_deleted: bool = False
    ) -> list[dict[str, Any]]:
        """List committees and their ordered classifier members."""
        clauses: list[str] = []
        parameters: list[Any] = []
        if code_id is not None:
            clauses.append("code_id = ?")
            parameters.append(int(code_id))
        if not include_deleted:
            clauses.append("status = 'active'")
        query = "SELECT * FROM classifier_committees"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY committee_id"
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
            results = []
            for row in rows:
                item = _classifier_committee_row(row)
                item["members"] = [
                    {
                        "classifier_spec_id": int(member["classifier_spec_id"]),
                        "classifier_name": str(member["classifier_name"]),
                        "geometry_id": int(member["geometry_id"]),
                        "geometry_name": str(member["geometry_name"]),
                        "member_order": int(member["member_order"]),
                        "weight": float(member["weight"]),
                    }
                    for member in connection.execute(
                        """
                        SELECT ccm.*, cs.name AS classifier_name, cs.geometry_id,
                               g.name AS geometry_name
                        FROM classifier_committee_members AS ccm
                        JOIN classifier_specs AS cs
                          ON cs.classifier_spec_id = ccm.classifier_spec_id
                        JOIN geometries AS g ON g.geometry_id = cs.geometry_id
                        WHERE ccm.committee_id = ?
                        ORDER BY ccm.member_order
                        """,
                        (int(row["committee_id"]),),
                    ).fetchall()
                ]
                results.append(item)
        return results

    def get_classifier_committee(self, committee_id: int) -> dict[str, Any]:
        """Return one named classifier committee."""
        committees = [
            row
            for row in self.list_classifier_committees(include_deleted=True)
            if int(row["committee_id"]) == int(committee_id)
        ]
        if not committees:
            raise KeyError(f"Unknown committee_id: {committee_id}")
        return committees[0]

    def delete_classifier_committee(self, committee_id: int) -> None:
        """Soft-delete one committee and archive its name for active reuse."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT code_id, name, status FROM classifier_committees WHERE committee_id = ?",
                (int(committee_id),),
            ).fetchone()
            if row is None or str(row["status"]) != "active":
                raise KeyError(f"Unknown active committee_id: {committee_id}")
            archived_name = _next_committee_deleted_name(
                connection, int(row["code_id"]), str(row["name"]),
                exclude_committee_id=int(committee_id),
            )
            connection.execute(
                """
                UPDATE classifier_committees
                SET name = ?, status = 'deleted', updated_at = ?
                WHERE committee_id = ?
                """,
                (archived_name, utc_now(), int(committee_id)),
            )

    def register_classifier_committee_fit(
        self,
        *,
        committee_id: int,
        code_id: int,
        aggregation: str,
        member_fit_ids: Sequence[int],
        training_snapshot: Mapping[str, Any],
        artifact_path: str,
        predictions: Sequence[Mapping[str, Any]],
    ) -> int:
        """Persist one trainable committee fit and its observation scores."""
        if aggregation not in TRAINABLE_COMMITTEE_AGGREGATIONS:
            raise ValueError("Only trainable committee aggregations create fits.")
        fit_ids = [int(value) for value in member_fit_ids]
        if not fit_ids:
            raise ValueError("A committee fit requires member classifier fits.")
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO classifier_committee_fits(
                    committee_id, code_id, aggregation, member_fit_ids_json,
                    training_snapshot_json, artifact_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(committee_id), int(code_id), aggregation,
                    json.dumps(fit_ids),
                    json.dumps(dict(training_snapshot), sort_keys=True),
                    str(artifact_path), utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a committee fit ID.")
            committee_fit_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO classifier_committee_predictions(
                    committee_fit_id, observation_id, predicted_label,
                    probability, uncertainty
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    (
                        committee_fit_id, int(row["observation_id"]),
                        str(row["predicted_label"]), float(row["probability"]),
                        float(row["uncertainty"]),
                    )
                    for row in predictions
                ),
            )
            connection.execute(
                """
                INSERT INTO classifier_committee_atomic_prediction_coverage(
                    committee_fit_id, prediction_count
                )
                SELECT ?, COUNT(*)
                FROM classifier_committee_predictions AS ccp
                JOIN units AS u ON u.observation_id = ccp.observation_id
                WHERE ccp.committee_fit_id = ?
                """,
                (committee_fit_id, committee_fit_id),
            )
            return committee_fit_id

    def retire_classifier_committee_fit_states(
        self, *, committee_id: int, keep_committee_fit_id: int
    ) -> list[str]:
        """Retire superseded heavy stackers while retaining historical predictions.

        Apply drafts and earlier training snapshots remain interpretable. Prior
        artifacts are no longer available for freezing as active model states.
        """
        with self.connect() as connection:
            old_rows = connection.execute(
                """
                SELECT artifact_path FROM classifier_committee_fits
                WHERE committee_id = ? AND committee_fit_id != ?
                  AND artifact_path != ''
                """,
                (int(committee_id), int(keep_committee_fit_id)),
            ).fetchall()
            connection.execute(
                """
                UPDATE classifier_committee_fits SET artifact_path = ''
                WHERE committee_id = ? AND committee_fit_id != ?
                """,
                (int(committee_id), int(keep_committee_fit_id)),
            )
        return [str(row["artifact_path"]) for row in old_rows]

    def latest_classifier_committee_fit(
        self, *, committee_id: int, code_id: int
    ) -> dict[str, Any] | None:
        """Return the newest persisted fit for one trainable committee."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM classifier_committee_fits
                WHERE committee_id = ? AND code_id = ?
                ORDER BY committee_fit_id DESC LIMIT 1
                """,
                (int(committee_id), int(code_id)),
            ).fetchone()
        return _classifier_committee_fit_row(row) if row is not None else None

    def get_classifier_committee_fit(self, committee_fit_id: int) -> dict[str, Any]:
        """Return one immutable trainable committee fit."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM classifier_committee_fits WHERE committee_fit_id = ?",
                (int(committee_fit_id),),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown committee_fit_id: {committee_fit_id}")
        return _classifier_committee_fit_row(row)

    def classifier_committee_predictions(
        self, committee_fit_id: int
    ) -> list[dict[str, Any]]:
        """Return persisted scores for one trainable committee fit."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT ccp.*, o.kind, o.text, u.unit_id, u.row_position
                FROM classifier_committee_predictions AS ccp
                JOIN observations AS o ON o.observation_id = ccp.observation_id
                LEFT JOIN units AS u ON u.observation_id = ccp.observation_id
                WHERE ccp.committee_fit_id = ?
                ORDER BY CASE WHEN u.row_position IS NULL THEN 1 ELSE 0 END,
                         u.row_position, ccp.observation_id
                """,
                (int(committee_fit_id),),
            ).fetchall()
        return [
            {
                "committee_fit_id": int(row["committee_fit_id"]),
                "observation_id": int(row["observation_id"]),
                "kind": str(row["kind"]),
                "text": str(row["text"]),
                "unit_id": int(row["unit_id"]) if row["unit_id"] is not None else None,
                "row_position": int(row["row_position"]) if row["row_position"] is not None else None,
                "predicted_label": str(row["predicted_label"]),
                "probability": float(row["probability"]),
                "uncertainty": float(row["uncertainty"]),
            }
            for row in rows
        ]

    def missing_classifier_committee_prediction_observation_ids(
        self, committee_fit_id: int
    ) -> list[int]:
        """Return missing predictions only where all frozen members have vectors."""
        fit = self.get_classifier_committee_fit(int(committee_fit_id))
        common_derived: set[int] | None = None
        for member_fit_id in fit["member_fit_ids"]:
            member = self.get_classifier_fit(int(member_fit_id))
            available = self.derived_observation_ids_for_geometry(
                int(member["geometry_id"])
            )
            common_derived = (
                available if common_derived is None
                else common_derived.intersection(available)
            )
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT o.observation_id, o.kind
                FROM observations AS o
                LEFT JOIN teaching_examples AS te ON te.observation_id = o.observation_id
                LEFT JOIN classifier_committee_predictions AS ccp
                  ON ccp.observation_id = o.observation_id
                 AND ccp.committee_fit_id = ?
                WHERE (o.kind != 'teaching_example' OR te.status != 'deleted')
                  AND ccp.observation_id IS NULL
                ORDER BY o.observation_id
                """,
                (int(committee_fit_id),),
            ).fetchall()
        return [
            int(row["observation_id"]) for row in rows
            if row["kind"] == "atomic"
            or int(row["observation_id"]) in (common_derived or set())
        ]

    def classifier_committee_atomic_probabilities(
        self, committee_fit_id: int
    ) -> dict[int, float]:
        """Return a lean unit->probability map for one learned committee fit."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT u.unit_id, ccp.probability
                FROM classifier_committee_predictions AS ccp
                JOIN units AS u ON u.observation_id = ccp.observation_id
                WHERE ccp.committee_fit_id = ?
                ORDER BY u.row_position
                """,
                (int(committee_fit_id),),
            ).fetchall()
        return {int(row["unit_id"]): float(row["probability"]) for row in rows}

    def has_missing_atomic_classifier_committee_predictions(
        self, committee_fit_id: int
    ) -> bool:
        """Check the frozen learned-fit's atomic coverage without loading its rows."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT (
                    COALESCE((
                        SELECT prediction_count
                        FROM classifier_committee_atomic_prediction_coverage
                        WHERE committee_fit_id = ?
                    ), -1) !=
                    COALESCE((SELECT MAX(row_position) + 1 FROM units), 0)
                ) AS missing
                """,
                (int(committee_fit_id),),
            ).fetchone()
        return bool(row["missing"])

    def ranked_classifier_committee_recommendation(
        self, *, committee_fit_id: int, code_id: int, session_id: int,
        strategy: str,
    ) -> dict[str, Any] | None:
        """Find a live eligible unit from one frozen learned-committee score index."""
        orderings = {
            "likely_positive": "ccp.probability DESC, ccp.observation_id ASC",
            "likely_negative": "ccp.probability ASC, ccp.observation_id ASC",
            "committee_uncertainty": "ccp.uncertainty DESC, ccp.observation_id ASC",
        }
        if strategy not in orderings:
            raise ValueError(f"Unsupported indexed committee strategy: {strategy!r}")
        with self.connect() as connection:
            row = connection.execute(
                f"""
                SELECT u.unit_id, ccp.observation_id,
                       ccp.probability, ccp.uncertainty
                FROM classifier_committee_predictions AS ccp
                JOIN units AS u ON u.observation_id = ccp.observation_id
                WHERE ccp.committee_fit_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM navigation_events AS ne
                      WHERE ne.session_id = ? AND ne.unit_id = u.unit_id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM annotation_events AS ae
                      WHERE ae.observation_id = ccp.observation_id
                        AND ae.code_id = ?
                        AND NOT EXISTS (
                            SELECT 1 FROM annotation_event_retractions AS aer
                            WHERE aer.annotation_event_id = ae.annotation_event_id
                        )
                  )
                ORDER BY {orderings[strategy]}
                LIMIT 1
                """,
                (int(committee_fit_id), int(session_id), int(code_id)),
            ).fetchone()
        if row is None:
            return None
        return {
            "unit_id": int(row["unit_id"]),
            "observation_id": int(row["observation_id"]),
            "probability": float(row["probability"]),
            "uncertainty": float(row["uncertainty"]),
        }

    def classifier_committee_probability_for_unit(
        self, committee_fit_id: int, unit_id: int
    ) -> float | None:
        """Return one learned committee probability for one atomic unit."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT ccp.probability
                FROM classifier_committee_predictions AS ccp
                JOIN units AS u ON u.observation_id = ccp.observation_id
                WHERE ccp.committee_fit_id = ? AND u.unit_id = ?
                """,
                (int(committee_fit_id), int(unit_id)),
            ).fetchone()
        return float(row["probability"]) if row is not None else None

    def append_classifier_committee_predictions(
        self,
        committee_fit_id: int,
        predictions: Sequence[Mapping[str, Any]],
    ) -> None:
        """Append scores for newly ingested observations to a trained committee."""
        if not predictions:
            return
        self.get_classifier_committee_fit(int(committee_fit_id))
        with self.connect() as connection:
            connection.executemany(
                """
                INSERT INTO classifier_committee_predictions(
                    committee_fit_id, observation_id, predicted_label,
                    probability, uncertainty
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    (
                        int(committee_fit_id),
                        int(row["observation_id"]),
                        str(row["predicted_label"]),
                        float(row["probability"]),
                        float(row["uncertainty"]),
                    )
                    for row in predictions
                ),
            )

            connection.execute(
                """
                INSERT OR REPLACE INTO classifier_committee_atomic_prediction_coverage(
                    committee_fit_id, prediction_count
                )
                SELECT ?, COUNT(*)
                FROM classifier_committee_predictions AS ccp
                JOIN units AS u ON u.observation_id = ccp.observation_id
                WHERE ccp.committee_fit_id = ?
                """,
                (int(committee_fit_id), int(committee_fit_id)),
            )

    def prepared_committee_ranking(self, committee_id: int) -> dict[str, Any] | None:
        """Retrieve one explicitly prepared committee fingerprint without score rows."""
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM prepared_committee_rankings WHERE committee_id = ?",
                (int(committee_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "committee_id": int(row["committee_id"]),
            "aggregation": str(row["aggregation"]),
            "committee_updated_at": str(row["committee_updated_at"]),
            "member_fit_ids": json.loads(row["member_fit_ids_json"]),
            "prediction_count": int(row["prediction_count"]),
        }

    def save_prepared_committee_ranking(
        self, *, committee_id: int, aggregation: str,
        committee_updated_at: str, member_fit_ids: Sequence[int],
        scores: Sequence[Mapping[str, Any]],
    ) -> None:
        """Atomically replace only the requested committee's derived ranking cache."""
        with self.connect() as connection:
            connection.execute(
                "DELETE FROM prepared_committee_scores WHERE committee_id = ?",
                (int(committee_id),),
            )
            connection.execute(
                "DELETE FROM prepared_committee_rankings WHERE committee_id = ?",
                (int(committee_id),),
            )
            connection.execute(
                """
                INSERT INTO prepared_committee_rankings(
                    committee_id, aggregation, committee_updated_at,
                    member_fit_ids_json, prediction_count, prepared_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(committee_id), str(aggregation), str(committee_updated_at),
                    json.dumps([int(value) for value in member_fit_ids]),
                    len(scores), utc_now(),
                ),
            )
            connection.executemany(
                """
                INSERT INTO prepared_committee_scores(
                    committee_id, observation_id, probability, uncertainty, disagreement
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    (
                        int(committee_id), int(row["observation_id"]),
                        float(row["probability"]) if row["probability"] is not None else None,
                        float(row["uncertainty"]) if row["uncertainty"] is not None else None,
                        float(row["disagreement"]),
                    )
                    for row in scores
                ),
            )

    def prepared_committee_has_missing_atomic_scores(self, committee_id: int) -> bool:
        """A cheap coverage check before selecting a prepared fixed committee."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT COALESCE((
                    SELECT prediction_count FROM prepared_committee_rankings
                    WHERE committee_id = ?
                ), -1) != COALESCE((SELECT MAX(row_position) + 1 FROM units), 0)
                AS missing
                """,
                (int(committee_id),),
            ).fetchone()
        return bool(row["missing"])

    def ranked_prepared_committee_recommendation(
        self, *, committee_id: int, code_id: int, session_id: int, strategy: str,
    ) -> dict[str, Any] | None:
        """Use precomputed ranks, excluding only live code judgments and visits."""
        ordering = {
            "likely_positive": "pcs.probability DESC, pcs.observation_id ASC",
            "likely_negative": "pcs.probability ASC, pcs.observation_id ASC",
            "committee_uncertainty": "pcs.uncertainty DESC, pcs.observation_id ASC",
            "classifier_disagreement": "pcs.disagreement DESC, pcs.observation_id ASC",
        }.get(strategy)
        if ordering is None:
            raise ValueError(f"Unsupported committee ranking: {strategy!r}")
        with self.connect() as connection:
            row = connection.execute(
                f"""
                SELECT u.unit_id, pcs.observation_id, pcs.probability,
                       pcs.uncertainty, pcs.disagreement
                FROM prepared_committee_scores AS pcs
                JOIN units AS u ON u.observation_id = pcs.observation_id
                WHERE pcs.committee_id = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM navigation_events AS ne
                      WHERE ne.session_id = ? AND ne.unit_id = u.unit_id
                  )
                  AND NOT EXISTS (
                      SELECT 1 FROM annotation_events AS ae
                      WHERE ae.observation_id = pcs.observation_id
                        AND ae.code_id = ?
                        AND NOT EXISTS (
                            SELECT 1 FROM annotation_event_retractions AS aer
                            WHERE aer.annotation_event_id = ae.annotation_event_id
                        )
                  )
                ORDER BY {ordering} LIMIT 1
                """,
                (int(committee_id), int(session_id), int(code_id)),
            ).fetchone()
        if row is None:
            return None
        return {
            "unit_id": int(row["unit_id"]),
            "observation_id": int(row["observation_id"]),
            "probability": float(row["probability"]) if row["probability"] is not None else None,
            "uncertainty": float(row["uncertainty"]) if row["uncertainty"] is not None else None,
            "disagreement": float(row["disagreement"]),
        }

    def register_classifier_evaluation(
        self,
        *,
        event_type: str,
        code_id: int,
        classifier_fit_id: int,
        observation_id: int | None,
        human_label: str,
        predicted_label: str,
        probability: float | None,
        decision_score: float | None,
        added_to_training: bool,
    ) -> int:
        """Persist one diagnostic classifier assessment event."""
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO classifier_evaluation_events(
                    event_type, code_id, classifier_fit_id, observation_id,
                    human_label, predicted_label, probability, decision_score,
                    added_to_training, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(event_type),
                    int(code_id),
                    int(classifier_fit_id),
                    int(observation_id) if observation_id is not None else None,
                    str(human_label),
                    str(predicted_label),
                    float(probability) if probability is not None else None,
                    float(decision_score) if decision_score is not None else None,
                    int(bool(added_to_training)),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an evaluation event ID.")
            return int(cursor.lastrowid)

    def list_classifier_evaluations(
        self, *, code_id: int | None = None
    ) -> list[dict[str, Any]]:
        """List diagnostic classifier assessment events."""
        query = """
            SELECT cee.*, cf.classifier_name, g.name AS geometry_name
            FROM classifier_evaluation_events AS cee
            JOIN classifier_fits AS cf
              ON cf.classifier_fit_id = cee.classifier_fit_id
            JOIN geometries AS g ON g.geometry_id = cf.geometry_id
        """
        parameters: tuple[Any, ...] = ()
        if code_id is not None:
            query += " WHERE cee.code_id = ?"
            parameters = (int(code_id),)
        query += " ORDER BY cee.evaluation_event_id DESC"
        with self.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [_classifier_evaluation_row(row) for row in rows]

    def register_classifier_tuning_run(
        self,
        *,
        code_id: int,
        classifier_spec_id: int,
        metric: str,
        folds: int,
        candidate_lambdas: Sequence[float],
        results: Sequence[Mapping[str, Any]],
        selected_lambda: float,
    ) -> int:
        """Persist one heuristic cross-validation search for classifier regularization."""
        if metric not in {"log_loss", "brier", "accuracy"}:
            raise ValueError("Unknown classifier tuning metric.")
        if int(folds) < 2:
            raise ValueError("Classifier tuning requires at least two folds.")
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO classifier_tuning_runs(
                    code_id, classifier_spec_id, metric, folds,
                    candidate_lambdas_json, results_json, selected_lambda, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(code_id),
                    int(classifier_spec_id),
                    str(metric),
                    int(folds),
                    json.dumps([float(value) for value in candidate_lambdas]),
                    json.dumps([dict(row) for row in results], sort_keys=True),
                    float(selected_lambda),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a classifier tuning run ID.")
            return int(cursor.lastrowid)

    def list_classifier_tuning_runs(
        self,
        *,
        code_id: int | None = None,
        classifier_spec_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """List persisted heuristic classifier tuning runs."""
        clauses: list[str] = []
        parameters: list[Any] = []
        if code_id is not None:
            clauses.append("ctr.code_id = ?")
            parameters.append(int(code_id))
        if classifier_spec_id is not None:
            clauses.append("ctr.classifier_spec_id = ?")
            parameters.append(int(classifier_spec_id))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT ctr.*, cs.name AS classifier_name, g.name AS geometry_name
                FROM classifier_tuning_runs AS ctr
                JOIN classifier_specs AS cs
                  ON cs.classifier_spec_id = ctr.classifier_spec_id
                JOIN geometries AS g ON g.geometry_id = cs.geometry_id
                {where}
                ORDER BY ctr.tuning_run_id DESC
                """,
                parameters,
            ).fetchall()
        return [
            {
                "tuning_run_id": int(row["tuning_run_id"]),
                "code_id": int(row["code_id"]),
                "classifier_spec_id": int(row["classifier_spec_id"]),
                "classifier_name": str(row["classifier_name"]),
                "geometry_name": str(row["geometry_name"]),
                "metric": str(row["metric"]),
                "folds": int(row["folds"]),
                "candidate_lambdas": json.loads(str(row["candidate_lambdas_json"])),
                "results": json.loads(str(row["results_json"])),
                "selected_lambda": float(row["selected_lambda"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def register_apply_run(
        self,
        *,
        code_id: int,
        aggregation: str,
        threshold: float,
        source_kind: str,
        source_id: int,
        classifier_fit_ids: Sequence[int],
        committee_fit_id: int | None = None,
        proposals: Sequence[Mapping[str, Any]],
        expected_annotation_ids: Sequence[int] | None = None,
        expected_eligible_annotation_ids: Sequence[int] | None = None,
        expected_unit_ids: Sequence[int] | None = None,
    ) -> int:
        """Persist one immutable draft proposal run and its exact component fits."""
        if aggregation not in COMMITTEE_AGGREGATIONS:
            raise ValueError("Unknown classifier-committee aggregation.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must lie in the closed interval [0, 1]")
        if source_kind not in {"classifier", "committee"}:
            raise ValueError("source_kind must be 'classifier' or 'committee'")
        if not classifier_fit_ids:
            raise ValueError("At least one classifier fit is required.")
        if not proposals:
            raise ValueError("No eligible units remain for Apply proposals.")
        with self.connect() as connection:
            if (expected_annotation_ids is not None or expected_unit_ids is not None
                    or expected_eligible_annotation_ids is not None):
                connection.execute("BEGIN IMMEDIATE")
            if expected_annotation_ids is not None:
                rows = connection.execute(
                    "SELECT annotation_event_id FROM current_annotations "
                    "WHERE code_id=? ORDER BY observation_id, code_id",
                    (int(code_id),),
                ).fetchall()
                if [int(row["annotation_event_id"]) for row in rows] != list(expected_annotation_ids):
                    raise ValueError("Human evidence changed; regenerate the proposal draft.")
            if expected_eligible_annotation_ids is not None:
                # Match the project training-evidence rule: only positive/negative
                # assignments, excluding this code's inactive/deleted teaching examples.
                rows = connection.execute(
                    """SELECT ca.annotation_event_id FROM current_annotations AS ca
                       LEFT JOIN teaching_examples AS te
                         ON te.observation_id = ca.observation_id AND te.code_id = ca.code_id
                       WHERE ca.code_id = ? AND ca.value IN ('positive', 'negative')
                         AND COALESCE(te.status, 'active') = 'active'
                       ORDER BY ca.observation_id, ca.code_id""",
                    (int(code_id),),
                ).fetchall()
                if [int(row[0]) for row in rows] != list(expected_eligible_annotation_ids):
                    raise ValueError("Human evidence eligibility changed; regenerate the proposal draft.")
            if expected_unit_ids is not None:
                unit_rows = connection.execute(
                    "SELECT unit_id FROM units ORDER BY row_position"
                )
                if [int(row[0]) for row in unit_rows] != list(expected_unit_ids):
                    raise ValueError("The atomic observation universe changed; regenerate the proposal draft.")
                # A retained fit can intentionally be scientifically stale.
                # Verify its frozen identity and source membership, not its
                # freshness relative to current labels or model configuration.
                fit_specs = []
                for fit_id in classifier_fit_ids:
                    fit = connection.execute(
                        "SELECT classifier_spec_id, code_id FROM classifier_fits WHERE classifier_fit_id=?",
                        (int(fit_id),),
                    ).fetchone()
                    if fit is None or int(fit["code_id"]) != int(code_id):
                        raise ValueError("The retained classifier fit is unavailable.")
                    fit_specs.append(int(fit["classifier_spec_id"]))
                if source_kind == "classifier":
                    source = connection.execute(
                        "SELECT code_id, status FROM classifier_specs WHERE classifier_spec_id=?",
                        (int(source_id),),
                    ).fetchone()
                    if (source is None or int(source["code_id"]) != int(code_id)
                            or source["status"] != "active" or fit_specs != [int(source_id)]):
                        raise ValueError("The selected classifier changed or was removed.")
                else:
                    source = connection.execute(
                        "SELECT code_id, status, aggregation FROM classifier_committees WHERE committee_id=?",
                        (int(source_id),),
                    ).fetchone()
                    if (source is None or int(source["code_id"]) != int(code_id)
                            or source["status"] != "active"):
                        raise ValueError("The selected committee was removed.")
                    if committee_fit_id is not None:
                        learned = connection.execute(
                            "SELECT code_id, committee_id, aggregation, member_fit_ids_json "
                            "FROM classifier_committee_fits WHERE committee_fit_id=?",
                            (int(committee_fit_id),),
                        ).fetchone()
                        if (learned is None or int(learned["code_id"]) != int(code_id)
                                or int(learned["committee_id"]) != int(source_id)
                                or learned["aggregation"] != aggregation
                                or json.loads(learned["member_fit_ids_json"]) != list(classifier_fit_ids)):
                            raise ValueError("The retained committee fit changed or was removed.")
                    else:
                        members = connection.execute(
                            "SELECT classifier_spec_id FROM classifier_committee_members "
                            "WHERE committee_id=? ORDER BY member_order",
                            (int(source_id),),
                        )
                        if (source["aggregation"] != aggregation
                                or sorted(int(row[0]) for row in members) != sorted(fit_specs)):
                            raise ValueError("The selected committee membership changed.")
            cursor = connection.execute(
                """
                INSERT INTO apply_runs(
                    code_id, aggregation, source_kind, source_id, committee_fit_id, threshold,
                    eligibility, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'unreviewed', 'draft', ?)
                """,
                (
                    int(code_id),
                    aggregation,
                    source_kind,
                    int(source_id),
                    int(committee_fit_id) if committee_fit_id is not None else None,
                    float(threshold),
                    utc_now(),
                ),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an Apply run ID.")
            apply_run_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO apply_run_fits(apply_run_id, classifier_fit_id)
                VALUES (?, ?)
                """,
                (
                    (apply_run_id, int(classifier_fit_id))
                    for classifier_fit_id in classifier_fit_ids
                ),
            )
            connection.executemany(
                """
                INSERT INTO apply_proposals(
                    apply_run_id, unit_id, probability, proposed_label
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    (
                        apply_run_id,
                        int(proposal["unit_id"]),
                        float(proposal["probability"]),
                        str(proposal["proposed_label"]),
                    )
                    for proposal in proposals
                ),
            )
            return apply_run_id

    def list_apply_runs(
        self,
        *,
        code_id: int | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """List Apply runs, newest first."""
        clauses: list[str] = []
        parameters: list[Any] = []
        if code_id is not None:
            clauses.append("ar.code_id = ?")
            parameters.append(int(code_id))
        if status is not None:
            clauses.append("ar.status = ?")
            parameters.append(str(status))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT ar.*, cv.name AS code_name,
                       SUM(CASE WHEN ap.removed_at IS NULL
                                      AND ap.committed_annotation_event_id IS NULL
                                THEN 1 ELSE 0 END) AS proposal_count,
                       SUM(CASE WHEN ap.removed_at IS NULL
                                      AND ap.committed_annotation_event_id IS NULL
                                      AND ap.decision != 'pending'
                                THEN 1 ELSE 0 END) AS reviewed_count,
                       SUM(CASE WHEN ap.removed_at IS NULL
                                      AND ap.committed_annotation_event_id IS NULL
                                      AND ap.decision = 'unreviewed'
                                THEN 1 ELSE 0 END) AS unreviewed_count
                FROM apply_runs AS ar
                JOIN codes AS c ON c.code_id = ar.code_id
                JOIN code_versions AS cv ON cv.code_version_id = (
                    SELECT cv2.code_version_id FROM code_versions AS cv2
                    WHERE cv2.code_id = c.code_id
                    ORDER BY cv2.version_number DESC LIMIT 1
                )
                LEFT JOIN apply_proposals AS ap ON ap.apply_run_id = ar.apply_run_id
                {where}
                GROUP BY ar.apply_run_id
                ORDER BY ar.apply_run_id DESC
                """,
                parameters,
            ).fetchall()
        return [_apply_run_row(row) for row in rows]

    def get_apply_run(self, apply_run_id: int) -> dict[str, Any]:
        """Return one Apply run with its component model IDs."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT ar.*, cv.name AS code_name,
                       SUM(CASE WHEN ap.removed_at IS NULL
                                      AND ap.committed_annotation_event_id IS NULL
                                THEN 1 ELSE 0 END) AS proposal_count,
                       SUM(CASE WHEN ap.removed_at IS NULL
                                      AND ap.committed_annotation_event_id IS NULL
                                      AND ap.decision != 'pending'
                                THEN 1 ELSE 0 END) AS reviewed_count,
                       SUM(CASE WHEN ap.removed_at IS NULL
                                      AND ap.committed_annotation_event_id IS NULL
                                      AND ap.decision = 'unreviewed'
                                THEN 1 ELSE 0 END) AS unreviewed_count
                FROM apply_runs AS ar
                JOIN codes AS c ON c.code_id = ar.code_id
                JOIN code_versions AS cv ON cv.code_version_id = (
                    SELECT cv2.code_version_id FROM code_versions AS cv2
                    WHERE cv2.code_id = c.code_id
                    ORDER BY cv2.version_number DESC LIMIT 1
                )
                LEFT JOIN apply_proposals AS ap ON ap.apply_run_id = ar.apply_run_id
                WHERE ar.apply_run_id = ?
                GROUP BY ar.apply_run_id
                """,
                (apply_run_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown apply_run_id: {apply_run_id}")
            fit_rows = connection.execute(
                """
                SELECT arf.classifier_fit_id, cf.geometry_id, cf.classifier_name
                FROM apply_run_fits AS arf
                JOIN classifier_fits AS cf
                  ON cf.classifier_fit_id = arf.classifier_fit_id
                WHERE arf.apply_run_id = ?
                ORDER BY arf.classifier_fit_id
                """,
                (apply_run_id,),
            ).fetchall()
        result = _apply_run_row(row)
        result["classifier_fit_ids"] = [
            int(item["classifier_fit_id"]) for item in fit_rows
        ]
        result["geometry_ids"] = [int(item["geometry_id"]) for item in fit_rows]
        result["classifier_names"] = [str(item["classifier_name"]) for item in fit_rows]
        return result

    @staticmethod
    def _apply_proposal_where(
        apply_run_id: int, *,
        proposed_label: str | None = None,
        decision: str | None = None,
        include_unreviewed: bool = True,
        include_inactive: bool = False,
        probability_min: float | None = None,
        probability_max: float | None = None,
    ) -> tuple[str, list[Any]]:
        """One authoritative predicate for paged data and matching-row counts."""
        clauses = ["ap.apply_run_id = ?"]
        parameters: list[Any] = [int(apply_run_id)]
        if not include_inactive:
            clauses.extend([
                "ap.removed_at IS NULL",
                "ap.committed_annotation_event_id IS NULL",
            ])
        if proposed_label is not None:
            clauses.append("ap.proposed_label = ?")
            parameters.append(str(proposed_label))
        if decision is not None:
            clauses.append("ap.decision = ?")
            parameters.append(str(decision))
        elif not include_unreviewed:
            clauses.append("ap.decision != 'unreviewed'")
        if probability_min is not None:
            if not 0.0 <= float(probability_min) <= 1.0:
                raise ValueError("probability_min must lie in [0, 1]")
            clauses.append("ap.probability >= ?")
            parameters.append(float(probability_min))
        if probability_max is not None:
            if not 0.0 <= float(probability_max) <= 1.0:
                raise ValueError("probability_max must lie in [0, 1]")
            clauses.append("ap.probability <= ?")
            parameters.append(float(probability_max))
        if (
            probability_min is not None
            and probability_max is not None
            and float(probability_min) > float(probability_max)
        ):
            raise ValueError("probability_min may not exceed probability_max")

        return " AND ".join(clauses), parameters

    @staticmethod
    def _apply_proposal_order(sort_by: Sequence[tuple[str, str]] | None) -> str:
        """Translate client sort requests using only a fixed SQL column whitelist."""
        sortable = {
            "unit_id": "ap.unit_id",
            "key": "u.user_key_json COLLATE NOCASE",
            "text": "u.text COLLATE NOCASE",
            "probability": "ap.probability",
            "proposed_label": "ap.proposed_label",
            "decision": """(CASE ap.decision
                WHEN 'accept' THEN 'Accept proposal'
                WHEN 'positive' THEN 'Assign positive'
                WHEN 'negative' THEN 'Assign negative'
                WHEN 'unsure' THEN 'Assign unsure'
                WHEN 'unreviewed' THEN 'Leave unreviewed'
                ELSE 'Pending' END)""",
        }
        if not sort_by:
            return "ap.probability DESC, ap.unit_id ASC"
        parts: list[str] = []
        for field, direction in sort_by[:3]:
            column = sortable.get(str(field))
            if column is None or direction not in {"asc", "desc"}:
                raise ValueError("Unsupported Apply proposal sort.")
            parts.append(f"{column} {'ASC' if direction == 'asc' else 'DESC'}")
        return ", ".join([*parts, "ap.unit_id ASC"])

    def count_apply_proposals(
        self, apply_run_id: int, *,
        proposed_label: str | None = None,
        decision: str | None = None,
        include_unreviewed: bool = True,
        include_inactive: bool = False,
        probability_min: float | None = None,
        probability_max: float | None = None,
    ) -> int:
        """Count precisely the proposals matching a bounded page query."""
        where, parameters = self._apply_proposal_where(
            apply_run_id, proposed_label=proposed_label, decision=decision,
            include_unreviewed=include_unreviewed,
            include_inactive=include_inactive,
            probability_min=probability_min, probability_max=probability_max,
        )
        with self.connect() as connection:
            row = connection.execute(
                f"SELECT COUNT(*) FROM apply_proposals AS ap WHERE {where}",
                parameters,
            ).fetchone()
        return int(row[0])

    def list_apply_proposals(
        self,
        apply_run_id: int,
        *,
        proposed_label: str | None = None,
        decision: str | None = None,
        include_unreviewed: bool = True,
        include_inactive: bool = False,
        probability_min: float | None = None,
        probability_max: float | None = None,
        limit: int | None = None,
        offset: int = 0,
        sort_by: Sequence[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return proposal rows joined to their atomic text and metadata.

        Deliberately unreviewed proposals remain visible until a commit removes
        them from the active draft. Inactive rows remain available for audit.
        """
        where, parameters = self._apply_proposal_where(
            apply_run_id, proposed_label=proposed_label, decision=decision,
            include_unreviewed=include_unreviewed,
            include_inactive=include_inactive,
            probability_min=probability_min, probability_max=probability_max,
        )
        order = self._apply_proposal_order(sort_by)
        limit_sql = ""
        if limit is not None:
            if limit < 1:
                raise ValueError("limit must be positive")
            limit_sql = " LIMIT ? OFFSET ?"
            parameters.extend([int(limit), max(0, int(offset))])
        with self.connect() as connection:
            rows = connection.execute(
                f"""
                SELECT ap.*, u.row_position, u.text, u.user_key_json, u.metadata_json
                FROM apply_proposals AS ap
                JOIN units AS u ON u.unit_id = ap.unit_id
                WHERE {where}
                ORDER BY {order}
                {limit_sql}
                """,
                parameters,
            ).fetchall()
        return [
            {
                "apply_run_id": int(row["apply_run_id"]),
                "unit_id": int(row["unit_id"]),
                "row_position": int(row["row_position"]),
                "text": str(row["text"]),
                "user_key": json.loads(row["user_key_json"]),
                "metadata": json.loads(row["metadata_json"]),
                "probability": float(row["probability"]),
                "proposed_label": str(row["proposed_label"]),
                "decision": str(row["decision"]),
                "review_mode": row["review_mode"],
                "reviewed_at": row["reviewed_at"],
                "committed_annotation_event_id": (
                    int(row["committed_annotation_event_id"])
                    if row["committed_annotation_event_id"] is not None
                    else None
                ),
                "commit_operation_id": (
                    int(row["commit_operation_id"])
                    if row["commit_operation_id"] is not None
                    else None
                ),
                "removed_at": row["removed_at"],
            }
            for row in rows
        ]

    def set_apply_decision(
        self,
        *,
        apply_run_id: int,
        unit_id: int,
        decision: str,
        review_mode: str = "individual",
    ) -> None:
        """Set or clear the review decision for one draft proposal."""
        _validate_apply_decision(decision, review_mode)
        with self.connect() as connection:
            _require_draft_apply_run(connection, apply_run_id)
            cursor = connection.execute(
                """
                UPDATE apply_proposals
                SET decision = ?, review_mode = ?, reviewed_at = ?
                WHERE apply_run_id = ? AND unit_id = ?
                  AND removed_at IS NULL
                  AND committed_annotation_event_id IS NULL
                """,
                (
                    decision,
                    None if decision == "pending" else review_mode,
                    None if decision == "pending" else utc_now(),
                    apply_run_id,
                    unit_id,
                ),
            )
            if cursor.rowcount != 1:
                raise KeyError(
                    f"Unknown Apply proposal ({apply_run_id}, {unit_id})."
                )

    def bulk_set_apply_decision(
        self,
        *,
        apply_run_id: int,
        decision: str,
        proposed_label: str | None = None,
        pending_only: bool = False,
        unit_ids: Iterable[int] | None = None,
    ) -> int:
        """Apply one bulk review decision to matching draft proposals."""
        _validate_apply_decision(decision, "bulk")
        clauses = [
            "apply_run_id = ?",
            "removed_at IS NULL",
            "committed_annotation_event_id IS NULL",
        ]
        parameters: list[Any] = [int(apply_run_id)]
        if proposed_label is not None:
            if proposed_label not in {"positive", "negative"}:
                raise ValueError("proposed_label must be 'positive' or 'negative'")
            clauses.append("proposed_label = ?")
            parameters.append(proposed_label)
        if pending_only:
            clauses.append("decision = 'pending'")
        selected_ids = None if unit_ids is None else sorted({int(value) for value in unit_ids})
        if selected_ids is not None:
            if not selected_ids:
                return 0
            placeholders = ",".join("?" for _ in selected_ids)
            clauses.append(f"unit_id IN ({placeholders})")
            parameters.extend(selected_ids)
        with self.connect() as connection:
            _require_draft_apply_run(connection, apply_run_id)
            cursor = connection.execute(
                f"""
                UPDATE apply_proposals
                SET decision = ?, review_mode = ?, reviewed_at = ?
                WHERE {' AND '.join(clauses)}
                """,
                [
                    decision,
                    None if decision == "pending" else "bulk",
                    None if decision == "pending" else utc_now(),
                    *parameters,
                ],
            )
            return int(cursor.rowcount)

    def commit_apply_run(
        self,
        apply_run_id: int,
        *,
        unit_ids: Iterable[int] | None = None,
        scope: str = "all_reviewed",
        finalize: bool = True,
    ) -> dict[str, int]:
        """Commit every selected non-pending proposal in one set-based transaction.

        Label decisions append assignment events. ``unreviewed`` decisions create no
        assignment. Every processed proposal leaves the active draft, while pending
        proposals remain available for later review. The run closes automatically only
        when no active proposals remain. ``finalize`` is retained for API compatibility
        but no longer closes a draft that still contains pending proposals.
        """
        del finalize
        if scope not in {"all_reviewed", "current_page", "explicit"}:
            raise ValueError("Unknown Apply commit scope.")
        selected_ids = (
            None
            if unit_ids is None
            else sorted({int(value) for value in unit_ids})
        )
        if selected_ids == []:
            return {
                "apply_run_id": int(apply_run_id),
                "processed": 0,
                "committed": 0,
                "skipped_conflicts": 0,
                "left_pending": 0,
                "remaining_reviewed": 0,
                "removed_unreviewed": 0,
                "commit_operation_id": 0,
            }

        with self.connect() as connection:
            run = _require_draft_apply_run(connection, apply_run_id)
            connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS selected_apply_commit_units "
                "(unit_id INTEGER PRIMARY KEY)"
            )
            connection.execute("DELETE FROM selected_apply_commit_units")
            if selected_ids is not None:
                connection.executemany(
                    "INSERT INTO selected_apply_commit_units(unit_id) VALUES (?)",
                    ((unit_id,) for unit_id in selected_ids),
                )
            scope_clause = (
                ""
                if selected_ids is None
                else "AND ap.unit_id IN (SELECT unit_id FROM selected_apply_commit_units)"
            )

            connection.execute("DROP TABLE IF EXISTS apply_commit_candidates")
            connection.execute(
                """
                CREATE TEMP TABLE apply_commit_candidates (
                    unit_id INTEGER PRIMARY KEY,
                    observation_id INTEGER NOT NULL,
                    value TEXT,
                    origin TEXT,
                    has_conflict INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                f"""
                INSERT INTO apply_commit_candidates(
                    unit_id, observation_id, value, origin, has_conflict
                )
                SELECT
                    ap.unit_id,
                    u.observation_id,
                    CASE
                        WHEN ap.decision = 'accept' THEN ap.proposed_label
                        WHEN ap.decision IN ('positive', 'negative', 'unsure')
                            THEN ap.decision
                        ELSE NULL
                    END AS value,
                    CASE
                        WHEN ap.decision = 'accept' AND ap.review_mode = 'bulk'
                            THEN 'model_committed'
                        WHEN ap.decision = 'accept'
                            THEN 'human_confirmed_model'
                        WHEN ap.decision IN ('positive', 'negative')
                             AND ap.decision = ap.proposed_label
                            THEN 'human_confirmed_model'
                        WHEN ap.decision IN ('positive', 'negative', 'unsure')
                            THEN 'human_overrode_model'
                        ELSE NULL
                    END AS origin,
                    CASE WHEN ca.annotation_event_id IS NULL THEN 0 ELSE 1 END
                FROM apply_proposals AS ap
                JOIN units AS u ON u.unit_id = ap.unit_id
                LEFT JOIN current_annotations AS ca
                  ON ca.unit_id = ap.unit_id
                 AND ca.code_id = ?
                WHERE ap.apply_run_id = ?
                  AND ap.removed_at IS NULL
                  AND ap.committed_annotation_event_id IS NULL
                  AND ap.decision != 'pending'
                  {scope_clause}
                """,
                (int(run["code_id"]), int(apply_run_id)),
            )

            counts = connection.execute(
                """
                SELECT
                    COUNT(*) AS processed,
                    SUM(CASE WHEN value IS NOT NULL AND has_conflict = 0 THEN 1 ELSE 0 END)
                        AS committed,
                    SUM(CASE WHEN value IS NOT NULL AND has_conflict = 1 THEN 1 ELSE 0 END)
                        AS skipped_conflicts,
                    SUM(CASE WHEN value IS NULL THEN 1 ELSE 0 END)
                        AS removed_unreviewed
                FROM apply_commit_candidates
                """
            ).fetchone()
            processed = int(counts["processed"] or 0)
            if processed == 0:
                remaining = connection.execute(
                    "SELECT COUNT(*) FROM apply_proposals WHERE apply_run_id = ? "
                    "AND removed_at IS NULL AND committed_annotation_event_id IS NULL "
                    "AND decision = 'pending'",
                    (int(apply_run_id),),
                ).fetchone()
                return {
                    "apply_run_id": int(apply_run_id),
                    "processed": 0,
                    "committed": 0,
                    "skipped_conflicts": 0,
                    "left_pending": int(remaining[0] or 0),
                    "remaining_reviewed": 0,
                    "removed_unreviewed": 0,
                    "commit_operation_id": 0,
                }
            operation_cursor = connection.execute(
                "INSERT INTO apply_commit_operations(apply_run_id, scope, created_at) "
                "VALUES (?, ?, ?)",
                (int(apply_run_id), str(scope), utc_now()),
            )
            if operation_cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return an Apply commit-operation ID.")
            commit_operation_id = int(operation_cursor.lastrowid)

            fit_rows = connection.execute(
                "SELECT classifier_fit_id FROM apply_run_fits WHERE apply_run_id = ?",
                (apply_run_id,),
            ).fetchall()
            classifier_fit_id = (
                int(fit_rows[0]["classifier_fit_id"]) if len(fit_rows) == 1 else None
            )
            committed_at = utc_now()
            connection.execute(
                """
                INSERT INTO annotation_events(
                    observation_id, code_id, value, origin, created_at, classifier_fit_id
                )
                SELECT observation_id, ?, value, origin, ?, ?
                FROM apply_commit_candidates
                WHERE value IS NOT NULL AND has_conflict = 0
                ORDER BY unit_id
                """,
                (int(run["code_id"]), committed_at, classifier_fit_id),
            )
            connection.execute(
                """
                UPDATE apply_proposals AS ap
                SET committed_annotation_event_id = (
                        SELECT ae.annotation_event_id
                        FROM annotation_events AS ae
                        JOIN units AS u ON u.observation_id = ae.observation_id
                        WHERE ae.code_id = ?
                          AND ae.created_at = ?
                          AND u.unit_id = ap.unit_id
                        ORDER BY ae.annotation_event_id DESC
                        LIMIT 1
                    ),
                    commit_operation_id = ?,
                    removed_at = ?
                WHERE ap.apply_run_id = ?
                  AND ap.unit_id IN (SELECT unit_id FROM apply_commit_candidates)
                  AND ap.removed_at IS NULL
                  AND ap.committed_annotation_event_id IS NULL
                """,
                (
                    int(run["code_id"]),
                    committed_at,
                    commit_operation_id,
                    committed_at,
                    int(apply_run_id),
                ),
            )

            remaining = connection.execute(
                """
                SELECT
                    COUNT(*) AS active_count,
                    SUM(CASE WHEN decision = 'pending' THEN 1 ELSE 0 END)
                        AS pending_count,
                    SUM(CASE WHEN decision != 'pending' THEN 1 ELSE 0 END)
                        AS reviewed_count
                FROM apply_proposals
                WHERE apply_run_id = ?
                  AND removed_at IS NULL
                  AND committed_annotation_event_id IS NULL
                """,
                (int(apply_run_id),),
            ).fetchone()
            active_count = int(remaining["active_count"] or 0)
            left_pending = int(remaining["pending_count"] or 0)
            remaining_reviewed = int(remaining["reviewed_count"] or 0)
            if active_count == 0:
                connection.execute(
                    """
                    UPDATE apply_runs
                    SET status = 'committed', committed_at = ?
                    WHERE apply_run_id = ?
                    """,
                    (committed_at, int(apply_run_id)),
                )

            return {
                "apply_run_id": int(apply_run_id),
                "processed": processed,
                "committed": int(counts["committed"] or 0),
                "skipped_conflicts": int(counts["skipped_conflicts"] or 0),
                "left_pending": left_pending,
                "remaining_reviewed": remaining_reviewed,
                "removed_unreviewed": int(counts["removed_unreviewed"] or 0),
                "commit_operation_id": commit_operation_id,
            }

    def latest_apply_commit_operation(self, apply_run_id: int) -> dict[str, Any] | None:
        """Return the newest non-undone commit operation for one Apply run."""
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT * FROM apply_commit_operations
                WHERE apply_run_id = ? AND undone_at IS NULL
                ORDER BY commit_operation_id DESC LIMIT 1
                """,
                (int(apply_run_id),),
            ).fetchone()
        if row is None:
            return None
        return {
            "commit_operation_id": int(row["commit_operation_id"]),
            "apply_run_id": int(row["apply_run_id"]),
            "scope": str(row["scope"]),
            "created_at": str(row["created_at"]),
            "undone_at": row["undone_at"],
        }

    def undo_last_apply_commit(self, apply_run_id: int) -> dict[str, int]:
        """Undo the newest commit without deleting provenance events.

        Assignment events created by that operation are retracted through a separate
        audit table. Later manual assignment events therefore remain current. Proposal
        rows from the operation return to the draft with their review decisions intact.
        """
        with self.connect() as connection:
            operation = connection.execute(
                """
                SELECT * FROM apply_commit_operations
                WHERE apply_run_id = ? AND undone_at IS NULL
                ORDER BY commit_operation_id DESC LIMIT 1
                """,
                (int(apply_run_id),),
            ).fetchone()
            if operation is None:
                raise ValueError("This draft has no commit operation to undo.")
            operation_id = int(operation["commit_operation_id"])
            event_rows = connection.execute(
                """
                SELECT committed_annotation_event_id
                FROM apply_proposals
                WHERE apply_run_id = ? AND commit_operation_id = ?
                  AND committed_annotation_event_id IS NOT NULL
                """,
                (int(apply_run_id), operation_id),
            ).fetchall()
            retracted_at = utc_now()
            connection.executemany(
                """
                INSERT OR IGNORE INTO annotation_event_retractions(
                    annotation_event_id, commit_operation_id, retracted_at
                ) VALUES (?, ?, ?)
                """,
                (
                    (int(row["committed_annotation_event_id"]), operation_id, retracted_at)
                    for row in event_rows
                ),
            )
            restored = connection.execute(
                """
                UPDATE apply_proposals
                SET committed_annotation_event_id = NULL,
                    commit_operation_id = NULL,
                    removed_at = NULL
                WHERE apply_run_id = ? AND commit_operation_id = ?
                """,
                (int(apply_run_id), operation_id),
            ).rowcount
            connection.execute(
                "UPDATE apply_commit_operations SET undone_at = ? WHERE commit_operation_id = ?",
                (retracted_at, operation_id),
            )
            connection.execute(
                "UPDATE apply_runs SET status = 'draft', committed_at = NULL "
                "WHERE apply_run_id = ?",
                (int(apply_run_id),),
            )
            return {
                "apply_run_id": int(apply_run_id),
                "commit_operation_id": operation_id,
                "restored_proposals": int(restored or 0),
                "retracted_assignments": len(event_rows),
            }

    def discard_apply_run(self, apply_run_id: int) -> None:
        """Close a draft without changing any annotations."""
        with self.connect() as connection:
            _require_draft_apply_run(connection, apply_run_id)
            connection.execute(
                """
                UPDATE apply_runs
                SET status = 'discarded', discarded_at = ?
                WHERE apply_run_id = ?
                """,
                (utc_now(), apply_run_id),
            )

    def create_memo(
        self,
        *,
        title: str,
        body_markdown: str,
        hashtags: Iterable[str] = (),
        unit_references: Iterable[int] = (),
    ) -> int:
        """Create a memo and its first immutable version."""
        now = utc_now()
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO memos(title, body_markdown, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (title.strip(), body_markdown, now, now),
            )
            if cursor.lastrowid is None:
                raise RuntimeError("SQLite did not return a memo ID.")
            memo_id = int(cursor.lastrowid)
            self._insert_memo_version(
                connection, memo_id=memo_id, version_number=1, title=title,
                body_markdown=body_markdown, hashtags=hashtags, unit_references=unit_references,
                created_at=now,
            )
            self._sync_memo_snapshot(
                connection, memo_id=memo_id, title=title, body_markdown=body_markdown,
                hashtags=hashtags, unit_references=unit_references,
            )
            return memo_id

    def _insert_memo_version(
        self, connection: sqlite3.Connection, *, memo_id: int, version_number: int,
        title: str, body_markdown: str, hashtags: Iterable[str],
        unit_references: Iterable[int], created_at: str | None = None,
    ) -> int:
        cursor = connection.execute(
            """INSERT INTO memo_versions(
                memo_id, version_number, title, body_markdown, created_at
            ) VALUES (?, ?, ?, ?, ?)""",
            (memo_id, version_number, title.strip(), body_markdown, created_at or utc_now()),
        )
        if cursor.lastrowid is None:
            raise RuntimeError("SQLite did not return a memo version ID.")
        version_id = int(cursor.lastrowid)
        normalized_hashtags = sorted({tag.strip().lstrip("#") for tag in hashtags if tag.strip().lstrip("#")})
        normalized_references = list(dict.fromkeys(int(unit_id) for unit_id in unit_references))
        connection.executemany(
            "INSERT INTO memo_version_hashtags(memo_version_id, hashtag) VALUES (?, ?)",
            ((version_id, tag) for tag in normalized_hashtags),
        )
        connection.executemany(
            "INSERT INTO memo_version_unit_references(memo_version_id, unit_id, token) VALUES (?, ?, ?)",
            ((version_id, unit_id, f"[[unit:{unit_id}]]") for unit_id in normalized_references),
        )
        return version_id

    def _sync_memo_snapshot(
        self, connection: sqlite3.Connection, *, memo_id: int, title: str,
        body_markdown: str, hashtags: Iterable[str], unit_references: Iterable[int],
    ) -> None:
        """Maintain legacy latest-version tables without losing version history."""
        normalized_hashtags = sorted(
            {tag.strip().lstrip("#") for tag in hashtags if tag.strip().lstrip("#")}
        )
        normalized_references = list(
            dict.fromkeys(int(unit_id) for unit_id in unit_references)
        )
        connection.execute(
            "UPDATE memos SET title = ?, body_markdown = ?, updated_at = ? WHERE memo_id = ?",
            (title.strip(), body_markdown, utc_now(), memo_id),
        )
        connection.execute("DELETE FROM memo_hashtags WHERE memo_id = ?", (memo_id,))
        connection.executemany(
            "INSERT INTO memo_hashtags(memo_id, hashtag) VALUES (?, ?)",
            ((memo_id, tag) for tag in normalized_hashtags),
        )
        connection.execute("DELETE FROM memo_unit_references WHERE memo_id = ?", (memo_id,))
        connection.executemany(
            "INSERT INTO memo_unit_references(memo_id, unit_id, token) VALUES (?, ?, ?)",
            ((memo_id, unit_id, f"[[unit:{unit_id}]]") for unit_id in normalized_references),
        )

    def list_memos(self) -> list[dict[str, Any]]:
        """Return memos represented by their latest immutable version."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT m.memo_id, m.created_at, mv.memo_version_id, mv.version_number,
                       mv.title, mv.body_markdown, mv.created_at AS updated_at
                FROM memos m JOIN memo_versions mv ON mv.memo_version_id = (
                    SELECT mv2.memo_version_id FROM memo_versions mv2
                    WHERE mv2.memo_id = m.memo_id ORDER BY mv2.version_number DESC LIMIT 1
                )
                ORDER BY mv.created_at DESC, m.memo_id DESC
                """
            ).fetchall()
        return [dict(row) for row in rows]

    def memo_hashtags(self) -> list[str]:
        """Return hashtags from the latest version of every memo."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT DISTINCT mvh.hashtag FROM memos m
                JOIN memo_versions mv ON mv.memo_version_id = (
                    SELECT mv2.memo_version_id FROM memo_versions mv2
                    WHERE mv2.memo_id = m.memo_id ORDER BY mv2.version_number DESC LIMIT 1
                )
                JOIN memo_version_hashtags mvh ON mvh.memo_version_id = mv.memo_version_id
                ORDER BY mvh.hashtag COLLATE NOCASE
                """
            ).fetchall()
        return [str(row["hashtag"]) for row in rows]

    def search_memos(
        self, *, query: str = "", scope: str = "full", hashtags: Iterable[str] = (),
        hashtag_operator: str = "and",
    ) -> list[dict[str, Any]]:
        """Search latest memo versions without per-memo database queries."""
        if scope not in {"full", "title"}:
            raise ValueError("scope must be 'full' or 'title'")
        if hashtag_operator not in {"and", "or", "xor"}:
            raise ValueError("hashtag_operator must be 'and', 'or', or 'xor'")
        needle = query.strip().casefold()
        selected = {str(tag).strip().lstrip("#").casefold() for tag in hashtags if str(tag).strip().lstrip("#")}
        versions = self.list_memos()
        latest_versions_sql = """
            SELECT mv.memo_version_id FROM memos m
            JOIN memo_versions mv ON mv.memo_version_id = (
                SELECT mv2.memo_version_id FROM memo_versions mv2
                WHERE mv2.memo_id = m.memo_id
                ORDER BY mv2.version_number DESC LIMIT 1
            )
        """
        with self.connect() as connection:
            tag_rows = connection.execute(
                f"""SELECT memo_version_id, hashtag FROM memo_version_hashtags
                    WHERE memo_version_id IN ({latest_versions_sql})
                    ORDER BY memo_version_id, hashtag"""
            ).fetchall()
            reference_rows = connection.execute(
                f"""SELECT memo_version_id, reference_id, unit_id, token
                    FROM memo_version_unit_references
                    WHERE memo_version_id IN ({latest_versions_sql})
                    ORDER BY memo_version_id, reference_id"""
            ).fetchall()
        tags_by_version: dict[int, list[str]] = {}
        for row in tag_rows:
            tags_by_version.setdefault(int(row["memo_version_id"]), []).append(str(row["hashtag"]))
        references_by_version: dict[int, list[dict[str, Any]]] = {}
        for row in reference_rows:
            references_by_version.setdefault(int(row["memo_version_id"]), []).append({
                "reference_id": int(row["reference_id"]),
                "unit_id": int(row["unit_id"]),
                "token": str(row["token"]),
            })
        results: list[dict[str, Any]] = []
        for summary in versions:
            memo = dict(summary)
            version_id = int(memo["memo_version_id"])
            memo["hashtags"] = tags_by_version.get(version_id, [])
            memo["unit_references"] = references_by_version.get(version_id, [])
            haystack = str(memo["title"])
            if scope == "full":
                haystack += "\n" + str(memo["body_markdown"])
            if needle and needle not in haystack.casefold():
                continue
            memo_tags = {str(tag).casefold() for tag in memo["hashtags"]}
            if selected:
                overlap = len(selected & memo_tags)
                if hashtag_operator == "and" and not selected.issubset(memo_tags):
                    continue
                if hashtag_operator == "or" and overlap == 0:
                    continue
                if hashtag_operator == "xor" and overlap != 1:
                    continue
            results.append(memo)
        return results

    def get_memo(self, memo_id: int, version_number: int | None = None) -> dict[str, Any]:
        """Return one memo version; latest when no version is requested."""
        query = """
            SELECT m.memo_id, m.created_at, mv.memo_version_id, mv.version_number,
                   mv.title, mv.body_markdown, mv.created_at AS updated_at
            FROM memos m JOIN memo_versions mv ON mv.memo_id = m.memo_id
            WHERE m.memo_id = ?
        """
        parameters: tuple[Any, ...] = (memo_id,)
        if version_number is not None:
            query += " AND mv.version_number = ?"
            parameters = (memo_id, int(version_number))
        query += " ORDER BY mv.version_number DESC LIMIT 1"
        with self.connect() as connection:
            row = connection.execute(query, parameters).fetchone()
            if row is None:
                raise KeyError(f"Unknown memo/version: {memo_id}/{version_number}")
            hashtags = [str(item["hashtag"]) for item in connection.execute(
                "SELECT hashtag FROM memo_version_hashtags WHERE memo_version_id = ? ORDER BY hashtag",
                (int(row["memo_version_id"]),),
            ).fetchall()]
            references = [{
                "reference_id": int(item["reference_id"]), "unit_id": int(item["unit_id"]),
                "token": str(item["token"]),
            } for item in connection.execute(
                "SELECT reference_id, unit_id, token FROM memo_version_unit_references WHERE memo_version_id = ? ORDER BY reference_id",
                (int(row["memo_version_id"]),),
            ).fetchall()]
        result = dict(row)
        result["hashtags"] = hashtags
        result["unit_references"] = references
        return result

    def memo_versions(self, memo_id: int) -> list[dict[str, Any]]:
        """Return immutable memo versions and their evidence in three queries."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT m.memo_id, m.created_at, mv.memo_version_id, mv.version_number,
                       mv.title, mv.body_markdown, mv.created_at AS updated_at
                FROM memos m
                JOIN memo_versions mv ON mv.memo_id = m.memo_id
                WHERE m.memo_id = ?
                ORDER BY mv.version_number
                """,
                (int(memo_id),),
            ).fetchall()
            if not rows:
                raise KeyError(f"Unknown memo_id: {memo_id}")
            tag_rows = connection.execute(
                """
                SELECT mv.memo_version_id, h.hashtag
                FROM memo_versions mv
                JOIN memo_version_hashtags h ON h.memo_version_id = mv.memo_version_id
                WHERE mv.memo_id = ?
                ORDER BY mv.memo_version_id, h.hashtag
                """,
                (int(memo_id),),
            ).fetchall()
            ref_rows = connection.execute(
                """
                SELECT mv.memo_version_id, r.reference_id, r.unit_id, r.token
                FROM memo_versions mv
                JOIN memo_version_unit_references r
                  ON r.memo_version_id = mv.memo_version_id
                WHERE mv.memo_id = ?
                ORDER BY mv.memo_version_id, r.reference_id
                """,
                (int(memo_id),),
            ).fetchall()
        tags: dict[int, list[str]] = {}
        for row in tag_rows:
            tags.setdefault(int(row["memo_version_id"]), []).append(str(row["hashtag"]))
        references: dict[int, list[dict[str, Any]]] = {}
        for row in ref_rows:
            references.setdefault(int(row["memo_version_id"]), []).append({
                "reference_id": int(row["reference_id"]),
                "unit_id": int(row["unit_id"]),
                "token": str(row["token"]),
            })
        versions = []
        for row in rows:
            version = dict(row)
            version_id = int(row["memo_version_id"])
            version["hashtags"] = tags.get(version_id, [])
            version["unit_references"] = references.get(version_id, [])
            versions.append(version)
        return versions

    def update_memo(
        self, memo_id: int, *, title: str, body_markdown: str,
        hashtags: Iterable[str] = (), unit_references: Iterable[int] = (),
    ) -> int:
        """Append a new memo version without overwriting earlier versions."""
        with self.connect() as connection:
            exists = connection.execute("SELECT 1 FROM memos WHERE memo_id = ?", (memo_id,)).fetchone()
            if exists is None:
                raise KeyError(f"Unknown memo_id: {memo_id}")
            version_number = int(connection.execute(
                "SELECT COALESCE(MAX(version_number), 0) + 1 FROM memo_versions WHERE memo_id = ?",
                (memo_id,),
            ).fetchone()[0])
            version_id = self._insert_memo_version(
                connection, memo_id=memo_id, version_number=version_number, title=title,
                body_markdown=body_markdown, hashtags=hashtags, unit_references=unit_references,
            )
            self._sync_memo_snapshot(
                connection, memo_id=memo_id, title=title, body_markdown=body_markdown,
                hashtags=hashtags, unit_references=unit_references,
            )
            return version_id

    def project_metadata(self) -> dict[str, Any]:
        """Read the single project metadata record."""
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM project WHERE project_id = 1").fetchone()
        if row is None:
            raise RuntimeError("Project metadata is missing.")
        return {
            "schema_version": row["schema_version"],
            "created_at": row["created_at"],
            "modality": row["modality"],
            "text_column": row["text_column"],
            "key_columns": json.loads(row["key_columns_json"]),
            "metadata_columns": json.loads(row["metadata_columns_json"]),
            "external_backed": (
                bool(row["external_backed"])
                if "external_backed" in row.keys()
                else False
            ),
        }


    def store_scale_acquisition(
        self, *, scale_id: int, fit_id: int, scale_version_id: int,
        spec_id: int, fingerprint: str, provenance: Mapping[str, Any],
        diagnostics: Mapping[str, Any], strategy: str, reason: str | None,
        ranked_pairs: Sequence[tuple[int, int, float | None]],
        publication_guard: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Atomically validate and replace one bounded frozen ranking.

        A guard may read through separate connections while BEGIN IMMEDIATE holds
        the SQLite writer lock; competing changes cannot commit until publication
        finishes. The guard must only read and raise on a stale snapshot.
        """
        if strategy not in {"eig", "random"}:
            raise ValueError("Invalid acquisition strategy.")
        if any(low >= high for low, high, _ in ranked_pairs):
            raise ValueError("Acquisition pairs must have canonical identity.")
        values = [(int(a), int(b), None if score is None else float(score))
                  for a, b, score in ranked_pairs]
        if len({(a, b) for a, b, _ in values}) != len(values):
            raise ValueError("Duplicate acquisition pair.")
        import math
        if any(score is not None and not math.isfinite(score) for _, _, score in values):
            raise ValueError("Acquisition scores must be finite.")
        meta = json.dumps(dict(provenance), sort_keys=True, allow_nan=False)
        diag = json.dumps(dict(diagnostics), sort_keys=True, allow_nan=False)
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if publication_guard is not None:
                publication_guard()
            fit = connection.execute(
                "SELECT scale_id, scale_version_id, scaler_spec_id FROM scaler_fits "
                "WHERE scaler_fit_id = ?", (int(fit_id),)
            ).fetchone()
            if fit is None or (int(fit["scale_id"]), int(fit["scale_version_id"]),
                               int(fit["scaler_spec_id"])) != (
                                   int(scale_id), int(scale_version_id), int(spec_id)):
                raise ValueError("Acquisition ranking cannot reference another Scale fit.")
            connection.execute(
                "DELETE FROM scale_acquisition_runs WHERE scale_id = ?", (int(scale_id),)
            )
            cursor = connection.execute(
                """INSERT INTO scale_acquisition_runs
                (scale_id, scaler_fit_id, scale_version_id, scaler_spec_id,
                 selection_fingerprint, provenance_json, diagnostics_json,
                 strategy, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (int(scale_id), int(fit_id), int(scale_version_id), int(spec_id),
                 str(fingerprint), meta, diag, strategy, reason, utc_now()),
            )
            run_id = int(cursor.lastrowid)
            connection.executemany(
                """INSERT INTO scale_acquisition_pairs
                (run_id, observation_low_id, observation_high_id,
                 acquisition_score, ranking_position) VALUES (?, ?, ?, ?, ?)""",
                ((run_id, low, high, score, rank)
                 for rank, (low, high, score) in enumerate(values)),
            )
        return {"run_id": run_id, "count": len(values), "strategy": strategy}

    def scale_acquisition_run(self, scale_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM scale_acquisition_runs WHERE scale_id = ? "
                "ORDER BY run_id DESC LIMIT 1", (int(scale_id),)
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": int(row["run_id"]),
            "scale_id": int(row["scale_id"]),
            "scaler_fit_id": int(row["scaler_fit_id"]),
            "scale_version_id": int(row["scale_version_id"]),
            "scaler_spec_id": int(row["scaler_spec_id"]),
            "selection_fingerprint": str(row["selection_fingerprint"]),
            "provenance": json.loads(row["provenance_json"]),
            "diagnostics": json.loads(row["diagnostics_json"]),
            "strategy": str(row["strategy"]), "reason": row["reason"],
        }

    def scale_acquisition_page(
        self, run_id: int, *, offset: int = 0, limit: int = 128,
    ) -> list[dict[str, Any]]:
        if offset < 0 or limit < 1 or limit > 256:
            raise ValueError("Invalid bounded acquisition page.")
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT observation_low_id, observation_high_id,
                          acquisition_score, ranking_position
                   FROM scale_acquisition_pairs WHERE run_id = ?
                   ORDER BY ranking_position LIMIT ? OFFSET ?""",
                (int(run_id), int(limit), int(offset)),
            ).fetchall()
        return [dict(row) for row in rows]

    def configure_scaler(
        self, scale_id: int, representation_id: int,
        estimator_family: str, hyperparameters: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist a Scale's sole active configuration without deleting historical fits."""
        payload = json.dumps(
            dict(hyperparameters), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute(
                "SELECT * FROM scaler_specs WHERE scale_id = ?", (int(scale_id),)
            ).fetchone()
            if current is not None and (
                int(current["representation_id"]) == int(representation_id)
                and current["estimator_family"] == estimator_family
                and current["hyperparameters_json"] == payload
            ):
                return _scaler_spec_row(current)
            connection.execute(
                """INSERT INTO scaler_specs (
                    scale_id, representation_id, estimator_family,
                    hyperparameters_json, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(scale_id) DO UPDATE SET
                    representation_id=excluded.representation_id,
                    estimator_family=excluded.estimator_family,
                    hyperparameters_json=excluded.hyperparameters_json,
                    updated_at=excluded.updated_at""",
                (int(scale_id), int(representation_id), estimator_family,
                 payload, utc_now()),
            )
        result = self.get_scaler_spec(int(scale_id))
        assert result is not None
        return result

    def get_scaler_spec(self, scale_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM scaler_specs WHERE scale_id = ?", (int(scale_id),)
            ).fetchone()
        return _scaler_spec_row(row) if row is not None else None

    def scale_reference_positions(self, scale_id: int, max_rows: int = 2048) -> tuple[list[int], int]:
        """Deterministically sample eligible atomic rows with bounded memory.

        Use the same metadata and human-Code predicates as comparison eligibility.
        Reservoir sampling avoids reading the entire corpus's text or keys.
        """
        from geometric_coder.storage.metadata_queries import (
            compile_filter_sql, register_filter_functions,
        )
        spec = self.get_scale(int(scale_id))["eligibility"]
        predicate, params = compile_filter_sql(
            spec.get("metadata_clauses", []),
            operator=spec.get("metadata_operator", "and"),
        )
        extra = ""
        extra_params: list[Any] = []
        for item in spec.get("code_filters", []):
            extra += """ AND EXISTS (
                SELECT 1 FROM current_annotations AS ca
                WHERE ca.observation_id = u.observation_id
                  AND ca.code_id = ? AND ca.value = 'positive'
                  AND substr(ca.origin, 1, 6) = 'human_'
            )"""
            extra_params.append(int(item["code_id"]))
        import random
        rng = random.Random(0)
        reservoir: list[int] = []
        total = 0
        with self.connect() as connection:
            register_filter_functions(connection)
            for row in connection.execute(
                f"SELECT u.row_position FROM units AS u WHERE ({predicate}) {extra} "
                "ORDER BY u.row_position",
                [*params, *extra_params],
            ):
                position = int(row["row_position"])
                total += 1
                if len(reservoir) < max_rows:
                    reservoir.append(position)
                else:
                    index = rng.randrange(total)
                    if index < max_rows:
                        reservoir[index] = position
        return sorted(reservoir), total

    def find_scaler_fit(
        self, scale_id: int, snapshot_fingerprint: str,
    ) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT * FROM scaler_fits WHERE scale_id = ?
                   AND snapshot_fingerprint = ?
                   ORDER BY scaler_fit_id DESC LIMIT 1""",
                (int(scale_id), snapshot_fingerprint),
            ).fetchone()
        return _scaler_fit_row(row) if row is not None else None

    def latest_scaler_fit(self, scale_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute(
                """SELECT * FROM scaler_fits WHERE scale_id = ?
                   AND artifact_path != ''
                   ORDER BY scaler_fit_id DESC LIMIT 1""",
                (int(scale_id),),
            ).fetchone()
        return _scaler_fit_row(row) if row is not None else None

    def register_scaler_fit(
        self, *, scale_id: int, scaler_spec_id: int,
        scale_version_id: int, fingerprint: str,
        snapshot: Mapping[str, Any], artifact_path: str,
        diagnostics: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Publish one live artifact; keep lightweight historical fit metadata.

        Old sidecars are retired only after the transaction commits. Reusing an
        earlier evidence fingerprint refreshes that row instead of letting its
        unique key prevent replacing an already retired artifact.
        """
        snapshot_json = json.dumps(
            dict(snapshot), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        diagnostics_json = json.dumps(
            dict(diagnostics), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        with self.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            spec = connection.execute(
                "SELECT scale_id FROM scaler_specs WHERE scaler_spec_id = ?",
                (int(scaler_spec_id),),
            ).fetchone()
            if spec is None or int(spec["scale_id"]) != int(scale_id):
                raise ValueError("Scaler fit and configuration belong to different Scales.")
            version = connection.execute(
                "SELECT scale_id FROM scale_versions WHERE scale_version_id = ?",
                (int(scale_version_id),),
            ).fetchone()
            if version is None or int(version["scale_id"]) != int(scale_id):
                raise ValueError("Scaler fit and definition belong to different Scales.")
            existing = connection.execute(
                "SELECT scaler_fit_id, artifact_path FROM scaler_fits "
                "WHERE scaler_spec_id = ? AND snapshot_fingerprint = ?",
                (int(scaler_spec_id), fingerprint),
            ).fetchone()
            retired = [
                str(row["artifact_path"]) for row in connection.execute(
                    "SELECT artifact_path FROM scaler_fits "
                    "WHERE scale_id = ? AND artifact_path != '' AND artifact_path != ?",
                    (int(scale_id), artifact_path),
                )
            ]
            connection.execute(
                "UPDATE scaler_fits SET artifact_path = '' "
                "WHERE scale_id = ? AND artifact_path != ?",
                (int(scale_id), artifact_path),
            )
            if existing is None:
                connection.execute(
                    """INSERT INTO scaler_fits (
                        scaler_spec_id, scale_id, scale_version_id,
                        snapshot_fingerprint, snapshot_json, artifact_path,
                        diagnostics_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (int(scaler_spec_id), int(scale_id), int(scale_version_id),
                     fingerprint, snapshot_json, artifact_path,
                     diagnostics_json, utc_now()),
                )
            else:
                connection.execute(
                    """UPDATE scaler_fits SET scale_version_id = ?,
                        snapshot_json = ?, artifact_path = ?, diagnostics_json = ?,
                        created_at = ? WHERE scaler_fit_id = ?""",
                    (int(scale_version_id), snapshot_json, artifact_path,
                     diagnostics_json, utc_now(), int(existing["scaler_fit_id"])),
                )
            row = connection.execute(
                """SELECT * FROM scaler_fits WHERE scaler_spec_id = ?
                   AND snapshot_fingerprint = ?""",
                (int(scaler_spec_id), fingerprint),
            ).fetchone()
        assert row is not None
        return {**_scaler_fit_row(row), "_retired_artifact_paths": retired}



def _next_committee_deleted_name(
    connection: sqlite3.Connection,
    code_id: int,
    original_name: str,
    *,
    exclude_committee_id: int | None = None,
) -> str:
    """Return the first available archival committee name within one code."""
    index = 0
    while True:
        candidate = (
            f"{original_name}_deleted" if index == 0 else f"{original_name}_deleted_{index}"
        )
        query = "SELECT committee_id FROM classifier_committees WHERE code_id = ? AND name = ?"
        params: list[Any] = [int(code_id), candidate]
        if exclude_committee_id is not None:
            query += " AND committee_id != ?"
            params.append(int(exclude_committee_id))
        if connection.execute(query, params).fetchone() is None:
            return candidate
        index += 1


def _bump_archived_committee_name(
    connection: sqlite3.Connection,
    code_id: int,
    archived_name: str,
    *,
    exclude_committee_id: int | None = None,
) -> str:
    """Move a deleted committee-name collision farther into its archival namespace."""
    import re

    match = re.match(r"^(.*_deleted)(?:_(\d+))?$", archived_name)
    if match is None:
        return _next_committee_deleted_name(
            connection, code_id, archived_name, exclude_committee_id=exclude_committee_id
        )
    prefix = str(match.group(1))
    index = int(match.group(2) or 0) + 1
    while True:
        candidate = f"{prefix}_{index}"
        query = "SELECT committee_id FROM classifier_committees WHERE code_id = ? AND name = ?"
        params: list[Any] = [int(code_id), candidate]
        if exclude_committee_id is not None:
            query += " AND committee_id != ?"
            params.append(int(exclude_committee_id))
        if connection.execute(query, params).fetchone() is None:
            return candidate
        index += 1


def _assert_active_predictor_name_available(
    connection: sqlite3.Connection,
    requested_name: str,
    *,
    exclude_classifier_spec_id: int | None = None,
    exclude_committee_id: int | None = None,
) -> None:
    """Require one project-wide active namespace across classifiers and committees."""
    classifier_query = (
        "SELECT classifier_spec_id FROM classifier_specs "
        "WHERE status = 'active' AND name = ?"
    )
    classifier_params: list[Any] = [requested_name]
    if exclude_classifier_spec_id is not None:
        classifier_query += " AND classifier_spec_id != ?"
        classifier_params.append(int(exclude_classifier_spec_id))
    classifier = connection.execute(classifier_query, classifier_params).fetchone()
    if classifier is not None:
        raise ValueError(
            f"An active predictor named {requested_name!r} already exists (classifier)."
        )

    committee_query = (
        "SELECT committee_id FROM classifier_committees "
        "WHERE status = 'active' AND name = ?"
    )
    committee_params: list[Any] = [requested_name]
    if exclude_committee_id is not None:
        committee_query += " AND committee_id != ?"
        committee_params.append(int(exclude_committee_id))
    committee = connection.execute(committee_query, committee_params).fetchone()
    if committee is not None:
        raise ValueError(
            f"An active predictor named {requested_name!r} already exists (committee)."
        )


def _free_committee_name(
    connection: sqlite3.Connection,
    code_id: int,
    requested_name: str,
    *,
    exclude_committee_id: int | None = None,
) -> None:
    """Free a committee name while enforcing the shared active predictor namespace."""
    _assert_active_predictor_name_available(
        connection,
        requested_name,
        exclude_committee_id=exclude_committee_id,
    )

    # The table's physical uniqueness constraint is code-local and includes deleted
    # rows, so a same-code archival collision must be moved out of the way even
    # though archival names do not participate in the active predictor namespace.
    query = "SELECT committee_id, status FROM classifier_committees WHERE code_id = ? AND name = ?"
    params: list[Any] = [int(code_id), requested_name]
    if exclude_committee_id is not None:
        query += " AND committee_id != ?"
        params.append(int(exclude_committee_id))
    row = connection.execute(query, params).fetchone()
    if row is None:
        return
    if str(row["status"]) == "active":
        raise RuntimeError(
            "Active committee name collision escaped shared predictor validation."
        )
    archived_id = int(row["committee_id"])
    replacement = _bump_archived_committee_name(
        connection, int(code_id), requested_name, exclude_committee_id=archived_id
    )
    connection.execute(
        "UPDATE classifier_committees SET name = ? WHERE committee_id = ?",
        (replacement, archived_id),
    )


def _next_classifier_deleted_name(
    connection: sqlite3.Connection,
    original_name: str,
    *,
    exclude_classifier_spec_id: int | None = None,
) -> str:
    """Return the first available archival name for a newly deleted classifier."""
    index = 0
    while True:
        candidate = (
            f"{original_name}_deleted" if index == 0 else f"{original_name}_deleted_{index}"
        )
        query = "SELECT classifier_spec_id FROM classifier_specs WHERE name = ?"
        params: list[Any] = [candidate]
        if exclude_classifier_spec_id is not None:
            query += " AND classifier_spec_id != ?"
            params.append(int(exclude_classifier_spec_id))
        if connection.execute(query, params).fetchone() is None:
            return candidate
        index += 1


def _bump_archived_classifier_name(
    connection: sqlite3.Connection,
    archived_name: str,
    *,
    exclude_classifier_spec_id: int | None = None,
) -> str:
    """Move a deleted-name collision farther into the archival namespace."""
    import re

    match = re.match(r"^(.*_deleted)(?:_(\d+))?$", archived_name)
    if match is None:
        return _next_classifier_deleted_name(
            connection, archived_name,
            exclude_classifier_spec_id=exclude_classifier_spec_id,
        )
    prefix = str(match.group(1))
    index = int(match.group(2) or 0) + 1
    while True:
        candidate = f"{prefix}_{index}"
        query = "SELECT classifier_spec_id FROM classifier_specs WHERE name = ?"
        params: list[Any] = [candidate]
        if exclude_classifier_spec_id is not None:
            query += " AND classifier_spec_id != ?"
            params.append(int(exclude_classifier_spec_id))
        if connection.execute(query, params).fetchone() is None:
            return candidate
        index += 1


def _free_classifier_name(
    connection: sqlite3.Connection,
    requested_name: str,
    *,
    exclude_classifier_spec_id: int | None = None,
) -> None:
    """Free a classifier name while enforcing the shared active predictor namespace."""
    _assert_active_predictor_name_available(
        connection,
        requested_name,
        exclude_classifier_spec_id=exclude_classifier_spec_id,
    )

    # classifier_specs has a table-wide UNIQUE(name) constraint that includes deleted
    # rows, so an archival collision must be bumped before the active name can be used.
    query = "SELECT classifier_spec_id, status FROM classifier_specs WHERE name = ?"
    params: list[Any] = [requested_name]
    if exclude_classifier_spec_id is not None:
        query += " AND classifier_spec_id != ?"
        params.append(int(exclude_classifier_spec_id))
    row = connection.execute(query, params).fetchone()
    if row is None:
        return
    if str(row["status"]) == "active":
        raise RuntimeError(
            "Active classifier name collision escaped shared predictor validation."
        )
    archived_id = int(row["classifier_spec_id"])
    replacement = _bump_archived_classifier_name(
        connection, requested_name, exclude_classifier_spec_id=archived_id
    )
    connection.execute(
        "UPDATE classifier_specs SET name = ? WHERE classifier_spec_id = ?",
        (replacement, archived_id),
    )


def _extract_hashtags(markdown: str) -> list[str]:
    import re
    return list(dict.fromkeys(re.findall(r"(?<!\w)#([A-Za-z0-9_-]+)", markdown)))


def _scale_comparison_row(row: sqlite3.Row) -> dict[str, Any]:
    outcome = str(row["outcome"])
    low_first = int(row["presented_first_id"]) == int(row["observation_low_id"])
    canonical = (
        "low_higher" if (outcome == "first_higher") == low_first else "high_higher"
    ) if outcome in {"first_higher", "second_higher"} else outcome
    return {
        "comparison_event_id": int(row["comparison_event_id"]),
        "scale_id": int(row["scale_id"]),
        "scale_version_id": int(row["scale_version_id"]),
        "version_number": int(row["version_number"]),
        "observation_low_id": int(row["observation_low_id"]),
        "observation_high_id": int(row["observation_high_id"]),
        "presented_first_id": int(row["presented_first_id"]),
        "presented_second_id": int(row["presented_second_id"]),
        "outcome": outcome,
        "canonical_outcome": canonical,
        "outcome_usable": outcome != "unsure",
        "origin": str(row["origin"]),
        "reviewer_key": row["reviewer_key"],
        "session_id": int(row["session_id"]) if row["session_id"] is not None else None,
        "selection_provenance": json.loads(row["selection_provenance_json"]),
        "supersedes_event_id": (
            int(row["supersedes_event_id"])
            if row["supersedes_event_id"] is not None else None
        ),
        "submission_key": row["submission_key"],
        "created_at": str(row["created_at"]),
    }


def _scale_version_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "scale_id": int(row["scale_id"]),
        "scale_version_id": int(row["scale_version_id"]),
        "version_number": int(row["version_number"]),
        "name": str(row["name"]),
        "description": str(row["description_markdown"]),
        "created_at": str(row["created_at"]),
        "version_created_at": str(row["version_created_at"]),
        "eligibility": json.loads(row["eligibility_spec_json"]),
        "eligibility_revision": int(row["eligibility_revision"]),
        "updated_at": str(row["updated_at"]),
    }


def _construct_record(record: Mapping[str, Any], kind: str) -> dict[str, Any]:
    identity = "code_id" if kind == "code" else "scale_id"
    version = "code_version_id" if kind == "code" else "scale_version_id"
    result = {
        "construct_id": int(record[identity]),
        "type": kind,
        "version_id": int(record[version]),
        "version_number": int(record["version_number"]),
        "name": str(record["name"]),
        "description": str(record["description"]),
        "created_at": str(record["created_at"]),
        "version_created_at": str(record["version_created_at"]),
        identity: int(record[identity]),
        version: int(record[version]),
    }
    if kind == "scale":
        result["eligibility"] = record["eligibility"]
        result["eligibility_revision"] = int(record["eligibility_revision"])
        result["updated_at"] = str(record["updated_at"])
    return result


def _code_version_row(row: sqlite3.Row) -> dict[str, Any]:
    description = str(row["description_markdown"])
    return {
        "code_id": int(row["code_id"]),
        "code_version_id": int(row["code_version_id"]),
        "version_number": int(row["version_number"]),
        "name": str(row["name"]),
        "description": description,
        "definition": description,
        "created_at": str(row["created_at"]),
        "version_created_at": str(row["version_created_at"]),
    }

def _require_draft_apply_run(
    connection: sqlite3.Connection,
    apply_run_id: int,
) -> sqlite3.Row:
    row = connection.execute(
        "SELECT * FROM apply_runs WHERE apply_run_id = ?",
        (apply_run_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown apply_run_id: {apply_run_id}")
    if row["status"] != "draft":
        raise ValueError(
            f"Apply run {apply_run_id} is {row['status']!r} and can no longer be edited."
        )
    return row


def _validate_apply_decision(decision: str, review_mode: str) -> None:
    valid = {"pending", "accept", "positive", "negative", "unsure", "unreviewed"}
    if decision not in valid:
        raise ValueError(f"Unknown Apply decision: {decision!r}")
    if review_mode not in {"individual", "bulk"}:
        raise ValueError("review_mode must be 'individual' or 'bulk'")


def _apply_run_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "apply_run_id": int(row["apply_run_id"]),
        "code_id": int(row["code_id"]),
        "code_name": str(row["code_name"]),
        "aggregation": str(row["aggregation"]),
        "source_kind": str(row["source_kind"]),
        "source_id": int(row["source_id"]),
        "committee_fit_id": (
            int(row["committee_fit_id"]) if row["committee_fit_id"] is not None else None
        ),
        "threshold": float(row["threshold"]),
        "eligibility": str(row["eligibility"]),
        "status": str(row["status"]),
        "created_at": str(row["created_at"]),
        "committed_at": row["committed_at"],
        "discarded_at": row["discarded_at"],
        "proposal_count": int(row["proposal_count"] or 0),
        "reviewed_count": int(row["reviewed_count"] or 0),
        "unreviewed_count": int(row["unreviewed_count"] or 0),
    }


def _classifier_spec_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "classifier_spec_id": int(row["classifier_spec_id"]),
        "code_id": int(row["code_id"]),
        "code_name": str(row["code_name"]) if "code_name" in row.keys() and row["code_name"] is not None else None,
        "name": str(row["name"]),
        "geometry_id": int(row["geometry_id"]),
        "geometry_name": str(row["geometry_name"]),
        "algorithm": str(row["algorithm"]),
        "hyperparameters": json.loads(row["hyperparameters_json"]),
        "status": str(row["status"]),
        "created_at": str(row["created_at"]),
    }


def _classifier_fit_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "classifier_fit_id": int(row["classifier_fit_id"]),
        "classifier_spec_id": int(row["classifier_spec_id"]),
        "classifier_name": str(row["classifier_name"]),
        "code_id": int(row["code_id"]),
        "geometry_id": int(row["geometry_id"]),
        "geometry_name": str(row["geometry_name"]),
        "algorithm": str(row["algorithm"]),
        "hyperparameters": json.loads(row["hyperparameters_json"]),
        "training_snapshot": json.loads(row["training_snapshot_json"]),
        "artifact_path": str(row["artifact_path"]),
        "score_kind": str(row["score_kind"]),
        "created_at": str(row["created_at"]),
    }


def _classifier_prediction_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "classifier_fit_id": int(row["classifier_fit_id"]),
        "observation_id": int(row["observation_id"]),
        "kind": str(row["kind"]),
        "text": str(row["text"]),
        "unit_id": int(row["unit_id"]) if row["unit_id"] is not None else None,
        "row_position": (
            int(row["row_position"]) if row["row_position"] is not None else None
        ),
        "predicted_label": str(row["predicted_label"]),
        "probability": (
            float(row["probability"]) if row["probability"] is not None else None
        ),
        "decision_score": (
            float(row["decision_score"])
            if row["decision_score"] is not None
            else None
        ),
        "uncertainty": float(row["uncertainty"]),
    }


def _classifier_committee_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "committee_id": int(row["committee_id"]),
        "code_id": int(row["code_id"]),
        "name": str(row["name"]),
        "aggregation": str(row["aggregation"]),
        "aggregation_hyperparameters": json.loads(str(row["aggregation_hyperparameters_json"])),
        "status": str(row["status"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def _classifier_committee_fit_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "committee_fit_id": int(row["committee_fit_id"]),
        "committee_id": int(row["committee_id"]),
        "code_id": int(row["code_id"]),
        "aggregation": str(row["aggregation"]),
        "member_fit_ids": json.loads(str(row["member_fit_ids_json"])),
        "training_snapshot": json.loads(str(row["training_snapshot_json"])),
        "artifact_path": str(row["artifact_path"]),
        "created_at": str(row["created_at"]),
    }


def _classifier_evaluation_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "evaluation_event_id": int(row["evaluation_event_id"]),
        "event_type": str(row["event_type"]),
        "code_id": int(row["code_id"]),
        "classifier_fit_id": int(row["classifier_fit_id"]),
        "classifier_name": str(row["classifier_name"]),
        "geometry_name": str(row["geometry_name"]),
        "observation_id": (
            int(row["observation_id"]) if row["observation_id"] is not None else None
        ),
        "human_label": str(row["human_label"]),
        "predicted_label": str(row["predicted_label"]),
        "probability": (
            float(row["probability"]) if row["probability"] is not None else None
        ),
        "decision_score": (
            float(row["decision_score"])
            if row["decision_score"] is not None
            else None
        ),
        "added_to_training": bool(row["added_to_training"]),
        "created_at": str(row["created_at"]),
    }


def _topic_model_row(row: sqlite3.Row) -> dict[str, Any]:
    """Return GeCo-owned labels and ordinary external artifact IDs only."""
    return {
        "topic_model_id": int(row["topic_model_id"]),
        "name": str(row["name"]),
        "membership_artifact_id": str(row["membership_artifact_id"]),
        "dominant_artifact_id": str(row["dominant_artifact_id"]),
        "description_artifact_id": row["description_artifact_id"],
        "topic_labels": json.loads(row["topic_labels_json"]),
    }


def _geometry_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "geometry_id": int(row["geometry_id"]),
        "name": str(row["name"]),
        "class_name": str(row["class_name"]),
        "modality": str(row["modality"]),
        "public": bool(row["public"]),
        "config": json.loads(row["config_json"]),
        "dependency_names": json.loads(row["dependency_names_json"]),
        "matrix_path": str(row["matrix_path"]),
        "matrix_sparse": bool(row["matrix_sparse"]),
        "state_path": row["state_path"],
        "supports_query": bool(row["supports_query"]),
        "supports_text_transform": bool(row["supports_text_transform"]),
        "storage_kind": str(row["storage_kind"]),
        "external_ref": (json.loads(row["external_ref_json"]) if row["external_ref_json"] is not None else None),
        "created_at": str(row["created_at"]),
    }


def _view_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "view_id": int(row["view_id"]),
        "geometry_id": int(row["geometry_id"]),
        "name": str(row["name"]),
        "method": str(row["method"]),
        "parameters": json.loads(row["parameters_json"]),
        "artifact_path": str(row["artifact_path"]),
        "state_path": row["state_path"],
        "supports_transform": bool(row["supports_transform"]),
        "storage_kind": str(row["storage_kind"]),
        "external_ref": (json.loads(row["external_ref_json"]) if row["external_ref_json"] is not None else None),
        "created_at": str(row["created_at"]),
    }


def _unit_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "unit_id": int(row["unit_id"]),
        "observation_id": int(row["observation_id"]),
        "kind": "atomic",
        "row_position": int(row["row_position"]),
        "text": row["text"],
        "user_key": json.loads(row["user_key_json"]),
        "metadata": json.loads(row["metadata_json"]),
    }


def _observation_row(row: sqlite3.Row) -> dict[str, Any]:
    user_key = json.loads(row["user_key_json"]) if "user_key_json" in row.keys() and row["user_key_json"] is not None else {}
    metadata = json.loads(row["metadata_json"]) if "metadata_json" in row.keys() and row["metadata_json"] is not None else {}
    return {
        "observation_id": int(row["observation_id"]),
        "kind": str(row["kind"]),
        "text": str(row["text"]),
        "created_at": str(row["created_at"]),
        "unit_id": int(row["unit_id"]) if "unit_id" in row.keys() and row["unit_id"] is not None else None,
        "row_position": int(row["row_position"]) if "row_position" in row.keys() and row["row_position"] is not None else None,
        "user_key": user_key,
        "metadata": metadata,
        "teaching_code_id": int(row["teaching_code_id"]) if "teaching_code_id" in row.keys() and row["teaching_code_id"] is not None else None,
        "teaching_label": str(row["teaching_label"]) if "teaching_label" in row.keys() and row["teaching_label"] is not None else None,
        "teaching_status": str(row["teaching_status"]) if "teaching_status" in row.keys() and row["teaching_status"] is not None else None,
        "teaching_note": str(row["teaching_note"]) if "teaching_note" in row.keys() and row["teaching_note"] is not None else "",
    }


def _find_span_id(connection: sqlite3.Connection, members: Sequence[int]) -> int | None:
    candidates = connection.execute(
        """SELECT span_observation_id
           FROM span_members
           GROUP BY span_observation_id
           HAVING COUNT(*) = ?
           ORDER BY span_observation_id""",
        (len(members),),
    ).fetchall()
    expected = [int(value) for value in members]
    for candidate in candidates:
        observation_id = int(candidate["span_observation_id"])
        rows = connection.execute(
            """SELECT unit_id FROM span_members
               WHERE span_observation_id = ? ORDER BY member_order""",
            (observation_id,),
        ).fetchall()
        if [int(row["unit_id"]) for row in rows] == expected:
            return observation_id
    return None


def _validate_contiguous_span(
    connection: sqlite3.Connection, members: Sequence[int]
) -> None:
    rows = connection.execute(
        f"SELECT unit_id, row_position FROM units WHERE unit_id IN ({','.join('?' for _ in members)}) "
        "ORDER BY row_position",
        tuple(members),
    ).fetchall()
    ordered = [int(row["unit_id"]) for row in rows]
    if ordered != list(members):
        raise ValueError("Span members must follow canonical row order.")
    positions = [int(row["row_position"]) for row in rows]
    if any(right != left + 1 for left, right in zip(positions, positions[1:], strict=False)):
        raise ValueError("Span members must be contiguous atomic observations.")
    atomic_level_row = connection.execute(
        "SELECT MAX(level_index) AS atomic_level FROM hierarchy_levels"
    ).fetchone()
    atomic_level = int(atomic_level_row["atomic_level"])
    if atomic_level > 0:
        parent_level = atomic_level - 1
        parent_rows = connection.execute(
            f"SELECT DISTINCT group_id FROM unit_groups WHERE level_index = ? "
            f"AND unit_id IN ({','.join('?' for _ in members)})",
            (parent_level, *members),
        ).fetchall()
        if len(parent_rows) != 1:
            raise ValueError(
                "Span members must belong to the same immediate parent group."
            )


def _json_value(value: Any) -> Any:
    """Convert common pandas/numpy values into JSON-compatible values."""
    if value is None:
        return None
    try:
        missing = pd.isna(value)
        if isinstance(missing, bool) and missing:
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)

def _scaler_spec_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "scaler_spec_id": int(row["scaler_spec_id"]),
        "scale_id": int(row["scale_id"]),
        "representation_id": int(row["representation_id"]),
        "estimator_family": str(row["estimator_family"]),
        "hyperparameters": json.loads(row["hyperparameters_json"]),
        "updated_at": str(row["updated_at"]),
    }


def _scaler_fit_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "scaler_fit_id": int(row["scaler_fit_id"]),
        "scaler_spec_id": int(row["scaler_spec_id"]),
        "scale_id": int(row["scale_id"]),
        "scale_version_id": int(row["scale_version_id"]),
        "snapshot_fingerprint": str(row["snapshot_fingerprint"]),
        "snapshot": json.loads(row["snapshot_json"]),
        "artifact_path": str(row["artifact_path"]),
        "diagnostics": json.loads(row["diagnostics_json"]),
        "created_at": str(row["created_at"]),
    }
