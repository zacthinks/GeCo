"""Regression for nested configuration identity in learned committee snapshots."""
from copy import deepcopy

from geometric_coder.committee_stacking import committee_snapshot_matches


def test_learned_snapshot_keeps_nested_member_numeric_types_distinct():
    snapshot = {
        "aggregation": "decision_tree_stack",
        "aggregation_hyperparameters": {"max_depth": 3},
        "members": [{"hyperparameters": {"max_features": 1}}],
    }
    stored = deepcopy(snapshot)
    stored["aggregation_fit"] = {"selection": {"method": "fixed"}}
    assert committee_snapshot_matches(stored, snapshot)
    changed = deepcopy(snapshot)
    changed["members"][0]["hyperparameters"]["max_features"] = 1.0
    assert not committee_snapshot_matches(stored, changed)
    assert not committee_snapshot_matches(changed, stored)
