import json

from geometric_coder.configuration import canonical_configuration_json, configurations_equal


def test_canonical_configuration_identity_matches_persistence():
    left = {"nested": [{"features": 1, "weight": None}], "seed": 0}
    reordered = {"seed": 0, "nested": [{"weight": None, "features": 1}]}
    assert configurations_equal(left, reordered)
    assert canonical_configuration_json(left) == json.dumps(left, sort_keys=True)
    assert configurations_equal(left, json.loads(canonical_configuration_json(left)))
    assert not configurations_equal(left, {"seed": 0, "nested": [{"weight": None, "features": 1.0}]})
    assert not configurations_equal(left, {"seed": 0, "nested": [{"weight": None, "features": True}]})
    assert not configurations_equal({"x": [1, 2]}, {"x": [2, 1]})
