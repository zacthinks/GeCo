"""Type-preserving identity for persisted scientific configurations."""
from __future__ import annotations

import json
from typing import Any


def canonical_configuration_json(value: Any) -> str:
    """Serialize JSON-compatible configuration using the persistence convention.

    Mapping key order is immaterial, but JSON numeric and boolean types retain
    their distinct representations (e.g. 1, 1.0, true). Nested structures follow
    the same rule. Inputs must already be normalized for the relevant domain.
    """
    return json.dumps(value, sort_keys=True)


def configurations_equal(left: Any, right: Any) -> bool:
    """Compare normalized configurations as persisted, not by Python equality."""
    return canonical_configuration_json(left) == canonical_configuration_json(right)
