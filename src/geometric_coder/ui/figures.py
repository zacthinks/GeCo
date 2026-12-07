"""Plotly figure construction for GeCo workspaces."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from hashlib import blake2b
import math
from typing import Any

import numpy as np
import plotly.graph_objects as go


EXPLORE_FILTERED_TRACE_INDEX = 0
EXPLORE_ELIGIBLE_TRACE_INDEX = 1
EXPLORE_VISITED_TRACE_INDEX = 2
EXPLORE_FOCAL_TRACE_INDEX = 3
EXPLORE_TRACE_NAMES = (
    "Filtered",
    "Eligible",
    "Visited overlay",
    "Focal overlay",
)


def semantic_score_bounds(scores: Sequence[float] | np.ndarray) -> tuple[float, float] | None:
    """Native finite extrema; pad only an exactly constant score domain."""
    values = np.asarray(scores, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    lower, upper = float(finite.min()), float(finite.max())
    if lower == upper:
        padded = upper + 1e-9
        if padded == upper:
            padded = math.nextafter(upper, math.inf)
        if math.isfinite(padded):
            upper = padded
        else:
            lower = math.nextafter(lower, -math.inf)
    return lower, upper


def semantic_score_labels(values: Sequence[float]) -> list[str]:
    """Keep familiar labels, increasing precision until distinct ticks differ."""
    # Distinct rounded labels alone are insufficient near a rounding boundary.
    # Keep rounding error small relative to the nearest displayed tick spacing.
    gap = min((b - a for a, b in zip(values, values[1:])), default=math.inf)
    tolerance = min(0.0005, gap / 100)

    def accurate(labels: list[str]) -> bool:
        return len(set(labels)) == len(values) and all(
            abs(float(label) - value) <= tolerance
            for label, value in zip(labels, values, strict=True)
        )

    labels = [f"{value:.3f}" for value in values]
    if max(map(len, labels), default=0) <= 12 and accurate(labels):
        return labels
    for precision in range(4, 18):
        labels = [format(value, f".{precision}g") for value in values]
        if accurate(labels):
            return labels
    return [repr(value) for value in values]


def one_dimensional_jitter_spread(coordinates: np.ndarray) -> float:
    """One stable jitter unit based on the full 1D view, not a filtered page."""
    values = np.asarray(coordinates, dtype=float).reshape(-1)
    spread = float(np.std(values)) if values.size else 0.0
    # Constant-coordinate displays still need distinguishable observations.
    return spread if np.isfinite(spread) and spread > 0 else 1.0


def one_dimensional_display_y(
    unit_id: int, *, spread: float = 1.0, strength: float = 1.0,
) -> float:
    """Stable observation-ID jitter, scaled only for display, never analysis."""
    key = str(int(unit_id)).encode("ascii")
    digest = blake2b(key, digest_size=8, person=b"GeCoJit1").digest()
    base = (int.from_bytes(digest, "big") / (2**64 - 1) - 0.5) * 0.8
    return base * float(spread) * float(strength)


def build_geometry_figure(
    *,
    coordinates: np.ndarray,
    units: Sequence[dict[str, Any]],
    eligible: Sequence[bool],
    seen_unit_ids: Collection[int] = (),
    focal_unit_id: int | None = None,
    semantic_scores: Sequence[float] | None = None,
    semantic_method: str = "cosine",
    topic_colors: Sequence[str] | None = None,
    geometry_name: str = "Geometry",
    view_name: str = "View",
    page_label: str | None = None,
    uirevision: str | None = None,
    jitter_strength: float = 1.0,
    jitter_spread: float | None = None,
) -> go.Figure:
    """Build a click-responsive Explore map with stable trace structure.

    The base geometry is deliberately independent of navigation state. Point fill
    is reserved for filtering and one active analytic coloring mode. Two fixed overlay traces
    carry visited and focal outlines. Keeping those overlay traces present even
    when empty lets Dash update navigation highlighting with a tiny partial
    figure update instead of rebuilding and retransmitting the full map.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] not in (1, 2):
        raise ValueError("coordinates must have shape (n, 1) or (n, 2)")
    if coordinates.shape[0] != len(units):
        raise ValueError("coordinates and units must contain the same number of rows")
    if coordinates.shape[1] == 1:
        # Display-only jitter: stable by observation ID, independent of page,
        # filter, or order. Analytic distances always use the original 1D vector.
        spread = (
            one_dimensional_jitter_spread(coordinates[:, 0])
            if jitter_spread is None else float(jitter_spread)
        )
        if not np.isfinite(spread) or spread <= 0:
            raise ValueError("jitter_spread must be positive and finite.")
        if not np.isfinite(jitter_strength) or jitter_strength < 0:
            raise ValueError("jitter_strength must be nonnegative and finite.")
        offsets = [
            one_dimensional_display_y(
                int(unit["unit_id"]), spread=spread, strength=jitter_strength
            )
            for unit in units
        ]
        coordinates = np.column_stack((coordinates[:, 0], offsets))
    eligible_array = np.asarray(eligible, dtype=bool)
    if eligible_array.shape != (len(units),):
        raise ValueError("eligible must contain one value per unit")

    unit_ids = np.asarray([int(unit["unit_id"]) for unit in units], dtype=int)
    seen = (
        np.isin(unit_ids, np.fromiter(seen_unit_ids, dtype=int))
        if seen_unit_ids
        else np.zeros(len(units), dtype=bool)
    )
    hover = [_hover_key(unit) for unit in units]
    semantic = None if semantic_scores is None else np.asarray(semantic_scores, dtype=float)
    if semantic is not None and semantic.shape != (len(units),):
        raise ValueError("semantic_scores must contain one value per unit")
    if topic_colors is not None:
        if semantic is not None:
            raise ValueError("Semantic and topic colors are mutually exclusive.")
        if len(topic_colors) != len(units):
            raise ValueError("topic_colors must contain one color per unit")
    focal_mask = (
        unit_ids == int(focal_unit_id)
        if focal_unit_id is not None
        else np.zeros(len(units), dtype=bool)
    )

    figure = go.Figure()

    def add_base_points(
        positions: np.ndarray,
        *,
        name: str,
        fill: str | np.ndarray,
        opacity: float,
        outline: str,
        outline_width: float,
    ) -> None:
        marker: dict[str, Any] = {
            "size": 8,
            "opacity": opacity,
            "symbol": "circle",
            "color": fill.tolist() if isinstance(fill, np.ndarray) else fill,
            "line": {"width": outline_width, "color": outline},
        }
        figure.add_trace(
            go.Scattergl(
                x=coordinates[positions, 0].tolist(),
                y=coordinates[positions, 1].tolist(),
                mode="markers",
                name=name,
                customdata=unit_ids[positions].tolist(),
                hovertext=[hover[int(index)] for index in positions],
                hovertemplate="%{hovertext}<extra></extra>",
                marker=marker,
            )
        )

    filtered_positions = np.flatnonzero(~eligible_array)
    unscored_positions = (np.flatnonzero(eligible_array & ~np.isfinite(semantic))
                          if semantic is not None and semantic_method == "rerank"
                          else np.empty(0, dtype=int))
    active_positions = (np.flatnonzero(eligible_array & np.isfinite(semantic))
                        if semantic is not None and semantic_method == "rerank"
                        else np.flatnonzero(eligible_array))
    add_base_points(
        filtered_positions,
        name=EXPLORE_TRACE_NAMES[EXPLORE_FILTERED_TRACE_INDEX],
        fill="#d5d8dc",
        opacity=0.38,
        outline="#aeb6bf",
        outline_width=0.7,
    )
    active_fill: str | np.ndarray
    if topic_colors is not None:
        active_fill = np.asarray(topic_colors, dtype=str)[active_positions]
    elif semantic is None:
        active_fill = "#111111"
    else:
        active_fill = semantic[active_positions]
    add_base_points(
        active_positions,
        name=EXPLORE_TRACE_NAMES[EXPLORE_ELIGIBLE_TRACE_INDEX],
        fill=active_fill,
        opacity=0.9,
        outline="#111111",
        outline_width=0.55,
    )

    def add_outline_overlay(
        positions: np.ndarray,
        *,
        name: str,
        outline: str,
        outline_width: float,
        size: float,
    ) -> None:
        figure.add_trace(
            go.Scattergl(
                x=coordinates[positions, 0].tolist(),
                y=coordinates[positions, 1].tolist(),
                mode="markers",
                name=name,
                customdata=unit_ids[positions].tolist(),
                hovertext=[hover[int(index)] for index in positions],
                hovertemplate="%{hovertext}<extra></extra>",
                marker={
                    "size": size,
                    "opacity": 1.0,
                    "symbol": "circle",
                    "color": "rgba(0,0,0,0)",
                    "line": {"width": outline_width, "color": outline},
                },
            )
        )

    add_outline_overlay(
        np.flatnonzero(seen),
        name=EXPLORE_TRACE_NAMES[EXPLORE_VISITED_TRACE_INDEX],
        outline="#d62728",
        outline_width=2.2,
        size=9.5,
    )
    add_outline_overlay(
        np.flatnonzero(focal_mask),
        name=EXPLORE_TRACE_NAMES[EXPLORE_FOCAL_TRACE_INDEX],
        outline="#178547",
        outline_width=2.5,
        size=11.5,
    )

    if semantic is not None and semantic_method == "rerank":
        add_base_points(unscored_positions, name="Unscored", fill="#111111",
                        opacity=0.9, outline="#111111", outline_width=0.55)
        for trace in figure.data[:-1]:
            trace.showlegend = False
        figure.data[-1].showlegend = True

    # Apply one shared semantic colorscale and show one conventional Plotly
    # colorbar on the base eligible trace. Navigation overlays stay colorless.
    if semantic is not None:
        color_min, color_max = semantic_score_bounds(semantic) or (0.0, 1.0)
        trace = figure.data[EXPLORE_ELIGIBLE_TRACE_INDEX]
        trace.marker.colorscale = [
            [0.0, "#2457c5"],
            [1.0, "#f2b134"],
        ]
        trace.marker.cmin = color_min
        trace.marker.cmax = color_max
        trace.marker.showscale = bool(active_positions.size)
        if active_positions.size:
            # Avoid overflow and omit a midpoint that rounds to an endpoint.
            color_mid = color_min / 2.0 + color_max / 2.0
            ticks = [color_min, color_max]
            if color_min < color_mid < color_max:
                ticks.insert(1, color_mid)
            trace.marker.colorbar = {
                "title": {"text": "Reranking score" if semantic_method == "rerank" else "Cosine similarity", "side": "right"},
                "tickmode": "array",
                "tickvals": ticks,
                "ticktext": semantic_score_labels(ticks),
                "thickness": 14,
                "len": 0.72,
                "x": 1.015,
                "xpad": 8,
            }

    title = f"{geometry_name} · {view_name}"
    if page_label:
        title = f"{title} · {page_label}"
    figure.update_layout(
        title={"text": title, "x": 0.01},
        template="plotly_white",
        margin={"l": 20, "r": 92 if semantic is not None else 20, "t": 56, "b": 20},
        hovermode="closest",
        hoverdistance=8,
        clickmode="event",
        dragmode="zoom",
        uirevision=uirevision or f"{geometry_name}:{view_name}:{page_label or ''}",
        showlegend=semantic is not None and semantic_method == "rerank",
        xaxis={"visible": False, "showgrid": False, "zeroline": False},
        yaxis={"visible": False, "showgrid": False, "zeroline": False, "scaleanchor": "x"},
    )
    return figure


def _hover_key(unit: dict[str, Any]) -> str:
    """Return a compact, non-textual tooltip from the user-provided key."""
    return " · ".join(f"{name}: {value}" for name, value in unit["user_key"].items())
