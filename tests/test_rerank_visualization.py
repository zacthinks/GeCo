"""Partial score presentation must preserve navigation and stable trace indices."""
import math

import numpy as np
import pytest

from geometric_coder.explore import combine_filters, recommend_unit
from geometric_coder.ui.figures import build_geometry_figure


def test_partial_scores_are_not_negative_matches_or_navigation_candidates():
    scores = [-2., np.nan, 0., 5.]
    filters = combine_filters(["a", "b", "c", "d"], semantic_scores=scores,
                              semantic_range=(-2., 0.))
    assert filters.eligible.tolist() == [True, True, True, False]
    ids = [91, 3, 17, 8]
    assert recommend_unit(strategy="most_similar", unit_ids=ids, seen_unit_ids=set(),
                          eligible=filters.eligible, semantic_scores=scores) == 17
    assert recommend_unit(strategy="least_similar", unit_ids=ids, seen_unit_ids={91, 17},
                          eligible=filters.eligible, semantic_scores=scores) is None
    fig = build_geometry_figure(
        coordinates=np.array([[0, 0], [1, 1], [2, 2], [3, 3]]),
        units=[{"unit_id": i, "user_key": {"id": i}} for i in ids],
        eligible=filters.eligible, semantic_scores=scores, semantic_method="rerank",
        seen_unit_ids={3}, focal_unit_id=17,
    )
    assert list(fig.data[0].customdata) == [8]
    assert list(fig.data[1].customdata) == [91, 17]
    assert list(fig.data[2].customdata) == [3]
    assert list(fig.data[3].customdata) == [17]
    assert list(fig.data[4].customdata) == [3]
    assert fig.data[4].name == "Unscored"
    assert fig.data[4].marker.color == "#111111"
    assert fig.data[1].marker.colorbar.title.text == "Reranking score"


def test_unscored_points_survive_incremental_overlay_patch():
    from geometric_coder.ui.app import _geometry_overlay_frame, _geometry_overlay_payload
    figure = build_geometry_figure(
        coordinates=np.array([[0, 0], [1, 1], [2, 2]]),
        units=[{"unit_id": i, "user_key": {"id": i}} for i in [17, 8, 91]],
        eligible=[True, True, False], semantic_scores=[0., np.nan, -2.],
        semantic_method="rerank",
    )
    frame = _geometry_overlay_frame(figure)
    patch = _geometry_overlay_payload(frame, seen_unit_ids={8, 91}, focal_unit_id=8)
    assert set(patch) == {2, 3}
    assert set(patch[2]["customdata"]) == {8, 91}
    assert patch[3]["customdata"] == [8]
    assert patch[3]["x"] == [1]
    assert patch[3]["y"] == [1]


@pytest.mark.parametrize("native", [
    [2.0, 2.0 + 4e-6, 2.0 + 8e-6],
    [-2.0, -2.0 + 4e-6, -2.0 + 8e-6],
    [2.0, 2.0 + 4e-10, 2.0 + 8e-10],
    [0.1234999999, 0.1235000001],
    [1.0, math.nextafter(1.0, math.inf)],
    [0.25, 0.25, 0.25],
    [-3.0],
    [1e20, 1e20],
    [float.fromhex("0x1.fffffffffffffp+1023")],
], ids=["close-positive", "close-negative", "below-old-step-floor", "rounding-boundary",
        "adjacent-floats", "constant",
        "single", "large-constant", "largest-finite-single"])
def test_native_score_slider_and_colorbar_preserve_extrema(tmp_path, native):
    from geometric_coder.ui.app import create_app
    from test_working_consumers import callback, project_fixture

    project, gid = project_fixture(tmp_path)
    cache = project.saved_semantic_searches
    positions = list(range(len(native)))
    rid = cache.store_rerank(cache.capture_rerank("native", "fixture-model"),
                             positions, native, provenance={})
    active = {"method": "rerank", "query": "native", "model_id": "fixture-model",
              "result_id": rid}
    app = create_app(project, device="cpu")
    candidate = callback(app, "display_active_semantic")(active, gid)
    assert candidate["token"]
    slider = callback(app, "update_semantic_range")
    lo, hi, step, selected, marks, style, *_ = slider(candidate, gid, active, None)
    assert style == {"display": "block"}
    assert math.isfinite(lo) and math.isfinite(hi) and lo < hi
    assert lo <= min(native) <= max(native) <= hi
    if min(native) != max(native):
        assert (lo, hi) == (min(native), max(native))
    assert 0 < step <= hi - lo
    assert selected == [lo, hi]
    assert set(marks) == {lo, hi}
    assert len(set(marks.values())) == 2
    for value, label in marks.items():
        assert abs(float(label) - value) <= min(0.0005, (hi - lo) / 100)

    units = project.units()
    ids = [int(row["unit_id"]) for row in units]
    scores = native + [np.nan] * (len(ids) - len(native))
    filters = combine_filters(["text"] * len(ids), semantic_scores=scores,
                              semantic_range=tuple(selected))
    assert filters.eligible.tolist() == [True] * len(ids)
    assert recommend_unit(strategy="most_similar", unit_ids=ids, seen_unit_ids=set(),
                          eligible=filters.eligible, semantic_scores=scores) == ids[int(np.argmax(native))]

    def figure(eligible):
        return build_geometry_figure(
            coordinates=np.column_stack((np.arange(len(ids)), np.arange(len(ids)))),
            units=units, eligible=eligible, semantic_scores=scores, semantic_method="rerank",
        )

    fig = figure(filters.eligible)
    assert list(fig.data[1].customdata) == ids[:len(native)]
    assert list(fig.data[4].customdata) == ids[len(native):]
    marker = fig.data[1].marker
    assert (marker.cmin, marker.cmax) == (lo, hi)
    assert list(marker.color) == native
    assert marker.colorbar.tickvals[0] == lo
    assert marker.colorbar.tickvals[-1] == hi
    assert len(set(marker.colorbar.ticktext)) == len(marker.colorbar.tickvals)

    if min(native) != max(native):
        # Deliberate narrowing to the actual maximum must not be confused
        # with truncating the default domain or normalizing the native scores.
        narrow = [max(native), hi]
        _, _, _, chosen, *_ = slider(candidate, gid, active, narrow)
        assert chosen == narrow
        filtered = combine_filters(["text"] * len(ids), semantic_scores=scores,
                                   semantic_range=tuple(chosen))
        expected = [i for i, score in zip(ids, scores, strict=True)
                    if np.isfinite(score) and score == max(native)]
        narrowed = figure(filtered.eligible)
        assert list(narrowed.data[1].customdata) == expected
        assert list(narrowed.data[4].customdata) == ids[len(native):]
        assert (narrowed.data[1].marker.cmin, narrowed.data[1].marker.cmax) == (lo, hi)
        assert recommend_unit(strategy="most_similar", unit_ids=ids, seen_unit_ids=set(),
                              eligible=filtered.eligible, semantic_scores=scores) == expected[0]


def test_native_slider_cosine_and_no_finite_scores(tmp_path):
    from geometric_coder.ui.app import create_app
    from test_working_consumers import callback, project_fixture

    project, gid = project_fixture(tmp_path)
    app = create_app(project, device="cpu")
    slider = callback(app, "update_semantic_range")
    scores = [0.1, 0.1 + 4e-10, 0.1 + 8e-10] + [0.1] * 5
    payload = {"query": "clear", "geometry_id": gid, "scores": {"lexical": scores}}
    lo, hi, step, selected, marks, *_ = slider(payload, gid, "clear", None)
    assert (lo, hi) == (min(scores), max(scores))
    assert selected == [lo, hi]
    assert 0 < step < hi - lo
    assert len(set(marks.values())) == 2
    fig = build_geometry_figure(
        coordinates=np.zeros((8, 2)), units=project.units(), eligible=[True] * 8,
        semantic_scores=scores,
    )
    assert (fig.data[1].marker.cmin, fig.data[1].marker.cmax) == (lo, hi)
    assert fig.data[1].marker.colorbar.title.text == "Cosine similarity"
    payload["scores"]["lexical"] = [np.nan] * 8
    assert slider(payload, gid, "clear", None)[:6] == (
        0.0, 1.0, 0.001, [0.0, 1.0], {}, {"display": "none"},
    )
