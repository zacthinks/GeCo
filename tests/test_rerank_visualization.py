"""Partial score presentation must preserve navigation and stable trace indices."""
import numpy as np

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
