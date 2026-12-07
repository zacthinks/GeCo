"""Constructs Center and typed Develop selection regression tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
import pytest

from geometric_coder import GeometricCoder
from geometric_coder.ui.app import _construct_options, _selected_focus_construct_id


def _project(tmp_path: Path) -> GeometricCoder:
    return GeometricCoder.create(
        project_dir=tmp_path / "typed-ui.geco",
        data=pd.DataFrame({"key": [1, 2], "text": ["first", "second"]}),
        keys=["key"], text="text", metadata=[], geometries=None,
    )


def _callback(app, output_fragment: str):
    for output, spec in app.callback_map.items():
        if output_fragment in output:
            return inspect.unwrap(spec["callback"])
    raise AssertionError(f"Missing callback output: {output_fragment}")


def test_construct_selection_restores_old_and_new_sessions(tmp_path: Path) -> None:
    project = _project(tmp_path)
    first = project.create_code("Code")
    scale = project.create_scale("Scale")
    second = project.create_code("Another")
    rows = project.constructs()

    assert _selected_focus_construct_id(rows, {"focus_code_id": first}) == first
    assert _selected_focus_construct_id(rows, {"focus_construct_id": scale, "focus_code_id": first}) == scale
    assert _selected_focus_construct_id(rows, {"focus_construct_id": second}) == second
    assert _selected_focus_construct_id(rows, {"focus_code_id": scale}) is None
    assert _selected_focus_construct_id(rows, {"focus_construct_id": 9999}) is None
    assert [row["value"] for row in _construct_options(rows)] == [first, scale, second]
    assert [row["label"].split(" · ")[-1] for row in _construct_options(rows)] == [
        "Code", "Scale", "Code",
    ]


def test_scale_created_and_revised_without_binary_codes(tmp_path: Path) -> None:
    project = _project(tmp_path)
    scale = project.create_scale("Quality", "first definition")
    assert project.codes() == []
    assert project.construct(scale)["type"] == "scale"
    project.update_scale(scale, "Argument quality", "second definition")
    assert [row["description"] for row in project.scale_versions(scale)] == [
        "first definition", "second definition",
    ]


def test_construct_selector_callback_hides_binary_develop_for_scales(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    code = project.create_code("Code", "binary definition")
    scale = project.create_scale("Scale", "continuous definition")
    app = create_app(project)
    callback = _callback(app, "focus-scale-top-summary.children")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Scale route called a Code-only classifier API")

    monkeypatch.setattr(project, "classifier_specs", forbidden)
    monkeypatch.setattr(project, "classifier_status", forbidden)
    selected_scale = callback(scale)
    assert selected_scale[0] is None
    assert selected_scale[1] == {"display": "none"}
    assert selected_scale[2] == {}
    assert selected_scale[5] == {"display": "none"}
    assert "continuous definition" in str(selected_scale[6])
    assert "Definition version 1" in str(selected_scale[6])
    assert "All observations eligible" not in str(selected_scale[6])
    assert selected_scale[7] == {}
    assert selected_scale[8] == {}

    selected_code = callback(code)
    assert selected_code[0] == code
    assert selected_code[1] == {}
    assert selected_code[2] == {"display": "none"}
    assert selected_code[7] == {"display": "none"}
    assert selected_code[8] == {"display": "none"}

    cleared = callback(None)
    assert cleared[0] is None
    assert cleared[2] == {"display": "none"}


def test_center_lists_both_types_and_guards_binary_content(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    code = project.create_code("Code")
    scale = project.create_scale("Scale")
    app = create_app(project)
    filter_list = _callback(app, "code-center-table.data")
    rows, _, status = filter_list("", "full", [], 0, 0, 0, None)
    assert [(row["construct_id"], row["type"]) for row in rows] == [
        (code, "Code"), (scale, "Scale"),
    ]
    assert "2 constructs" in status
    display = _callback(app, "code-center-type-label.children")
    assert display(scale)[-2] == {}
    assert display(scale)[-1] == "scale-center-mode"
    assert display(code)[-2] == {}
    assert display(code)[-1] == ""


def test_scale_hashtags_are_searchable_in_constructs_center(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    scale = project.create_scale("Argument quality", "A descriptive #argument #quality Scale.")
    project.create_code("Other", "A #binary Code")
    app = create_app(project)

    tags = _callback(app, "code-center-tags.options")(0, 0)
    assert {"label": "#argument", "value": "argument"} in tags
    assert {"label": "#binary", "value": "binary"} in tags

    rows, _, _ = _callback(app, "code-center-table.data")(
        "", "full", ["argument"], 0, 0, 0, None
    )
    assert len(rows) == 1
    assert rows[0]["construct_id"] == scale
    assert rows[0]["type"] == "Scale"
    assert "#quality" in rows[0]["hashtags"]


def test_ui_callbacks_persist_and_restore_scale_and_legacy_code(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    code = project.create_code("Code")
    scale = project.create_scale("Scale")
    app = create_app(project)
    callbacks = [
        inspect.unwrap(entry["callback"])
        for entry in app.callback_map.values() if "callback" in entry
    ]
    persist = next(func for func in callbacks if func.__name__ == "persist_session_state")
    restore = next(func for func in callbacks if func.__name__ == "restore_session")
    session_id = int(project.sessions()[0]["session_id"])
    fields = dict(
        session_id=session_id, geometry_id=None, view_id=None, focal_unit_id=None,
        navigation_history=None, literal_query="", literal_options=[],
        metadata_filters=[], metadata_filter_operator="and", explore_uncoded_values=[],
        context_level=0, context_window=1, page_size="5000", page_number=1,
        navigation_new_only=[], workspace="focus", focus_construct_id=scale,
        focus_code_id=code, focus_classifier_spec_id=123, focus_committee_id=456,
        focus_train_scope_values=[], focus_auto_retrain_values=[], 
        focus_tune_hyperparameter_values=[], focus_context_level=0,
        focus_context_window=1, explore_code_palette=[], presentation_search="",
    )
    persist(**fields)
    saved = project.database.get_session(session_id)["state"]
    assert saved["focus_construct_id"] == scale
    assert saved["focus_code_id"] is None
    assert saved["focus_classifier_spec_id"] is None
    assert saved["focus_committee_id"] is None
    restored = restore(session_id)
    assert restored[23] == scale
    # Echoes of the already-active session must never restore the saved
    # workspace over a user's newly selected Develop tab.
    from dash import no_update
    replayed = restore(session_id, session_id)
    assert len(replayed) == len(restored) == 40
    assert all(item is no_update for item in replayed)
    assert restored[20] == "focus"
    assert restored[24] is None

    project.patch_session_state(
        session_id, {"focus_construct_id": None, "focus_code_id": code}
    )
    restored_legacy = restore(session_id)
    assert restored_legacy[23] == code
    assert restored_legacy[24] == code


def test_scale_creation_and_version_update_through_center_callbacks(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from dash._callback_context import context_value
    from dash._utils import AttributeDict
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    app = create_app(project)
    callbacks = [
        inspect.unwrap(entry["callback"])
        for entry in app.callback_map.values() if "callback" in entry
    ]
    create = next(func for func in callbacks if func.__name__ == "manage_code_modal")
    save = next(func for func in callbacks if func.__name__ == "save_code_center_version")
    token = context_value.set(AttributeDict(
        triggered_inputs=[{"prop_id": "code-modal-create-button.n_clicks", "value": 1}]
    ))
    try:
        # The shared modal is usable from Constructs without creating any Code.
        result = create(0, 0, 1, 0, 0, 1, "center", "Quality", "Initial",
                        0, 0, [], "scale")
        assert result[0] == {"display": "none"}
        assert result[6] is not None
        assert project.codes() == []
        scale = project.constructs()[0]["construct_id"]
        assert project.scale(scale)["name"] == "Quality"
        # The exact same modal can create a Scale directly in Develop.
        result = create(0, 1, 0, 0, 0, 1, "focus", "Clarity", "Definition",
                        0, 0, [], "scale")
        assert result[6] == project.constructs()[1]["construct_id"]
        assert project.codes() == []
    finally:
        context_value.reset(token)
    save(1, scale, "Quality revised", "Revised", 0, 0)
    assert [v["description"] for v in project.scale_versions(scale)] == [
        "Initial", "Revised",
    ]


def test_scale_revision_refreshes_develop_without_resetting_code_state(tmp_path: Path) -> None:
    """A saved revision updates a selected Scale but not Code classifier selections."""
    pytest.importorskip("dash")
    from dash import no_update
    from dash._callback_context import context_value
    from dash._utils import AttributeDict
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    code = project.create_code("Binary", "code definition")
    scale = project.create_scale("Argument quality", "definition v1")
    app = create_app(project)
    route = _callback(app, "focus-scale-top-summary.children")
    save = next(
        inspect.unwrap(entry["callback"])
        for entry in app.callback_map.values()
        if "callback" in entry
        and inspect.unwrap(entry["callback"]).__name__ == "save_code_center_version"
    )

    selected = route(scale)
    assert "Argument quality" in str(selected[6])
    assert "definition v1" in str(selected[6])
    assert "Definition version 1" in str(selected[6])

    # The real save path increments focus-refresh-store. The Construct selection
    # remains unchanged while Dash fires the refresh input.
    saved = save(1, scale, "Argument quality revised", "definition v2", 0, 0)
    assert saved[1] == 1

    token = context_value.set(AttributeDict(
        triggered_inputs=[{"prop_id": "focus-refresh-store.data", "value": 1}]
    ))
    try:
        revised = route(scale, 1)
        unchanged_code = route(code, 1)
    finally:
        context_value.reset(token)

    assert revised[0] is no_update
    assert revised[1] == {"display": "none"}
    assert revised[2] == {}
    assert revised[5] == {"display": "none"}
    assert "Argument quality revised" in str(revised[6])
    assert "definition v2" in str(revised[6])
    assert "Definition version 2" in str(revised[6])
    assert revised[7] == {}
    assert all(value is no_update for value in unchanged_code)

    # Explicit selection changes still switch the Code-only controls normally.
    token = context_value.set(AttributeDict(
        triggered_inputs=[{"prop_id": "focus-construct-dropdown.value", "value": code}]
    ))
    try:
        code_selected = route(code, 1)
    finally:
        context_value.reset(token)
    assert code_selected[0] == code
    assert code_selected[1] == {}
    assert code_selected[2] == {"display": "none"}


def test_ui_source_keeps_legacy_code_callbacks_and_new_shared_state() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "src" / "geometric_coder" / "ui" / "app.py"
    ).read_text(encoding="utf-8")
    assert 'label="Constructs"' in source
    assert '"focus_construct_id": valid_construct' in source
    assert '"focus_code_id": selected_code' in source
    assert 'Input("focus-construct-dropdown", "value")' in source
    assert 'Input("focus-code-dropdown", "value")' in source
    assert 'project.create_scale(' in source
    assert 'project.update_scale(' in source
    assert "project.scale_versions(" in source
    assert 'id="code-modal-construct-type"' in source
    assert 'Create Construct' in source
    assert 'New Construct' in source


def _component_with_id(root, identifier):
    if getattr(root, "id", None) == identifier:
        return root
    children = getattr(root, "children", None)
    if children is None:
        return None
    for child in (children if isinstance(children, (list, tuple)) else [children]):
        found = _component_with_id(child, identifier)
        if found is not None:
            return found
    return None


def test_restored_scale_develop_layout_starts_with_readable_summary(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    scale = project.create_scale("Clarity", "A continuous definition")
    session_id = int(project.sessions()[0]["session_id"])
    project.patch_session_state(session_id, {
        "workspace": "focus",
        "focus_construct_id": scale,
        "focus_code_id": None,
    })
    app = create_app(project)
    layout = app.layout

    top = _component_with_id(layout, "focus-scale-top-summary")
    teaching = _component_with_id(layout, "focus-scale-count-summary")
    assert top.style == {}
    assert "Definition version 1" in str(top.children)
    assert "All observations eligible" not in str(top.children)
    assert teaching.style == {}
    assert teaching.children[1].disabled is True
    assert "Teaching examples" in str(teaching.children[0])
    assert _component_with_id(layout, "focus-scale-state").style == {}
    assert _component_with_id(layout, "focus-active-area").style == {"display": "none"}
    assert _component_with_id(layout, "focus-disabled-message").children == (
        "Select a Code or Scale to begin developing it."
    )


def test_scale_color_overlay_reuses_displayed_1d_coordinates() -> None:
    import numpy as np
    from geometric_coder.ui.app import _base_geometry_display_points
    from geometric_coder.ui.figures import build_geometry_figure

    units = [
        {"unit_id": 11, "user_key": {"id": "A"}},
        {"unit_id": 12, "user_key": {"id": "B"}},
    ]
    figure = build_geometry_figure(
        coordinates=np.array([[0.5], [1.5]]),
        units=units, eligible=[False, False],
    )
    displayed = _base_geometry_display_points(figure)
    assert set(displayed) == {11, 12}
    assert displayed[11][0] == 0.5
    assert displayed[12][0] == 1.5
    assert displayed[11][1] == figure.data[0].y[0]
    assert displayed[12][1] == figure.data[0].y[1]
    assert displayed[11][1] != displayed[12][1]


def test_scale_center_uses_continuous_signed_green_plotly_colorbar() -> None:
    from pathlib import Path
    source = (
        Path(__file__).resolve().parents[1]
        / "src" / "geometric_coder" / "ui" / "app.py"
    ).read_text(encoding="utf-8")
    scale_overlay = source.split('mode="markers", name="Fitted Scale position",', 1)[1]
    scale_overlay = scale_overlay.split("hovertemplate=", 1)[0]
    assert '"color": [score for _, _, score in plotted]' in scale_overlay
    assert '"colorscale": [[0.0, "#e7f1ea"], [1.0, "#1d4930"]]' in scale_overlay
    assert '"showscale": True' in scale_overlay
    assert '"colorbar": {"title": "Scale position"}' in scale_overlay
    assert '"Viridis"' not in scale_overlay
    assert 'model["status"] == "current"' in source
    assert 'trace.name = "Unscored observations"' in source


def test_develop_definitions_use_safe_markdown(tmp_path: Path) -> None:
    dcc = pytest.importorskip("dash.dcc")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    body = "# Heading\n\n- **Evidence**\n- [Link](https://example.org)\n\n<script>alert(1)</script>"
    code = project.create_code("Formatted Code", body)
    scale = project.create_scale("Formatted Scale", body)
    blank_code = project.create_code("Blank Code", "")
    blank_scale = project.create_scale("Blank Scale", "")
    app = create_app(project)
    summary = _callback(app, "focus-code-definition.children")
    route = _callback(app, "focus-scale-top-summary.children")

    for rendered in (summary(code, 0, 0, "focus")[0], route(scale)[6].children[1]):
        assert isinstance(rendered, dcc.Markdown)
        assert rendered.children == body
        assert rendered.dangerously_allow_html is False
    assert summary(blank_code, 0, 0, "focus")[0] == "No description has been written yet."
    assert route(blank_scale)[6].children[1] == "No description yet."
    assert project.construct(code)["description"] == body
    assert project.construct(scale)["description"] == body


def test_center_judgment_filter_uses_effective_human_assignments(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    project = _project(tmp_path)
    code = project.create_code("Code")
    other = project.create_code("Other")
    first, second = [int(row["observation_id"]) for row in project.database.list_observations()]
    project.annotate(first, code, "positive")
    project.annotate(first, code, "negative")
    project.annotate(second, code, "unsure")
    project.annotate(second, other, "positive")
    app = create_app(project)
    load = _callback(app, "code-center-units-table.data")
    args = (code, "codes", "list", 0, 0, 0)
    assert load(*args) == []
    assert [r["observation_id"] for r in load(*args, "negative")] == [first]
    assert [r["observation_id"] for r in load(*args, "unsure")] == [second]
    project.annotate(first, code, "positive")
    assert [r["observation_id"] for r in load(*args, "positive")] == [first]
    assert load(*args, "negative") == []
    assert project.positive_observations_for_code(code) == project.database.observations_for_code_judgment(code, "positive")
    assert _component_with_id(app.layout, "code-center-judgment-filter").value == "positive"


def test_code_auto_next_strategy_options_and_invalid_reset(tmp_path: Path) -> None:
    pytest.importorskip("dash")
    from geometric_coder.ui.app import create_app

    app = create_app(_project(tmp_path))
    update = _callback(app, "focus-auto-next.options")
    classifier, off = update("classifier", None)
    assert [row["label"] for row in classifier] == [
        "Off", "Most likely", "Least likely", "Most uncertain", "Review unsure", "Random",
    ]
    assert off == "off"
    committee, retained = update("committee", "focus-most-uncertain")
    assert [row["label"] for row in committee] == [
        "Off", "Most likely", "Least likely", "Most uncertain",
        "Greatest disagreement", "Review unsure", "Random",
    ]
    assert retained == "focus-most-uncertain"
    _, reset = update("classifier", "focus-disagreement")
    assert reset == "off"
    assert update("committee", reset)[1] == "off"
    assert update("classifier", "focus-random")[1] == "focus-random"


def test_code_auto_next_only_after_saved_judgment_and_training(tmp_path: Path, monkeypatch) -> None:
    dash = pytest.importorskip("dash")
    from dash._callback_context import context_value
    from dash._utils import AttributeDict
    from geometric_coder import CountGeometry
    from geometric_coder.ui.app import create_app

    project = GeometricCoder.create(
        project_dir=tmp_path / "auto-code.geco",
        data=pd.DataFrame({"key": list(range(6)), "text": [
            "alpha clear", "beta clear", "gamma weak", "delta weak", "epsilon", "zeta",
        ]}),
        keys=["key"], text="text", metadata=[],
        geometries={"lexical": CountGeometry(lemmatize=False, weighting="tfidf")},
    )
    code = project.create_code("Code")
    session = int(project.sessions()[0]["session_id"])
    project.ensure_default_classifier_specs(code_id=code)
    classifier = int(project.classifier_specs(code_id=code)[0]["classifier_spec_id"])
    units = [int(row["unit_id"]) for row in project.units()]
    app = create_app(project)
    callbacks = {inspect.unwrap(row["callback"]).__name__: inspect.unwrap(row["callback"])
                 for row in app.callback_map.values() if "callback" in row}
    save = callbacks["annotate_focus_unit"]
    train = callbacks["train_after_develop_judgment"]
    advance = callbacks["auto_focus_recommend"]
    order = []
    original_train = project.train_classifiers_after_evidence_change
    original_recommend = project.focus_recommendation

    def train_spy(**kwargs):
        order.append("train")
        return original_train(**kwargs)

    def recommend_spy(**kwargs):
        order.append("recommend")
        assert kwargs["auto_retrain"] is False
        return original_recommend(**kwargs)

    monkeypatch.setattr(project, "train_classifiers_after_evidence_change", train_spy)
    monkeypatch.setattr(project, "focus_recommendation", recommend_spy)

    def judge(unit, choice, auto, button="focus-label-positive"):
        token = context_value.set(AttributeDict(triggered_inputs=[
            {"prop_id": f"{button}.n_clicks", "value": 1},
        ]))
        try:
            return save(1, 0, 0, code, unit, session, {}, [unit], 0, None, None,
                        auto, [], [], "classifier", classifier, None, choice, "focus")
        finally:
            context_value.reset(token)

    off = judge(units[0], "off", [])
    assert off[-1] is dash.no_update and off[3] is dash.no_update
    noop = judge(units[0], "focus-random", ["auto"])
    assert noop[-1] is dash.no_update and noop[3] is dash.no_update
    assert not order
    saved = judge(units[1], "focus-random", ["auto"], "focus-label-negative")
    assert saved[-1] is dash.no_update and saved[3] is not dash.no_update
    assert not order
    completed = train(saved[3], 0)
    assert order == ["train"]
    request = completed[-1]
    assert request["event_id"] is not None
    changed = advance(request, "off", "classifier", code, session, classifier, None,
                      units[1], {}, "focus")
    assert all(item is dash.no_update for item in changed)
    result = advance(request, "focus-random", "classifier", code, session, classifier, None,
                     units[1], {}, "focus")
    assert order == ["train", "recommend"]
    assert result[0] not in units[:2]
    assert result[3]["strategy"] == "random"
    assert len(project.current_annotations(code)) == 2
    saved = judge(result[0], "focus-random", [])
    assert saved[3] is dash.no_update and saved[-1]["focal_id"] == result[0]

    def fail(*args, **kwargs):
        raise ValueError("simulated rejected save")
    monkeypatch.setattr(project, "annotate_span", fail)
    with pytest.raises(ValueError, match="simulated rejected save"):
        judge(units[1], "focus-random", [], "focus-label-positive")
    assert order == ["train", "recommend"]


def test_auto_review_unsure_excludes_current_unit(tmp_path: Path) -> None:
    project = _project(tmp_path)
    code = project.create_code("Code")
    session = int(project.sessions()[0]["session_id"])
    units = project.units()
    first, second = [int(row["unit_id"]) for row in units]
    project.annotate(project.observation_id_for_unit(first), code, "unsure")
    assert project.focus_recommendation(
        code_id=code, session_id=session, strategy="review_unsure",
        exclude_review_unit_id=first,
    ) is None
    project.annotate(project.observation_id_for_unit(second), code, "unsure")
    result = project.focus_recommendation(
        code_id=code, session_id=session, strategy="review_unsure",
        exclude_review_unit_id=first,
    )
    assert result["unit_id"] == second
