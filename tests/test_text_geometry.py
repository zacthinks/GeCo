"""Original-text geometry input, filtering, and UI contract tests."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from geometric_coder.exceptions import ConfigurationError
from geometric_coder.ui import text_geometry as tg


def test_sentence_transformer_model_accepts_hf_id_or_page_only():
    assert tg.parse_sentence_transformer_model(
        "sentence-transformers/all-MiniLM-L6-v2"
    ) == "sentence-transformers/all-MiniLM-L6-v2"
    assert tg.parse_sentence_transformer_model(
        "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2"
    ) == "sentence-transformers/all-MiniLM-L6-v2"
    for bad in (
        "https://evil.example/sentence-transformers/all-MiniLM-L6-v2",
        "http://huggingface.co/owner/model", "https://huggingface.co@evil.example/a/b",
        "https://huggingface.co/owner/model/tree/main",
        "https://huggingface.co/owner/model?download=1", "https://example.com/payload",
        "owner/../model", "owner", "C:/local/model",
    ):
        with pytest.raises(ValueError):
            tg.parse_sentence_transformer_model(bad)


def test_token_flag_predicate_has_explicit_true_false_and_any():
    flags = tg.normalize_token_flags({
        "is_alpha": "true", "is_stop": "false",
        "like_url": "any", "like_num": "true",
    })
    assert flags == {"is_alpha": True, "is_stop": False, "like_num": True}
    with pytest.raises(ValueError, match="Unsupported"):
        tg.normalize_token_flags({"unknown": "true"})
    with pytest.raises(ValueError, match="Invalid filter"):
        tg.normalize_token_flags({"is_alpha": "maybe"})


def _coder():
    return SimpleNamespace(
        has_geometry=lambda _: False,
        has_view=lambda _: False,
        database=SimpleNamespace(list_observations=lambda **_: []),
    )


def test_bad_source_text_requests_fail_before_teal_project_open(monkeypatch):
    monkeypatch.setattr(tg, "teal_linked_project", lambda _: Path("/tmp/teal"))
    with pytest.raises(ValueError, match="geometry name"):
        tg.create_text_geometry(_coder(), name=" ", method="spacy_dtm")
    with pytest.raises(ValueError, match="Select a spaCy model"):
        tg.create_text_geometry(_coder(), name="DTM", method="spacy_dtm")
    with pytest.raises(ValueError, match="N-grams"):
        tg.create_text_geometry(
            _coder(), name="DTM", method="spacy_dtm",
            model="en_core_web_sm", ngram_min=3, ngram_max=2,
        )
    with pytest.raises(ValueError, match="positive integer"):
        tg.create_text_geometry(
            _coder(), name="DTM", method="spacy_dtm",
            model="en_core_web_sm", min_df=0,
        )
    with pytest.raises(ValueError, match="Hugging Face"):
        tg.create_text_geometry(
            _coder(), name="Embed", method="sentence_transformer",
            model="https://somewhere.example/model",
        )
    with pytest.raises(ValueError, match="model ID"):
        tg.create_text_geometry(_coder(), name="Embed", method="sentence_transformer")
    with pytest.raises(ValueError, match="Truncation"):
        tg.create_text_geometry(
            _coder(), name="Embed", method="sentence_transformer",
            model="owner/model", truncation="other",
        )


@pytest.mark.parametrize("kind", ["span", "teaching_example"])
def test_existing_derived_observations_do_not_block_source_text_preflight(monkeypatch, kind):
    from unittest.mock import Mock

    coder = _coder()
    coder.database.list_observations = Mock(return_value=[{"kind": kind}])
    monkeypatch.setattr(tg, "teal_linked_project", lambda _: Path("/tmp/teal"))
    assert tg._validate_name(coder, "DTM") == "DTM"
    coder.database.list_observations.assert_not_called()


def test_unlinked_workspace_fails_source_text_preflight(monkeypatch):
    coder = _coder()
    monkeypatch.setattr(tg, "teal_linked_project", lambda _: None)
    with pytest.raises(ConfigurationError, match="TeAL-linked"):
        tg.create_text_geometry(coder, name="DTM", method="spacy_dtm")


def test_wizard_exposes_text_source_and_spacy_token_checklists():
    from geometric_coder.ui import representation_ui as ui

    source = Path(ui.__file__).read_text(encoding="utf-8")
    assert 'id="representation-wizard-origin"' in source
    assert '"value": "text"' in source
    assert '"value": "spacy_dtm"' in source
    assert '"value": "sentence_transformer"' in source
    assert 'id="representation-text-model"' in source
    assert '"type": "representation-token-flag"' in source
    assert "create_text_geometry(" in source
    assert "metadata_filters=required" in Path(tg.__file__).read_text(encoding="utf-8")
    assert 'batch_by=linked.documents.primary_key[-1]' in Path(tg.__file__).read_text(encoding="utf-8")
    assert 'tokens, workers=1,' in Path(tg.__file__).read_text(encoding="utf-8")
    assert '{"source": tokens, "target": source}' not in Path(tg.__file__).read_text(encoding="utf-8")
    assert "teal.subset(" not in Path(tg.__file__).read_text(encoding="utf-8")
    assert 'Output("representation-wizard-recipe", "value", allow_duplicate=True)' in source


def test_distinct_spacy_keys_avoid_sentence_level_collisions():
    assert tg._distinct_spacy_keys(["document_id", "sentence_id"]) == (
        "spacy_sentence_id", "token_id",
    )
    assert tg._distinct_spacy_keys([
        "document_id", "sentence_id", "token_id",
        "spacy_sentence_id", "spacy_token_id",
    ]) == ("spacy_sentence_id_2", "spacy_token_id_2")


def test_hf_revision_is_pinned_from_hub_or_existing_commit(monkeypatch):
    import sys
    from types import ModuleType
    fake = ModuleType("huggingface_hub")
    calls = []
    class HfApi:
        def model_info(self, *, repo_id, revision):
            calls.append((repo_id, revision))
            return SimpleNamespace(sha="a" * 40)
    fake.HfApi = HfApi
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert tg._resolve_hf_model_commit("owner/model", "v2") == "a" * 40
    assert calls == [("owner/model", "v2")]
    assert tg._resolve_hf_model_commit("owner/model", "b" * 40) == "b" * 40
    assert calls == [("owner/model", "v2")]


def test_ui_exposes_saved_token_choice_and_compact_radio_attribute_grid():
    from geometric_coder.ui import representation_ui as ui
    source = Path(ui.__file__).read_text(encoding="utf-8")
    assert 'id="representation-text-token-source"' in source
    assert "available_spacy_token_artifacts(project)" in source
    assert 'id="representation-new-tokens-wrap"' in source
    assert 'className="representation-token-grid"' in source
    assert 'className="representation-flag-choice"' in source
    assert "dcc.RadioItems(" in source
    assert "https://spacy.io/models" in source
    assert "https://huggingface.co/models?library=sentence-transformers" in source
    assert "Remote custom code is disabled." not in source


def test_umap_wizard_prefers_cosine_without_changing_translator_default():
    pytest.importorskip("text_analysis_lab")
    from geometric_coder.ui.representation_manager import (
        _operator_for_recipe, geometry_parameter_specs,
    )
    primary, advanced = geometry_parameter_specs("umap")
    metric = next(spec for spec in primary + advanced if spec["name"] == "metric")
    assert metric["default"] == "cosine"
    assert {"cosine", "euclidean"}.issubset(
        {option["value"] for option in metric["options"]}
    )
    assert _operator_for_recipe("umap", {"metric": metric["default"]}).metric == "cosine"


def test_saved_token_dropdown_does_not_expose_model_paths(monkeypatch):
    from geometric_coder.ui import text_geometry as tg
    import sys
    from types import ModuleType

    class Linked:
        def available_spacy_tokens(self):
            return [
                {
                    "label": "prepared_tokens — /very/long/private/path/to/spacy",
                    "value": "art_prepared",
                },
                {"label": "Tokens abcdef12 — en_core_web_sm", "value": "art_other"},
            ]

        def close(self):
            pass

    class Project:
        def __init__(self, path):
            self.geco = object()

        @classmethod
        def open(cls, path):
            return cls(path)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    module = ModuleType("text_analysis_lab.core.project")
    module.Project = Project
    monkeypatch.setitem(sys.modules, "text_analysis_lab.core.project", module)
    monkeypatch.setattr(tg, "teal_linked_project", lambda _: Path("/tmp/teal"))
    monkeypatch.setattr(tg, "_linked_text_source", lambda *_: (Linked(), object()))
    options = tg.available_spacy_token_artifacts(object())
    assert options == [
        {"label": "prepared_tokens", "value": "art_prepared"},
        {"label": "Tokens abcdef12", "value": "art_other"},
    ]


def test_representation_name_suggestions_are_sql_safe_and_collision_free():
    from geometric_coder.ui.representation_ui import (
        _positive_dimensions, suggest_representation_name,
    )

    suggest = suggest_representation_name
    assert suggest("TF-IDF Base", "UMAP", 2, []) == "tf_idf_base_umap_2d"
    assert suggest("TF-IDF Base", "SVD", 50, []) == "tf_idf_base_svd_50d"
    assert suggest("Original text", "spaCy DTM", None, []) == "original_text_spacy_dtm"
    assert suggest("Original text", "Sentence Transformer", None, []) == (
        "original_text_sentence_transformer"
    )
    assert suggest(
        "Original text", "sentence_transformer", None, [],
        model_name="all-MiniLM-L12-v2",
    ) == "original_text_sentence_transformer_all_minilm_l12_v2"
    assert suggest(
        "Original text", "sentence_transformer", None,
        ["original_text_sentence_transformer_all_minilm_l12_v2"],
        model_name="all-MiniLM-L12-v2",
    ) == "original_text_sentence_transformer_all_minilm_l12_v2_2"
    assert suggest("TF-IDF Base", "UMAP", 2, [
        "tf_idf_base_umap_2d", "TF_IDF_BASE_UMAP_2D_2",
    ]) == "tf_idf_base_umap_2d_3"
    assert suggest("9-gram", "UMAP", 2, []) == "representation_9_gram_umap_2d"
    assert suggest("漢字", "SVD", None, []) == "representation_svd"
    assert _positive_dimensions("50") == 50
    assert _positive_dimensions(2.5) is None
    assert _positive_dimensions(None) is None


def test_representation_name_autofill_keeps_manual_edits():
    from geometric_coder.ui.representation_ui import autofill_representation_name

    assert autofill_representation_name("", None, "base_umap_2d") == "base_umap_2d"
    assert autofill_representation_name(
        "base_umap_2d", "base_umap_2d", "base_svd_20d",
    ) == "base_svd_20d"
    assert autofill_representation_name(
        "my_descriptive_geometry", "base_umap_2d", "base_svd_20d",
    ) is None


def test_representation_wizard_wires_live_suggested_names():
    from geometric_coder.ui import representation_ui as ui

    source = Path(ui.__file__).read_text(encoding="utf-8")
    assert 'id="representation-wizard-suggested-name"' in source
    assert 'def suggest_wizard_name(' in source
    assert 'Output("representation-wizard-name", "value", allow_duplicate=True)' in source
    assert 'Input("representation-wizard-view-dimensions", "value")' in source
    assert 'Input("representation-wizard-recipe", "value")' in source
    assert 'Input("representation-text-model", "value")' in source
    assert 'Input("representation-text-model-custom", "value")' in source
    assert "parse_sentence_transformer_model(" in source
    assert 'existing.extend(' in source


def test_sentence_transformer_presets_are_curated_and_use_existing_model_validation():
    from geometric_coder.ui.representation_ui import (
        DEFAULT_SENTENCE_TRANSFORMER_MODEL, SENTENCE_TRANSFORMER_PRESETS,
        selected_sentence_transformer_model,
    )

    assert len(SENTENCE_TRANSFORMER_PRESETS) == 9
    models = [option["value"] for option in SENTENCE_TRANSFORMER_PRESETS]
    assert len(set(models)) == len(models)
    assert all(" params · " in option["label"] and " tokens · " in option["label"]
               for option in SENTENCE_TRANSFORMER_PRESETS)
    assert all("recommended" not in option["label"].lower() and "fast" not in option["label"].lower()
               for option in SENTENCE_TRANSFORMER_PRESETS)
    assert [option["label"].rsplit(" · ", 1)[-1] for option in SENTENCE_TRANSFORMER_PRESETS] == [
        "384d", "384d", "768d", "768d", "768d", "768d", "384d", "384d", "768d",
    ]
    assert [int(option["label"].split(" params · ")[1].split(" tokens")[0])
            for option in SENTENCE_TRANSFORMER_PRESETS] == [
        128, 256, 384, 512, 512, 512, 512, 128, 128,
    ]
    assert DEFAULT_SENTENCE_TRANSFORMER_MODEL == "sentence-transformers/all-MiniLM-L12-v2"
    assert DEFAULT_SENTENCE_TRANSFORMER_MODEL in models
    assert sum("General" in option["label"] for option in SENTENCE_TRANSFORMER_PRESETS) == 4
    assert sum("Search / Q&A" in option["label"] for option in SENTENCE_TRANSFORMER_PRESETS) == 3
    assert sum("Multilingual" in option["label"] for option in SENTENCE_TRANSFORMER_PRESETS) == 2
    assert all("multi-qa-" not in model or "-cos-v1" in model for model in models)
    for model in models:
        assert selected_sentence_transformer_model(model, "ignored") == model
        assert tg.parse_sentence_transformer_model(model) == model
    assert selected_sentence_transformer_model(
        "custom", " https://huggingface.co/owner/model "
    ) == "https://huggingface.co/owner/model"
    assert selected_sentence_transformer_model("custom", None) == ""
    with pytest.raises(ValueError, match="Choose a Sentence Transformer"):
        selected_sentence_transformer_model("unknown", None)
    with pytest.raises(ValueError, match="Choose a Sentence Transformer"):
        selected_sentence_transformer_model(None, None)


def test_sentence_transformer_wizard_preserves_custom_entry_and_advanced_controls():
    from dash import dcc, html
    from geometric_coder.ui import representation_ui as ui

    # Render the actual modal tree, not just a source-string contract.
    modal = ui.representation_modal(
        SimpleNamespace(is_external_backed=False), html=html, dcc=dcc,
        dash_table=__import__("dash").dash_table,
    )

    def find(node, target):
        if getattr(node, "id", None) == target:
            return node
        children = getattr(node, "children", None)
        for child in (children if isinstance(children, (list, tuple))
                      else ([children] if children is not None else [])):
            result = find(child, target)
            if result is not None:
                return result
        return None

    preset = find(modal, "representation-text-model")
    assert isinstance(preset, dcc.Dropdown)
    assert preset.clearable is False
    assert preset.value == ui.DEFAULT_SENTENCE_TRANSFORMER_MODEL
    assert len(preset.options) == 10
    assert preset.options[-1]["value"] == "custom"
    custom = find(modal, "representation-text-model-custom")
    assert isinstance(custom, dcc.Input)
    assert find(modal, "representation-text-model-custom-wrap").style == {
        "display": "none",
    }
    for name in ("representation-text-revision", "representation-text-normalize",
                 "representation-text-truncation"):
        assert find(modal, name) is not None

    source = Path(ui.__file__).read_text(encoding="utf-8")
    assert 'Output("representation-text-model-custom-wrap", "style")' in source
    assert 'State("representation-text-model-custom", "value")' in source
    assert "selected_sentence_transformer_model(" in source
