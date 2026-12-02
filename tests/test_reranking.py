"""Reranking execution tests with an injected local pair scorer."""
import numpy as np
import pandas as pd
import pytest

from geometric_coder import GeometricCoder
from geometric_coder import reranking


@pytest.fixture
def project(tmp_path):
    return GeometricCoder.create(
        project_dir=tmp_path / "sample.geco",
        data=pd.DataFrame({"id": [17, 3, 91, 8], "text": ["0", "1", "2", "3"]}),
        keys=["id"], text="text", geometries=None,
    )


def test_fresh_sample_and_batched_native_scores(project, monkeypatch):
    calls = []
    class Scorer:
        def predict(self, pairs, **kwargs):
            calls.extend(pairs)
            return np.array([float(text) - 2 for _, text in pairs])

    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    monkeypatch.setattr(reranking, "resolve_device", lambda: "cpu")
    seeds = iter([7, 12, 30])
    monkeypatch.setattr(reranking.secrets, "randbits", lambda _: next(seeds))
    first = reranking.evaluate_rerank(project, "q", "org/model", sample_size=2, batch_size=1)
    second = reranking.evaluate_rerank(project, "q", "org/model", sample_size=2)
    assert first["result_id"] != second["result_id"]
    assert first["provenance"]["seed"] != second["provenance"]["seed"]
    assert len(calls) == 4
    assert second["scores"] == [float(i) - 2 for i in second["positions"]]
    all_rows = reranking.evaluate_rerank(project, "q", "org/model", batch_size=2)
    assert all_rows["positions"] == [0, 1, 2, 3]
    assert all_rows["scores"] == [-2., -1., 0., 1.]
    assert len(calls) == 8


@pytest.mark.parametrize("bad", [[float("nan")], [[1, 2]], [1, 2]])
def test_failed_scoring_preserves_previous(project, monkeypatch, bad):
    class Scorer:
        def predict(self, pairs, **kwargs):
            return bad
    cache = project.saved_semantic_searches
    rid = cache.store_rerank(cache.capture_rerank("q", "org/model"),
                             [0], [3.], provenance={})
    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    monkeypatch.setattr(reranking, "resolve_device", lambda: "cpu")
    with pytest.raises(ValueError, match="finite relevance score"):
        reranking.evaluate_rerank(project, "q", "org/model", sample_size=1)
    assert cache.find_rerank("q", "org/model")["result_id"] == rid


def test_cancel_during_model_load_and_batch_preserves_exact_saved_snapshot(project, monkeypatch):
    from geometric_coder.ui.working import WorkingController, OperationCancelled

    cache = project.saved_semantic_searches
    cache.store_rerank(cache.capture_rerank("q", "org/model"), [2], [7.], provenance={})
    previous = cache.find_rerank("q", "org/model")
    ctl = WorkingController()
    monkeypatch.setattr(reranking, "resolve_device", lambda: "cpu")

    class Scorer:
        def predict(self, pairs, **kwargs):
            ctl.abort("b" * 32)
            return np.zeros(len(pairs))

    def cancel_load(*args):
        ctl.abort("a" * 32)
        return Scorer(), "a" * 40

    monkeypatch.setattr(reranking, "_load_model", cancel_load)
    with pytest.raises(OperationCancelled), ctl.operation(
        "a" * 32, progress=True, cancellable=True,
    ) as op:
        reranking.evaluate_rerank(project, "q", "org/model", operation=op)
    assert ctl.status("a" * 32)["state"] == "canceled"
    assert cache.find_rerank("q", "org/model") == previous
    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    with pytest.raises(OperationCancelled), ctl.operation(
        "b" * 32, progress=True, cancellable=True,
    ) as op:
        reranking.evaluate_rerank(project, "q", "org/model", batch_size=1, operation=op)
    assert ctl.status("b" * 32)["state"] == "canceled"
    assert cache.find_rerank("q", "org/model") == previous


def test_cancel_before_commit_and_commit_wins_with_real_sqlite(project, monkeypatch):
    from geometric_coder.ui.working import WorkingController, OperationCancelled
    from geometric_coder.search_results import SavedSemanticSearches

    cache = project.saved_semantic_searches
    cache.store_rerank(cache.capture_rerank("q", "org/model"), [2], [7.], provenance={})
    previous = cache.find_rerank("q", "org/model")
    ctl = WorkingController()
    monkeypatch.setattr(reranking, "resolve_device", lambda: "cpu")

    class Scorer:
        def predict(self, pairs, **kwargs):
            return np.array([float(text) for _, text in pairs])

    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    original = SavedSemanticSearches.store_rerank
    with pytest.raises(OperationCancelled), ctl.operation(
        "a" * 32, progress=True, cancellable=True,
    ) as op:
        report = op.report
        def cancel_at_save(stage, *args):
            report(stage, *args)
            if stage == "Saving reranking result":
                ctl.abort("a" * 32)
        monkeypatch.setattr(op, "report", cancel_at_save)
        reranking.evaluate_rerank(project, "q", "org/model", operation=op)
    assert cache.find_rerank("q", "org/model") == previous

    def commit_wins(self, *args, **kwargs):
        assert ctl.abort("b" * 32)["state"] == "committing"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SavedSemanticSearches, "store_rerank", commit_wins)
    with ctl.operation("b" * 32, progress=True, cancellable=True) as op:
        saved = reranking.evaluate_rerank(project, "q", "org/model", operation=op)
    assert ctl.status("b" * 32)["state"] == "succeeded"
    assert saved["result_id"] != previous["result_id"]
    assert saved["scores"] == [0., 1., 2., 3.]
    assert cache.find_rerank("q", "org/model") == saved


def test_publication_failure_rolls_back_replacement(project, monkeypatch):
    import sqlite3
    from geometric_coder.ui.working import WorkingController

    cache = project.saved_semantic_searches
    cache.store_rerank(cache.capture_rerank("q", "org/model"), [2], [7.], provenance={})
    previous = cache.find_rerank("q", "org/model")
    # Force SQLite to reject the replacement after its DELETE statement.
    with project.database.connect() as con:
        con.execute("""CREATE TRIGGER reject_rerank BEFORE INSERT ON semantic_search_results
                       WHEN NEW.method='rerank' BEGIN
                       SELECT RAISE(ABORT, 'injected publication failure'); END""")
    ctl = WorkingController()
    monkeypatch.setattr(reranking, "resolve_device", lambda: "cpu")

    class Scorer:
        def predict(self, pairs, **kwargs):
            return np.zeros(len(pairs))

    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    with pytest.raises(sqlite3.IntegrityError, match="injected publication failure"), ctl.operation(
        "a" * 32, progress=True, cancellable=True,
    ) as op:
        reranking.evaluate_rerank(project, "q", "org/model", operation=op)
    assert ctl.status("a" * 32)["state"] == "failed"
    assert cache.find_rerank("q", "org/model") == previous


def test_effective_runtime_provenance_survives_reopen(project, monkeypatch):
    from types import SimpleNamespace

    class Transformer:
        processing_kwargs = {"text": {"truncation": "longest_first"},
                             "chat_template": {"restore_suffix": True}}

    class LogitScore:
        pass

    class Identity:
        pass

    class Scorer:
        max_length = 32768
        _geco_original_max_length = 40960
        tokenizer = SimpleNamespace(
            model_max_length=32768, truncation_side="right", padding_side="left",
            chat_template="query/document template",
        )
        default_prompt_name = "query"
        prompts = {"query": "Retrieve relevant passages"}
        activation_fn = Identity()

        def children(self):
            return iter([Transformer(), LogitScore()])

        def predict(self, pairs, **kwargs):
            return np.array([float(text) for _, text in pairs])

    monkeypatch.setattr(reranking, "_load_model", lambda *args: (Scorer(), "a" * 40))
    monkeypatch.setattr(reranking, "resolve_device", lambda: "cpu")
    result = reranking.evaluate_rerank(
        project, "q", "org/model", revision="main", sample_size=2, batch_size=1,
    )
    reopened = GeometricCoder.open(project.project_dir)
    loaded = reopened.saved_semantic_searches.find_rerank("q", "org/model")
    assert loaded == result
    provenance = loaded["provenance"]
    assert provenance["library_versions"] == {
        name: reranking.version(name) for name in
        ("sentence-transformers", "transformers", "torch", "huggingface-hub")
    }
    assert provenance["max_length"] == 32768
    assert provenance["configured_max_length"] == 40960
    assert provenance["tokenizer_max_length"] == 32768
    assert provenance["effective_prompt"] == "Retrieve relevant passages"
    assert provenance["chat_template"] == "query/document template"
    assert provenance["processing_kwargs"]["text"]["truncation"] == "longest_first"
    assert provenance["restore_chat_suffix"] is True
    assert provenance["truncation_side"] == "right"
    assert provenance["padding_side"] == "left"
    assert provenance["scoring_modules"] == ["Transformer", "LogitScore"]
    assert provenance["activation"] == "Identity"
    assert provenance["score_policy"] == "model_default_activation"
    assert provenance["revision"] == "a" * 40
    assert provenance["requested_revision"] == "main"
    assert provenance["device"] == "cpu"
    assert provenance["batch_size"] == 1
    assert provenance["selection"] == "uniform_without_replacement"
    assert isinstance(provenance["seed"], int)
