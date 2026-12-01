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
