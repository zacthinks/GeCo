from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from geometric_coder import (
    CountGeometry,
    GeometricCoder,
    SentenceTransformerGeometry,
    SVDGeometry,
    ViewSpec,
)
from geometric_coder.exceptions import ConfigurationError


def data() -> pd.DataFrame:
    return pd.DataFrame({
        "id": range(6),
        "text": ["red apple", "blue pear", "red pear", "blue apple", "green pear", "green apple"],
    })


def test_count_and_svd_reopen_export(tmp_path: Path) -> None:
    count = CountGeometry(lemmatize=False, weighting="tfidf")
    coder = GeometricCoder.create(
        project_dir=tmp_path / "project",
        data=data(), keys=["id"], text="text",
        geometries={"count": count, "svd": SVDGeometry(count, n_components=2)},
    )
    texts = ["red pear", "unseen", "blue apple", "red pear"]
    expected = {name: geom.transform_texts(texts) for name, geom in
                coder.runtime_geometries().items()}
    reopened = GeometricCoder.open(tmp_path / "project")
    before = reopened.geometries()
    for name in ("count", "svd"):
        frozen = reopened.export_geometry(name)
        assert frozen.geometry_id == reopened.export_geometry(frozen.geometry_id).geometry_id
        path = tmp_path / f"{name}.joblib"
        joblib.dump(frozen, path)
        loaded = joblib.load(path)
        result = loaded.transform_texts(texts, device="cpu")
        assert result.shape == (len(texts), frozen.feature_width)
        assert sparse.issparse(result) == (name == "count")
        if name == "count":
            assert loaded.state["vectorizer"].tokenizer.__self__._matrix is None
            np.testing.assert_array_equal(result.toarray(), expected[name].toarray())
        else:
            np.testing.assert_allclose(result, expected[name], atol=1e-7)
        with pytest.raises(ConfigurationError, match="format version"):
            replace(loaded, format_version=2).transform_texts(texts)
        with pytest.raises(ConfigurationError, match="expected"):
            replace(loaded, feature_width=999).transform_texts(texts)
    assert reopened.geometries() == before


def test_pinned_encoder_and_legacy_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    revision = "a" * 40
    snapshot = tmp_path / revision
    snapshot.mkdir()
    calls = []

    def download(*, repo_id, revision):
        calls.append((repo_id, revision))
        return str(snapshot)

    class Encoder:
        def __init__(self, model, *, device=None, local_files_only=False):
            if model == str(snapshot):
                assert local_files_only
            self.device = device

        def encode(self, texts, **kwargs):
            return np.asarray([[len(text), text.count("e"), text.count("a")]
                               for text in texts], dtype=np.float32)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(
        SentenceTransformer=Encoder
    ))
    monkeypatch.setattr(SentenceTransformerGeometry, "default_view", ViewSpec("pca"))
    coder = GeometricCoder.create(
        project_dir=tmp_path / "project",
        data=data(), keys=["id"], text="text",
        geometries={
            "pinned": SentenceTransformerGeometry("example/model", revision=revision),
            "legacy": SentenceTransformerGeometry("example/model"),
        },
    )
    texts = ["red", "pear", "red"]
    expected = coder.runtime_geometries()["pinned"].transform_texts(texts)
    reopened = GeometricCoder.open(tmp_path / "project")
    frozen = reopened.export_geometry("pinned")
    assert frozen.configuration["revision"] == revision
    assert not frozen.matrix_sparse
    path = tmp_path / "frozen.joblib"
    joblib.dump(frozen, path)
    np.testing.assert_array_equal(joblib.load(path).transform_texts(texts), expected)
    assert calls and all(call == ("example/model", revision) for call in calls)
    with pytest.raises(ConfigurationError, match="immutable fitted model revision"):
        reopened.export_geometry("legacy")
    with pytest.raises(ConfigurationError, match="full Hugging Face commit"):
        SentenceTransformerGeometry("example/model", revision="main")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(
        snapshot_download=lambda **kwargs: str(tmp_path / "other")
    ))
    with pytest.raises(ConfigurationError, match="Cannot load pinned sentence encoder"):
        frozen.transform_texts(texts)
