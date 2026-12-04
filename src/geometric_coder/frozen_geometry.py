"""Versioned, trusted-object export of retained text geometry transforms."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from geometric_coder.exceptions import ConfigurationError
from geometric_coder.geometry import CountGeometry, SentenceTransformerGeometry
from geometric_coder.geometry.base import Matrix


def detached_vectorizer(state: dict[str, Any], width: int) -> Any:
    """Copy fitted lexical state without the original geometry or corpus matrix."""
    vectorizer = state.get("vectorizer")
    if not isinstance(vectorizer, (CountVectorizer, TfidfVectorizer)):
        raise ConfigurationError("Missing fitted Count vectorizer.")
    if len(vectorizer.get_feature_names_out()) != width:
        raise ConfigurationError("Retained Count vocabulary does not match geometry width.")
    owner = getattr(vectorizer.tokenizer, "__self__", None)
    if not isinstance(owner, CountGeometry) or owner._nlp is None:
        raise ConfigurationError("Retained Count tokenizer state is unavailable.")
    tokenizer = CountGeometry(
        **{key: value for key, value in owner.configuration().items() if key != "type"}
    )
    tokenizer._nlp = deepcopy(owner._nlp)
    return deepcopy(vectorizer, {id(owner): tokenizer})


@dataclass(frozen=True, slots=True)
class FrozenGeometryExport:
    """Version 1 neutral geometry payload; serialize only with trusted joblib.

    No training matrix, project connection, or live neural encoder is retained.
    External references are descriptors, not executable local estimators.
    """

    format_version: int
    geometry_id: int
    name: str
    kind: str
    feature_width: int
    matrix_sparse: bool
    supports_query: bool
    supports_text_transform: bool
    configuration: dict[str, Any]
    provenance: dict[str, Any]
    external_ref: Any
    state: dict[str, Any]
    dependencies: tuple[FrozenGeometryExport, ...] = ()

    def transform_texts(self, texts: list[str], *, device: str | None = None) -> Matrix:
        """Transform ordered new text without fitting; default to CPU."""
        if self.format_version != 1:
            raise ConfigurationError("Unsupported frozen geometry format version.")
        if not self.supports_text_transform:
            raise ConfigurationError(f"Geometry {self.name!r} does not support text replay.")
        if self.kind == "external":
            raise ConfigurationError("External geometry replay requires the original provider.")
        selected = device or "cpu"
        if self.kind == "count":
            if selected != "cpu":
                raise ConfigurationError("Count geometry replay requires CPU.")
            vectorizer = self.state.get("vectorizer")
            if not isinstance(vectorizer, (CountVectorizer, TfidfVectorizer)):
                raise ConfigurationError("Missing fitted Count vectorizer.")
            matrix: Matrix = sparse.csr_matrix(vectorizer.transform(texts))
        elif self.kind == "sentence_transformer":
            config = dict(self.configuration)
            config.pop("type", None)
            config["device"] = selected
            config["show_progress_bar"] = False
            if not config.get("revision"):
                raise ConfigurationError("Frozen encoder requires an immutable model revision.")
            encoder = SentenceTransformerGeometry(**config)
            matrix = encoder.transform_texts(texts)
        elif self.kind == "svd":
            reducer = self.state.get("reducer")
            if len(self.dependencies) != 1 or not isinstance(reducer, TruncatedSVD):
                raise ConfigurationError("Missing fitted SVD dependency or reducer.")
            source = self.dependencies[0].transform_texts(texts, device=selected)
            matrix = np.asarray(reducer.transform(source), dtype=np.float32)
        else:
            raise ConfigurationError(f"Unsupported frozen geometry kind {self.kind!r}.")
        if matrix.shape != (len(texts), self.feature_width):
            raise ConfigurationError(
                f"Frozen geometry {self.name!r} returned shape {matrix.shape}; "
                f"expected {(len(texts), self.feature_width)}."
            )
        if bool(sparse.issparse(matrix)) != self.matrix_sparse:
            raise ConfigurationError("Frozen geometry returned an incompatible matrix kind.")
        return matrix
