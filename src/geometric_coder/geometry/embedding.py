"""SentenceTransformer-based embedding geometries."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from geometric_coder.exceptions import ConfigurationError, MissingOptionalDependencyError
from geometric_coder.geometry.base import Geometry, Matrix, ViewSpec


@dataclass(frozen=True, slots=True)
class EmbeddingOptions:
    model: str
    normalize_embeddings: bool = True
    batch_size: int = 32
    device: str | None = None
    show_progress_bar: bool = True
    revision: str | None = None


class SentenceTransformerGeometry(Geometry):
    """Dense sentence or short-document embeddings."""

    default_view = ViewSpec(
        "umap",
        {
            "n_components": 2,
            "metric": "cosine",
            "n_neighbors": 15,
            "min_dist": 0.05,
            "spread": 2.5,
            "repulsion_strength": 1.5,
            "random_state": 0,
        },
    )

    def __init__(self, model: str, **kwargs: Any) -> None:
        super().__init__()
        self.options = EmbeddingOptions(model=model, **kwargs)
        if self.options.revision is not None and not re.fullmatch(
            r"[0-9a-f]{40}", self.options.revision
        ):
            raise ConfigurationError("Model revision must be a full Hugging Face commit SHA.")
        self._model: Any | None = None
        # Only set on a per-session restored geometry. Never serialized.
        self._session_device_conflict: str | None = None

    @property
    def supports_query(self) -> bool:
        return self._model is not None

    @property
    def supports_text_transform(self) -> bool:
        return self._model is not None

    def _load_model(self) -> Any:
        # Reject only when this geometry is actually used, not while an
        # unrelated compatible geometry is being restored or queried.
        if self._session_device_conflict is not None:
            raise ConfigurationError(self._session_device_conflict)
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise MissingOptionalDependencyError(
                "SentenceTransformerGeometry requires the 'embeddings' extra: "
                "uv sync --extra embeddings"
            ) from None
        model = self.options.model
        if self.options.revision is not None:
            from huggingface_hub import snapshot_download

            if Path(model).exists():
                raise ConfigurationError("Pinned sentence encoder requires a Hub model ID.")
            try:
                snapshot = Path(snapshot_download(repo_id=model, revision=self.options.revision))
                if snapshot.name != self.options.revision:
                    raise ConfigurationError("Resolved model snapshot does not match pinned revision.")
                self._model = SentenceTransformer(
                    str(snapshot), device=self.options.device, local_files_only=True
                )
            except Exception as exc:
                raise ConfigurationError(
                    f"Cannot load pinned sentence encoder {model!r} at {self.options.revision}."
                ) from exc
        else:
            self._model = SentenceTransformer(model, device=self.options.device)
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        model = self._load_model()
        encoded = model.encode(
            texts,
            batch_size=self.options.batch_size,
            show_progress_bar=self.options.show_progress_bar,
            normalize_embeddings=self.options.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.asarray(encoded, dtype=np.float32)

    def _fit_transform(self, texts: list[str]) -> Matrix:
        return self._encode(texts)

    def transform_texts(self, texts: list[str]) -> Matrix:
        return self._encode(texts)

    def configuration(self) -> dict[str, Any]:
        config = asdict(self.options)
        if self.options.revision is None:
            config.pop("revision")
        return {"type": "sentence_transformer", **config}

    def artifact_state(self) -> dict[str, Any]:
        # Legacy unpinned encoders remain usable, but cannot be frozen reliably.
        if self._model is not None and self.options.revision is not None:
            return {"model_revision": self.options.revision}
        return {}

    def load_artifact_state(self, state: dict[str, Any]) -> None:
        if state != {"model_revision": self.options.revision}:
            raise ConfigurationError("Persisted encoder revision does not match configuration.")
