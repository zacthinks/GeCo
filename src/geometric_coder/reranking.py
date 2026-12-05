"""Local, explicit query-document scoring; no geometry or provider mutation."""
from __future__ import annotations

import re
import secrets
from importlib.metadata import version
from contextlib import nullcontext
from numbers import Integral
from typing import TYPE_CHECKING, Any

import numpy as np

from geometric_coder.runtime_device import current_device, resolve_device

if TYPE_CHECKING:
    from geometric_coder.project import GeometricCoder

# Approximate parameters, advertised token limit (query and formatting included),
# and language support. Actual effective context is captured at execution.
RERANK_MODELS = (
    ("cross-encoder/ms-marco-MiniLM-L6-v2", "22.7M", 512, "English"),
    ("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "~118M", 512, "15 languages"),
    ("Alibaba-NLP/gte-reranker-modernbert-base", "149M", 8192, "English"),
    ("BAAI/bge-reranker-v2-m3", "568M", 8192, "Multilingual"),
    ("Qwen/Qwen3-Reranker-0.6B", "600M", 32768, "100+ languages"),
)


def model_identifier(value: str) -> str:
    """Accept Hub repository IDs only, never local paths or arbitrary URLs."""
    clean = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*/[A-Za-z0-9_][A-Za-z0-9_.-]*", clean):
        raise ValueError("Enter a Hugging Face model identifier (owner/model).")
    if ".." in clean or "--" in clean:
        raise ValueError("Invalid Hugging Face model identifier.")
    return clean


def _load_model(model_id: str, revision: str | None, device: str):
    """Resolve an immutable revision before loading; do not allow remote code."""
    from huggingface_hub import HfApi
    from sentence_transformers import CrossEncoder

    # A pinned commit can be reopened from the local HF cache offline.
    resolved = revision if revision and re.fullmatch(r"[0-9a-f]{40}", revision) else None
    if resolved is None:
        resolved = HfApi().model_info(model_id, revision=revision).sha
    if not resolved or not re.fullmatch(r"[0-9a-f]{40}", resolved):
        raise ValueError("Could not resolve an immutable model revision.")
    model = CrossEncoder(
        model_id, revision=resolved, device=device, trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    if getattr(model, "num_labels", None) != 1:
        raise ValueError("Choose a reranker returning one relevance score per pair.")
    modules = list(model.children())
    if model_id == "Qwen/Qwen3-Reranker-0.6B" and not any(
        type(module).__name__ == "LogitScore" for module in modules
    ):
        raise ValueError("Qwen3 revision lacks the supported native relevance-scoring module.")
    # The author advertises 32k even though the current configuration permits
    # 40960 positions. Do not silently exceed the advertised trained context.
    model._geco_original_max_length = int(model.max_length)
    advertised = next((entry[2] for entry in RERANK_MODELS if entry[0] == model_id), None)
    if advertised is not None and model.max_length > advertised:
        model.max_length = advertised
    return model, resolved


def runtime_provenance(model: Any) -> dict[str, Any]:
    """Describe the actual inference policy, not just advertised model metadata."""
    tokenizer = getattr(model, "tokenizer", None)
    modules = list(model.children()) if hasattr(model, "children") else []
    first = modules[0] if modules else None
    prompt_name = getattr(model, "default_prompt_name", None)
    prompts = getattr(model, "prompts", None) or {}
    processing = getattr(first, "processing_kwargs", {}) or {}
    return {
        "library_versions": {name: version(name) for name in
                             ("sentence-transformers", "transformers", "torch", "huggingface-hub")},
        "max_length": getattr(model, "max_length", None),
        "configured_max_length": getattr(model, "_geco_original_max_length", None),
        "tokenizer_max_length": getattr(tokenizer, "model_max_length", None),
        "default_prompt_name": prompt_name,
        "effective_prompt": prompts.get(prompt_name),
        "prompts": prompts,
        "chat_template": getattr(tokenizer, "chat_template", None),
        "processing_kwargs": processing,
        "truncation_policy": "upstream model preprocessing; limits include query and formatting",
        "truncation_side": getattr(tokenizer, "truncation_side", None),
        "restore_chat_suffix": processing.get("chat_template", {}).get("restore_suffix", True),
        "padding_side": getattr(tokenizer, "padding_side", None),
        "scoring_modules": [type(module).__name__ for module in modules],
    }


def evaluate_rerank(
    project: GeometricCoder, query: str, model_id: str, *,
    sample_size: int | None = None, revision: str | None = None,
    batch_size: int = 8, operation: Any = None,
) -> dict[str, Any]:
    """Score a fresh uniform sample, committing only after all pairs succeed.

    None means explicitly evaluate the complete atomic corpus. Positions are
    sorted for bounded indexed reads; the sample itself is without replacement.
    """
    if operation is not None:
        operation.checkpoint()
    model_id = model_identifier(model_id)
    query = str(query).strip()
    revision = str(revision).strip() if revision else None
    cache = project.saved_semantic_searches
    snapshot = cache.capture_rerank(query, model_id)
    count = snapshot.unit_count
    size = count if sample_size is None else sample_size
    if (isinstance(size, bool) or not isinstance(size, Integral)
            or not 1 <= size <= count):
        raise ValueError(f"Sample size must be an integer from 1 to {count}.")
    if (isinstance(batch_size, bool) or not isinstance(batch_size, Integral)
            or not 1 <= batch_size <= 128):
        raise ValueError("Batch size must be an integer from 1 to 128.")
    seed = secrets.randbits(64)
    positions = (np.arange(count, dtype=np.int64) if size == count else
                 np.sort(np.random.default_rng(seed).choice(count, size=size, replace=False)))
    device = current_device() or resolve_device()
    if operation is not None:
        operation.report(f"Initializing {model_id} on {device}"[:200])
    model, resolved = _load_model(model_id, revision, device)
    if operation is not None:
        operation.checkpoint()
        operation.report("Scoring observations", 0, int(size), "observations")
    scores = np.empty(size, dtype=np.float64)
    for start in range(0, size, batch_size):
        if operation is not None:
            operation.checkpoint()
        stop = min(start + batch_size, size)
        rows = project.database.unit_rows_at_positions(positions[start:stop].tolist())
        pairs = [(query, row["text"]) for row in rows]
        values = np.asarray(model.predict(
            pairs, batch_size=batch_size, show_progress_bar=False,
            convert_to_numpy=True,
        ), dtype=np.float64)
        if values.shape == (len(pairs), 1):
            values = values[:, 0]
        if values.shape != (len(pairs),) or not np.isfinite(values).all():
            raise ValueError("Reranker must return one finite relevance score per pair.")
        scores[start:stop] = values
        if operation is not None:
            operation.report("Scoring observations", int(stop), int(size), "observations")
    activation = getattr(model, "activation_fn", None)
    provenance = {
        "seed": seed, "selection": "all" if size == count else "uniform_without_replacement",
        "revision": resolved, "requested_revision": revision, "device": device,
        **runtime_provenance(model),
        "score_policy": "model_default_activation",
        "activation": type(activation).__name__ if activation is not None else None,
        "text_policy": "atomic_text_only", "batch_size": int(batch_size),
    }
    if operation is not None:
        operation.report("Saving reranking result")
    with operation.commit() if operation is not None else nullcontext():
        rid = cache.store_rerank(snapshot, positions, scores, provenance=provenance)
    saved = cache.find_rerank(query, model_id, expected_result_id=rid)
    if saved is None:
        raise ValueError("Reranking was replaced or deleted after evaluation.")
    return saved
