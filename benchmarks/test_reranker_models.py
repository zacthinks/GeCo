"""Opt-in real model smoke: pinned revision, native scalar scores, CPU timing."""
from __future__ import annotations

import time

import numpy as np
import pytest

from geometric_coder.reranking import RERANK_MODELS, _load_model


@pytest.mark.parametrize("model_id", [entry[0] for entry in RERANK_MODELS])
def test_actual_reranker_cpu(model_id):
    started = time.monotonic()
    model, revision = _load_model(model_id, None, "cpu")
    initialized = time.monotonic()
    scores = np.asarray(model.predict(
        [("What is the capital of France?", "Paris is the capital of France."),
         ("What is the capital of France?", "A spoon is a kitchen utensil.")],
        batch_size=2, show_progress_bar=False, convert_to_numpy=True,
    ), dtype=float)
    assert scores.shape in ((2,), (2, 1))
    scores = scores.reshape(-1)
    assert np.isfinite(scores).all()
    assert scores[0] > scores[1]
    print(f"{model_id} revision={revision} max_length={model.max_length} "
          f"scores={scores.tolist()} init_seconds={initialized-started:.2f} "
          f"inference_seconds={time.monotonic()-initialized:.2f}", flush=True)
