"""Opt-in real model smoke: pinned revision, native scalar scores, CPU timing."""
from __future__ import annotations

import time
import resource
from importlib.metadata import version

import numpy as np
import pytest

from geometric_coder.reranking import RERANK_MODELS, _load_model, runtime_provenance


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
    metadata = runtime_provenance(model)
    assert model.max_length <= next(entry[2] for entry in RERANK_MODELS if entry[0] == model_id)
    print(f"{model_id} runtime={metadata} peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)
    print(f"{model_id} revision={revision} max_length={model.max_length} "
          f"scores={scores.tolist()} init_seconds={initialized-started:.2f} "
          f"inference_seconds={time.monotonic()-initialized:.2f}", flush=True)


def test_qwen_long_input_suffix_and_inference():
    model_id = "Qwen/Qwen3-Reranker-0.6B"
    model, revision = _load_model(model_id, "e61197ed45024b0ed8a2d74b80b4d909f1255473", "cpu")
    query = "What is the capital of France?"
    prompt = model.prompts.get(model.default_prompt_name)
    assert "LogitScore" in runtime_provenance(model)["scoring_modules"]
    assert model.max_length == 32768
    short = model.preprocess([(query, "Paris is the capital of France.")], prompt=prompt)
    # Exact scoring suffix of the pinned tokenizer/template, independently
    # observed on the short pair. Jinja removes the final template newline.
    suffix = [151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
    assert model.tokenizer.decode(suffix, skip_special_tokens=False) == (
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert short["input_ids"][0, -len(suffix):].tolist() == suffix
    long_doc = "Paris is the capital of France. " + " irrelevant" * 40000
    full = model.preprocess([(query, long_doc)], prompt=prompt)
    assert full["input_ids"].shape[-1] == 32768
    assert full["input_ids"][0, -len(suffix):].tolist() == suffix
    assert full["attention_mask"][0, -1].item() == 1
    # Exercise actual inference with forced truncation at a manageable CPU
    # context, using exactly the production preprocessing and scoring path.
    model.max_length = 1024
    pairs = [(query, long_doc), (query, "A spoon is a utensil. " + " irrelevant" * 40000)]
    features = model.preprocess(pairs, prompt=prompt)
    assert features["input_ids"].shape[-1] == 1024
    assert all(row[-len(suffix):].tolist() == suffix for row in features["input_ids"])
    started = time.monotonic()
    scores = np.asarray(model.predict(pairs, batch_size=1, show_progress_bar=False))
    assert scores.shape in ((2,), (2, 1))
    assert np.isfinite(scores).all()
    print(f"Qwen long input revision={revision} ST={version('sentence-transformers')} "
          f"transformers={version('transformers')} suffix={suffix} "
          f"scores={scores.tolist()} seconds={time.monotonic()-started:.2f} "
          f"peak_rss_kib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}", flush=True)
