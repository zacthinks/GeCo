# Semantic search and query–document reranking

## Choosing a search method

In Explore, enter a query and select Search or press Enter in the compact query editor. Use the expand icon to open a multiline editor with the same query and reranking setting. Enter inserts a newline in the expanded editor; select Search to submit, or close it to keep editing without searching. With **Use reranking model** unchecked, GeCo uses the selected geometry's frozen query transformation and cosine similarity. It reuses a valid saved vector when available, and computes it only when needed. Geometry changes can therefore change the cosine scores. Geometries without a query transformation cannot calculate cosine similarity to new text.

Checking **Use reranking model** opens a configuration dialog on Search/Enter, not an inference job. Select a curated or compatible custom Hugging Face model, optionally specify a revision, and choose the sample size (default: min(1000, corpus size)) or **Evaluate all observations**. Only Run starts inference; closing the dialog does not change the existing result. Each Run draws a new uniform random sample without replacement from the full ordered atomic corpus and evaluates every selected query–text pair. The current page, literal/metadata filters, geometry, previously visited observations and cosine results do not constrain the sample. Selecting all evaluates the entire atomic corpus.

Reranking is a navigation aid, not a coding judgment or calibrated probability. Models use their native default scoring/activation policies; higher means more relevant within the same model. Scores may be negative, zero, or outside [0,1], and must not be compared numerically across different models. The color scale uses native values (blue to yellow); unscored eligible observations are black, not low-scoring. Ordinary filters/navigation still apply to unscored observations. The relevance range applies only to scored observations; Most/Least relevant consider only finite scores among eligible observations on the current page and honor New points only. A geometry/view change does not reevaluate a rerank. Clear colors removes the active display without deleting saved results.

## Models and context

GeCo runs Sentence Transformers CrossEncoder locally on the launch-selected device. Initial use may download model files. Model cards, published configuration and approximate parameter counts describe model capacity, not performance recommendations or guarantees of language accuracy. Use the Hub ID (owner/model) for custom models; choose models with an existing trained scalar relevance head supported by the installed library, with safetensors weights and no remote code. An arbitrary embedding or language model is not a trained reranker. Older/incompatible Qwen3 revisions without the native LogitScore module are rejected. GeCo resolves the immutable revision before loading; a cached pinned revision can be loaded without resolving a mutable branch over the network. Model execution is not an external inference API.

| Curated reranker (model card) | Approx. parameters | GeCo context ceiling, tokens | Published language coverage |
| --- | ---: | ---: | --- |
| [MS MARCO MiniLM L6](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) | 22.7M | 512 | English |
| [mMARCO multilingual MiniLM L12](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) | ~118M | 512 | 15 languages |
| [GTE ModernBERT base](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base) | 149M | 8192 | English |
| [BGE reranker v2 M3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | 568M | 8192 | Multilingual |
| [Qwen3 Reranker 0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | 600M | 32768 | 100+ languages |

Context includes the query, document and special tokens or chat formatting. Longer pairs may lose document content through truncation; GeCo does not chunk or aggregate multiple segments automatically. Effective limits may be smaller with another revision; GeCo never raises the loaded limit. Qwen3's published limit is 32768 tokens even though its model configuration allows 40960; GeCo caps it at 32768. Sentence Transformers >=5.6.0 is required for the [upstream chat-suffix restoration fix](https://github.com/huggingface/sentence-transformers/pull/3787). The native Qwen3 relevance head uses the yes/no logit difference, not an improvised classifier. Actual execution depends on hardware, input length, sample size and model; CPU long-context inference and model loading may be slow or memory intensive. On memory failure reduce the workload or use a smaller suitable model; GeCo does not silently switch devices.

The embedding presets in Manage Representations are separate from rerankers. Their configured input limits are taken from the published Sentence Transformers configuration (or the provider model card where the config is not accessible), not the larger backbone context or training sequence length. Model size is approximate; language/dimension descriptions come from the model cards. In particular, the default all-MiniLM-L12-v2 has a configured limit of 128 despite its card's 256-token prose.

| Embedding model | Approx. parameters | Configured tokens | Dimensions | Language |
| --- | ---: | ---: | ---: | --- |
| [all-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2) | 33.4M | [128](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2/blob/main/sentence_bert_config.json) | 384 | English |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | 22.7M | [256](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/main/sentence_bert_config.json) | 384 | English |
| [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) | ~109M | [384](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/blob/main/sentence_bert_config.json) | 768 | English |
| [all-distilroberta-v1](https://huggingface.co/sentence-transformers/all-distilroberta-v1) | 82.1M | [512](https://huggingface.co/sentence-transformers/all-distilroberta-v1/blob/main/sentence_bert_config.json) | 768 | English |
| [multi-qa-mpnet-base-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-mpnet-base-cos-v1) | ~109M | 512 | 768 | English |
| [multi-qa-distilbert-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-distilbert-cos-v1) | 66.4M | 512 | 768 | English |
| [multi-qa-MiniLM-L6-cos-v1](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1) | 22.7M | [512](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1/blob/main/sentence_bert_config.json) | 384 | English |
| [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | ~118M | [128](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/blob/main/sentence_bert_config.json) | 384 | 50 languages |
| [paraphrase-multilingual-mpnet-base-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2) | ~278M | [128](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2/blob/main/sentence_bert_config.json) | 768 | 50 languages |

## Progress, saved results and persistence

Reranking runs synchronously in the GeCo request with the shared Working overlay. Model initialization is indeterminate; scoring reports completed observations from actual batches. Abort is cooperative: it cannot forcibly interrupt a native model load, download or ongoing batch. An accepted stop before the final transaction discards partial scores and retains the previous result. Once the final commit wins arbitration, Abort is unavailable and publication finishes atomically. Errors before or during the transaction preserve the previous valid result; no partial result is published. The shared browser heartbeat has the limitations described in [architecture](architecture.md#optional-working-overlay-operation-context).

Load shows a unified catalog of cosine queries and saved query/model reranking results, newest creation first. Filter by literal query text (case-insensitive) and method, or sort oldest first or alphabetically. The table has separate query, method, creation date (UTC) and action columns. Long queries are collapsed to approximately three lines; select Show full query to expand them. Reranking rows show the model name (hover for its full ID) and evaluated/total observations beneath the query. The cosine creation date is the saved query's creation, not the last calculation for a geometry. Changing filters or sorting does not load a result. Reranking Load uses saved scores only; it never downloads weights or reruns inference. Explicit reranking Run replaces the latest saved result for the trimmed query and model ID, regardless of revision/sample size. Other model results and cosine searches coexist. UI Delete is scoped to the selected method: all cosine geometry results for a cosine query, or a single reranking query/model result. The existing programmatic query-level deletion removes all associated results. Active search is not automatically restored on reopening a project; saved results can be loaded again.

The typed schema stores exact evaluated positions and compressed native float64 scores, ordered atomic identity/source revision, query, model ID, resolved and requested revision, selection rule and seed, device, libraries, context, effective prompt, tokenizer chat template, processing settings, score activation and batch size. Source identity and result generation are checked at final publication; an unrelated concurrent rerank mutation may conservatively invalidate a pending result. The final transaction replaces the prior result atomically. Cosine registration generations prevent an old calculation from reviving a deleted/re-registered cosine search when the same query has reranking results. Browser stores carry only selection identity, token, coverage/status and bounds; server-side vectors are bounded, and text is fetched in indexed batches. Local and linked projects use stored atomic text, not provider mutation or new embeddings.

**Migration:** Opening a schema-22 project upgrades it to schema 23. Existing cosine IDs, scores and saved ranges are retained. Back up the workspace first; use a disposable copy for initial testing because old GeCo versions cannot open schema 23. No TeAL artifact changes are required.

## Development validation

Routine PR tests and browser acceptance use deterministic small corpora and injected pair scorers. They do not download the curated weights. The **Reranker model smoke** Actions workflow is manually dispatched for targeted real-model/dependency validation; it includes actual CPU inference, full-context Qwen3 token-suffix checks, bounded truncated inference, and a clean minimum Sentence Transformers 5.6.0 / Transformers 4.x / TeAL environment. To run locally in a compatible environment:

```sh
uv run pytest -q -s benchmarks/test_reranker_models.py
uv run pytest -q -s benchmarks/test_reranker_models.py -k qwen_long
```

These are compatibility smoke tests, not model-quality benchmarks or proof of full-context inference performance. No model weights are downloaded by ordinary pytest discovery.


For an uncached cosine query, the working overlay reports geometry loading, query
transformation, similarity scoring and cache publication. Abort is cooperative:
an in-flight provider transformation or matrix operation must return before it
can stop. Accepted pre-publication cancellation leaves existing saved scores and
reranking results untouched; the saved query itself remains registered for retry.
The query ID and cosine registration generation are checked at publication, so a
scoped delete followed by re-registration cannot revive obsolete scores. Once
cache publication begins, Abort is disabled. Loading a valid cached result does
not recompute its scores.
