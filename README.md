# 🦎 Geometric Coder (GeCo)

**Explore your corpus. Develop your codes. Apply and review them at scale.**

GeCo (pronounced *gecko*) is an open-source, local workspace for exploratory text analysis and qualitative coding. It brings together close reading and researcher-defined codes with computational tools for navigating a corpus, learning from human judgments, and reviewing coding proposals efficiently.

A central idea is **geometry**: a computational representation of relationships among observations. One geometry may bring together texts that use similar words; another may connect texts that express similar ideas. GeCo lets researchers explore these different perspectives while remaining connected to the original text and its context.

GeCo's main workflow has three interconnected stages: **Explore, Develop, and Apply & Review**. The stages are not a one-way pipeline: researchers can move among them as their codes evolve.

## The GeCo workflow

### 1. Explore — discover patterns, follow connections, and start coding

Explore your corpus through interactive maps of different **geometries**—for example, representations based on word use or semantic meaning. Move among nearby, distant, or randomly selected observations; filter by metadata; and save useful combinations of filters. Select any observation to read its text in context, examine surrounding passages, and start coding.

Search in different ways depending on the question. **Literal search** finds words or phrases in the original text (including regular-expression searches). **Semantic search** finds observations similar in meaning to a query, using the selected geometry. Because similarity depends on the geometry, switching geometries can facilitate the retrieval of different documents. Enable **Use reranking model** to instead score query–observation pairs directly with a local model. Reranking uses a fresh random sample or the full corpus, independently of the selected geometry, and saves native relevance scores without assigning codes. See [Semantic search and reranking](docs/semantic-search.md) for sampling, model context, progress, cancellation, and saved-result behavior.

In TeAL-linked projects, **Manage Representations** lets you create and compare numerical representations of your corpus. A representation can be a **geometry** for exploring relationships among texts, a **view** for visualizing a geometry in one or two dimensions, or both.

From **Original text**, GeCo can also request a new numerical geometry from TeAL: a spaCy-token document-term matrix (including reuse of compatible stored tokens) or Sentence Transformer embeddings. Model selection, token filters, and frozen replay remain TeAL-backed; geometries created this way can support semantic search with the same frozen text transformation.

For TeAL-linked numerical geometries, **Add metadata features** in Manage Representations builds an additional representation from explicitly selected source metadata. Choose, for example, publication-year bins (including decades anchored at a chosen year), one-hot source categories, or z-scored numerical fields. TeAL 0.12.0 or newer fits and freezes the FeatureMatrix encodings; GeCo registers the lazy result for numerical exploration, views, and classification. The selected TeAL source must actually expose the fields. Because an arbitrary new text lacks matching metadata, these augmented geometries do **not** support cosine semantic queries or new-text transformation. Previously computed reranking results can still be displayed on these geometries.

When adding a representation or view, GeCo proposes an editable, lowercase, underscore-separated name from the source and method, such as `tfidf_umap_2d` or `original_text_spacy_dtm`. The name includes output dimensions when known and a numeric suffix if a name is already taken. You can replace the suggestion with your own name. Reusing saved spaCy tokens produced alongside sentence artifacts requires TeAL v0.11.3 or newer.

GeCo also supports **topic-model exploration**. Inspect topic memberships, color observations by their dominant topic or their association with a particular topic, and give topics meaningful labels as you interpret them. In projects integrated with **Text Analysis Lab (TeAL)**, you can also fit topic models from existing representations—including latent Dirichlet allocation (LDA) and a broad range of clustering-based approaches—and explore their results in GeCo.

As you discover patterns and exceptions, develop candidate codes, assign judgments to individual observations or contiguous spans, and write memos linked to the original evidence. Explore is a place to make interpretive discoveries, not just to browse a visualization.

### 2. Develop — teach models what your codes mean

The optional **Auto Next** dropdown beneath the judgment buttons defaults to Off. For Codes choose an existing recommendation strategy (Greatest disagreement is available only with Selected committee); for Scales choose Next pair. A successful saved judgment advances after any existing automatic training finishes. Changing the dropdown itself does not navigate or fit models. Manual navigation remains available.

Code and Scale definitions in Develop display Markdown, including headings, lists, emphasis and links, without executing raw HTML. In the Constructs Center, the Judgments list can show current human Present (default), Absent or Unsure observations; the Geometric view retains its positive-observation emphasis.

Develop your codes by combining human coding decisions with **active learning**. For each code, GeCo can train classifiers in different geometries—for example, a lexical representation based on word use and a semantic representation based on meaning. These are computational ways of recognizing the code, learned from examples you have judged yourself.

Instead of labeling cases at random, you can ask GeCo to find informative observations: ones a classifier considers likely to match a code, ones it is uncertain about, or ones on which multiple classifiers disagree. Review those observations, refine your coding decisions, and train again. You can compare classifiers across geometries or combine them in a committee.

The goal is not for the computer to define your code. **You define and refine the code; GeCo helps you develop computational representations that can recognize it across the corpus.**

Classifiers include logistic regression, linear and **RBF-kernel support vector machines**, **random forests**, and several other families. Random forests offer configurable tree count, depth, leaf size and feature sampling, with optional bounded cross-validation on labeled examples. The nonlinear RBF model can represent curved decision boundaries; optional cross-validation searches regularization and kernel width jointly. GeCo keeps each model's native decision scores distinct from its **estimated probabilities**. In Develop's prediction geometry, you can switch between estimated probabilities (the default) and native decision scores for models that expose them. Probabilities make recommendation, committee and Apply scoring easier to compare on a 0–1 scale, but they are estimates: calibration quality is not guaranteed, especially with few or selectively labeled examples.

For supported regularized logistic and linear-SVM classifiers, **Feature scaling** is optional: **Off** preserves the original geometry features; **Fixed** scales each feature by its fitted training-column RMS; **Tune** uses cross-validation to select the scaling exponent alongside the classifier's existing parameters. The scaler belongs to the fitted classifier, not to the stored geometry, and fits only on the training portion of each validation fold.

**Committees** combine classifiers built on different geometries without concatenating their feature matrices. Six fixed aggregations combine member probabilities directly; logistic and decision tree stacking learn an aggregation from **out-of-fold (OOF)** member probabilities. Temporary member models predict held-out examples, and retained full-data member models supply the inputs for corpus-wide scoring. OOF training requires at least two jointly represented Present and two Absent examples. The shallow decision tree stacker supports optional bounded hyperparameter tuning. Committees require probability-producing members; native decision margins are not probabilities. **Train committee** refreshes untrained or stale selected members, reuses current members during ordinary training, and then fits a learned aggregation if necessary. Fixed committees need no separate aggregator fit. Deliberate hyperparameter tuning in Develop can also retune current members. In Python, `train_classifier_committee(tune=True)` retains aggregation-only tuning; pass `tune_members=True` to explicitly tune member classifiers. Older in-sample learned fits need retraining. OOF stacking reduces in-sample overfit but does not replace independent evaluation.

### Continuous Scales — develop rankings from pairwise judgments

GeCo also supports **continuous Scale Constructs** alongside binary Codes. In **Develop**, define a Scale, choose an analytic geometry, and compare two observations: **A higher**, **parity**, **B higher**, or **Unsure**. The judgments remain researcher evidence rather than direct numeric scores. You can explicitly bootstrap directional comparisons from an existing Code if you accept the Present > Absent ordering assumption.

A fitted **linear Davidson scaler** learns reference-centered, signed positions in the selected geometry. GeCo displays these predicted positions, exposes model-conditional uncertainty where available, and can recommend another pair through bounded random sampling or Bayesian expected information gain. Comparisons, fitted state, freshness, and prediction inspection remain reviewable; selecting **Next pair** does not itself create a judgment.

**Scale positions are not calibrated probabilities, Code Present/Absent predictions, or objective measurements of a construct.** Their interpretation depends on the human comparisons, selected numerical representation, and modeling assumptions. Scale predictions can also be explored as numeric variables in **Analyses**, while **Apply & Review remains Code-only**.

Context readers support keyboard-accessible passage navigation: double-click the body of a surrounding observation (or focus it and press Enter/Space) to make it the focal observation and preserve ordinary navigation history. Selecting context units for a temporary span remains a separate checkbox action. GeCo keeps the selection a contiguous, focal-anchored interval of consecutive source rows within the same immediate parent; it does not automatically create a saved span until the researcher codes it.

### 3. Apply & Review — code broadly, review efficiently

Once a code-specific classifier or committee is useful, use it to generate coding proposals for observations you have not yet reviewed. The source selector lists every active predictor for the selected Code and identifies its readiness. Apply never trains a predictor: a usable stale retained probability fit can generate a draft with its original fit provenance; unavailable predictors must be trained or made probability-compatible in Develop. GeCo's **Apply & Review** workspace puts those proposals in a review table, where you can inspect suggested labels and probabilities, filter the results, accept or revise individual decisions, and take bulk actions when appropriate.

The proposal table loads only a page at a time, with sorting and filters applied across the draft. You can apply bulk decisions to selected proposals **on the current page**, the entire current page, or the entire draft. Committing all reviewed proposals still covers the complete draft, not just the page being viewed.

You retain control over what becomes a coding decision. You can change a proposal to **Present**, **Absent**, or **Unsure**, or deliberately leave it unreviewed. Machine predictions are kept separate from human assignments until you commit reviewed decisions; existing annotations are not silently overwritten.

### Move back and forth

This is an **iterative workflow**, not a sequence you complete only once. Reviewing a broad set of proposals may reveal a surprising case or a weakness in a code's definition. You can return to Explore to read it in context, revise the code and its examples, go back to Develop to improve the classifiers, and then apply and review again.

Dedicated **Codes**, **Analyses**, and **Memos** workspaces help you manage definitions, explore patterns, and document interpretations. In **Analyses**, choose a chart first, then assign Codes, fitted Scale positions, and categorical, numerical, or date metadata to its roles. Explore scatterplots, histograms, grouped mean/median bars, categorical comparisons, and correlation or grouped-value heatmaps. You can bin numbers or group dates by day, week, month, quarter, or year without changing imported metadata. Save, duplicate, edit, or reopen a chart to refresh it against current evidence; numerical plots disclose missing coverage and model provenance, with deterministic sampling and approximate statistics identified where used. Analyses never trains models or commits judgments. Apply & Review continues to operate on Codes, not numerical Scale ratings.

## GeCo, TeAL, and GeCo Desktop

GeCo can be used independently or integrated with [Text Analysis Lab (TeAL)](https://github.com/zacthinks/text-analysis-lab). TeAL supports corpus preparation, computational representations, and downstream analysis; GeCo adds interactive exploration, qualitative coding, and classifier development within that broader research workflow. A fitted classifier or committee—including members trained on different geometries—can be exported as a frozen predictor for reproducible execution in TeAL. Confirmation, probability-sampled human audits, and statistical error correction remain downstream responsibilities, not GeCo inference features.

We are also developing [🦎 GeCo Desktop](https://github.com/zacthinks/geco-desktop), a desktop application designed to let researchers create and use GeCo projects **without writing Python or managing Python environments**. GeCo Desktop is still under active development and is not yet a finished, distributable application.

For developers and integration authors, see the [technical architecture overview](docs/architecture.md), which describes GeCo's project model and integration boundaries.

## Getting started

GeCo currently supports **text projects** and requires **Python 3.11 or newer** when used directly. It runs a local browser-based interface; the initial project is created from Python. The Python-free setup described above is the goal of GeCo Desktop, not a prerequisite for using GeCo today.

### 1. Install

Install GeCo with all its functionality, including sentence-transformer support:

```bash
uv pip install geometric-coder
```

To install the latest unreleased source version instead, use `uv pip install "git+https://github.com/zacthinks/GeCo.git"`. No extras are needed. Pretrained model weights are not downloaded during installation; the chosen embedding model is downloaded on demand when first used.

### 2. Create a project

Suppose you have a CSV file, `responses.csv`, with an `id` column, a `text` column, and optionally other columns (which GeCo can retain as metadata). Save the following as `create_project.py`:

```python
import pandas as pd

from geometric_coder import GeometricCoder
from geometric_coder.recipes import raw_tfidf

responses = pd.read_csv("responses.csv")

project = GeometricCoder.create(
    project_dir="responses.geco",
    data=responses,
    keys=["id"],
    text="text",
    geometries={"lexical": raw_tfidf()},
)
```

Run it once:

```bash
python create_project.py
```

This creates a persistent `responses.geco/` project directory, including its initial representation and 2D view. The `id` values must uniquely identify the imported rows. For longer documents, you can supply multiple hierarchical keys instead.

### 3. Open GeCo

```bash
geco launch responses.geco
```

Open the local URL shown in the terminal. You can also launch directly from a Python or Jupyter session with `server = project.launch()` and close it later with `server.close()`.

By default, GeCo asks the operating system to choose an available local port, so you can launch multiple independent sessions without managing port numbers. The URL printed in the terminal (or shown in Jupyter) uses the port actually bound. Specify `geco launch responses.geco --port 8050` or `project.launch(port=8050)` to require that exact port; an occupied requested port reports an error instead of switching silently. `port=None` (the default) and `port=0` both request automatic selection. The same rules apply to Focus Coding.

#### Choose a CPU or GPU session

GeCo selects an execution device **once per launch**. The default (`device=None` or `auto`) prefers a usable NVIDIA CUDA GPU, then Apple Silicon MPS, and otherwise CPU. Set `cpu` to use CPU for supported model operations; explicitly requesting `cuda`, `cuda:N`, or `mps` requires that backend to be available and fails clearly if it is not. Hardware support is checked at launch, but not every operation is GPU-accelerated: CPU-only stages continue on CPU.

```bash
geco launch responses.geco                     # automatic selection
geco launch responses.geco --device cpu        # explicit CPU
geco launch responses.geco --device mps        # Apple Silicon with working MPS
geco launch responses.geco --device cuda:0     # first CUDA GPU
```

From Python or Jupyter, use `server = project.launch(device="auto")` (or `"cpu"`, `"mps"`, `"cuda"`, `"cuda:0"`). The Settings dialog displays the resolved session backend as a read-only CPU/GPU status; switching devices requires closing and relaunching the server. Launch device selection does **not** persist a preference, change saved TeAL operator freezes, or override existing device-locked model requirements. Incompatible saved geometries report a failure when used; unrelated compatible geometries remain available.

For standard TeAL-linked workspaces, GeCo prepares UMAP's common 2D cosine numerical kernels during startup, before opening the browser interface. This moves the first-use compilation delay from **Create View** to application startup; the first launch may therefore take longer. Compatible semantic-search runtimes are also prepared when relevant. Preparation uses disposable synthetic inputs, not project data, and doesn't create saved artifacts. Launch preparation is enabled by default; to skip it, use `geco launch responses.geco --no-warmup`, or `project.launch(warmup=False)` from Python. In TeAL's linked-workspace CLI, use `teal geco <project> [workspace] --no-warmup` (with a compatible TeAL version). Other UMAP metrics or input formats may still incur first-use compilation.


### 4. Try another perspective

GeCo is designed for comparing representations, not committing to a single one. To create a new project with both lexical and semantic geometries, use:

```python
from geometric_coder.recipes import raw_tfidf, semantic_fast

geometries = {
    "lexical": raw_tfidf(),
    "semantic": semantic_fast(),
}
```

Pass this mapping as `geometries=geometries` when creating the project. The semantic model's weights are downloaded on first use. A project's initially computed geometries are stored for subsequent sessions.

## A few core concepts

| Concept | Meaning in GeCo |
| --- | --- |
| **Observation** | A codable unit of text: an imported row, a contiguous span, or a researcher-authored teaching example. |
| **Representation** | A numerical representation of text; it may be used as a geometry, a view, or both. |
| **Geometry** | A representation used to examine relationships among observations, including distances and neighborhoods. |
| **View** | A one- or two-dimensional representation of a geometry used for visualization, usually a lower-dimensional projection. |
| **Topic model** | An exploratory representation of recurring themes or groupings in a corpus, with memberships that can be inspected alongside the original text. |
| **Construct** | A researcher-defined target: a binary Code or a continuous Scale. |
| **Code** | A researcher-defined concept with an evolving description and explicit Present, Absent, or Unsure assignments. |
| **Scale** | A construct learned from ordered human comparisons; its fitted model assigns signed, reference-centered positions rather than direct human scores. |
| **Classifier** | A code-specific model trained from human judgments in a chosen geometry; it supports active learning and generates proposals for review. |
| **Memo** | A versioned interpretive note that can link back to supporting observations. |

## Research scope and project status

GeCo is an **exploratory** environment. Its maps, classifiers, and proposals support reading, code development, interpretation, and hypothesis generation. They are **not**, on their own, population estimates or a substitute for an inferential research design. Projects that require confirmatory inference should use an appropriate downstream analysis workflow.

**Current status:** GeCo is under active pre-1.0 development (source version 0.14.1, release candidate; latest published GitHub Release v0.14.0). Interfaces, APIs, and project schemas may change; compatibility with older project directories is not guaranteed. The current interface supports text, not image coding.

## Development

To contribute or run the tests from a checkout:

```bash
git clone https://github.com/zacthinks/GeCo.git
cd GeCo
uv sync --dev
uv run pytest
uv run ruff check .
```

## License

GeCo is released under the [MIT License](LICENSE).
