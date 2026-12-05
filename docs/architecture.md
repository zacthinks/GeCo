# GeCo architecture

This technical companion to the [README](../README.md) is for contributors and developers integrating with GeCo. GeCo is primarily a **researcher-facing interface** for exploring text, developing codes, and reviewing coding proposals. Researchers should not need to understand the internals to use it.

This describes GeCo 0.16.0 (release preparation) and project schema 22. Internal implementation modules are not a stable plugin SDK.

## Project model and persistence

`GeometricCoder` is the main Python project object. GeCo's local Dash interface uses the same persistent project state. SQLite stores structured research records; numerical arrays and fitted models are stored in registered project-local sidecar artifacts. Projects can have local fitted representations or use external numerical providers, particularly [Text Analysis Lab (TeAL)](https://github.com/zacthinks/text-analysis-lab).

Opening a project verifies its schema version. Supported forward migrations run on open, including schema 13→14, 14→15, 15→16, 16→17, 17→18, 18→19, 19→20, and 20→21; unsupported versions fail explicitly rather than being silently interpreted.

## Observations, keys, and coding

Imported rows are **atomic observations** with source keys and canonical corpus order. GeCo also supports contiguous **spans** and researcher-authored **teaching examples**. The internal `unit_id` identifies atomic rows, while `observation_id` identifies both atomic and derived observations. Integrations should preserve original source keys for alignment.

Human judgments distinguish Present, Absent, Unsure, and **unreviewed** (no judgment). Coding changes are recorded as events. Model predictions and proposed assignments stay separate from human judgments until a researcher explicitly commits decisions.

## Geometries and Views

GeCo maintains a unified registry of **numerical representations of text**. A representation can serve as a **geometry**, a **view**, or both. A **geometry** is used to examine relationships among observations, including distances, neighborhoods, and patterns. A **view** is a lower-dimensional representation of a geometry, typically in one or two dimensions, used for visualization.

In TeAL-linked workspaces, the **Original text** representation workflow can request spaCy token document-term matrices (with optional reuse of compatible frozen token artifacts) or Sentence Transformer embeddings. GeCo owns the user-facing recipe, while TeAL owns persistent analytical artifacts, model state, provenance rules, and frozen new-text replay. TeAL may opt into narrowly verified looser lineage reconstruction for sibling spaCy sentences and tokens; historical provenance is never rewritten. Cosine is the default metric offered by the GeCo UMAP wizard, not a change to TeAL's standalone UMAP defaults.

Geometries provide numerical features for distance-based navigation, classifiers, and supported searches. A two-dimensional geometry can directly serve as its own view; a visualization-only view can be enabled as a geometry without refitting the underlying numerical artifact. These roles are independent of new-text capability: transforming new queries or derived observations still requires a compatible frozen, replayable pipeline.

New-text capability is **geometry-specific**, not a project-wide all-or-nothing flag. A workspace may create a span or teaching example when at least one registered geometry supports transforming new text. Its vector artifacts are stored only for compatible geometries; unsupported geometries retain their existing atomic representations. Each classifier uses its own geometry's atomic observations plus only those derived observations for which that geometry has a vector. Evidence snapshots, prediction coverage, training, and freshness must obey the same eligibility set. A learned committee can use only the observations jointly represented by all member classifiers; an unavailable derived score is not synthesized. Derived observations remain visible as coding objects even if they cannot be plotted in a particular view.

In TeAL-linked workspaces, Manage Representations supports transformations such as TF-IDF, normalization, SVD, and UMAP. TeAL owns immutable numerical artifacts and their transformation lineage; GeCo manages local names, registrations, and use as geometries and views. Removing a GeCo registration does not delete the underlying TeAL artifact.

The **Add metadata features** operation (GeCo 0.13.0; requires TeAL 0.12.0+) selects one registered TeAL numerical source and explicit metadata fields from that source's full query scope. GeCo maps raw, z-score, min-max, one-hot, fixed-width/anchored, quantile, equal-width, or explicit-boundary choices to TeAL's frozen FeatureMatrix recipe. TeAL owns scalar fitting, categorical vocabularies, feature ordering, sparse/lazy numerical assembly, and artifact persistence. GeCo registers the result with its original representation as parent, without materializing the full expanded matrix merely to validate registration. The source's metadata must be available through TeAL; GeCo-local copies are not sufficient. Metadata-augmented geometries are analytic and can feed views or classifiers but are not query/new-text replayable, since new text has no matching metadata. Existing spans and teaching examples do not block new geometry creation: they remain research observations regardless of whether a newly registered geometry can represent them. Replayable geometries can materialize missing derived vectors lazily through the existing per-geometry machinery; non-replayable geometries retain atomic-only coverage.

The Add Representation wizard suggests a lowercase SQL-safe name based on the source representation and method, appending the target dimensionality when known and a numeric suffix for collisions. Suggested names update with wizard settings until the researcher edits the name manually; this is a UI convenience, not a new identity or provenance contract. GeCo's current sibling spaCy token discovery and frozen text replay use TeAL's v0.11.3+ linked-workspace APIs.

The project-level accessors `geometry_matrix(...)` and `view_coordinates(...)` remain compatibility boundaries. One-dimensional jitter changes displayed coordinates only, not analytic distances.

## Explore, Develop, and Apply & Review

**Explore** manages navigation, text and context reading, sessions, filters, search state, and linked memos. A document counts as visited when it becomes focal, not merely because it appeared on a map. Submitted semantic-search queries are saved project-wide, with similarity results cached per query and eligible geometry. Switching views reuses valid cached results; switching geometries computes scores only when needed. Saved cosine queries can be loaded or deleted, and the Python API retains explicit multi-geometry searches. Query–document reranking is a second method in the same catalog, independent of geometry. See [semantic search](semantic-search.md) for its scientific and storage contract.

**Develop** connects researcher-defined codes to their own classifiers and committees. Training maintains current fitted model state and prediction caches while preserving the separation between human judgments and machine suggestions.

Classifiers include linear and RBF-kernel SVMs. A fitted classifier stores its predicted labels, estimated positive-class probabilities when available, and its **native decision scores** independently. SVM probability estimation uses cross-validated sigmoid calibration when feasible; very small class counts use a monotone sigmoid fallback that is explicitly not a validated calibration estimate. An SVM with explicitly disabled probability estimation retains native margin scores only. Other families may expose native probabilities without separate calibration. The Develop prediction-geometry API and UI can select either probability estimates or native scores, rejecting unavailable score types rather than mixing incompatible scales.

Classifier-level **feature-column scaling** (GeCo 0.13.0) is an opt-in sklearn-compatible transformer applied during estimator fitting, independently of TeAL representation construction. For regularized logistic and linear-SVM families, Off retains existing behavior, Fixed uses γ=1, and Tune jointly searches the feature-scale exponent γ in {0, 0.5, 1} and existing model parameters. Each feature is divided by its training-derived column RMS raised to γ (zero and near-zero columns are left unchanged). Statistics fit on each CV training fold, including within temporary OOF committee-member fits; no source geometry is mutated. Fitted export converts the GeCo scaler into TeAL-compatible neutral state so the frozen operator does not depend on GeCo's scaler implementation.

Learned logistic and decision tree committees use stratified **out-of-fold (OOF) stacking** rather than fitting a meta-model to members' in-sample predictions. Up to five deterministic shared folds are used, with at least two jointly represented examples in each class required. A temporary copy of each member fits its selected configuration on that member's eligible labeled observations excluding every held-out ID; preprocessing and SVM calibration are fitted inside that temporary training portion. The stacker fits aligned held-out positive-class probabilities. Full-data retained member estimators provide ordinary predictions and frozen TeAL exports. Decision tree stacking defaults to depth 3, minimum leaf size 2, unweighted fitting, seed 0 and threshold 0.5; optional log-loss CV compares the anchor and up to nine depth/leaf candidates on the existing OOF matrix. Requested and selected configurations are stored separately. Member hyperparameters chosen using all development labels can still introduce model-selection dependence; OOF stacking is not nested validation or confirmatory evaluation.

Explicit learned committee fitting requires current probability-producing members. Cache-only extension does not refit. Valid retained stale procedures may still support recommendations, Apply and explicit stale export; disagreement acquisition and retained aggregate predictions record their actual member-fit identities separately. Invalid probability committees are excluded from Apply, while standalone margin classifiers retain their native semantics.

GeCo's optional training-time CV tunes classifier hyperparameters using shared stratified folds, then refits the selected configuration on all eligible evidence. Continuous tuning parameters use bounded, reproducible logarithmic candidate searches: logistic L1/L2, linear SVM and Complement Naive Bayes use one-dimensional searches; RBF SVM jointly explores regularization and gamma; logistic elastic net jointly explores regularization and L1 ratio. A model's current saved configuration is included as an anchor. Small genuinely discrete search spaces (decision-tree choices and k-nearest-neighbor settings) remain exhaustively evaluated. These bounded searches improve granularity over the former fixed powers-of-ten grids but cannot guarantee a global optimum. Calibration folds fit only within the training portion of any outer hyperparameter-validation fold. Scores from adaptively sampled human labels are exploratory model outputs and should not be interpreted as demonstrated population-level calibration.

**Apply & Review** stores machine-generated proposals in drafts. Only committed researcher decisions become human assignment events; predictions are never silently accepted.

Apply & Review now reads sorted, filtered proposal pages directly from SQLite (25, 50 or 100 rows per browser payload), with counts computed from the same predicate. Its page snapshot binds draft, filters, probability range, order, page size, refresh generation and displayed unit IDs; mutations verify those against the current database before proceeding. **Current page** operates only on the verified page, **selected** requires a selection on that page, and **all** still means the full active draft, not merely loaded rows. Individual edits, pending and deliberately unreviewed proposals, commit/undo, conflict provenance and optional post-commit training retain their previous semantics. Sort columns are constrained by an SQL whitelist and have a stable unit-ID tie-breaker.

Apply classifier/committee source status is not computed while Apply is hidden; switching to Apply refreshes the current source list. After a committed Apply batch changes training evidence, the Develop classifier/committee badges reconcile on returning to Develop: unaffected fits remain Current and affected retained fits become Stale until retrained. Provisional Apply decisions do not change training freshness. Memo Presentation likewise defers map and page work until its presentation URL is active, resolves the current public view catalog, and accesses local display coordinates by page rows where possible. The rendered memo map is not an Explore visit and does not record navigation.

## Constructs and continuous Scales (new in v0.14.0)

**Constructs** share project identity across binary **Codes** and continuous **Scales**. Code judgments remain Present/Absent/Unsure/unreviewed; Scale judgments are pairwise comparisons between two eligible observations: first higher, parity, second higher, or Unsure. GeCo stores comparison events and their provenance and does not convert an Unsure comparison into a scored ordering. Code-to-Scale bootstrap is explicit and assumes Present is higher than Absent; it does not change historical Code assignments.

Scale fitting uses a linear **Davidson** comparison model with optional reference-geometry feature normalization, reference-centered signed predicted positions, and a conditional Laplace posterior approximation. Position uncertainty reflects that fitted model and its prior/representation choices; it is not total measurement error, population inference, or a direct human numeric rating. Model fits and configuration are persisted separately from comparison evidence, with fit freshness and retained historical predictions explicitly tracked. Pair acquisition combines a finite, seeded candidate budget with random fallback or three-outcome Bayesian expected information gain when sufficiently trained; it does not materialize all possible observation pairs. The researcher must explicitly save judgments and deliberately train/update a Scale model.

Project schema **19** introduced typed Construct and Scale comparison records, **20** introduced persisted scaler fit state, **21** added bounded Scale recommendation rankings, and **22** adds requested aggregation hyperparameters and removes algorithm-specific SQL enumerations from committee and Apply records. Migration preserves existing IDs and relationships, checks foreign-key integrity, and is transactional. Existing older projects upgrade forward on open; back up workspaces and do not assume old GeCo versions can reopen schema-22 data.

The Develop comparison and prediction UI is described in [Scale Develop walkthrough](scale-develop-ui.md), with mathematical limits in [Davidson scaler](davidson-scaler.md) and [Scale acquisition](scale-active-learning.md). Scales are distinct from v0.13.0 classifier *feature-column normalization*; the latter rescales input features for a binary Code classifier and does not define a continuous Scale Construct.

### Context span interval and passage navigation (v0.14.1)

In the interactive context reader, checkbox selection is a **single focal-anchored interval** of consecutive canonical atomic rows sharing the focal unit's immediate parent. The UI must not silently skip rows from another group and offer a span that the storage contiguity validator would refuse. An unchanged focal row is always selected; a multirow selection is a transient candidate until a coding judgment persists it. Text/body double-click, or keyboard Enter/Space with focus on that passage, navigates through the normal Explore/Develop visit-history path; clicking span checkboxes does not navigate. Navigable passages expose their actual text as the accessible name and preserve visible keyboard focus. No project schema change accompanies this UI correction.

## Bounded reading and topic-provider efficiency

Context reading may request a **bounded nearest-neighbor window** without changing the unbounded default public context API. Interactive readers start with 200 nearby units, indicate truncation and can expand incrementally by 200, up to the configured 5,000-unit UI ceiling. A 300k-document-workload regression in small-group context retrieval was addressed with an adaptive SQL path; the large-ancestor bounded query remains available. Selection/visible-context interactions should not be described as unlimited browser rendering.

In TeAL-linked topic exploration, GeCo can optionally request memberships, dominant-topic assignments and descriptions in a single batched provider session through `read_artifacts`; third-party or older providers retain sequential `read_artifact` fallback. GeCo continues to enforce key alignment and result shape. Compact Develop classifier plot observations omit redundant text/metadata at the UI preparation stage without changing the default Python prediction-geometry response. The tiered 1k/50k/300k benchmark tools measure backend operations and should not be mistaken for click-to-visible browser timings.

## Codes, Analyses, and Memos

**Codes** and **Memos** are project-wide research objects rather than exclusive workflow stages. **Analyses** save named versioned chart recipes, never cached numeric research results. The chart-first editor assigns variables to chart-specific roles, with each Code source, fitted predictor identity, Scale position, and metadata interpretation explicitly selected. Schema-v1 saved plots retain their historical binary semantics; schema-v2 includes role-driven categorical plots plus numeric scatterplots, histograms, group mean/median bars, pairwise-complete correlation heatmaps, and grouped-value heatmaps. Numeric bins and day/week/month/quarter/year grouping are chart-scoped transformations, not changes to imported metadata. Open, preview, and save recompute against current project state without fitting models or writing research evidence.

Analyses resolve stable atomic IDs in bounded pages, including in TeAL-linked projects. Human Code Present/Absent/Unsure, unreviewed cases, model predictions, and fitted Scale positions remain distinct. Selected classifier/committee identities and Scale fit freshness are retained as source provenance; missing and ineligible observations are not silently scored or replaced with zero. Results carry total/observed/complete denominators and per-source missing-reason counts; pairwise correlations report their own complete-pair counts. Scatter previews use bounded deterministic point samples; histogram frequencies and means are exact, while sufficiently large group medians and quantile edges use disclosed deterministic approximations. Parent-level reduction supports explicit binary Code and numeric methods (mean, median, sum, minimum, maximum, count, population standard deviation, percentile, range, and proportion within optional inclusive/exclusive bounds), and inconsistent parent grouping metadata is rejected. See [continuous Analyses](analysis-continuous.md) and [chart roles](analysis-roles.md) for limits and interpretation. Saved recipes continue to use the persisted Analyses registry established in schema 18; newer schema 21 project migrations preserve older saved analyses. Analyses is exploratory, not a significance-testing or confirmatory inference environment.

**Apply & Review remains Code-only:** an exploratory analysis never becomes a human numerical Scale annotation or an implicit training/evidence mutation.

## Integration boundaries

GeCo can operate on its own or use externally backed numerical data. External providers align their results with the project's original source keys; GeCo owns codes, observations, assignments, sessions, and other mutable exploratory state. The UI does not need to interpret an external provider's private storage layout.

Existing integration entry points include project creation/opening, representation access, and selected exports such as `export_codes(...)`. For current signatures, consult the [source package](../src/geometric_coder/) and tests rather than accessing GeCo's SQLite tables or private sidecar files.

A fitted classifier or committee can be exported through `predictors()` / `export_predictor(ref)` as a frozen multi-source predictor, with ordered member estimators and source routing preserved. Stale exports require an explicit `allow_stale=True`. Neutral format v1 declares `aggregation_kind` as `single`, `arithmetic`, or `estimator`; fitted estimator aggregation consumes ordered member probabilities through `predict_proba` and `classes_`, independently of the training algorithm identifier. The bridge to TeAL's GeCoPredictor executes independently supplied, key-aligned geometry artifacts and supports persistence/reopening without retraining. A metadata-augmented member may be combined with lexical or embedding members without concatenating their geometries. Legacy single, fixed-rule and logistic exports remain readable in the new reader; older readers may reject new forms. Historical Apply predictions remain recorded. Frozen predictions can support separate confirmatory workflows in TeAL, but GeCo does not carry out audit sampling or generalized-difference estimation.

## Launch-scoped execution device and server lifecycle

The launch API resolves `device=None|"auto"|"cpu"|"cuda"|"cuda:N"|"mps"` once for a server, and makes the effective selection available to supported native geometries and cooperating external providers without mutating saved scientific representations. CPU-only workflows remain CPU-bound even in a GPU-preferred session. Explicit unavailable backends fail at launch; frozen device locks remain authoritative during model use. An incompatible saved geometry cannot disable a different, compatible geometry. Settings reports the effective backend read-only, with no persistent device preference or live toggle.

Omitted or `None` ports use an OS-allocated available local listener; explicitly selected positive ports must bind exactly or fail. The CLI, Python launcher and Focus Coding share these rules. Launch preparation of eligible UMAP and semantic-search kernels is optional via `warmup=False` or `--no-warmup`, uses disposable inputs, and does not change project artifacts.

## Future extensions

GeCo is intended to stay a focused **research interface** rather than accumulate every specialized analytical feature. A future plugin system could allow trusted, separately installed Python libraries to contribute actions, small configuration workflows, keyed derived results, or exports. For example, an interview-analysis library such as LIPE might supply protocol-specific analyses without requiring GeCo's core application to implement those algorithms.

The intended division of responsibility is GeCo for the research interface and mutable coding state, an appropriate analytic engine such as TeAL for immutable derived artifacts, and domain-specific extensions for specialist methods or outputs.

**A general plugin API does not exist yet.** Registration, compatibility, permissions, execution, and UI integration remain design work. Installed Python plugins would run trusted local code, not sandboxed scripts.


### Random forest classifiers

Random forest is an individual classifier family for signed or nonnegative sparse and dense geometries. It uses scikit-learn on CPU with one estimator worker, 100 trees, depth 8, minimum leaf size 1, square-root feature sampling, balanced class weights, seed 0 and threshold 0.5 by default. The creation dialog accepts an unlimited depth, a positive feature count, a feature fraction in (0, 1], sqrt, log2 or all features, and optional unweighted fitting. Feature-column normalization and native decision margins are not supported. Native probabilities are exploratory estimates, not evidence of population calibration.

Optional cross-validation retains the saved configuration as the first candidate and evaluates at most eight additional joint depth/leaf/feature settings, with tree count, seed, weight and threshold fixed. At five feasible folds this is at most 45 CV fits and one final fit; validation scores use held-out labeled rows rather than the corpus. Larger forests, unrestricted depth and all-feature splits can be expensive, particularly for wide sparse geometries. The ordinary classifier lifecycle, probability threshold, frozen export and compatible committee membership are unchanged.

## Optional working-overlay operation context

The standard Dash workspace retains its targeted, delayed working indicator. A callback
may opt into progress, cooperative cancellation, both, or neither. Ordinary callbacks
need no changes. Use the existing targeted output (or add the new output to the global
loading target list); the indicator remains driven by Dash until the callback returns.

For a user-initiated operation, a clientside callback calls
`await window.gecoWorking.start()` and stores the returned opaque ID with the captured
request parameters in an in-memory Store. If it returns null, return
`window.dash_clientside.no_update` for the request (duplicate start or registration
failure); the caller may report that no new operation was submitted. The read-only
`window.gecoWorking.busy` flag is available for guarded controls. Use an async
clientside callback. A lightweight server registration is an admission ticket, not
a queue: a pending ticket is valid for 60 seconds and must be consumed by the
callback. No overlay transition or pre-admission status poll releases an active
identity. The ticket expiry is enforced server-side, so expired requests cannot
execute late. A correlated result can call `window.gecoWorking.finish(id)`
to discard an unused ticket; this never detaches active computation. Otherwise
terminal polling clears the identity after the loader hides. A callback transport
failure before admission recovers when its unused ticket expires. A lost registration
response submits no callback and attempts to discard the ticket. Its server callback uses:

```python
from geometric_coder.ui.working import OperationCancelled, WorkingBusy

try:
    with app._geco_working.operation(
        operation_id, progress=True, cancellable=True, registered=True
    ) as operation:
        operation.report("Scoring", 0, number_of_batches, "batches")
        for index, batch in enumerate(batches):
            operation.checkpoint()
            score(batch)
            operation.report("Scoring", index + 1, number_of_batches, "batches")
        with operation.commit():
            publish_atomically()
except OperationCancelled:
    # Return canceled status and preserve the prior result.
    ...
except WorkingBusy as error:
    # Return a comprehensible busy/expired status; preserve prior results.
    ...
```

Report stage only if counts are unknown; never fabricate a percentage. Report counts
must be integral, bounded and monotonic within a stage, with a fixed total once known.
The optional `commit()` context arbitrates Abort against final publication, not database
rollback: consumers own atomic transactions, validation of captured inputs, and cleanup.
Wrap the entire final transaction, including its exit/commit, in this context.
Check cancellation between meaningful units and before publication. Native calls cannot
be interrupted. A commit that has begun cannot subsequently be canceled. A read-only
operation can omit commit; normal exit arbitrates against pending cancellation.

The launch-local controller admits one opted-in operation at a time; it does not serialize
legacy callbacks, separate launches or direct project APIs. The existing synchronous
request thread retains its device and database/provider connection policy. Poll and Abort
use separate lightweight HTTP requests and the opaque operation ID. Browser departure
requests Abort where supported; a 60-second heartbeat lease also protects against
disconnection at the next cooperative checkpoint. Background-tab timer throttling,
system sleep or a transient outage can also exceed the lease; a late heartbeat
cannot reverse an accepted stop. A departure beacon before admission is best effort;
ticket expiry is the fallback. Abort immediately acknowledges the local request,
then displays server-confirmed Stopping or Finishing, or unconfirmed/retry status
if transport fails. A lost response is not proof that cancellation was rejected.
Terminal snapshots are retained at
most five minutes and 32 entries, with no scientific results stored in the controller.
Closing the launch rejects further admissions and signals Abort to eligible work; an
opaque native call can still finish on its original request thread after HTTP shutdown.
This is not a distributed scheduler or a guarantee of arbitrary concurrent-writer safety.


### Existing-operation capabilities

The following long-running actions use the same overlay as reranking, with actual
stage labels (not estimated percentages) when an algorithm or provider is opaque.

| Action | Working progress | Abort and publication semantics |
| --- | --- | --- |
| Linked text, derived, metadata geometries, linked views and Topic Models | Provider loading, transformation, registration | Progress only; TeAL may publish reusable artifacts or aliases before final registration. |
| Local 2D view | Geometry loading, projection fitting, saving | Abort before unique local artifact publication. Failed registration removes only the new files. |
| Uncached cosine search | Geometry loading, query transformation, scoring, saving | Abort before score-cache publication. The saved query registration itself is retained; query ID and cosine generation guard publication. Cached scores do not require recomputation. |
| Explicit classifier, Train All, learned committee and Scale training | Evidence, tuning, model fitting, scoring, publication; Scale acquisition refresh | Progress only. Configuration, derived vectors, member scores or individual fits can become durable before the workflow ends. |
| Scale bootstrap and teaching examples | Confirmed human comparisons / saved example, derived vectors, optional assessment | Progress only. Human evidence must remain authoritative. |
| Explicit prediction geometry refresh | Retained predictions, projection, result preparation | Abort before replacing the displayed result; score-type changes retain their ordinary callback behavior. |
| Apply draft generation | Read evidence and frozen scores, build proposals, save draft | Abort before atomic draft publication. Revalidate evidence, ordered unit identity and frozen source membership in the write transaction; prior drafts and human judgments are untouched. |

An accepted Abort may wait for an opaque fit, provider transform or vectorized
scoring call to return. It does not roll back earlier independent scientific
actions. Ordinary navigation, individual judgments, saved-evidence auto-training
(which retains the existing loading indicator), incidental cache preparation,
saved-analysis reads, standalone Focus and startup keep their existing execution
semantics. The explicit-click adapter captures request State at the initiating
click and discards unused admission tickets on early validation returns. It is not
a task scheduler. Routine tests use small local fixtures rather than downloading
pretrained models.
