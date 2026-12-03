# Architecture

Our starting point uses a retrospective recorded-session schema for both model paths. The two pipelines meet at app inference through the same validated raw session columns. Each fitted pipeline carries the transformations chosen for its own task.

```mermaid
flowchart LR
    Raw[UCI CSV] --> Audit[Audit and deterministic cleaning]
    Audit --> Split[Fixed stratified row IDs]
    Split --> Classifier[Classification pipeline]
    Split --> Cluster[K-Means pipeline]
    Classifier --> Eval[Validation and final test]
    Cluster --> Profile[Segment profiles]
    Classifier --> App[Flask session scoring]
    Cluster --> App
    Profile --> App
    App --> Bonus[Assistant and what-if analysis]
```

## Training and evaluation

- `load_config()` reads `configs/base.yaml`. `load_config("configs/forest_example.yaml")` applies nested overrides to experiment settings. The dataset, split, and output paths stay fixed across overrides. The base settings feed raw intake, split generation, the estimator factories, and app artifact lookup.
- Once Member 3 defines deterministic cleaning, preserve source row IDs and apply predeclared rules. Resolve any duplicates that could cross partitions before freezing the split. `split_indices(cleaned_sessions, config)` returns named indices for train, validation and test with stratification and fixed seed 323. The intended proportions are 60/20/20, subject to rounding. Publish the dataset checksum, cleaning revision, actual counts and index manifests in `data/processed/` with a reproducible generation command. Keep test rows out of model-development EDA, model selection, and evidence used to tune the app.
- `build_preprocessor(scale_numeric=...)` will supply an unfitted transformer for raw `SESSION_COLUMNS`. Keep engineering, imputation, encoding, scaling, optional selection and any justified resampling inside the training pipeline or cross-validation fit. Member 3 documents the categorical policy and verifies inference parity. Experiment seeds control stochastic model fitting independently of split membership.
- Members 2 and 4 build from `build_baseline(config)` and `build_tree_models(config)`. Tune on stratified folds of train data or the validation set. Compare ROC-AUC and average precision, our reported PR-AUC convention, using probabilities. Predeclare a threshold objective such as best validation F1 with a deterministic tie-break rule or a documented recall constraint. Record the chosen threshold and its rationale, then freeze it with the pipeline and feature list before final test evaluation. Compute precision, recall, F1 and the confusion matrix at the locked threshold. Report error examples, limitations, and the class-weight or resampling comparison. `evaluate_predictions(labels, probabilities, threshold=...)` is the pending shared metric interface.
- Member 5 uses `build_kmeans_candidates(config)` with train-fitted preprocessing on the eligible columns. Compare inertia and silhouette across candidate values, check segment sizes, and select a stable, interpretable solution. Compare selected and full eligible classification feature sets with Member 4 on identical partitions and metrics using `build_selector(config)` inside the fit. For clustering, use an unsupervised selection rule if evaluating a reduced set. Join `Revenue` by source row ID after assignment to describe segment purchase rates.

## Application interfaces

| Entry point | Input | Output or completion check |
| --- | --- | --- |
| `session_frame(session)` | Mapping with all approved raw session fields | Ordered one-row DataFrame or a validation error |
| `predict_purchase(pipeline, session)` | Fitted purchase pipeline and valid session mapping | Positive-class probability in [0, 1] with exact fitted training transforms |
| `assign_segment(pipeline, session)` | Fitted segmentation pipeline and same session mapping | Integer cluster ID linked to a version-matched profile |
| `app/index.py` | Manual fields and trusted pipeline files | The Flask form validates submissions and scores them when both pipelines are available. Member 6 adds profile names, explanations and interactive behavioral charts and verifies the public release. |
| `answer_question(question, evidence)` | Natural-language question and verified evidence keyed by ID | Answer text and evidence IDs, or an explicit insufficient-evidence response |
| `compare_sessions(pipeline, original, modified)` | One fitted purchase pipeline and two valid session mappings | Original and modified probabilities and their signed difference |

The app uses `load_pipeline` to check the fitted artifact and ordered raw inputs, then calls the same prediction and assignment functions used in development. Member 6 should format what-if changes in percentage points and compare the probabilities visually. The assistant should use reviewed dataset summaries, evaluation records, versioned segment profiles, and current model outputs with provenance. If a question exceeds that evidence, explain which evidence is missing. Keep any assistant credentials in deployment secrets. [Artifact handoff](../artifacts/README.md).
