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
- `load_and_clean_data(config)` preserves zero-based source row IDs and keeps the first of each exact full-row match by default. `split_indices(cleaned_sessions, config)` first stratifies by Revenue into train and holdout, then stratifies the holdout into validation and test. The base config uses 70/15/15 and split seed 42, matching the Member 3 archive. Keep test rows out of model-development EDA, model selection, and evidence used to tune the app.
- `build_preprocessor(scale_numeric=...)` supplies an unfitted `ColumnTransformer` for raw `SESSION_COLUMNS`. Keep engineering, imputation, encoding, scaling, optional selection and any justified resampling inside the training pipeline or cross-validation fit. Experiment seeds control stochastic model fitting independently of split membership.
- Members 2 and 4 build from `build_baseline(config)` and `build_tree_models(config)`. Tune on stratified folds of train data or the validation set. Compare ROC-AUC and average precision, our reported PR-AUC convention, using probabilities. Predeclare a threshold objective such as best validation F1 with a deterministic tie-break rule or a documented recall constraint. Record the chosen threshold and its rationale, then freeze it with the pipeline and feature list before final test evaluation. Compute precision, recall, F1 and the confusion matrix at the locked threshold. Report error examples, limitations, and the class-weight or resampling comparison. Use `evaluate_predictions(labels, probabilities, threshold=...)` for shared metrics. [Classifier run and app handoff](../report/member4_report_section.md).
- Member 5 uses `build_kmeans_candidates(config)` with train-fitted preprocessing on the eligible columns. Compare inertia and silhouette across candidate values, check segment sizes, and select a stable, interpretable solution. Compare selected and full eligible classification feature sets with Member 4 on identical partitions and metrics using `build_selector(config)` inside the fit. For clustering, use an unsupervised selection rule if evaluating a reduced set. Join `Revenue` by source row ID after assignment to describe segment purchase rates.

## Member 3 preprocessing

Put the CSV at the configured `data/raw/online_shoppers_intention.csv` path. Intake checks the original header for missing, extra and repeated fields before parsing typed data. `Revenue` accepts explicit true/false and binary values with no missing labels. Exact deduplication compares all 17 raw features and the normalized label. Distinct source rows that differ only in `PageValues` or `Revenue` can have identical app inputs across partitions.

| Feature | Definition before log transformation |
| --- | --- |
| `TotalPages` | Sum of administrative, informational and product-related page counts |
| `TotalDuration` | Sum of the corresponding three durations |
| `AvgDurationPerPage` | `TotalDuration / TotalPages` |
| `ProductPageRatio` | `ProductRelated / TotalPages`, clipped to [0, 1] |
| `ProductDurationRatio` | `ProductRelated_Duration / TotalDuration`, clipped to [0, 1] |
| `BounceToExitRatio` | `BounceRates / ExitRates` |
| `HasPageValue` | 1 if `PageValues` is positive, 0 if zero, missing if unavailable |
| `IsReturningVisitor` | 1 for Returning_Visitor, 0 for another present label, missing if unavailable |

Missing operands and zero denominators produce missing derived values. Invalid numeric text, infinities, impossible values and invalid category codes enter imputation as missing. IQR flags are for review and valid outliers remain eligible. The default `log1p` covers raw counts, durations, `PageValues` when enabled, both totals, `AvgDurationPerPage`, and `BounceToExitRatio`. Numeric medians and scaling are learned from train only. Entirely missing numeric columns retain their position with zero imputation. Enable RobustScaler or StandardScaler with `scale_numeric=True` and the relevant `scaler_type`. For tree experiments, `scale_numeric=False` skips scaling. Text uses a reserved `__MISSING__` category for blanks and nulls, and nominal IDs use −1 for missing or invalid codes. Each one-hot block encodes unseen categories as all zeros. Output order is the raw numeric fields in CSV order, the enabled engineered fields in table order, Weekend, and one-hot blocks for Month, VisitorType, OperatingSystems, Browser, Region and TrafficType. Use `get_feature_names_out()` for the exact fitted order.

### Generate the offline handoff

Run from the repo root in the project Python environment.

```sh
python -c "from src.config import load_config; from src.preprocessing import fit_and_package_artifacts; print(fit_and_package_artifacts(load_config()))"
```

The base `preprocessing` settings retain the archive's exact deduplication, optional log transformation enabled, RobustScaler and all eight engineered features. The command regenerates `data_quality_report.json`, `splits.json` with the CSV checksum and source IDs, `processed_splits.npz`, and `preprocessing_bundle.joblib` under ignored `data/processed/`. The audit summarizes raw missingness, conversion failures, domain violations, duplicate rows, class counts and 1.5×IQR candidates. `transform_new_inputs(records)` uses the fitted bundle with a mapping, list of dictionaries or DataFrame. It fills omitted fields as missing and rejects unknown fields, including Revenue. Use the same fitted feature names with the returned matrix.

### Train a deployable pipeline

Select only `SESSION_COLUMNS` for app-bound training, since `PageValues` has unverified availability at scoring time. The default builder excludes it and `HasPageValue`. The offline export is for retrospective comparisons and reproducing the Member 3 work. Its 17-field bundle differs from the 16-field Flask contract.

```python
from sklearn.pipeline import Pipeline
from src.baseline import build_baseline
from src.config import load_config
from src.data import SESSION_COLUMNS
from src.preprocessing import build_preprocessor, load_and_clean_data, split_indices

config = load_config()
sessions = load_and_clean_data(config)
rows = split_indices(sessions, config)
X = sessions.loc[:, list(SESSION_COLUMNS)]
y = sessions[config["dataset"]["target"]]
settings = config["preprocessing"]
model = Pipeline([
    ("preprocessing", build_preprocessor(
        scale_numeric=True,
        scaler_type=settings["scaler_type"],
        log_transform_skewed=settings["log_transform_skewed"],
    )),
    ("model", build_baseline(config)),
])
model.fit(X.loc[rows["train"]], y.loc[rows["train"]])
validation_probabilities = model.predict_proba(X.loc[rows["validation"]])
```

For K-Means, fit with the same train indices and omit `y`. Persist each fitted preprocessing-plus-estimator pipeline at its configured app artifact path. Refit pipelines and regenerate evaluation evidence if they used the former split configuration.

## Application interfaces

| Entry point | Input | Output or completion check |
| --- | --- | --- |
| `session_frame(session)` | Mapping with all approved raw session fields | Ordered one-row DataFrame or a validation error |
| `predict_purchase(pipeline, session)` | Fitted purchase pipeline and valid session mapping | Positive-class probability in [0, 1] with exact fitted training transforms |
| `assign_segment(pipeline, session)` | Fitted segmentation pipeline and same session mapping | Integer cluster ID linked to a version-matched profile |
| `app/index.py` | Manual fields and trusted pipeline files | The Flask form validates submissions and charts browsing activity from the submitted fields. Purchase probability and segment assignment each become available when their respective fitted pipeline is installed. Member 6 integrates the version-matched segment profiles and verifies the public release. |
| `answer_question(question, evidence)` | Natural-language question and verified evidence keyed by ID | Answer text and evidence IDs, or an explicit insufficient-evidence response |
| `compare_sessions(pipeline, original, modified)` | One fitted purchase pipeline and two valid session mappings | Original and modified probabilities and their signed difference |

The app uses `load_pipeline` to check the fitted artifact and ordered raw inputs, then calls the same prediction and assignment functions used in development. Member 6 should format what-if changes in percentage points and compare the probabilities visually. The assistant should use reviewed dataset summaries, evaluation records, versioned segment profiles, and current model outputs with provenance. If a question exceeds that evidence, explain which evidence is missing. Keep any assistant credentials in deployment secrets. [Artifact handoff](../artifacts/README.md).
