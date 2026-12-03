# Team ownership

Each member contributes runnable code, reproducible evidence, and the corresponding report and presentation material. The existing division of responsibilities follows our Project 6 Fair Task Division.

| Member | Work and suggested entry files | Depends on | Output and handoff |
| --- | --- | --- | --- |
| 1 | Dataset audit and EDA in `notebooks/01_data_audit_eda.ipynb` and `data/README.md` | UCI CSV and source documentation | Checksum and audit to 3. Dataset summary, 5+ interpreted charts and 2+ actionable insights for the report. |
| 2 | Conversion EDA in `notebooks/02_purchase_behavior_baseline.ipynb`, Logistic Regression in `src/baseline.py`, shared evaluation in `src/evaluate.py` | 1's audit and 3's data interface | 5+ additional interpreted charts and 2+ actionable insights. Baseline metrics, errors and I/O convention to 4 and 6. |
| 3 | Cleaning, split, encoding, scaling, engineered features and schema in `src/data.py`, `src/preprocessing.py`, `tests/` and a preprocessing notebook | 1's audit and agreement with model and app owners | Cleaning policy, stable split IDs, ordered input fields, fitting and transformation interface, and inference examples to 2, 4, 5 and 6. |
| 4 | Decision Tree, Random Forest, tuning and classifier comparison in `src/classification.py`, `src/evaluate.py`, `src/predict.py` and a comparison notebook | 2's baseline, 3's schema, 5's feature-selection experiments | Tuned comparison, importance and errors for report. Fitted pipeline, probability meaning, threshold, feature order, and loading contract to 6. |
| 5 | K-Means and feature selection in `src/segmentation.py`, `src/feature_selection.py` and a segmentation notebook | 3's schema and split, 4's comparison protocol | Elbow and silhouette evidence, segment profiles, full vs. selected comparison and 1+ actionable insight. Fitted assignment pipeline, scaling and profile IDs to 6. |
| 6 | Flask app, validation, integration and Vercel deployment in `app/index.py` and its templates, app tests and setup docs | Stable contracts from 3–5 and baseline I/O from 2 | Working public app with real probabilities, segment descriptions and interactive charts. Public URL, setup and demo evidence for all. |

All six review the full workflow. Each shares methods, figures, results, references, a limitation and an improvement proposal with the report group. Match the report sections to the core ownership above.

## Proposals for team approval

The team plan leaves final submission coordination, specific presentation and video production duties, and bonus ownership open.

| Work | Proposed lead and support | Handoff |
| --- | --- | --- |
| Smart Data Mining Assistant | Member 1 leads evidence and answers. Members 2, 4 and 5 supply verified experiment and profile references. Member 6 integrates it. | Evidence records with stable IDs, verified example questions and fallback tests to 6. |
| What-If Analysis | Member 3 leads input validation and comparison. Member 4 confirms model parity. Member 6 builds the controls and views. | Shared prediction call, scenario fixtures and interpretations to 6. |
| Final submission | Member 6 coordinates the submission and publishes the verified release references when authorized. Member 1 compiles the report with all six. | All members provide runnable artifacts, report text, slides and discussion preparation. Confirm who assembles slides and who records, edits and uploads the demo. |

Confirm proposed roles together before assigning tasks.
