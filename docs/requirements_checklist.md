# Project 6 requirements and evidence

Every row is open for final review. Source references are the AIE323 Data Mining Final Project handout (sections 1 and 3–6, plus Project 6 items 36–42), the team task division, and the Data Mining Project Bonus handout. Review evidence before checking an item.

| Requirement | Owner | Evidence to verify |
| --- | --- | --- |
| Dataset understanding and audit | 1 | UCI source and license, checksum, shape, data dictionary, target, class counts and audit summary |
| EDA and session/conversion patterns (36) | 1, 2 | At least 10 meaningful figures, at least five per owner, with written interpretations of distributions, relationships and browsing/conversion patterns |
| Cleaning, preprocessing and features (37) | 3 | Missing values, duplicates and outlier decisions, appropriate encoding/scaling, justified engineered features and reproducible pipeline |
| Leakage prevention and comparability | 3 with 2, 4, 5 | Frozen row IDs, timing and `PageValues` decision, train-only fitting of transformations and any resampling within folds, untouched test and inference parity |
| Three classifiers and relevant baseline (38) | 2, 4 | Logistic Regression, Decision Tree and Random Forest with shared partitions, runnable code, and reasons for using each |
| K-Means session segmentation (39) | 5 | Elbow and silhouette evidence, chosen k and scaling justification, meaningful profiles and sizes. Join `Revenue` after assignment to compute purchase rates. |
| Feature importance and selection (40) | 4, 5 | Importance method and interpretation, comparison of full and selected eligible features on identical partitions, selector fit within training |
| Imbalance and tuning (41) | 2, 3, 4 | Counts, justified strategy and comparison, documented search and validation protocol |
| Evaluation and errors (42) | 2, 4 | ROC-AUC, PR-AUC with integration convention, precision, recall, F1, confusion matrices, threshold decision, error examples and conversion interpretation |
| Five actionable insights | 1, 2, 5 | Five completed, evidenced rows below with a practical action for each |
| Interactive deployed app | 6 with 3–5 | Usable Flask app on Vercel, meaningful input, validation and graceful errors, verified parity with trained model output, segment assignment, interactive behavior charts and understandable explanations |
| Limitations and future work | All six | Dedicated report section and presentation discussion covering at least three verified limitations and three prioritized improvements with technical plans, expected benefits and evaluations |
| Complete workflow notebooks | 1–5 | Jupyter notebooks rerun from setup through documented experiments and linked results |
| Organized GitHub repository | All six, coordination proposed for 6 | Source, dependencies and fresh-checkout README verified before authorized publication |
| Public deployment URL | 6 | Link in README and submission package. Confirm access signed out and at discussion time. |
| Concise PDF report | All six, compilation proposed for 1 | Methods, results, actionable insights, limitations and future work with reproducible references |
| Presentation and 3–5 minute recorded demo | All six, coordination proposed for 6 | Slides, timing and accessible video of the running app, including both bonuses |
| Individual understanding | All six | Each member can explain the workflow, results, integration and limitations and answer individual questions |
| Bonus assistant | Proposed 1, integration 6 | Grounded natural-language answers with references to real results, three distinct verified answers, and missing-evidence test |
| Bonus what-if | Proposed 3, integration 6 | Real pipeline, valid interactive changes, original and modified probabilities and change in a suitable visual, three interpreted scenarios |
| Bonus release evidence | Both proposed owners with 6 | Both features tested and present in deployed app, GitHub repository and final demonstration |

## Actionable findings to fill after analysis

| Owner | Analysis question | Verified finding, evidence reference and action |
| --- | --- | --- |
| 1 | Where do browsing depth and conversion differ? | Pending |
| 1 | How do bounce or exit rates relate to session outcomes? | Pending |
| 2 | Which visitor types differ in conversion? | Pending |
| 2 | Which traffic sources or months have meaningful conversion differences? | Pending |
| 5 | Which segment has a distinct behavior pattern and practical opportunity? | Pending |

## Limitations and prioritized future work

These are candidates for the team to verify. Each member contributes at least one limitation and one improvement from their work. For the report, select and rank at least three based on impact and feasibility.

| Priority | Candidate limitation | Implementation and expected benefit | Evaluation |
| --- | --- | --- | --- |
| 1 | Session aggregates limit confidence in availability before purchase. | Capture timestamped snapshots at a fixed pre-cart or elapsed-time checkpoint to support a defensible earlier intervention. High impact, requires instrumentation. | Audit window cutoffs and compare PR-AUC and calibration on later sessions at the same checkpoint. |
| 2 | A random split of one site's sessions does not establish temporal transfer. | Collect a later period with exact session timestamps and use forward-chaining evaluation to measure seasonality and drift. High impact, requires later data. | Compare held-out PR-AUC, F1 at a fixed threshold, and reliability across time blocks with uncertainty intervals. |
| 3 | A single K-Means fit may give unstable profiles. | Repeat with bootstrap samples and independent seeds on the training portion, and compare alternative feature sets. Feasible with the current dataset. | Compare adjusted Rand index on a shared validation set and report segment-size and profile variability. |

## Rubric

| Course marks | Criterion |
| --- | --- |
| 4 | Data understanding and EDA |
| 4 | Preprocessing and feature engineering |
| 6 | Data mining algorithms and implementation |
| 4 | Evaluation, tuning and interpretation |
| 6 | Deployment and functioning application |
| 2 | Limitations and future improvement plan |
| 1 | Report, repository and documentation |
| 3 | Individual understanding and discussion |
| **30** | **Course total** |
| Up to **5 bonus** | Assistant implementation 1.5, what-if implementation 1.5, and testing, interpretation and deployment integration of both 2 |
