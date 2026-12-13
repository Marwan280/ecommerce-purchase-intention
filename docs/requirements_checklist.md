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

## Actionable findings

| Owner | Analysis question | Verified finding, evidence reference and action |
| --- | --- | --- |
| 1 | Where do browsing depth and conversion differ? | Buyers view nearly 2x as many product pages (median 29 vs 16; Mann-Whitney $p = 1.05 \times 10^{-107}$), spend over 2x as long (median 1,109.91 s vs 510.19 s; $p = 5.33 \times 10^{-128}$), and exit at lower rates (median `ExitRates` 0.0160 vs 0.0286). As a descriptive retrospective finding, `PageValues > 0` associates with a 14.6x conversion lift (56.34% vs 3.85%), with 1,192 non-buying sessions (`PageValues` is excluded from deployed model inputs because its pre-purchase availability is unverified; [fig5](../outputs/figures/fig5_pagevalues_and_browsing_depth.png), [revenue_metric_comparison.csv](../outputs/tables/revenue_metric_comparison.csv), [member1_report_section.md](../report/member1_report_section.md)). **Action:** use verified in-session browsing depth (`ProductRelated`, `ProductRelated_Duration`) and `ExitRates` to surface upfront comparison and shipping/return clarity on product pages, and defer real-time checkout intervention testing to Future Work using pre-purchase verified signals. |
| 1 | How do bounce or exit rates relate to session outcomes? | `ExitRates` ($\rho = -0.254$, median 0.0160 vs 0.0286) and `BounceRates` ($\rho = -0.149$, median 0.0000 vs 0.0043) strongly oppose conversion and exhibit severe collinearity ($r = 0.913$); 700 sessions at the 0.20 cap convert at just 0.43% (3/700). `Returning_Visitor` (85.57% of traffic) suffers 62.19% non-zero bounces vs 13.64% for `New_Visitor`, alongside a 13.93% vs 24.91% conversion gap ($\chi^2 = 135.25$, $p = 4.27 \times 10^{-30}$; [fig4](../outputs/figures/fig4_correlations_and_collinearity.png), [fig6](../outputs/figures/fig6_visitortype_session_characteristics.png), [member1_report_section.md](../report/member1_report_section.md)). **Action:** route returning visitors to personalized landing/saved-item cards to cut bounce friction. |
| 2 | Which visitor types differ in conversion? | New visitors converted at 24.91% and returning visitors at 13.93%. Track the groups separately and test return-visit onboarding using group-specific conversion as the outcome. [Visitor analysis](../report/member2_insights.md) |
| 2 | Which traffic sources or months have meaningful conversion differences? | November conversion was 30.55% across 419 new-visitor sessions and 24.60% across 2,557 returning-visitor sessions. Plan visitor-specific campaign tests using rates and sample sizes together. [Monthly analysis](../report/member2_insights.md) |
| 5 | Which segment has a distinct behavior pattern and practical opportunity? | High-Bounce Quick Exits recorded 2 purchases among 118 validation sessions (1.69%). Test whether limiting retargeting for this segment changes incremental conversion and return on ad spend in a controlled campaign. [Segmentation notebook](../notebooks/05_kmeans_segmentation_feature_selection.ipynb) |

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
