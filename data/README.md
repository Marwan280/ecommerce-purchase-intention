# Dataset and session contract

C. Sakar and Yomi Kastro (2018), *Online Shoppers Purchasing Intention Dataset*, UCI Machine Learning Repository, DOI 10.24432/C5F88Q. UCI distributes it under Creative Commons Attribution 4.0 International. UCI reports 12,330 sessions, 17 input fields, and 1,908 sessions ending in purchase. The checked CSV has SHA-256 `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`. Member 1 will verify the shared copy and audit dtypes, duplicates, missingness, and unusual values. UCI reports no missing values. [UCI source](https://archive.ics.uci.edu/dataset/468/online), [dataset DOI](https://doi.org/10.24432/C5F88Q), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Download from the UCI page, create `data/raw/`, and extract `online_shoppers_intention.csv` there. Preserve the original file and row order. The project environment's `python -m src.data` checks the header and Boolean target. The loader preserves zero-based source row IDs for later split manifests.

| Raw fields | Representation and meaning |
| --- | --- |
| `Administrative`, `Informational`, `ProductRelated` | Nonnegative integer counts of visited pages by category |
| `Administrative_Duration`, `Informational_Duration`, `ProductRelated_Duration` | Nonnegative real total time spent by page category |
| `BounceRates`, `ExitRates` | Google Analytics rate features in [0, 1] |
| `PageValues` | Nonnegative real Google Analytics page-value measure related to transactions |
| `SpecialDay` | Real proximity score in [0, 1] |
| `Month` | Month label. Observed values are `Feb`, `Mar`, `May`, `June`, `Jul`, `Aug`, `Sep`, `Oct`, `Nov`, and `Dec`. |
| `OperatingSystems`, `Browser`, `Region`, `TrafficType` | Integer-coded nominal categories |
| `VisitorType` | `Returning_Visitor`, `New_Visitor`, or `Other` |
| `Weekend` | Boolean indicator for weekend visits |
| `Revenue` | Boolean outcome. `True` means the session ended in a purchase and is the positive class. |

## Prediction timing and leakage review

Our provisional course-demo scoring point is after the recorded session features are available, with the purchase outcome hidden from the model. The dataset contains session summaries. A live earlier prediction would require time-stamped, pre-outcome snapshots or independently maintained historical aggregates. Member 3 will confirm the defensible scoring point with Members 2, 4, 5, and 6 before freezing the schema.

`PageValues` is related to transaction value. The offline export includes it and `HasPageValue` to reproduce the Member 3 archive. Its computation window and availability at scoring time are unverified, so Flask-bound classifiers and segmenters use the 16-field schema. Check whether page counts, durations, bounce and exit rates are available in any proposed serving window. `Revenue` is for stratification, classification labels and post-assignment segment profiles.

`src.data.SESSION_COLUMNS` defines the ordered app schema. One app input uses native numeric, string, and Boolean values. Rates and `SpecialDay` stay within [0, 1]. Counts and durations must be nonnegative. Category IDs are positive integers. The preprocessing handoff describes cleaning, fixed splits, artifact generation and training. [Member 3 preprocessing](../docs/architecture.md#member-3-preprocessing).

## Member 1 audit verification

Member 1 verified the shared CSV (`SHA-256` `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`, `12,330 × 18`, memory `2,975.66 KB`) read-only via [src/run_member1_eda.py](../src/run_member1_eda.py) and [notebooks/01_member1_data_audit_eda.ipynb](../notebooks/01_member1_data_audit_eda.ipynb). Verified tables (`schema_audit.csv`, `numeric_distribution_audit.csv`, `revenue_metric_comparison.csv`, `data_quality_report.json`) are saved in [outputs/tables/](../outputs/tables/data_quality_report.json) and interpreted in [report/member1_report_section.md](../report/member1_report_section.md): `0` missing/sentinel/inf cells, `125` exact duplicate extra rows (all `Revenue = False`, `118` single-page zero-duration bounces), `4` coded nominal `int64` IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`), `Jan`/`Apr` absent, and extreme zero-inflation (`77.86%`–`89.85%` zeros on 4 features) breaking naive `1.5×IQR` filtering.
