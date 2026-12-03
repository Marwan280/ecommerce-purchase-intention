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

`PageValues` is related to transaction value. Its computation window and availability at scoring time are unverified, so it is excluded from the starter inputs for both pipelines. Audit it in EDA and document the decision before considering any alternative. Check whether the source and aggregation window for page counts, durations, bounce and exit rates would match any real serving environment. `Revenue` is for classification labels and post-assignment segment profiles only.

`src.data.SESSION_COLUMNS` is the ordered prototype schema. One app input uses native numeric, string, and Boolean values. Rates and `SpecialDay` stay within [0, 1]. Counts and durations must be nonnegative. Category IDs are positive integers and require a fitted encoding policy for unknown categories. Member 3 will finalize domains, validate cross-field consistency where justified, and document how to handle unknowns and missing values before release.
