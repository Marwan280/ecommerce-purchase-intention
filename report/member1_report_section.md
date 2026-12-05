# Project 6: E-Commerce Purchase Prediction & Behavior Mining
## Member 1 Report Section — Introduction, Dataset Understanding, Data Audit, EDA & Insights

---

## 1. Introduction, Dataset Source & Description

### 1.1 Business & Mining Problem
Predicting whether an active e-commerce browsing session will culminate in a finalized purchase allows online retailers to intervene in real time—offering targeted checkout assistance, dynamic promotions, or friction-reducing personalization before a visitor abandons the store. Using session-level web analytics and visitor attributes, this project investigates conversion drivers, builds supervised purchase-intention classifiers, discovers behavioral session clusters via K-Means, and deploys an interactive prediction and segmentation web application.

### 1.2 Dataset Source & Provenance
- **Dataset:** Online Shoppers Purchasing Intention Dataset (UCI Machine Learning Repository, [Dataset ID 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset))
- **Origin & Citation:** Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). *Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks.* Neural Computing and Applications, 31(10), 6893–6908. DOI: `10.1007/s00521-018-3523-0`.
- **Collection Design:** The dataset consists of **12,330 sessions** across **18 columns** (17 predictor features and 1 binary target variable, `Revenue`). According to the dataset creators, each session belongs to a distinct user collected over a 1-year period to avoid bias toward a single promotional campaign, special day, or user profile.
- **File Integrity:** Stored unmodified at `data/raw/online_shoppers_intention.csv` (`2,975.66 KB` in memory when loaded with Pandas).

### 1.3 Target Variable (`Revenue`)
- **Definition:** Binary boolean flag indicating whether the session ended with a completed e-commerce transaction (`True`) or did not (`False`).
- **Class Distribution:**
  - `False` (No Purchase): **10,422 sessions (84.53%)**
  - `True` (Purchase): **1,908 sessions (15.47%)**
  - **Imbalance Ratio:** **5.46 : 1** (negative to positive). Because a trivial majority-class baseline achieves 84.53% accuracy, downstream models (Members 2 & 4) must prioritize **PR-AUC, ROC-AUC, F1, Precision, and Recall**.

### 1.4 Complete Attribute Dictionary (18 Columns)

| # | Attribute | Storage Dtype | Semantic Type | Missing | Range / Unique Values | Description |
|---:|---|---|---|---|---|---|
| 1 | `Administrative` | `int64` | Numerical (Discrete Count) | 0 | `0`–`27` (27 unique) | Number of administrative/account pages visited in the session |
| 2 | `Administrative_Duration` | `float64` | Numerical (Continuous, sec) | 0 | `0.0`–`3,398.75` (3,335 unique) | Total time spent (seconds) on administrative pages |
| 3 | `Informational` | `int64` | Numerical (Discrete Count) | 0 | `0`–`24` (17 unique) | Number of informational/about/FAQ pages visited |
| 4 | `Informational_Duration` | `float64` | Numerical (Continuous, sec) | 0 | `0.0`–`2,549.38` (1,258 unique) | Total time spent (seconds) on informational pages |
| 5 | `ProductRelated` | `int64` | Numerical (Discrete Count) | 0 | `0`–`705` (311 unique) | Number of product-related pages visited |
| 6 | `ProductRelated_Duration` | `float64` | Numerical (Continuous, sec) | 0 | `0.0`–`63,973.52` (9,551 unique) | Total time spent (seconds) on product-related pages |
| 7 | `BounceRates` | `float64` | Numerical (GA Rate) | 0 | `0.0`–`0.20` (1,872 unique) | Average Google Analytics bounce rate of pages visited in the session |
| 8 | `ExitRates` | `float64` | Numerical (GA Rate) | 0 | `0.0`–`0.20` (4,777 unique) | Average Google Analytics exit rate of pages visited in the session |
| 9 | `PageValues` | `float64` | Numerical (GA Value) | 0 | `0.0`–`361.76` (2,704 unique) | Average GA page value across pages visited prior to completing a transaction |
| 10 | `SpecialDay` | `float64` | Numerical / Ordinal Closeness | 0 | `{0.0, 0.2, 0.4, 0.6, 0.8, 1.0}` (6 unique) | Closeness of visit date to a special day (e.g., Mother's Day, Valentine's Day) |
| 11 | `Month` | `str` | Categorical (Temporal) | 0 | 10 months (`Feb`–`Dec`, no `Jan`/`Apr`) | Month of the session (note `'June'` uses 4 letters) |
| 12 | `OperatingSystems` | `int64` | Categorical (Nominal ID) | 0 | Codes `1`–`8` (8 unique) | Anonymized visitor OS identifier |
| 13 | `Browser` | `int64` | Categorical (Nominal ID) | 0 | Codes `1`–`13` (13 unique) | Anonymized browser identifier |
| 14 | `Region` | `int64` | Categorical (Nominal ID) | 0 | Codes `1`–`9` (9 unique) | Anonymized geographic region identifier |
| 15 | `TrafficType` | `int64` | Categorical (Nominal ID) | 0 | Codes `1`–`20` (20 unique) | Anonymized traffic acquisition channel identifier |
| 16 | `VisitorType` | `str` | Categorical (Nominal) | 0 | `Returning_Visitor`, `New_Visitor`, `Other` | Visitor status relative to prior tracking history |
| 17 | `Weekend` | `bool` | Boolean Flag | 0 | `False`, `True` | Whether the session occurred on a weekend |
| 18 | `Revenue` | `bool` | Boolean Target Label | 0 | `False`, `True` | **Target:** Whether the session ended with a purchase |

---

## 2. Data Quality Audit & Coordination Contract with Member 3

All audit checks were executed read-only via `src/run_member1_eda.py` (`outputs/tables/data_quality_report.json`) so shared raw data stays untouched prior to Member 3's preprocessing pipeline.

### 2.1 Audit Findings
1. **Missing Values & Sentinels:** Zero explicit `NaN` values (`0 / 221,940` cells), zero infinite values, and zero hidden string sentinels (`""`, `"?"`, `"NA"`, `"null"`, `"unknown"`).
2. **Exact Duplicates (125 Extra Rows):** There are **125** duplicate rows beyond first occurrence (**201 total rows** participating in duplicate groups). Crucially:
   - **100% (125/125)** of duplicate rows have `Revenue = False`, and **0** feature-identical groups have contradictory `Revenue` outcomes.
   - **118 of the 125** duplicates represent identical single-page bounce sessions (`ProductRelated = 1`, `ProductRelated_Duration = 0.0`, `BounceRates = 0.20`, `ExitRates = 0.20`).
3. **Coded Nominal Integers (`int64` Dtype Trap):** `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are encoded as integers (`int64`) but represent **nominal IDs**. Several codes are ultra-rare (`TrafficType` 12 and 17 appear **1 time** each; `Browser` 9 appears **1 time**; `OperatingSystems` 5 appears **6 times**).
4. **Zero-Page & Zero-Duration Consistency Checks:**
   - **6 sessions** record `0` pages across all three page types (`Administrative = Informational = ProductRelated = 0`), all with `Revenue = False` and 5 at `BounceRates = 0.20`.
   - **717 sessions** have `ProductRelated > 0` with `ProductRelated_Duration == 0.0` (`553` single-page sessions where duration cannot be computed from a second hit, and `164` multi-page sessions—`7` of which still converted). Similarly, `Administrative` has **135** and `Informational` has **226** `count > 0 & duration == 0` cases, while **0** cases show `count == 0 & duration > 0`.
5. **Rate Boundaries & Inversions:** Both `BounceRates` and `ExitRates` are capped at `0.20` (`700` rows sit at `BounceRates = 0.20`, yielding only `3` purchases = `0.43%`). In **175 rows**, `BounceRates > ExitRates` (max difference `0.0656`), reflecting page-level GA averages across visited pages rather than single-page ratios.
6. **Temporal Gaps & Naming:** Only **10 months** exist—**January (`Jan`) and April (`Apr`) are completely missing**, and June is spelled `'June'` rather than `'Jun'`.
7. **Extreme Right-Skewness & the Naive IQR Trap:** Count and duration features are heavily right-skewed (`skewness` from `1.96` on `Administrative` up to `7.58` on `Informational_Duration` and `7.26` on `ProductRelated_Duration`, which peaks at `63,973.52 s` ≈ `17.77 hours`). Because `Informational` (`78.66%` zeros), `Informational_Duration` (`80.49%` zeros), `PageValues` (`77.86%` zeros), and `SpecialDay` (`89.85%` zeros) all have `Q1 = Q3 = 0` (`IQR = 0`), **a naive `Q3 + 1.5·IQR` outlier filter would flag all 2,730 sessions with `PageValues > 0`—removing 80.6% of all conversions (`1,538 / 1,908`)!**

### 2.2 Handoff Recommendations: Member 1 → Member 3 (and Team)
- **Do NOT drop IQR-flagged rows:** Preserve `PageValues > 0` and skewed engagement tails; use `log1p(x)` transformations or robust/quantile scaling fitted on training splits only.
- **Explicit Categorical Casting:** Cast `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `Month`, and `VisitorType` explicitly as categoricals and apply `OneHotEncoder(handle_unknown="ignore")` (or rare-ID grouping on training data) so singleton IDs (`TrafficType` 12/17, `Browser` 9) do not break validation/test/deployment inference.
- **Duplicate Handling Protocol:** Test deduplication on training data (or pre-split with justification) and verify effect on validation PR-AUC and calibration rather than dropping duplicates blindly, since 118 duplicates represent genuine single-page bounce traffic.
- **Collinearity-Aware Feature Engineering:** Engineer intensity ratios (e.g., `Avg_Product_Duration = ProductRelated_Duration / np.maximum(ProductRelated, 1)`) and total engagement aggregates (`Total_Pages`, `Total_Duration`) to mitigate `r = 0.861` (`ProductRelated` vs `Duration`) and `r = 0.913` (`BounceRates` vs `ExitRates`) collinearity.
- **Stratified Leakage-Safe Split:** Stratify splits on `Revenue` (5.46 : 1) and keep `Revenue` excluded from all Member 5 clustering features.

---

## 3. Exploratory Data Analysis (6 Visualizations & Interpretations)

### Figure 1 — Class Imbalance, Zero-Inflation & Naive IQR Trap
![Figure 1: Target Imbalance and Data Quality Audit](../outputs/figures/fig1_target_and_data_quality_audit.png)

**Interpretation:** Panel A confirms the **5.46 : 1** target imbalance (`10,422` non-purchase vs `1,908` purchase sessions). Panel B quantifies the proportion of exact zeros alongside the percentage flagged by the standard Tukey `Q3 + 1.5·IQR` rule. Because `SpecialDay` (`89.85%` zeros), `Informational_Duration` (`80.49%`), `Informational` (`78.66%`), and `PageValues` (`77.86%`) have an interquartile range of `0`, standard IQR filtering treats every single non-zero session as an "outlier" (`22.14%` of the dataset for `PageValues`), proving why outlier treatment must rely on domain logic and log scaling rather than blind IQR removal.

---

### Figure 2 — Skewed Numerical Distributions by Purchase Outcome
![Figure 2: Numerical Distributions by Purchase Outcome](../outputs/figures/fig2_numerical_distributions.png)

**Interpretation:** Applying `log1p` reveals clear distributional shifts across core behavioral variables:
- **`PageValues` (skew = 6.38):** Non-purchasers collapse onto `0.00` (mean `1.98`), while buyers form a broad positive mode centered at median **`16.76`** (mean **`27.26`**).
- **`ProductRelated` (skew = 4.34) & `ProductRelated_Duration` (skew = 7.26):** Converting sessions shift right across both page count (median **`29`** vs **`16`**) and time spent (median **`1,109.91 s`** vs **`510.19 s`**). Notice the small `0`-duration peak on `log1p(ProductRelated_Duration)` dominated by non-purchasers (`710` of `717` zero-duration sessions).
- **`Administrative` (skew = 1.96):** Buyers visit more administrative/checkout pages (median **`2.0`** vs **`0.0`**).
- **`BounceRates` (skew = 2.95) & `ExitRates` (skew = 2.15):** Buyers cluster tightly near `0.00` (`BounceRates` median **`0.0000`**, `ExitRates` median **`0.0160`** vs **`0.0286`**), while the secondary spike at `0.20` belongs almost exclusively to non-converting bounces.

---

### Figure 3 — Categorical & Coded-Integer Profiles: Volume vs. Conversion
![Figure 3: Categorical and Coded-Integer Profiles](../outputs/figures/fig3_categorical_and_coded_features.png)

**Interpretation:**
- **`VisitorType` (Panel A):** `Returning_Visitor` supplies **85.57%** (`10,551`) of sessions but converts at **13.93%**, while `New_Visitor` (`1,694` sessions, `13.74%`) converts at **24.91%** (`1.79x` higher). The `'Other'` group (`85` sessions) converts at **18.82%**.
- **`Month` (Panel B):** Traffic peaks in **May (`3,364`, `10.85%`)** and **November (`2,998`, `25.35%`)**, whereas **February (`184`)** records only **1.63%** conversion (`3` purchases). Notably, **January and April are absent** from the dataset.
- **`SpecialDay` (Panel C):** Closeness values `> 0` (`1,251` sessions) occur only in **May (`1,172`)** and **February (`79`)** and convert substantially lower (**3.38%–8.26%**) than non-holiday sessions (**16.53%**), reflecting pre-holiday browsing surges prior to actual checkout days.
- **`TrafficType` (Panel D):** Top coded channels exhibit wide conversion variation (`ID 8`: **27.70%**, `ID 2`: **21.65%**, `ID 1`: **10.69%**, `ID 13`: **5.83%**), while rare channels drop down to single sessions (`ID 12`, `ID 17`), proving these integers must be treated as nominal categories.

---

### Figure 4 — Rank Correlations & Severe Multicollinearity
![Figure 4: Rank Correlations and Bounce/Exit Collinearity](../outputs/figures/fig4_correlations_and_collinearity.png)

**Interpretation:**
- **Spearman Rank Correlations (Panel A):** Chosen for skew robustness, Spearman correlations show **`PageValues` ($\rho = +0.626$)** as the dominant positive predictor of `Revenue`, followed by `ProductRelated_Duration` ($\rho = +0.217$), `ProductRelated` ($\rho = +0.199$), and `Administrative` ($\rho = +0.168$). `ExitRates` ($\rho = -0.254$) and `BounceRates` ($\rho = -0.149$) are the strongest negative correlates. All 10 numerical metrics differ significantly across `Revenue` under two-sided Mann-Whitney U tests ($p \le 5.08 \times 10^{-22}$).
- **Multicollinearity & Boundary Effects (Panels A & B):** `BounceRates` and `ExitRates` exhibit severe linear collinearity (**Pearson $r = 0.913$**, $\rho = 0.602$). Page count and duration pairs are likewise strongly correlated (`ProductRelated` vs `ProductRelated_Duration`: $r = 0.861$, $\rho = 0.883$; `Administrative`: $\rho = 0.941$; `Informational`: $\rho = 0.951$). Panel B highlights the **700 sessions** clustered at `(BounceRates = 0.20, ExitRates = 0.20)`, where conversion collapses to **0.43% (3/700)**, and shows the **175 sessions** sitting below the diagonal (`BounceRates > ExitRates`).

---

### Figure 5 — `PageValues` Regimes & Product Browsing Depth
![Figure 5: PageValues Separation and Product Engagement Depth](../outputs/figures/fig5_pagevalues_and_browsing_depth.png)

**Interpretation:**
- **14.6x Conversion Jump on `PageValues > 0` (Panel A):** Conversion rises from **3.85%** (`370 / 9,600`) at `PageValues == 0` to **56.34%** overall (`1,538 / 2,730`) when `PageValues > 0` — progressing monotonically across `(0, 10]` (**38.4%**), `(10, 25]` (**55.1%**), `(25, 50]` (**70.0%**), and `> 50` (**81.1%**). Yet `1,192` sessions with `PageValues > 0` still failed to purchase, and `370` conversions occurred with `PageValues == 0`.
- **Product Browsing Depth (Panels B & C):** Buyers view nearly double the product pages (median **`29`** vs **`16`**, Mann-Whitney $p = 1.05 \times 10^{-107}$) and spend more than twice as long (median **`1,109.91 s`** vs **`510.19 s`**, $p = 5.33 \times 10^{-128}$). Panel C isolates the **717 sessions** with `ProductRelated > 0` and `Duration == 0 s` (`7` purchases = `0.98%`).

---

### Figure 6 — `VisitorType` Session Characteristics & New-Visitor Advantage
![Figure 6: VisitorType Session Characteristics](../outputs/figures/fig6_visitortype_session_characteristics.png)

**Interpretation:** A Chi-square test confirms a highly significant association between `VisitorType` and `Revenue` ($\chi^2 = 135.25$, $df = 2$, $p = 4.27 \times 10^{-30}$). Panels A–D resolve why `New_Visitor` converts **1.79x higher** than `Returning_Visitor` (`24.91%` vs `13.93%`) despite viewing fewer product pages (median **`13`** vs **`19`**) and spending less time (median **`414.25 s`** vs **`655.54 s`**):
- Although both groups have nearly identical shares of `PageValues > 0` (`22.49%` vs `22.11%`), **`New_Visitor` achieves 86.36% zero-bounce sessions vs only 37.81% for `Returning_Visitor`** (mean `BounceRates`: `0.0053` vs `0.0248`), alongside **2.15x higher mean `PageValues`** (`10.77` vs `5.01`) and **2.25x lower mean `ExitRates`** (`0.0207` vs `0.0465`).
- Meanwhile, the **85 `'Other'` sessions** concentrate heavily in **December (`62/85 = 72.9%`) and November (`22/85 = 25.9%`)**, and **TrafficType 20 (`52/85 = 61.2%`)**, exhibiting high non-buyer exit friction (median `ExitRates = 0.0500`) characteristic of a seasonal campaign or tracking fallback bucket.

---

## 4. Evidence-Based Actionable Insights (Member 1)

1. **Product Browsing Depth & Engagement-Based Merchandising (With Descriptive `PageValues` Context):**
   - *Evidence:* Converting sessions view nearly twice as many product pages (median `29` vs `16`, Mann-Whitney $p = 1.05 \times 10^{-107}$), spend more than double the time on product pages (median `1,109.91 s` vs `510.19 s`, $p = 5.33 \times 10^{-128}$), visit more administrative pages (median `2.0` vs `0.0`, $p = 1.31 \times 10^{-77}$), and exhibit substantially lower `ExitRates` (median `0.0160` vs `0.0286`, $\rho = -0.254$). As a **descriptive retrospective finding**, `PageValues > 0` also associates with a `14.6x` higher conversion rate (`56.34%` vs `3.85%`; `1,538 / 2,730`), leaving `1,192` non-converting sessions (`43.66%`) with `PageValues > 0`. However, because `PageValues` computation window and availability prior to purchase are unverified, the team excluded `PageValues` from the deployed 16-field model inputs (`SESSION_COLUMNS`).
   - *Action:* Use verified in-session engagement signals (`ProductRelated`, `ProductRelated_Duration`, and `ExitRates`) rather than `PageValues` to trigger non-intrusive product-page merchandising aids (e.g., side-by-side comparison summaries and upfront shipping/return visibility) for deep-browsing visitors with elevated exit risk; evaluate any real-time checkout intervention in Future Work using pre-purchase verified signals.
2. **Returning-Visitor Bounce Reduction & Personalized Landing Experience:**
   - *Evidence:* `Returning_Visitor` generates **85.57%** (`10,551`) of total store traffic and **77.04%** of purchases (`1,470`), yet converts at **13.93%** versus **24.91%** for `New_Visitor` ($\chi^2 = 135.25, p = 4.27 \times 10^{-30}$) and suffers **62.19% non-zero bounce sessions** (vs only `13.64%` for new visitors).
   - *Action:* Route returning visitors to personalized "continue browsing / price-drop / saved items" landing cards instead of generic category pages to reduce returning-visitor bounce friction toward the `New_Visitor` benchmark (`0.0053` mean `BounceRates`).
3. **Channel & Holiday-Traffic Reallocation Using Nominal `TrafficType` & `SpecialDay` Signals:**
   - *Evidence:* Major traffic channels show a **4.8x conversion gap** (`TrafficType 8`: **27.70%**, `TrafficType 2`: **21.65%** vs `TrafficType 13`: **5.83%**), and `SpecialDay > 0` sessions (occurring exclusively in Feb and May) convert at **3.38%–8.26%** compared to **16.53%** on non-holiday days.
   - *Action:* Shift direct-conversion ad spend toward high-converting channels (`TrafficType` 2 and 8), while redesigning pre-holiday (`SpecialDay > 0`) campaigns around wishlist capture and email remarketing rather than expecting immediate single-session checkouts.

---

## 5. Mandatory Limitations & Future Work (Member 1 — Dataset Coverage, Representativeness & Data Quality)

In accordance with Section 3 of the project guidelines, Member 1 identifies two concrete dataset coverage and data-quality limitations and proposes prioritized, technically specific improvements.

### Limitation 1 (Priority 1 — High Impact, Medium Feasibility): `PageValues` Unverified Pre-Purchase Timing, Real-Time Checkout Intervention Testing & Missing Calendar Months
- **Why It Is Needed:**
  1. **Temporal Coverage Gap:** The dataset omits **January and April** entirely (`10` of `12` months), risking seasonal distortion during post-holiday January clearance and spring shopping cycles.
  2. **Session-Level Aggregation & Target Proximity (`PageValues`):** `PageValues` is a session-level Google Analytics average across pages visited prior to a transaction. Although `PageValues` strongly separates buyers retrospectively ($\rho = 0.626$, with `1,192` `PageValues > 0` sessions exiting without purchase), its availability at live prediction time is unverified—requiring its exclusion from the deployed 16-field inference schema—and `PageValues == 0` still misses `370` converting sessions (`19.4%`).
- **How It Will Be Implemented:**
  1. Augment the data collection pipeline to capture a full contiguous **12-month clickstream window** (including Jan and Apr) at **page-event granularity** (`timestamp`, `page_category`, `time_on_page`), truncating live prediction features strictly at the *k*-th pre-purchase page (excluding `/cart` and `/checkout` URLs from feature computation).
  2. Replace raw aggregated `PageValues` with prefix-safe historical page-value priors computed strictly from past sessions (rolling 30-day window prior to session date), and move the proposed **real-time checkout recovery intervention** (e.g., shipping estimator or guest-checkout prompt) into a controlled trigger built exclusively on signals verified to be available before purchase (pre-checkout browsing depth, `Administrative` cart entry, `ExitRates`, and historical page priors).
- **Expected Benefit:** Eliminates seasonal blind spots in Q1/Q2, prevents optimistic real-time prediction bias, and makes it possible to safely test mid-session checkout assistance using only leakage-free pre-purchase signals.
- **Validation Metric / Experiment:** Evaluate model parity using **Temporal Out-of-Time Cross-Validation** (training on months 1–9 and testing on Q4 peak months Nov–Dec, plus prefix lengths $k \in \{3, 5, 10\}$ pages) comparing **PR-AUC**, **F1**, and **Brier Calibration Score** against the 16-field baseline, followed by a prospective **A/B test** measuring incremental **checkout completion rate** for the pre-purchase intervention vs. control.

### Limitation 2 (Priority 2 — Medium Impact, High Feasibility): Unlabeled Coded Categoricals, Missing Monetary/Device Context & Zero-Duration Tracking Gaps
- **Why It Is Needed:**
  1. **Opaque Identifiers & Unknown `'Other'` Segment:** `OperatingSystems`, `Browser`, `Region`, and `TrafficType` are opaque integers without metadata mappings, and `VisitorType = 'Other'` (`85` sessions, `72.9%` in Dec, `61.2%` on `TrafficType 20`) lacks root-cause attribution.
  2. **Single-Page / Exit-Hit Duration Blindness:** **717 sessions** (`5.8%`) record `ProductRelated > 0` with `ProductRelated_Duration == 0.0` (including `164` multi-page sessions and `7` purchases) because standard GA timers do not record dwell time on the final exit hit, and **118 of 125 duplicates** collapse into indistinguishable `(ProductRelated=1, Duration=0, Bounce=0.2, Exit=0.2)` rows.
- **How It Will Be Implemented:**
  1. Instrument client-side `navigator.sendBeacon()` / `visibilitychange` heartbeat pings every 5 seconds on product pages so final-page dwell time is measured even on single-page exits.
  2. Join server-side lookup tables mapping `TrafficType` / `VisitorType='Other'` / `Region` IDs to human-readable acquisition tags (organic search, paid social, email, direct) and add basket-level context (`cart_item_count`, `distinct_products_viewed`, `device_type`).
- **Expected Benefit:** Resolves the `717` zero-duration ambiguity, differentiates genuine 1-second bounces from long-dwell single-page product reads (reducing false negatives among duplicate/zero-duration rows), and improves segment explainability for marketing teams.
- **Validation Metric / Experiment:** Measure reduction in `ProductRelated > 0 & Duration == 0` rate (target: from **5.82%** down to **< 1.0%**), and run an ablation experiment comparing classification **PR-AUC** and **Recall on single-page/low-page sessions** before vs. after adding beacon-measured dwell time and explicit channel metadata.
