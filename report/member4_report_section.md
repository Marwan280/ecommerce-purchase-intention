# Purchase classification

## Method

The experiment used the shared UCI dataset and the fixed stratified split from `configs/base.yaml` with seed 42. The 12,205 cleaned sessions were split into 8,543 for training, 1,831 for validation and 1,831 for testing. The respective purchase counts were 1,336, 286 and 286, about 15.6% in each partition. The pipelines take the 16 ordered Flask input fields and exclude `PageValues`.

Five-fold stratified grid search on the training rows compared Logistic Regression, Decision Tree and Random Forest with both unweighted and balanced class weights. Preprocessing was fitted within each training fold. Average precision was both the search metric and the PR-AUC convention.

The full-feature classifier was selected by validation average precision, with ROC-AUC and F1 as tie-breakers. Tuned cutoffs maximized validation F1, with ties resolved by precision and then the higher cutoff. The untuned Logistic Regression is shown at both its default cutoff of 0.50 and the cutoff of 0.20 selected by [Member 2](member2_baseline.md). The cutoffs were fixed before test evaluation.

The raw CSV SHA-256 is `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`. The run used Python 3.12.10, scikit-learn 1.8.0, pandas 3.1.2 and NumPy 2.5.5.

## Validation comparison

| Model | Cutoff | ROC-AUC | Average precision | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression, default | 0.5000 | 0.7557 | 0.3405 | 0.4688 | 0.0524 | 0.0943 | 1,528 | 17 | 271 | 15 |
| Logistic Regression, Member 2 | 0.2000 | 0.7557 | 0.3405 | 0.3064 | 0.6503 | 0.4166 | 1,124 | 421 | 100 | 186 |
| Tuned Logistic Regression | 0.2027 | 0.7551 | 0.3428 | 0.3105 | 0.6503 | 0.4203 | 1,132 | 413 | 100 | 186 |
| Tuned Decision Tree | 0.2652 | 0.7419 | 0.3117 | 0.3278 | 0.4860 | 0.3915 | 1,260 | 285 | 147 | 139 |
| Tuned Random Forest | 0.2047 | 0.7838 | 0.3793 | 0.3280 | 0.6469 | 0.4353 | 1,166 | 379 | 101 | 185 |

Random Forest was selected with 200 trees, maximum depth 12, minimum leaf size 1 and no class weighting. Its best unweighted mean training-fold average precision was 0.3910. Its best balanced candidate scored 0.3901, so the search favored the unweighted candidate by a small margin.

## Held-out test

| Model | Cutoff | ROC-AUC | Average precision | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression, Member 2 | 0.2000 | 0.7501 | 0.3297 | 0.2967 | 0.6049 | 0.3982 | 1,135 | 410 | 113 | 173 |
| Selected Random Forest | 0.2047 | 0.7689 | 0.3738 | 0.3103 | 0.6294 | 0.4157 | 1,145 | 400 | 106 | 180 |

The selected model detected seven more purchase sessions and produced ten fewer false purchase predictions than the baseline on this split.

## Errors and tree feature importance

On validation, the Decision Tree produced the fewest false purchase predictions among the three tuned classifiers and missed the most buyers. Compared with the Member 2 cutoff, the Random Forest removed 42 false positives and missed one additional purchase. For all three tuned classifiers, false positives had a higher median product-page count than false negatives. For the Random Forest the medians were 34 and 22 pages. High product-page activity can occur in sessions without a purchase. The generated `validation_errors_by_model.csv` contains the source row, probability and error type for individual examples.

Permutation importance measures the change in validation average precision when one raw field is shuffled. The Decision Tree relied most on `ExitRates` (mean decrease 0.0730), `Month` (0.0526) and `ProductRelated` (0.0264). The Random Forest relied most on `ProductRelated_Duration` (0.0655), `Month` (0.0524) and `ProductRelated` (0.0353). These measurements describe model behavior on this split. Related inputs can share predictive information.

## Full and selected features

The validation-only comparison used the same Random Forest hyperparameters, preprocessing definition and shared partitions in both runs. Member 5's median-importance selector was fitted after preprocessing on training rows. The counts below refer to transformed features. Each cutoff maximized F1 on validation.

| Feature set | Features | Cutoff | ROC-AUC | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 79 | 0.2047 | 0.7838 | 0.3793 | 0.3280 | 0.6469 | 0.4353 |
| Selected | 40 | 0.2085 | 0.7847 | 0.3823 | 0.3358 | 0.6399 | 0.4404 |

Feature selection reduced the transformed inputs by 39 and increased validation average precision by about 0.0030, with slightly lower recall. The difference comes from one validation split. The handoff uses the original full-feature Random Forest with the reported held-out test evaluation. The selected-feature candidate warrants a fresh holdout comparison before changing the app model.

## Limitations and future work

The purchase probabilities have been checked for predictive performance and still need calibration assessment. Fit a sigmoid calibrator with stratified cross-validation on training data, then compare the reliability curves and Brier scores of calibrated and uncalibrated models on a fresh holdout. Better calibration would help the app communicate what a displayed probability means.

## Reproduction and app handoff

Set up the UCI CSV and developer dependencies from the project README. Run the classification experiment from the repository root.

```powershell
python -m src.run_member4_classification --jobs 6
python -m unittest discover -s tests -v
```

With Member 5's selector available, add `--compare-selected` to reproduce the full and selected feature comparison. The reported comparison used the selector in [PR #6](https://github.com/Marwan280/ecommerce-purchase-intention/pull/6) at commit `9abc3be`.

The [comparison notebook](../notebooks/04_classifier_comparison.ipynb) displays the generated results in `experiments/local/member4/`. `cv_search_results.csv` records the grids and training-fold scores. `tree_feature_importance.csv` contains both trees' importance scores, and `model_metadata.json` contains the fitted feature order, environment, checksum and exact cutoff.

Member 6 can load `artifacts/purchase_pipeline.joblib` with `src.predict.load_pipeline` and call `src.predict.predict_purchase` with the validated session. The returned value estimates the probability that `Revenue` is `True`. The [shared example](../app/example_session.json) returns `0.0646403970`, which Flask displays as `6.5%`. Its prediction is negative at the stored cutoff of `0.20471045348366396`.
