# Purchase classification

## Method

The run used the shared cleaned UCI dataset and the fixed stratified split with seed 42. There were 8,543 training sessions, 1,831 validation sessions and 1,831 test sessions. The classifiers received the 16 ordered Flask input fields. Preprocessing was fitted within each stratified training fold. Five-fold grid search compared Logistic Regression, Decision Tree and Random Forest, including unweighted and balanced class weights. Average precision was the search metric and the PR-AUC convention.

The model was selected by validation average precision, with ROC-AUC and F1 as tie-breakers. Cutoffs maximized validation F1, with ties resolved by precision and then by the higher cutoff. The untuned Logistic Regression reference used the original settings and a cutoff of 0.50.

## Validation results

| Model | Cutoff | ROC-AUC | Average precision | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untuned Logistic Regression | 0.5000 | 0.7557 | 0.3405 | 0.4688 | 0.0524 | 0.0943 |
| Tuned Logistic Regression | 0.2027 | 0.7551 | 0.3428 | 0.3105 | 0.6503 | 0.4203 |
| Tuned Decision Tree | 0.2652 | 0.7419 | 0.3117 | 0.3278 | 0.4860 | 0.3915 |
| Tuned Random Forest | 0.2047 | 0.7838 | 0.3793 | 0.3280 | 0.6469 | 0.4353 |

Random Forest was selected with 200 trees, maximum depth 12, minimum leaf size 1 and no class weighting. Its best unweighted training CV average precision was 0.3910. The best balanced candidate scored 0.3901. The small gap favors the unweighted candidate for this run. The untuned baseline and tuned models use different cutoffs, so interpret their precision, recall and F1 at the listed cutoffs.

## Held-out test

The selected Random Forest scored **0.7689 ROC-AUC** and **0.3738 average precision**. At the locked cutoff of 0.2047, precision was **0.3103**, recall was **0.6294** and F1 was **0.4157**.

| Actual outcome | Predicted no purchase | Predicted purchase |
| --- | ---: | ---: |
| No purchase | 1,145 | 400 |
| Purchase | 106 | 180 |

## Errors and limitations

The validation error analysis found 379 false positives and 101 false negatives. False positives had a median of 34 product pages and false negatives had a median of 22. The selected model can assign higher purchase scores to sessions with substantial browsing that end without a purchase. Consider the cost of false positives when deciding how to act on those scores.

Permuting product browsing duration reduced validation average precision by 0.0655 on average, followed by month at 0.0524 and product page count at 0.0353. These are measures of model reliance. Availability and definitions of session features determine which inputs can be used in a live setting. The probabilities should be assessed for calibration before using them as risk estimates for business decisions.

## App handoff and reproduction

Run `python -m src.run_member4_classification --jobs 6` from the repository root after setting up the UCI CSV and developer dependencies. Use [the comparison notebook](../notebooks/04_classifier_comparison.ipynb) to display the generated tables and plots. The output directory is `experiments/local/member4/`.

The fitted file is `artifacts/purchase_pipeline.joblib`. The matching `model_metadata.json` contains the file checksum, fitted field order, environment versions, exact threshold and expected result. The [shared example](../app/example_session.json) returns probability `0.0646403970` and a negative label at the selected cutoff. The Flask result panel displays the probability as `6.5%`.
