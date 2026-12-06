# Member 2 – Logistic Regression Baseline Results

## Original Baseline (Threshold = 0.5)

The Logistic Regression baseline was trained using the agreed preprocessing pipeline and training split.

### Validation Metrics

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7557 |
| PR-AUC | 0.3405 |
| Precision | 0.4688 |
| Recall | 0.0524 |
| F1-score | 0.0943 |

### Confusion Matrix

```text
[[1528   17]
 [ 271   15]]
```

- True Negatives (TN): 1528
- False Positives (FP): 17
- False Negatives (FN): 271
- True Positives (TP): 15

### Initial Observation

At the default threshold of 0.5, the model detects only 15 out of 286 actual purchase sessions. Its recall is very low (5.24%), meaning it misses most actual purchases.

These results are saved as the original baseline reference and will be used to compare future threshold adjustments and model improvements.

**Important:** These are validation results, not final test results.
------------------------------------------------------------------------------------------------------------------------------
## Threshold Analysis – Validation Set

Five classification thresholds were evaluated using validation probabilities.

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.5 | 0.4688 | 0.0524 | 0.0943 |
| 0.4 | 0.4393 | 0.1643 | 0.2392 |
| 0.3 | 0.3810 | 0.3636 | 0.3721 |
| 0.2 | 0.3064 | 0.6503 | 0.4166 |
| 0.1 | 0.2308 | 0.8636 | 0.3643 |

### Findings

- Threshold 0.2 achieved the highest F1-score among the tested thresholds (0.4166).
- Recall increased from 5.24% at threshold 0.5 to 65.03% at threshold 0.2.
- Lower thresholds increase recall but reduce precision, resulting in more false positives.

### Selected Threshold – Validation Results (0.20)

Threshold 0.20 was selected based on the highest F1-score among the tested validation thresholds.

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7557 |
| PR-AUC | 0.3405 |
| Precision | 0.3064 |
| Recall | 0.6503 |
| F1-score | 0.4166 |

**Confusion Matrix:**

```text
[[1124  421]
 [ 100  186]]
```

### Current Decision

Threshold 0.20 is selected as the candidate threshold based on validation results only. The untouched test set is used for final evaluation.

---

## Error Analysis – Validation Set

Error analysis was performed using the selected threshold of 0.20.

### Error Counts

| Error Type | Count |
|---|---:|
| False Positives | 421 |
| False Negatives | 100 |
| Total Errors | 521 |

### Observations

- False positives include sessions with considerable product browsing activity that did not result in a purchase.
- False negatives include actual purchase sessions that received low predicted purchase probabilities.
- Several displayed false-negative examples belong to Returning Visitors. This observation requires further investigation before drawing conclusions.

### Limitation

The model does not perfectly distinguish between browsing activity and actual purchase intent. A low threshold improves recall but increases false positives.

These observations are based on validation data and do not establish causal relationships.
------------------------------------------------------------------------------------------------------------------------------
## Actionable Business Insights

### 1. Improve Product Browsing Experience

Sessions with higher ProductRelated_Duration showed higher purchase conversion rates. The conversion rate increased from 4.64% in the lowest duration group to 23.68% in the highest group.

**Recommendation:** Improve product information, navigation, and product recommendations to encourage meaningful product exploration.

### 2. Optimize Marketing Campaign Timing

November recorded the highest monthly purchase conversion rate at 25.35%, while February recorded the lowest at 1.63%.

**Recommendation:** Analyze successful November campaigns and customer behavior to identify strategies that could improve conversion during weaker months. Consider the smaller February sample when interpreting its result.

### Conclusion

These insights identify associations in the dataset, not proven causes of purchasing behavior. Further experiments are needed before applying business changes.
------------------------------------------------------------------------------------------------------------------------------
## Final Test Evaluation

The final evaluation was performed on the untouched test set after selecting threshold 0.2 using validation results.

### Overall Metrics

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7501 |
| PR-AUC | 0.3297 |

### Results at Different Thresholds

| Metric | Threshold 0.5 | Threshold 0.2 |
|---|---:|---:|
| Precision | 0.4571 | 0.2967 |
| Recall | 0.0559 | 0.6049 |
| F1-score | 0.0997 | 0.3982 |

### Confusion Matrix – Threshold 0.2

```text
[[1135  410]
 [ 113  173]]
```

- True Negatives: 1135
- False Positives: 410
- False Negatives: 113
- True Positives: 173

### Conclusion

The selected threshold of 0.2 achieved a test F1-score of 0.3982 and recall of 60.49%.

The results show a substantial improvement in purchase detection compared with the default threshold of 0.5, but this comes with lower precision and more false positives.

The test results are reasonably close to the validation results, providing an indication of consistent performance on unseen data.
------------------------------------------------------------------------------------------------------------------------------
---

## Reproducibility

- Dataset: `data/raw/online_shoppers_intention.csv`
- Random seed: 42
- Training split: 70%
- Validation split: 15%
- Test split: 15%
- Selected threshold: 0.20
- Preprocessing is fitted on the training set only.
- PageValues is excluded from Member 2 input features.

### Run Commands

```powershell
python -m src.member2_baseline
python -m pytest
```

## Handoff to Member 4

Member 4 can reproduce the selected-threshold evaluation using:

```python
evaluate_baseline(model, X, y, rows, threshold=0.20)
```

The function returns ROC-AUC, PR-AUC, Precision, Recall, F1-score, and the confusion matrix.

Use the same dataset, preprocessing pipeline, and configured data split for consistent results.