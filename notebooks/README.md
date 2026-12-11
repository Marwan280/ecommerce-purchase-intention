# Reproducible notebooks

Install the developer dependencies, place the [shared UCI CSV](../data/README.md) in data/raw, and start Jupyter from the repository root. The notebooks use the shared split declared in [configs/base.yaml](../configs/base.yaml).

| Notebook | Evidence |
| --- | --- |
| [Dataset audit and exploratory analysis](01_member1_data_audit_eda.ipynb) | Source quality checks, class distribution, browsing patterns and interpretation. |
| [Purchase behavior](member2_eda.ipynb) | Conversion by traffic, month, visitor type, browsing duration and weekend status. Reproduce the [Logistic Regression baseline](../report/member2_baseline.md) with python -m src.member2_baseline. |
| [Preprocessing and feature engineering](preprocessing.ipynb) | Cleaning, stratified partitions, training-only fitting, feature order and export checks. |
| [Classifier comparison](04_classifier_comparison.ipynb) | Run python -m src.run_member4_classification first to generate tuning, validation and held-out results. See the [classification report](../report/member4_report_section.md) for the optional feature-selection comparison. |
| [Segmentation and feature selection](05_kmeans_segmentation_feature_selection.ipynb) | K-Means candidate evaluation, validation segment profiles and full versus selected feature comparisons. |
