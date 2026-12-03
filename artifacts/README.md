# Fitted artifacts

Local fitted files are ignored. Member 4 supplies `purchase_pipeline.joblib` and Member 5 supplies `segment_pipeline.joblib` at the paths in `configs/base.yaml`. Both artifacts contain the fitted preprocessing and model as one scikit-learn pipeline trained on a DataFrame with `SESSION_COLUMNS` in order. Load only team-produced files. In the release handoff, include dependency versions, checksums, schema order, run/data versions, the classifier threshold and cutoff rationale, and the segment profile table keyed by cluster ID. The table should include names, counts, behavior summaries and post-assignment purchase rates.

Member 6 provisions the reviewed artifacts with the release environment before launching the public app. Re-run the same example sessions in development and in the app, compare probabilities and segment IDs, and verify that the charts and segment labels use matching run versions.
