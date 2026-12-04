"""Member 5: K-Means session segmentation, evaluation, profiling, and artifact export."""

from collections.abc import Mapping
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from src.config import load_config, repo_path
from src.data import SESSION_COLUMNS, session_frame
from src.preprocessing import build_preprocessor, load_and_clean_data, split_indices


def build_kmeans_candidates(config: Mapping) -> dict[int, KMeans]:
    """Return unfitted K-Means estimators for each candidate k in config."""
    seg = config["segmentation"]
    seed = config["experiment_seed"]
    return {
        int(k): KMeans(n_clusters=int(k), n_init=seg["n_init"], random_state=seed)
        for k in seg["candidate_k"]
    }


def assign_segment(pipeline: Pipeline, session: Mapping[str, object]) -> int:
    """Assign a single validated session to its integer cluster ID."""
    frame = session_frame(session)
    return int(pipeline.predict(frame)[0])


def evaluate_kmeans_candidates(
    X_train: pd.DataFrame, config: Mapping
) -> tuple[pd.DataFrame, dict[int, Pipeline]]:
    """Fit train-only preprocessing + K-Means for each candidate k and compute metrics."""
    settings = config["preprocessing"]
    candidates = build_kmeans_candidates(config)
    results = []
    fitted_pipelines: dict[int, Pipeline] = {}

    for k, kmeans in candidates.items():
        preprocessor = build_preprocessor(
            scale_numeric=True,
            scaler_type=settings["scaler_type"],
            log_transform_skewed=settings["log_transform_skewed"],
        )
        pipeline = Pipeline([("preprocessing", preprocessor), ("model", kmeans)])
        pipeline.fit(X_train)

        X_transformed = pipeline.named_steps["preprocessing"].transform(X_train)
        labels = pipeline.named_steps["model"].labels_
        inertia = float(pipeline.named_steps["model"].inertia_)
        sil = float(silhouette_score(X_transformed, labels))

        counts = pd.Series(labels).value_counts().sort_index()
        min_share = float(counts.min() / len(labels))
        max_share = float(counts.max() / len(labels))

        results.append(
            {
                "k": k,
                "inertia": round(inertia, 2),
                "silhouette_score": round(sil, 4),
                "min_cluster_share": round(min_share, 4),
                "max_cluster_share": round(max_share, 4),
            }
        )
        fitted_pipelines[k] = pipeline

    return pd.DataFrame(results), fitted_pipelines


def profile_segments(
    sessions: pd.DataFrame,
    row_ids: list[int],
    pipeline: Pipeline,
    target_col: str = "Revenue",
) -> pd.DataFrame:
    """Assign clusters and join Revenue post-hoc by source_row ID to profile segments."""
    subset = sessions.loc[row_ids].copy()
    subset["cluster"] = pipeline.predict(subset.loc[:, list(SESSION_COLUMNS)])

    summary = (
        subset.groupby("cluster")
        .agg(
            sessions=("cluster", "size"),
            conversion_rate=(target_col, "mean"),
            median_product_pages=("ProductRelated", "median"),
            median_product_duration=("ProductRelated_Duration", "median"),
            median_bounce_rate=("BounceRates", "median"),
            median_exit_rate=("ExitRates", "median"),
            returning_visitor_rate=("VisitorType", lambda s: (s == "Returning_Visitor").mean()),
            weekend_rate=("Weekend", "mean"),
        )
        .reset_index()
    )
    summary["session_share"] = summary["sessions"] / len(subset)
    return summary.sort_values("conversion_rate", ascending=False).reset_index(drop=True)


def run_segmentation_workflow(chosen_k: int | None = None) -> dict:
    """Run full Member 5 K-Means workflow, save pipeline artifact and profiles JSON."""
    config = load_config()
    sessions = load_and_clean_data(config)
    rows = split_indices(sessions, config)
    target = config["dataset"]["target"]

    X_train = sessions.loc[rows["train"], list(SESSION_COLUMNS)]
    metrics_df, fitted_pipelines = evaluate_kmeans_candidates(X_train, config)

    if chosen_k is None:
        best_row = metrics_df.sort_values("silhouette_score", ascending=False).iloc[0]
        chosen_k = int(best_row["k"])

    best_pipeline = fitted_pipelines[chosen_k]
    train_profiles = profile_segments(sessions, rows["train"], best_pipeline, target)
    val_profiles = profile_segments(sessions, rows["validation"], best_pipeline, target)

    # Save fitted pipeline artifact for Flask app (Member 6)
    artifact_path = repo_path(config["artifacts"]["segment_pipeline"])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifact_path)

    # Save segment profiles JSON for Member 6 & Member 1 (Bonus Assistant)
    profiles_path = artifact_path.parent / "segment_profiles.json"
    profiles_payload = {
        "chosen_k": chosen_k,
        "candidate_metrics": metrics_df.to_dict(orient="records"),
        "train_profiles": train_profiles.round(4).to_dict(orient="records"),
        "validation_profiles": val_profiles.round(4).to_dict(orient="records"),
    }
    profiles_path.write_text(json.dumps(profiles_payload, indent=2), encoding="utf-8")

    return {
        "chosen_k": chosen_k,
        "metrics": metrics_df,
        "train_profiles": train_profiles,
        "validation_profiles": val_profiles,
        "artifact_path": str(artifact_path),
        "profiles_path": str(profiles_path),
    }


if __name__ == "__main__":
    output = run_segmentation_workflow()
    print("=== K-Means Candidate Evaluation (Train) ===")
    print(output["metrics"].to_string(index=False))
    print(f"\nSelected k = {output['chosen_k']}")
    print("\n=== Segment Profiles (Train, Revenue Joined Post-Hoc) ===")
    print(output["train_profiles"].round(4).to_string(index=False))
    print("\n=== Segment Profiles (Validation, Revenue Joined Post-Hoc) ===")
    print(output["validation_profiles"].round(4).to_string(index=False))
    print(f"\nSaved pipeline to: {output['artifact_path']}")
    print(f"Saved profiles to: {output['profiles_path']}")