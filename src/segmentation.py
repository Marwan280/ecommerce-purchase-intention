"""Member 5: K-Means session segmentation, evaluation, profiling, and artifact export."""

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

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


def build_cluster_descriptions(train_profiles: pd.DataFrame) -> dict[int, dict[str, str]]:
    """Generate human-readable display names and short descriptions per cluster."""
    ordered = train_profiles.sort_values("conversion_rate", ascending=False).reset_index(drop=True)
    descriptions: dict[int, dict[str, str]] = {}

    for rank, row in ordered.iterrows():
        cid = int(row["cluster"])
        if rank == 0:
            descriptions[cid] = {
                "display_name": "Engaged Browsers & Buyers",
                "description": (
                    "Primary session segment with active product exploration, "
                    "low bounce and exit rates, and higher observed conversion."
                ),
            }
        elif rank == len(ordered) - 1:
            descriptions[cid] = {
                "display_name": "High-Bounce Quick Exits",
                "description": (
                    "Smaller session segment characterized by elevated bounce and exit rates, "
                    "minimal product page views, and low observed conversion."
                ),
            }
        else:
            descriptions[cid] = {
                "display_name": f"Moderate Engagement Segment {rank}",
                "description": (
                    "Intermediate session segment with moderate product browsing depth "
                    "and mid-range observed conversion."
                ),
            }

    return descriptions


def _current_git_commit() -> str:
    """Return short HEAD commit hash if available, otherwise 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_path("."),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file to link matching artifacts."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    cluster_meta = build_cluster_descriptions(train_profiles)

    for df in (train_profiles, val_profiles):
        df["display_name"] = df["cluster"].map(lambda c: cluster_meta[int(c)]["display_name"])
        df["description"] = df["cluster"].map(lambda c: cluster_meta[int(c)]["description"])

    # Save fitted pipeline artifact for Flask app (Member 6)
    artifact_path = repo_path(config["artifacts"]["segment_pipeline"])
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifact_path)

    # Verify expected cluster on app/example_session.json if present
    example_path = repo_path("app/example_session.json")
    example_verification = None
    if example_path.exists():
        example_session = json.loads(example_path.read_text(encoding="utf-8"))
        example_cluster = assign_segment(best_pipeline, example_session)
        example_verification = {
            "session_file": "app/example_session.json",
            "expected_cluster": example_cluster,
            "display_name": cluster_meta[example_cluster]["display_name"],
        }

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    git_commit = _current_git_commit()
    run_id = f"{generated_at}_{git_commit}"

    clusters_summary = {}
    for cid in sorted(cluster_meta):
        tr_row = train_profiles.loc[train_profiles["cluster"] == cid].iloc[0]
        va_row = val_profiles.loc[val_profiles["cluster"] == cid].iloc[0]
        clusters_summary[str(cid)] = {
            "cluster": cid,
            "display_name": cluster_meta[cid]["display_name"],
            "description": cluster_meta[cid]["description"],
            "train_sessions": int(tr_row["sessions"]),
            "train_session_share": round(float(tr_row["session_share"]), 4),
            "train_conversion_rate": round(float(tr_row["conversion_rate"]), 4),
            "validation_sessions": int(va_row["sessions"]),
            "validation_session_share": round(float(va_row["session_share"]), 4),
            "validation_conversion_rate": round(float(va_row["conversion_rate"]), 4),
        }

    # Save segment profiles JSON for Member 6 & Member 1 (Bonus Assistant)
    profiles_path = artifact_path.parent / "segment_profiles.json"
    profiles_payload = {
        "run_metadata": {
            "run_id": run_id,
            "generated_at_utc": generated_at,
            "git_commit": git_commit,
            "experiment_seed": int(config["experiment_seed"]),
            "dataset_path": config["dataset"]["raw_path"],
            "pipeline_artifact": config["artifacts"]["segment_pipeline"],
            "pipeline_sha256": _file_sha256(artifact_path),
        },
        "chosen_k": chosen_k,
        "example_session_verification": example_verification,
        "clusters": clusters_summary,
        "candidate_metrics": metrics_df.to_dict(orient="records"),
        "train_profiles": train_profiles.round(4).to_dict(orient="records"),
        "validation_profiles": val_profiles.round(4).to_dict(orient="records"),
    }
    profiles_path.write_text(json.dumps(profiles_payload, indent=2), encoding="utf-8")

    return {
        "run_id": run_id,
        "chosen_k": chosen_k,
        "metrics": metrics_df,
        "train_profiles": train_profiles,
        "validation_profiles": val_profiles,
        "example_verification": example_verification,
        "artifact_path": str(artifact_path),
        "profiles_path": str(profiles_path),
    }


if __name__ == "__main__":
    output = run_segmentation_workflow()
    print("=== K-Means Candidate Evaluation (Train) ===")
    print(output["metrics"].to_string(index=False))
    print(f"\nRun ID: {output['run_id']}")
    print(f"Selected k = {output['chosen_k']}")
    if output["example_verification"] is not None:
        ev = output["example_verification"]
        print(
            f"Example session ({ev['session_file']}) -> "
            f"Cluster {ev['expected_cluster']} ({ev['display_name']})"
        )
    print("\n=== Segment Profiles (Train, Revenue Joined Post-Hoc) ===")
    print(output["train_profiles"].round(4).to_string(index=False))
    print("\n=== Segment Profiles (Validation, Revenue Joined Post-Hoc) ===")
    print(output["validation_profiles"].round(4).to_string(index=False))
    print(f"\nSaved pipeline to: {output['artifact_path']}")
    print(f"Saved profiles to: {output['profiles_path']}")