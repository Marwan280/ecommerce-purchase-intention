"""Member 5 entry points for K-Means experiments and session assignment."""

from collections.abc import Mapping

from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline

from src.data import session_frame


def build_kmeans_candidates(config: Mapping) -> dict[int, KMeans]:
    settings = config["segmentation"]
    return {
        k: KMeans(n_clusters=k, n_init=settings["n_init"], random_state=config["experiment_seed"])
        for k in settings["candidate_k"]
    }


def assign_segment(pipeline: Pipeline, session: Mapping[str, object]) -> int:
    """Return the cluster ID whose profile belongs to this pipeline version."""
    return int(pipeline.predict(session_frame(session))[0])
