"""Load packaged scoring artifacts and verify their matching metadata."""

from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path

from src.config import repo_path
from src.predict import load_pipeline


RELEASE_DIR = repo_path("artifacts/release")
METADATA_FILES = {
    "probability": "purchase_metadata.json",
    "segment": "segment_profiles.json",
}


def scoring_artifact(config_path: str) -> Path:
    """Prefer the reviewed release, with support for local development artifacts."""
    local_path = repo_path(config_path)
    packaged = RELEASE_DIR / local_path.name
    return packaged if packaged.is_file() else local_path


@lru_cache(maxsize=2)
def _load_release(name: str, path: Path):
    metadata_path = RELEASE_DIR / METADATA_FILES[name]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if name == "probability":
        expected_hash = metadata["artifact_sha256"]
        cutoff = metadata["threshold"]
        if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)) or not 0 <= cutoff <= 1:
            raise ValueError("Invalid purchase cutoff in the release metadata.")
    else:
        expected_hash = metadata["run_metadata"]["pipeline_sha256"]

    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != expected_hash:
            raise ValueError("Scoring artifact checksum does not match its release metadata.")
    return load_pipeline(path), metadata


def open_scoring_model(name: str, path: Path):
    if path.parent == RELEASE_DIR:
        return _load_release(name, path)
    return load_pipeline(path), None
