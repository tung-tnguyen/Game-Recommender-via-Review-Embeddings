"""Generate review, tag, and combined game embeddings without fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import MultiLabelBinarizer, normalize

from src.utils.logging import get_logger


LOGGER = get_logger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    """Load YAML configuration."""
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def weighted_game_embeddings(
    reviews: pd.DataFrame,
    review_embeddings: np.ndarray,
    tier_weights: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate review vectors into one normalized vector per game."""
    weighted = reviews[["appid", "representation_tier"]].copy()
    weighted["weight"] = weighted["representation_tier"].map(tier_weights).fillna(0.0)
    appids = np.sort(weighted["appid"].astype(int).unique())
    game_embeddings: list[np.ndarray] = []

    for appid in appids:
        mask = weighted["appid"].astype(int).eq(appid).to_numpy()
        weights = weighted.loc[mask, "weight"].to_numpy(dtype=np.float32)
        if weights.sum() <= 0:
            raise ValueError(f"Review weights sum to zero for appid={appid}")
        game_embeddings.append(np.average(review_embeddings[mask], axis=0, weights=weights))

    matrix = normalize(np.vstack(game_embeddings), norm="l2").astype(np.float32)
    return appids, matrix


def build_tag_embeddings(
    tags: pd.DataFrame,
    appids: np.ndarray,
    included_sources: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized TF-IDF-style vectors from discrete game tags."""
    selected_tags = tags[tags["source"].isin(included_sources)].copy()
    selected_tags["tag_key"] = selected_tags["tag"].astype(str).str.strip().str.casefold()
    tags_by_game = selected_tags.groupby("appid")["tag_key"].agg(lambda values: sorted(set(values)))
    tag_lists = [tags_by_game.get(appid, []) for appid in appids]

    encoder = MultiLabelBinarizer(sparse_output=True)
    binary = encoder.fit_transform(tag_lists).astype(np.float32)
    document_frequency = np.asarray((binary > 0).sum(axis=0)).ravel()
    inverse_document_frequency = np.log((1 + len(appids)) / (1 + document_frequency)) + 1
    tfidf = binary.multiply(inverse_document_frequency)
    normalized = normalize(tfidf, norm="l2").astype(np.float32)
    return encoder.classes_, normalized.toarray()


def combine_embeddings(
    review_embeddings: np.ndarray,
    tag_embeddings: np.ndarray,
    review_weight: float,
) -> np.ndarray:
    """Concatenate normalized modalities so dot product is a weighted similarity."""
    if not 0 <= review_weight <= 1:
        raise ValueError("review_weight must be between 0 and 1")
    tag_weight = 1 - review_weight
    combined = np.hstack(
        [
            np.sqrt(review_weight) * review_embeddings,
            np.sqrt(tag_weight) * tag_embeddings,
        ]
    )
    return normalize(combined, norm="l2").astype(np.float32)


def save_dense_embeddings(path: Path, appids: np.ndarray, embeddings: np.ndarray) -> None:
    """Save aligned app IDs and dense vectors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, appids=appids, embeddings=embeddings)


def build_baselines(args: argparse.Namespace) -> None:
    """Generate all non-trained content baseline artifacts."""
    config = load_config(args.config)
    baseline_config = config.get("baseline", {})
    model_name = config.get("model", {}).get(
        "base_model_name", "sentence-transformers/all-MiniLM-L6-v2"
    )
    artifact_dir = Path(baseline_config.get("artifact_dir", "models/artifacts/baseline"))
    tier_weights = {
        str(tier): float(weight)
        for tier, weight in baseline_config.get("tier_weights", {"A": 1.0, "B": 0.7, "C": 0.3}).items()
    }
    review_weight = float(baseline_config.get("combined_review_weight", 0.7))
    included_tag_sources = baseline_config.get("tag_sources", ["steamspy", "genre"])

    reviews = pd.read_parquet(args.reviews)
    reviews = reviews[reviews["selected_for_representation"]].reset_index(drop=True)
    games = pd.read_parquet(args.games)
    tags = pd.read_parquet(args.tags)
    if reviews.empty:
        raise ValueError("No selected representation reviews were found")

    LOGGER.info("Loading base encoder %s", model_name)
    model = SentenceTransformer(
        model_name,
        device=str(baseline_config.get("device", "cpu")),
        local_files_only=bool(baseline_config.get("local_files_only", False)),
    )
    model.max_seq_length = int(baseline_config.get("max_seq_length", 256))
    review_vectors = model.encode(
        reviews["review"].tolist(),
        batch_size=int(baseline_config.get("batch_size", 64)),
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    appids, game_review_vectors = weighted_game_embeddings(reviews, review_vectors, tier_weights)
    tag_names, game_tag_vectors = build_tag_embeddings(tags, appids, included_tag_sources)
    combined_vectors = combine_embeddings(game_review_vectors, game_tag_vectors, review_weight)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        artifact_dir / "review_embeddings.npz",
        recommendationids=reviews["recommendationid"].astype(str).to_numpy(),
        appids=reviews["appid"].astype(int).to_numpy(),
        tiers=reviews["representation_tier"].astype(str).to_numpy(),
        embeddings=review_vectors,
    )
    save_dense_embeddings(artifact_dir / "game_review_embeddings.npz", appids, game_review_vectors)
    save_dense_embeddings(artifact_dir / "game_tag_embeddings.npz", appids, game_tag_vectors)
    save_dense_embeddings(artifact_dir / "game_combined_embeddings.npz", appids, combined_vectors)
    np.save(artifact_dir / "tag_vocabulary.npy", tag_names)

    game_lookup = games.set_index("appid")["name"].to_dict()
    metadata = {
        "model_name": model_name,
        "max_seq_length": model.max_seq_length,
        "review_count": len(reviews),
        "game_count": len(appids),
        "review_embedding_dimension": int(game_review_vectors.shape[1]),
        "tag_embedding_dimension": int(game_tag_vectors.shape[1]),
        "combined_embedding_dimension": int(combined_vectors.shape[1]),
        "tier_weights": tier_weights,
        "combined_review_weight": review_weight,
        "combined_tag_weight": 1 - review_weight,
        "tag_sources": included_tag_sources,
        "games": {str(appid): game_lookup.get(appid, "Unknown") for appid in appids},
    }
    with (artifact_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    LOGGER.info("Wrote baseline artifacts for %s games to %s", len(appids), artifact_dir)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/training.yaml"))
    parser.add_argument("--reviews", type=Path, default=Path("data/processed/reviews.parquet"))
    parser.add_argument("--games", type=Path, default=Path("data/processed/games.parquet"))
    parser.add_argument("--tags", type=Path, default=Path("data/processed/game_tags.parquet"))
    return parser.parse_args()


def main() -> None:
    """Entry point for base embedding generation."""
    build_baselines(parse_args())


if __name__ == "__main__":
    main()
