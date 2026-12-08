"""Clean raw Steam data into model-ready tables."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.utils.logging import get_logger


LOGGER = get_logger(__name__)
WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
CHECKBOX_PATTERN = re.compile(r"[\u2610\u2611]")
TEMPLATE_SECTION_PATTERN = re.compile(r"---\s*\{[^}]+\}\s*---", re.IGNORECASE)


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def parse_python_list(value: Any) -> list[str]:
    """Parse list-like strings written by the raw collector."""
    if value is None or pd.isna(value) or value == "":
        return []
    if isinstance(value, list):
        return [str(item) for item in value if item]
    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed if item]


def parse_bool(value: Any) -> bool | None:
    """Parse booleans from CSV strings."""
    if value is None or pd.isna(value) or value == "":
        return None
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def parse_steamspy(path: Path) -> pd.DataFrame:
    """Load SteamSpy JSONL metadata."""
    if not path.exists():
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    if not records:
        return pd.DataFrame()
    return pd.DataFrame.from_records(records)


def normalize_reviews(reviews: pd.DataFrame) -> pd.DataFrame:
    """Clean review-level fields."""
    if reviews.empty:
        return reviews

    cleaned = reviews.copy()
    cleaned["appid"] = pd.to_numeric(cleaned["appid"], errors="coerce").astype("Int64")
    cleaned["review"] = cleaned["review"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    cleaned["voted_up"] = cleaned["voted_up"].map(parse_bool)

    numeric_columns = [
        "playtime_at_review",
        "playtime_forever",
        "timestamp_created",
        "timestamp_updated",
        "votes_funny",
        "votes_up",
        "weighted_vote_score",
    ]
    for column in numeric_columns:
        if column in cleaned:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned[cleaned["appid"].notna()]
    cleaned = cleaned[cleaned["review"].str.len() > 0]
    cleaned = cleaned.drop_duplicates(subset=["recommendationid"])
    return cleaned.reset_index(drop=True)


def add_review_quality_features(reviews: pd.DataFrame) -> pd.DataFrame:
    """Add simple review quality features for filtering low-information text."""
    if reviews.empty:
        return reviews

    scored = reviews.copy()
    scored["char_count"] = scored["review"].str.len()
    scored["word_count"] = scored["review"].map(lambda text: len(WORD_PATTERN.findall(text)))
    scored["unique_word_ratio"] = scored["review"].map(unique_word_ratio)
    scored["alpha_ratio"] = scored["review"].map(alpha_ratio)
    scored["checkbox_marker_count"] = scored["review"].map(
        lambda text: len(CHECKBOX_PATTERN.findall(text))
    )
    scored["template_section_count"] = scored["review"].map(
        lambda text: len(TEMPLATE_SECTION_PATTERN.findall(text))
    )
    scored["has_known_template_url"] = scored["review"].str.contains(
        "steam-review-template", case=False, regex=False
    )
    return scored


def unique_word_ratio(text: str) -> float:
    """Return the share of unique words in a review."""
    words = [word.lower() for word in WORD_PATTERN.findall(text)]
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def alpha_ratio(text: str) -> float:
    """Return the share of alphabetic characters among non-space characters."""
    non_space_chars = [char for char in text if not char.isspace()]
    if not non_space_chars:
        return 0.0
    alpha_chars = sum(char.isalpha() for char in non_space_chars)
    return alpha_chars / len(non_space_chars)


def is_checkbox_template(scored: pd.DataFrame, quality_config: dict[str, Any]) -> pd.Series:
    """Identify repeated checkbox-review templates with high-precision signals."""
    min_checkbox_markers = int(quality_config.get("template_min_checkbox_markers", 8))
    min_sections = int(quality_config.get("template_min_sections", 3))
    return scored["has_known_template_url"] | (
        (scored["checkbox_marker_count"] >= min_checkbox_markers)
        & (scored["template_section_count"] >= min_sections)
    )


def filter_reviews_by_quality(reviews: pd.DataFrame, quality_config: dict[str, Any]) -> pd.DataFrame:
    """Filter reviews with configurable quality thresholds."""
    scored = add_review_quality_features(reviews)
    if scored.empty:
        return scored

    min_chars = quality_config.get("min_chars", 120)
    min_words = quality_config.get("min_words", 25)
    min_unique_word_ratio = quality_config.get("min_unique_word_ratio", 0.35)
    min_alpha_ratio = quality_config.get("min_alpha_ratio", 0.60)
    exclude_checkbox_templates = bool(quality_config.get("exclude_checkbox_templates", True))

    scored["is_checkbox_template"] = is_checkbox_template(scored, quality_config)

    scored["passes_quality_filter"] = (
        (scored["char_count"] >= min_chars)
        & (scored["word_count"] >= min_words)
        & (scored["unique_word_ratio"] >= min_unique_word_ratio)
        & (scored["alpha_ratio"] >= min_alpha_ratio)
    )
    if exclude_checkbox_templates:
        scored["passes_quality_filter"] &= ~scored["is_checkbox_template"]
    return scored[scored["passes_quality_filter"]].reset_index(drop=True)


def compile_concept_patterns(concepts: dict[str, list[str]]) -> dict[str, re.Pattern[str]]:
    """Compile aliases for each review concept into case-insensitive patterns."""
    patterns: dict[str, re.Pattern[str]] = {}
    for concept, aliases in concepts.items():
        valid_aliases = [str(alias).strip() for alias in aliases if str(alias).strip()]
        if not valid_aliases:
            continue
        alternatives = "|".join(re.escape(alias) for alias in sorted(valid_aliases, key=len, reverse=True))
        patterns[concept] = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    return patterns


def matched_concepts(text: str, patterns: dict[str, re.Pattern[str]]) -> list[str]:
    """Return distinct configured concepts mentioned in a review."""
    return [concept for concept, pattern in patterns.items() if pattern.search(text)]


def add_review_relevance_features(
    reviews: pd.DataFrame,
    relevance_config: dict[str, Any],
) -> pd.DataFrame:
    """Identify gameplay and issue concepts without treating issues as irrelevant."""
    if reviews.empty:
        return reviews

    gameplay_patterns = compile_concept_patterns(relevance_config.get("gameplay_concepts", {}))
    issue_patterns = compile_concept_patterns(relevance_config.get("issue_concepts", {}))

    scored = reviews.copy()
    gameplay_matches = scored["review"].map(lambda text: matched_concepts(text, gameplay_patterns))
    issue_matches = scored["review"].map(lambda text: matched_concepts(text, issue_patterns))

    scored["gameplay_concept_count"] = gameplay_matches.map(len)
    scored["issue_concept_count"] = issue_matches.map(len)
    scored["gameplay_concepts"] = gameplay_matches.map(json.dumps)
    scored["issue_concepts"] = issue_matches.map(json.dumps)
    scored["representation_tier"] = scored["gameplay_concept_count"].map(
        lambda count: "A" if count >= 2 else ("B" if count == 1 else "C")
    )
    capped_word_score = scored["word_count"].clip(upper=200) / 200
    scored["selection_quality_score"] = 0.6 * capped_word_score + 0.4 * scored["unique_word_ratio"]
    return scored


def select_representation_reviews(
    reviews: pd.DataFrame,
    selection_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select descriptive reviews per game while guaranteeing bounded coverage."""
    if reviews.empty:
        return reviews, reviews

    min_per_game = int(selection_config.get("min_reviews_per_game", 10))
    max_per_game = int(selection_config.get("max_reviews_per_game", 30))
    if min_per_game < 0 or max_per_game < 1 or min_per_game > max_per_game:
        raise ValueError("Review selection requires 0 <= min_reviews_per_game <= max_reviews_per_game")

    scored = reviews.copy()
    scored["selected_for_representation"] = False
    scored["selection_rank_within_game"] = pd.Series(pd.NA, index=scored.index, dtype="Int64")

    selected_indices: list[int] = []
    for _, group in scored.groupby("appid", sort=True):
        ranked = group.sort_values(
            ["gameplay_concept_count", "selection_quality_score", "recommendationid"],
            ascending=[False, False, True],
            kind="stable",
        )
        descriptive = ranked[ranked["representation_tier"].isin(["A", "B"])]
        selected = descriptive.head(max_per_game)

        if len(selected) < min_per_game:
            fallback_count = min(min_per_game - len(selected), max_per_game - len(selected))
            fallback = ranked[ranked["representation_tier"] == "C"].head(fallback_count)
            selected = pd.concat([selected, fallback])

        selected = selected.head(max_per_game)
        selected_indices.extend(selected.index.tolist())
        scored.loc[selected.index, "selection_rank_within_game"] = range(1, len(selected) + 1)

    scored.loc[selected_indices, "selected_for_representation"] = True
    selected_reviews = scored.loc[selected_indices].sort_values(
        ["appid", "selection_rank_within_game"]
    ).reset_index(drop=True)
    return scored, selected_reviews


def normalize_games(metadata: pd.DataFrame, steamspy: pd.DataFrame, review_counts: pd.DataFrame) -> pd.DataFrame:
    """Create one game-level table."""
    games = metadata.copy()
    games["appid"] = pd.to_numeric(games["appid"], errors="coerce").astype("Int64")
    games["genres"] = games["genres"].map(parse_python_list)
    games["categories"] = games["categories"].map(parse_python_list)
    games["is_free"] = games["is_free"].map(parse_bool)

    for column in ["required_age", "metacritic_score"]:
        if column in games:
            games[column] = pd.to_numeric(games[column], errors="coerce")

    if not steamspy.empty:
        steamspy_clean = steamspy.drop(columns=["steamspy_tags"], errors="ignore").copy()
        steamspy_clean["appid"] = pd.to_numeric(steamspy_clean["appid"], errors="coerce").astype("Int64")
        games = games.merge(steamspy_clean, on="appid", how="left")

    games = games.merge(review_counts, on="appid", how="left")
    games["review_count_collected"] = games["review_count_collected"].fillna(0).astype(int)
    games["positive_review_count_collected"] = games["positive_review_count_collected"].fillna(0).astype(int)
    games["negative_review_count_collected"] = games["negative_review_count_collected"].fillna(0).astype(int)

    return games.drop_duplicates(subset=["appid"]).reset_index(drop=True)


def normalize_game_tags(games: pd.DataFrame, steamspy: pd.DataFrame) -> pd.DataFrame:
    """Create long-form game-tag rows from genres, categories, and SteamSpy tags."""
    records: list[dict[str, Any]] = []

    for game in games[["appid", "genres", "categories"]].to_dict("records"):
        appid = game["appid"]
        for genre in game.get("genres", []) or []:
            records.append({"appid": appid, "tag": genre, "source": "genre", "score": None})
        for category in game.get("categories", []) or []:
            records.append({"appid": appid, "tag": category, "source": "category", "score": None})

    if not steamspy.empty and "steamspy_tags" in steamspy:
        for row in steamspy[["appid", "steamspy_tags"]].to_dict("records"):
            tags = row.get("steamspy_tags") or {}
            if isinstance(tags, str):
                try:
                    tags = ast.literal_eval(tags)
                except (SyntaxError, ValueError):
                    tags = {}
            if not isinstance(tags, dict):
                continue
            for tag, score in tags.items():
                records.append({"appid": row["appid"], "tag": tag, "source": "steamspy", "score": score})

    if not records:
        return pd.DataFrame(columns=["appid", "tag", "source", "score"])

    tags = pd.DataFrame.from_records(records)
    tags["appid"] = pd.to_numeric(tags["appid"], errors="coerce").astype("Int64")
    tags["tag"] = tags["tag"].astype(str).str.strip()
    tags = tags[(tags["appid"].notna()) & (tags["tag"].str.len() > 0)]
    return tags.drop_duplicates(subset=["appid", "tag", "source"]).reset_index(drop=True)


def build_interactions(reviews: pd.DataFrame) -> pd.DataFrame:
    """Build a simple implicit interaction table from reviewer-game pairs."""
    if reviews.empty or "steamid" not in reviews:
        return pd.DataFrame(columns=["steamid", "appid", "interaction", "voted_up", "playtime_forever"])

    interactions = reviews[["steamid", "appid", "voted_up", "playtime_forever"]].copy()
    interactions = interactions[interactions["steamid"].notna()]
    interactions["interaction"] = 1.0
    return interactions.drop_duplicates(subset=["steamid", "appid"]).reset_index(drop=True)


def write_table(df: pd.DataFrame, path: Path) -> Path:
    """Write a dataframe, falling back to CSV if parquet dependencies are unavailable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        fallback_path = path.with_suffix(".csv")
        LOGGER.warning("Parquet engine unavailable; writing %s instead", fallback_path)
        df.to_csv(fallback_path, index=False)
        return fallback_path


def preprocess(args: argparse.Namespace) -> None:
    """Run preprocessing from raw files to model-ready tables."""
    config = load_config(args.config)
    steam_config = config.get("steam", {})
    processing_config = config.get("processing", {})
    quality_config = processing_config.get("review_quality", {})
    relevance_config = processing_config.get("representation_relevance", {})
    selection_config = processing_config.get("representation_selection", {})
    output_config = config.get("outputs", {})

    metadata_path = Path(steam_config.get("metadata_path", "data/raw/steam_metadata.csv"))
    reviews_path = Path(steam_config.get("reviews_path", "data/raw/steam_reviews.csv"))
    steamspy_path = Path(steam_config.get("steamspy_path", "data/raw/steamspy_metadata.jsonl"))

    games_path = Path(output_config.get("games", "data/processed/games.parquet"))
    reviews_output_path = Path(output_config.get("reviews", "data/processed/reviews.parquet"))
    representation_reviews_path = Path(
        output_config.get("representation_reviews", "data/processed/representation_reviews.parquet")
    )
    tags_path = Path(output_config.get("game_tags", "data/processed/game_tags.parquet"))
    interactions_path = Path(output_config.get("interactions", "data/processed/interactions.parquet"))

    metadata = pd.read_csv(metadata_path)
    unfiltered_reviews = normalize_reviews(pd.read_csv(reviews_path))
    quality_features = add_review_quality_features(unfiltered_reviews)
    quality_features["is_checkbox_template"] = is_checkbox_template(quality_features, quality_config)
    reviews = filter_reviews_by_quality(unfiltered_reviews, quality_config)
    reviews = add_review_relevance_features(reviews, relevance_config)
    reviews, representation_reviews = select_representation_reviews(reviews, selection_config)
    steamspy = parse_steamspy(steamspy_path)

    LOGGER.info(
        "Kept %s of %s reviews after quality filtering",
        len(reviews),
        len(unfiltered_reviews),
    )
    LOGGER.info(
        "Excluded %s checkbox-template reviews",
        int(quality_features["is_checkbox_template"].sum()),
    )
    LOGGER.info(
        "Kept %s of %s quality reviews for representation learning",
        len(representation_reviews),
        len(reviews),
    )

    review_counts = (
        reviews.groupby("appid", dropna=False)
        .agg(
            review_count_collected=("recommendationid", "count"),
            positive_review_count_collected=("voted_up", lambda values: sum(value is True for value in values)),
            negative_review_count_collected=("voted_up", lambda values: sum(value is False for value in values)),
        )
        .reset_index()
    )

    games = normalize_games(metadata=metadata, steamspy=steamspy, review_counts=review_counts)
    game_tags = normalize_game_tags(games=games, steamspy=steamspy)
    interactions = build_interactions(reviews)

    actual_games_path = write_table(games, games_path)
    actual_reviews_path = write_table(reviews, reviews_output_path)
    actual_representation_reviews_path = write_table(representation_reviews, representation_reviews_path)
    actual_tags_path = write_table(game_tags, tags_path)
    actual_interactions_path = write_table(interactions, interactions_path)

    LOGGER.info("Wrote %s games to %s", len(games), actual_games_path)
    LOGGER.info("Wrote %s reviews to %s", len(reviews), actual_reviews_path)
    LOGGER.info(
        "Wrote %s representation reviews to %s",
        len(representation_reviews),
        actual_representation_reviews_path,
    )
    LOGGER.info("Wrote %s game tags to %s", len(game_tags), actual_tags_path)
    LOGGER.info("Wrote %s interactions to %s", len(interactions), actual_interactions_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    return parser.parse_args()


def main() -> None:
    """Entry point for preprocessing."""
    preprocess(parse_args())


if __name__ == "__main__":
    main()
