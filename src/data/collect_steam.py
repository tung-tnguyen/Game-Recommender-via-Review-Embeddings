"""Collect Steam app metadata and review data.

This script starts intentionally small. Use a tiny sample first, inspect the
outputs, then increase sample size once the pipeline is stable.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests
import yaml
from tqdm import tqdm

from src.utils.logging import get_logger


LOGGER = get_logger(__name__)

STEAM_APP_LIST_URL = "https://api.steampowered.com/ISteamApps/GetAppList/v2/"
STEAM_APP_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
STEAM_REVIEWS_URL = "https://store.steampowered.com/appreviews/{app_id}"
STEAMSPY_URL = "https://steamspy.com/api.php"


def load_config(path: Path) -> dict[str, Any]:
    """Load a YAML config file."""
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def get_json(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    max_attempts: int = 3,
) -> Any:
    """Request JSON with bounded retries for transient failures."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            if response.status_code == 429 or response.status_code >= 500:
                response.raise_for_status()
            response.raise_for_status()
            return response.json()
        except requests.RequestException:
            if attempt == max_attempts:
                raise
            time.sleep(2 ** (attempt - 1))

    raise RuntimeError("Request retry loop exited unexpectedly")


def fetch_steam_app_list() -> list[dict[str, Any]]:
    """Fetch the public Steam app list."""
    payload = get_json(STEAM_APP_LIST_URL)
    apps = payload.get("applist", {}).get("apps", [])
    return sorted(apps, key=lambda app: app.get("appid", 0))


def fetch_steamspy_app_list(sample_size: int, delay_seconds: float) -> list[dict[str, Any]]:
    """Fetch a seed app list from SteamSpy's paginated all-app endpoint."""
    apps: list[dict[str, Any]] = []
    page = 0

    while len(apps) < sample_size:
        payload = get_json(STEAMSPY_URL, params={"request": "all", "page": page})
        if not payload:
            break

        for app in payload.values():
            apps.append(
                {
                    "appid": app.get("appid"),
                    "name": app.get("name", ""),
                    "steamspy_positive": app.get("positive"),
                    "steamspy_negative": app.get("negative"),
                    "steamspy_owners": app.get("owners"),
                    "steamspy_average_forever": app.get("average_forever"),
                    "steamspy_median_forever": app.get("median_forever"),
                    "steamspy_tags": app.get("tags", {}),
                }
            )
            if len(apps) >= sample_size:
                break

        page += 1
        time.sleep(delay_seconds)

    return apps


def fetch_app_list(source: str, sample_size: int, delay_seconds: float) -> list[dict[str, Any]]:
    """Fetch a seed app list from the requested source."""
    if source == "steam":
        return fetch_steam_app_list()
    if source == "steamspy":
        return fetch_steamspy_app_list(sample_size=sample_size, delay_seconds=delay_seconds)
    raise ValueError(f"Unknown app list source: {source}")


def save_app_list(apps: list[dict[str, Any]], path: Path) -> None:
    """Save app IDs and names as CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["appid", "name"])
        writer.writeheader()
        for app in apps:
            writer.writerow({"appid": app.get("appid"), "name": app.get("name", "")})
    temporary_path.replace(path)


def fetch_app_details(app_id: int) -> dict[str, Any] | None:
    """Fetch Steam Store metadata for one app."""
    payload = get_json(
        STEAM_APP_DETAILS_URL,
        params={"appids": app_id, "filters": "basic,genres,categories,release_date,metacritic"},
    )
    app_payload = payload.get(str(app_id), {})
    if not app_payload.get("success"):
        return None
    data = app_payload.get("data", {})
    if data.get("type") != "game":
        return None
    return {
        "appid": app_id,
        "name": data.get("name"),
        "required_age": data.get("required_age"),
        "is_free": data.get("is_free"),
        "release_date": data.get("release_date", {}).get("date"),
        "genres": [genre.get("description") for genre in data.get("genres", [])],
        "categories": [category.get("description") for category in data.get("categories", [])],
        "metacritic_score": (data.get("metacritic") or {}).get("score"),
    }


def fetch_steamspy_details(app_id: int) -> dict[str, Any] | None:
    """Fetch SteamSpy tags and popularity metadata for one app."""
    payload = get_json(STEAMSPY_URL, params={"request": "appdetails", "appid": app_id})
    if not payload or "appid" not in payload:
        return None
    return {
        "appid": app_id,
        "steamspy_positive": payload.get("positive"),
        "steamspy_negative": payload.get("negative"),
        "steamspy_owners": payload.get("owners"),
        "steamspy_average_forever": payload.get("average_forever"),
        "steamspy_median_forever": payload.get("median_forever"),
        "steamspy_tags": payload.get("tags", {}),
    }


def fetch_reviews(app_id: int, max_reviews: int, language: str, delay_seconds: float) -> list[dict[str, Any]]:
    """Fetch recent Steam reviews for one app."""
    reviews: list[dict[str, Any]] = []
    cursor = "*"

    while len(reviews) < max_reviews:
        page_size = min(100, max_reviews - len(reviews))
        payload = get_json(
            STEAM_REVIEWS_URL.format(app_id=app_id),
            params={
                "json": 1,
                "filter": "recent",
                "language": language,
                "purchase_type": "all",
                "num_per_page": page_size,
                "cursor": cursor,
            },
        )

        page_reviews = payload.get("reviews", [])
        if not page_reviews:
            break

        for review in page_reviews:
            author = review.get("author", {})
            reviews.append(
                {
                    "appid": app_id,
                    "recommendationid": review.get("recommendationid"),
                    "steamid": author.get("steamid"),
                    "review": review.get("review"),
                    "voted_up": review.get("voted_up"),
                    "votes_up": review.get("votes_up"),
                    "votes_funny": review.get("votes_funny"),
                    "weighted_vote_score": review.get("weighted_vote_score"),
                    "playtime_forever": author.get("playtime_forever"),
                    "playtime_at_review": author.get("playtime_at_review"),
                    "timestamp_created": review.get("timestamp_created"),
                    "timestamp_updated": review.get("timestamp_updated"),
                    "language": review.get("language"),
                }
            )

        next_cursor = payload.get("cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(delay_seconds)

    return reviews


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Write records to JSON Lines atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def write_csv(records: list[dict[str, Any]], path: Path) -> None:
    """Write records to CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    if not records:
        temporary_path.write_text("", encoding="utf-8")
        temporary_path.replace(path)
        return

    fieldnames = sorted({field for record in records for field in record})
    with temporary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    temporary_path.replace(path)


def read_csv_records(path: Path) -> list[dict[str, Any]]:
    """Read existing CSV records when resuming a collection."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Read existing JSON Lines records when resuming a collection."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def records_by_key(records: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    """Index records by a stable string key, keeping the latest occurrence."""
    return {
        str(record[key]): record
        for record in records
        if record.get(key) is not None and str(record[key]) != ""
    }


def checkpoint_collection(
    metadata_by_app: dict[str, dict[str, Any]],
    reviews_by_id: dict[str, dict[str, Any]],
    steamspy_by_app: dict[str, dict[str, Any]],
    metadata_path: Path,
    reviews_path: Path,
    steamspy_path: Path,
    write_steamspy: bool,
) -> None:
    """Persist merged collection state in deterministic order."""
    metadata = sorted(metadata_by_app.values(), key=lambda record: int(record["appid"]))
    reviews = sorted(
        reviews_by_id.values(),
        key=lambda record: (int(record["appid"]), str(record["recommendationid"])),
    )
    write_csv(metadata, metadata_path)
    write_csv(reviews, reviews_path)
    if write_steamspy:
        steamspy = sorted(steamspy_by_app.values(), key=lambda record: int(record["appid"]))
        write_jsonl(steamspy, steamspy_path)


def collect(args: argparse.Namespace) -> None:
    """Run the Steam collection pipeline."""
    config = load_config(args.config)
    steam_config = config.get("steam", {})

    app_ids_path = Path(steam_config.get("app_ids_path", "data/raw/steam_app_ids.csv"))
    metadata_path = Path(steam_config.get("metadata_path", "data/raw/steam_metadata.csv"))
    reviews_path = Path(steam_config.get("reviews_path", "data/raw/steam_reviews.csv"))
    steamspy_path = Path(steam_config.get("steamspy_path", "data/raw/steamspy_metadata.jsonl"))

    LOGGER.info("Fetching app list from %s", args.app_list_source)
    apps = fetch_app_list(
        source=args.app_list_source,
        sample_size=args.sample_size,
        delay_seconds=args.delay_seconds,
    )
    save_app_list(apps, app_ids_path)
    LOGGER.info("Saved %s app IDs to %s", len(apps), app_ids_path)

    selected_apps = [app for app in apps if app.get("name")][: args.sample_size]
    existing_metadata = read_csv_records(metadata_path) if args.resume else []
    existing_reviews = read_csv_records(reviews_path) if args.resume else []
    existing_steamspy = read_jsonl_records(steamspy_path) if args.resume else []
    metadata_by_app = records_by_key(existing_metadata, "appid")
    reviews_by_id = records_by_key(existing_reviews, "recommendationid")
    steamspy_by_app = records_by_key(existing_steamspy, "appid")
    review_counts = Counter(str(review["appid"]) for review in reviews_by_id.values())
    write_steamspy = args.include_steamspy or args.app_list_source == "steamspy"
    if args.checkpoint_every < 1:
        raise ValueError("checkpoint_every must be at least 1")

    if args.resume:
        LOGGER.info(
            "Resuming with %s games, %s reviews, and %s SteamSpy records",
            len(metadata_by_app),
            len(reviews_by_id),
            len(steamspy_by_app),
        )

    changed_games = 0
    for app in tqdm(selected_apps, desc="Collecting Steam data"):
        app_id = int(app["appid"])
        app_key = str(app_id)

        has_metadata = app_key in metadata_by_app
        has_steamspy = app_key in steamspy_by_app or not write_steamspy
        has_reviews = review_counts[app_key] >= args.reviews_per_game
        if args.resume and has_metadata and has_steamspy and has_reviews:
            continue

        try:
            steamspy_record = {
                "appid": app_id,
                "steamspy_positive": app.get("steamspy_positive"),
                "steamspy_negative": app.get("steamspy_negative"),
                "steamspy_owners": app.get("steamspy_owners"),
                "steamspy_average_forever": app.get("steamspy_average_forever"),
                "steamspy_median_forever": app.get("steamspy_median_forever"),
                "steamspy_tags": app.get("steamspy_tags", {}),
            }

            if args.include_steamspy:
                steamspy_details = fetch_steamspy_details(app_id)
                if steamspy_details is not None:
                    steamspy_record.update(steamspy_details)

            if write_steamspy:
                steamspy_by_app[app_key] = steamspy_record

            if not has_metadata:
                details = fetch_app_details(app_id)
                if details is None:
                    time.sleep(args.delay_seconds)
                    continue
                metadata_by_app[app_key] = details

            if not has_reviews:
                fetched_reviews = fetch_reviews(
                    app_id=app_id,
                    max_reviews=args.reviews_per_game,
                    language=args.language,
                    delay_seconds=args.delay_seconds,
                )
                for review in fetched_reviews:
                    recommendation_id = review.get("recommendationid")
                    review_key = str(recommendation_id)
                    if recommendation_id is not None and review_key not in reviews_by_id:
                        reviews_by_id[review_key] = review
                        review_counts[app_key] += 1

            changed_games += 1
            if changed_games % args.checkpoint_every == 0:
                checkpoint_collection(
                    metadata_by_app,
                    reviews_by_id,
                    steamspy_by_app,
                    metadata_path,
                    reviews_path,
                    steamspy_path,
                    write_steamspy,
                )
                LOGGER.info("Checkpointed after %s updated games", changed_games)
            time.sleep(args.delay_seconds)
        except requests.HTTPError as exc:
            LOGGER.warning("HTTP error for app %s: %s", app_id, exc)
        except requests.RequestException as exc:
            LOGGER.warning("Request error for app %s: %s", app_id, exc)

    checkpoint_collection(
        metadata_by_app,
        reviews_by_id,
        steamspy_by_app,
        metadata_path,
        reviews_path,
        steamspy_path,
        write_steamspy,
    )

    LOGGER.info("Saved %s metadata records to %s", len(metadata_by_app), metadata_path)
    LOGGER.info("Saved %s review records to %s", len(reviews_by_id), reviews_path)
    if write_steamspy:
        LOGGER.info("Saved %s SteamSpy records to %s", len(steamspy_by_app), steamspy_path)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--reviews-per-game", type=int, default=50)
    parser.add_argument("--language", type=str, default="english")
    parser.add_argument("--delay-seconds", type=float, default=1.0)
    parser.add_argument("--app-list-source", choices=["steamspy", "steam"], default="steamspy")
    parser.add_argument("--include-steamspy", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Entry point for Steam data collection."""
    collect(parse_args())


if __name__ == "__main__":
    main()
