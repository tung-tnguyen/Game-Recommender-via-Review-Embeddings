"""Check the frozen classifier-selected pool and gameplay split before training."""

import hashlib
import json
from pathlib import Path

import pandas as pd


def main():
    pool_path = Path('data/processed/classifier_review_candidates.parquet')
    split_path = Path('data/interim/gameplay_classifier_split.json')
    split = json.loads(split_path.read_text())
    digest = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    if digest != split['classifier_pool_filter']['review_pool_sha256']:
        raise ValueError('Review pool has changed since the split was prepared')
    reviews = pd.read_parquet(pool_path, columns=['appid', 'review', 'selected_for_representation'])
    if reviews['review'].isna().any() or not reviews['selected_for_representation'].all():
        raise ValueError('Review pool contains missing or unselected reviews')
    normalized = reviews['review'].str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    if normalized.eq('').any() or reviews.assign(text=normalized).duplicated(['appid', 'text']).any():
        raise ValueError('Review pool contains empty or duplicate reviews')
    games = {p[k] for part in ('train_pairs', 'validation_pairs') for p in split[part] for k in ('anchor', 'candidate')}
    counts = reviews.groupby('appid').size().reindex(sorted(games), fill_value=0)
    if (counts < 4).any():
        raise ValueError(f'Labeled games with fewer than four reviews: {counts[counts < 4].to_dict()}')
    print(f'Preflight OK: {len(games)} labeled games, {int(counts.sum())} reviews, '
          f'{len(split["train_pairs"])} training pairs, {len(split["validation_pairs"])} validation pairs.')


if __name__ == '__main__':
    main()
