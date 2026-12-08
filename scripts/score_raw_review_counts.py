"""Score collected Steam reviews and report classifier-positive counts per game."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/raw/steam_reviews.csv'))
    parser.add_argument('--games', type=Path, default=Path('data/processed/games.parquet'))
    parser.add_argument('--model', type=Path, default=Path('models/artifacts/review_classifier/hpcc/distilbert-10epoch-22225282/model'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--limit', type=int, help='Smoke test only: score the first N eligible reviews')
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.batch_size <= 0 or args.max_length <= 0:
        parser.error('Invalid threshold, batch size, or max length')
    if args.limit is not None and args.limit <= 0:
        parser.error('Limit must be positive')
    raw = pd.read_csv(args.input, usecols=['appid', 'recommendationid', 'language', 'review'],
                      dtype={'recommendationid': 'string'})
    if raw['recommendationid'].isna().any() or raw['recommendationid'].duplicated().any():
        raise ValueError('Review IDs are missing or duplicated')
    if raw['appid'].isna().any():
        raise ValueError('Missing game IDs')
    raw['review'] = raw['review'].fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    english = raw['language'].fillna('').str.casefold().eq('english')
    nonempty = raw['review'].ne('')
    selected = raw[english & nonempty].copy()
    if args.limit:
        selected = selected.head(args.limit).copy()
    if selected.empty:
        raise ValueError('No eligible reviews')
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True).to(args.device)
    model.eval()
    label = model.config.label2id['useful']
    scores = []
    start = time.monotonic()
    with torch.inference_mode():
        for offset in range(0, len(selected), args.batch_size):
            texts = selected['review'].iloc[offset:offset + args.batch_size].tolist()
            features = tokenizer(texts, truncation=True, max_length=args.max_length, padding=True, return_tensors='pt')
            logits = model(**{key: value.to(args.device) for key, value in features.items()}).logits
            scores.extend(torch.softmax(logits, dim=1)[:, label].cpu().tolist())
            if offset % (args.batch_size * 50) == 0:
                print(f'Scored {min(offset + len(texts), len(selected))}/{len(selected)} '
                      f'in {time.monotonic() - start:.1f}s', flush=True)
    selected['classifier_useful_score'] = scores
    selected['classifier_pass'] = selected['classifier_useful_score'] >= args.threshold
    all_counts = raw.groupby('appid').size().rename('collected_reviews')
    scored_counts = selected.groupby('appid').size().rename('scored_reviews')
    passed = selected[selected['classifier_pass']].groupby('appid').size().rename('classifier_passing_reviews')
    counts = pd.concat([all_counts, scored_counts, passed], axis=1).fillna(0).astype(int).reset_index()
    games = pd.read_parquet(args.games, columns=['appid', 'name'])
    counts = counts.merge(games, on='appid', how='left', validate='one_to_one')
    counts = counts[['appid', 'name', 'collected_reviews', 'scored_reviews', 'classifier_passing_reviews']]
    counts = counts.sort_values(['name', 'appid'], na_position='last')
    report = {'raw_reviews': len(raw), 'raw_games': int(raw.appid.nunique()), 'scored_reviews': len(selected),
              'excluded_empty': int((~nonempty).sum()), 'excluded_non_english_metadata': int((~english).sum()),
              'passing_reviews': int(selected.classifier_pass.sum()), 'threshold': args.threshold,
              'max_length': args.max_length, 'device': args.device, 'elapsed_seconds': round(time.monotonic() - start, 2),
              'raw_sha256': sha256(args.input), 'classifier_weights_sha256': sha256(args.model / 'model.safetensors'),
              'smoke_test': args.limit is not None,
              'note': 'Scores raw English-metadata, nonempty reviews; does not remove checkbox templates. Classifier scores are not calibrated. Steam language metadata can be wrong.'}
    args.output.mkdir(parents=True, exist_ok=False)
    selected[['appid', 'recommendationid', 'classifier_useful_score', 'classifier_pass']].to_parquet(args.output / 'review_scores.parquet', index=False)
    counts.to_csv(args.output / 'review_counts.csv', index=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
