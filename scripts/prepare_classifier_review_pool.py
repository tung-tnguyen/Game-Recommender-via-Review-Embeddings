"""Prepare a classifier-positive review pool without checkbox templates."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.preprocess import add_review_quality_features, is_checkbox_template
from scripts.score_raw_review_counts import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('data/raw/steam_reviews.csv'))
    parser.add_argument('--scores', type=Path, default=Path('models/artifacts/review_classifier/hpcc/raw-review-counts-22455006/review_scores.parquet'))
    parser.add_argument('--scores-report', type=Path, default=Path('models/artifacts/review_classifier/hpcc/raw-review-counts-22455006/report.json'))
    parser.add_argument('--tags', type=Path, default=Path('data/raw/steam_direct_tags_20261206.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/classifier_review_candidates.parquet'))
    parser.add_argument('--report', type=Path, default=Path('reports/metrics/classifier_review_pool.json'))
    parser.add_argument('--replace', action='store_true', help='Replace the previously generated pool and report')
    args = parser.parse_args()
    if not args.replace and (args.output.exists() or args.report.exists()):
        raise FileExistsError('Refusing to overwrite existing pool or report')
    score_report = json.loads(args.scores_report.read_text())
    if score_report['smoke_test'] or score_report['raw_sha256'] != sha256(args.raw):
        raise ValueError('Classifier scores do not match the full raw collection')
    catalog = {int(json.loads(line)['appid']) for line in args.tags.read_text().splitlines() if line.strip()}
    raw = pd.read_csv(args.raw, dtype={'recommendationid': 'string'})
    scores = pd.read_parquet(args.scores)
    if raw['recommendationid'].duplicated().any() or scores['recommendationid'].duplicated().any():
        raise ValueError('Duplicate review IDs')
    passed = raw.merge(scores[scores['classifier_pass']], on=['appid', 'recommendationid'],
                       how='inner', validate='one_to_one')
    passed = passed[passed['appid'].isin(catalog)].copy()
    passed['review'] = passed['review'].fillna('').astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
    if passed['review'].eq('').any():
        raise ValueError('Unexpected empty review in classifier-passing set')
    initial_counts = passed.groupby('appid').size().reindex(sorted(catalog), fill_value=0)
    initially_excluded = set(initial_counts[initial_counts < 4].index)
    passed = passed[~passed['appid'].isin(initially_excluded)].copy()
    passed = add_review_quality_features(passed)
    checkbox = is_checkbox_template(passed, {})
    checkbox_count = int(checkbox.sum())
    passed = passed[~checkbox].copy()
    passed = passed.sort_values(['appid', 'classifier_useful_score', 'recommendationid'],
                                ascending=[True, False, True], kind='stable')
    passed['_normalized_review'] = passed['review'].str.casefold().str.replace(r'\s+', ' ', regex=True).str.strip()
    duplicates_removed = int(passed.duplicated(['appid', '_normalized_review']).sum())
    passed = passed.drop_duplicates(['appid', '_normalized_review']).drop(columns=['_normalized_review'])
    final_counts = passed.groupby('appid').size().reindex(sorted(catalog - initially_excluded), fill_value=0)
    newly_excluded = set(final_counts[final_counts < 4].index)
    passed = passed[~passed['appid'].isin(newly_excluded)].copy()
    passed['selected_for_representation'] = True
    passed = passed.sort_values(['appid', 'classifier_useful_score', 'recommendationid'],
                                ascending=[True, False, True], kind='stable')
    passed['selection_rank_within_game'] = passed.groupby('appid').cumcount() + 1
    report = {'catalog_games': len(catalog), 'excluded_games_fewer_than_four_passes': sorted(map(int, initially_excluded)),
              'excluded_games_fewer_than_four_after_template_removal': sorted(map(int, newly_excluded)),
              'detected_checkbox_reviews_removed': checkbox_count, 'duplicate_reviews_removed': duplicates_removed,
              'remaining_games': int(passed.appid.nunique()),
              'remaining_reviews': len(passed), 'threshold': score_report['threshold'],
              'note': 'Uses the existing high-precision checkbox heuristic. Only current direct-tag catalog games are included. Raw data and old splits are unchanged.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    passed.to_parquet(args.output, index=False)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
