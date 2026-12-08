"""Filter gameplay splits to games with classifier-selected reviews."""

import hashlib
import json
import argparse
from pathlib import Path

import pandas as pd


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replace', action='store_true', help='Replace previously generated filtered splits')
    args = parser.parse_args()
    reviews_path = Path('data/processed/classifier_review_candidates.parquet')
    reviews = pd.read_parquet(reviews_path, columns=['appid', 'selected_for_representation'])
    eligible = set(reviews.loc[reviews.selected_for_representation, 'appid'].astype(int))
    specs = [
        (Path('data/interim/gameplay_expanded_split.json'),
         Path('data/interim/gameplay_classifier_split.json'), ('train_pairs', 'validation_pairs'), 'heldout_anchor_ids'),
        (Path('data/interim/gameplay_reserved_evaluation.json'),
         Path('data/interim/gameplay_classifier_reserved_evaluation.json'), ('evaluation_pairs',), 'reserved_anchor_ids'),
    ]
    if not args.replace and any(output.exists() for _, output, _, _ in specs):
        raise FileExistsError('Refusing to overwrite an existing filtered split')
    prepared = []
    for source, output, keys, anchors_key in specs:
        data = json.loads(source.read_text())
        missing_anchors = set(data[anchors_key]) - eligible
        if missing_anchors:
            raise ValueError(f'Entire held-out anchors are missing reviews: {sorted(missing_anchors)}')
        counts = {}
        for key in keys:
            original = data[key]
            kept = [pair for pair in original if pair['anchor'] in eligible and pair['candidate'] in eligible]
            counts[key] = {'original': len(original), 'removed': len(original) - len(kept), 'remaining': len(kept)}
            data[key] = kept
        data['classifier_pool_filter'] = {'source_split_sha256': digest(source),
                                          'review_pool_sha256': digest(reviews_path), 'counts': counts}
        prepared.append((output, data))
    for output, data in prepared:
        output.write_text(json.dumps(data, indent=2) + '\n')
        print(output, json.dumps(data['classifier_pool_filter']['counts']))


if __name__ == '__main__':
    main()
