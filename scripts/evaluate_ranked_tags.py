"""Build ranked Steam tags and compare tag-only gameplay retrieval baselines."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from scripts.evaluate_aspect_pilot import ndcg_at_k


def load_tags(path):
    rows = []
    seen = set()
    for line in path.read_text().splitlines():
        record = json.loads(line)
        appid = int(record['appid'])
        if appid in seen:
            raise ValueError(f'Duplicate appid: {appid}')
        seen.add(appid)
        if record.get('status') not in {'ok', 'manually_supplied'}:
            raise ValueError(f'Unexpected status for {appid}: {record.get("status")}')
        for tag in record['tags']:
            rank = int(tag['rank'])
            if rank < 1:
                raise ValueError(f'Invalid rank for {appid}: {rank}')
            rows.append({'appid': appid, 'tag': tag['name'], 'rank': rank,
                         'steam_weight': tag.get('weight'), 'source': record['source']})
    tags = pd.DataFrame(rows)
    if tags.empty or tags.duplicated(['appid', 'rank']).any():
        raise ValueError('Empty tags or duplicate ranks')
    if tags.assign(key=tags['tag'].str.strip().str.casefold()).duplicated(['appid', 'key']).any():
        raise ValueError('Duplicate tags within a game')
    return tags.sort_values(['appid', 'rank']).reset_index(drop=True)


def tag_vectors(tags, rank_power):
    """IDF-weighted tags with a tunable, gently decreasing rank multiplier."""
    appids = np.sort(tags['appid'].unique())
    keys = tags['tag'].str.strip().str.casefold()
    vocabulary = np.sort(keys.unique())
    game_index = {appid: i for i, appid in enumerate(appids)}
    tag_index = {tag: i for i, tag in enumerate(vocabulary)}
    matrix = np.zeros((len(appids), len(vocabulary)), dtype=np.float32)
    for appid, key, rank in zip(tags['appid'], keys, tags['rank']):
        matrix[game_index[appid], tag_index[key]] = 1 / np.log2(rank + 1) ** rank_power
    df = (matrix > 0).sum(axis=0)
    matrix *= np.log((1 + len(appids)) / (1 + df)) + 1
    return appids, normalize(matrix, norm='l2')


def evaluate(pairs, appids, vectors):
    index = {appid: i for i, appid in enumerate(appids)}
    groups = defaultdict(list)
    missing = 0
    for pair in pairs:
        a, b = pair['anchor'], pair['candidate']
        if a not in index or b not in index:
            missing += 1
            continue
        groups[a].append((pair['label'], float(vectors[index[a]] @ vectors[index[b]])))
    scores = {a: ndcg_at_k([x[0] for x in group], [x[1] for x in group])
              for a, group in groups.items()}
    scores = {a: score for a, score in scores.items() if score is not None}
    return {'ndcg_at_10': float(np.mean(list(scores.values()))) if scores else None,
            'eligible_anchors': len(scores), 'pairs_used': len(pairs) - missing,
            'pairs_missing_tags': missing, 'per_anchor': scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/raw/steam_direct_tags_20261206.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('data/processed/steam_ranked_tags.parquet'))
    parser.add_argument('--split', type=Path, default=Path('data/interim/gameplay_expanded_split.json'))
    args = parser.parse_args()
    tags = load_tags(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tags.to_parquet(args.output, index=False)
    pairs = json.loads(args.split.read_text())['validation_pairs']
    print(f'Wrote {len(tags)} tags for {tags.appid.nunique()} games to {args.output}')
    for power in (0.0, 0.5, 1.0):
        appids, vectors = tag_vectors(tags, power)
        result = evaluate(pairs, appids, vectors)
        print(f'rank_power={power}: NDCG@10={result["ndcg_at_10"]:.4f}; '
              f'{result["pairs_used"]} pairs, {result["eligible_anchors"]} anchors; '
              f'{result["pairs_missing_tags"]} pairs missing tags')


if __name__ == '__main__':
    main()
