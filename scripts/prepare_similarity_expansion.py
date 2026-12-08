"""Prepare distinct development and independent-evaluation candidate pools.

These are candidates, not labels. Retrieval-based sampling biases the candidate
pool; evaluation is restricted to the judged pool, not the entire catalog.
"""

import argparse
import csv
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook


TEST_ANCHORS = [1145360, 427520, 391540, 220200, 620980, 960090, 739630, 945360,
                305620, 214490, 782330, 323190, 200510, 698780, 1172380]
DEV_ANCHORS = [990080, 20920, 489830, 377160, 221100, 239140, 219740, 475150,
               12210, 55230, 813780, 526870, 361420, 1593500, 391220,
               418370, 787860, 1057090, 552500, 552520, 232090, 218620,
               220240, 205100, 8870, 207610, 281990, 287700, 238960,
               250900, 646910, 518790, 1868140, 1817070, 322170]
EXCLUDED_APPIDS = {224600, 100, 10190, 42710, 202990}


def canonical(name):
    text = unicodedata.normalize('NFKC', name).casefold()
    text = re.sub(r'\b(the )?(definitive|complete|enhanced|legacy|special|anniversary)\s*(edition)?\b', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    return ' '.join(text.split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels', type=Path, default=Path('data/interim/aspect_similarity_500_draft.xlsx'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/interim/similarity_expansion'))
    parser.add_argument('--seed', type=int, default=872)
    args = parser.parse_args()
    root = Path('models/artifacts/baseline')
    names = json.loads((root / 'metadata.json').read_text())['games']
    models = [np.load(root / f'game_{name}_embeddings.npz') for name in ('review', 'tag', 'combined')]
    ids = models[0]['appids']
    if any(not np.array_equal(ids, model['appids']) for model in models):
        raise ValueError('Embedding IDs differ')
    counts = Counter(names[str(int(i))] for i in ids)
    reviews = pd.read_parquet('data/processed/reviews.parquet')
    counts_by_game = reviews[reviews.selected_for_representation].groupby('appid').size()
    eligible = {int(i) for i in ids if int(i) not in EXCLUDED_APPIDS
                and counts[names[str(int(i))]] == 1 and counts_by_game.get(int(i), 0) >= 4}
    positions = {int(appid): pos for pos, appid in enumerate(ids)}
    rows = list(load_workbook(args.labels, read_only=True, data_only=True).active.values)[1:]
    prior_names = {canonical(name) for row in rows for name in row[:2]}
    prior_anchors = {canonical(row[0]) for row in rows}
    test_set = set(TEST_ANCHORS)
    if len(TEST_ANCHORS) != 15 or len(DEV_ANCHORS) != 35 or len(test_set | set(DEV_ANCHORS)) != 50:
        raise ValueError('Anchor counts must be 15 test and 35 development')
    if not (test_set | set(DEV_ANCHORS)) <= eligible:
        raise ValueError(f'Ineligible anchors: {(test_set | set(DEV_ANCHORS)) - eligible}')
    if any(canonical(names[str(i)]) in prior_names for i in test_set):
        raise ValueError('A test anchor appears in previous labels')
    if any(canonical(names[str(i)]) in prior_anchors for i in DEV_ANCHORS):
        raise ValueError('A development anchor was already used')
    test_canon = {canonical(names[str(i)]) for i in test_set}
    rng = random.Random(args.seed)
    dev_pairs = {tuple(sorted((canonical(row[0]), canonical(row[1])))) for row in rows}
    evaluation_pairs = set()

    def sample(anchor, n, prohibited, pair_history, previous=()):
        anchor_name = names[str(anchor)]
        used = {canonical(anchor_name), *previous}
        rank_lists = []
        for model in models:
            v = model['embeddings']
            order = np.argsort(-(v @ v[positions[anchor]]), kind='stable')
            rank_lists.append([int(ids[i]) for i in order])
        selected = []
        def take(candidate):
            key = canonical(names[str(candidate)])
            pair_key = tuple(sorted((canonical(anchor_name), key)))
            if candidate not in eligible or key in used or key in prohibited or pair_key in pair_history:
                return False
            used.add(key)
            selected.append(candidate)
            pair_history.add(pair_key)
            return True
        target_top = min(n, 12)
        for rank in range(len(ids)):
            for order in rank_lists:
                if len(selected) < target_top:
                    take(order[rank])
            if len(selected) == target_top:
                break
        candidates = [int(i) for i in ids if int(i) in eligible]
        rng.shuffle(candidates)
        for candidate in candidates:
            if len(selected) == n:
                break
            take(candidate)
        if len(selected) != n:
            raise ValueError(f'Not enough candidates for {anchor_name}')
        rng.shuffle(selected)
        return [[anchor, anchor_name, candidate, names[str(candidate)], '', ''] for candidate in selected]

    development = []
    for anchor in DEV_ANCHORS:
        development += sample(anchor, 20, test_canon, dev_pairs)
    old_anchor = next(int(i) for i in ids if names[str(int(i))] == 'Stardew Valley')
    old_candidates = {canonical(row[1]) for row in rows if row[0] == 'Stardew Valley'}
    development += sample(old_anchor, 3, test_canon, dev_pairs, old_candidates)
    evaluation = []
    for anchor in TEST_ANCHORS:
        evaluation += sample(anchor, 20, set(), evaluation_pairs)
    assert len(development) == 703 and len(evaluation) == 300
    assert not any(canonical(row[1]) in test_canon or canonical(row[3]) in test_canon
                   for row in development)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = ['anchor_appid', 'anchor_game', 'candidate_appid', 'candidate_game', 'gameplay', 'story_and_themes']
    for filename, data in [('development_candidates.csv', development), ('evaluation_candidates.csv', evaluation)]:
        with (args.output_dir / filename).open('x', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(data)
    print(f'Prepared {len(development)} development and {len(evaluation)} evaluation pairs')
    print('All scores are blank; no labels have been generated.')


if __name__ == '__main__':
    main()
