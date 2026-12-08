"""Descriptive ranking diagnostic for the draft game-pair labels.

Candidates were selected with baseline models and labels were drafted with
model assistance, so these results are not an independent test.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def ndcg_at_k(labels, scores, k=10):
    order = np.argsort(-np.asarray(scores), kind='stable')[:k]
    ideal = sorted(labels, reverse=True)[:k]
    def dcg(values):
        return sum((2 ** value - 1) / math.log2(rank + 2)
                   for rank, value in enumerate(values))
    denominator = dcg(ideal)
    return dcg([labels[index] for index in order]) / denominator if denominator else None


def main():
    from openpyxl import load_workbook
    root = Path('models/artifacts/baseline')
    names = json.loads((root / 'metadata.json').read_text())['games']
    models = {name: np.load(root / filename) for name, filename in {
        'review': 'game_review_embeddings.npz',
        'tag': 'game_tag_embeddings.npz',
        'combined': 'game_combined_embeddings.npz',
    }.items()}
    ids = models['review']['appids']
    if any(not np.array_equal(ids, model['appids']) for model in models.values()):
        raise ValueError('Embedding app IDs do not align')
    indexes = defaultdict(list)
    for i, appid in enumerate(ids):
        indexes[names[str(int(appid))]].append(i)
    sheet = load_workbook('data/interim/aspect_similarity_500_draft.xlsx',
                          read_only=True, data_only=True).active
    rows = list(sheet.values)
    if tuple(rows[0]) != ('Anchor', 'Candidate', 'Gameplay', 'Story and themes'):
        raise ValueError('Unexpected spreadsheet columns')
    print('Development diagnostic: rankings restricted to the labeled candidate pool')
    for aspect, column in [('gameplay', 2), ('story', 3)]:
        groups = defaultdict(list)
        skipped_name = skipped_label = 0
        for row in rows[1:]:
            label = str(row[column])
            if label not in {'0', '1', '2'}:
                skipped_label += 1
                continue
            anchor, candidate = row[:2]
            if len(indexes[anchor]) != 1 or len(indexes[candidate]) != 1:
                skipped_name += 1
                continue
            a, c = indexes[anchor][0], indexes[candidate][0]
            groups[anchor].append((a, c, int(label)))
        print(f'\n{aspect}: {sum(map(len, groups.values()))} judged pairs; '
              f'{skipped_label} N/A or unknown; {skipped_name} missing/ambiguous names')
        for model_name, model in models.items():
            vectors = model['embeddings']
            results = []
            for pairs in groups.values():
                labels = [value for _, _, value in pairs]
                scores = [float(vectors[a] @ vectors[c]) for a, c, _ in pairs]
                value = ndcg_at_k(labels, scores)
                if value is not None:
                    results.append(value)
            print(f'  {model_name}: NDCG@10={np.mean(results):.3f} '
                  f'({len(results)} anchors with positive judgments)')


if __name__ == '__main__':
    main()
