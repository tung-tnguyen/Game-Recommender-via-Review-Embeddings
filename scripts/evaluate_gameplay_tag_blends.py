"""Compare gameplay and Steam tag scores on the development validation set."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer, models

from scripts.evaluate_aspect_pilot import ndcg_at_k
from scripts.evaluate_ranked_tags import tag_vectors
from src.models.fine_tune_embeddings import embed_games, file_sha256, load_game_reviews


def load_checkpoint(path, max_length):
    """Rebuild the saved mean-pooling architecture for older local versions."""
    module_types = [module['type'].split('.')[-1] for module in
                    json.loads((path / 'modules.json').read_text())]
    pooling = json.loads((path / '1_Pooling' / 'config.json').read_text())
    if module_types != ['Transformer', 'Pooling', 'Normalize'] or pooling.get('pooling_mode') != 'mean':
        raise ValueError('Unexpected checkpoint architecture; use its original Sentence Transformers version')
    transformer = models.Transformer(str(path), max_seq_length=max_length)
    if transformer.get_word_embedding_dimension() != pooling['embedding_dimension']:
        raise ValueError('Checkpoint pooling dimensions do not match transformer')
    return SentenceTransformer(modules=[transformer, models.Pooling(pooling['embedding_dimension'],
                                pooling_mode='mean'), models.Normalize()], device='cpu')


def metrics(pairs, scores):
    groups = defaultdict(list)
    for pair, score in zip(pairs, scores):
        groups[pair['anchor']].append((pair['label'], float(score)))
    values = {str(anchor): ndcg_at_k([x[0] for x in group], [x[1] for x in group])
              for anchor, group in groups.items()}
    values = {anchor: score for anchor, score in values.items() if score is not None}
    return {'ndcg_at_10': float(np.mean(list(values.values()))), 'per_anchor': values}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('models/artifacts/gameplay_embedder/hpcc/gameplay-classifier-all-freeze-bottom-22463427-1'))
    parser.add_argument('--split', type=Path, default=Path('data/interim/gameplay_classifier_split.json'))
    parser.add_argument('--reviews', type=Path, default=Path('data/processed/classifier_review_candidates.parquet'))
    parser.add_argument('--tags', type=Path, default=Path('data/processed/steam_ranked_tags.parquet'))
    parser.add_argument('--output', type=Path, default=Path('reports/metrics/classifier_gameplay_tag_blend_rerun.json'))
    parser.add_argument('--pair-output', type=Path, help='Save validation pair scores for analysis')
    parser.add_argument('--catalog-examples', type=int, nargs='*', default=[], metavar='APPID',
                        help='Also rank the whole classifier-review catalog for these games')
    parser.add_argument('--example-weight', type=float, default=0.75, help='Gameplay weight for catalog examples')
    parser.add_argument('--example-tag-power', type=float, choices=[0.0, 1.0], default=0.0,
                        help='0 for unranked tags, 1 for ranked tags')
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    if args.pair_output and args.pair_output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.pair_output}')
    config = json.loads((args.run / 'config.json').read_text())
    for name in ('split', 'reviews'):
        if file_sha256(getattr(args, name)) != config[name + '_sha256']:
            raise ValueError(f'{name} differs from the training run')
    pairs = json.loads(args.split.read_text())['validation_pairs']
    validation_ids = {pair[key] for pair in pairs for key in ('anchor', 'candidate')}
    ids = sorted(validation_ids)
    if args.catalog_examples:
        all_reviews = pd.read_parquet(args.reviews, columns=['appid', 'selected_for_representation'])
        tag_games = set(pd.read_parquet(args.tags, columns=['appid'])['appid'])
        ids = sorted(set(all_reviews.loc[all_reviews['selected_for_representation'], 'appid']) & tag_games)
        if not validation_ids.issubset(ids) or not set(args.catalog_examples).issubset(ids):
            raise ValueError('Validation or example game missing from review/tag catalog')
    if not 0 <= args.example_weight <= 1:
        parser.error('Example gameplay weight must be between 0 and 1')
    reviews = load_game_reviews(args.reviews, ids, config['reviews_per_game'])
    if set(ids) != set(reviews):
        raise ValueError('Validation games missing reviews')
    model = load_checkpoint(args.run / 'best_model', config['max_length'])
    vectors = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(ids), config['batch_size']):
            batch = ids[i:i + config['batch_size']]
            vectors.update(zip(batch, embed_games(model, batch, reviews, 'cpu',
                                                   config.get('encoding_batch_size', 0)).numpy()))
            if args.catalog_examples and i % 40 == 0:
                print(f'Embedded {min(i + len(batch), len(ids))}/{len(ids)} games', flush=True)
    gameplay = np.array([vectors[p['anchor']] @ vectors[p['candidate']] for p in pairs])
    game_result = metrics(pairs, gameplay)
    log = [json.loads(line) for line in (args.run / 'training_log.jsonl').read_text().splitlines()]
    expected = max(entry['ndcg_at_10'] for entry in log)
    if abs(game_result['ndcg_at_10'] - expected) > 1e-5:
        raise ValueError(f'Gameplay validation differs from HPCC: {game_result["ndcg_at_10"]} vs {expected}')
    results = {'gameplay': game_result}
    distributions = {'gameplay': {'mean': float(gameplay.mean()), 'std': float(gameplay.std())}}
    tags = pd.read_parquet(args.tags)
    for name, power in [('unranked', 0.0), ('ranked', 1.0)]:
        appids, matrix = tag_vectors(tags, power)
        index = {appid: i for i, appid in enumerate(appids)}
        if not set(ids).issubset(index):
            raise ValueError('Validation games missing tags')
        scores = np.array([matrix[index[p['anchor']]] @ matrix[index[p['candidate']]] for p in pairs])
        distributions[name] = {'mean': float(scores.mean()), 'std': float(scores.std()),
                               'correlation_with_gameplay': float(np.corrcoef(gameplay, scores)[0, 1])}
        results[name] = metrics(pairs, scores)
        if name == 'unranked':
            unranked_scores = scores
        for weight in (0.25, 0.5, 0.75):
            results[f'{name}_gameplay_{weight:g}'] = metrics(pairs, weight * gameplay + (1 - weight) * scores)
    output = {'note': 'Development validation only; labeled candidate pool and model choices are not independent.',
              'pairs': len(pairs), 'checkpoint': str(args.run / 'best_model'),
              'split_sha256': file_sha256(args.split), 'reviews_sha256': file_sha256(args.reviews),
              'tags_sha256': file_sha256(args.tags), 'score_distributions': distributions, 'results': results}
    if args.pair_output:
        pair_table = pd.DataFrame(pairs)
        pair_table['gameplay_score'] = gameplay
        pair_table['tag_score'] = unranked_scores
        pair_table['blend_score'] = 0.75 * gameplay + 0.25 * unranked_scores
        for column in ('gameplay', 'tag', 'blend'):
            pair_table[f'{column}_rank'] = pair_table.groupby('anchor')[f'{column}_score'].rank(
                method='first', ascending=False).astype(int)
        pair_table['split_sha256'] = output['split_sha256']
        pair_table['reviews_sha256'] = output['reviews_sha256']
        pair_table['tags_sha256'] = output['tags_sha256']
        args.pair_output.parent.mkdir(parents=True, exist_ok=True)
        pair_table.to_parquet(args.pair_output, index=False)
        print('Saved pair scores:', args.pair_output, flush=True)
    if args.catalog_examples:
        games = pd.read_parquet('data/processed/games.parquet', columns=['appid', 'name'])
        names = dict(games.itertuples(index=False, name=None))
        appids, matrix = tag_vectors(tags, args.example_tag_power)
        index = {int(appid): i for i, appid in enumerate(appids)}
        examples = {}
        for anchor in args.catalog_examples:
            rows = []
            for candidate in ids:
                if candidate == anchor:
                    continue
                gameplay_score = float(vectors[anchor] @ vectors[candidate])
                tag_score = float(matrix[index[anchor]] @ matrix[index[candidate]])
                rows.append({'appid': int(candidate), 'name': names.get(candidate, str(candidate)),
                             'gameplay_score': gameplay_score, 'tag_score': tag_score,
                             'blend_score': args.example_weight * gameplay_score + (1 - args.example_weight) * tag_score})
            examples[str(anchor)] = {'name': names.get(anchor, str(anchor)),
                                     'rankings': sorted(rows, key=lambda row: row['blend_score'], reverse=True)[:10]}
            print(f'{names.get(anchor, anchor)}: ' + '; '.join(row['name'] for row in examples[str(anchor)]['rankings']), flush=True)
        output['catalog_examples'] = {'gameplay_weight': args.example_weight, 'tag_rank_power': args.example_tag_power,
                                      'candidate_games': len(ids), 'anchors': examples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    for name, result in results.items():
        print(f'{name:24} NDCG@10={result["ndcg_at_10"]:.4f}')
    print('Score distributions:', json.dumps(distributions))
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
