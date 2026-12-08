"""Compare a trained gameplay encoder with its pretrained starting point."""

import argparse
import json
from pathlib import Path

import torch
from sentence_transformers import SentenceTransformer

from src.models.fine_tune_embeddings import evaluate, file_sha256, load_game_reviews


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--split', type=Path, default=Path('data/interim/gameplay_expanded_split.json'))
    parser.add_argument('--evaluation', type=Path, default=Path('data/interim/gameplay_reserved_evaluation.json'))
    parser.add_argument('--reviews', type=Path, default=Path('data/processed/reviews.parquet'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    config = json.loads((args.run / 'config.json').read_text())
    if file_sha256(args.split) != config['split_sha256']:
        raise ValueError('Split differs from the split used for training')
    split = json.loads(args.split.read_text())
    if file_sha256(args.reviews) != config['reviews_sha256']:
        raise ValueError('Review data differs from the data used for training')
    checkpoint = args.run / 'best_model'
    if not checkpoint.is_dir():
        raise FileNotFoundError('No best_model checkpoint: no epoch may have beaten the pretrained baseline')
    data = json.loads(args.evaluation.read_text())
    pairs = data['evaluation_pairs']
    heldout = set(data['reserved_anchor_ids'])
    if {p['anchor'] for p in pairs} != heldout:
        raise ValueError('Reserved anchor IDs do not match evaluation rows')
    used_games = {p[key] for p in split['train_pairs'] + split['validation_pairs']
                  for key in ('anchor', 'candidate')}
    if heldout.intersection(used_games):
        raise ValueError('Reserved anchors overlap training or validation games')
    if data['source_sha256'] != split['source_sha256']:
        raise ValueError('Reserved evaluation and training split come from different source snapshots')
    ids = {p[key] for p in pairs for key in ('anchor', 'candidate')}
    reviews = load_game_reviews(args.reviews, ids, config['reviews_per_game'])
    usable = [p for p in pairs if p['anchor'] in reviews and p['candidate'] in reviews]
    if not usable:
        raise ValueError('No evaluation pairs with usable reviews')
    result = {'evaluation_sha256': file_sha256(args.evaluation),
              'run_split_sha256': config['split_sha256'], 'pairs_total': len(pairs),
              'pairs_without_selected_reviews': len(pairs) - len(usable),
              'note': 'Development evaluation only: labels were AI-drafted and partially reviewed; candidate selection is biased.'}
    for name, model_path in [('pretrained', config['model']), ('fine_tuned', str(checkpoint))]:
        model = SentenceTransformer(model_path, device=args.device, local_files_only=args.local_files_only)
        model.max_seq_length = config['max_length']
        result[name] = evaluate(model, usable, reviews, args.device, config['batch_size'],
                                config.get('encoding_batch_size', 0))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
