"""Compare method runs on the same development validation split."""

import argparse
import json
from pathlib import Path


CONTROLS = ('split_sha256', 'reviews_sha256', 'training_script_sha256', 'model',
            'epochs', 'batch_size', 'reviews_per_game', 'max_length', 'learning_rate',
            'margin', 'seed', 'sentence_transformers_version', 'transformers_version',
            'torch_version', 'train_pairs_used', 'validation_pairs_used', 'triplets')


def compare(paths):
    runs = []
    for path in paths:
        config = json.loads((path / 'config.json').read_text())
        missing = [key for key in CONTROLS if key not in config]
        if missing:
            raise ValueError(f'{path}: missing comparison controls: {missing}')
        entries = [json.loads(line) for line in (path / 'training_log.jsonl').read_text().splitlines() if line.strip()]
        if not entries or entries[0]['epoch'] != 0:
            raise ValueError(f'{path}: missing pretrained baseline')
        if len(entries) != config['epochs'] + 1:
            raise ValueError(f'{path}: run is incomplete')
        if [entry['epoch'] for entry in entries] != list(range(config['epochs'] + 1)):
            raise ValueError(f'{path}: epochs are missing or out of order')
        runs.append((path, config, entries))
    reference = runs[0][1]
    for path, config, _ in runs[1:]:
        mismatch = [key for key in CONTROLS if config[key] != reference[key]]
        mismatch += [key for key in ('encoding_batch_size', 'activation_checkpointing',
                                     'selected_games', 'selected_reviews', 'min_reviews_per_game', 'max_reviews_per_game')
                     if config.get(key) != reference.get(key)]
        if mismatch:
            raise ValueError(f'{path}: incompatible comparison settings: {mismatch}')
    baseline = runs[0][2][0]['ndcg_at_10']
    if any(abs(entries[0]['ndcg_at_10'] - baseline) > 1e-5 for _, _, entries in runs[1:]):
        raise ValueError('Pretrained baseline scores differ; investigate before comparing')
    for path, config, entries in runs:
        best = max(entries, key=lambda entry: entry['ndcg_at_10'])
        print(f"{config['method']:14} baseline={baseline:.4f} best={best['ndcg_at_10']:.4f} "
              f"epoch={best['epoch']} trainable={best['trainable_parameters']:,} "
              f"elapsed={entries[-1]['elapsed_seconds']:.1f}s  {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    args = parser.parse_args()
    compare(args.runs)


if __name__ == '__main__':
    main()
