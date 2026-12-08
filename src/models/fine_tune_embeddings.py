"""Fine-tune a review encoder on gameplay triplets from labeled game pairs."""

import argparse
import hashlib
import importlib.metadata
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sentence_transformers import SentenceTransformer


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def make_triplets(pairs):
    groups = defaultdict(lambda: {'negative': [], 'positive': []})
    for pair in pairs:
        if pair['label'] in (0, 1, 2):
            category = 'negative' if pair['label'] == 0 else 'positive'
            groups[pair['anchor']][category].append(pair['candidate'])
    return [(anchor, positive, negative)
            for anchor, labels in groups.items()
            for positive in labels['positive'] for negative in labels['negative']]


def freeze_lower_layers(model, count):
    """Freeze embeddings and the first `count` BERT layers; zero unfreezes all."""
    transformer = model[0].auto_model
    if not hasattr(transformer, 'embeddings') or not hasattr(transformer, 'encoder'):
        raise ValueError('Layer freezing requires a BERT-style encoder with embeddings and encoder layers')
    layers = transformer.encoder.layer
    if not 0 <= count < len(layers):
        raise ValueError(f'frozen layers must be between 0 and {len(layers) - 1}')
    for parameter in transformer.parameters():
        parameter.requires_grad_(True)
    if count:
        for parameter in transformer.embeddings.parameters():
            parameter.requires_grad_(False)
        for layer in layers[:count]:
            for parameter in layer.parameters():
                parameter.requires_grad_(False)


def configure_method(model, method, frozen_layers, lora_rank, lora_alpha, lora_dropout):
    if method in ('freeze-bottom', 'gradual'):
        freeze_lower_layers(model, frozen_layers)
    elif method == 'lora':
        try:
            from peft import LoraConfig, TaskType
        except ImportError as error:
            raise ImportError('LoRA requires the optional peft package') from error
        model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, inference_mode=False,
                                     r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                     target_modules=['query', 'value']))
    elif method != 'full':
        raise ValueError(f'Unknown training method: {method}')


def parameter_counts(model):
    return {'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
            'total_parameters': sum(p.numel() for p in model.parameters())}


def load_game_reviews(path, game_ids, cap):
    data = pd.read_parquet(path)
    data = data[data['selected_for_representation'] & data['appid'].isin(game_ids)].copy()
    data = data.sort_values(['appid', 'selection_rank_within_game', 'recommendationid'],
                            kind='stable')
    return {int(appid): (group['review'].astype(str) if cap == 0 else group['review'].astype(str).head(cap)).tolist()
            for appid, group in data.groupby('appid')}


def embed_games(model, game_ids, reviews, device, encoding_batch_size=0, activation_checkpointing=False):
    texts = [text for game in game_ids for text in reviews[game]]
    lengths = [len(reviews[game]) for game in game_ids]
    def encode(batch):
        features = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in model.tokenize(batch).items()}
        if activation_checkpointing and torch.is_grad_enabled():
            keys = [key for key, value in features.items() if isinstance(value, torch.Tensor)]
            other = {key: value for key, value in features.items() if not isinstance(value, torch.Tensor)}
            def forward(*values):
                return model({**other, **dict(zip(keys, values))})['sentence_embedding']
            return checkpoint(forward, *(features[key] for key in keys), use_reentrant=False)
        return model(features)['sentence_embedding']
    batch_size = encoding_batch_size or len(texts)
    sentence = F.normalize(torch.cat([encode(texts[i:i + batch_size])
                                      for i in range(0, len(texts), batch_size)]), p=2, dim=1)
    return F.normalize(torch.stack([chunk.mean(dim=0) for chunk in sentence.split(lengths)]),
                       p=2, dim=1)


def evaluate(model, pairs, reviews, device, batch_size, encoding_batch_size=0):
    ids = sorted({p[key] for p in pairs for key in ('anchor', 'candidate')})
    vectors = {}
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            subset = ids[start:start + batch_size]
            for game, vector in zip(subset, embed_games(model, subset, reviews, device, encoding_batch_size)):
                vectors[game] = vector.cpu().numpy()
    from scripts.evaluate_aspect_pilot import ndcg_at_k
    groups = defaultdict(list)
    for p in pairs:
        groups[p['anchor']].append((p['label'], float(vectors[p['anchor']] @ vectors[p['candidate']])))
    values = [ndcg_at_k([p[0] for p in group], [p[1] for p in group])
              for group in groups.values()]
    values = [v for v in values if v is not None]
    return {'ndcg_at_10': float(np.mean(values)) if values else None,
            'eligible_anchors': len(values), 'pairs': len(pairs)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=Path, default=Path('data/interim/gameplay_expanded_split.json'))
    parser.add_argument('--reviews', type=Path, default=Path('data/processed/reviews.parquet'))
    parser.add_argument('--model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=4, help='Triplets per update')
    parser.add_argument('--reviews-per-game', type=int, default=4, help='Maximum reviews per game; 0 uses all selected reviews')
    parser.add_argument('--encoding-batch-size', type=int, default=0, help='Reviews per encoder microbatch; 0 disables microbatching')
    parser.add_argument('--activation-checkpointing', action='store_true', help='Recompute encoder activations during backprop to save GPU memory')
    parser.add_argument('--log-every', type=int, default=100, help='Log training progress every N updates')
    parser.add_argument('--require-complete-coverage', action='store_true', help='Fail if any labeled game has no selected reviews')
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--margin', type=float, default=0.2)
    parser.add_argument('--method', choices=['full', 'freeze-bottom', 'gradual', 'lora'], default='full')
    parser.add_argument('--frozen-layers', type=int, default=3,
                        help='Freeze token embeddings and this many lower layers')
    parser.add_argument('--unfreeze-epoch', type=int, default=2,
                        help='For gradual training, unfreeze all layers at the start of this epoch')
    parser.add_argument('--lora-rank', type=int, default=8)
    parser.add_argument('--lora-alpha', type=int, default=16)
    parser.add_argument('--lora-dropout', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_length, args.log_every) <= 0 or min(args.reviews_per_game, args.encoding_batch_size) < 0:
        parser.error('Epochs, batch size, max length and log interval must be positive; review and encoding caps must be nonnegative')
    if args.method == 'gradual' and not 2 <= args.unfreeze_epoch <= args.epochs:
        parser.error('Gradual unfreeze epoch must be between 2 and the total number of epochs')
    if args.method in ('freeze-bottom', 'gradual') and args.frozen_layers < 1:
        parser.error('Frozen-layer methods require at least one frozen layer')
    if args.lora_rank < 1 or args.lora_alpha < 1 or not 0 <= args.lora_dropout < 1:
        parser.error('LoRA rank and alpha must be positive; dropout must be in [0, 1)')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    split = json.loads(args.split.read_text())
    train, validation = split['train_pairs'], split['validation_pairs']
    games = {p[k] for p in train + validation for k in ('anchor', 'candidate')}
    reviews = load_game_reviews(args.reviews, games, args.reviews_per_game)
    if args.require_complete_coverage and games.difference(reviews):
        raise ValueError(f'Labeled games missing selected reviews: {sorted(games.difference(reviews))}')
    train = [p for p in train if p['anchor'] in reviews and p['candidate'] in reviews]
    validation = [p for p in validation if p['anchor'] in reviews and p['candidate'] in reviews]
    triplets = make_triplets(train)
    if not triplets or not validation:
        raise ValueError('No usable triplets or validation pairs after filtering reviews')
    print(f'Using {sum(map(len, reviews.values()))} selected reviews across {len(reviews)} games; '
          f'{len(train)} training pairs, {len(validation)} validation pairs, {len(triplets)} triplets.', flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    model = SentenceTransformer(args.model, device=args.device, local_files_only=args.local_files_only)
    model.max_seq_length = args.max_length
    configure_method(model, args.method, args.frozen_layers, args.lora_rank, args.lora_alpha, args.lora_dropout)
    (args.output / 'config.json').write_text(json.dumps({
        **vars(args), 'split': str(args.split), 'reviews': str(args.reviews),
        'output': str(args.output), 'train_pairs_used': len(train),
        'validation_pairs_used': len(validation), 'triplets': len(triplets),
        'selected_games': len(reviews), 'selected_reviews': sum(map(len, reviews.values())),
        'min_reviews_per_game': min(map(len, reviews.values())),
        'max_reviews_per_game': max(map(len, reviews.values())),
        'heldout_anchor_ids': split['heldout_anchor_ids'],
        'split_sha256': file_sha256(args.split), 'reviews_sha256': file_sha256(args.reviews),
        'sentence_transformers_version': importlib.metadata.version('sentence-transformers'),
        'transformers_version': importlib.metadata.version('transformers'),
        'torch_version': str(torch.__version__),
        'training_script_sha256': file_sha256(Path(__file__)),
        'peft_version': importlib.metadata.version('peft') if args.method == 'lora' else None,
        'initial_parameter_counts': parameter_counts(model),
    }, indent=2) + '\n')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    log_path = args.output / 'training_log.jsonl'
    start = time.monotonic()
    baseline = evaluate(model, validation, reviews, args.device, args.batch_size, args.encoding_batch_size)
    best = baseline['ndcg_at_10']
    if best is None:
        raise ValueError('No validation anchor has a positive label')
    with log_path.open('x') as log:
        def record(entry):
            entry['elapsed_seconds'] = round(time.monotonic() - start, 2)
            print(json.dumps(entry), flush=True)
            log.write(json.dumps(entry) + '\n')
            log.flush()
        record({'epoch': 0, 'train_loss': None, **baseline, **parameter_counts(model)})
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.monotonic()
            if args.method == 'gradual' and epoch == args.unfreeze_epoch:
                freeze_lower_layers(model, 0)
            random.shuffle(triplets)
            losses = []
            model.train()
            for offset in range(0, len(triplets), args.batch_size):
                batch = triplets[offset:offset + args.batch_size]
                unique = list(dict.fromkeys(game for triple in batch for game in triple))
                embeddings = embed_games(model, unique, reviews, args.device, args.encoding_batch_size,
                                         args.activation_checkpointing)
                positions = {game: i for i, game in enumerate(unique)}
                anchor, positive, negative = (embeddings[[positions[t[i]] for t in batch]] for i in range(3))
                loss = F.relu(args.margin - (anchor * positive).sum(dim=1)
                              + (anchor * negative).sum(dim=1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach()))
                if len(losses) % args.log_every == 0 or offset + args.batch_size >= len(triplets):
                    progress = {'epoch': epoch, 'updates': len(losses),
                                'total_updates': (len(triplets) + args.batch_size - 1) // args.batch_size,
                                'train_loss_running_mean': float(np.mean(losses)),
                                'epoch_elapsed_seconds': round(time.monotonic() - epoch_start, 2),
                                'elapsed_seconds': round(time.monotonic() - start, 2),
                                'learning_rate': optimizer.param_groups[0]['lr']}
                    if args.device.startswith('cuda'):
                        progress['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
                    with (args.output / 'step_log.jsonl').open('a') as step_log:
                        step_log.write(json.dumps(progress) + '\n')
                    print(json.dumps(progress), flush=True)
            metrics = evaluate(model, validation, reviews, args.device, args.batch_size, args.encoding_batch_size)
            if metrics['ndcg_at_10'] > best:
                best = metrics['ndcg_at_10']
                model.save(str(args.output / 'best_model'))
            record({'epoch': epoch, 'train_loss': float(np.mean(losses)),
                    'epoch_seconds': round(time.monotonic() - epoch_start, 2),
                    **metrics, **parameter_counts(model)})
    print('No best_model directory means no epoch improved on the pretrained baseline.', flush=True)


if __name__ == '__main__':
    main()
