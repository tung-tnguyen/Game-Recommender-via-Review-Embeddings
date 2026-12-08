"""Fine-tune DistilBERT on review usefulness using game-disjoint splits."""

import argparse
import copy
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


class Reviews(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        texts = frame['review'].tolist()
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length, return_token_type_ids=False)
        self.lengths = [len(ids) for ids in tokenizer(texts, truncation=False)['input_ids']]
        self.labels = frame['label'].map({'not_useful': 0, 'useful': 1}).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{key: value[index] for key, value in self.encodings.items()}, 'labels': self.labels[index]}


def main():
    run_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('review_labels_approved_1170.csv'))
    parser.add_argument('--model', default='distilbert/distilbert-base-uncased')
    parser.add_argument('--output', type=Path, required=True, help='New output directory; must not exist')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--warmup-ratio', type=float, default=0.1)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Run a tiny pipeline check; results are not metrics')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = pd.read_csv(args.data, dtype={'recommendationid': str, 'appid': str})
    required = {'recommendationid', 'appid', 'review', 'label'}
    if not required.issubset(data.columns) or data[list(required)].isna().any().any():
        raise ValueError('Missing required IDs, game IDs, review texts or labels')
    if data.recommendationid.duplicated().any() or not data.label.isin(['useful', 'not_useful']).all():
        raise ValueError('Review IDs must be unique and labels must be useful or not_useful')

    outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    pool_idx, test_idx = next(outer.split(data, groups=data.appid))
    pool, test = data.iloc[pool_idx].copy(), data.iloc[test_idx].copy()
    inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    train_idx, val_idx = next(inner.split(pool, groups=pool.appid))
    train, val = pool.iloc[train_idx].copy(), pool.iloc[val_idx].copy()
    original_train_count = len(train)
    train = train[~train.review.isin(pd.concat([val.review, test.review]))]
    if set(val.review) & set(test.review):
        raise ValueError('Validation and test contain identical texts; resolve before training')
    for name, frame in [('train', train), ('validation', val), ('test', test)]:
        if frame.label.nunique() != 2:
            raise ValueError(f'{name} split must contain both classes')
    if args.smoke_test:
        train, val, test = train.head(8), val.head(8), test.head(8)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    tokenizer.model_max_length = max(tokenizer.model_max_length, 1000000)
    sets = {name: Reviews(frame, tokenizer, args.max_length) for name, frame in [('train', train), ('validation', val), ('test', test)]}

    def collate(batch):
        labels = torch.tensor([item.pop('labels') for item in batch])
        return {**tokenizer.pad(batch, padding=True, return_tensors='pt'), 'labels': labels}

    loaders = {name: DataLoader(dataset, batch_size=args.batch_size, shuffle=name == 'train', collate_fn=collate) for name, dataset in sets.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: 'not_useful', 1: 'useful'},
        label2id={'not_useful': 0, 'useful': 1}, local_files_only=args.local_files_only,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    epochs = 1 if args.smoke_test else args.epochs
    steps = len(loaders['train']) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(steps * args.warmup_ratio), steps)

    def evaluate(loader):
        model.eval()
        labels, predicted, probabilities = [], [], []
        with torch.no_grad():
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                logits = model(**batch).logits
                labels.extend(batch['labels'].cpu().tolist())
                predicted.extend(logits.argmax(dim=1).cpu().tolist())
                probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
        return labels, predicted, probabilities

    args.output.mkdir(parents=True, exist_ok=False)
    log_path = args.output / 'training_log.jsonl'

    def log_event(event):
        record = {'timestamp_utc': datetime.now(timezone.utc).isoformat(),
                  'elapsed_seconds': round(time.perf_counter() - run_started, 2), **event}
        with log_path.open('a', encoding='utf-8') as file:
            file.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)

    log_event({'event': 'run_started', 'model': args.model, 'device': str(device),
               'smoke_test': args.smoke_test, 'train_reviews': len(train),
               'validation_reviews': len(val), 'test_reviews': len(test),
               'batch_size': args.batch_size, 'max_length': args.max_length,
               'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
               'warmup_ratio': args.warmup_ratio, 'epochs': epochs})
    best_score, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        model.train()
        total_loss = 0.0
        for batch in loaders['train']:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - epoch_start
        validation_start = time.perf_counter()
        labels, predicted, _ = evaluate(loaders['validation'])
        if device.type == 'cuda':
            torch.cuda.synchronize()
        validation_seconds = time.perf_counter() - validation_start
        score = f1_score(labels, predicted, average='macro', labels=[0, 1], zero_division=0)
        history.append({'epoch': epoch + 1, 'train_loss': total_loss / len(loaders['train']),
                        'validation_macro_f1': score, 'validation_accuracy': accuracy_score(labels, predicted),
                        'training_seconds': round(train_seconds, 2),
                        'validation_seconds': round(validation_seconds, 2),
                        'epoch_seconds': round(time.perf_counter() - epoch_start, 2),
                        'learning_rate': scheduler.get_last_lr()[0],
                        'peak_gpu_memory_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None})
        log_event({'event': 'epoch_completed', **history[-1]})
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy({key: value.cpu() for key, value in model.state_dict().items()})

    model.load_state_dict(best_state)
    labels, predicted, probabilities = evaluate(loaders['test'])
    results = {
        'smoke_test': args.smoke_test, 'model': args.model, 'device': str(device),
        'seed': args.seed, 'max_length': args.max_length, 'batch_size': args.batch_size,
        'epochs': epochs, 'learning_rate': args.learning_rate, 'weight_decay': args.weight_decay,
        'warmup_ratio': args.warmup_ratio, 'history': history,
        'best_epoch': max(history, key=lambda row: row['validation_macro_f1'])['epoch'],
        'splits': {name: {'reviews': len(frame), 'games': frame.appid.nunique(),
                          'truncated_reviews': sum(length > args.max_length for length in sets[name].lengths)}
                   for name, frame in [('train', train), ('validation', val), ('test', test)]},
        'excluded_train_exact_duplicates': original_train_count - len(pool.iloc[train_idx][~pool.iloc[train_idx].review.isin(pd.concat([val.review, test.review]))]),
        'classification_report': classification_report(labels, predicted, labels=[0, 1], target_names=['not_useful', 'useful'], output_dict=True, zero_division=0),
        'confusion_matrix_labels': ['not_useful', 'useful'],
        'confusion_matrix': confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }
    (args.output / 'report.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    predictions = test[['recommendationid', 'appid', 'review', 'label']].copy()
    predictions['predicted_label'] = [['not_useful', 'useful'][value] for value in predicted]
    predictions['useful_score'] = probabilities
    predictions['was_truncated'] = [length > args.max_length for length in sets['test'].lengths]
    predictions.to_csv(args.output / 'test_predictions.csv', index=False)
    model.save_pretrained(args.output / 'model')
    tokenizer.model_max_length = args.max_length
    tokenizer.save_pretrained(args.output / 'model')
    log_event({'event': 'run_completed', 'best_epoch': results['best_epoch'],
               'test_macro_f1': results['classification_report']['macro avg']['f1-score'],
               'test_accuracy': results['classification_report']['accuracy']})
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
