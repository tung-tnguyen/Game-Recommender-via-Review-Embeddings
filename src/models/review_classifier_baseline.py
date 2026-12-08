"""Evaluate a TF-IDF review classifier on held-out games."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path, help='Labeled CSV files')
    parser.add_argument('--test-size', type=float, default=0.2)
    parser.add_argument('--validation-size', type=float, default=0.0,
                        help='Fraction of training games reserved for validation')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--report', type=Path, help='Optional JSON report path (must not exist)')
    parser.add_argument('--predictions', type=Path, help='Optional test predictions CSV path (must not exist)')
    args = parser.parse_args()

    frames = [pd.read_csv(path, dtype={'recommendationid': str, 'appid': str}) for path in args.inputs]
    data = pd.concat(frames, ignore_index=True)
    required = {'recommendationid', 'appid', 'review', 'label'}
    if not required.issubset(data.columns):
        raise ValueError(f'Missing columns: {sorted(required - set(data.columns))}')
    if data['recommendationid'].isna().any() or data['recommendationid'].duplicated().any():
        raise ValueError('Review IDs must be present and unique across input files')
    if data[['appid', 'review', 'label']].isna().any().any():
        raise ValueError('Game IDs, review texts and labels must be present')
    if not data['label'].isin(['useful', 'not_useful']).all():
        raise ValueError('Labels must be useful or not_useful')

    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(data, data['label'], groups=data['appid']))
    train, test = data.iloc[train_idx], data.iloc[test_idx]
    validation = data.iloc[0:0]
    if args.validation_size:
        inner = GroupShuffleSplit(n_splits=1, test_size=args.validation_size, random_state=args.seed)
        inner_train, inner_validation = next(inner.split(train, groups=train['appid']))
        validation = train.iloc[inner_validation]
        train = train.iloc[inner_train]
    if train['label'].nunique() != 2 or test['label'].nunique() != 2:
        raise ValueError('Both classes must be present in the train and test sets')

    # Exclude exact repeated texts from training to avoid cross-game copy leakage.
    original_train_count = len(train)
    train = train[~train['review'].isin(pd.concat([validation['review'], test['review']]))]
    if train['label'].nunique() != 2:
        raise ValueError('Both classes must remain after removing shared review texts')
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True),
        LogisticRegression(max_iter=1000, class_weight='balanced', random_state=args.seed),
    )
    model.fit(train['review'], train['label'])
    predicted = model.predict(test['review'])
    majority = DummyClassifier(strategy='most_frequent')
    majority.fit(train['review'], train['label'])
    majority_predictions = majority.predict(test['review'])
    results = {
        'seed': args.seed,
        'train_reviews': len(train),
        'test_reviews': len(test),
        'train_games': train['appid'].nunique(),
        'test_games': test['appid'].nunique(),
        'validation_reviews': len(validation),
        'validation_games': validation['appid'].nunique(),
        'excluded_train_duplicates': original_train_count - len(train),
        'test_label_sources': test['label_source'].fillna('unknown').value_counts().to_dict()
        if 'label_source' in test else {'unknown': len(test)},
        'confusion_matrix_labels': ['not_useful', 'useful'],
        'confusion_matrix': confusion_matrix(test['label'], predicted, labels=['not_useful', 'useful']).tolist(),
        'report': classification_report(test['label'], predicted, output_dict=True, zero_division=0),
        'majority_baseline_report': classification_report(
            test['label'], majority_predictions, output_dict=True, zero_division=0
        ),
    }
    report = json.dumps(results, indent=2)
    print(report)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as file:
            file.write(report + '\n')
    if args.predictions:
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        output = test.copy()
        output['predicted_label'] = predicted
        output.to_csv(args.predictions, index=False, mode='x')


if __name__ == '__main__':
    main()
