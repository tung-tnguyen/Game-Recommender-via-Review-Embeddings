"""Freeze expanded gameplay splits without using evaluation labels for training."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

from scripts.prepare_similarity_expansion import canonical


OLD = Path('data/interim/aspect_similarity_500_draft.xlsx')
NEW = Path('data/interim/similarity_expansion/development_candidates.xlsx')
EVALUATION = Path('data/interim/similarity_expansion/evaluation_candidates.xlsx')
METADATA = Path('models/artifacts/baseline/metadata.json')


def workbook(path, expected_header):
    rows = list(load_workbook(path, read_only=True, data_only=True).active.values)
    if tuple(rows[0]) != expected_header:
        raise ValueError(f'Unexpected header in {path}')
    return rows[1:]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_old(rows, game_names):
    reverse = defaultdict(list)
    for appid, name in game_names.items():
        reverse[name].append(int(appid))
    output, skipped = [], []
    for anchor, candidate, label, _ in rows:
        if str(label) not in {'0', '1', '2'}:
            raise ValueError(f'Missing gameplay label: {anchor} / {candidate}')
        if len(reverse[anchor]) != 1 or len(reverse[candidate]) != 1:
            skipped.append({'anchor': anchor, 'candidate': candidate,
                            'reason': 'ambiguous or missing app ID'})
            continue
        output.append({'anchor': reverse[anchor][0], 'candidate': reverse[candidate][0],
                       'label': int(label)})
    return output, skipped


def resolve_new(rows, game_names):
    output = []
    for anchor_id, anchor_name, candidate_id, candidate_name, label, _ in rows:
        if game_names.get(str(anchor_id)) != anchor_name or game_names.get(str(candidate_id)) != candidate_name:
            raise ValueError(f'App ID/name mismatch: {anchor_name} / {candidate_name}')
        if str(label) not in {'0', '1', '2'}:
            raise ValueError(f'Missing gameplay label: {anchor_name} / {candidate_name}')
        output.append({'anchor': int(anchor_id), 'candidate': int(candidate_id), 'label': int(label)})
    return output


def audit_pairs(pairs, game_names):
    directed = set()
    labels = defaultdict(set)
    for pair in pairs:
        a, b = pair['anchor'], pair['candidate']
        a_name, b_name = canonical(game_names[str(a)]), canonical(game_names[str(b)])
        if a == b or a_name == b_name:
            raise ValueError(f'Self/edition pair: {a} / {b}')
        if (a_name, b_name) in directed:
            raise ValueError(f'Duplicate directed pair: {a} / {b}')
        directed.add((a_name, b_name))
        key = tuple(sorted((a_name, b_name)))
        labels[key].add(pair['label'])
    conflicts = [key for key, values in labels.items() if len(values) > 1]
    if conflicts:
        raise ValueError(f'Conflicting reverse or edition labels: {conflicts}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/interim/gameplay_expanded_split.json'))
    parser.add_argument('--evaluation-output', type=Path, default=Path('data/interim/gameplay_reserved_evaluation.json'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--validation-anchors', type=int, default=12)
    args = parser.parse_args()
    for path in (args.output, args.evaluation_output):
        if path.exists():
            raise FileExistsError(f'Refusing to overwrite {path}')
    names = json.loads(METADATA.read_text())['games']
    old_rows = workbook(OLD, ('Anchor', 'Candidate', 'Gameplay', 'Story and themes'))
    header = ('anchor_appid', 'anchor_game', 'candidate_appid', 'candidate_game', 'gameplay', 'story_and_themes')
    old, skipped = resolve_old(old_rows, names)
    development = old + resolve_new(workbook(NEW, header), names)
    evaluation = resolve_new(workbook(EVALUATION, header), names)
    audit_pairs(development, names)
    audit_pairs(evaluation, names)
    reserved = {p['anchor'] for p in evaluation}
    reserved_names = {canonical(names[str(i)]) for i in reserved}
    if any(canonical(names[str(p[k])]) in reserved_names for p in development for k in ('anchor', 'candidate')):
        raise ValueError('A reserved evaluation anchor or edition appears in development')
    anchors = sorted({p['anchor'] for p in development})
    heldout = set(random.Random(args.seed).sample(anchors, args.validation_anchors))
    heldout_names = {canonical(names[str(i)]) for i in heldout}
    validation = [p for p in development if p['anchor'] in heldout]
    train = [p for p in development if p['anchor'] not in heldout and
             canonical(names[str(p['candidate'])]) not in heldout_names]
    omitted = len(development) - len(train) - len(validation)
    train_keys = {tuple(sorted((canonical(names[str(p['anchor'])]), canonical(names[str(p['candidate'])])))) for p in train}
    val_keys = {tuple(sorted((canonical(names[str(p['anchor'])]), canonical(names[str(p['candidate'])])))) for p in validation}
    eval_keys = {tuple(sorted((canonical(names[str(p['anchor'])]), canonical(names[str(p['candidate'])])))) for p in evaluation}
    if train_keys & val_keys or (train_keys | val_keys) & eval_keys:
        raise ValueError('Pair leakage between partitions')
    source_hashes = {str(path): sha256(path) for path in (OLD, NEW, EVALUATION, METADATA)}
    common = {'seed': args.seed, 'source_sha256': source_hashes,
              'note': 'AI-drafted and partially reviewed labels; not an independent final test.'}
    split = {**common, 'heldout_anchor_ids': sorted(heldout), 'train_pairs': train,
             'validation_pairs': validation, 'skipped_ambiguous': skipped,
             'omitted_validation_anchor_candidates': omitted}
    reserved_data = {**common, 'reserved_anchor_ids': sorted(reserved), 'evaluation_pairs': evaluation}
    for path, obj in ((args.output, split), (args.evaluation_output, reserved_data)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            json.dump(obj, f, indent=2)
            f.write('\n')
    for title, pairs in [('train', train), ('validation', validation), ('reserved evaluation', evaluation)]:
        print(title, 'pairs:', len(pairs), 'anchors:', len({p['anchor'] for p in pairs}),
              'labels:', dict(sorted(Counter(p['label'] for p in pairs).items())))
    print('ambiguous old rows skipped:', len(skipped), 'validation-anchor candidates omitted:', omitted)


if __name__ == '__main__':
    main()
