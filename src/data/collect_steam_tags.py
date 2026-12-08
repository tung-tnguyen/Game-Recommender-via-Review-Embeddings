"""Snapshot community tags directly from Steam without changing project data."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


ITEMS_URL = 'https://api.steampowered.com/IStoreBrowseService/GetItems/v1/'
TAG_NAMES_URL = 'https://api.steampowered.com/IStoreService/GetTagList/v1/'


def get_json(session, url, params, attempts=4):
    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=30)
            if response.status_code == 429 or 500 <= response.status_code < 600:
                if attempt == attempts - 1:
                    response.raise_for_status()
                retry_after = response.headers.get('Retry-After', '')
                delay = float(retry_after) if retry_after.isdecimal() else 2 ** (attempt + 1)
                time.sleep(min(delay, 120))
                continue
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f'Failed to retrieve {url}')


def parse_tag_names(payload):
    response = payload.get('response', {})
    tags = response.get('tags')
    if not isinstance(tags, list) or not tags:
        raise ValueError('Steam tag-name response has no tag list')
    names = {int(tag['tagid']): tag['name'] for tag in tags if 'tagid' in tag and tag.get('name')}
    if not names:
        raise ValueError('Steam tag-name response has no usable names')
    return names, response.get('version_hash')


def parse_items(appids, items, names, version, collected_at):
    if not isinstance(items, list):
        raise ValueError('Steam item response does not contain a store_items list')
    by_id = {}
    for item in items:
        if 'appid' not in item:
            continue
        appid = int(item['appid'])
        if appid in by_id:
            raise ValueError(f'Duplicate response for app {appid}')
        by_id[appid] = item
    records = []
    for appid in appids:
        item = by_id.get(appid)
        record = {'appid': appid, 'name': None, 'status': 'not_returned', 'tags': [],
                  'collected_at_utc': collected_at, 'tag_list_version': version,
                  'source': 'steam_store_browse', 'language': 'english', 'country': 'US'}
        if item is None:
            records.append(record)
            continue
        record['name'] = item.get('name')
        record['steam_success'] = item.get('success')
        record['visible'] = item.get('visible')
        if item.get('success') != 1:
            record['status'] = 'unavailable'
            records.append(record)
            continue
        tags = item.get('tags')
        if tags is None:
            tags = [{'tagid': tagid} for tagid in item.get('tagids', [])]
        if not isinstance(tags, list):
            raise ValueError(f'Unexpected tag format for app {appid}')
        seen = set()
        for tag in tags:
            tagid = int(tag['tagid'])
            if tagid in seen:
                continue
            seen.add(tagid)
            record['tags'].append({'tagid': tagid, 'name': names.get(tagid),
                                   'rank': len(record['tags']) + 1, 'weight': tag.get('weight')})
        if not record['tags']:
            record['status'] = 'no_tags_returned'
        elif any(tag['name'] is None for tag in record['tags']):
            record['status'] = 'unknown_tag_names'
        else:
            record['status'] = 'ok'
        records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', type=Path, default=Path('data/processed/games.parquet'))
    parser.add_argument('--output', type=Path, required=True, help='New JSONL snapshot; never overwritten')
    parser.add_argument('--appids', help='Optional comma-separated Steam app IDs for a small pilot')
    parser.add_argument('--exclude-appids', default='224600,100,10190,42710,202990',
                        help='Comma-separated app IDs to exclude from collection')
    parser.add_argument('--batch-size', type=int, default=25)
    parser.add_argument('--delay-seconds', type=float, default=1.5)
    parser.add_argument('--tag-count', type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 50 or args.delay_seconds < 1 or not 1 <= args.tag_count <= 50:
        parser.error('Use batch size 1-50, delay at least 1 second, and tag count 1-50')
    games = pd.read_parquet(args.games)
    excluded = {int(value.strip()) for value in args.exclude_appids.split(',') if value.strip()}
    all_ids = sorted(set(games.appid.astype(int)) - excluded)
    if args.appids:
        appids = list(dict.fromkeys(int(value.strip()) for value in args.appids.split(',')))
        unknown = set(appids) - set(all_ids)
        if unknown:
            parser.error(f'App IDs absent from processed games: {sorted(unknown)}')
    else:
        appids = all_ids
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({'User-Agent': 'GameRecommenderResearch/1.0'})
    names, version = parse_tag_names(get_json(session, TAG_NAMES_URL, {'language': 'english'}))
    counts = {}
    # Exclusive creation protects earlier snapshots; completed batches are flushed.
    with args.output.open('x', encoding='utf-8') as stream:
        for start in range(0, len(appids), args.batch_size):
            time.sleep(args.delay_seconds)
            batch = appids[start:start + args.batch_size]
            request = {'ids': [{'appid': appid} for appid in batch],
                       'context': {'language': 'english', 'country_code': 'US', 'steam_realm': 1},
                       'data_request': {'include_basic_info': True, 'include_tag_count': args.tag_count}}
            payload = get_json(session, ITEMS_URL, {'input_json': json.dumps(request, separators=(',', ':'))})
            collected = datetime.now(timezone.utc).isoformat()
            records = parse_items(batch, payload.get('response', {}).get('store_items'), names, version, collected)
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                counts[record['status']] = counts.get(record['status'], 0) + 1
            stream.flush()
            print(f'Collected {start + len(batch)}/{len(appids)}: {counts}', flush=True)
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
