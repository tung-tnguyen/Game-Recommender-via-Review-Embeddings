"""Export approved review labels from the labeled workbook to CSV."""

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook


def cell_text(value):
    if value is None:
        return ''
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def export(input_path, output_path, include_all):
    if output_path.exists():
        raise FileExistsError(f'Refusing to overwrite {output_path}')
    workbook = load_workbook(input_path, read_only=True, data_only=True)
    try:
        rows = list(workbook.worksheets[0].iter_rows(values_only=True))
    finally:
        workbook.close()
    if len(rows) != 1171:
        raise ValueError(f'Expected 1,170 labeled reviews; found {len(rows) - 1}')
    header = list(rows[0])
    if 'label_source' not in header or 'recommendationid' not in header:
        raise ValueError('Workbook is missing required columns')
    source, review_id = header.index('label_source'), header.index('recommendationid')
    approved = rows[1:] if include_all else rows[1:671]
    if (any(row[source] != 'user_reviewed' for row in approved[:170]) or
            any(row[source] != 'codex_draft' for row in approved[170:])):
        raise ValueError('Unexpected label source ordering; inspect the workbook')
    ids = [cell_text(row[review_id]).strip() for row in approved]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError('Review IDs are missing or duplicated')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_ALL, lineterminator='\n')
        writer.writerow(header)
        writer.writerows([cell_text(value) for value in row[:len(header)]] for row in approved)
    return len(approved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('data/interim/review_labels_1170.xlsx'))
    parser.add_argument('--all', action='store_true', help='Export all 1,170 labels; default is the original 670-label subset')
    parser.add_argument('--output', type=Path, help='Output CSV (existing files are never overwritten)')
    args = parser.parse_args()
    count = 1170 if args.all else 670
    output = args.output or Path(f'data/interim/review_labels_approved_{count}.csv')
    print(f'Exported {export(args.input, output, args.all)} approved reviews to {output}')


if __name__ == '__main__':
    main()
