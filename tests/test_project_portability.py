import csv
import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

from scripts.evaluate_gameplay_tag_blends import build_parser
from scripts.export_approved_review_labels import cell_text, export


class ProjectPortabilityTests(unittest.TestCase):
    def test_evaluation_defaults_to_current_experiment(self):
        args = build_parser().parse_args([])
        self.assertEqual(args.run.name, 'gameplay-classifier-all-freeze-bottom-22463427-1')
        self.assertEqual(args.split.name, 'gameplay_classifier_split.json')
        self.assertEqual(args.reviews.name, 'classifier_review_candidates.parquet')
        self.assertEqual(args.example_weight, 0.75)
        self.assertEqual(args.example_tag_power, 0.0)

    def test_label_export_and_overwrite_guard(self):
        self.assertEqual(cell_text(True), 'true')
        self.assertEqual(cell_text(None), '')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(['recommendationid', 'label_source', 'selected'])
            for i in range(1170):
                sheet.append([i + 1, 'user_reviewed' if i < 170 else 'codex_draft', True])
            source, target = root / 'labels.xlsx', root / 'labels.csv'
            workbook.save(source)
            self.assertEqual(export(source, target, include_all=True), 1170)
            with target.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(len(rows), 1171)
            self.assertEqual(rows[1], ['1', 'user_reviewed', 'true'])
            with self.assertRaises(FileExistsError):
                export(source, target, include_all=True)


if __name__ == '__main__':
    unittest.main()
