import unittest

from src.data.collect_steam_tags import parse_items, parse_tag_names


class SteamTagParsingTests(unittest.TestCase):
    def test_names_and_ranked_tags(self):
        names, version = parse_tag_names({'response': {'version_hash': 'v', 'tags': [{'tagid': 4, 'name': 'Action'}]}})
        rows = parse_items([7], [{'appid': 7, 'success': 1, 'name': 'Game', 'tags': [{'tagid': 4, 'weight': 8}]}], names, version, 'now')
        self.assertEqual(rows[0]['status'], 'ok')
        self.assertEqual(rows[0]['tags'][0], {'tagid': 4, 'name': 'Action', 'rank': 1, 'weight': 8})

    def test_empty_and_absent_are_not_treated_as_successful_tag_lists(self):
        rows = parse_items([1, 2], [{'appid': 1, 'success': 1, 'tags': []}], {}, None, 'now')
        self.assertEqual([r['status'] for r in rows], ['no_tags_returned', 'not_returned'])

    def test_unknown_names_are_explicit(self):
        rows = parse_items([1], [{'appid': 1, 'success': 1, 'tagids': [99]}], {}, None, 'now')
        self.assertEqual(rows[0]['status'], 'unknown_tag_names')
        self.assertIsNone(rows[0]['tags'][0]['name'])

    def test_duplicate_responses_fail(self):
        with self.assertRaises(ValueError):
            parse_items([1], [{'appid': 1}, {'appid': 1}], {}, None, 'now')


if __name__ == '__main__':
    unittest.main()
