import unittest

from scripts.prepare_expanded_gameplay_experiment import audit_pairs, resolve_new, resolve_old


class GameplaySplitChecks(unittest.TestCase):
    def test_ambiguous_legacy_names_are_skipped(self):
        names = {'1': 'Anchor', '2': 'Shared', '3': 'Shared'}
        pairs, skipped = resolve_old([('Anchor', 'Shared', '1', '0')], names)
        self.assertEqual(pairs, [])
        self.assertEqual(len(skipped), 1)

    def test_mismatched_id_and_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            resolve_new([('1', 'Wrong', '2', 'Candidate', '1', '0')],
                        {'1': 'Anchor', '2': 'Candidate'})

    def test_conflicting_reverse_labels_are_rejected(self):
        pairs = [{'anchor': 1, 'candidate': 2, 'label': 0},
                 {'anchor': 2, 'candidate': 1, 'label': 2}]
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            audit_pairs(pairs, {'1': 'First', '2': 'Second'})

    def test_same_game_editions_are_rejected(self):
        pairs = [{'anchor': 1, 'candidate': 2, 'label': 2}]
        with self.assertRaisesRegex(ValueError, 'Self/edition'):
            audit_pairs(pairs, {'1': 'Grand Theft Auto V Legacy',
                                '2': 'Grand Theft Auto V Enhanced'})


if __name__ == '__main__':
    unittest.main()
