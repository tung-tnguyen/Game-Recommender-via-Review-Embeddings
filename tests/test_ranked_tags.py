import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_ranked_tags import evaluate, load_tags, tag_vectors


class RankedTagTests(unittest.TestCase):
    def test_import_preserves_manual_order_and_missing_weights(self):
        data = {'appid': 1, 'status': 'manually_supplied', 'source': 'user_screenshot',
                'tags': [{'name': 'B', 'rank': 2}, {'name': 'A', 'rank': 1}]}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'tags.jsonl'
            path.write_text(json.dumps(data) + '\n')
            tags = load_tags(path)
        self.assertEqual(tags['tag'].tolist(), ['A', 'B'])
        self.assertTrue(tags['steam_weight'].isna().all())

    def test_rank_weighting_and_missing_coverage(self):
        tags = pd.DataFrame([
            {'appid': 1, 'tag': 'shared', 'rank': 1},
            {'appid': 1, 'tag': 'other', 'rank': 10},
            {'appid': 2, 'tag': 'shared', 'rank': 1},
            {'appid': 2, 'tag': 'other', 'rank': 10},
            {'appid': 3, 'tag': 'other', 'rank': 1},
        ])
        ids, equal = tag_vectors(tags, 0)
        _, ranked = tag_vectors(tags, 1)
        self.assertTrue(np.allclose(np.linalg.norm(ranked, axis=1), 1))
        self.assertLess(ranked[0] @ ranked[2], equal[0] @ equal[2])
        result = evaluate([{'anchor': 1, 'candidate': 2, 'label': 2},
                           {'anchor': 1, 'candidate': 99, 'label': 0}], ids, ranked)
        self.assertEqual(result['pairs_missing_tags'], 1)
        self.assertAlmostEqual(result['ndcg_at_10'], 1)


if __name__ == '__main__':
    unittest.main()
