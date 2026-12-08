import tempfile
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pandas as pd
import torch

from src.models.fine_tune_embeddings import embed_games, load_game_reviews


class FakeEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(20, 5)

    def tokenize(self, texts):
        return {'input_ids': torch.tensor([[int(text)] for text in texts])}

    def forward(self, features):
        return {'sentence_embedding': self.embedding(features['input_ids']).mean(dim=1)}


class AllReviewTests(unittest.TestCase):
    def test_zero_cap_loads_all_in_selection_order(self):
        frame = pd.DataFrame({'appid': [1, 1, 1, 2], 'review': ['b', 'a', 'c', 'no'],
                              'recommendationid': ['2', '1', '3', '4'],
                              'selection_rank_within_game': [2, 1, 3, 1],
                              'selected_for_representation': [True, True, True, False]})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'reviews.parquet'
            frame.to_parquet(path, index=False)
            self.assertEqual(load_game_reviews(path, {1, 2}, 0), {1: ['a', 'b', 'c']})
            self.assertEqual(load_game_reviews(path, {1}, 2), {1: ['a', 'b']})

    def test_checkpointed_microbatches_match_full_values_and_gradients(self):
        torch.manual_seed(42)
        model = FakeEncoder()
        model.train()
        reviews = {1: ['1', '2', '3'], 2: ['4', '5']}
        full = embed_games(model, [1, 2], reviews, 'cpu')
        full[0, 0].backward()
        expected_gradient = model.embedding.weight.grad.clone()
        model.zero_grad()
        micro = embed_games(model, [1, 2], reviews, 'cpu', 2, True)
        micro[0, 0].backward()
        self.assertTrue(torch.allclose(full, micro, atol=1e-6))
        self.assertTrue(torch.allclose(expected_gradient, model.embedding.weight.grad, atol=1e-6))

    def test_training_cli_with_all_reviews_and_checkpointing(self):
        cache = Path.home() / '.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'
        if not cache.exists():
            self.skipTest('MiniLM is not cached locally')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pairs = [{'anchor': 1, 'candidate': 2, 'label': 2},
                     {'anchor': 1, 'candidate': 3, 'label': 0}]
            (root / 'split.json').write_text(json.dumps({'train_pairs': pairs,
                'validation_pairs': pairs, 'heldout_anchor_ids': [1]}))
            pd.DataFrame({'appid': [1, 1, 2, 3], 'review': ['magic combat', 'explore dungeons',
                          'combat and bosses', 'farm crops'], 'recommendationid': ['1', '2', '3', '4'],
                          'selection_rank_within_game': [1, 2, 1, 1],
                          'selected_for_representation': [True] * 4}).to_parquet(root / 'reviews.parquet')
            env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='2')
            command = [sys.executable, '-m', 'src.models.fine_tune_embeddings',
                       '--split', str(root / 'split.json'), '--reviews', str(root / 'reviews.parquet'),
                       '--output', str(root / 'run'), '--epochs', '1', '--batch-size', '1',
                       '--reviews-per-game', '0', '--encoding-batch-size', '2', '--activation-checkpointing',
                       '--require-complete-coverage', '--log-every', '1', '--max-length', '32', '--local-files-only']
            subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=90)
            config = json.loads((root / 'run' / 'config.json').read_text())
            self.assertEqual(config['reviews_per_game'], 0)
            self.assertEqual(len((root / 'run' / 'training_log.jsonl').read_text().splitlines()), 2)
            self.assertEqual(len((root / 'run' / 'step_log.jsonl').read_text().splitlines()), 1)


if __name__ == '__main__':
    unittest.main()
