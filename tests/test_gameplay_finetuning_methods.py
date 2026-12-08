import unittest

import torch

from src.models.fine_tune_embeddings import freeze_lower_layers, make_triplets, parameter_counts


class TinyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = torch.nn.Linear(2, 2)
        self.encoder = torch.nn.Module()
        self.encoder.layer = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(6)])


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.component = torch.nn.Module()
        self.component.auto_model = TinyTransformer()

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.component


class FineTuningMethodTests(unittest.TestCase):
    def test_lower_layers_and_embeddings_are_frozen_then_unfrozen(self):
        model = TinyModel()
        freeze_lower_layers(model, 3)
        transformer = model[0].auto_model
        self.assertTrue(all(not p.requires_grad for p in transformer.embeddings.parameters()))
        for i, layer in enumerate(transformer.encoder.layer):
            self.assertTrue(all(p.requires_grad == (i >= 3) for p in layer.parameters()))
        self.assertLess(parameter_counts(model)['trainable_parameters'], parameter_counts(model)['total_parameters'])
        freeze_lower_layers(model, 0)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_invalid_layer_count_is_rejected(self):
        with self.assertRaises(ValueError):
            freeze_lower_layers(TinyModel(), 6)

    def test_both_positive_levels_are_used(self):
        pairs = [{'anchor': 1, 'candidate': 2, 'label': 2},
                 {'anchor': 1, 'candidate': 3, 'label': 1},
                 {'anchor': 1, 'candidate': 4, 'label': 0}]
        self.assertEqual(set(make_triplets(pairs)), {(1, 2, 4), (1, 3, 4)})


if __name__ == '__main__':
    unittest.main()
