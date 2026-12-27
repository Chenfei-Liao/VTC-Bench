import unittest
from types import SimpleNamespace

import torch
from torch import nn

from vtcbench.compression import (
    compression,
    incoming_attention,
    prumerge_plus,
    visionzip,
)


class CompressionTest(unittest.TestCase):
    def test_chunked_scores(self):
        q, k = torch.randn(2, 3, 259, 4)
        for causal in (False, True):
            scores = q @ k.transpose(1, 2) / 2
            if causal:
                scores.masked_fill_(
                    torch.ones(259, 259, dtype=torch.bool).triu(1), -torch.inf
                )
            expected = scores.softmax(-1).mean((0, 1))
            torch.testing.assert_close(incoming_attention(q, k, causal), expected)

    def test_visionzip_split_and_merge(self):
        features = torch.arange(32.0)[:, None]
        scores = torch.arange(32.0)
        values, indices = visionzip(features, scores, torch.ones(128, 2, 3), 0.25)
        self.assertEqual(indices.tolist(), [0, 26, 27, 28, 29, 30, 31])
        self.assertEqual(values[:, 0].tolist(), [13, 26, 27, 28, 29, 30, 31])

    def test_prumerge_centers_match_positions(self):
        features = torch.arange(8.0)[:, None]
        scores = torch.zeros(8)
        scores[7] = 0.5
        values, indices = prumerge_plus(features, scores, torch.ones(32, 2, 3), 0.5)
        self.assertEqual(indices.tolist(), [0, 2, 4, 7])
        self.assertEqual(values[:, 0].tolist(), [3.5, 5.5, 7.5, 7])

    def test_fastv_cleanup_on_failure(self):
        layers = [nn.Identity() for _ in range(3)]
        layers[1].self_attn = nn.Identity()
        decoder = SimpleNamespace(layers=layers, get_retained_image_token=None)
        config = SimpleNamespace(image_token_id=1, DART_config="old")
        model = SimpleNamespace(model=decoder, config=config)
        inputs = SimpleNamespace(
            input_ids=torch.tensor([[0, 1, 1, 1, 1, 2]]), image_grid_thw=[[1, 4, 4]]
        )
        with (
            self.assertRaisesRegex(RuntimeError, "abort"),
            compression(model, inputs, 0.5, "fastv") as stats,
        ):
            q = torch.ones(1, 1, 6, 4)
            layers[1].self_attn((q, q, q))
            self.assertEqual(decoder.get_retained_image_token().tolist(), [1, 2])
            layers[2](torch.ones(1, 4, 4))
            layers[2](torch.ones(1, 1, 4))
            self.assertEqual(stats.retained, 2)
            raise RuntimeError("abort")
        self.assertEqual(config.DART_config, "old")
        self.assertIsNone(decoder.get_retained_image_token)
        self.assertFalse(layers[1].self_attn._forward_hooks)
        self.assertFalse(layers[2]._forward_pre_hooks)
        with compression(model, inputs, None, "visionzip") as stats:
            self.assertIsNone(config.DART_config)
            self.assertEqual(stats.retained, 4)
