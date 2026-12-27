import os
import unittest
from types import SimpleNamespace

from vtcbench.llava import Llava


class TestLlava(unittest.TestCase):
    def test_invalid_budget(self):
        engine = Llava.__new__(Llava)
        for budget in (0, -1, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                engine.predict({}, budget)
        with self.assertRaises(ValueError):
            engine.predict({}, 0.25, "unknown")

    def test_tiny_onevision(self):
        try:
            import torch
            from transformers import (
                LlavaOnevisionConfig,
                LlavaOnevisionForConditionalGeneration,
            )
        except ImportError:
            self.skipTest("requires requirements-llava.txt")
        device = os.environ.get("LLAVA_TEST_DEVICE", "cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        cfg = LlavaOnevisionConfig(
            image_token_index=3,
            video_token_index=4,
            image_grid_pinpoints=[[16, 16]],
            vision_feature_layer=-1,
            vision_feature_select_strategy="full",
            vision_config={
                "model_type": "siglip_vision_model",
                "image_size": 16,
                "patch_size": 4,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_hidden_layers": 3,
                "vision_use_head": False,
            },
            text_config={
                "model_type": "qwen2",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_hidden_layers": 4,
                "vocab_size": 64,
                "eos_token_id": None,
                "pad_token_id": 0,
            },
            attn_implementation="sdpa",
        )
        engine = Llava.__new__(Llava)
        engine.model = (
            LlavaOnevisionForConditionalGeneration(cfg).eval().to(device, dtype)
        )
        engine.max_new_tokens = 3
        engine.processor = SimpleNamespace(
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: str(len(ids)))
        )
        ids = torch.tensor([[1, 5] + [3] * 36 + [6, 7, 8, 9]], device=device)
        inputs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "pixel_values": torch.randn(1, 2, 3, 16, 16, device=device, dtype=dtype),
            "image_sizes": torch.tensor([[16, 16]], device=device),
        }
        lengths = []
        last = engine.model.language_model.model.layers[-1]
        with last.register_forward_pre_hook(
            lambda layer, args: lengths.append(args[0].shape[1])
        ):
            for method, budget, count in [
                ("dart", None, 36),
                ("dart", 0.25, 9),
                ("fastv", 0.25, 9),
                ("visionzip", 0.25, 12),
                ("prumerge+", 0.25, 14),
                ("dart", 0.01, 1),
                ("dart", None, 36),
            ]:
                with self.subTest(method=method, budget=budget):
                    lengths.clear()
                    self.assertEqual(
                        engine.predict(inputs, budget, method), ("3", count)
                    )
                    self.assertEqual(lengths, [count + 6, 1, 1])
        self.assertEqual(len(last._forward_pre_hooks), 0)
