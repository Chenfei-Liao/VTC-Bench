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
            import torch.nn as nn
            from llava.constants import IMAGE_TOKEN_INDEX
            from llava.model.language_model.llava_qwen import (
                LlavaQwenConfig,
                LlavaQwenForCausalLM,
            )
            from llava.model.multimodal_encoder.siglip_encoder import (
                SigLipVisionConfig,
                SigLipVisionModel,
                SigLipVisionTower,
            )
        except ImportError:
            self.skipTest("requires EffiVLM-Bench llava and requirements-llava.txt")

        device = os.environ.get("LLAVA_TEST_DEVICE", "cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        # Build a tiny original LlavaQwenForCausalLM with a 26-layer SigLIP tower
        # (index 24 = penultimate for VisionZip, index 25 = last for PruMerge+).
        vision_cfg = SigLipVisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=26,
            num_attention_heads=4,
            image_size=27 * 14,
            patch_size=14,
        )
        cfg = LlavaQwenConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            mm_hidden_size=32,
            mm_projector_type="linear",
            mm_patch_merge_type="spatial_unpad",
            mm_newline_position="one_token",
            image_aspect_ratio="anyres_max_9",
            image_grid_pinpoints=[[378, 378]],
            eos_token_id=None,
            pad_token_id=0,
        )
        cfg._attn_implementation = "eager"

        model = LlavaQwenForCausalLM(cfg)
        tower = SigLipVisionTower.__new__(SigLipVisionTower)
        nn.Module.__init__(tower)
        tower.is_loaded = True
        tower.vision_tower_name = "tiny-siglip"
        tower.vision_tower = SigLipVisionModel(vision_cfg)
        tower.vision_tower.vision_model.head = nn.Identity()
        tower.cfg_only = vision_cfg
        tower.config = vision_cfg
        model.model.vision_tower = tower
        model.model.mm_projector = nn.Linear(32, 32)
        model.model.image_newline = nn.Parameter(torch.zeros(32))
        model = model.eval().to(device, dtype)

        engine = Llava.__new__(Llava)
        engine.model = model
        engine.max_new_tokens = 3
        engine.tokenizer = SimpleNamespace(
            batch_decode=lambda ids, **kw: [str(ids.shape[1])]
        )

        ids = torch.tensor([[1, 5, IMAGE_TOKEN_INDEX, 6, 7, 8, 9]], device=device)
        images = [torch.randn(2, 3, 378, 378, device=device, dtype=dtype)]
        inputs = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "pad_token_id": 0,
            "images": images,
            "image_sizes": [(378, 378)],
            "_text_tokens": int(ids.size(1)) - 1,
        }

        lengths = []
        last = engine.model.model.layers[-1]
        with last.register_forward_pre_hook(
            lambda layer, args: lengths.append(args[0].shape[1])
        ):
            _, full_tokens = engine.predict(inputs, None, "dart")
            self.assertGreater(full_tokens, 100)
            self.assertEqual(lengths, [full_tokens + 6, 1, 1])

            for method, budget in [
                ("dart", 0.25),
                ("fastv", 0.25),
                ("visionzip", 0.25),
                ("prumerge+", 0.25),
                ("dart", 0.01),
            ]:
                with self.subTest(method=method, budget=budget):
                    lengths.clear()
                    text, count = engine.predict(inputs, budget, method)
                    self.assertEqual(text, "3")
                    self.assertLess(count, full_tokens)
                    self.assertGreater(count, 0)
                    self.assertEqual(lengths, [count + 6, 1, 1])

            # Confirm original unpatched behavior is fully restored afterwards.
            lengths.clear()
            self.assertEqual(engine.predict(inputs, None, "dart"), ("3", full_tokens))
            self.assertEqual(lengths, [full_tokens + 6, 1, 1])

        self.assertEqual(len(last._forward_pre_hooks), 0)
