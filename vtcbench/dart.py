"""Single-GPU Qwen2-VL adapter sharing the original DART decoder."""

from io import BytesIO
from threading import Lock

import torch
from PIL import Image
from Qwen2VL_DART import Qwen2VLForConditionalGeneration
from transformers import AutoProcessor

from .compression import compression

from .qwen_checkpoint import MAX_PIXELS, MIN_PIXELS, MODEL, REVISION


class Dart:
    max_new_tokens = 16

    def __init__(self, path):
        self._lock = Lock()
        self.processor = AutoProcessor.from_pretrained(
            path, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
        )
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()

    def prepare(self, image, prompt, scale=1):
        if scale > 1:
            image = image.resize(
                tuple(max(1, d // scale) for d in image.size), Image.Resampling.BICUBIC
            )
        # Match the original lmms-eval adapter's JPEG round trip.
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        image = Image.open(buffer).convert("RGB")
        # The bundled processor rejects a side shorter than one merged patch.
        if min(image.size) < 28:
            image = image.resize(
                tuple(max(28, d) for d in image.size), Image.Resampling.BICUBIC
            )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            },
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.processor(text=[text], images=[image], return_tensors="pt").to(
            "cuda"
        )

    @torch.inference_mode()
    def predict(self, inputs, budget=None, method="dart"):
        # Hooks and the DART config belong to one generation, including decode.
        with self._lock, compression(self.model, inputs, budget, method) as stats:
            output = self.model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
            )
        return (
            self.processor.tokenizer.decode(
                output[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
            ),
            stats.retained,
        )
