"""LLaVA-OneVision adapter using the original EffiVLM-Bench codebase."""

import importlib.machinery
import logging
import sys
import types
import warnings
from contextlib import ExitStack, contextmanager

MODEL = "lmms-lab/llava-onevision-qwen2-7b-ov"
REVISION = "0b07bf7565e244cf4f39982249eafe8cd799d6dd"
VISION_MODEL = "google/siglip-so400m-patch14-384"
VISION_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"
METHODS = ("dart", "fastv", "visionzip", "prumerge+")

_KV_MOD = None


def _import_kv_modules():
    """Import EffiVLM-Bench compression modules without optional flash-attn/lmms_eval."""
    global _KV_MOD
    if _KV_MOD is not None:
        return _KV_MOD
    stubs = []
    for name in (
        "lmms_eval",
        "lmms_eval.utils",
        "flash_attention_softmax_n",
        "flash_attn",
        "flash_attn.bert_padding",
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
            sys.modules[name] = mod
            stubs.append(name)
    if "lmms_eval" in stubs:
        sys.modules["lmms_eval"].utils = sys.modules["lmms_eval.utils"]
        sys.modules["lmms_eval.utils"].eval_logger = logging.getLogger("lmms_eval")
    if "flash_attention_softmax_n" in stubs:
        sys.modules["flash_attention_softmax_n"].softmax_n = None
    if "flash_attn" in stubs:
        sys.modules["flash_attn"].flash_attn_func = None
        sys.modules["flash_attn"].flash_attn_varlen_func = None
        sys.modules["flash_attn"].bert_padding = sys.modules["flash_attn.bert_padding"]
        sys.modules["flash_attn.bert_padding"].index_first_axis = None
        sys.modules["flash_attn.bert_padding"].pad_input = None
        sys.modules["flash_attn.bert_padding"].unpad_input = None
    try:
        from kv_cache_compression import qwen_model, siglip_model

        _KV_MOD = (qwen_model, siglip_model)
        return _KV_MOD
    finally:
        for name in stubs:
            sys.modules.pop(name, None)


def _dart(states, keys, start, end, count):
    import torch
    from torch.nn.functional import normalize

    # Four image and four post-image text pivots ranked by key L1 norm.
    scores = keys[0].float().abs().sum((0, 2))
    image = scores[start:end].topk(min(4, count)).indices
    text = scores[end:].topk(min(4, len(scores) - end)).indices + end
    pivots = torch.cat((image + start, text))
    vectors = normalize(states[0].float(), dim=-1)
    distance = -(vectors[pivots] @ vectors[start:end].T)
    selected = torch.zeros(end - start, dtype=torch.bool, device=states.device)
    selected[image] = True
    quota, extra = divmod(count - len(image), len(pivots))
    for i, row in enumerate(distance):
        k = quota + (i < extra)
        selected[row.masked_fill(selected, -torch.inf).topk(k).indices] = True
    return selected.nonzero().flatten()


@contextmanager
def _patch_method(model, method, budget, stats):
    """Apply and cleanly revert the requested compression method for one generation."""
    import torch
    from llava.model.language_model.llava_qwen import LlavaQwenForCausalLM
    from llava.model.llava_arch import LlavaMetaForCausalLM
    from llava.model.multimodal_encoder.siglip_encoder import (
        SigLipAttention,
        SigLipEncoderLayer,
        SigLipVisionTower,
    )

    if budget is None:
        yield None
        return

    qwen_model, siglip_model = _import_kv_modules()
    saved_cls = []
    saved_inst = []

    def set_cls(cls, attr, value):
        had = attr in cls.__dict__
        old = cls.__dict__.get(attr)
        saved_cls.append((cls, attr, had, old))
        setattr(cls, attr, value)

    def set_inst(obj, attr, value):
        had = attr in obj.__dict__
        old = obj.__dict__.get(attr)
        saved_inst.append((obj, attr, had, old))
        setattr(obj, attr, value)

    try:
        if method == "fastv":
            for layer in model.model.layers:
                attn = layer.self_attn
                set_inst(
                    attn,
                    "forward",
                    types.MethodType(qwen_model.qwen_attention_forward_fastv, attn),
                )
                set_inst(attn, "target_layer_idx", 2)
            set_inst(
                model.model,
                "forward",
                types.MethodType(qwen_model.qwen_model_forward_fastv, model.model),
            )
            set_inst(model.model, "target_layer_idx", 2)
            set_inst(model.model, "budgets", budget)
            set_inst(model.model, "origin", False)
            yield "fastv"

        elif method == "visionzip":
            set_cls(SigLipVisionTower, "budgets", budget)
            set_cls(
                SigLipVisionTower, "forward", siglip_model.siglip_vision_tower_forward
            )
            set_cls(
                SigLipEncoderLayer, "forward", siglip_model.siglip_EncoderLayer_forward
            )
            set_cls(SigLipAttention, "forward", siglip_model.siglip_attention_forward)
            set_cls(
                LlavaMetaForCausalLM,
                "encode_images_visionzip",
                siglip_model.encode_images_visionzip,
            )
            set_cls(
                LlavaMetaForCausalLM,
                "encode_images_visionzip_simple",
                siglip_model.encode_images_visionzip_simple,
            )
            set_cls(
                LlavaQwenForCausalLM,
                "prepare_inputs_labels_for_multimodal",
                siglip_model.prepare_inputs_labels_for_multimodal_visionzip,
            )
            yield "visionzip"

        elif method == "prumerge+":
            set_cls(SigLipVisionTower, "budgets", budget)
            set_cls(
                SigLipVisionTower,
                "forward",
                siglip_model.siglip_vision_tower_forward_prumerge_plus,
            )
            set_cls(
                LlavaMetaForCausalLM,
                "encode_images_prumerge_plus",
                siglip_model.encode_images_prumerge_plus,
            )
            set_cls(
                LlavaMetaForCausalLM,
                "encode_images_prumerge_plus_simple",
                siglip_model.encode_images_prumerge_plus_simple,
            )
            set_cls(
                LlavaQwenForCausalLM,
                "prepare_inputs_labels_for_multimodal",
                siglip_model.prepare_inputs_labels_for_multimodal_prumerge_plus,
            )
            yield "prumerge+"

        elif method == "dart":
            decoder = model.model
            keep = None

            def prune(layer, args, kwargs):
                nonlocal keep
                states = args[0]
                if states.size(1) == 1:
                    return
                if keep is None:
                    mask = torch.as_tensor(decoder.text_image_mask[0])
                    visual = (~mask).nonzero(as_tuple=True)[0]
                    start = int(visual[0])
                    end = int(visual[-1]) + 1
                    n = end - start
                    count = max(1, int(budget * n))
                    stats["retained"] = count
                    keys = kwargs["past_key_value"].key_cache[1]
                    chosen = _dart(decoder.norm(states), keys, start, end, count)
                    ids = torch.arange(states.size(1), device=states.device)
                    keep = torch.cat((ids[:start], chosen + start, ids[end:]))
                    states = states[:, keep]
                cos, sin = kwargs["position_embeddings"]
                kwargs["position_embeddings"] = (cos[:, keep], sin[:, keep])
                kwargs["position_ids"] = keep.unsqueeze(0)
                if kwargs.get("attention_mask") is not None:
                    m = kwargs["attention_mask"]
                    kwargs["attention_mask"] = m[:, :, : states.size(1), : states.size(1)]
                if kwargs.get("cache_position") is not None:
                    kwargs["cache_position"] = kwargs["cache_position"][keep]
                return (states,), kwargs

            with ExitStack() as hooks:
                for layer in decoder.layers[2:]:
                    hooks.enter_context(
                        layer.register_forward_pre_hook(prune, with_kwargs=True)
                    )
                # Use fastv's mask path so LlavaQwenForCausalLM sets decoder.text_image_mask.
                yield "fastv"
        else:
            raise ValueError(f"Unknown method: {method}")
    finally:
        for obj, attr, had, old in reversed(saved_inst):
            if had:
                setattr(obj, attr, old)
            elif attr in obj.__dict__:
                delattr(obj, attr)
        for cls, attr, had, old in reversed(saved_cls):
            if had:
                setattr(cls, attr, old)
            elif attr in cls.__dict__:
                delattr(cls, attr)


class Llava:
    def __init__(self, path=None):
        import torch

        warnings.filterwarnings("ignore")
        torch.backends.cuda.matmul.allow_tf32 = True

        from llava.model.builder import load_pretrained_model

        if path is None:
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                MODEL,
                revision=REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
            )
            vision_path = snapshot_download(
                VISION_MODEL,
                revision=VISION_REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.bin", "*.txt"],
            )
            overwrite_config = {
                "mm_spatial_pool_stride": 2,
                "mm_spatial_pool_mode": "bilinear",
                "mm_vision_tower": vision_path,
            }
        else:
            overwrite_config = {
                "mm_spatial_pool_stride": 2,
                "mm_spatial_pool_mode": "bilinear",
            }

        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            path,
            None,
            "llava_qwen",
            device_map="cuda:0",
            attn_implementation="eager",
            multimodal=True,
            overwrite_config=overwrite_config,
        )
        self.model.eval()
        self.max_new_tokens = 16

    def prepare(self, image, prompt, scale=1):
        import torch
        from PIL import Image
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        if scale < 1:
            raise ValueError("scale must be >= 1")
        image = image.convert("RGB")
        if scale > 1:
            image = image.resize(
                tuple(max(1, int(d / scale)) for d in image.size),
                Image.Resampling.BICUBIC,
            )
        device = next(self.model.parameters()).device
        image_tensor = process_images([image], self.image_processor, self.model.config)
        if isinstance(image_tensor, list):
            image_tensor = [
                x.to(dtype=torch.float16, device=device).to(dtype=torch.bfloat16)
                for x in image_tensor
            ]
        else:
            image_tensor = image_tensor.to(dtype=torch.float16, device=device).to(
                dtype=torch.bfloat16
            )

        question = (
            prompt
            if DEFAULT_IMAGE_TOKEN in prompt
            else f"{DEFAULT_IMAGE_TOKEN}\n{prompt}"
        )
        conv = conv_templates["qwen_1_5"].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        input_ids = (
            tokenizer_image_token(
                conv.get_prompt(),
                self.tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            )
            .unsqueeze(0)
            .to(device)
        )
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else self.tokenizer.eos_token_id
        )
        attention_mask = input_ids.ne(pad_id).to(device)
        text_tokens = int(input_ids.size(1)) - 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pad_token_id": pad_id,
            "images": image_tensor,
            "image_sizes": [image.size],
            "_text_tokens": text_tokens,
        }

    def predict(self, inputs, budget=None, method="dart"):
        import torch

        if budget is not None and (method not in METHODS or not 0 < budget <= 1):
            raise ValueError(f"expected method in {METHODS} and 0 < budget <= 1")

        stats = {}
        decoder = self.model.model
        text_tokens = inputs["_text_tokens"]

        def record_seq(layer, args, kwargs):
            if "retained" not in stats and args[0].size(1) > 1:
                stats["retained"] = int(args[0].size(1)) - text_tokens

        with torch.inference_mode():
            with _patch_method(self.model, method, budget, stats) as active_method:
                hook = decoder.layers[-1].register_forward_pre_hook(
                    record_seq, with_kwargs=True
                )
                try:
                    output = self.model.generate(
                        inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        pad_token_id=inputs["pad_token_id"],
                        images=inputs["images"],
                        image_sizes=inputs["image_sizes"],
                        use_cache=True,
                        method=active_method,
                        do_sample=False,
                        temperature=0,
                        top_p=None,
                        num_beams=1,
                        max_new_tokens=self.max_new_tokens,
                    )
                finally:
                    hook.remove()

        text = self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
        return text, stats.get("retained", 0)
