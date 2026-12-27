"""LLaVA-OneVision, single image, batch size one (Transformers 4.51.3)."""

from contextlib import ExitStack, contextmanager

MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
REVISION = "0d50680527681998e456c7b78950205bedd8a068"
METHODS = ("dart", "fastv", "visionzip", "prumerge+")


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
def _prune_decoder(decoder, start, end, count, method):
    """Only shorten prefill after layer two. Keep original RoPE and early KV."""
    import torch
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

    keep = None
    query = None

    def capture_query(module, args, output):
        nonlocal query
        if output.size(1) > 1:
            query = output[:, -1:]

    def prune(layer, args, kwargs):
        nonlocal keep
        states = args[0]
        if states.size(1) == 1:
            return
        cos, sin = kwargs["position_embeddings"]
        if keep is None:
            keys = kwargs["past_key_value"].key_cache[1]
            if method == "dart":
                visual = _dart(decoder.norm(states), keys, start, end, count)
            else:
                attn = decoder.layers[1].self_attn
                q = query.reshape(1, -1, 1, attn.head_dim)
                q, _ = apply_rotary_pos_emb(q, q, cos[:, -1:], sin[:, -1:])
                k = repeat_kv(keys, attn.num_key_value_groups)
                logits = (q @ k.transpose(-2, -1)) * attn.scaling
                score = logits.float().softmax(-1).mean(1)[0, 0, start:end]
                visual = score.topk(count).indices.sort().values
            ids = torch.arange(states.size(1), device=states.device)
            keep = torch.cat((ids[:start], visual + start, ids[end:]))
            states = states[:, keep]
        kwargs["position_embeddings"] = (cos[:, keep], sin[:, keep])
        kwargs["position_ids"] = kwargs["position_ids"][:, keep]
        kwargs["cache_position"] = kwargs["cache_position"][keep]
        # Unpadded single example: SDPA supplies the triangular mask directly.
        kwargs["attention_mask"] = None
        return (states,), kwargs

    with ExitStack() as hooks:
        if method == "fastv":
            hooks.enter_context(
                decoder.layers[1].self_attn.q_proj.register_forward_hook(capture_query)
            )
        for layer in decoder.layers[2:]:
            hooks.enter_context(
                layer.register_forward_pre_hook(prune, with_kwargs=True)
            )
        yield


class Llava:
    def __init__(self, path=None):
        import torch
        from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

        if path is None:
            from huggingface_hub import snapshot_download

            path = snapshot_download(
                MODEL,
                revision=REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"],
            )
        self.processor = AutoProcessor.from_pretrained(path, use_fast=False)
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
        ).eval()
        self.max_new_tokens = 16

    def prepare(self, image, prompt, scale=1):
        from PIL import Image

        if scale < 1:
            raise ValueError("scale must be >= 1")
        image = image.convert("RGB")
        if scale > 1:
            image = image.resize(
                tuple(max(1, int(d / scale)) for d in image.size),
                Image.Resampling.BICUBIC,
            )
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.processor(text=text, images=image, return_tensors="pt").to(
            self.model.device, self.model.dtype
        )

    def predict(self, inputs, budget=None, method="dart"):
        import torch

        if budget is not None and (method not in METHODS or not 0 < budget <= 1):
            raise ValueError(f"expected method in {METHODS} and 0 < budget <= 1")
        ids = inputs["input_ids"]
        visual = (ids[0] == self.model.config.image_token_index).nonzero().flatten()
        n = len(visual)
        if ids.size(0) != 1 or not n or int(visual[-1] - visual[0]) + 1 != n:
            raise ValueError("expected one contiguous image in one prompt")
        start = int(visual[0])
        count = n if budget is None else max(1, int(budget * n))
        model = self.model
        prompt_length = ids.size(1)
        with torch.inference_mode(), ExitStack() as stack:
            if count < n and method in ("dart", "fastv"):
                stack.enter_context(
                    _prune_decoder(
                        model.language_model.model, start, start + n, count, method
                    )
                )
            elif count < n:
                from .llava_vision import compress

                features = compress(model, inputs, method, budget)
                count = features.size(0)
                embed = model.get_input_embeddings()(ids)
                embed = torch.cat(
                    (embed[:, :start], features[None], embed[:, start + n :]), dim=1
                )
                inputs = {
                    "inputs_embeds": embed,
                    "attention_mask": ids.new_ones(embed.shape[:2]),
                }
                model = model.language_model
                prompt_length = 0  # generate(inputs_embeds=...) returns only new IDs
            output = model.generate(
                **inputs,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                max_new_tokens=self.max_new_tokens,
                use_cache=True,
            )
        return self.processor.tokenizer.decode(
            output[0, prompt_length:], skip_special_tokens=True
        ), count
