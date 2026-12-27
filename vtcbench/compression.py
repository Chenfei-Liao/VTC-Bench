"""Single-image ports of EffiVLM-Bench/kv_cache_compression/qwen2vl_model.py.

Use the DART fork's SDPA outputs and pruning path instead of globally replacing
FlashAttention classes. All positions refer to the original, unpadded prompt.
"""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import sqrt
from unittest.mock import patch

import torch
from torch.nn import functional as F


def incoming_attention(q, k, causal=False):
    """Mean over heads and queries, bounding workspace for high-res images."""
    n = q.size(1)
    total = torch.zeros(n, dtype=torch.float32, device=q.device)
    positions = torch.arange(n, device=q.device)
    for start in range(0, n, 256):
        block = q[:, start : start + 256]
        logits = block @ k.transpose(1, 2) / sqrt(q.size(-1))
        if causal:
            logits.masked_fill_(
                positions > positions[start : start + 256, None], -torch.inf
            )
        total += logits.softmax(-1, dtype=torch.float32).mean(0).sum(0)
    return total / n


def visionzip(features, scores, keys, budget):
    n = len(features)
    dominant = max(1, int(n * budget * 5.4 / 6.4))
    contextual = min(n - dominant, max(1, int(n * budget / 6.4)))
    keep = scores.topk(dominant).indices.sort().values
    if not contextual:
        return features[keep], keep
    rest = torch.arange(n, device=features.device)
    rest = rest[~torch.isin(rest, keep)]
    centers = rest[:: len(rest) // contextual][:contextual]
    others = rest[~torch.isin(rest, centers)]
    # Keys are [patch, head, channel]; average within each merger group and head.
    metric = keys.unflatten(0, (n, 4)).mean(1).mean(1)
    metric = F.normalize(metric, dim=-1).float()
    nearest = (metric[others] @ metric[centers].T).argmax(-1)
    assignment = features.new_zeros((len(others), contextual))
    assignment.scatter_(1, nearest[:, None], 1)
    counts = assignment.sum(0).clamp_min(1)[:, None]
    merged = (assignment.T.float() @ features[others].float()) / counts
    values = torch.cat((features[keep], features[centers] + merged.to(features.dtype)))
    indices, order = torch.cat((keep, centers)).sort()
    return values[order], indices


def prumerge_plus(features, scores, keys, budget):
    n = len(features)
    count = max(1, int(n * budget))
    # siglip_model.outlier_dectection_prumerge_plus, for one image.
    q1, q3 = scores.quantile(scores.new_tensor([0.25, 0.75]))
    outliers = int((scores > q3 + 1.5 * (q3 - q1)).sum())
    keep = scores.topk(min(count, max(1, outliers))).indices
    if len(keep) < count:
        grid = torch.arange(0, n, n // count, device=scores.device)
        extra = grid[~torch.isin(grid, keep)][: count - len(keep)]
        keep = torch.cat((keep, extra))
    indices, order = keep.sort()
    if n == 1:
        return features, indices
    metric = F.normalize(keys.reshape(n, 4, -1).mean(1), dim=-1)
    # Each center can use other centers, but not itself. Chunk the feature gather.
    merged = []
    for centers in keep.split(64):
        similarity = metric[centers] @ metric.T
        similarity.scatter_(1, centers[:, None], -torch.inf)
        neighbors = similarity.topk(min(32, n - 1)).indices
        delta = (features[neighbors] * scores[neighbors, None]).sum(1)
        merged.append((features[centers] + delta).to(features.dtype))
    # Upstream sorts only indices; keep features paired with their M-RoPE positions.
    return torch.cat(merged)[order], indices


def _vision_hooks(stack, model, start, length, budget, merge):
    from transformers.models.qwen2_vl.modeling_qwen2_vl import (
        apply_rotary_pos_emb_vision,
    )

    attn = model.visual.blocks[-2].attn
    state = {}

    def capture_qkv(module, args, output):
        state["qkv"] = output

    def score(module, args, kwargs, output):
        q, k, _ = state.pop("qkv").reshape(length * 4, 3, attn.num_heads, -1).unbind(1)
        rope = kwargs["rotary_pos_emb"]
        q = apply_rotary_pos_emb_vision(q[None], rope)[0]
        k = apply_rotary_pos_emb_vision(k[None], rope)[0]
        weights = incoming_attention(q.transpose(0, 1), k.transpose(0, 1))
        state.update(scores=weights.view(length, 4).mean(1), keys=k)

    def compress(module, args, kwargs):
        embeds = kwargs["inputs_embeds"]
        if embeds.size(1) == 1:
            return
        end = start + length
        values, indices = merge(
            embeds[0, start:end], state.pop("scores"), state.pop("keys"), budget
        )
        seq = torch.arange(embeds.size(1), device=embeds.device)
        keep = torch.cat((seq[:start], indices + start, seq[end:]))
        kwargs["inputs_embeds"] = torch.cat(
            (embeds[:, :start], values[None], embeds[:, end:]), 1
        )
        for name in ("position_ids", "attention_mask"):
            kwargs[name] = kwargs[name][..., keep]
        return args, kwargs

    stack.enter_context(attn.qkv.register_forward_hook(capture_qkv))
    stack.enter_context(attn.register_forward_hook(score, with_kwargs=True))
    stack.enter_context(
        model.model.register_forward_pre_hook(compress, with_kwargs=True)
    )


@dataclass
class Stats:
    retained: int


@contextmanager
def compression(model, inputs, budget, method):
    if method not in ("dart", "fastv", "visionzip", "prumerge+"):
        raise ValueError(f"Unsupported method: {method}")
    if budget is not None and not 0 < budget <= 1:
        raise ValueError("budget must be in (0, 1]")
    config, decoder = model.config, model.model
    ids = inputs.input_ids[0].tolist()
    length = ids.count(config.image_token_id)
    if inputs.input_ids.size(0) != 1 or len(inputs.image_grid_thw) != 1 or not length:
        raise ValueError("Expected a single prompt with one image")
    start = ids.index(config.image_token_id)
    stats = Stats(length)
    with ExitStack() as stack:
        stack.enter_context(patch.object(config, "DART_config", None, create=True))
        if budget is None:
            yield stats
            return

        def measure(module, args):
            if args[0].size(1) > 1:
                stats.retained = args[0].size(1) - (len(ids) - length)

        stack.enter_context(decoder.layers[2].register_forward_pre_hook(measure))
        if method in ("visionzip", "prumerge+"):
            merge = visionzip if method == "visionzip" else prumerge_plus
            _vision_hooks(stack, model, start, length, budget, merge)
        else:
            # Both decoder methods prune immediately before layer index 2.
            # DART adds image pivots to its per-pivot quota; avoid topk overflow.
            pivots = min(4, length)
            text = min(4, len(ids) - start - length)
            quota = int(length * (1 - (1 - budget)) / (pivots + text))
            if method == "fastv" or pivots + quota * (pivots + text) < length:
                config.DART_config = {
                    "K": 2,
                    "image_token_start_index": start,
                    "image_token_length": length,
                    "pivot_image_token": pivots,
                    "pivot_text_token": text,
                    "reduction_ratio": 1 - budget,
                }
            if method == "fastv":
                selected = []

                def rank(module, args, output):
                    q, k = output[-3:-1]
                    if q.size(2) > 1:
                        # EffiVLM default origin=False: all causal queries, not just the last.
                        scores = incoming_attention(
                            q[0].float(), k[0].float(), causal=True
                        )
                        count = max(1, int(length * budget))
                        selected.append(
                            scores[start : start + length].topk(count).indices + start
                        )

                stack.enter_context(
                    decoder.layers[1].self_attn.register_forward_hook(rank)
                )
                stack.enter_context(
                    patch.object(
                        decoder, "get_retained_image_token", lambda *_: selected.pop()
                    )
                )
        yield stats
