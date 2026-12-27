"""Per-tile SigLIP compression before OneVision's AnyRes packing."""

from contextlib import ExitStack

import torch
from torch.nn.functional import normalize


def _take(x, idx):
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def _visionzip(x, q, k, heads, budget):
    b, n, c = x.shape
    q, k = (v.view(b, n, heads, -1).transpose(1, 2) for v in (q, k))
    attn = (q @ k.transpose(-1, -2)) * (c // heads) ** -0.5
    scores = attn.float().softmax(-1).mean((1, 2))
    d = max(1, int(budget * n * 5.4 / 6.4))
    m = max(1, int(budget * n / 6.4))
    idx = scores.topk(d).indices
    other = torch.ones_like(scores, dtype=torch.bool).scatter_(1, idx, False)
    key = normalize(k.mean(1)[other].reshape(b, n - d, -1).float(), dim=-1)
    hidden = x[other].reshape(b, n - d, c)
    target = torch.arange(m, device=x.device) * ((n - d) // m)
    source = torch.ones(n - d, device=x.device, dtype=torch.bool)
    source[target] = False
    sim = key[:, source] @ key[:, target].transpose(1, 2)
    assignment = torch.zeros_like(sim).scatter_(2, sim.argmax(-1, keepdim=True), 1.0)
    merged = (assignment.transpose(1, 2) @ hidden[:, source].float()) / assignment.sum(
        1
    ).clamp_min(1).unsqueeze(-1)
    return idx, _take(x, idx), hidden[:, target] + merged.to(x.dtype)


def _prumerge(x, q, k, budget):
    b, n, c = x.shape
    score = (q.float() @ k.float().transpose(1, 2) * c**-0.5).softmax(-1).mean(1)
    lo, hi = score.quantile(score.new_tensor([0.25, 0.75]), dim=1, keepdim=True)
    outliers = int((score > hi + 1.5 * (hi - lo)).sum()) // b
    count = max(1, int(n * budget))
    idx = score.topk(min(count, max(1, outliers))).indices
    if idx.size(1) < count:
        grid = torch.arange(0, n, n // count, device=x.device).expand(b, -1)
        used = torch.zeros_like(score, dtype=torch.bool).scatter_(1, idx, True)
        grid = grid.masked_fill(used.gather(1, grid), n).sort().values
        idx = torch.cat((idx, grid[:, : count - idx.size(1)]), dim=1)
    key = normalize(k.float(), dim=-1)
    similarity = _take(key, idx) @ key.transpose(1, 2)
    similarity.scatter_(2, idx.unsqueeze(-1), -torch.inf)
    neighbors = similarity.topk(min(32, n - 1)).indices
    weights = torch.zeros_like(similarity).scatter_(2, neighbors, 1.0)
    weighted = x.float() * score.unsqueeze(-1)
    centers = _take(x, idx) + weights @ weighted
    weighted.scatter_(1, idx.unsqueeze(-1).expand(-1, -1, c), 0.0)
    return idx, centers.to(x.dtype), weighted.sum(1, keepdim=True).to(x.dtype)


def compress(model, inputs, method, budget):
    layers = model.vision_tower.vision_model.encoder.layers
    layer = -2 if method == "visionzip" else -1
    attn = layers[layer].self_attn
    captured = []
    with ExitStack() as hooks:
        for proj in (attn.q_proj, attn.k_proj):
            hooks.enter_context(
                proj.register_forward_hook(lambda mod, args, out: captured.append(out))
            )
        x = model.vision_tower(
            inputs["pixel_values"][0], output_hidden_states=True
        ).hidden_states[layer]
    q, k = captured
    if method == "visionzip":
        idx, centers, extra = _visionzip(x, q, k, attn.num_heads, budget)
    else:
        idx, centers, extra = _prumerge(x, q, k, budget)
    projected = model.multi_modal_projector(torch.cat((centers, extra), dim=1))
    centers, extra = projected.split([centers.size(1), extra.size(1)], dim=1)
    # Restore sparse coordinates before cropping padding and adding row separators.
    dense = centers.new_zeros(*x.shape[:2], centers.size(-1))
    dense.scatter_(1, idx.unsqueeze(-1).expand_as(centers), centers)
    packed, _ = model.pack_image_features(
        [dense], inputs["image_sizes"], model.image_newline
    )
    return torch.cat((packed[packed.any(dim=1)], extra.flatten(0, 1)))
