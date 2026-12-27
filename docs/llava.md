# LLaVA-OneVision 7B Single-Image Backend

Run from the repository root on a single BF16-capable NVIDIA GPU:

```bash
CUDA_VISIBLE_DEVICES=0 bash llava-env.sh --backend llava --dataset mmstar --limit 1 --scale 2 --method all
```

`llava-env.sh` creates an isolated virtual environment at `${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4513` and installs `requirements-llava.txt` on first run, avoiding conflicts with the bundled DART Transformers fork. `run.sh` automatically dispatches `--backend llava` via `exec bash llava-env.sh "$@"`. By default it downloads `llava-hf/llava-onevision-qwen2-7b-ov-hf` at the pinned commit `vtcbench.llava.REVISION`. `--model` accepts a local Hugging Face snapshot directory containing both processor and weights (not the legacy LLaVA checkpoint format).

```python
from PIL import Image
from vtcbench.llava import Llava, METHODS

engine = Llava(None)
engine.max_new_tokens = 16
image = Image.open("example.jpg")
inputs = engine.prepare(image, "What is shown?")
print(engine.predict(inputs))
for method in METHODS:
    print(method, engine.predict(inputs, budget=0.25, method=method))
```

`prepare` resizes the RGB image by dividing each side by `scale` (floored, minimum 1 px), then applies the Hugging Face chat template and AnyRes tiling. Prepared inputs can be reused sequentially across methods, but a single `Llava` instance must not be called concurrently. `predict` returns `(text, retained_visual_tokens)`, where the count is the visual sequence length reaching the final decoder layer (including preserved newline and summary tokens). `budget=None` or `1` runs native generation; values in `(0, 1)` specify the retention ratio. Because AnyRes includes a fixed full-image branch and discrete tile grids, downsampling an image does not always reduce token count proportionally to area.

## Reference Implementations & Differences

- **DART**: Adapted from `external/DART/llava/model/language_model/modeling_llama_self.py`. After the first two Qwen2 decoder layers, selects up to 4 image pivots and 4 post-image text pivots by L1 norm of layer-2 rotated keys, then fills remaining budget by lowest cosine similarity to the pivots. Unlike the reference set-iteration and extra-pivot accounting, pivots are processed deterministically in score order and counted within the budget, with remainders distributed to the first pivots.
- **FastV**: Adapted from the `origin` branch of `external/EffiVLM-Bench/kv_cache_compression/qwen_model.py`, recomputing only the last query's attention over all keys at layer 2 averaged across heads. Both decoder-side methods preserve original positions and full KV caches in the first two layers, retaining `max(1, floor(N * budget))` visual positions thereafter (this count does not represent total KV cache size across all layers).
- **VisionZip / PruMerge+**: Adapted from `siglip_model.py` in the same directory, applying per-tile budgets over 729 SigLIP tokens before projection. VisionZip uses penultimate-layer multi-head attention, a 5.4:1 dominant/contextual split, and key-based clustering. PruMerge+ uses last-layer Q/K, IQR outlier detection with uniform grid fallback, vectorized weighted neighbor aggregation (up to 32 neighbors), and one residual summary token per tile. Sparse grids are scattered back to original coordinates before Hugging Face unpadding, interpolation, and newline insertion, then empty slots are stripped and summary tokens appended. Actual retained length depends on cropping, interpolation, and extra tokens, and cannot be derived directly as `N * budget`.

This backend targets Hugging Face Transformers 4.51.3 with BF16 SDPA and greedy decoding; bit-identical outputs with the original repositories are not guaranteed. Only single-image, unpadded, batch-size-1 inputs are supported.

## Offline Regression Tests (No Model Download)

```bash
bash llava-env.sh --help
CUDA_VISIBLE_DEVICES=0 LLAVA_TEST_DEVICE=cuda "${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4513/bin/python" -m unittest discover -s tests -p test_llava.py -v
```

The test suite instantiates a tiny random OneVision model to verify final-layer sequence length, multi-step generation, minimal budgets, and input reuse (omit `LLAVA_TEST_DEVICE` to run on CPU). It does not evaluate model accuracy.
