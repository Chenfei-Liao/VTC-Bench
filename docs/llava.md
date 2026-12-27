# LLaVA-OneVision 7B Single-Image Backend

Run from the repository root on a single BF16-capable NVIDIA GPU:

```bash
CUDA_VISIBLE_DEVICES=0 bash llava-env.sh --backend llava --dataset mmstar --limit 1 --scale 2 --method all
```

`llava-env.sh` creates an isolated virtual environment at `${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4471`, installs `requirements-llava.txt` (`transformers==4.47.1`), and prepends `external/EffiVLM-Bench` to `PYTHONPATH` so the backend runs the exact original `LlavaQwenForCausalLM` implementation without conflicting with the bundled DART Transformers fork. `run.sh` automatically dispatches `--backend llava` via `exec bash llava-env.sh "$@"`. By default it downloads `lmms-lab/llava-onevision-qwen2-7b-ov` and `google/siglip-so400m-patch14-384` at their pinned revisions (`vtcbench.llava.REVISION`, `vtcbench.llava.VISION_REVISION`). `--model` accepts a local `lmms-lab/llava-onevision-qwen2-7b-ov` checkpoint directory.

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

`prepare` resizes the RGB image by dividing each side by `scale` (floored, minimum 1 px), runs the original `llava.mm_utils.process_images` AnyRes tiling, and formats prompts with the `qwen_1_5` conversation template (`llava.conversation.conv_templates["qwen_1_5"]`). Prepared inputs can be reused sequentially across methods, but a single `Llava` instance must not be called concurrently. `predict` returns `(text, retained_visual_tokens)`, where the count is the visual sequence length reaching the final decoder layer. `budget=None` or `1` runs native generation; values in `(0, 1)` specify the retention ratio. Because AnyRes includes a fixed full-image branch and discrete tile grids, downsampling an image does not always reduce token count proportionally to area.

## Compression Methods

- **FastV**: Directly applies `qwen_model_forward_fastv` and `qwen_attention_forward_fastv` from `external/EffiVLM-Bench/kv_cache_compression/qwen_model.py` (with `target_layer_idx=2`, `origin=False`) and cleanly restores the model after each call.
- **VisionZip / PruMerge+**: Directly applies the monkeypatches from `external/EffiVLM-Bench/kv_cache_compression/siglip_model.py` (`SigLipVisionTower`, `SigLipEncoderLayer`, `SigLipAttention`, and `prepare_inputs_labels_for_multimodal_*`) and cleanly restores all patched classes after each call.
- **DART**: Adapted from `external/DART/llava/model/language_model/modeling_llama_self.py` to `LlavaQwenForCausalLM`. After the first two Qwen2 decoder layers, selects up to 4 image pivots and 4 post-image text pivots by L1 norm of layer-2 rotated keys, then fills the remaining budget by lowest cosine similarity to the pivots.

This backend runs the original `lmms-lab/llava-onevision-qwen2-7b-ov` checkpoint with Transformers 4.47.1, BF16 weights, eager attention (`attn_implementation="eager"`), TF32 enabled, and greedy decoding (`do_sample=False`, `temperature=0`), matching `external/EffiVLM-Bench/lmms-eval/lmms_eval/models/llava_onevision_with_kvcache.py`. Only single-image, batch-size-1 inputs are supported.

## Offline Regression Tests (No Model Download)

```bash
bash llava-env.sh --help
PYTHONPATH="$PWD/external/EffiVLM-Bench" CUDA_VISIBLE_DEVICES=0 LLAVA_TEST_DEVICE=cuda "${XDG_CACHE_HOME:-$HOME/.cache}/vtcbench-llava-4471/bin/python" -m unittest discover -s tests -p test_llava.py -v
```

The test suite instantiates a tiny random `LlavaQwenForCausalLM` + `SigLipVisionTower` model to verify final-layer sequence length, multi-step generation, minimal budgets, input reuse, and clean unpatching across all four methods (omit `LLAVA_TEST_DEVICE` to run on CPU). It does not evaluate model accuracy.
