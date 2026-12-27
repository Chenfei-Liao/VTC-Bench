# MMStar reproduction check

Qwen2-VL-7B-Instruct, DART layer 2, 25% target retention, DS2, seed 42.
Run `./run.sh --full --output analysis_results/mmstar-full` with a fresh output directory.
The [published comparison](https://arxiv.org/html/2510.07143v2) uses MMStar's
mean over 18 topic accuracies for overall scores; VTC groups use question-level accuracy.

- Original: 57.123% vs 57.1% reported; 838/1500 questions correct.
- Downsample: 49.926% vs 50.1%; 739/1500 correct.
- DART: 46.587% vs 47.2%; 675/1500 correct.
- A: 81/184 = 44.022% vs 47.0%. B: 511/654 = 78.135% vs 77.7%.
- 662 questions were excluded from the groups, not from overall scoring.

All 1500 IDs were unique. The first 711 predictions were produced before the
multi-method runner was introduced. We checked IDs, answers and the first 120
predictions against the earlier run, then resumed at question 712 after adding
a 28-pixel minimum per side for Qwen. Four DS2 inputs needed this correction.
No actual retained-token count was logged for the initial segment, so we do
not report a measured retention ratio for this run.
Tested on an H200 with PyTorch 2.6.0+cu124, the bundled Transformers 4.45.0.dev0,
BF16 SDPA and greedy generation. Weights and dataset revisions are in the run manifest.

## Per-sample alignment against the original archive

Verified against the full `VTC-Bench-All-Results.zip` (`Samples_results/Qwen2-VL-7B-Instruct/`):

- **IDs & answers**: 1,500 / 1,500 exact match, 0 mismatches.
- **Origin (DS1)**: 838 vs 838 correct; **98.53%** (1,478/1,500) identical correctness (11 old-only / 11 new-only).
- **Downsample (DS2)**: 739 vs 742 correct; **98.87%** (1,483/1,500) identical correctness (10 old-only / 7 new-only).
- **DART (0.25)**: 675 vs 680 correct; **95.00%** (1,425/1,500) identical correctness (40 old-only / 35 new-only; 1,386 identical raw outputs).
- **Groups**: Group A overlaps on 173 samples (old 86/183 = 46.995% vs new 81/184 = 44.022%); Group B overlaps on 646 samples (old 509/655 = 77.710% vs new 511/654 = 78.135%).

The small symmetric flips come from running BF16 SDPA on H200 instead of the
original `use_flash_attention_2=True` setup, where minor floating-point
differences occasionally flip discrete top-k token selection in DART.
