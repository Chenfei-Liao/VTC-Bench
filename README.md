# <p align="center"><strong>Are We Using the Right Benchmark: An Evaluation Framework for Visual Token Compression Methods</strong></p>
<div align="center">

[![Page](https://img.shields.io/badge/github-Project_page-blue?logo=github)](https://chenfei-liao.github.io/VTC-Bench-Page/)
[![arXiv](https://img.shields.io/badge/arXiv-2510.07143-brown?style=flat-square)](https://arxiv.org/abs/2510.07143)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

[Chenfei Liao<sup>1,2,6](https://chenfei-liao.github.io/)</sup> [Wensong Wang<sup>3,2](https://scholar.google.com/citations?hl=en&user=2zrWveUAAAAJ)</sup> [Zichen Wen<sup>2,5](https://github.com/ZichenWen1)</sup> [Xu Zheng<sup>1,4,6](https://zhengxujosh.github.io/)</sup> [Yiyu Wang<sup>2](https://github.com/lern-to-write/)</sup> [Haocong He<sup>2](https://openreview.net/profile?id=%7EHaocong_He1)</sup> \
[Yuanhuiyi Lyu<sup>1,6](https://qc-ly.github.io/)</sup> [Lutao Jiang<sup>1,6](https://lutao2021.github.io/)</sup> [Xin Zou<sup>1,6](https://scholar.google.com/citations?user=z39tx_sAAAAJ)</sup> [Yuqian Fu<sup>4](https://yuqianfu.com/)</sup> [Bin Ren<sup>7,8,4](https://amazingren.github.io/)</sup> [Linfeng Zhang<sup>2,📧](https://www.zhanglinfeng.tech/index_chinese.html)</sup> [Xuming Hu<sup>1,6,📧](https://xuminghu.github.io/)</sup>

</div>

<div align="center">
  
<sup>1</sup>Hong Kong University of Science and Technology (Guangzhou) <sup>2</sup>Shanghai Jiao Tong University \
<sup>3</sup>Northeastern University <sup>4</sup>INSAIT, Sofia University “St. Kliment Ohridski” \
<sup>5</sup>Shanghai AI Laboratory <sup>6</sup>Hong Kong University of Science and Technology\
<sup>7</sup>University of Pisa <sup>8</sup>University of Trento
  
</div>

## 🚩 News
- **[2026.12.28]** Restored the bundled DART and EffiVLM-Bench `lmms-eval` pipelines as the default, with shared Qwen2-VL filtering and the original VTC-Bench grouping rules.
- **[2026.12.27]** 🚀 Released the unified out-of-the-box evaluation framework (`./run.sh`), supporting `Qwen2-VL-7B` & `LLaVA-OneVision-7B`, 4 compression methods (`DART`, `FastV`, `VisionZip`, `PruMerge+`), 8 benchmarks, automatic isolated environments, resumable sweeps, and paired Group A/B evaluation.
- **[2026.04.06]** 📝 Our paper is accepted by ACL 2026 Main Track!
- **[2026.04.03]** 🚀 **VTC-Bench v1.0** is released! We have completed a full code refactor for better usability and performance. 
- **[2026.01.23]** 📝 Our updated paper is now available on [arXiv](https://arxiv.org/abs/2510.07143).
- **[2025.10.08]** 📝 Our paper is now available on [arXiv](https://arxiv.org/abs/2510.07143).

## Abstract

Recent efforts to accelerate inference in Multimodal Large Language Models (MLLMs) have largely focused on visual token compression. The effectiveness of these methods is commonly evaluated by measuring the accuracy drop on existing MLLM benchmarks before and after compression. However, these benchmarks are originally designed to assess general perception and reasoning abilities, rather than the specific challenges posed by visual token compression, leading to a fundamental task mismatch.

In this work, we uncover a counterintuitive yet consistent phenomenon: **simple image downsampling outperforms many advanced visual token compression methods across multiple widely used benchmarks**.

Through a comprehensive empirical study spanning eight popular benchmarks and multiple state-of-the-art compression techniques, we show that (i) current benchmarks contain substantial noise (task-irrelevant samples) for evaluating visual token compression, and (ii) downsampling can act as an effective data filter that distinguishes between simple and difficult samples with respect to compression sensitivity.

Motivated by these findings, we propose **VTC-Bench**, an evaluation framework that explicitly leverages downsampling as a discriminator to denoise existing benchmarks, enabling a fairer and more meaningful additional assessment of visual token compression methods.

## Motivation

Some recent MLLMs, such as Qwen2-VL and Qwen2.5-VL, natively support inputs of varying resolutions. A trivial yet efficient method to handle high-resolution images is to simply downsample them to a lower resolution. However, most token compression methods for MLLMs choose to adaptively drop useless tokens or merge similar tokens instead of directly downsampling the original image, which theoretically should be more intelligent.

Surprisingly, we find that **image downsampling consistently exceeds other sophisticated methods under some settings.** Based on comprehensive experiments, we propose a bold hypothesis:

*Some data in the existing benchmarks is overly simplistic and irrelevant to evaluating visual token compression methods, leading to the unreasonable phenomenon that even the downsampling method is sufficient to deal with the visual token compression task.*

<div align="center">
    <img src="assets/mot.png" width="100%"/>
</div>

To validate this, we design a data-centric analysis using downsampling as a discriminator. We identify two crucial findings:
1. **Current benchmarks are noisy for the visual token compression task.** Many samples can be answered correctly even with significant downsampling, indicating they do not test fine-grained visual understanding.
2. **Downsampling can serve as a data filter.** By separating samples into "simple" (Group B) and "difficult" (Group A) based on whether downsampling succeeds, we can effectively distinguish samples that truly require advanced compression.

## VTC-Bench Framework

Based on these findings, we propose VTC-Bench, a new evaluation framework specifically designed to optimize and denoise current existing benchmarks. By explicitly distinguishing between “simple” and “difficult” samples through downsampling, VTC-Bench adaptively selects "difficult" samples that satisfy the requirements of evaluating visual token compression methods.

<div align="center">
    <img src="assets/pipeline.png" width="100%"/>
</div>

The pipeline consists of three critical steps:
- **Step 1: Inference & Compression.** Use Qwen2-VL-7B as the filter for both backends. Run it on the original and downsampled images, and evaluate compression on the target model using the original images.
- **Step 2: Grouping.** Exclude samples answered incorrectly by Qwen2-VL-7B at the original resolution. For each scale, split the remaining samples by the downsampled Qwen2-VL-7B prediction:
  - **Group A (Difficult Samples):** Samples that are answered incorrectly by the downsampling method.
  - **Group B (Simple Samples):** Samples that are answered correctly by the downsampling method.
  This step filters the existing benchmarks and removes noisy data that is not applicable for evaluating the visual token compression methods.
- **Step 3: Result Aggregation.** We perform a statistical analysis on the accuracy of the "difficult" samples to obtain an indicator that truly reflects the capability of visual compression methods.

## Data Link

All raw inference results corresponding to the [paper tables](https://arxiv.org/html/2510.07143v2) can be downloaded from [OneDrive](https://hkustgz-my.sharepoint.com/:u:/g/personal/cliao127_connect_hkust-gz_edu_cn/EeAPW8i_QwFHlFQyeBjM8J8BghWZQaghSVVgvGCyfvcasg?e=vRBxlp).


## Quick Start

> **Unified Framework (Out-of-the-Box):** `./run.sh` automatically sets up isolated Python environments, downloads pinned weights/datasets, runs paired Origin / Downsample / Compression evaluations, and exports `summary.json` & `comparison.csv`.  
> Detailed docs: [Dataset Notes](docs/datasets.md) · [LLaVA-OneVision Notes](docs/llava.md)

### Supported Matrix

| Dimension | Supported Values |
| :--- | :--- |
| **Backends** (`--backend`) | `qwen` (`Qwen2-VL-7B-Instruct`), `llava` (`LLaVA-OneVision-7B`), `all` |
| **Methods** (`--method`) | `dart`, `fastv`, `visionzip`, `prumerge+`, `all` |
| **Datasets** (`--dataset`) | `mmstar`, `chartqa`, `gqa`, `pope`, `ocrbench`, `mme`, `mmbench`, `mmbench_cn`, `all` |
| **Scales** (`--scale`) | `2`, `3`, `4`, `5`, `10` (target retention budget = `1 / scale²`), `all` |

### Requirements

- Linux x86-64, Python 3.10–3.12 with `venv`, CUDA 12 and a FlashAttention-2 compatible NVIDIA GPU (Ampere or newer) (24+ GB VRAM recommended; higher resolutions and LLaVA-OneVision may require more).
- Run all commands from the repository root. The first run installs dependencies and a matching FlashAttention 2 wheel from the upstream GitHub release if needed.
- MMBench EN/CN use the original external grader. Set `OPENAI_API_KEY` before requesting those tasks (including `--dataset all`). Grading may send questions and predictions to the configured provider and incur charges. For offline local scoring, explicitly select `--lightweight`.

### Basic Usage

```bash
# List all supported backends, datasets, methods, and scales
./run.sh --list

# Quick smoke run: Qwen2-VL + DART on 60 MMStar samples (default)
./run.sh

# Full MMStar evaluation (1,500 samples)
./run.sh --full --output analysis_results/mmstar-full

# Compare multiple methods and scales (baselines are shared within one run)
./run.sh --method all --scale 2 4 --limit 12

# Run the Qwen2-VL filter, then LLaVA-OneVision in its isolated environment
./run.sh --backend llava --method fastv --limit 3

# Run both backends sequentially
./run.sh --backend all --method all --limit 3

# Multi-task evaluation
./run.sh --dataset chartqa mmstar --method dart fastv --limit 20
```

### Sweeps, Resume & Offline Analysis

```bash
# Full matrix sweep (all 8 tasks x 4 methods x 5 scales on one backend — compute-intensive)
./run.sh --dataset all --method all --scale all --full --output analysis_results/qwen

# Resume at the last completed lmms-eval job with the same arguments
./run.sh --dataset all --method all --scale all --full --output analysis_results/qwen --resume

# Recompute metrics & comparison.csv from existing paired logs (no GPU required)
./run.sh --analyze analysis_results/qwen

# Compare MMStar runs against the original lmms-eval archive without extraction
./run.sh --archive VTC-Bench-All-Results.zip --output analysis_results
```

### Notes

- **Default evaluator**: DART's bundled `lmms-eval` handles Qwen2-VL Origin, Downsample and DART. EffiVLM-Bench's bundled `lmms-eval` handles FastV, VisionZip and PruMerge+. The forks run in separate processes with batch size 1. `--limit` takes the first N examples in task order; use `--full` for paper comparisons. MME requires complete question pairs.
- **Qwen2-VL resolution**: Following [Section 3.2](https://arxiv.org/html/2510.07143v2#S3.SS2), the evaluator explicitly sets `min_pixels=3136` and `max_pixels=2408448` (4–3072 visual tokens before pruning) for Origin, Downsample and all compression methods. Earlier runs using the EffiVLM-Bench default capped inputs at 700 tokens. Use a new `--output` directory for the corrected settings; old manifests cannot be resumed.
- **Paper protocol**: Both targets use the same Qwen2-VL-7B filter (Section 4.1, Tables 3–6). `--backend llava` requires both checkpoints; `--backend all` reuses the filter logs. LLaVA + DART is an extension, not a published Table 4 result.
- **Outputs**: `lmms/` stores the original per-job `results.json` and `samples.jsonl`. Use `summary.json` → `lmms_results` for native benchmark scores. Paired `samples.jsonl`, `metrics` and `comparison.csv` use `tools/analyze_results.py` per-question correctness for Group A/B. Those accuracies need not equal the task's aggregate score. `--analyze` recomputes paired metrics without rerunning the native graders. Start a fresh directory when switching protocols.
- **Reproducibility & Precision Notes**: The paper path requests `flash_attention_2` for Qwen2-VL and `eager` for LLaVA-OneVision. We checked sampled predictions against the historical archive. GPU architecture, library versions and external grading can affect scores; exact prediction equality is not guaranteed.
- **Environment**: Select a GPU with `CUDA_VISIBLE_DEVICES=0`; use `HF_HUB_OFFLINE=1` once weights and datasets are cached. `--model <dir>` overrides the target checkpoint. `--lightweight` retains the previous standalone scorer (Qwen SDPA, LLaVA eager), local `--data` support and per-example resume. It is not the paper evaluator.
- **Tests**: Run `.venv/bin/python -m unittest discover -s tests` after environment setup.

## Contact

If you have any problems, please contact:

📧 cliao127@connect.hkust-gz.edu.cn

We will response and fix the problems ASAP! Thanks!

## Citations

If you find this project helpful, please consider citing the following paper:
```
@article{liao2026usingrightbenchmarkevaluation,
  title={Are We Using the Right Benchmark: An Evaluation Framework for Visual Token Compression Methods},
  author={Liao, Chenfei and Wang, Wensong and Wen, Zichen and Zheng, Xu and Wang, Yiyu and He, Haocong and Lyu, Yuanhuiyi and Jiang, Lutao and Zou, Xin and Fu, Yuqian and Ren, Bin and Zhang, Linfeng and Hu, Xuming},
  journal={arXiv preprint arXiv:2510.07143},
  year={2026}
}
```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=Chenfei-Liao/VTC-Bench&type=date&logscale&legend=top-left)](https://www.star-history.com/#Chenfei-Liao/VTC-Bench&type=date&logscale&legend=top-left)
