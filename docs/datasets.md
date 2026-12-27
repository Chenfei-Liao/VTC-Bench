# Evaluation Datasets

## Default: bundled lmms-eval

`./run.sh` delegates task processing, prompts, generation, filtering and aggregation to the DART or EffiVLM-Bench fork. The loader supplies pinned Hugging Face Parquet splits to `datasets.load_dataset`, including GQA’s image split. `mmbench` and `mmbench_cn` select the labeled English and Chinese dev tasks. Their external grading requires `OPENAI_API_KEY` and may incur costs. Use `--full` to preserve complete question groups. The original task aggregates (including MME paired scores, POPE metrics and MMStar macro averages) are in `lmms/*/**/results.json` and `summary.json` under `lmms_results`. The Group A/B analysis uses the original per-sample fields, not aggregate scores.

## Optional: `--lightweight` and Python dataset helpers

Requires `Pillow` and `pyarrow` (plus `huggingface_hub` for automatic downloads). No Hugging Face `datasets`, `lmms-eval`, or external GPT API key is required.

```python
from vtcbench import datasets

name = "chartqa"
print(datasets.NAMES, datasets.source(name), datasets.max_tokens(name))
for doc, image, prompt in datasets.samples(name, "small.jsonl", limit=2, seed=42):
    print(doc["index"], doc["category"], image.size, prompt)
    print(datasets.correct(name, "25%", doc))
```

`small.jsonl` contains one JSON object per line, e.g. `{"question":"What is the share?","image":"chart.png","answer":"0.25","type":"human_test"}`. Image paths may be relative to the data file or absolute. JSON arrays and single Parquet files are also supported; Parquet `image` columns may contain raw bytes or Hugging Face `{bytes, path}` structs. Only use trusted local data. `samples` yields RGB PIL images and JSON-serializable `doc` dicts containing scoring/ID metadata (falling back to the pre-shuffle row index if `index` is absent). `limit=None` iterates over the full dataset; a positive integer takes the first N items after a fixed-seed shuffle (sampling is per-question and does not guarantee preserving full question groups).

When `path=None`, pinned dataset splits are cached via Hugging Face Hub. `source(name)` returns the repository, revision, and relative path; a local directory following the same layout can also be passed as `path`. **`--limit` caps evaluated samples, not download size** — the first run downloads all Parquet shards of that split and loads them via PyArrow. For small smoke tests, prefer a local subset file. For GQA, passing a Parquet file under `testdev_balanced_instructions` requires the sibling `testdev_balanced_images` directory (joined by `imageId` to `id`); custom single-file datasets can embed `image` directly.

### Lightweight Scoring Rules

Prompts and generation lengths follow the default task configs in `external/DART/lmms-eval/lmms_eval/tasks` (MMStar uses 16 max new tokens). `correct` returns a per-question boolean and does not compute cross-question aggregate metrics.

- `mmstar`: `Lin-Chen/MMStar` val. Questions include options; scored with prefix matching.
- `chartqa`: `lmms-lab/ChartQA` test (`type` distinguishes subsets). Non-zero numbers allow 5% relative tolerance (percentages converted to decimals); zero and text answers use case-insensitive string matching.
- `gqa`: `lmms-lab/GQA` testdev balanced. Exact match after lowercasing and stripping ASCII punctuation.
- `pope`: `lmms-lab/POPE` default test. Case-insensitive exact match on stripped `yes`/`no` (mean is accuracy, not F1).
- `ocrbench`: `echo840/OCRBench` test. `answer` may be a string or candidate list; correct if any candidate matches as a substring. Preserves `question_type` and `dataset`; `HME100k` strips whitespace and newlines as in DART. Total correct count corresponds to the official score.
- `mme`: `lmms-lab/MME` test. Parses `yes`/`no`, `y`/`n`, and the first 4 characters as in DART, retaining `question_id` for pairing. Per-question accuracy is not identical to the official category-summed Accuracy + Accuracy+ score.
- `mmbench`, `mmbench_cn`: `lmms-lab/MMBench` English/Chinese labeled dev. Builds prompts from `hint` and non-empty `A`–`E` options. Uses local option-letter and unique option-text matching only (unparsed outputs count as incorrect; no GPT fallback or circular-eval grouping), so results are not directly equivalent to official GPT-graded scores.

Offline unit tests: `.venv/bin/python -B -m unittest discover -s tests -p test_datasets.py`.
