"""Pinned Hugging Face evaluation splits and deterministic single-question scoring."""

import json
import random
import string
from io import BytesIO
from pathlib import Path
from typing import NamedTuple

from . import mmstar


class _Task(NamedTuple):
    repo: str
    revision: str
    files: tuple[str, ...]
    tokens: int


_TEST = ("data/test-00000-of-00001.parquet",)
_MMB = ("lmms-lab/MMBench", "56ba1af8954932c4804bd3f522e05ed96e63b654")
_TASKS = {
    "mmstar": _Task(mmstar.DATASET, mmstar.REVISION, ("mmstar.parquet",), 16),
    "chartqa": _Task(
        "lmms-lab/ChartQA", "9e63b7df1592a1c2158e735cc1725454aef0d6d9", _TEST, 16
    ),
    "gqa": _Task(
        "lmms-lab/GQA",
        "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8",
        (
            "testdev_balanced_instructions/testdev-00000-of-00001.parquet",
            "testdev_balanced_images/testdev-00000-of-00001.parquet",
        ),
        16,
    ),
    "pope": _Task(
        "lmms-lab/POPE",
        "4db1276663dfa5eb8ad16a52d24c31a09e470896",
        tuple(f"data/test-{i:05}-of-00003.parquet" for i in range(3)),
        128,
    ),
    "ocrbench": _Task(
        "echo840/OCRBench", "92a54bd1384387c178d5a07140a2d85e0a3d12e1", _TEST, 128
    ),
    "mme": _Task(
        "lmms-lab/MME",
        "d6c9023f017b564f7b3ccccf5348166bce8fdbcd",
        (
            "data/test-00000-of-00004-a25dbe3b44c4fda6.parquet",
            "data/test-00001-of-00004-7d22c7f1aba6fca4.parquet",
            "data/test-00002-of-00004-594798fd3f5b029c.parquet",
            "data/test-00003-of-00004-53ae1794f93b1e35.parquet",
        ),
        16,
    ),
    "mmbench": _Task(*_MMB, ("en/dev-00000-of-00001.parquet",), 1024),
    "mmbench_cn": _Task(*_MMB, ("cn/dev-00000-of-00001.parquet",), 256),
}
NAMES = tuple(_TASKS)
_SHORT = "\nAnswer the question using a single word or phrase."
_LETTER = "\nAnswer with the option's letter from the given choices directly"


def source(name):
    task = _TASKS[name]
    return f"{task.repo}@{task.revision}:{','.join(task.files)}"


def max_tokens(name):
    return _TASKS[name].tokens


def _paths(name, path):
    task = _TASKS[name]
    if path is None:
        from huggingface_hub import hf_hub_download

        return [
            Path(
                hf_hub_download(
                    task.repo, file, repo_type="dataset", revision=task.revision
                )
            )
            for file in task.files
        ]
    path = Path(path).expanduser()
    if path.is_dir():
        return [path / file for file in task.files]
    if name == "gqa" and path.parent.name == "testdev_balanced_instructions":
        return [path, path.parent.parent / task.files[1]]
    return [path]


def _rows(name, paths, limit, seed):
    if paths[0].suffix in (".json", ".jsonl"):
        with paths[0].open(encoding="utf-8") as f:
            rows = (
                json.load(f)
                if paths[0].suffix == ".json"
                else [json.loads(line) for line in f if line.strip()]
            )
        count = len(rows)
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq

        def read(path):
            return pq.read_table(path, memory_map=True)

        if name == "gqa" and len(paths) == 2:
            rows, images = map(read, paths)
            lookup = dict(zip(images["id"].to_pylist(), range(len(images))))
        else:
            rows = pa.concat_tables([read(path) for path in paths])
        count = len(rows)

    indices = list(range(count))
    random.Random(seed).shuffle(indices)
    for i in indices[:limit]:
        row = rows[i] if isinstance(rows, list) else rows.slice(i, 1).to_pylist()[0]
        if name == "gqa" and len(paths) == 2:
            row["image"] = images["image"][lookup[row["imageId"]]].as_py()
        yield i, row


def _image(value, root):
    from PIL import Image

    if isinstance(value, dict):
        value = value.get("bytes") or value["path"]
    with Image.open(
        BytesIO(value) if isinstance(value, bytes) else root / value
    ) as image:
        return image.convert("RGB")


def _options(row):
    return {
        key: str(row[key])
        for key in "ABCDE"
        if row.get(key) is not None and str(row[key]) not in ("", "nan")
    }


def _prompt(name, row):
    question = row["question"]
    if name == "chartqa":
        return question + "\nAnswer the question with a single word."
    if name == "gqa":
        return question + _SHORT
    if name in ("mmbench", "mmbench_cn"):
        hint = row.get("hint")
        if hint and str(hint) != "nan":
            question = f"{hint} {question}"
        options = "".join(f"\n{k}. {v}" for k, v in _options(row).items())
        suffix = (
            _LETTER + "."
            if name == "mmbench"
            else "\n请直接使用所提供的选项字母作为答案回答。"
        )
        return f"{question} There are several options:{options}\n{suffix}"
    question = question.strip()
    if name == "ocrbench":
        return question
    if name in ("mmstar", "mme"):
        question = question.replace(" Please answer yes or no.", "")
    return question + (_LETTER if name == "mmstar" else _SHORT)


def samples(name, path=None, limit=None, seed=0):
    """Yield JSON-safe metadata, a PIL RGB image and a model prompt."""
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be a positive integer or None")
    paths = _paths(name, path)
    for i, row in _rows(name, paths, limit, seed):
        category = (
            row.get("category")
            or row.get("type")
            or row.get("question_type")
            or (row.get("types") or {}).get("structural")
            or name
        )
        doc = {
            "index": row.get("index", i),
            "category": category,
            "answer": row["answer"],
        }
        for key in ("l2_category", "question_id", "dataset", "imageId", "id"):
            if key in row:
                doc[key] = row[key]
        if name in ("mmbench", "mmbench_cn"):
            doc.update(_options(row))
        yield doc, _image(row["image"], paths[0].parent), _prompt(name, row)


def _number(text):
    try:
        return float(text.rstrip("%")) / 100 if text.endswith("%") else float(text)
    except ValueError:
        return None


def _choice(prediction, doc):
    # Deterministic prefetch stage of DART's MMBench evaluator, without GPT fallback.
    words = prediction.split()
    for pattern in (
        "{}",
        "{}.",
        "{},",
        "{}:",
        "{})",
        "{}).",
        "({})",
        "({}).",
        ":{}",
        ":{},",
        ":{}.",
        ":{})",
        ":{}).",
    ):
        hits = [c for c in "ABCDE" if pattern.format(c) in words]
        if len(hits) == 1 and not (
            pattern == "{}" and hits == ["A"] and len(words) > 3
        ):
            return hits[0]
    hits = [c for c, v in _options(doc).items() if v.lower() in prediction.lower()]
    return hits[0] if len(hits) == 1 else None


def correct(name, prediction, doc):
    """Return per-question correctness, not dataset-specific aggregate metrics."""
    answer = doc["answer"]
    pred = prediction.lower().strip()
    if name == "mmstar":
        return mmstar.correct(prediction, answer)
    if name == "chartqa":
        value, target = _number(prediction), _number(str(answer))
        if value is not None and target:
            return abs(value - target) / abs(target) <= 0.05
        return prediction.lower() == str(answer).lower()
    if name == "gqa":
        table = str.maketrans("", "", string.punctuation)
        return pred.translate(table) == answer.lower().strip().translate(table)
    if name == "pope":
        return pred == answer.lower().strip()
    if name == "mme":
        pred = pred.replace(".", "")
        label = next((s for s in ("yes", "no") if pred == s[0] or s in pred[:4]), None)
        return label == answer.lower().strip().replace(".", "")
    if name == "ocrbench":
        answers = answer if isinstance(answer, list) else [answer]
        if doc.get("dataset") == "HME100k":

            def compact(s):
                return s.strip().replace("\n", "").replace(" ", "")

            return any(compact(a) in compact(pred) for a in answers)
        return any(
            a.lower().strip().replace("\n", " ") in pred.replace("\n", " ")
            for a in answers
        )
    if name in ("mmbench", "mmbench_cn"):
        return _choice(prediction, doc) == answer
    raise KeyError(name)
