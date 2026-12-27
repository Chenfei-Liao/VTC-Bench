"""Share uncompressed predictions across the methods in a single experiment."""

import json
import subprocess
from contextlib import ExitStack
from itertools import product

from .metrics import group
from .results import export, read_rows, report, run_directory, write_json


def write_filter(config, root, load_engine, datasets):
    """Generate only the Qwen baselines, then release the GPU before LLaVA."""
    root.mkdir(parents=True, exist_ok=True)
    engine = load_engine()
    for task in config["sources"]:
        engine.max_new_tokens = datasets.max_tokens(task)
        dest = root / f"{task}.jsonl"
        if dest.exists():
            continue
        docs = datasets.samples(task, config["data"], config["limit"], config["seed"])
        with dest.with_suffix(".tmp").open("w") as stream:
            for doc, image, prompt in docs:
                row = {"doc_id": doc["index"], "answer": doc["answer"]}
                for scale in [1, *config["scales"]]:
                    row[str(scale)] = engine.predict(
                        engine.prepare(image, prompt, scale)
                    )
                print(json.dumps(row, ensure_ascii=False), file=stream)
        dest.with_suffix(".tmp").replace(dest)
    write_json(root / "run.json", config)


def prepare_filter(config, root, shared):
    path = shared or root / "filter"
    if not shared and not (path / "run.json").exists():
        cmd = [
            "./run.sh",
            "--lightweight",
            "--backend",
            "qwen",
            "--filter-only",
            "--output",
            str(path),
            "--dataset",
            *config["sources"],
            "--scale",
            *map(str, config["scales"]),
            "--seed",
            str(config["seed"]),
        ]
        cmd.extend(
            ["--full"] if config["limit"] is None else ["--limit", str(config["limit"])]
        )
        if config["data"]:
            cmd.extend(["--data", config["data"]])
        subprocess.run(cmd, check=True)
    meta = json.loads((path / "run.json").read_text())
    if (
        meta["backend"] != "qwen"
        or not meta["model"].startswith("Qwen/Qwen2-VL-7B-Instruct@")
        or any(
            meta[k] != config[k] for k in ("sources", "data", "seed", "limit", "scales")
        )
    ):
        raise ValueError("Incompatible Qwen filter run")
    return path, meta


def filter_rows(path, meta, task, shared):
    if not shared:
        with (path / f"{task}.jsonl").open() as stream:
            return [json.loads(line) for line in stream]
    # --backend all already computed the same baselines for every method.
    method = meta["methods"][0]
    rows = []
    for scale in meta["scales"]:
        directory = (
            path / task / f"ds{scale}" / method
            if not (path / "samples.jsonl").exists()
            else path
        )
        source = read_rows(directory / "samples.jsonl")
        if not rows:
            rows = [
                {
                    "doc_id": r["doc_id"],
                    "answer": r["answer"],
                    "1": (r["predictions"]["origin"], r["origin_tokens"]),
                }
                for r in source
            ]
        for row, r in zip(rows, source, strict=True):
            if row["doc_id"] != r["doc_id"] or row["answer"] != r["answer"]:
                raise ValueError("Mismatched Qwen filter samples")
            row[str(scale)] = (r["predictions"]["downsample"], r["downsample_tokens"])
    return rows


def evaluate_task(engine, task, documents, correct, config, root, matrix, filters=None):
    pairs = list(product(config["scales"], config["methods"]))
    runs = {}
    with ExitStack() as stack:
        for scale, method in pairs:
            directory = root / task / f"ds{scale}" / method if matrix else root
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "samples.jsonl"
            rows = read_rows(path) if path.exists() else []
            stream = stack.enter_context(path.open("a"))
            runs[scale, method] = directory, rows, stream

        seen = set()
        for i, (doc, image, prompt) in enumerate(documents):
            doc_id = doc["index"]
            if doc_id in seen:
                raise ValueError(f"Duplicate {task} ID: {doc_id}")
            seen.add(doc_id)
            # A crash may leave the last sample present in only some runs.
            original = None
            origin = None
            small = {}
            target_tokens = None
            if filters is not None:
                if (
                    i >= len(filters)
                    or filters[i]["doc_id"] != doc_id
                    or filters[i]["answer"] != doc["answer"]
                ):
                    raise ValueError(f"Qwen filter mismatch at {task} row {i}")
                origin = filters[i]["1"]
                small = {s: filters[i][str(s)] for s in config["scales"]}
            for (scale, method), (_, rows, stream) in runs.items():
                if i < len(rows):
                    row = rows[i]
                    if row["doc_id"] != doc_id or row["answer"] != doc["answer"]:
                        raise ValueError(f"Dataset changed at {task} row {i}")
                    if filters is not None:
                        if (
                            row["predictions"]["origin"] != origin[0]
                            or row["predictions"]["downsample"] != small[scale][0]
                        ):
                            raise ValueError("Qwen filter changed during resume")
                        target_tokens = row["target_origin_tokens"]
                        continue
                    origin = row["predictions"]["origin"], row["origin_tokens"]
                    small[scale] = (
                        row["predictions"]["downsample"],
                        row["downsample_tokens"],
                    )
                    continue
                if original is None:
                    original = engine.prepare(image, prompt)
                if filters is not None and target_tokens is None:
                    _, target_tokens = engine.predict(original)
                if origin is None:
                    origin = engine.predict(original)
                if scale not in small:
                    small[scale] = engine.predict(engine.prepare(image, prompt, scale))
                pred, count = engine.predict(
                    original, round(1 / scale**2, 4), method=method
                )
                predictions = {
                    "origin": origin[0],
                    "downsample": small[scale][0],
                    "method": pred,
                }
                scores = {
                    key: bool(correct(task, text, doc))
                    for key, text in predictions.items()
                }
                row = {
                    "doc_id": doc_id,
                    "answer": doc["answer"],
                    "category": doc["category"],
                    "l2_category": doc.get("l2_category"),
                    "predictions": predictions,
                    "origin_tokens": origin[1],
                    "downsample_tokens": small[scale][1],
                    "method_tokens": count,
                    "group": group(scores["origin"], scores["downsample"]),
                    **scores,
                }
                if filters is not None:
                    row["target_origin_tokens"] = target_tokens
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                rows.append(row)
            if i == 0 or (i + 1) % 50 == 0:
                print(f"{task}: {i + 1} examples x {len(pairs)} configurations")
    if filters is not None and len(filters) != len(seen):
        raise ValueError(f"Qwen filter length mismatch for {task}")
    reports = []
    for (scale, method), (directory, rows, _) in runs.items():
        if len(seen) != len(rows):
            raise ValueError(f"Resumed log longer than dataset: {directory}")
        meta = {
            **config,
            "dataset": config["sources"][task],
            "task": task,
            "method": method,
            "scale": scale,
            "budget": round(1 / scale**2, 4),
        }
        result = report(directory, meta, rows)
        print(task, scale, method, result["metrics"])
        reports.append(result)
    return reports


def run(config, root, resume, load_engine, datasets, shared=None):
    cross_model = config.get("backend") == "llava"
    if cross_model:
        config = {
            **config,
            "filter_backend": "qwen",
            "filter_run": str(shared) if shared else None,
        }
    matrix = len(config["sources"]) * len(config["scales"]) * len(config["methods"]) > 1
    with run_directory(root, config, resume):
        if cross_model:
            path, meta = prepare_filter(config, root, shared)
            config = {**config, "filter_model": meta["model"]}
        engine = load_engine()
        reports = []
        for task in config["sources"]:
            engine.max_new_tokens = datasets.max_tokens(task)
            docs = datasets.samples(
                task, config["data"], config["limit"], config["seed"]
            )
            reports.extend(
                evaluate_task(
                    engine,
                    task,
                    docs,
                    datasets.correct,
                    config,
                    root,
                    matrix,
                    filter_rows(path, meta, task, shared) if cross_model else None,
                )
            )
            export(root, reports)
