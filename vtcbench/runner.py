"""Share uncompressed predictions across the methods in a single experiment."""

import json
from contextlib import ExitStack
from itertools import product

from .metrics import group
from .results import export, read_rows, report, run_directory


def evaluate_task(engine, task, documents, correct, config, root, matrix):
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
            for (scale, method), (_, rows, stream) in runs.items():
                if i < len(rows):
                    row = rows[i]
                    if row["doc_id"] != doc_id or row["answer"] != doc["answer"]:
                        raise ValueError(f"Dataset changed at {task} row {i}")
                    origin = row["predictions"]["origin"], row["origin_tokens"]
                    small[scale] = (
                        row["predictions"]["downsample"],
                        row["downsample_tokens"],
                    )
                    continue
                if original is None:
                    original = engine.prepare(image, prompt)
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
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                rows.append(row)
            if i == 0 or (i + 1) % 50 == 0:
                print(f"{task}: {i + 1} examples x {len(pairs)} configurations")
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


def run(config, root, resume, load_engine, datasets):
    matrix = len(config["sources"]) * len(config["scales"]) * len(config["methods"]) > 1
    with run_directory(root, config, resume):
        engine = load_engine()
        reports = []
        for task in config["sources"]:
            engine.max_new_tokens = datasets.max_tokens(task)
            docs = datasets.samples(
                task, config["data"], config["limit"], config["seed"]
            )
            reports.extend(
                evaluate_task(
                    engine, task, docs, datasets.correct, config, root, matrix
                )
            )
            export(root, reports)
