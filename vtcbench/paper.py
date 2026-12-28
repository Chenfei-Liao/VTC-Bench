"""Run the paper adapters in separate processes and pair native lmms logs."""

import json
import os
import subprocess
from itertools import product

from tools.analyze_results import analyze_dataset_groups, is_correct_by_dataset
from . import datasets, llava, qwen_checkpoint
from .results import export, report, run_directory

QWEN = f"{qwen_checkpoint.MODEL}@{qwen_checkpoint.REVISION}"
LLAVA = f"{llava.MODEL}@{llava.REVISION}"
TASK_NAMES = {"mmbench": "mmbench_en_dev", "mmbench_cn": "mmbench_cn_dev"}


def adapter(backend, checkpoint, method, scale):
    args = {"pretrained": checkpoint}
    budget = round(1 / scale**2, 4)
    if backend == "qwen":
        args.update(
            use_flash_attention_2=True,
            min_pixels=qwen_checkpoint.MIN_PIXELS,
            max_pixels=qwen_checkpoint.MAX_PIXELS,
        )
        if method in (None, "dart"):
            args.update(
                device_map="cuda",
                Sparse=method == "dart",
                pruned_layer=2,
                image_token_start_index=0,
                image_token_length=0,
                max_num_trunction=128,
                reduction_ratio=round(1 - budget, 4) if method else 0,
                pivot_image_token=4,
                pivot_text_token=4,
            )
            return "dart", "qwen2_vl", args
        name = "qwen2_vl_with_kvcache"
    else:
        name = "llava_onevision_with_kvcache"
    if method != "dart":
        args.update(method=method, budgets=budget)
    return "effi", name, args


def evaluate(dest, config, task, backend, checkpoint, method, scale):
    samples = dest / "samples.jsonl"
    metrics = dest / "results.json"
    if not (samples.exists() and metrics.exists()):
        fork, model, args = adapter(backend, checkpoint, method, scale)
        job = dict(
            dest=str(dest),
            task=task,
            name=TASK_NAMES.get(task, task),
            model=model,
            args=args,
            extension=(
                round(1 / scale**2, 4)
                if backend == "llava" and method == "dart"
                else None
            ),
            seed=config["seed"],
            limit=config["limit"],
        )
        env = dict(
            os.environ,
            DART_DOWNSAMPLE=str(method == "dart").lower(),
            VTC_IMAGE_RATIO=str(scale if method is None else 1),
        )
        print(f"{fork}/lmms-eval: {dest}", flush=True)
        subprocess.run(
            ["bash", "lmms-env.sh", fork, json.dumps(job)], env=env, check=True
        )
    return samples


def indexed(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = str(row["doc_id"])
            if key in rows:
                raise ValueError(f"Duplicate ID {key} in {path}")
            rows[key] = row
    if not rows:
        raise ValueError(f"Empty log: {path}")
    return rows


def pair(task, paths):
    logs = {key: indexed(path) for key, path in paths.items()}
    if any(log.keys() != logs["origin"].keys() for log in logs.values()):
        raise ValueError(f"Unmatched {task} sample IDs")
    a, b, _ = analyze_dataset_groups(paths["origin"], paths["downsample"], task)
    groups = {**dict.fromkeys(a, "A"), **dict.fromkeys(b, "B")}
    for key, origin in logs["origin"].items():
        items = {k: v[key] for k, v in logs.items()}
        doc = origin["doc"]
        for row in items.values():
            if row["target"] != origin["target"] or any(
                row["doc"].get(f) != doc.get(f)
                for f in ("index", "question", "question_id")
            ):
                raise ValueError(f"Unmatched {task} example {key}")
        yield {
            "doc_id": doc["index"] if task == "mmstar" else origin["doc_id"],
            "answer": doc.get("answer", origin["target"]),
            "category": doc.get("category"),
            "l2_category": doc.get("l2_category"),
            "group": groups.get(key),
            "predictions": {k: v["filtered_resps"][0] for k, v in items.items()},
            **{k: bool(is_correct_by_dataset(v, task)) for k, v in items.items()},
        }


def run_paper(args, root, tasks, methods, scales):
    backends = ["qwen", "llava"] if args.backend == "all" else [args.backend]
    models = {k: args.model or (QWEN if k == "qwen" else LLAVA) for k in backends}
    config = dict(
        protocol="lmms-eval-v1",
        qwen_min_pixels=qwen_checkpoint.MIN_PIXELS,
        qwen_max_pixels=qwen_checkpoint.MAX_PIXELS,
        models=models,
        filter_model=models.get("qwen", QWEN),
        methods=methods,
        scales=scales,
        seed=args.seed,
        limit=None if args.full else args.limit,
        sources={t: datasets.source(t) for t in tasks},
    )
    if "mme" in tasks and config["limit"] and config["limit"] % 2:
        raise ValueError(
            "MME requires complete question pairs; use --full or an even --limit"
        )
    if any(t.startswith("mmbench") for t in tasks):
        key = "AZURE_API_KEY" if os.getenv("API_TYPE") == "azure" else "OPENAI_API_KEY"
        if not os.getenv(key):
            raise ValueError(
                f"MMBench uses external grading; set {key} or choose --lightweight"
            )
    with run_directory(root, config, args.resume):
        reports = []
        for task in tasks:
            raw = root / "lmms" / task

            def baseline(scale):
                return evaluate(
                    raw / "filter" / str(scale),
                    config,
                    task,
                    "qwen",
                    config["filter_model"],
                    None,
                    scale,
                )

            origin = baseline(1)
            for scale in scales:
                downsample = baseline(scale)
                for backend, method in product(backends, methods):
                    target = evaluate(
                        raw / backend / f"ds{scale}" / method,
                        config,
                        task,
                        backend,
                        models[backend],
                        method,
                        scale,
                    )
                    paths = dict(origin=origin, downsample=downsample, method=target)
                    dest = root / backend if len(backends) > 1 else root
                    if len(tasks) * len(scales) * len(methods) > 1:
                        dest = dest / task / f"ds{scale}" / method
                    dest.mkdir(parents=True, exist_ok=True)
                    rows = list(pair(task, paths))
                    with (dest / "samples.tmp").open("w") as stream:
                        for row in rows:
                            print(json.dumps(row, ensure_ascii=False), file=stream)
                    (dest / "samples.tmp").replace(dest / "samples.jsonl")
                    native = {
                        k: json.loads(p.with_name("results.json").read_text())[
                            "results"
                        ]
                        for k, p in paths.items()
                    }
                    meta = dict(
                        config,
                        task=task,
                        dataset=config["sources"][task],
                        backend=backend,
                        model=models[backend],
                        method=method,
                        scale=scale,
                        budget=round(1 / scale**2, 4),
                        lmms_results=native,
                    )
                    reports.append(report(dest, meta, rows))
                    print(task, backend, scale, method, reports[-1]["metrics"])
            export(root, reports)
