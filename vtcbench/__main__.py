"""CLI for both single runs and experiment matrices."""

import argparse
from datetime import datetime
from pathlib import Path

from .results import analyze
from .runner import run, write_filter

METHODS = ("dart", "fastv", "visionzip", "prumerge+")
SCALES = (2, 3, 4, 5, 10)


def selection(parser, values, allowed):
    if values == ["all"]:
        return list(allowed)
    invalid = set(values) - set(allowed)
    if invalid or len(set(values)) != len(values):
        parser.error(
            f"Choose distinct values from {allowed} or 'all'; received {values}"
        )
    return values


def main():
    parser = argparse.ArgumentParser(
        prog="./run.sh", description="VTC-Bench paired visual token evaluation"
    )
    parser.add_argument(
        "--list", action="store_true", help="List datasets, methods and scales"
    )
    parser.add_argument(
        "--analyze",
        type=Path,
        metavar="DIR",
        help="Recompute metrics from paired JSONL logs without GPU",
    )
    parser.add_argument("--backend", choices=["qwen", "llava", "all"], default="qwen")
    parser.add_argument(
        "--lightweight",
        action="store_true",
        help="Use the standalone local scorer instead of lmms-eval",
    )
    parser.add_argument("--model", help="Local weights for the selected backend")
    parser.add_argument(
        "--dataset", "--tasks", nargs="+", default=["mmstar"], help="Task names or all"
    )
    parser.add_argument("--data", help="Local dataset path (single task only)")
    parser.add_argument(
        "--method", "--methods", nargs="+", default=["dart"], help="Method names or all"
    )
    parser.add_argument(
        "--scale",
        "--scales",
        nargs="+",
        default=["2"],
        help="Downsampling factors or all",
    )
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--limit", type=int, default=60, help="Sample cap per dataset (default: 60)"
    )
    size.add_argument("--full", action="store_true", help="Evaluate all examples")
    parser.add_argument("--seed", type=int, help="Override the evaluator RNG seeds")
    parser.add_argument(
        "--output", type=Path, help="New directory under analysis_results by default"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue --output with identical settings",
    )
    parser.add_argument(
        "--archive", type=Path, help="Compare MMStar runs with an original results ZIP"
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Read CRC-verified complete entries of an uploading ZIP",
    )
    parser.add_argument("--filter-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--filter-run", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.filter_only and (args.backend != "qwen" or args.model):
        parser.error("--filter-only requires the default Qwen model")
    if args.filter_run and args.backend != "llava":
        parser.error("--filter-run requires LLaVA")
    if args.archive:
        from .archive import compare

        if not args.output or not args.output.is_dir():
            parser.error(
                "--archive requires an existing --output directory of experiments"
            )
        compare(args.archive, args.output, args.partial)
        return
    if args.analyze:
        analyze(args.analyze)
        return
    from . import datasets

    if args.list:
        print("Backends: qwen llava all")
        print("Datasets:", *datasets.NAMES)
        print("Methods:", *METHODS)
        print("Scales:", *SCALES)
        return
    tasks = selection(parser, args.dataset, datasets.NAMES)
    scales = [int(x) for x in selection(parser, args.scale, tuple(map(str, SCALES)))]
    if (
        args.limit < 1
        or (args.data and len(tasks) != 1)
        or (args.resume and not args.output)
    ):
        parser.error(
            "Use positive --limit, --data with one task, --resume with --output"
        )
    if not args.full and "mmstar" in tasks and args.limit > 1500:
        parser.error("MMStar has only 1500 examples; use --full for mixed datasets")
    methods = selection(parser, args.method, METHODS)
    root = args.output or Path("analysis_results") / datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    if not args.lightweight:
        from .paper import run_paper

        if args.data or args.filter_only or args.filter_run:
            parser.error("--data and custom filter runs require --lightweight")
        if args.model and args.backend == "all":
            parser.error("--model requires one backend")
        run_paper(args, root, tasks, methods, scales)
        return
    if args.seed is None:
        args.seed = 42
    if args.backend == "all":
        import subprocess

        if args.model:
            parser.error("--model selects one checkpoint; use a single backend")
        for backend in ("qwen", "llava"):
            cmd = [
                "./run.sh",
                "--lightweight",
                "--backend",
                backend,
                "--output",
                str(root / backend),
                "--dataset",
                *tasks,
                "--method",
                *methods,
                "--scale",
                *map(str, scales),
                "--seed",
                str(args.seed),
            ]
            cmd.extend(["--full"] if args.full else ["--limit", str(args.limit)])
            if backend == "llava":
                cmd.extend(["--filter-run", str(root / "qwen")])
            if args.data:
                cmd.extend(["--data", args.data])
            if args.resume:
                cmd.append("--resume")
            subprocess.run(cmd, check=True)
        analyze(root)
        return

    import torch
    import transformers

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16-capable CUDA GPU is required")
    if args.backend == "qwen":
        from huggingface_hub import snapshot_download

        from . import dart

        model = args.model or f"{dart.MODEL}@{dart.REVISION}"

        def load_engine():
            path = args.model or snapshot_download(
                dart.MODEL,
                revision=dart.REVISION,
                allow_patterns=["*.safetensors", "*.json", "*.txt"],
            )
            return dart.Dart(path)

    else:
        from . import llava

        methods = selection(parser, args.method, llava.METHODS)
        model = args.model or f"{llava.MODEL}@{llava.REVISION}"

        def load_engine():
            return llava.Llava(args.model)

    config = {
        "backend": args.backend,
        "model": model,
        "methods": methods,
        "scales": scales,
        "sources": {task: args.data or datasets.source(task) for task in tasks},
        "data": args.data,
        "seed": args.seed,
        "limit": None if args.full else args.limit,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    print(f"Output: {root}", config)
    if args.filter_only:
        write_filter(config, root, load_engine, datasets)
        return
    run(config, root, args.resume, load_engine, datasets, args.filter_run)


if __name__ == "__main__":
    main()
