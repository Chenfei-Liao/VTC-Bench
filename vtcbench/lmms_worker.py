"""One isolated invocation of the vendored lmms-eval (one task and model)."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

from .datasets import _paths, _TASKS


def cached_split(task):
    # Supply pinned Parquet shards to the original task. The task still owns
    # process_docs, prompt construction, generation, filtering and aggregation.
    import datasets

    load = datasets.load_dataset
    split = {
        "mmstar": "val",
        "gqa": "testdev",
        "mmbench": "dev",
        "mmbench_cn": "dev",
    }.get(task, "test")
    paths = _paths(task, None)

    def resolve(path, name=None, **kwargs):
        if path != _TASKS[task].repo:
            return load(path, name, **kwargs)
        files = paths
        if task == "gqa":
            files = [paths[int(name == "testdev_balanced_images")]]
        data = load("parquet", data_files={split: list(map(str, files))})
        if "image" in data[split].features and not isinstance(
            data[split].features["image"], datasets.Image
        ):
            data[split] = data[split].cast_column("image", datasets.Image())
        return data[kwargs["split"]] if kwargs.get("split") else data

    return patch.object(datasets, "load_dataset", resolve)


def install_llava_dart(budget):
    # Additional combination not present in the paper. Preserve lmms generation
    # and scoring; only inject the decoder pruning hooks around generate().
    from lmms_eval.models import get_model
    from .llava import _patch_method

    cls = get_model("llava_onevision_with_kvcache")
    init = cls.__init__

    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        generate = self.model.generate

        def pruned(*args, **kwargs):
            with _patch_method(self.model, "dart", budget, {}) as method:
                kwargs["method"] = method
                return generate(*args, **kwargs)

        self.model.generate = pruned

    cls.__init__ = setup


def main(job):
    from huggingface_hub import snapshot_download
    from lmms_eval import evaluator
    from lmms_eval.utils import handle_non_serializable

    dest = Path(job["dest"])
    dest.mkdir(parents=True, exist_ok=True)
    args = job["args"]
    checkpoint = args["pretrained"]
    if "@" in checkpoint:
        repo, revision = checkpoint.split("@")
        args["pretrained"] = snapshot_download(
            repo,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"],
        )
    if job["extension"]:
        install_llava_dart(job["extension"])
    options = argparse.Namespace(
        output_path=str(dest),
        process_with_media=False,
        model=job["model"],
        tasks=job["name"],
    )
    seeds = {}
    if job["seed"] is not None:
        seeds = dict.fromkeys(
            (
                "random_seed",
                "numpy_random_seed",
                "torch_random_seed",
                "fewshot_random_seed",
            ),
            job["seed"],
        )
    with cached_split(job["task"]):
        result = evaluator.simple_evaluate(
            model=job["model"],
            model_args=",".join(f"{k}={v}" for k, v in args.items()),
            tasks=[job["name"]],
            batch_size=1,
            device="cuda",
            limit=job["limit"],
            log_samples=True,
            cli_args=options,
            **seeds,
        )
    samples = result.pop("samples")[job["name"]]
    if not samples:
        raise ValueError("lmms-eval returned no samples")
    with (dest / "samples.tmp").open("w") as stream:
        for row in samples:
            print(
                json.dumps(row, default=handle_non_serializable, ensure_ascii=False),
                file=stream,
            )
    (dest / "samples.tmp").replace(dest / "samples.jsonl")
    (dest / "results.tmp").write_text(
        json.dumps(result, default=handle_non_serializable, indent=2)
    )
    (dest / "results.tmp").replace(dest / "results.json")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
