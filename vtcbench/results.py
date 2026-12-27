"""Run metadata, resumable per-example predictions and aggregate exports."""

import csv
import json
from contextlib import contextmanager
from pathlib import Path

from .metrics import group, macro_accuracy, summarize


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def read_rows(path):
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if any(
                type(row[key]) is not bool for key in ("origin", "downsample", "method")
            ):
                raise ValueError(f"Invalid scores in {path}")
            if row["group"] != group(row["origin"], row["downsample"]):
                raise ValueError(f"Incorrect group for {row['doc_id']} in {path}")
            rows.append(row)
    if rows:
        summarize(rows)  # includes duplicate-ID validation
    return rows


@contextmanager
def run_directory(root, config, resume):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "run.json"
        if manifest.exists():
            if not resume:
                raise ValueError(
                    f"Existing run: {root}; use --resume or a new --output"
                )
            if json.loads(manifest.read_text()) != config:
                raise ValueError(
                    "Resume rejected: configuration or environment changed"
                )
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError(f"Refusing to overwrite untracked results in {root}")
        else:
            write_json(manifest, config)
        yield


def report(directory, metadata, rows):
    metrics = summarize(rows)
    total = len(rows)
    metrics["excluded"] = total - metrics["origin"]["correct"]
    result = {**metadata, "metrics": metrics}
    if metadata.get("task") == "mmstar" and all(row.get("l2_category") for row in rows):
        result["mmstar_macro_pct"] = {
            key: macro_accuracy(rows, key) for key in ("origin", "downsample", "method")
        }
    if all("method_tokens" in row for row in rows):
        original = sum(row["origin_tokens"] for row in rows)
        if original:
            target = sum(
                row.get("target_origin_tokens", row["origin_tokens"]) for row in rows
            )
            result["observed_retention"] = {
                "downsample": round(
                    sum(row["downsample_tokens"] for row in rows) / original, 5
                ),
                "method": (
                    round(sum(row["method_tokens"] for row in rows) / target, 5)
                    if target
                    else None
                ),
            }
    if (
        metadata.get("backend") == "qwen"
        and metadata.get("task") == "mmstar"
        and metadata.get("method") == "dart"
        and metadata.get("scale") == 2
        and metadata["model"].startswith("Qwen/Qwen2-VL-7B-Instruct@")
        and metadata["dataset"].startswith("Lin-Chen/MMStar@")
        and total == 1500
        and "mmstar_macro_pct" in result
    ):
        reference = {
            "origin": 57.1,
            "downsample": 50.1,
            "method": 47.2,
            "A": 47.0,
            "B": 77.7,
        }
        measured = {
            **result["mmstar_macro_pct"],
            "A": metrics["A"]["accuracy_pct"],
            "B": metrics["B"]["accuracy_pct"],
        }
        result["paper_comparison"] = {
            "source": "https://arxiv.org/html/2510.07143v2",
            "reference_pct": reference,
            "delta_pp": {
                k: round(v - reference[k], 3) if v is not None else None
                for k, v in measured.items()
            },
        }
    write_json(directory / "summary.json", result)
    return result


def export(root, reports):
    if not reports:
        raise ValueError(f"No completed experiments under {root}")
    records = []
    for r in reports:
        record = {
            key: r[key]
            for key in ("model", "dataset", "method", "scale", "budget", "seed")
        }
        record["filter_model"] = r.get("filter_model", r["model"])
        for key in ("origin", "downsample", "method", "A", "B"):
            for field, value in r["metrics"][key].items():
                record[f"{key}_{field}"] = value
        record["excluded"] = r["metrics"]["excluded"]
        for key in ("downsample", "method"):
            record[f"{key}_retention"] = r.get("observed_retention", {}).get(key)
        for key in ("origin", "downsample", "method"):
            record[f"{key}_macro_pct"] = r.get("mmstar_macro_pct", {}).get(key)
        records.append(record)
    dest = root / "comparison.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    dest.with_suffix(".tmp").replace(dest)
    print(f"{len(records)} experiments: {dest}")


def analyze(root: Path):
    reports = []
    for summary in sorted(root.rglob("summary.json")):
        path = summary.with_name("samples.jsonl")
        if not path.exists():
            continue
        metadata = json.loads(summary.read_text())
        rows = read_rows(path)
        if len(rows) != metadata["metrics"]["origin"]["total"]:
            raise ValueError(f"Incomplete sample log: {path}")
        reports.append(report(path.parent, metadata, rows))
    export(root, reports)
