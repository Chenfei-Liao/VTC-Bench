"""Read historical MMStar exports without extracting or modifying the archive."""

import json
import struct
import zipfile
import zlib
from pathlib import Path

from .metrics import macro_accuracy
from .results import read_rows, write_json


def complete_prefix(path):
    """Only for in-progress ZIPs with streaming DEFLATE and signed descriptors."""
    with path.open("rb") as stream:
        while True:
            header = stream.read(30)
            if len(header) < 30 or header[:4] != b"PK\x03\x04":
                return
            _, _, flags, method, _, _, _crc, size, _length, n, extra = struct.unpack(
                "<4s5H3I2H", header
            )
            name = stream.read(n).decode("utf-8", errors="replace")
            stream.seek(extra, 1)
            if not flags & 8:
                stream.seek(size, 1)
                continue
            if method != 8:
                return
            decoder = zlib.decompressobj(-15)
            start = stream.tell()
            payload = bytearray()
            checksum = total = 0
            while not decoder.eof:
                chunk = stream.read(65536)
                if not chunk:
                    return
                data = decoder.decompress(chunk)
                checksum = zlib.crc32(data, checksum)
                total += len(data)
                if name.endswith("mmstar.jsonl"):
                    payload.extend(data)
            stream.seek(-len(decoder.unused_data), 1)
            compressed = stream.tell() - start
            descriptor = stream.read(16)
            if len(descriptor) != 16:
                return
            if struct.unpack("<4sIII", descriptor) != (
                b"PK\x07\x08",
                checksum,
                compressed,
                total,
            ):
                raise ValueError(f"Invalid ZIP data descriptor for {name}")
            if payload:
                yield name, payload.splitlines()


def members(path, partial):
    if partial and not zipfile.is_zipfile(path):
        yield from complete_prefix(path)
        return
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if entry.filename.endswith("mmstar.jsonl"):
                with archive.open(entry) as data:
                    yield entry.filename, data


def historical_rows(lines):
    result = {}
    for line in lines:
        item = json.loads(line)
        doc = item["doc"]
        index = str(doc["index"])
        if index in result:
            raise ValueError(f"Duplicate MMStar index: {index}")
        result[index] = {
            "answer": doc["answer"],
            "l2_category": doc["l2_category"],
            "method": item["average"]["score"] >= 0.5,
            "text": item["filtered_resps"][0],
        }
    return result


def compare(path, root, partial=False):
    """Join only on matching model, method, budget, dataset, sample ID and label."""
    experiments = {}
    for summary in root.rglob("summary.json"):
        meta = json.loads(summary.read_text())
        if "mmstar" not in meta["dataset"].lower():
            continue
        model = meta["model"].split("@")[0].split("/")[-1].lower()
        if meta.get("backend") == "llava" and "onevision" in model and "7b" in model:
            model = "llava-ov-7b"
        key = model, meta["method"].lower(), float(meta["budget"])
        experiments.setdefault(key, []).append(summary.parent)
    output = {"partial": not zipfile.is_zipfile(path), "history": [], "matches": []}
    for name, lines in members(path, partial):
        parts = Path(name).parts
        if len(parts) < 4 or "__MACOSX" in parts:
            continue
        model, method, value = parts[-4:-1]
        try:
            key = model.lower(), method.lower(), float(value)
        except ValueError:
            continue
        old = historical_rows(lines)
        if not old:
            continue
        output["history"].append(
            {
                "member": name,
                "total": len(old),
                "accuracy_pct": round(
                    sum(x["method"] for x in old.values()) * 100 / len(old), 3
                ),
                "macro_pct": macro_accuracy(old.values(), "method"),
            }
        )
        for folder in experiments.get(key, []):
            rows = read_rows(folder / "samples.jsonl")
            mismatches = []
            same = previous = current = 0
            for row in rows:
                ref = old.get(str(row["doc_id"]))
                if ref is None or ref["answer"] != row["answer"]:
                    raise ValueError(f"MMStar ID or answer mismatch: {row['doc_id']}")
                previous += ref["method"]
                current += row["method"]
                same += ref["text"] == row["predictions"]["method"]
                if ref["method"] != row["method"]:
                    mismatches.append(row["doc_id"])
            output["matches"].append(
                {
                    "member": name,
                    "experiment": str(folder),
                    "total": len(rows),
                    "old_correct": previous,
                    "new_correct": current,
                    "identical_predictions": same,
                    "changed_correctness_ids": mismatches,
                }
            )
    if not output["history"]:
        raise ValueError("No complete MMStar JSONL members found")
    write_json(root / "archive_comparison.json", output)
    print(
        f"Partial archive: {output['partial']}; {len(output['history'])} historical logs; {len(output['matches'])} matched runs"
    )
