import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from vtcbench.archive import compare
from vtcbench.metrics import macro_accuracy


class HistoricalTest(unittest.TestCase):
    def test_macro(self):
        rows = [{"l2_category": cat, "method": cat == "a"} for cat in "aab"]
        self.assertEqual(macro_accuracy(rows, "method"), 50)

    def test_matching(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            archive = root / "history.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
                for backend in ["Other", "Qwen2-VL-7B-Instruct"]:
                    z.writestr(
                        f"Samples_results/{backend}/fastv/0.25/x_samples_mmstar.jsonl",
                        json.dumps(
                            {
                                "doc": {
                                    "index": 1,
                                    "answer": "A",
                                    "l2_category": "cat",
                                },
                                "average": {"score": 1},
                                "filtered_resps": ["A"],
                            }
                        ),
                    )
            (root / "summary.json").write_text(
                json.dumps(
                    {
                        "dataset": "MMStar",
                        "model": "Qwen/Qwen2-VL-7B-Instruct@hash",
                        "method": "FastV",
                        "budget": 0.25,
                    }
                )
            )
            (root / "samples.jsonl").write_text(
                json.dumps(
                    {
                        "doc_id": 1,
                        "answer": "A",
                        "predictions": {"method": "B"},
                        "origin": True,
                        "downsample": False,
                        "method": False,
                        "group": "A",
                    }
                )
            )
            compare(archive, root)
            report = json.loads((root / "archive_comparison.json").read_text())
            self.assertEqual(len(report["matches"]), 1)
            self.assertEqual(report["matches"][0]["changed_correctness_ids"], [1])
