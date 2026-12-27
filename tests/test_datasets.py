import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from vtcbench import datasets as ds


class DatasetsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        Image.new("L", (3, 2), 123).save(self.root / "sample.png")
        self.image = (self.root / "sample.png").read_bytes()

    def test_local(self):
        suffix = "\nAnswer the question using a single word or phrase."
        letter = "\nAnswer with the option's letter from the given choices directly"
        options = "Hint Q There are several options:\nA. cat\nB. dog\n"
        prompts = {
            "mmstar": "Q" + letter,
            "chartqa": "Q\nAnswer the question with a single word.",
            "gqa": "Q" + suffix,
            "pope": "Q" + suffix,
            "mme": "Q" + suffix,
            "ocrbench": "Q",
            "mmbench": options + letter + ".",
            "mmbench_cn": options + "\n请直接使用所提供的选项字母作为答案回答。",
        }
        self.assertEqual(set(ds.NAMES), set(prompts))
        for name in ds.NAMES:
            with self.subTest(name=name):
                row = {
                    "question": "Q",
                    "image": {"bytes": self.image, "path": None},
                    "hint": "Hint",
                    "A": "cat",
                    "B": "dog",
                    "C": "nan",
                    "answer": "B",
                }
                if name == "mmstar":
                    row.update(index=99, image=self.image)
                if name in ("mme", "pope"):
                    row.update(answer="Yes", question_id="id")
                if name == "mme":
                    row["question"] += " Please answer yes or no."
                if name == "ocrbench":
                    row.update(answer=["b", "c"], dataset="scene", question_type="text")
                path = self.root / "sample.parquet"
                pq.write_table(pa.Table.from_pylist([row]), path)
                [(doc, image, prompt)] = ds.samples(name, str(path), 1, 42)
                self.assertEqual(prompt, prompts[name])
                self.assertEqual(image.mode, "RGB")
                self.assertEqual(doc["index"], row.get("index", 0))
                self.assertTrue(doc["category"])
                self.assertTrue(
                    ds.correct(
                        name,
                        "Yes" if name in ("mme", "pope") else "B",
                        json.loads(json.dumps(doc, allow_nan=False)),
                    )
                )
                self.assertGreater(ds.max_tokens(name), 0)
                self.assertIn("@", ds.source(name))

    def test_remote_gqa_join(self):
        def download(repo, file, repo_type, revision):
            self.assertEqual(repo, "lmms-lab/GQA")
            self.assertEqual(repo_type, "dataset")
            self.assertIn(revision, ds.source("gqa"))
            path = self.root / file
            path.parent.mkdir()
            rows = (
                [{"id": "img", "image": {"bytes": self.image}}]
                if "_images/" in file
                else [
                    {
                        "id": "q",
                        "imageId": "img",
                        "question": "Q",
                        "answer": "cat",
                        "types": {"structural": "query"},
                    }
                ]
            )
            pq.write_table(pa.Table.from_pylist(rows), path)
            return str(path)

        with patch("huggingface_hub.hf_hub_download", side_effect=download) as mock:
            [(doc, image, _)] = ds.samples("gqa", None, None, 0)
            self.assertEqual(mock.call_count, 2)
            self.assertEqual(doc["category"], "query")
            self.assertEqual(image.size, (3, 2))

    def test_sampling(self):
        path = self.root / "test.jsonl"
        path.write_text(
            (json.dumps({"question": "Q", "answer": "a", "image": "sample.png"}) + "\n")
            * 8
        )

        def indices(limit):
            return [
                doc["index"] for doc, _, _ in ds.samples("gqa", str(path), limit, 1)
            ]

        self.assertEqual(indices(3), indices(None)[:3])
        self.assertEqual(sorted(indices(None)), list(range(8)))
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                indices(bad)

    def test_scoring(self):
        for task, pred, answer, expected in [
            ("chartqa", "105", "100", True),
            ("chartqa", "106", "100", False),
            ("chartqa", "25%", "0.25", True),
            ("chartqa", "0.0", "0", False),
            ("gqa", "Red!", "red", True),
            ("pope", "yes.", "yes", False),
            ("mme", "N.", "No", True),
            ("mme", "Yes, certainly", "Yes", True),
            ("ocrbench", "This is CAT", ["dog", "cat"], True),
            ("mmstar", "The answer is C", "C", True),
            ("mmbench", "(B).", "B", True),
            ("mmbench_cn", "A B", "B", False),
        ]:
            with self.subTest(task=task, pred=pred):
                self.assertIs(ds.correct(task, pred, {"answer": answer}), expected)
        self.assertTrue(
            ds.correct("mmbench_cn", "答案是猫", {"A": "猫", "B": "狗", "answer": "A"})
        )
        self.assertTrue(
            ds.correct("ocrbench", "x +\n y", {"dataset": "HME100k", "answer": ["x+y"]})
        )
