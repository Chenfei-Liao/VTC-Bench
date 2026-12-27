import json
import tempfile
import unittest
from pathlib import Path

from vtcbench.results import analyze
from vtcbench.runner import run


class Task:
    @staticmethod
    def max_tokens(task):
        return 16

    @staticmethod
    def samples(task, path, limit, seed):
        for i in range(3):
            yield {"index": i, "answer": "A", "category": task}, i, "prompt"

    @staticmethod
    def correct(task, text, doc):
        return text == doc["answer"]


class Model:
    def __init__(self, fail_at=None):
        self.calls = 0
        self.fail_at = fail_at

    def prepare(self, image, prompt, scale=1):
        return image, scale

    def predict(self, inputs, budget=None, method=None):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("interrupted")
        i, scale = inputs
        if method:
            return ("A" if i == 0 or method == "dart" else "B"), int(budget * 100)
        return ("A" if i == 0 or (i == 1 and scale == 1) else "B"), 100 // scale**2


class TestRunner(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = {
            "model": "stub",
            "methods": ["dart", "fastv"],
            "scales": [2, 4],
            "sources": {"mmstar": "stub@1"},
            "seed": 42,
            "limit": 3,
            "data": None,
        }

    def test_shared_baselines(self):
        model = Model()
        run(self.config, self.root, False, lambda: model, Task)
        self.assertEqual(model.calls, 3 * (1 + 2 + 4))
        self.assertEqual(len(list(self.root.rglob("summary.json"))), 4)
        csv = self.root / "comparison.csv"
        before = csv.read_text()
        analyze(self.root)
        self.assertEqual(before, csv.read_text())
        with self.assertRaises(ValueError):
            run(self.config, self.root, False, Model, Task)

    def test_resume(self):
        with self.assertRaises(RuntimeError):
            run(self.config, self.root, False, lambda: Model(11), Task)
        with self.assertRaises(ValueError):
            run({**self.config, "seed": 0}, self.root, True, Model, Task)
        model = Model()
        run(self.config, self.root, True, lambda: model, Task)
        self.assertEqual(model.calls, 11)
        for path in self.root.rglob("summary.json"):
            data = json.loads(path.read_text())
            self.assertEqual(data["metrics"]["excluded"], 1)
            self.assertEqual(
                data["metrics"]["A"]["correct"], int(data["method"] == "dart")
            )
            self.assertEqual(data["metrics"]["B"]["correct"], 1)

    def test_llava_uses_qwen_groups(self):
        qwen = self.root / "qwen"
        llava = self.root / "llava"
        config = {
            **self.config,
            "backend": "qwen",
            "model": "Qwen/Qwen2-VL-7B-Instruct@test",
        }
        run(config, qwen, False, Model, Task)

        class Target(Model):
            def predict(self, inputs, budget=None, method=None):
                if method is None:
                    assert inputs[1] == 1
                    return "B", 200
                return super().predict(inputs, budget, method)

        config = {**self.config, "backend": "llava"}
        run(config, llava, False, Target, Task, qwen)
        for path in llava.rglob("summary.json"):
            result = json.loads(path.read_text())
            self.assertEqual(result["metrics"]["excluded"], 1)
            self.assertEqual(result["metrics"]["A"]["total"], 1)
            self.assertEqual(result["metrics"]["B"]["total"], 1)
            self.assertEqual(
                result["observed_retention"]["method"],
                int(result["budget"] * 100) / 200,
            )
        run(config, llava, True, lambda: Model(1), Task, qwen)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            run({**config, "seed": 1}, self.root / "other", False, Target, Task, qwen)

    def test_single_layout(self):
        run(
            {**self.config, "scales": [2], "methods": ["dart"]},
            self.root,
            False,
            Model,
            Task,
        )
        path = self.root / "samples.jsonl"
        path.write_text(path.read_text().splitlines()[0] + "\n")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analyze(self.root)
