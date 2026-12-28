import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from vtcbench.paper import adapter, pair, run_paper
from vtcbench.results import analyze


class PaperTests(unittest.TestCase):
    def test_adapters(self):
        fork, model, args = adapter("qwen", "weights", "dart", 3)
        self.assertEqual((fork, model), ("dart", "qwen2_vl"))
        self.assertTrue(args["Sparse"])
        self.assertTrue(args["use_flash_attention_2"])
        self.assertEqual(args["reduction_ratio"], 0.8889)
        self.assertFalse(adapter("qwen", "weights", None, 2)[2]["Sparse"])
        for target in ("qwen", "llava"):
            for method in ("fastv", "visionzip", "prumerge+"):
                fork, model, args = adapter(target, "weights", method, 3)
                self.assertEqual(fork, "effi")
                self.assertTrue(model.endswith("_with_kvcache"))
                self.assertEqual(args["budgets"], 0.1111)
                self.assertEqual(args["method"], method)

    def test_paper_resolution(self):
        for method in (None, "dart", "fastv", "visionzip", "prumerge+"):
            with self.subTest(method=method):
                args = adapter("qwen", "weights", method, 2)[2]
                self.assertEqual(args["min_pixels"], 3136)
                self.assertEqual(args["max_pixels"], 2408448)
                llava = adapter("llava", "weights", method, 2)[2]
                self.assertNotIn("min_pixels", llava)
                self.assertNotIn("max_pixels", llava)

    def test_native_scores_and_resume(self):
        args = Namespace(
            full=False, backend="all", model=None, limit=3, seed=None, resume=False
        )

        def worker(cmd, env, check):
            job = json.loads(cmd[-1])
            folder = Path(job["dest"])
            folder.mkdir(parents=True)
            self.assertTrue(check)
            if job["model"] == "qwen2_vl":
                scores = [1, 1, 0] if env["VTC_IMAGE_RATIO"] == "1" else [0, 1, 1]
            else:
                scores = [1, 0, 1]
            # All raw text matches. Only the original metric fields may decide groups.
            rows = [
                dict(
                    doc_id=i,
                    doc=dict(index=i + 10, answer="A"),
                    target="A",
                    filtered_resps=["A"],
                    average=dict(score=v),
                )
                for i, v in enumerate(scores)
            ]
            (folder / "samples.jsonl").write_text(
                "".join(json.dumps(r) + chr(10) for r in reversed(rows))
            )
            (folder / "results.json").write_text(
                json.dumps({"results": {"mmstar": {"average,none": 0.7}}})
            )

        with tempfile.TemporaryDirectory() as temp, patch(
            "vtcbench.paper.subprocess.run", side_effect=worker
        ) as launch:
            root = Path(temp)
            params = (args, root, ["mmstar"], ["fastv"], [2])
            run_paper(*params)
            self.assertEqual(launch.call_count, 4)
            for target in ("llava", "qwen"):
                summary = json.loads((root / target / "summary.json").read_text())
                self.assertEqual(
                    summary["lmms_results"]["method"]["mmstar"]["average,none"], 0.7
                )
                self.assertEqual(summary["metrics"]["A"]["correct"], 1)
                self.assertEqual(summary["metrics"]["B"]["correct"], 0)
                self.assertEqual(summary["metrics"]["excluded"], 1)
            args.resume = True
            run_paper(*params)
            self.assertEqual(launch.call_count, 4)
            analyze(root)
            with patch("vtcbench.paper.qwen_checkpoint.MAX_PIXELS", 700 * 28 * 28):
                with self.assertRaisesRegex(ValueError, "Resume rejected"):
                    run_paper(*params)
            args.seed = 7
            with self.assertRaisesRegex(ValueError, "Resume rejected"):
                run_paper(*params)

    def test_mismatched_sample(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = {}
            for name in ("origin", "downsample", "method"):
                paths[name] = Path(temp) / name
                paths[name].write_text(
                    json.dumps(
                        dict(
                            doc_id=0,
                            doc={"index": 0},
                            average={"score": 1},
                            target="A" if name != "method" else "B",
                        )
                    )
                )
            with self.assertRaisesRegex(ValueError, "Unmatched"):
                list(pair("mmstar", paths))
