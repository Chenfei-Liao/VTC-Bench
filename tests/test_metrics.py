import unittest

from vtcbench.metrics import summarize
from vtcbench.mmstar import correct


class MetricsTest(unittest.TestCase):
    def test_denominators(self):
        rows = [
            {"doc_id": i, "origin": o, "downsample": d, "method": m}
            for i, (o, d, m) in enumerate([(1, 0, 1), (1, 0, 0), (1, 1, 1), (0, 1, 1)])
        ]
        result = summarize(rows)
        self.assertEqual(result["method"]["accuracy_pct"], 75)
        self.assertEqual(result["A"]["accuracy_pct"], 50)
        self.assertEqual(result["B"]["total"], 1)
        self.assertEqual(result["B"]["accuracy_pct"], 100)
        self.assertIsNone(summarize(rows[:1])["B"]["accuracy_pct"])
        with self.assertRaises(ValueError):
            summarize(rows + rows)

    def test_answers(self):
        for reply in ["A", " (a)", "Option A.", "The answer is A"]:
            self.assertTrue(correct(reply, "A"))
        self.assertFalse(correct("", "A"))
        self.assertFalse(correct("B", "A"))
