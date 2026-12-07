import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from retrieval_eval import Index, metrics, tokens

ROOT = Path(__file__).resolve().parents[1]


class RetrievalTests(unittest.TestCase):
    def test_tokenizer(self):
        self.assertEqual(tokens("ÉTÉ_garden-kit 12"), ["été", "garden", "kit", "12"])

    def test_both_rankers_have_stable_ties_and_no_zero_hits(self):
        index = Index([{"id": ident, "title": "garden", "text": "spring"}
                       for ident in ("b", "a")])
        for method in ("bm25", "tfidf"):
            self.assertEqual([d for d, _ in index.rank("garden", method, 10)], ["a", "b"])
            self.assertEqual(index.rank("unseen", method, 10), [])

    def test_metrics_graded_and_duplicate(self):
        scores = metrics(["support", "support", "answer"], {"answer": 3, "support": 1}, 2)
        self.assertEqual(scores["recall"], 0.5)
        self.assertEqual(scores["mrr"], 1.0)
        self.assertAlmostEqual(scores["ndcg"], 1 / (7 + 1 / math.log2(3)))

    def test_metric_empty_and_ideal(self):
        self.assertEqual(metrics([], {"a": 1}, 3), {"recall": 0, "mrr": 0, "ndcg": 0})
        self.assertEqual(metrics(["a"], {"a": 3}, 3), {"recall": 1, "mrr": 1, "ndcg": 1})


class CLITests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, "-m", "retrieval_eval", *args], cwd=ROOT,
                              capture_output=True, text=True)

    def test_benchmark_reproducible(self):
        result = self.run_cli("benchmark", "--format", "json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.run_cli("benchmark", "--format", "json").stdout, result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual(report["queries"], 16)
        self.assertEqual(report["rankers"]["bm25"]["slices"]["paraphrase"]["recall"], 0.25)
        self.assertEqual(len(report["sha256"]["corpus"]), 64)

    def test_markdown_snapshot(self):
        report = self.run_cli("benchmark")
        self.assertEqual(report.returncode, 0, report.stderr)
        self.assertEqual(report.stdout, (ROOT / "examples/benchmark.md").read_text())

    def test_search(self):
        result = self.run_cli("search", "--k", "1", "telescope hold photo ID")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)[0]["id"], "aurora-holds")

    def test_regression_floor(self):
        self.assertEqual(self.run_cli("benchmark", "--min-bm25-ndcg", "0.77").returncode, 0)
        result = self.run_cli("benchmark", "--min-bm25-ndcg", "1")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Offline retrieval benchmark", result.stdout)

    def test_bad_arguments(self):
        self.assertEqual(self.run_cli("benchmark", "--k", "0").returncode, 2)
        self.assertEqual(self.run_cli("benchmark", "--min-bm25-ndcg", "nan").returncode, 2)

    def test_bad_judgment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"id":"q","text":"x","slice":"edge","grades":{"missing":3}}\n')
            result = self.run_cli("benchmark", "--queries", str(path))
        self.assertEqual(result.returncode, 2)
        self.assertIn("bad.jsonl:1", result.stderr)
