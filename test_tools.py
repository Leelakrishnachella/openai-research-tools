import json
import unittest
from unittest.mock import Mock
from types import SimpleNamespace

from evaluate import explain, metrics
from search import rank


class ToolsTest(unittest.TestCase):
    def test_counts(self):
        rows = [dict(actual=a, predicted=b) for a, b in ["11", "11", "10", "00"]]
        self.assertEqual(metrics(rows), dict(tp=2, fn=1, tn=1, fp=0,
                         precision=1, recall=0.666667, f1=0.8))

    def test_no_positives(self):
        self.assertIsNone(metrics([dict(actual="0", predicted="0")])["f1"])

    def test_invalid(self):
        for rows in ([], [{}], [dict(actual="1", predicted="2")]):
            with self.assertRaises(ValueError):
                metrics(rows)

    def test_summary_payload(self):
        client = Mock()
        client.responses.create.return_value.output_text = "Summary"
        report = metrics([dict(actual="1", predicted="0", identifier="private")])
        self.assertEqual(explain(report, client, "demo"), "Summary")
        args = client.responses.create.call_args.kwargs
        self.assertEqual(json.loads(args["input"]), report)
        self.assertNotIn("private", args["input"])
        self.assertFalse(args["store"])

    papers = [dict(title="Motion", abstract="Wrist data"),
              dict(title="Vision", abstract="Image classification")]

    def test_local(self):
        self.assertEqual(rank("IMAGE", self.papers, 1)[0][1], "Vision")

    def test_bad_query(self):
        with self.assertRaises(ValueError):
            rank(" ", self.papers)

    def test_embedding_order(self):
        client = Mock()
        client.embeddings.create.return_value.data = [
            SimpleNamespace(index=i, embedding=v)
            for i, v in [(2, [0, 1]), (0, [1, 0]), (1, [2, 0])]]
        self.assertEqual(rank("movement", self.papers, client=client),
                         [(1.0, "Motion"), (0.0, "Vision")])


if __name__ == "__main__":
    unittest.main()
