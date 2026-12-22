"""CPU unit tests for the FinGuard CLI entry point."""
from __future__ import annotations

import contextlib
import io
import json
import unittest

from finguard.cli import main


class TestFinGuardCLI(unittest.TestCase):
    def test_retrieve_returns_top_k_json(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["retrieve", "--question", "What was 3M FY2018 capital expenditure?", "--top-k", "3"])
        self.assertEqual(code, 0)
        docs = json.loads(buf.getvalue())
        self.assertEqual(len(docs), 3)
        self.assertIn("text", docs[0])
        self.assertIn("chunk_id", docs[0])

    def test_eval_retriever_prints_recall_summary(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["eval-retriever"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertIn("hybrid", report)
        self.assertIn("bm25", report)
        self.assertGreater(report["hybrid"]["recall@3"], report["bm25"]["recall@3"])

    def test_verify_subcommand_parses_args(self) -> None:
        # Verify help exits cleanly and exposes the verify subcommand flags.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
            main(["verify", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        self.assertIn("--question", help_text)
        self.assertIn("--response", help_text)


if __name__ == "__main__":
    unittest.main()
