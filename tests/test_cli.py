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
            code = main(["retrieve", "--no-neural-retrieval", "--question", "What was 3M FY2018 capital expenditure?", "--top-k", "3"])
        self.assertEqual(code, 0)
        docs = json.loads(buf.getvalue())
        self.assertEqual(len(docs), 3)
        self.assertIn("text", docs[0])
        self.assertIn("chunk_id", docs[0])

    def test_eval_retriever_prints_recall_summary(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main(["eval-retriever", "--no-neural-retrieval"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertIn("lexical_hybrid", report)
        self.assertIn("bm25", report)
        self.assertGreater(report["lexical_hybrid"]["recall@3"], report["bm25"]["recall@3"])

    def test_verify_subcommand_parses_args(self) -> None:
        # Verify help exits cleanly and exposes the verify subcommand flags.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
            main(["verify", "--help"])
        self.assertEqual(ctx.exception.code, 0)
        help_text = buf.getvalue()
        self.assertIn("--question", help_text)
        self.assertIn("--response", help_text)
        self.assertIn("--threshold", help_text)

    def test_calibrate_and_batch_subcommands_parse_args(self) -> None:
        for cmd in ("calibrate", "batch-ask", "batch-verify"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit) as ctx:
                main([cmd, "--help"])
            self.assertEqual(ctx.exception.code, 0)
            self.assertTrue(len(buf.getvalue()) > 20)


if __name__ == "__main__":
    unittest.main()
