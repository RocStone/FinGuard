"""Concurrency and SSE contract tests for FinGuardService and ThreadingHTTPServer."""
from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from finguard.retriever import FinancialHybridRetriever
from finguard.server import FinGuardService, create_server


class _RaceDetectingFakeEngine:
    """Fails loudly if two threads ever overlap inside stream_answer (verifies mutex lock)."""

    def __init__(self) -> None:
        self._in_flight = 0
        self._overlap_detected = False
        self._guard = threading.Lock()
        self.calibrator = type(
            "Cal",
            (),
            {
                "threshold": 1.0,
                "result": type("Res", (), {"thresholds": {"balanced_fpr05": 1.0}})(),
            },
        )()
        self.seen_thresholds: list[float | None] = []

    def stream_answer(self, prompt: str, **kwargs):
        self.seen_thresholds.append(kwargs.get("threshold"))
        with self._guard:
            self._in_flight += 1
            if self._in_flight > 1:
                self._overlap_detected = True
        try:
            yield {"type": "token", "text": "Revenue ", "sent_index": 0}
            time.sleep(0.06)
            yield {"type": "sentence_scored", "sent_index": 0, "text": "Revenue rose.", "logit": -1.5, "flagged": False}
            yield {"type": "done", "response_text": "Revenue rose.", "sentences": [], "stats": {"n_rollbacks": 0}}
        finally:
            with self._guard:
                self._in_flight -= 1


class TestServerConcurrency(unittest.TestCase):
    def test_concurrent_sse_requests_are_serialized_by_mutex(self) -> None:
        chunks = [
            {
                "chunk_id": "c0",
                "company": "NVIDIA",
                "doc_name": "NVIDIA_2024_10K",
                "filing_label": "FY2024 10K",
                "page_num": 40,
                "body": "Data Center revenue was $47.5 billion.",
                "text": "[NVIDIA | FY2024 10K | Page 40]\nData Center revenue was $47.5 billion.",
            }
        ]
        ret = FinancialHybridRetriever(chunks)
        eng = _RaceDetectingFakeEngine()
        svc = FinGuardService(ret, engine=eng, model_name="fake-gpu")
        server = create_server(svc, host="127.0.0.1", port=0)
        port = server.server_address[1]
        t_srv = threading.Thread(target=server.serve_forever, daemon=True)
        t_srv.start()

        errors: list[Exception] = []
        done_counts: list[int] = []
        lock = threading.Lock()

        def worker(i: int) -> None:
            try:
                body = json.dumps({"question": f"NVIDIA revenue {i}?", "mode": "mitigate"}).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/stream",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    raw = resp.read().decode("utf-8")
                self.assertIn("event: retrieval", raw)
                self.assertIn("event: done", raw)
                with lock:
                    done_counts.append(1)
            except Exception as exc:
                with lock:
                    errors.append(exc)

        try:
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for th in threads:
                th.start()
            for th in threads:
                th.join(timeout=10)
            self.assertEqual(errors, [])
            self.assertEqual(len(done_counts), 4)
            self.assertFalse(eng._overlap_detected, "Concurrent GPU calls overlapped without mutex serialization")
        finally:
            server.shutdown()
            server.server_close()

    def test_playground_demo_routes_and_threshold_override(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        chunks = [
            {
                "chunk_id": "c0",
                "company": "NVIDIA",
                "doc_name": "NVIDIA_2024_10K",
                "filing_label": "FY2024 10K",
                "page_num": 40,
                "body": "Data Center revenue was $47.5 billion.",
                "text": "[NVIDIA | FY2024 10K | Page 40]\nData Center revenue was $47.5 billion.",
            }
        ]
        ret = FinancialHybridRetriever(chunks, enable_neural=False)
        eng = _RaceDetectingFakeEngine()
        svc = FinGuardService(
            ret,
            engine=eng,
            static_dir=repo / "docs",
            playground_path=repo / "finguard/static/playground.html",
            model_name="fake-gpu",
        )
        server = create_server(svc, host="127.0.0.1", port=0)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as r:
                self.assertIn("Local Live RAG Playground", r.read().decode("utf-8"))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/demo", timeout=5) as r:
                self.assertIn("Real-Time Hallucination Detection", r.read().decode("utf-8"))
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
                self.assertEqual(health.get("companies"), ["NVIDIA"])
            opt_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/health", method="OPTIONS")
            with urllib.request.urlopen(opt_req, timeout=5) as r:
                self.assertEqual(r.headers.get("Access-Control-Allow-Private-Network"), "true")
            body = json.dumps({"question": "NVIDIA revenue?", "top_k": "adaptive", "threshold": 0.42}).encode("utf-8")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/stream",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                raw = r.read().decode("utf-8")
            self.assertIn("event: done", raw)
            self.assertEqual(eng.seen_thresholds[-1], 0.42)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
