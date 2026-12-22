"""Thread-safe HTTP + SSE streaming server for FinGuard using only the Python standard library.

Why a GPU mutex?
ProbeTok's layer-truncation and fused Qwen3.5 GDN hooks temporarily mutate runtime flags on the
shared frozen model instance during forward calls. Serializing GPU inference calls with a single
mutex lock prevents race conditions under concurrent web requests without altering upstream code.
"""
from __future__ import annotations

import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .retriever import FinancialHybridRetriever, format_rag_prompt


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def _sse_frame(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


class FinGuardService:
    """Thread-safe facade coordinating CPU hybrid retrieval and mutex-guarded GPU inference."""

    def __init__(
        self,
        retriever: FinancialHybridRetriever,
        engine: Any | None = None,
        *,
        static_dir: Path | None = None,
        model_name: str = "offline-replay-only",
        calibration_info: dict[str, Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self.engine = engine
        self.static_dir = Path(static_dir).resolve() if static_dir is not None else None
        self.model_name = model_name
        self.calibration_info = calibration_info or {}
        self._gpu_lock = threading.Lock()
        self._active_lock_count = 0
        self._count_guard = threading.Lock()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "gpu_engine_loaded": self.engine is not None,
            "model_name": self.model_name,
            "n_corpus_chunks": len(self.retriever.chunks),
            "calibration": self.calibration_info,
        }

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        docs = self.retriever.retrieve(question, top_k=top_k, mode="hybrid")
        return [d.to_dict() for d in docs]

    def stream_events(
        self,
        question: str,
        *,
        mode: str = "mitigate",
        top_k: int = 3,
        max_new_tokens: int = 240,
        profile: str | None = None,
    ):
        docs = self.retriever.retrieve(question, top_k=top_k, mode="hybrid")
        yield ("retrieval", {"question": question, "documents": [d.to_dict() for d in docs]})
        if self.engine is None:
            yield ("error", {"message": "GPU engine is not loaded in this server instance"})
            return
        prompt = format_rag_prompt(question, docs)
        thr = None
        if profile and hasattr(self.engine, "calibrator"):
            thr = float(self.engine.calibrator.result.thresholds.get(profile, self.engine.calibrator.threshold))
        with self._gpu_lock:
            with self._count_guard:
                self._active_lock_count += 1
            try:
                for ev in self.engine.stream_answer(
                    prompt,
                    mode=mode,
                    max_new_tokens=max_new_tokens,
                    threshold=thr,
                    emit_tokens=True,
                ):
                    yield (str(ev["type"]), ev)
            finally:
                with self._count_guard:
                    self._active_lock_count -= 1

    def verify_external(self, question: str, response: str, *, top_k: int = 3) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError("GPU engine is not loaded in this server instance")
        docs = self.retriever.retrieve(question, top_k=top_k, mode="hybrid")
        prompt = format_rag_prompt(question, docs)
        with self._gpu_lock:
            res = self.engine.verify_external_response(prompt, response)
        return {"question": question, "documents": [d.to_dict() for d in docs], **res}


def create_server(
    service: FinGuardService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured `ThreadingHTTPServer` bound to `(host, port)`."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy default stdout logs during tests/serving
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code: int, payload: Any) -> None:
            body = _json_bytes(payload)
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors()
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/health":
                self._send_json(200, service.health())
                return
            if service.static_dir is None:
                self._send_json(404, {"error": "Not found"})
                return
            rel = "index.html" if parsed.path in ("/", "") else parsed.path.lstrip("/")
            candidate = (service.static_dir / rel).resolve()
            try:
                candidate.relative_to(service.static_dir)
            except ValueError:
                self._send_json(403, {"error": "Forbidden"})
                return
            if not candidate.is_file():
                self._send_json(404, {"error": "Not found"})
                return
            data = candidate.read_bytes()
            ctype = mimetypes.guess_type(str(candidate))[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8" if ctype.startswith("text/") else ctype)
            self.send_header("Content-Length", str(len(data)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                payload = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if parsed.path == "/api/retrieve":
                question = str(payload.get("question") or "").strip()
                if not question:
                    self._send_json(400, {"error": "Missing 'question'"})
                    return
                top_k = max(1, min(int(payload.get("top_k") or 3), 10))
                self._send_json(200, {"question": question, "documents": service.retrieve(question, top_k=top_k)})
                return

            if parsed.path == "/api/verify":
                question = str(payload.get("question") or "").strip()
                response = str(payload.get("response") or "").strip()
                if not question or not response:
                    self._send_json(400, {"error": "Missing 'question' or 'response'"})
                    return
                try:
                    out = service.verify_external(question, response, top_k=max(1, min(int(payload.get("top_k") or 3), 8)))
                    self._send_json(200, out)
                except Exception as exc:
                    self._send_json(503, {"error": str(exc)})
                return

            if parsed.path == "/api/stream":
                question = str(payload.get("question") or "").strip()
                if not question:
                    self._send_json(400, {"error": "Missing 'question'"})
                    return
                mode = str(payload.get("mode") or "mitigate")
                if mode not in ("detect_only", "mitigate", "plain"):
                    self._send_json(400, {"error": f"Invalid mode {mode!r}"})
                    return
                top_k = max(1, min(int(payload.get("top_k") or 3), 8))
                max_new_tokens = max(16, min(int(payload.get("max_new_tokens") or 240), 512))
                profile = payload.get("profile")

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self._send_cors()
                self.end_headers()
                try:
                    for ev_name, ev_data in service.stream_events(
                        question,
                        mode=mode,
                        top_k=top_k,
                        max_new_tokens=max_new_tokens,
                        profile=str(profile) if profile else None,
                    ):
                        self.wfile.write(_sse_frame(ev_name, ev_data))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    try:
                        self.wfile.write(_sse_frame("error", {"message": str(exc)}))
                        self.wfile.flush()
                    except OSError:
                        pass
                return

            self._send_json(404, {"error": f"Unknown endpoint {parsed.path!r}"})

    return ThreadingHTTPServer((host, int(port)), Handler)
