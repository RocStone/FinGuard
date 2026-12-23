"""Thread-safe HTTP + SSE streaming server for FinGuard using only the Python standard library.

Routes:
- GET /              Local live free-question playground (when playground_path is configured) or static index.html
- GET /playground    Local live free-question playground
- GET /demo          Static guided demo (docs/index.html)
- GET /api/health    Server status, GPU model, neural RAG flag, and calibrated threshold presets
- POST /api/retrieve Retrieve adaptive (3 to 10) or fixed Top-K filing excerpts
- POST /api/stream   SSE live generation, real-time sentence scoring, rollback, and regeneration
- POST /api/verify   Verify an external or closed-source LLM answer sentence by sentence
"""
from __future__ import annotations

import json
import mimetypes
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .retriever import FinancialHybridRetriever, format_rag_prompt


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def _sse_frame(event_name: str, data: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def _parse_top_k(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip().lower() in ("", "none", "adaptive", "auto"):
        return None
    val = int(raw)
    if val <= 0:
        return None
    return max(1, min(val, 12))


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip() == "":
        return None
    return float(raw)


class FinGuardService:
    """Thread-safe facade coordinating CPU neural hybrid retrieval and mutex-guarded GPU inference."""

    def __init__(
        self,
        retriever: FinancialHybridRetriever,
        engine: Any | None = None,
        *,
        static_dir: Path | None = None,
        playground_path: Path | None = None,
        model_name: str = "retrieval-only",
        calibration_info: dict[str, Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self.engine = engine
        self.static_dir = Path(static_dir).resolve() if static_dir is not None else None
        self.playground_path = Path(playground_path).resolve() if playground_path is not None else None
        self.model_name = model_name
        self.calibration_info = calibration_info or {}
        self._gpu_lock = threading.Lock()
        self._active_lock_count = 0
        self._count_guard = threading.Lock()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "gpu_engine_loaded": self.engine is not None,
            "neural_retrieval_enabled": bool(getattr(self.retriever, "neural_enabled", False)),
            "model_name": self.model_name,
            "n_corpus_chunks": len(self.retriever.chunks),
            "companies": sorted(
                {
                    str(c.get("company", "") if isinstance(c, dict) else getattr(c, "company", "")).strip()
                    for c in self.retriever.chunks
                    if str(c.get("company", "") if isinstance(c, dict) else getattr(c, "company", "")).strip()
                }
            ),
            "calibration": self.calibration_info,
        }

    def retrieve(self, question: str, top_k: int | None = None) -> list[dict[str, Any]]:
        docs = self.retriever.retrieve(question, top_k=top_k, mode="hybrid")
        return [d.to_dict() for d in docs]

    def _resolve_threshold(self, profile: str | None = None, threshold: float | None = None) -> float | None:
        if threshold is not None:
            return float(threshold)
        if profile and self.engine is not None and hasattr(self.engine, "calibrator"):
            return float(self.engine.calibrator.result.thresholds.get(profile, self.engine.calibrator.threshold))
        return None

    def stream_events(
        self,
        question: str,
        *,
        mode: str = "mitigate",
        top_k: int | None = None,
        max_new_tokens: int = 240,
        profile: str | None = None,
        threshold: float | None = None,
    ):
        docs = self.retriever.retrieve(question, top_k=top_k, mode="hybrid")
        yield ("retrieval", {"question": question, "documents": [d.to_dict() for d in docs]})
        if self.engine is None:
            yield ("error", {"message": "GPU engine is not loaded in this server instance"})
            return
        prompt = format_rag_prompt(question, docs)
        thr = self._resolve_threshold(profile=profile, threshold=threshold)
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

    def verify_external(
        self,
        question: str,
        response: str,
        *,
        top_k: int | None = None,
        profile: str | None = None,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        if self.engine is None:
            raise RuntimeError("GPU engine is not loaded in this server instance")
        docs = self.retriever.retrieve(question, top_k=top_k, mode="hybrid")
        prompt = format_rag_prompt(question, docs)
        thr = self._resolve_threshold(profile=profile, threshold=threshold)
        with self._gpu_lock:
            res = self.engine.verify_external_response(prompt, response, threshold=thr)
        return {"question": question, "documents": [d.to_dict() for d in docs], **res}


def create_server(
    service: FinGuardService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to (host, port)."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Private-Network", "true")

        def _send_bytes(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, code: int, payload: Any) -> None:
            self._send_bytes(code, _json_bytes(payload), "application/json; charset=utf-8")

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
            if parsed.path in ("/", "", "/playground") and service.playground_path is not None and service.playground_path.is_file():
                self._send_bytes(200, service.playground_path.read_bytes(), "text/html; charset=utf-8")
                return
            if service.static_dir is None:
                self._send_json(404, {"error": "Not found"})
                return
            if parsed.path in ("/demo", "/demo/"):
                rel = "index.html"
            else:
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
            if ctype.startswith("text/"):
                ctype = f"{ctype}; charset=utf-8"
            self._send_bytes(200, data, ctype)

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
                try:
                    top_k = _parse_top_k(payload.get("top_k"))
                except Exception:
                    self._send_json(400, {"error": "Invalid 'top_k'"})
                    return
                self._send_json(200, {"question": question, "documents": service.retrieve(question, top_k=top_k)})
                return

            if parsed.path == "/api/verify":
                question = str(payload.get("question") or "").strip()
                response = str(payload.get("response") or "").strip()
                if not question or not response:
                    self._send_json(400, {"error": "Missing 'question' or 'response'"})
                    return
                try:
                    top_k = _parse_top_k(payload.get("top_k"))
                    threshold = _parse_optional_float(payload.get("threshold"))
                    profile = payload.get("profile")
                    out = service.verify_external(
                        question,
                        response,
                        top_k=top_k,
                        profile=str(profile) if profile else None,
                        threshold=threshold,
                    )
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
                try:
                    top_k = _parse_top_k(payload.get("top_k"))
                    threshold = _parse_optional_float(payload.get("threshold"))
                except Exception:
                    self._send_json(400, {"error": "Invalid 'top_k' or 'threshold'"})
                    return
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
                        threshold=threshold,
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
