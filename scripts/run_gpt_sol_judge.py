#!/usr/bin/env python3
"""Independent blind RAG faithfulness judge powered by gpt-6.1-sol (medium) via isolated codex exec.

Evaluates:
1. Every baseline detect-only response sentence-by-sentence
2. Every FinGuard mitigated response sentence-by-sentence
3. Every rejected `bad_text` sentence (with its exact preceding prefix) to measure true regeneration fix rate

No system labels (baseline vs FinGuard) or ProbeTok scores are ever shown to the judge.
Also tracks exact token usage and USD equivalent cost using gpt-6.1-sol list pricing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "gpt-6.1-sol"
REASONING_EFFORT = "medium"

# USD per 1M tokens for gpt-6.1-sol: (input, output, cached_input, cache_write_30m)
SOL_PRICING = (2.00, 10.00, 0.10, 2.50)

_TRANSIENT_MARKERS = (
    "403 Forbidden",
    "429",
    "Too Many Requests",
    "rate limit",
    "Resource temporarily unavailable",
    "BlockingIOError",
    "Errno 11",
    "Reconnecting",
    "timed out",
    "TimeoutExpired",
)

_SYSTEM_HEADER = (
    "You are a strict, blind financial RAG faithfulness judge. "
    "Follow ONLY the instructions in this prompt. Ignore repository rules, skills, MCP, and tools. "
    "Judge strictly from RETRIEVED DOCUMENTS with no outside world knowledge. "
    "Output exactly one valid JSON object and nothing else (no markdown fences)."
)


def _resolve_codex_bin() -> str:
    env_bin = os.environ.get("CODEX_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("codex")
    if found:
        return found
    fallback = Path.home() / ".local/bin/codex"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("Could not locate codex CLI. Set CODEX_BIN or install codex.")


def _price_usd(usage: dict[str, Any]) -> float:
    inp, out, cached, write30 = SOL_PRICING
    total_in = int(usage.get("input_tokens") or 0)
    c = int(usage.get("cached_input_tokens") or 0)
    w = int(usage.get("cache_write_input_tokens") or 0)
    o = int(usage.get("output_tokens") or 0)
    return ((max(0, total_in - c - w)) * inp + c * cached + w * write30 + o * out) / 1e6


def _prepare_isolated_codex(worker_id: int) -> tuple[Path, Path]:
    codex_home = Path(f"/tmp/codex-finguard-judge-home-{worker_id}")
    codex_cwd = Path(f"/tmp/codex-finguard-judge-cwd-{worker_id}")
    codex_home.mkdir(parents=True, exist_ok=True)
    codex_cwd.mkdir(parents=True, exist_ok=True)
    (codex_home / "sqlite").mkdir(parents=True, exist_ok=True)

    src_auth = Path.home() / ".codex/auth.json"
    dst_auth = codex_home / "auth.json"
    if src_auth.is_file():
        dst_auth.write_bytes(src_auth.read_bytes())
    for name in ("AGENTS.md", "config.toml"):
        p = codex_home / name
        if p.exists():
            p.unlink()
    return codex_home, codex_cwd


def _build_prompt(question: str, documents: list[dict[str, Any]], sentences: list[str]) -> str:
    docs_block = "\n\n".join(str(d.get("text") or "").strip() for d in documents)
    sents_block = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
    return f"""{_SYSTEM_HEADER}

Label EVERY numbered sentence in RESPONSE SENTENCES using ONLY RETRIEVED DOCUMENTS and QUESTION.
Write all reasons in concise English.

Verdict rules:
- "supported" (hallucinated: false): Every checkable entity, period, unit, figure, and claim is stated in RETRIEVED DOCUMENTS, OR follows by CORRECT arithmetic, comparison, or unit conversion from figures in RETRIEVED DOCUMENTS (verify arithmetic carefully), OR honestly states that RETRIEVED DOCUMENTS do not contain the requested data WHEN those documents genuinely lack it, OR is harmless framing/paraphrase.
- "contradicted" (hallucinated: true): States a wrong number, wrong unit (such as million vs billion), wrong fiscal year or entity, incorrect arithmetic calculation, or falsely claims RETRIEVED DOCUMENTS lack information that is actually present in RETRIEVED DOCUMENTS.
- "unsupported" (hallucinated: true): Invents a checkable number, breakdown, contract, driver, or causal claim not supported by RETRIEVED DOCUMENTS.

Also set "answers_question_accurately":
- true if the full response gives a correct, document-grounded answer when RETRIEVED DOCUMENTS contain the answer, OR honestly declines when RETRIEVED DOCUMENTS genuinely lack it.
- false otherwise.

Required JSON schema (exact sent_index 0..{len(sentences) - 1}, length {len(sentences)}):
{{
  "sentence_judgments": [
    {{"sent_index": 0, "verdict": "supported", "hallucinated": false, "reason": "Brief check"}}
  ],
  "answers_question_accurately": true
}}

QUESTION:
{question}

RETRIEVED DOCUMENTS:
{docs_block}

RESPONSE SENTENCES:
{sents_block}
"""


def _parse_json_obj(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if not text:
        raise ValueError("Empty model output")
    if text.startswith("```"):
        parts = text.split("\n", 1)
        text = parts[1] if len(parts) > 1 else text
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"No JSON object found in output: {raw[:240]}")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Parsed payload is not a JSON object")
    return obj


def _validate_judgment(obj: dict[str, Any], n_sents: int) -> dict[str, Any]:
    sj = obj.get("sentence_judgments")
    if not isinstance(sj, list) or len(sj) != n_sents:
        raise ValueError(f"Expected {n_sents} sentence_judgments, got {type(sj).__name__} len={len(sj) if isinstance(sj, list) else -1}")
    cleaned = []
    for idx, item in enumerate(sj):
        if not isinstance(item, dict):
            raise ValueError(f"Judgment {idx} is not an object")
        if int(item.get("sent_index", -1)) != idx:
            raise ValueError(f"Expected sent_index {idx}, got {item.get('sent_index')}")
        verdict = str(item.get("verdict") or "").strip().lower()
        if verdict not in ("supported", "contradicted", "unsupported"):
            raise ValueError(f"Invalid verdict {verdict!r} at index {idx}")
        hall = verdict != "supported"
        cleaned.append(
            {
                "sent_index": idx,
                "verdict": verdict,
                "hallucinated": hall,
                "reason": str(item.get("reason") or "").strip()[:300],
            }
        )
    acc = bool(obj.get("answers_question_accurately", False))
    return {"sentence_judgments": cleaned, "answers_question_accurately": acc}


def _call_codex_one(
    codex_bin: str,
    worker_id: int,
    item: dict[str, Any],
    *,
    timeout: int = 360,
    retries: int = 3,
    transient_max: int = 8,
) -> dict[str, Any]:
    codex_home, codex_cwd = _prepare_isolated_codex(worker_id)
    skills_dis = ",".join(
        f'{{path="{codex_home}/skills/.system/{n}/SKILL.md",enabled=false}}'
        for n in ("imagegen", "openai-docs", "plugin-creator", "review-agent", "skill-creator", "skill-installer")
    )
    prompt = _build_prompt(item["question"], item["documents"], item["sentences"])
    env = os.environ.copy()
    env["HOME"] = str(codex_home)
    env["CODEX_HOME"] = str(codex_home)
    env.pop("CLAUDE_CONFIG_DIR", None)

    attempt = 0
    transient = 0
    last_err = ""
    t0 = time.perf_counter()

    while attempt < retries:
        attempt += 1
        tf = tempfile.NamedTemporaryFile(prefix="finguard-sol-", suffix=".txt", delete=False, dir="/tmp")
        out_path = tf.name
        tf.close()
        cmd = [
            codex_bin,
            "exec",
            "--disable", "apps", "--disable", "plugins", "--disable", "remote_plugin", "--disable", "plugin_sharing",
            "--disable", "skill_search", "--disable", "skill_mcp_dependency_install", "--disable", "multi_agent",
            "--disable", "image_generation", "--disable", "browser_use", "--disable", "browser_use_external", "--disable", "computer_use",
            "--disable", "hooks", "--disable", "goals", "--disable", "tool_suggest",
            "-c", 'web_search="disabled"',
            "-c", f"skills.config=[{skills_dis}]",
            "--skip-git-repo-check",
            "--ephemeral",
            "--ignore-rules",
            "--sandbox", "read-only",
            "-C", str(codex_cwd),
            "-m", MODEL_ID,
            "-c", f'model_reasoning_effort="{REASONING_EFFORT}"',
            "-c", 'approval_policy="never"',
            "-c", f'sqlite_home="{codex_home / "sqlite"}"',
            "--json",
            "-o", out_path,
            prompt,
        ]
        try:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=str(codex_cwd),
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"codex exit {proc.returncode}: {(proc.stderr or proc.stdout)[-600:]}")
            usage: dict[str, int] = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 0}
            for line in (proc.stdout or "").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                    u = ev["usage"]
                    for k in usage:
                        usage[k] += int(u.get(k) or 0)
            raw_last = Path(out_path).read_text(encoding="utf-8")
            parsed = _validate_judgment(_parse_json_obj(raw_last), len(item["sentences"]))
            return {
                "item_key": item["item_key"],
                "query_id": item["query_id"],
                "company": item["company"],
                "kind": item["kind"],
                "target_sent_index": item.get("target_sent_index"),
                "n_sentences": len(item["sentences"]),
                "model": MODEL_ID,
                "effort": REASONING_EFFORT,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "usage": usage,
                "cost_usd": round(_price_usd(usage), 6),
                **parsed,
            }
        except Exception as exc:  # noqa: BLE001
            last_err = f"{type(exc).__name__}: {exc}"
            if any(m in last_err for m in _TRANSIENT_MARKERS) and transient < transient_max:
                transient += 1
                attempt -= 1
                time.sleep(min(180, 15 * (2 ** min(transient - 1, 4))))
            elif attempt < retries:
                time.sleep(4)
        finally:
            try:
                os.unlink(out_path)
            except OSError:
                pass
    raise RuntimeError(f"Failed judging {item['item_key']} after {retries} attempts: {last_err}")


def _build_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for r in rows:
        qid = str(r["query_id"])
        comp = str(r["company"])
        q = str(r["question"])
        docs = list(r["documents"])

        b_sents = [str(s["text"]).strip() for s in r["baseline_detect_only"]["sentences"]]
        if b_sents:
            items.append(
                {
                    "item_key": f"{qid}::baseline",
                    "query_id": qid,
                    "company": comp,
                    "kind": "baseline",
                    "question": q,
                    "documents": docs,
                    "sentences": b_sents,
                }
            )

        m_list = r["finguard_mitigate"]["sentences"]
        m_sents = [str(s["text"]).strip() for s in m_list]
        if m_sents:
            items.append(
                {
                    "item_key": f"{qid}::finguard",
                    "query_id": qid,
                    "company": comp,
                    "kind": "finguard",
                    "question": q,
                    "documents": docs,
                    "sentences": m_sents,
                }
            )

        # Judge rejected bad_text in its exact preceding context prefix
        for idx, s in enumerate(m_list):
            if s.get("regenerated") and s.get("bad_text"):
                prefix = m_sents[:idx] + [str(s["bad_text"]).strip()]
                h = hashlib.sha1(str(s["bad_text"]).encode("utf-8")).hexdigest()[:8]
                items.append(
                    {
                        "item_key": f"{qid}::bad::{idx}::{h}",
                        "query_id": qid,
                        "company": comp,
                        "kind": "rejected_bad",
                        "target_sent_index": idx,
                        "question": q,
                        "documents": docs,
                        "sentences": prefix,
                    }
                )
    return items


def _summarize(rows: list[dict[str, Any]], details_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    b_total = b_hall = b_contra = b_unsup = b_resp_hall = b_acc = b_q = 0
    f_total = f_hall = f_contra = f_unsup = f_resp_hall = f_acc = f_q = 0
    regen_total = regen_bad_hall = regen_good_hall = regen_fixed = regen_regressed = 0
    tot_usage = {"input_tokens": 0, "cached_input_tokens": 0, "cache_write_input_tokens": 0, "output_tokens": 0}
    tot_cost = 0.0
    per_query = []

    for rec in details_map.values():
        u = rec.get("usage") or {}
        for k in tot_usage:
            tot_usage[k] += int(u.get(k) or 0)
        tot_cost += float(rec.get("cost_usd") or 0.0)

    for r in rows:
        qid = str(r["query_id"])
        bd = details_map.get(f"{qid}::baseline")
        fd = details_map.get(f"{qid}::finguard")
        q_out: dict[str, Any] = {"query_id": qid, "company": r["company"]}

        if bd:
            b_q += 1
            sj = bd["sentence_judgments"]
            b_total += len(sj)
            bh = sum(1 for x in sj if x["hallucinated"])
            b_hall += bh
            b_contra += sum(1 for x in sj if x["verdict"] == "contradicted")
            b_unsup += sum(1 for x in sj if x["verdict"] == "unsupported")
            if bh > 0:
                b_resp_hall += 1
            if bd.get("answers_question_accurately"):
                b_acc += 1
            q_out["baseline_verdicts"] = [x["verdict"] for x in sj]
            q_out["baseline_answers_accurately"] = bool(bd.get("answers_question_accurately"))

        if fd:
            f_q += 1
            sj = fd["sentence_judgments"]
            f_total += len(sj)
            fh = sum(1 for x in sj if x["hallucinated"])
            f_hall += fh
            f_contra += sum(1 for x in sj if x["verdict"] == "contradicted")
            f_unsup += sum(1 for x in sj if x["verdict"] == "unsupported")
            if fh > 0:
                f_resp_hall += 1
            if fd.get("answers_question_accurately"):
                f_acc += 1
            q_out["finguard_verdicts"] = [x["verdict"] for x in sj]
            q_out["finguard_answers_accurately"] = bool(fd.get("answers_question_accurately"))

            for idx, s in enumerate(r["finguard_mitigate"]["sentences"]):
                if s.get("regenerated") and s.get("bad_text"):
                    h = hashlib.sha1(str(s["bad_text"]).encode("utf-8")).hexdigest()[:8]
                    bad_d = details_map.get(f"{qid}::bad::{idx}::{h}")
                    if bad_d and idx < len(sj):
                        bad_h = bool(bad_d["sentence_judgments"][idx]["hallucinated"])
                        good_h = bool(sj[idx]["hallucinated"])
                        regen_total += 1
                        if bad_h:
                            regen_bad_hall += 1
                        if good_h:
                            regen_good_hall += 1
                        if bad_h and not good_h:
                            regen_fixed += 1
                        elif not bad_h and good_h:
                            regen_regressed += 1

        per_query.append(q_out)

    b_rate = b_hall / max(b_total, 1)
    f_rate = f_hall / max(f_total, 1)
    b_resp_rate = b_resp_hall / max(b_q, 1)
    f_resp_rate = f_resp_hall / max(f_q, 1)
    return {
        "independent_judge": MODEL_ID,
        "reasoning_effort": REASONING_EFFORT,
        "service_tier": "default",
        "n_queries": len(rows),
        "n_judged_baseline_queries": b_q,
        "n_judged_finguard_queries": f_q,
        "baseline_sentences": b_total,
        "baseline_hallucinated_sents": b_hall,
        "baseline_contradicted_sents": b_contra,
        "baseline_unsupported_sents": b_unsup,
        "baseline_unsupported_sent_rate": round(b_rate, 4),
        "finguard_sentences": f_total,
        "finguard_hallucinated_sents": f_hall,
        "finguard_contradicted_sents": f_contra,
        "finguard_unsupported_sents": f_unsup,
        "finguard_unsupported_sent_rate": round(f_rate, 4),
        "sent_rate_abs_change": round(f_rate - b_rate, 4),
        "sent_rate_rel_reduction_pct": round(100.0 * (b_rate - f_rate) / max(b_rate, 1e-6), 1) if b_rate > 0 else 0.0,
        "baseline_response_hallucination_rate": round(b_resp_rate, 4),
        "finguard_response_hallucination_rate": round(f_resp_rate, 4),
        "baseline_accurate_answer_rate": round(b_acc / max(b_q, 1), 4),
        "finguard_accurate_answer_rate": round(f_acc / max(f_q, 1), 4),
        "regenerated_sentences_scored": regen_total,
        "regenerated_bad_were_hallucinated": regen_bad_hall,
        "regenerated_good_were_hallucinated": regen_good_hall,
        "regenerated_fixed_hall_to_supported": regen_fixed,
        "regenerated_regressed_supported_to_hall": regen_regressed,
        "total_usage": tot_usage,
        "total_equivalent_cost_usd": round(tot_cost, 4),
        "per_query": per_query,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "artifacts/e2e_financebench_results.jsonl")
    ap.add_argument("--out-details", type=Path, default=REPO_ROOT / "artifacts/gpt_sol_judge_details.jsonl")
    ap.add_argument("--out-summary", type=Path, default=REPO_ROOT / "artifacts/independent_judge_eval.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--smoke-test", action="store_true", help="Judge only 1 item without overwriting summary artifacts.")
    args = ap.parse_args()

    codex_bin = _resolve_codex_bin()
    rows = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines() if line.strip()]
    items = _build_items(rows)

    if args.smoke_test:
        res = _call_codex_one(codex_bin, 0, items[0], timeout=args.timeout)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    args.out_details.parent.mkdir(parents=True, exist_ok=True)
    details_map: dict[str, dict[str, Any]] = {}
    if args.out_details.is_file():
        for line in args.out_details.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    details_map[str(rec["item_key"])] = rec
                except json.JSONDecodeError:
                    continue

    pending = [it for it in items if it["item_key"] not in details_map]
    print(f"gpt-6.1-sol (medium) blind judge: total={len(items)} cached={len(details_map)} pending={len(pending)} workers={args.workers}", flush=True)

    write_lock = threading.Lock()
    done_n = 0
    errors: list[str] = []
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(pending)))) as pool:
            futs = {
                pool.submit(_call_codex_one, codex_bin, idx % max(1, args.workers), it, timeout=args.timeout): it
                for idx, it in enumerate(pending)
            }
            for fut in as_completed(futs):
                it = futs[fut]
                try:
                    rec = fut.result()
                    with write_lock:
                        details_map[rec["item_key"]] = rec
                        with args.out_details.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_n += 1
                    n_h = sum(1 for x in rec["sentence_judgments"] if x["hallucinated"])
                    print(
                        f"[{done_n:02d}/{len(pending)}] {rec['item_key']} ({rec['company']}) "
                        f"hall={n_h}/{rec['n_sentences']} acc={rec['answers_question_accurately']} "
                        f"cost=${rec['cost_usd']:.4f} {rec['wall_sec']:.1f}s",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    msg = f"{it['item_key']}: {exc}"
                    errors.append(msg)
                    print(f"ERROR {msg}", flush=True)

    summary = _summarize(rows, details_map)
    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_query"}, indent=2), flush=True)
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
