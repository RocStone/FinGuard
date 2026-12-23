#!/usr/bin/env python3
"""Automated documentation and HTML rule audit for FinGuard.

Checks:
1. No English (;) or Chinese (；) semicolons in Markdown prose outside fenced code blocks.
2. No occurrence of forbidden word 'manuscript' in Markdown files.
3. Inline backticks in Markdown prose only wrap short code expressions, paths with extensions,
   commands, CLI flags, or config key=value snippets (not bare acronyms, model names, datasets,
   metrics, or numbers).
4. All relative Markdown links resolve to existing files in the repository.
5. No Chinese semicolons or 'manuscript' in visible text of docs/index.html.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Heuristic allow-list patterns for legitimate inline code tokens
_CODE_TOKEN_RE = re.compile(
    r"("
    r"[/\\_=\-\(\)\[\]{}<>:\.\$,]"  # punctuation/path/call/flag/key=val
    r"|^(pip|git|python|pytest|finguard|curl|cd|export|bash|true|false|null|none|GET|POST)(\s+.*)?$"
    r")"
)

# Forbidden backticked terms: model names, methods, datasets, metrics, hardware, bare numbers, abbreviations
_FORBIDDEN_BACKTICK_RE = re.compile(
    r"^(probetok(?:-[a-z0-9]+)?|finguard|qwen.*|gemma.*|ministral.*|granite.*|lettuce.*|modernbert.*|minicheck.*|"
    r"baai/.*|bge-.*|meta-llama/.*|mistralai/.*|google/.*|ibm-granite/.*|gpt-.*|"
    r"financebench|ragtruth|halubench|auroc|auprc|fpr|tpr|f1|recall@\d+|bm25|tf-idf|rrf|"
    r"gated-deltanet|gdn|kv|sse|http|json|rag|llm|a100|l40|h200|rtx.*|10-k|fy\d+|best-of-\d+|"
    r"[+-]?\d+(\.\d+)?%?|p\d+)$",
    flags=re.IGNORECASE,
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def _strip_fenced_code(md: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(md.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((idx, line))
    return out


def audit_markdown(path: Path) -> list[str]:
    issues: list[str] = []
    raw = path.read_text(encoding="utf-8")
    prose_lines = _strip_fenced_code(raw)

    for ln, line in prose_lines:
        # Strip inline code and URLs before checking prose semicolons
        no_code = re.sub(r"`[^`]*`", "", line)
        no_urls = re.sub(r"https?://\S+", "", no_code)
        if "；" in no_urls or ";" in no_urls:
            issues.append(f"{path.name}:{ln}: forbidden semicolon in prose")
        if re.search(r"\bmanuscript\b", line, flags=re.IGNORECASE):
            issues.append(f"{path.name}:{ln}: forbidden word 'manuscript'")

        for m in re.finditer(r"`([^`]+)`", line):
            tok = m.group(1).strip()
            if _FORBIDDEN_BACKTICK_RE.match(tok):
                issues.append(f"{path.name}:{ln}: forbidden inline backtick `{tok}`")
            elif not _CODE_TOKEN_RE.search(tok):
                issues.append(f"{path.name}:{ln}: suspicious inline backtick `{tok}`")

        for m in re.finditer(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)", line):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "file://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                issues.append(f"{path.name}:{ln}: broken relative link -> {target}")

    return issues


def audit_html(path: Path) -> list[str]:
    issues: list[str] = []
    raw = path.read_text(encoding="utf-8")
    # Strip <style> and <script> blocks and HTML comments
    clean = re.sub(r"<style[\s\S]*?</style>", "", raw, flags=re.IGNORECASE)
    clean = re.sub(r"<script[\s\S]*?</script>", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"<!--[\s\S]*?-->", "", clean)
    text = re.sub(r"<[^>]+>", " ", clean)
    # Ignore HTML entities like &amp;
    text = re.sub(r"&[a-zA-Z0-9#]+;", "", text)
    if "；" in text or ";" in text:
        issues.append(f"{path.name}: forbidden semicolon in visible HTML text")
    if re.search(r"\bmanuscript\b", text, flags=re.IGNORECASE):
        issues.append(f"{path.name}: forbidden word 'manuscript' in visible HTML text")
    if _CJK_RE.search(raw):
        issues.append(f"{path.name}: unexpected CJK characters in English-only HTML")
    return issues


def main() -> int:
    issues: list[str] = []
    md_files = sorted(REPO_ROOT.glob("*.md")) + sorted((REPO_ROOT / "docs").glob("*.md"))
    for p in md_files:
        issues.extend(audit_markdown(p))
    index_html = REPO_ROOT / "docs/index.html"
    if index_html.is_file():
        issues.extend(audit_html(index_html))
    playground_html = REPO_ROOT / "finguard/static/playground.html"
    if playground_html.is_file():
        issues.extend(audit_html(playground_html))

    if issues:
        print("AUDIT FAILED:")
        for item in issues:
            print(" -", item)
        return 1
    n_html = int(index_html.is_file()) + int(playground_html.is_file())
    print(f"AUDIT PASSED: {len(md_files)} markdown file(s) and {n_html} HTML file(s) checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
