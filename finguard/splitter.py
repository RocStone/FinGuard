"""Financial prose sentence splitter and single-decode incremental online tracker.

Extends standard English splitting rules for SEC 10-K filings:
- Financial abbreviations (FY24, Q1-Q4, YoY, bps, Corp., Inc., Ltd., No., Item 7.)
- Currency decimals ($47.5 billion, $0.25)
- Inline citation markers immediately following sentence punctuation (.[Doc A], .[1])
- Cached single-decode online boundary tracking avoiding repeated full-prefix decoding
"""
from __future__ import annotations

import re
from typing import Any

FINANCE_ABBREV: set[str] = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "inc", "ltd",
    "co", "corp", "plc", "llc", "vs", "etc", "fig", "al", "eg", "ie", "no", "vol", "pp",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    "u.s", "u.k", "e.g", "i.e", "a.m", "p.m",
    "lt", "gen", "col", "sgt", "maj", "capt", "rev", "hon", "atty", "assn", "dept", "univ",
    "mt", "ft", "approx", "viz", "cf", "est", "ref", "sec", "fy", "q", "yoy", "qoq", "bps",
    "mm", "bn", "mil", "shr", "shs", "avg", "max", "min", "p", "pt", "ex",
}

CLOSE_AFTER = "\"')]}*_`"
MD_WRAP = "*_`"

US_SENTENCE_STARTERS: set[str] = {
    "the", "this", "these", "those", "it", "he", "she", "they", "we",
    "there", "however", "but", "overall", "meanwhile", "additionally",
    "furthermore", "in", "on", "at", "for", "by", "from", "as", "total",
}

_CITATION_RE = re.compile(r"^\[(?:Doc(?:ument)?\s+[A-Z0-9]+|[0-9,\s]+)\]")
_HS_BASE: tuple[str, ...] = ("A", " A", " The ", "\nA", "\n\nA", "\n- A", "\n1. A", ' "A')
_HS_EXTENDED: tuple[str, ...] = _HS_BASE + (". A", ") A", "- A", "* A", "+ A", "1. A", "\n* A", "\n+ A")
_HS_WORD: tuple[str, ...] = ("A", "The ", '"A')


def _prev_token(text: str, dot: int) -> str:
    i = dot - 1
    while i >= 0 and (text[i].isalpha() or text[i].isdigit()):
        i -= 1
    return text[i + 1 : dot].lower()


def _next_word(text: str, start: int) -> tuple[str, bool]:
    j = start
    while j < len(text) and text[j] in " \t":
        j += 1
    if j >= len(text):
        return "", True
    k = j
    while k < len(text) and text[k].isalpha():
        k += 1
    return text[j:k], k >= len(text)


def _is_decimal_dot(text: str, dot: int) -> bool:
    return (
        dot > 0
        and text[dot - 1].isdigit()
        and dot + 1 < len(text)
        and text[dot + 1].isdigit()
    )


def _is_abbrev(text: str, dot: int) -> bool:
    prev = _prev_token(text, dot)
    tail4 = text[max(0, dot - 3) : dot + 1].lower()
    if tail4 in {"a.m.", "p.m."}:
        nxt, incomplete = _next_word(text, dot + 1)
        if incomplete and (nxt == "" or nxt.isupper()):
            return True
        if nxt.isupper() and 2 <= len(nxt) <= 5:
            return True
        return False
    if tail4 in {"u.s.", "u.k."}:
        nxt, incomplete = _next_word(text, dot + 1)
        if incomplete:
            return True
        if nxt.lower() in US_SENTENCE_STARTERS:
            return False
        return True
    if prev == "etc":
        return False
    # Handle FY24., FY2024., Q1.-Q4. followed by non-newline space and lowercase/digit continuation
    if re.match(r"^(fy\d{2,4}|q[1-4])$", prev):
        j = dot + 1
        while j < len(text) and text[j] in " \t":
            j += 1
        if j < len(text) and text[j] not in "\n\r" and not text[j].isupper():
            return True
        return False
    # Keep "Inc.", "Corp.", "Ltd.", "Co." non-breaking when followed by lowercase word or comma
    if prev in {"inc", "corp", "ltd", "co", "llc", "plc"}:
        j = dot + 1
        while j < len(text) and text[j] in " \t":
            j += 1
        if j < len(text) and (text[j] in ",;:" or text[j].islower()):
            return True
        if j < len(text) and text[j] in "\n\r":
            return False
        nxt, _ = _next_word(text, dot + 1)
        if nxt and nxt.lower() in US_SENTENCE_STARTERS:
            return False
        return True
    if prev in FINANCE_ABBREV:
        return True
    if len(prev) == 1 and prev.isalpha():
        before = text[dot - 2] if dot >= 2 else ""
        if before == "" or before.isspace() or before == "." or before in MD_WRAP:
            return True
        return False
    if tail4 in {"e.g.", "i.e."}:
        return True
    return False


def _is_list_marker(text: str, dot: int) -> bool:
    if dot <= 0 or not text[dot - 1].isdigit():
        return False
    j = dot - 1
    while j >= 0 and text[j].isdigit():
        j -= 1
    while j >= 0 and text[j] in " \t*_`":
        j -= 1
    if j >= 0 and text[j] in "*-+":
        j -= 1
        while j >= 0 and text[j] in " \t*_`":
            j -= 1
    hashes = 0
    k = j
    while k >= 0 and text[k] == "#":
        hashes += 1
        k -= 1
    if hashes:
        while k >= 0 and text[k] in " \t":
            k -= 1
        if k < 0 or text[k] in "\n\r":
            return True
    return j < 0 or text[j] in "\n\r"


def _consume_trailing_citations_and_closers(text: str, pos: int) -> int:
    n = len(text)
    j = pos
    while j < n:
        if text[j] in CLOSE_AFTER:
            j += 1
            continue
        m = _CITATION_RE.match(text[j:])
        if m:
            j += m.end()
            continue
        # Handle single space between period and [Doc A] / [1]
        if text[j] == " " and j + 1 < n and text[j + 1] == "[":
            m2 = _CITATION_RE.match(text[j + 1 :])
            if m2:
                j += 1 + m2.end()
                continue
        break
    return j


def split_financial_sentences(text: str) -> list[dict[str, Any]]:
    """Split financial English text into {start, end, text} spans preserving decimals and citations."""
    if not text:
        return []
    n = len(text)
    bounds: list[int] = []
    i = 0
    while i < n:
        ch = text[i]
        if ch in ".!?":
            if ch == "." and i + 1 < n and text[i + 1] == ".":
                i += 1
                continue
            if ch == "." and _is_decimal_dot(text, i):
                i += 1
                continue
            if ch == "." and _is_abbrev(text, i):
                i += 1
                continue
            if ch == "." and _is_list_marker(text, i):
                i += 1
                continue
            j = _consume_trailing_citations_and_closers(text, i + 1)
            if j >= n:
                bounds.append(n)
                break
            if text[j] in "\n\r":
                bounds.append(j)
                i = j
                continue
            # Also split if a bracketed citation immediately transitioned to an uppercase starter
            if text[j].isspace():
                k = j
                while k < n and text[k] in " \t":
                    k += 1
                if k < n and (text[k].isupper() or text[k] in "\"'$"):
                    bounds.append(j)
                    i = k
                    continue
            elif j > i + 1 and text[j - 1] == "]" and (text[j].isupper() or text[j] in "\"'$"):
                bounds.append(j)
                i = j
                continue
        elif ch == "\n":
            if i + 1 < n and text[i + 1] == "\n":
                bounds.append(i)
                while i + 1 < n and text[i + 1] == "\n":
                    i += 1
            else:
                j = i + 1
                while j < n and text[j] in " \t":
                    j += 1
                if j < n and text[j] in "*-+":
                    bounds.append(i)
                elif j < n and text[j].isdigit():
                    k = j
                    while k < n and text[k].isdigit():
                        k += 1
                    if k < n and text[k] == ".":
                        bounds.append(i)
        i += 1

    spans: list[dict[str, Any]] = []
    start = 0
    for end in bounds + [n]:
        chunk = text[start:end]
        stripped = chunk.strip()
        if stripped:
            local = chunk.find(stripped)
            spans.append(
                {
                    "start": start + local,
                    "end": start + local + len(stripped),
                    "text": stripped,
                }
            )
        start = end

    merged: list[dict[str, Any]] = []
    for span in spans:
        if merged and len(span["text"]) <= 2 and span["start"] == merged[-1]["end"]:
            merged[-1]["end"] = span["end"]
            merged[-1]["text"] = text[merged[-1]["start"] : span["end"]].strip()
        else:
            merged.append(dict(span))
    return merged


def first_sentence_end(prefix: str, peek: str = "", *, eos: bool = False) -> tuple[int | None, str]:
    if not prefix and not peek:
        return (None, "stop") if eos else (None, "need_more")
    spans = split_financial_sentences(prefix + peek)
    if not spans:
        return (None, "stop") if eos else (None, "need_more")
    end = int(spans[0]["end"])
    if end <= len(prefix) and len(spans) >= 2:
        return end, "stop"
    if eos:
        return end, "stop"
    return None, "need_more"


class FinancialSentenceTracker:
    """Single-decode-per-step incremental sentence tracker aligned with token generation.

    Caches the decoded string from `step_peek(next_token_id)` so `commit_token(next_token_id)`
    reuses it without decoding the full prefix a second time.
    """

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.token_ids: list[int] = []
        self.text: str = ""
        self.char_ends: list[int] = []
        self.pos_c: int = 0
        self.confirmed: list[dict[str, Any]] = []
        self._cached_next_id: int | None = None
        self._cached_next_text: str = ""

    def snapshot_state(self) -> dict[str, Any]:
        return {
            "token_ids": list(self.token_ids),
            "text": self.text,
            "char_ends": list(self.char_ends),
            "pos_c": self.pos_c,
            "confirmed": [dict(x) for x in self.confirmed],
        }

    def restore_state(self, snap: dict[str, Any]) -> None:
        self.token_ids = list(snap["token_ids"])
        self.text = str(snap["text"])
        self.char_ends = list(snap["char_ends"])
        self.pos_c = int(snap["pos_c"])
        self.confirmed = [dict(x) for x in snap["confirmed"]]
        self._cached_next_id = None
        self._cached_next_text = ""

    def snapshot_at_sentence(self, raw_snap: dict[str, Any], sent_rec: dict[str, Any]) -> dict[str, Any]:
        """Return a copy of `raw_snap` with `pos_c` and `confirmed` advanced through `sent_rec`."""
        t_end = int(sent_rec["tok_end"])
        txt = str(raw_snap["text"])
        abs_end = int(sent_rec.get("abs_end", sent_rec["char_end"]))
        synced_pos_c = min(max(int(sent_rec["char_end"]), abs_end), len(txt))
        synced_confirmed = [dict(x) for x in self.confirmed if int(x["tok_end"]) <= t_end]
        if not synced_confirmed or int(synced_confirmed[-1]["tok_end"]) < t_end:
            synced_confirmed.append(dict(sent_rec))
        return {
            "token_ids": list(raw_snap["token_ids"]),
            "text": txt,
            "char_ends": list(raw_snap["char_ends"]),
            "pos_c": synced_pos_c,
            "confirmed": synced_confirmed,
        }

    def step_peek(self, next_token_id: int) -> tuple[bool, int | None, list[dict[str, Any]]]:
        nxt = int(next_token_id)
        if not self.token_ids:
            self._cached_next_id = nxt
            self._cached_next_text = self.tokenizer.decode([nxt], skip_special_tokens=True)
            return False, None, []

        decoded_with_next = self.tokenizer.decode(self.token_ids + [nxt], skip_special_tokens=True)
        self._cached_next_id = nxt
        self._cached_next_text = decoded_with_next
        peek = decoded_with_next[len(self.text) :] if decoded_with_next.startswith(self.text) else ""
        prev_idx = len(self.token_ids) - 1
        cs = self.char_ends[prev_idx - 1] if prev_idx >= 1 else 0
        ce = self.char_ends[prev_idx]

        # Lightweight speculative check: only trigger probe on punctuation / bracket / newline boundaries
        tail_piece = self.text[cs:ce]
        speculative = bool(any(ch in tail_piece for ch in ".!?]\n"))

        newly: list[dict[str, Any]] = []
        conf_here = False
        while True:
            end, status = first_sentence_end(self.text[self.pos_c :], peek, eos=False)
            if status != "stop" or end is None or end <= 0:
                break
            abs_end = self.pos_c + int(end)
            trimmed = len(self.text[:abs_end].rstrip())
            tok_end = next((i for i, v in enumerate(self.char_ends) if v >= trimmed), prev_idx)
            chunk = self.text[self.pos_c : abs_end].strip()
            if chunk:
                rec = {
                    "sent_index": len(self.confirmed) + len(newly),
                    "char_start": self.pos_c,
                    "char_end": trimmed,
                    "abs_end": abs_end,
                    "tok_end": tok_end,
                    "text": chunk,
                }
                newly.append(rec)
            if tok_end == prev_idx:
                conf_here = True
            self.pos_c = abs_end

        if newly:
            self.confirmed.extend(newly)
        return (speculative or conf_here), prev_idx, newly

    def commit_token(self, token_id: int) -> None:
        tid = int(token_id)
        self.token_ids.append(tid)
        if self._cached_next_id == tid:
            self.text = self._cached_next_text
        else:
            self.text = self.tokenizer.decode(self.token_ids, skip_special_tokens=True)
        self._cached_next_id = None
        self._cached_next_text = ""
        self.char_ends.append(len(self.text))

    def finish(self) -> list[dict[str, Any]]:
        if not self.token_ids or self.pos_c >= len(self.text):
            return []
        newly: list[dict[str, Any]] = []
        while self.pos_c < len(self.text):
            tail = self.text[self.pos_c :]
            if not tail.strip():
                self.pos_c = len(self.text)
                break
            end, status = first_sentence_end(tail, "", eos=True)
            abs_end = len(self.text) if (status != "stop" or end is None or end <= 0) else self.pos_c + int(end)
            trimmed = len(self.text[:abs_end].rstrip())
            tok_end = next((i for i, v in enumerate(self.char_ends) if v >= trimmed), len(self.token_ids) - 1)
            chunk = self.text[self.pos_c : abs_end].strip()
            if chunk:
                rec = {
                    "sent_index": len(self.confirmed) + len(newly),
                    "char_start": self.pos_c,
                    "char_end": trimmed,
                    "abs_end": abs_end,
                    "tok_end": tok_end,
                    "text": chunk,
                }
                newly.append(rec)
            if abs_end <= self.pos_c:
                break
            self.pos_c = abs_end
        if newly:
            self.confirmed.extend(newly)
        return newly
