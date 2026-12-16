"""Citation engine.

1. Context is sent to the LLM as numbered sources: `[1] <doc> - <location>`.
2. The model must cite claims inline with those numbers, e.g. "... 5 days [2]".
3. After generation we parse the markers, drop unknown numbers, and for each
   cited source pick the *exact sentence(s)* from the chunk that best support
   the answer - that is the "direct quote" shown to the user, together with
   the physical location (page / tab+row / section).
"""

from __future__ import annotations

import re
from typing import Any

from app.ingestion import split_sentences
from app.retrieval import tokenize

NOT_FOUND_TOKEN = "NOT_FOUND"
NOT_FOUND_MESSAGE = "I couldn't find the answer in the selected resources."

_CITE_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
MAX_QUOTE_CHARS = 320


def build_context(chunks: list[dict[str, Any]]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        title = (c.get("metadata") or {}).get("title")
        loc = c["location_value"]
        header = f"[{i}] {c['document_name']} - {loc}"
        if title and title.lower() not in loc.lower():
            header += f' (titled "{title}")'
        parts.append(f"{header}\n{c['text'].strip()}")
    return "\n\n".join(parts)


def cited_numbers(answer: str, n_sources: int) -> list[int]:
    """Source numbers referenced in the answer, in first-seen order."""
    seen: list[int] = []
    for m in _CITE_RE.finditer(answer):
        for num in re.split(r"\s*[,;]\s*", m.group(1)):
            k = int(num)
            if 1 <= k <= n_sources and k not in seen:
                seen.append(k)
    return seen


def clean_answer(answer: str, n_sources: int) -> str:
    """Remove citation markers that point at sources that do not exist and any
    trailing 'Sources/Citations' list the model may append on its own (the UI
    renders citations from structured data instead)."""

    def fix(m: re.Match[str]) -> str:
        nums = [x for x in re.split(r"\s*[,;]\s*", m.group(1)) if 1 <= int(x) <= n_sources]
        return "".join(f"[{x}]" for x in nums)

    answer = _CITE_RE.sub(fix, answer)
    # a stray NOT_FOUND inside an otherwise useful answer
    answer = re.sub(r"\bis\s+NOT_FOUND\b", "is not mentioned in the sources", answer)
    answer = re.sub(r"\bNOT_FOUND\b", "not mentioned in the sources", answer)
    answer = re.sub(
        r"\n+\s*(?:\*\*|#+\s*)?(?:Citations|Sources|References)\s*:?\s*(?:\*\*)?\s*\n(?:.*\n?)*$",
        "",
        answer,
        flags=re.I,
    )
    return answer.strip()


MIN_QUOTE_CHARS = 30
_HANDLE_RE = re.compile(r"@\w[\w.]*")


def best_quote(chunk_text: str, query: str, answer: str = "") -> str:
    """Pick the 1-2 adjacent sentences of the chunk that overlap most with the
    question + answer. Fragments shorter than MIN_QUOTE_CHARS (OCR noise like
    "5.") are never chosen when a real sentence exists."""
    sentences = [s for s in (_HANDLE_RE.sub("", x).strip(" ·|") for x in split_sentences(chunk_text)) if s]
    if not sentences:
        return _trim(chunk_text)
    target = set(tokenize(query)) | set(tokenize(answer))

    windows: list[str] = []
    for i, s in enumerate(sentences):
        windows.append(s)
        if i + 1 < len(sentences):
            windows.append(f"{s} {sentences[i + 1]}")
    long_enough = [w for w in windows if len(w) >= MIN_QUOTE_CHARS and len(w) <= MAX_QUOTE_CHARS * 1.5]
    pool = long_enough or windows

    def score(text: str) -> float:
        toks = set(tokenize(text))
        if not toks:
            return 0.0
        return sum(1 for t in toks if t in target) / (len(toks) ** 0.5)

    best = max(pool, key=score) if target else pool[0]
    if target and score(best) == 0:
        best = pool[0]  # nothing overlaps: show how the passage starts
    return _trim(best)


def _trim(text: str) -> str:
    text = text.strip().lstrip("•").strip()
    if len(text) <= MAX_QUOTE_CHARS:
        return text
    cut = text[:MAX_QUOTE_CHARS].rsplit(" ", 1)[0]
    return cut + " …"


def build_citations(chunks: list[dict[str, Any]], answer: str, question: str) -> list[dict[str, Any]]:
    """Structured citations for the sources the answer actually used. If the
    model forgot to cite, the top retrieved sources are returned and marked
    as `inferred` so the UI can label them honestly."""
    nums = cited_numbers(answer, len(chunks))
    inferred = False
    if not nums:
        nums = list(range(1, min(3, len(chunks)) + 1))
        inferred = True
    out: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for n in nums:
        c = chunks[n - 1]
        # sentences around the citation marker are the best evidence of
        # what this source was used for
        local = " ".join(re.findall(rf"[^.\n]*\[{n}\][^.\n]*", answer)) or answer
        quote = best_quote(c["text"], question, local)
        key = (c["document_id"], c["location_value"], quote)
        if key in by_key:  # overlapping chunks -> same evidence; merge cards
            by_key[key]["aliases"].append(n)
            continue
        item = {
            "n": n,
            "aliases": [],
            "quote": quote,
            "source": c["document_name"],
            "document_id": c["document_id"],
            "location": c["location_value"],
            "location_type": c["location_type"],
            "context": c["text"],
            "inferred": inferred,
            }
        by_key[key] = item
        out.append(item)
    return out


def is_not_found(answer: str) -> bool:
    a = answer.strip().strip("*`\"' ").upper()
    return a.startswith(NOT_FOUND_TOKEN) or a.startswith("NOT FOUND")
