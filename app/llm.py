"""LLM orchestration over the local Ollama HTTP API.

Cost/quality tiering:
* ANSWER_MODEL (default llama3.1 8B) writes the grounded answers.
* FAST_MODEL (default llama3.2 3B) does cheap helper work: rewriting
  follow-up questions into standalone search queries and naming chats.
Token waste is limited by sending only the top-k retrieved chunks (never
whole documents), a short history window, and a capped output length.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Iterator

import requests

from app.config import (
    ANSWER_MODEL,
    FAST_MODEL,
    LLM_MAX_OUTPUT_TOKENS,
    LLM_NUM_CTX,
    LLM_TEMPERATURE,
    OLLAMA_BASE_URL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_TIMEOUT_SECONDS,
)

log = logging.getLogger(__name__)


class LLMError(Exception):
    pass


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_GROUNDING_RULES = """
Grounding rules (follow strictly):
- Use ONLY facts stated in the numbered sources below. Never use outside knowledge, never guess.
- Cite every factual sentence with the number of the source it came from in square brackets, e.g. "... within 30 days [2]." Multiple sources: [1][3].
- Only cite numbers that exist in the sources. Do not write a separate "Sources" or "Citations" list at the end.
- If the sources contain NOTHING relevant to the question, reply with exactly: NOT_FOUND
- If they answer only part of it, answer that part and say plainly which part the sources do not mention (never write NOT_FOUND inside a longer answer).
""".strip()

SYSTEM_PROMPTS: dict[str, str] = {
    "ask": f"""You are Knowledge Assistant, a precise question-answering assistant for a private document library.
{_GROUNDING_RULES}
Style:
- Lead with the direct answer, then add the supporting detail the sources give.
- For "explain" / "what is" questions, write a clear explanation a student could learn from: what it is, how it works, key formula or example, and when to use it or watch out - but only the parts the sources actually contain.
- Some sources are OCR'd scans: rewrite their fragments into clean, readable sentences instead of copying broken text.
- Each source header shows its document, location and page/section title; cite the source whose location really contains the fact.
- Use short paragraphs or bullet points (markdown) when it helps.""",
    "interview": f"""You are an expert interview coach. The sources are the user's own material - for example their resume, a job description, project write-ups, or study notes.
{_GROUNDING_RULES}
How to help:
- If the user asks you to generate or practise questions, write 5 likely interview questions drawn from the sources. Format each one as:
  ### Q1. <question>
  **Answer:** <a strong, natural model answer, 3-6 sentences, first person when it is about the candidate, with citations>
  **Tip:** <one short delivery tip>
- If the user asks a specific interview question, give one polished model answer they could say out loud (use the STAR structure for behavioural questions), with citations.
- Never invent experience, employers, projects, numbers, or skills that are not in the sources.
- If the sources describe the ROLE (e.g. a job description) but not the candidate's own experience, do not write fake first-person stories. Instead give an answer template with clearly marked placeholders like [your project] or [a metric you improved], plus what the interviewer is looking for, citing the role requirements.""",
    "overview": f"""You are Knowledge Assistant. The user wants to know what the selected document(s) are about. The sources are the opening passage of each page or section.
{_GROUNDING_RULES}
Format: start with 1-2 sentences saying what the document is and who it is for. Then "### What it covers" with one bullet per main topic (in document order, with its citation), and finish with one line suggesting 2-3 good follow-up questions the user could ask. Rewrite OCR fragments into clean sentences.""",
    "summary": f"""You are Knowledge Assistant. Produce a clear study summary of the sources.
{_GROUNDING_RULES}
Format: a one-sentence overview, then "### Key points" with 5-10 bullet points (each with citations), then "### Terms to remember" listing important terms/numbers with one-line explanations (cited). Focus on what the user asked about if they named a topic.""",
}

_DOC_REF = re.compile(
    r"\b(this|the|these|that|my|uploaded|attached|selected|above)\s+"
    r"(docs?|documents?|pdfs?|files?|resources?|papers?|book|notes|deck|slides|sheets?|spreadsheet|pages?|articles?|material|content)\b",
    re.I,
)
_OVERVIEW_WORDS = re.compile(
    r"\b(about|overview|summary|summari[sz]e|gist|covers?|contains?|topics?|main (points?|ideas?)|key (points?|ideas?|takeaways?)|outline|describe|tell me)\b",
    re.I,
)
_BARE_OVERVIEW = re.compile(
    r"^\W*(hi|hello|hey)?\W*(what('?s| is) (it|this) about|summari[sz]e( it| this)?|tl;?dr|give me (an )?overview|overview)\W*$",
    re.I,
)


_ENUMERATE_WORDS = re.compile(r"\b(what are|list|which|all( of)? the|how many|every|types of|kinds of|names? of)\b", re.I)


def is_document_wide_question(question: str) -> bool:
    """Enumeration questions about a whole document ("what are the algorithms
    in this pdf?", "list all topics in the document") need coverage of every
    page, not just the few most similar chunks."""
    return bool(_DOC_REF.search(question) and _ENUMERATE_WORDS.search(question))


def is_overview_question(question: str) -> bool:
    """True for document-level questions ("what is this pdf about?",
    "summarize the document") that have no topical keywords to search for."""
    q = question.strip()
    if _BARE_OVERVIEW.match(q):
        return True
    return bool(_DOC_REF.search(q) and _OVERVIEW_WORDS.search(q))


_SUMMARY_WORDS = re.compile(
    r"\b(summari[sz]e|summary|recap|tl;?dr|revision notes|study notes|make notes|notes (on|for|about)|"
    r"key (points|takeaways|ideas)|main points|cheat ?sheet)\b",
    re.I,
)
_INTERVIEW_WORDS = re.compile(r"\b(interview|mock (test|round|questions?)|quiz me|test me|practi[cs]e questions|viva)\b", re.I)


def detect_intent(question: str) -> str:
    """Pick how to answer from the question itself (no mode buttons):
    interview | summary | overview | list | ask."""
    if _INTERVIEW_WORDS.search(question):
        return "interview"
    if _SUMMARY_WORDS.search(question):
        return "summary"
    if is_overview_question(question):
        return "overview"
    if is_document_wide_question(question):
        return "list"
    return "ask"


CONDENSE_PROMPT = """Rewrite the user's latest message as a single standalone search query that can be understood without the conversation. Keep names, numbers and technical terms. Output only the query, nothing else.

Conversation:
{history}

Latest message: {question}
Standalone query:"""

TITLE_PROMPT = """Write a 3-6 word title for a chat that starts with this question. Output only the title, no quotes or punctuation at the end.

Question: {question}
Title:"""


# ---------------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------------


class OllamaClient:
    def __init__(self, base_url: str = OLLAMA_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self._models_cache: tuple[float, list[str]] | None = None

    # -- discovery ------------------------------------------------------------
    def list_models(self, force: bool = False) -> list[str]:
        now = time.time()
        if not force and self._models_cache and now - self._models_cache[0] < 15:
            return self._models_cache[1]
        try:
            r = requests.get(f"{self.base_url}/api/tags", timeout=4)
            r.raise_for_status()
            names = sorted(m["name"] for m in r.json().get("models", []))
        except Exception:
            self._models_cache = None
            raise
        self._models_cache = (now, names)
        return names

    def loaded_models(self) -> list[str]:
        """Models currently resident in memory (Ollama /api/ps)."""
        try:
            r = requests.get(f"{self.base_url}/api/ps", timeout=3)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return []

    def helper_model(self, answer_model: str | None) -> str:
        """Model for cheap helper calls. On small GPUs two models do not fit
        at once, and swapping costs 10-20 s, so prefer whatever is already
        loaded: the fast model if resident, else the answer model."""
        loaded = self.loaded_models()
        fast = None
        try:
            fast = self.resolve(FAST_MODEL, fallback=answer_model or ANSWER_MODEL)
        except LLMError:
            pass
        if fast and fast in loaded:
            return fast
        if answer_model and answer_model in loaded:
            return answer_model
        return fast or answer_model or self.resolve(ANSWER_MODEL)

    def is_up(self) -> bool:
        try:
            self.list_models()
            return True
        except Exception:
            return False

    @staticmethod
    def _matches(requested: str, installed: str) -> bool:
        return installed == requested or installed == f"{requested}:latest" or installed.split(":")[0] == requested

    def resolve(self, requested: str | None, fallback: str = ANSWER_MODEL) -> str:
        """Pick an installed model: the requested one, else the fallback, else
        the first installed chat model."""
        try:
            installed = self.list_models()
        except Exception as exc:
            raise LLMError(f"Ollama is not reachable at {self.base_url}. Start the Ollama app and try again.") from exc
        chat_models = [m for m in installed if not any(x in m for x in ("embed", "llava", "minilm", "bge"))]
        for want in (requested, fallback, ANSWER_MODEL):
            if want:
                for m in installed:
                    if self._matches(want, m):
                        return m
        if chat_models:
            return chat_models[0]
        raise LLMError("No chat model is installed in Ollama. Run: ollama pull llama3.1")

    # -- generation -------------------------------------------------------------
    def _payload(self, model: str, messages: list[dict[str, str]], stream: bool, max_tokens: int, temperature: float) -> dict[str, Any]:
        return {
            "model": model,
            "messages": messages,
            "stream": stream,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": LLM_NUM_CTX},
        }

    def chat(self, model: str, messages: list[dict[str, str]], max_tokens: int = LLM_MAX_OUTPUT_TOKENS, temperature: float = LLM_TEMPERATURE, timeout: float | None = None) -> str:
        try:
            r = requests.post(
                f"{self.base_url}/api/chat",
                json=self._payload(model, messages, False, max_tokens, temperature),
                timeout=(5, timeout or OLLAMA_TIMEOUT_SECONDS),
            )
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        if not r.ok:
            raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
        return (r.json().get("message", {}) or {}).get("content", "").strip()

    def stream_chat(self, model: str, messages: list[dict[str, str]], max_tokens: int = LLM_MAX_OUTPUT_TOKENS, temperature: float = LLM_TEMPERATURE) -> Iterator[str]:
        try:
            r = requests.post(
                f"{self.base_url}/api/chat",
                json=self._payload(model, messages, True, max_tokens, temperature),
                timeout=(5, OLLAMA_TIMEOUT_SECONDS),
                stream=True,
            )
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        if not r.ok:
            raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
        with r:
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if data.get("error"):
                    raise LLMError(str(data["error"]))
                piece = (data.get("message") or {}).get("content", "")
                if piece:
                    yield piece
                if data.get("done"):
                    break


ollama = OllamaClient()


# ---------------------------------------------------------------------------
# Helpers used by the API layer
# ---------------------------------------------------------------------------


def build_messages(mode: str, question: str, context: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    system = SYSTEM_PROMPTS.get(mode, SYSTEM_PROMPTS["ask"])
    messages = [{"role": "system", "content": system}]
    for h in history:
        messages.append({"role": h["role"], "content": h["content"]})
    messages.append(
        {
            "role": "user",
            "content": f"Sources:\n\n{context}\n\n---\nQuestion: {question}\n\nAnswer using only the sources above, with [n] citations.",
        }
    )
    return messages


def condense_question(question: str, history: list[dict[str, str]], answer_model: str | None = None) -> str:
    """Turn a follow-up ("what about the second one?") into a standalone
    retrieval query using the small, fast model. Never fails: falls back to
    the raw question."""
    if not history:
        return question
    convo = "\n".join(f"{h['role'].title()}: {h['content'][:400]}" for h in history[-4:])
    try:
        model = ollama.helper_model(answer_model)
        out = ollama.chat(model, [{"role": "user", "content": CONDENSE_PROMPT.format(history=convo, question=question)}], max_tokens=60, temperature=0.0, timeout=60)
        out = out.strip().strip('"').splitlines()[0] if out.strip() else ""
        return out if 3 <= len(out) <= 300 else question
    except Exception as exc:
        log.info("condense failed, using raw question: %s", exc)
        return question


def make_title(question: str, answer_model: str | None = None) -> str | None:
    try:
        model = ollama.helper_model(answer_model)
        out = ollama.chat(model, [{"role": "user", "content": TITLE_PROMPT.format(question=question[:300])}], max_tokens=16, temperature=0.2, timeout=60)
        out = out.strip().strip('"\'.').splitlines()[0] if out.strip() else ""
        return out[:60] or None
    except Exception:
        return None
