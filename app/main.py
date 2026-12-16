from __future__ import annotations

import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterator, Literal
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app import config
from app.citation_engine import (
    NOT_FOUND_MESSAGE,
    NOT_FOUND_TOKEN,
    build_citations,
    build_context,
    clean_answer,
    is_not_found,
)
from app.ingestion import IngestionError, ParsedSource, parse_file, parse_url, validate_url
from app.llm import LLMError, build_messages, condense_question, detect_intent, make_title, ollama
from app.models import Database, DocumentRecord, LegacyDocument
from app.retrieval import EmbeddingService, HybridIndex, tokenize

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("knowledge_assistant")

APP_DIR = Path(__file__).parent
db = Database(config.DB_PATH)
embedder = EmbeddingService()
index = HybridIndex(embedder, loader=db.load_all_chunks, revision=lambda: db.revision)

Mode = Literal["auto", "ask", "interview", "summary"]


# ---------------------------------------------------------------------------
# Ingestion helpers
# ---------------------------------------------------------------------------


def _resolve_upload(source_path: str | None) -> Path | None:
    """Stored paths are file names relative to UPLOAD_DIR (older versions
    stored absolute paths from another machine - recover by file name)."""
    if not source_path:
        return None
    name = Path(source_path.replace("\\", "/")).name
    p = config.UPLOAD_DIR / name
    return p if p.exists() else None


def _index_parsed(document_id: str, parsed: ParsedSource, name: str | None = None) -> int:
    rows = parsed.chunks
    vectors = embedder.embed([r.get("embed_text") or r["text"] for r in rows]) if rows else None
    chunks = []
    for i, r in enumerate(rows):
        chunks.append(
            {
                "id": str(uuid4()),
                "chunk_index": i,
                "text": r["text"],
                "quote_text": r["quote_text"],
                "location_type": r["location_type"],
                "location_value": r["location_value"],
                "metadata": r["metadata"],
                "embedding": None if vectors is None else vectors[i],
            }
        )
    db.finish_document(document_id, chunks, name=name)
    return len(chunks)


def _ingest_file(document_id: str, path: Path, source_type: str) -> int:
    try:
        parsed = parse_file(source_type, path)
        return _index_parsed(document_id, parsed)
    except IngestionError as exc:
        db.fail_document(document_id, str(exc))
        raise
    except Exception as exc:  # unexpected parser crash - keep the hub consistent
        log.exception("ingestion failed for %s", path)
        db.fail_document(document_id, f"Unexpected error: {exc}")
        raise IngestionError(f"Unexpected error while reading the file: {exc}") from exc


def _ingest_url(document_id: str, url: str) -> tuple[int, str | None]:
    pdf_path = config.UPLOAD_DIR / f"{document_id}.pdf"
    try:
        parsed = parse_url(url, save_pdf_to=pdf_path)
        title = (parsed.title or "").strip() or None
        return _index_parsed(document_id, parsed, name=title), title
    except IngestionError as exc:
        db.fail_document(document_id, str(exc))
        raise
    except Exception as exc:
        log.exception("url ingestion failed for %s", url)
        db.fail_document(document_id, f"Unexpected error: {exc}")
        raise IngestionError(f"Unexpected error while reading the page: {exc}") from exc


def _reingest(doc: DocumentRecord) -> int:
    """Re-run ingestion for a document that is already in the database."""
    if doc.source_type == "url" and doc.source_url:
        n, _ = _ingest_url(doc.id, doc.source_url)
        return n
    path = _resolve_upload(doc.source_path)
    if path is None:
        db.fail_document(doc.id, "The original file is missing; please upload it again")
        raise FileNotFoundError(doc.source_path)
    return _ingest_file(doc.id, path, doc.source_type)


def _resume_indexing(legacy: list[LegacyDocument], stale: list[DocumentRecord]) -> None:
    for doc in stale:
        try:
            _reingest(doc)
            log.info("Finished interrupted indexing of %s", doc.name)
        except Exception as exc:
            log.warning("Could not re-index %s: %s", doc.name, exc)
    for d in legacy:
        try:
            if d.source_type == "url" and d.source_url:
                db.insert_document(d.id, d.name, "url", None, d.source_url, d.is_selected)
                _ingest_url(d.id, d.source_url)
                continue
            path = _resolve_upload(d.source_path)
            if path is None:
                log.warning("Skipping legacy document %s - source file missing", d.name)
                continue
            db.insert_document(d.id, d.name, d.source_type, path.name, None, d.is_selected)
            _ingest_file(d.id, path, d.source_type)
            log.info("Re-indexed legacy document %s", d.name)
        except Exception as exc:
            log.warning("Could not re-index %s: %s", d.name, exc)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_: FastAPI):
    legacy = db.init_schema()
    # Warm up the embedding model in the background so the first upload/query is fast.
    threading.Thread(target=lambda: embedder.available, daemon=True).start()
    stale = [d for d in db.list_documents() if d.status == "processing"]
    if legacy or stale:
        log.info("Re-indexing %d document(s) (upgrade or interrupted ingestion)", len(legacy) + len(stale))
        threading.Thread(target=_resume_indexing, args=(legacy, stale), daemon=True).start()
    yield


app = FastAPI(title="Knowledge Assistant", version="2.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"detail": f"Internal error: {exc}"})


@app.get("/", response_class=HTMLResponse)
def index_page(request: Request) -> Any:
    return templates.TemplateResponse(request=request, name="index.html", context={"max_docs": config.MAX_DOCUMENTS})


@app.get("/api/health")
def health() -> dict[str, Any]:
    up = ollama.is_up()
    models: list[str] = []
    answer_model = fast_model = None
    if up:
        try:
            models = [m for m in ollama.list_models() if not any(x in m for x in ("embed", "llava", "minilm", "bge"))]
            answer_model = ollama.resolve(config.ANSWER_MODEL)
            fast_model = ollama.resolve(config.FAST_MODEL, fallback=config.ANSWER_MODEL)
        except LLMError:
            pass
    return {
        "ollama": up,
        "ollama_url": config.OLLAMA_BASE_URL,
        "models": models,
        "answer_model": answer_model,
        "fast_model": fast_model,
        "embeddings": embedder.available,
        "embed_model": config.EMBED_MODEL,
        "embed_error": embedder.error,
        "documents": db.count_documents(),
        "max_documents": config.MAX_DOCUMENTS,
    }


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


class UrlIngestRequest(BaseModel):
    url: str = Field(min_length=4, max_length=2000)


class SelectRequest(BaseModel):
    selected: bool


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    return {"documents": [d.to_dict() for d in db.list_documents()], "max_documents": config.MAX_DOCUMENTS}


def _check_capacity(adding: int = 1) -> None:
    if db.count_documents() + adding > config.MAX_DOCUMENTS:
        raise HTTPException(status_code=400, detail=f"Document limit reached ({config.MAX_DOCUMENTS}). Remove a resource first.")


def _save_upload(upload: UploadFile, dest: Path) -> None:
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    try:
        with dest.open("wb") as f:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise IngestionError(f"File is larger than {config.MAX_UPLOAD_MB} MB")
                f.write(chunk)
        if size == 0:
            raise IngestionError("File is empty")
    except Exception:
        dest.unlink(missing_ok=True)
        raise


@app.post("/api/documents/upload")
def ingest_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="No files received")
    _check_capacity(len(files))

    results: list[dict[str, Any]] = []
    for upload in files:
        name = Path(upload.filename or "upload").name
        ext = Path(name).suffix.lower()
        source_type = config.SUPPORTED_EXTENSIONS.get(ext)
        if source_type is None:
            allowed = ", ".join(sorted(config.SUPPORTED_EXTENSIONS))
            results.append({"name": name, "ok": False, "error": f"Unsupported file type. Allowed: {allowed}"})
            continue

        doc_id = str(uuid4())
        dest = config.UPLOAD_DIR / f"{doc_id}{ext}"
        try:
            _save_upload(upload, dest)
        except IngestionError as exc:
            results.append({"name": name, "ok": False, "error": str(exc)})
            continue

        db.insert_document(doc_id, name, source_type, dest.name, None)
        started = time.perf_counter()
        try:
            n = _ingest_file(doc_id, dest, source_type)
            results.append({"name": name, "ok": True, "document_id": doc_id, "chunks_indexed": n, "seconds": round(time.perf_counter() - started, 2)})
        except IngestionError as exc:
            results.append({"name": name, "ok": False, "document_id": doc_id, "error": str(exc)})

    if not any(r["ok"] for r in results) and len(results) == 1:
        raise HTTPException(status_code=400, detail=results[0]["error"])
    return {"results": results}


@app.post("/api/documents/url")
def ingest_url(payload: UrlIngestRequest) -> dict[str, Any]:
    try:
        url = validate_url(payload.url)
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if db.find_document_by_url(url):
        raise HTTPException(status_code=409, detail="This URL is already in the knowledge hub")
    _check_capacity()

    doc_id = str(uuid4())
    db.insert_document(doc_id, url, "url", None, url)
    try:
        n, title = _ingest_url(doc_id, url)
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"document_id": doc_id, "name": title or url, "chunks_indexed": n}


@app.post("/api/documents/{document_id}/retry")
def retry_document(document_id: str) -> dict[str, Any]:
    doc = db.get_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    try:
        n = _reingest(doc)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=410, detail="The original file is missing; please upload it again") from exc
    except IngestionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"document_id": doc.id, "chunks_indexed": n}


@app.post("/api/documents/select-all")
def select_all(payload: SelectRequest) -> dict[str, Any]:
    db.set_all_selected(payload.selected)
    return {"is_selected": payload.selected}


@app.post("/api/documents/{document_id}/select")
def set_select(document_id: str, payload: SelectRequest) -> dict[str, Any]:
    if not db.set_document_selected(document_id, payload.selected):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"document_id": document_id, "is_selected": payload.selected}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> dict[str, Any]:
    doc = db.delete_document(document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    for p in (_resolve_upload(doc.source_path), config.UPLOAD_DIR / f"{doc.id}.pdf"):
        if p is not None:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass  # non-fatal; DB is already consistent
    return {"deleted": True, "document_id": doc.id, "name": doc.name}


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    selected_document_ids: list[str] | None = None
    session_id: str | None = None
    user_id: str = "internal-user"
    mode: Mode = "auto"  # "auto" = detect from the question
    model: str | None = None


class Prepared:
    def __init__(self) -> None:
        self.session_id = ""
        self.is_new_session = False
        self.chunks: list[dict[str, Any]] = []
        self.history: list[dict[str, str]] = []
        self.short_circuit: str | None = None  # answer without calling the LLM
        self.search_query = ""
        self.model: str | None = None
        self.prompt_mode: str | None = None  # prompt to use (ask/overview/summary/interview)
        self.intent = "ask"


def _history(session_id: str) -> list[dict[str, str]]:
    msgs = db.list_messages(session_id, limit=config.HISTORY_TURNS * 2)
    out = []
    for m in msgs:
        content = m["content"]
        if m["role"] == "assistant":
            content = content[:800]
        out.append({"role": m["role"], "content": content})
    return out


_GENERIC_TOKENS = set(
    tokenize(
        "summarize summarise summary recap tldr revision study notes note make key points takeaways ideas main "
        "cheat sheet pdf doc docs document documents file files whole entire everything content contents "
        "quick short brief detailed simple please this the it all"
    )
)


def _has_topic(question: str) -> bool:
    """Does a summary request name a topic ("summarize SVM") or is it about
    the whole document ("summarize this pdf")?"""
    return any(t not in _GENERIC_TOKENS for t in tokenize(question))


def _prepare(payload: QueryRequest) -> Prepared:
    p = Prepared()
    p.session_id = payload.session_id or str(uuid4())
    p.is_new_session = not db.list_messages(p.session_id, limit=1)
    db.ensure_session(p.session_id, payload.user_id)
    p.history = [] if p.is_new_session else _history(p.session_id)

    if payload.selected_document_ids is not None:
        all_ready = {d.id for d in db.list_documents() if d.status == "ready"}
        doc_ids = [d for d in payload.selected_document_ids if d in all_ready]
    else:
        doc_ids = db.get_selected_document_ids()
    if not doc_ids and any(d.status == "processing" for d in db.list_documents()):
        p.short_circuit = "Your documents are still being indexed - please ask again in a few seconds."
        return p
    if not doc_ids:
        p.short_circuit = "No resources are selected. Upload a document or tick at least one resource in the sidebar, then ask again."
        return p

    question = payload.question.strip()
    if p.history:
        try:
            p.model = ollama.resolve(payload.model)
        except LLMError:
            p.model = None
        p.search_query = condense_question(question, p.history, p.model)
    else:
        p.search_query = question

    intent = detect_intent(question) if payload.mode in ("auto", "ask") else payload.mode
    if payload.mode == "ask" and intent in ("summary", "interview"):
        intent = "ask"  # explicit API mode wins
    p.intent = intent
    p.prompt_mode = {"list": "ask"}.get(intent, intent)

    if intent == "overview":
        # "What is this document about?" has no topical keywords to search
        # for - answer from the start of every page/section instead.
        p.chunks = index.overview_sample(doc_ids, 10)
    elif intent == "list":
        # Enumerations over a whole document: best matches + the opening
        # passage (title) of every page/section, in document order.
        hits = index.search(p.search_query, doc_ids, top_k=3).chunks
        seen = {c["id"] for c in hits}
        p.chunks = (hits + [c for c in index.overview_sample(doc_ids, 12) if c["id"] not in seen])[:12]
    elif intent == "summary":
        # "Summarize SVM" -> focused passages; "summarize this pdf" -> whole document.
        result = index.search(p.search_query, doc_ids, top_k=config.TOP_K) if _has_topic(question) else None
        if result is not None and result.chunks and result.confident:
            p.chunks = result.chunks
        else:
            starts = index.overview_sample(doc_ids, 8)
            seen = {c["id"] for c in starts}
            p.chunks = (starts + [c for c in index.spread_sample(doc_ids, 10) if c["id"] not in seen])[:12]
    elif intent == "interview":
        # Interview practice: query hits blended with an even spread of all material.
        result = index.search(p.search_query, doc_ids, top_k=4)
        seen = {c["id"] for c in result.chunks}
        extra = [c for c in index.spread_sample(doc_ids, 10) if c["id"] not in seen]
        p.chunks = (result.chunks + extra)[:10]
    else:
        result = index.search(p.search_query, doc_ids, top_k=config.TOP_K)
        if not result.chunks or not result.confident:
            # Cheap guardrail: nothing relevant retrieved -> don't spend LLM tokens.
            p.short_circuit = NOT_FOUND_MESSAGE
            return p
        p.chunks = result.chunks
    if not p.chunks:
        p.short_circuit = NOT_FOUND_MESSAGE
    return p


def _source_list(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"n": i, "source": c["document_name"], "location": c["location_value"]} for i, c in enumerate(chunks, start=1)]


def _finish(p: Prepared, payload: QueryRequest, raw_answer: str) -> dict[str, Any]:
    if p.short_circuit is not None:
        answer, citations, not_found = p.short_circuit, [], True
    elif is_not_found(raw_answer) or not raw_answer.strip():
        answer, citations, not_found = NOT_FOUND_MESSAGE, [], True
    else:
        answer = clean_answer(raw_answer, len(p.chunks))
        citations = build_citations(p.chunks, answer, payload.question)
        not_found = False

    db.add_message(str(uuid4()), p.session_id, "user", payload.question.strip(), mode=p.intent)
    db.add_message(str(uuid4()), p.session_id, "assistant", answer, citations=citations, mode=p.intent)
    if p.is_new_session:
        q = payload.question.strip()
        model = p.model or payload.model
        threading.Thread(target=lambda: db.set_session_title(p.session_id, make_title(q, model) or q[:60]), daemon=True).start()
    return {
        "session_id": p.session_id,
        "answer": answer,
        "citations": citations,
        "not_found": not_found,
        "used_chunk_count": len(p.chunks),
        "search_query": p.search_query,
        "intent": p.intent,
    }


@app.post("/api/query")
def query(payload: QueryRequest) -> dict[str, Any]:
    """Non-streaming endpoint (handy for scripts and tests)."""
    p = _prepare(payload)
    raw = ""
    if p.short_circuit is None:
        try:
            model = p.model = ollama.resolve(payload.model)
            raw = ollama.chat(model, build_messages(p.prompt_mode or "ask", payload.question, build_context(p.chunks), p.history))
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _finish(p, payload, raw)


def _ndjson(obj: dict[str, Any]) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


@app.post("/api/chat")
def chat_stream(payload: QueryRequest) -> StreamingResponse:
    """Streaming endpoint used by the UI. Emits newline-delimited JSON events:
    start -> token* -> done   (or error)."""

    def events() -> Iterator[str]:
        try:
            p = _prepare(payload)
        except Exception as exc:
            log.exception("prepare failed")
            yield _ndjson({"type": "error", "message": f"Retrieval failed: {exc}"})
            return

        if p.short_circuit is not None:
            yield _ndjson({"type": "start", "session_id": p.session_id, "sources": []})
            yield _ndjson({"type": "done", **_finish(p, payload, "")})
            return

        try:
            model = p.model = ollama.resolve(payload.model)
        except LLMError as exc:
            yield _ndjson({"type": "error", "message": str(exc)})
            return

        yield _ndjson({"type": "start", "session_id": p.session_id, "model": model, "sources": _source_list(p.chunks), "search_query": p.search_query})

        messages = build_messages(p.prompt_mode or "ask", payload.question, build_context(p.chunks), p.history)
        answer = ""
        released = False  # hold tokens back until we know it's not "NOT_FOUND"
        try:
            for piece in ollama.stream_chat(model, messages):
                answer += piece
                if not released:
                    head = answer.lstrip().lstrip("*`\"'").upper()
                    if len(head) < len(NOT_FOUND_TOKEN) and NOT_FOUND_TOKEN.startswith(head):
                        continue
                    if head.startswith(NOT_FOUND_TOKEN):
                        continue
                    released = True
                    yield _ndjson({"type": "token", "text": answer})
                else:
                    yield _ndjson({"type": "token", "text": piece})
        except LLMError as exc:
            yield _ndjson({"type": "error", "message": str(exc)})
            return
        yield _ndjson({"type": "done", **_finish(p, payload, answer)})

    return StreamingResponse(events(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@app.get("/api/sessions")
def sessions() -> dict[str, Any]:
    return {"sessions": db.list_sessions()}


@app.get("/api/sessions/{session_id}/messages")
def session_messages(session_id: str) -> dict[str, Any]:
    return {"messages": db.list_messages(session_id)}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    return {"deleted": db.delete_session(session_id)}
