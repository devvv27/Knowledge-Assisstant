# Knowledge Assistant

Knowledge Assistant is a grounded, retrieval-augmented question-answering system. It ingests PDF, DOCX, and XLSX files along with web URLs, indexes their content locally, and answers user questions strictly from the selected documents, returning direct quotes and precise source locations (page number, sheet/row, or section heading) with every answer.

The system never answers from general knowledge. If no sufficiently relevant content is found in the selected documents, it explicitly returns a "not found" response instead of generating an unsupported answer.

## Architecture

The system is split into two pipelines: an ingestion pipeline that runs when a document is added, and a query pipeline that runs when a user asks a question.

```
User Uploads Files or URL
        |
        v
  Ingestion Service
        |
        v
   Parser Layer
  (PDF OCR/Extract, DOCX Sections, XLSX Tab/Row, Web Section Extract)
        |
        v
  Chunking + Metadata Mapper (page / tab-row / section)
        |
        v
  Embedding Model (all-MiniLM-L6-v2)
        |
        v
  SQLite (Documents + Chunks + Embeddings + Sessions)


User Chat UI --> Select/Unselect Resource State --> Query API
                                                          |
                                                          v
                          Retriever (SQL filter on selected docs + cosine search)
                                                          |
                                                          v
                          LLM Orchestrator (local Ollama chat API)
                                                          |
                                                          v
                          Citation Engine (quote + source + location)
                                                          |
                                                          v
                                                    User Chat UI
```

### Components

- **FastAPI backend** (`app/main.py`): exposes the HTTP API, serves the templated chat UI, and coordinates ingestion, retrieval, generation, and session persistence.
- **Parser layer** (`app/ingestion.py`): format-specific extraction for PDF, DOCX, XLSX, and web pages, including OCR fallback for scanned/image-only PDF pages.
- **Embedding and retrieval** (`app/retrieval.py`): wraps a `sentence-transformers` model to embed chunks and queries, and performs the similarity search at query time.
- **Storage layer** (`app/models.py`): a SQLite database holding documents, chunks (with embeddings and location metadata), sessions, and messages.
- **Citation engine** (`app/citation_engine.py`): converts retrieved chunks into the structured context sent to the LLM and into the citation objects returned to the client.
- **LLM orchestrator** (`app/llm.py`): builds the grounded prompt, calls a locally hosted Ollama model, enforces the "no answer without evidence" rule, and post-processes the model's output so citations reference human-readable locations rather than chunk indexes.
- **Frontend** (`app/templates/index.html`, `app/static/`): a server-rendered page with vanilla JS that handles uploads, URL ingestion, document selection, and the chat interface.

## Methodology

### 1. Ingestion and parsing

Each source type is parsed into a uniform set of records, each carrying its own navigable location:

- **PDF**: text is extracted per page; pages with no extractable text are rendered to images and passed through OCR (`pdf2image` + `pytesseract`). Location is recorded as `Page N`.
- **DOCX**: paragraphs are grouped under their preceding heading, and table rows are serialized as additional text blocks. Location is recorded as `Section: <heading>`.
- **XLSX**: each non-empty row is treated as an individual retrieval unit. Location is recorded as `Tab: <sheet>, Row: <n>`.
- **Web URL**: page content is parsed with BeautifulSoup and grouped by heading tags (`h1`–`h3`) into logical sections. Location is recorded as `Section: <heading>`.

This preserves enough structure that every answer can be traced back to an exact page, row, or section rather than a generic file name.

### 2. Chunking

Long text bodies are split with a sliding window (`chunk_size = 900` characters, `overlap = 120` characters) so that context is neither too coarse for retrieval nor so fine that it loses coherence. Each resulting chunk stores its source text, a `quote_text` used verbatim in citations, a `location_type` (`page`, `tab_row`, or `section`), a human-readable `location_value`, and metadata for deterministic re-derivation of the location.

### 3. Embedding and indexing

Chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` at ingestion time and stored as JSON-encoded vectors alongside their text and location metadata in SQLite. Embeddings are computed once and reused for every subsequent query.

### 4. Document selection

Every document has an `is_selected` flag. The chat UI lets users include or exclude individual documents from the current query scope. At query time, candidate chunks are filtered at the SQL level to only the selected documents before any similarity computation runs, keeping retrieval scoped and inexpensive even as the document count grows.

### 5. Retrieval

For each query, the question is embedded with the same model used for indexing. Relevance is computed as a blended score: 80% cosine similarity between the query and chunk embeddings, and 20% lexical token overlap between the query and chunk text. The top-K chunks (`TOP_K = 6`) by blended score are passed forward. If the top result falls below a minimum confidence threshold, the system short-circuits to a "not found" response without calling the LLM.

### 6. Grounded generation

The retrieved chunks are compacted into a context block (source, location, and quote) and sent to a locally hosted Ollama model (default `llama3`) with a system prompt that enforces:

- using only the provided context, with no outside knowledge;
- returning a fixed `NOT_FOUND` token when the context is insufficient;
- producing a `Citations` section with direct quotes and human-readable locations;
- never referencing internal chunk indexes.

The application also post-processes the model's output with regex-based substitution, replacing any bracketed chunk-index references the model may still emit with the correct human-readable location string, and caches responses keyed by the question and the specific chunks used, so repeated queries against the same evidence do not re-invoke the model.

### 7. Citation construction

Independently of what the LLM returns in text, the API also returns a structured `citations` array built directly from the retrieved chunks (quote, source document name, location, and location type), so the frontend can render citations reliably even if the model's own citation formatting varies.

## Functionality

### Document management

- `POST /api/documents/upload` — upload a PDF, DOCX, or XLSX file for parsing and indexing (rejected once the document limit, currently 40, is reached).
- `POST /api/documents/url` — ingest a web page by URL using the same pipeline.
- `GET /api/documents` — list all ingested documents and their selection state.
- `POST /api/documents/{document_id}/select` — toggle whether a document is included in retrieval.
- `DELETE /api/documents/{document_id}` — remove a document, its chunks, and its stored file.

### Querying

- `POST /api/query` — submit a question, optionally scoped to a specific set of document IDs (defaults to all currently selected documents). Returns the grounded answer text, a structured citation list, and the number of chunks used. If no documents are selected or no chunk meets the relevance threshold, it returns a fixed "not found" response with no citations.

### Sessions

- Every query is attached to a session (created automatically if none is supplied). Each user and assistant message is persisted.
- `GET /api/sessions/{session_id}/messages` — retrieve the full message history for a session.

### Storage

All state — document metadata, chunk text and embeddings, sessions, and messages — is held in a single SQLite database file. Indexes on `chunks.document_id` and `documents.is_selected` keep candidate filtering fast at the current scale.

## Design notes for scaling beyond the prototype

The current implementation is intentionally single-node and file-based (SQLite, local Ollama, local filesystem for uploads). The accompanying design document (`docs/architecture_and_design.md`) outlines the production path: PostgreSQL for metadata, a dedicated vector store (pgvector, Qdrant, or Milvus) for retrieval at higher document counts, object storage for source files, OIDC/SAML-based authentication with RBAC on knowledge spaces, and background workers for asynchronous ingestion.
