# Technical Assessment Deliverable

## A. Architectural Diagram
The diagram is provided in [architecture.mmd](./architecture.mmd).

## B. Design Document

### 1. Data Processing and Retrieval (RAG)

#### How Excel and Web resources are handled
- Excel/CSV ingestion treats each row as a retrieval unit and writes it out with its header names (`Sheet 'Sales', row 12 - Region: EU; Revenue: 4200`), so the row makes sense on its own to both BM25 and the LLM. Location is `Tab: <sheet>, Row: <n>`. The header row is indexed too, so "what columns exist?" works.
- Web ingestion removes boilerplate (nav, header, footer, scripts, forms), prefers `<main>`/`<article>`, and groups content under each `h1-h4` as `Section: <heading>`. URLs that serve a PDF are downloaded and parsed page by page.
- This keeps structured context fidelity, so generated answers can cite exact navigation fields.

#### Chunking strategy and citation mapping
- Parsers emit location-bound blocks (page / row / section). A sentence-aligned sliding window (`chunk_size=900` chars, about 150 chars of whole trailing sentences as overlap) splits each block, and a chunk never crosses a block, so each chunk maps to exactly one location.
- Each chunk stores:
  - `quote_text` (direct quote source for citation output)
  - `location_type` (`page`, `tab_row`, `section`)
  - `location_value` (human-readable navigation)
  - metadata JSON for deterministic source mapping
- PDF maps to page number.
- Excel maps to sheet and row.
- Word and Web map to section title.

#### Select and unselect implementation for low latency
- `documents` table in SQLite includes `is_selected` with index `idx_docs_selected`.
- At query time, the API resolves selected document IDs from either UI payload or SQLite selected state.
- An in-memory hybrid index (BM25 + float32 embedding matrix) is built from SQLite and rebuilt only when documents change. At query time a boolean mask over the selected document ids restricts both rankings, so toggling a resource costs one `UPDATE` and never triggers re-indexing.
- The two rankings are fused with Reciprocal Rank Fusion and diversified with MMR before the top 6 chunks go to the LLM.

### 2. System Components

#### Database and storage recommendation
- Current prototype: a single SQLite database for documents, chunks, embeddings, and sessions/messages.
- Production recommendation:
  - PostgreSQL for metadata and access control.
  - Dedicated vector store (PgVector, Qdrant, or Milvus) for high-cardinality retrieval.
  - Object storage for source files (S3-compatible or on-prem blob/NAS).

#### Authentication and session management
- Prototype includes session persistence (`sessions`, `messages` tables).
- For internal production:
  - SSO via OIDC/SAML (Azure AD/Okta).
  - RBAC on knowledge spaces and documents.
  - Per-user session and audit logging for compliance.
  - Access tokens validated at API gateway and propagated as user identity claims.

### 3. AI Strategy

#### Recommended LLMs and routing
- Tiered strategy:
  - Retrieval and embedding: `all-MiniLM-L6-v2` for low-cost semantic recall.
  - Helper tasks: `llama3.2` (3B) rewrites follow-up questions into standalone search queries and names chats.
  - Generation: `llama3.1` (8B) hosted locally by Ollama writes grounded answers (streamed).
  - Future router: send only difficult queries to a larger model.
- This balances quality and cost.

#### Prompt/system instruction strategy for strict citations
- System prompt enforces:
  - use only provided context
  - return NOT_FOUND if evidence is missing
  - cite every factual sentence with the number of its source, `[n]`
- The citation engine parses the `[n]` markers, drops numbers that don't exist, strips any source list the model adds by itself, and picks the best supporting sentence inside each cited chunk as the direct quote, together with its page / tab+row / section.

#### Handling missing answers
- Retrieval gate: if the best chunk's cosine similarity is under 0.28 *and* it matches less than half of the query keywords, the API returns a not-found response **without calling the LLM** (no tokens spent).
- If the LLM itself answers `NOT_FOUND`, the streamed tokens are held back and replaced by the not-found message.
- The assistant explicitly states answer was not found in selected resources.
- No hallucinated content path is allowed.

### 4. Cost and Scaling

#### How token waste is minimized
- Candidate filtering by selected resources reduces context size before prompt construction.
- Top-K retrieval truncates prompt context to the most relevant chunks.
- Embeddings are computed at ingest time and reused across queries.
- The local Ollama model is called only after retrieval narrows the prompt to grounded evidence.

#### Scaling from 40 to 4,000 documents
- Move from SQLite to PostgreSQL + vector extension/service.
- Background workers for asynchronous ingestion and embedding jobs.
- Sharded or partitioned vector indexes by tenant/project.
- Cache query embeddings and top retrieval sets for repeated intents.
- Add monitoring for retrieval latency, miss rate, and citation correctness.

## Prototype Coverage vs Requirement
- Supports ingestion of PDF, DOCX, XLSX, and URL.
- Supports max 40 documents.
- Supports select and unselect from sidebar UI.
- Grounds answers on selected resources only.
- Returns direct quotes with location metadata.
- Provides web-based custom chat interface with sidebar document management.
- Uses SQLite as a single database for metadata, embeddings (float32 BLOBs), and session state.
- Hybrid retrieval (BM25 + dense, RRF, MMR), streaming answers, Interview prep and Summarize modes.
- Automated tests in `tests/` (parsers, citation mapping, retrieval filtering, API, streaming).
- Includes architecture + design deliverables.
