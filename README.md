# Knowledge Assistant

Chat with your own documents. Upload a PDF, Word file, Excel sheet or web page and ask questions about it. Every answer shows **exactly where it came from**: the quote and the page, row or section.

Everything runs on your own computer through [Ollama](https://ollama.com). It's free, needs no API keys, and your documents never leave your machine.

![screenshot](SampleOutput.png)

---

## Features

**Documents**
- Upload PDF, Word (.docx), Excel (.xlsx), CSV, TXT and Markdown files
- Add web pages by URL (links to PDFs work too)
- Scanned or image-only PDFs are read with OCR
- Drag and drop several files at once
- Up to 40 documents in the knowledge hub
- Tick or untick documents to choose which ones answers come from
- Failed files show the reason and have a retry button

**Answers**
- Answers come only from your selected documents, never from general knowledge
- If the answer isn't in your documents, it says so instead of guessing
- Every claim has a numbered citation; click it to jump to the source
- Each source shows the exact quote plus its page (PDF), tab and row (Excel) or section (Word / web)
- Answers stream in word by word, and a stop button cancels them

**It understands what you want, with no modes to pick**
- Ask a normal question → a direct answer
- "What is this document about?" → an overview of the whole document
- "Summarize this" / "make notes on X" → revision notes
- "Quiz me" / "interview questions on this" → interview questions with model answers
- Follow-up questions understand the conversation ("what about the second one?")

**App**
- Chat history in the sidebar, with automatic chat titles
- Switch between installed Ollama models from the top bar
- Light and dark theme (follows your system)
- Works on small screens

---

## Setup

You need **Python 3.10+** and **[Ollama](https://ollama.com)**.

```bash
# 1. Install the Python packages
pip install -r requirements.txt

# 2. Download the AI models (one time)
ollama pull llama3.1
ollama pull llama3.2

# 3. Start the app
uvicorn app.main:app --port 8000
```

Then open **http://localhost:8000**.

Make sure the Ollama app is running. The dot under "Knowledge Assistant" in the sidebar turns green when it's connected.

---

## How to use it

1. Drop a file into **Knowledge hub** (or paste a URL).
2. Wait for it to show "… chunks". It's then ready.
3. Type a question, or click one of the suggestions.
4. Click any **[1]**, **[2]** … in the answer to see the exact source.

Untick a document to leave it out of answers. Click **New chat** to start fresh.

---

## How it works (short version)

1. **Read**: each file is turned into text, and each piece remembers its page, row or section.
2. **Split**: text is cut into small overlapping pieces (chunks).
3. **Index**: each chunk is stored with a meaning vector (for similar ideas) and keywords (for exact words).
4. **Search**: your question finds the best chunks using both meaning and keywords.
5. **Answer**: the local AI model writes an answer using only those chunks and cites them.
6. **Cite**: the app finds the exact sentence behind each citation and shows its location.

More detail is in [docs/architecture_and_design.md](docs/architecture_and_design.md).

---

## Project structure

```
app/
  main.py             web server and API
  ingestion.py        reads files and web pages, splits text into chunks, OCR
  retrieval.py        search (meaning + keywords)
  llm.py              talks to Ollama, prompts, intent detection
  citation_engine.py  builds citations with exact quotes and locations
  models.py           database (SQLite)
  config.py           settings
  static/, templates/ the web interface
tests/                automated tests (run with: pytest)
docs/                 architecture diagram and design notes
```
