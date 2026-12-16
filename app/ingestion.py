"""Parsing + chunking.

Every parser turns a source into *blocks*: a piece of text plus the physical
location it came from (PDF page, Excel tab/row, Word/web section). Blocks are
then split into overlapping, sentence-aligned chunks. A chunk never crosses a
location boundary, so every citation maps back to exactly one page, row or
section.
"""

from __future__ import annotations

import csv
import logging
import io
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from pypdf import PdfReader

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_XLSX_ROWS_PER_SHEET, OCR_MODEL, OLLAMA_BASE_URL

try:  # optional OCR fallback for scanned PDFs
    from pdf2image import convert_from_path  # type: ignore
    import pytesseract  # type: ignore

    _OCR_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    convert_from_path = None  # type: ignore[assignment]
    pytesseract = None  # type: ignore[assignment]
    _OCR_AVAILABLE = False


log = logging.getLogger(__name__)


class IngestionError(Exception):
    """Raised when a source cannot be parsed into any usable text."""


@dataclass
class Block:
    text: str
    location_type: str  # page | tab_row | section | line
    location_value: str  # human readable, e.g. "Page 3", "Tab: Sales, Row: 12"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedSource:
    title: str | None
    chunks: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_BULLET_RE = re.compile(r"\s*[\uf0b7\uf0a7\uf076\uf0d8\uf0fc\uf06c\u25cf\u25aa\u25e6\u2022\u2023\u2043]\s*")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9•\-])|\s+(?=• )|\n+")


def normalize_whitespace(text: str) -> str:
    # NFKC folds full-width / compatibility chars (common in OCR output, e.g. "？" "（")
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\x00", " ").replace(" ", " ")
    # PDF bullet glyphs (Symbol/Wingdings private-use chars) -> real bullets on
    # their own line, so each bullet becomes its own quotable sentence.
    text = _BULLET_RE.sub("\n• ", text)
    # Keep paragraph breaks (useful as sentence boundaries), squash the rest.
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p and p.strip()]
    return parts


def _hard_wrap(sentence: str, size: int) -> list[str]:
    """Split a very long 'sentence' (tables, minified text) on word boundaries."""
    words = sentence.split()
    out: list[str] = []
    cur: list[str] = []
    length = 0
    for w in words:
        if length + len(w) + 1 > size and cur:
            out.append(" ".join(cur))
            cur, length = [], 0
        cur.append(w)
        length += len(w) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sentence-aligned sliding window. Never cuts a word in half; the overlap
    is made of whole trailing sentences from the previous chunk."""
    text = normalize_whitespace(text)
    if not text:
        return []

    sentences: list[str] = []
    for s in split_sentences(text):
        sentences.extend(_hard_wrap(s, chunk_size) if len(s) > chunk_size else [s])

    chunks: list[str] = []
    current: list[str] = []
    cur_len = 0
    for sent in sentences:
        if current and cur_len + len(sent) + 1 > chunk_size:
            chunks.append(" ".join(current))
            # carry whole sentences into the next chunk as overlap
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                if carry_len + len(prev) + 1 > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev) + 1
            current, cur_len = carry, carry_len
        current.append(sent)
        cur_len += len(sent) + 1
    if current:
        last = " ".join(current)
        # avoid emitting a final chunk that is only overlap from the previous one
        if not chunks or not chunks[-1].endswith(last):
            chunks.append(last)
    return chunks


_HANDLE_RE = re.compile(r"@\w[\w.]*")


def block_title(block: Block) -> str | None:
    """Human title for a block: the section name, or for a PDF page its first
    meaningful line (e.g. "SUPPORT VECTOR MACHINE (SVM)"). Attached to every
    chunk of the block so a chunk from the middle of a page still 'knows'
    what the page is about (contextual chunk headers)."""
    if block.location_type == "section":
        return str(block.metadata.get("section") or "") or None
    if block.location_type != "page":
        return None  # spreadsheet rows are already self-describing
    for line in normalize_whitespace(block.text).splitlines()[:6]:
        line = _HANDLE_RE.sub("", line).strip(" -|·•:")
        if len(re.sub(r"[^A-Za-z]", "", line)) >= 4:
            return line[:90]
    return None


def blocks_to_chunks(blocks: Iterable[Block]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for block in blocks:
        pieces = chunk_text(block.text)
        title = block_title(block)
        for i, piece in enumerate(pieces):
            # text used for embeddings/keyword search gets the title prepended
            embed_text = f"{title}\n{piece}" if title and not piece.startswith(title) else piece
            rows.append(
                {
                    "text": piece,
                    "quote_text": piece,
                    "embed_text": embed_text,
                    "location_type": block.location_type,
                    "location_value": block.location_value,
                    "metadata": {**block.metadata, "part": i + 1, "parts": len(pieces), "title": title},
                }
            )
    return rows


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------


def _ocr_pdf_pages(file_path: Path) -> list[str]:
    if not _OCR_AVAILABLE:
        return []
    try:
        images = convert_from_path(str(file_path), dpi=200)  # type: ignore[misc]
    except Exception:
        return []
    texts: list[str] = []
    for image in images:
        try:
            texts.append(pytesseract.image_to_string(image) or "")  # type: ignore[union-attr]
        except Exception:
            texts.append("")
    return texts


VISION_OCR_PROMPT = (
    "You are an OCR engine. Copy every word that is visibly printed in this image, in reading order "
    "(left to right, top to bottom). Copy text exactly; do not guess words you cannot read, do not add items "
    "that are not printed, do not describe the image, and do not add notes. Output only the copied text."
)

# Vision models that are reliable at OCR. llava is deliberately excluded: it
# invents text on dense pages, which would poison a "no hallucination" index.
OCR_CAPABLE_MODELS = ("qwen2.5vl", "qwen2.5-vl", "qwen3-vl", "minicpm-v", "llama3.2-vision", "granite3.2-vision", "gemma3")


def _page_image_bytes(page: Any) -> bytes | None:
    """Largest embedded image on a PDF page, re-encoded as a JPEG of at most
    1344 px (scanned PDFs store each page as one image; no Poppler needed)."""
    try:
        images = list(page.images)
    except Exception:
        return None
    best = None
    best_area = 0
    for im in images:
        try:
            pil = im.image
            if pil is not None and pil.size[0] * pil.size[1] > best_area:
                best, best_area = pil, pil.size[0] * pil.size[1]
        except Exception:
            continue
    if best is None or best_area < 200 * 200:
        return None
    img = best.convert("RGB")
    img.thumbnail((1344, 1344))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


_rapid_engine: Any = None


def _rapidocr(image: bytes) -> str | None:
    """OCR with RapidOCR (pip install rapidocr_onnxruntime) if installed.
    Returns None when the package is not available."""
    global _rapid_engine
    try:
        if _rapid_engine is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            _rapid_engine = RapidOCR()
    except Exception:
        return None
    result, _ = _rapid_engine(image)
    if not result:
        return ""
    # result: [[box(4 points), text, score], ...] -> rebuild lines in reading order
    items = []
    for box, text, score in result:
        if float(score) < 0.5 or not str(text).strip():
            continue
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        items.append((min(ys), max(ys), min(xs), str(text).strip()))
    items.sort(key=lambda t: (t[0], t[2]))
    lines: list[list[tuple[float, float, float, str]]] = []
    for it in items:
        if lines:
            last = lines[-1]
            top, bottom = min(t[0] for t in last), max(t[1] for t in last)
            if it[0] < (top + bottom) / 2:  # vertically overlaps the current line
                last.append(it)
                continue
        lines.append([it])
    return "\n".join(" ".join(t[3] for t in sorted(line, key=lambda t: t[2])) for line in lines)


def _pick_ocr_model() -> str | None:
    """KA_OCR_MODEL if set, else the first installed OCR-capable vision model."""
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=4)
        installed = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return None
    if OCR_MODEL:
        return next((m for m in installed if m == OCR_MODEL or m.split(":")[0] == OCR_MODEL), None)
    for want in OCR_CAPABLE_MODELS:
        for m in installed:
            if m.startswith(want):
                return m
    return None


def _vision_ocr(image: bytes, model: str) -> str:
    """OCR one page with a local Ollama vision model."""
    import base64

    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": model,
            "stream": False,
            "keep_alive": "5m",
            "options": {"temperature": 0, "num_predict": 1500},
            "messages": [{"role": "user", "content": VISION_OCR_PROMPT, "images": [base64.b64encode(image).decode()]}],
        },
        timeout=(5, 300),
    )
    resp.raise_for_status()
    return ((resp.json().get("message") or {}).get("content") or "").strip()


def _ocr_missing_pages(reader: PdfReader, file_path: Path, page_texts: list[str]) -> list[str]:
    """Fill pages that have no text layer: Tesseract if installed, otherwise
    a local Ollama vision model. Returns per-page OCR text ('' if none)."""
    missing = [i for i, t in enumerate(page_texts) if not t.strip()]
    out = [""] * len(page_texts)
    if not missing:
        return out
    if _OCR_AVAILABLE:
        tess = _ocr_pdf_pages(file_path)
        for i in missing:
            if i < len(tess):
                out[i] = tess[i]
        if all(out[i].strip() for i in missing):
            return out
    vision_model: str | None = None
    vision_checked = False
    for i in missing:
        if out[i].strip():
            continue
        img = _page_image_bytes(reader.pages[i])
        if img is None:
            continue
        text = _rapidocr(img)
        if text is None:  # RapidOCR not installed -> try an OCR-capable Ollama vision model
            if not vision_checked:
                vision_model, vision_checked = _pick_ocr_model(), True
            if vision_model is None:
                break
            try:
                text = _vision_ocr(img, vision_model)
            except Exception as exc:
                log.warning("Vision OCR failed on page %d: %s", i + 1, exc)
                break
        out[i] = text
    return out


def parse_pdf(file_path: Path) -> ParsedSource:
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise IngestionError(f"Could not open PDF: {exc}") from exc
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise IngestionError("PDF is password protected") from exc

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            page_texts.append(page.extract_text() or "")
        except Exception:
            page_texts.append("")

    ocr_pages: list[int] = []
    if any(not t.strip() for t in page_texts):
        ocr = _ocr_missing_pages(reader, file_path, page_texts)
        for i, t in enumerate(ocr):
            if t.strip():
                page_texts[i] = t
                ocr_pages.append(i + 1)

    blocks = [
        Block(text, "page", f"Page {i}", {"page": i, "ocr": i in ocr_pages})
        for i, text in enumerate(page_texts, start=1)
        if text.strip()
    ]
    title = None
    try:
        title = (reader.metadata or {}).get("/Title") or None
    except Exception:
        pass
    return ParsedSource(title=str(title) if title else None, chunks=blocks_to_chunks(blocks))


# ---------------------------------------------------------------------------
# Word (.docx) - walk the body in document order so tables stay in the
# section they actually appear in.
# ---------------------------------------------------------------------------


def _iter_docx_body(doc: Any) -> Iterable[Paragraph | Table]:
    body = doc.element.body
    for child in body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, doc)
        elif tag == "tbl":
            yield Table(child, doc)


def _is_heading(p: Paragraph) -> bool:
    style = (p.style.name if p.style is not None else "") or ""
    style = style.lower()
    return style.startswith("heading") or style == "title"


def parse_docx(file_path: Path) -> ParsedSource:
    try:
        doc = DocxDocument(str(file_path))
    except Exception as exc:
        raise IngestionError(f"Could not open Word document: {exc}") from exc

    blocks: list[Block] = []
    heading = "Introduction"
    buffer: list[str] = []
    title: str | None = None
    table_no = 0

    def flush() -> None:
        if buffer:
            blocks.append(Block("\n".join(buffer), "section", f"Section: {heading}", {"section": heading}))
            buffer.clear()

    for item in _iter_docx_body(doc):
        if isinstance(item, Paragraph):
            value = item.text.strip()
            if not value:
                continue
            if _is_heading(item):
                flush()
                heading = value[:120]
                title = title or value
            else:
                buffer.append(value)
        else:
            table_no += 1
            rows = item.rows
            header: list[str] = []
            for r_idx, row in enumerate(rows, start=1):
                cells: list[str] = []
                seen: set[int] = set()
                for cell in row.cells:  # merged cells repeat; de-duplicate
                    if id(cell._tc) in seen:
                        continue
                    seen.add(id(cell._tc))
                    cells.append(cell.text.strip())
                if not any(cells):
                    continue
                if r_idx == 1:
                    header = cells
                    buffer.append(f"Table {table_no}: " + " | ".join(c for c in cells if c))
                    continue
                if header and len(header) == len(cells):
                    pairs = [f"{h}: {c}" for h, c in zip(header, cells) if c]
                    buffer.append(f"Table {table_no}, row {r_idx}: " + "; ".join(pairs))
                else:
                    buffer.append(f"Table {table_no}, row {r_idx}: " + " | ".join(c for c in cells if c))
    flush()

    if not blocks:
        raise IngestionError("The Word document contains no readable text")
    return ParsedSource(title=title, chunks=blocks_to_chunks(blocks))


# ---------------------------------------------------------------------------
# Spreadsheets - each data row becomes one self-describing chunk
# ("Column: value; Column: value") so the model sees the header context.
# ---------------------------------------------------------------------------


def _fmt_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def _rows_to_chunks(sheet_name: str, rows: Iterable[tuple[Any, ...]], file_label: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    header: list[str] | None = None
    data_rows = 0
    for row_idx, row in enumerate(rows, start=1):
        cells = [_fmt_cell(v) for v in row]
        if not any(cells):
            continue
        if header is None:
            header = [c or f"Column {i + 1}" for i, c in enumerate(cells)]
            # The header row is also indexed so "what columns exist" works.
            text = f"{file_label} '{sheet_name}' columns: " + ", ".join(h for h in header)
        else:
            data_rows += 1
            if data_rows > MAX_XLSX_ROWS_PER_SHEET:
                break
            pairs = []
            for i, c in enumerate(cells):
                if not c:
                    continue
                name = header[i] if i < len(header) else f"Column {i + 1}"
                pairs.append(f"{name}: {c}")
            text = f"{file_label} '{sheet_name}', row {row_idx} - " + "; ".join(pairs)
        out.append(
            {
                "text": text,
                "quote_text": text,
                "location_type": "tab_row",
                "location_value": f"Tab: {sheet_name}, Row: {row_idx}",
                "metadata": {"sheet": sheet_name, "row": row_idx},
            }
        )
    return out


def parse_xlsx(file_path: Path) -> ParsedSource:
    try:
        wb = load_workbook(str(file_path), data_only=True, read_only=True)
    except Exception as exc:
        raise IngestionError(f"Could not open Excel file: {exc}") from exc
    chunks: list[dict[str, Any]] = []
    try:
        for sheet in wb.worksheets:
            chunks.extend(_rows_to_chunks(sheet.title, sheet.iter_rows(values_only=True), "Sheet"))
    finally:
        wb.close()
    return ParsedSource(title=None, chunks=chunks)


def parse_csv(file_path: Path) -> ParsedSource:
    raw = file_path.read_bytes()
    text = _decode(raw)
    try:
        dialect = csv.Sniffer().sniff(text[:4096])
    except csv.Error:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    return ParsedSource(title=None, chunks=_rows_to_chunks(file_path.stem, (tuple(r) for r in reader), "Table"))


# ---------------------------------------------------------------------------
# Plain text / Markdown - sections by markdown headings
# ---------------------------------------------------------------------------


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def parse_text(file_path: Path) -> ParsedSource:
    text = _decode(file_path.read_bytes())
    blocks: list[Block] = []
    heading = "Introduction"
    buffer: list[str] = []
    title: str | None = None

    def flush() -> None:
        if "".join(buffer).strip():
            blocks.append(Block("\n".join(buffer), "section", f"Section: {heading}", {"section": heading}))
        buffer.clear()

    for line in text.splitlines():
        m = re.match(r"^\s{0,3}(#{1,6})\s+(.*)$", line)
        if m:
            flush()
            heading = m.group(2).strip()[:120] or heading
            title = title or heading
        else:
            buffer.append(line)
    flush()
    if not blocks:
        raise IngestionError("The file is empty")
    return ParsedSource(title=title, chunks=blocks_to_chunks(blocks))


# ---------------------------------------------------------------------------
# Web pages
# ---------------------------------------------------------------------------

_USER_AGENT = "Mozilla/5.0 (KnowledgeAssistant; +local RAG prototype)"
_BOILERPLATE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe"]


def validate_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url, re.I):
        url = "https://" + url
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if parsed.scheme not in {"http", "https"} or not host or ("." not in host and host != "localhost"):
        raise IngestionError("Please enter a valid http(s) URL")
    return url


def fetch_url(url: str) -> tuple[str, bytes, str]:
    """Returns (final_url, body, content_type)."""
    try:
        resp = requests.get(url, timeout=20, headers={"User-Agent": _USER_AGENT}, allow_redirects=True)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise IngestionError(f"Could not fetch URL: {exc}") from exc
    return resp.url, resp.content, resp.headers.get("Content-Type", "").lower()


def parse_html(html: str, url: str) -> ParsedSource:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else None
    for tag in soup(_BOILERPLATE_TAGS):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup

    blocks: list[Block] = []
    heading = title or "Page"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            blocks.append(Block("\n".join(buffer), "section", f"Section: {heading}", {"section": heading, "url": url}))
            buffer.clear()

    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "td", "dd", "dt"]):
        # skip elements nested in another collected element (e.g. <p> inside <li>)
        if el.find_parent(["li", "blockquote", "td", "dd"]) and el.name not in {"h1", "h2", "h3", "h4"}:
            continue
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if el.name in {"h1", "h2", "h3", "h4"}:
            flush()
            heading = text[:120]
        else:
            buffer.append(text)
    flush()

    if not blocks:  # fall back to all visible text
        text = root.get_text("\n", strip=True)
        if text:
            blocks.append(Block(text, "section", f"Section: {heading}", {"section": heading, "url": url}))
    if not blocks:
        raise IngestionError("No readable text found at that URL")
    return ParsedSource(title=title, chunks=blocks_to_chunks(blocks))


def parse_url(url: str, save_pdf_to: Path | None = None) -> ParsedSource:
    final_url, body, ctype = fetch_url(url)
    if "pdf" in ctype or final_url.lower().endswith(".pdf"):
        if save_pdf_to is None:
            raise IngestionError("URL points to a PDF but no storage path was provided")
        save_pdf_to.write_bytes(body)
        return parse_pdf(save_pdf_to)
    if ctype and not any(t in ctype for t in ("html", "text", "xml")):
        raise IngestionError(f"Unsupported content type at URL: {ctype}")
    return parse_html(_decode(body), final_url)


# ---------------------------------------------------------------------------


_PARSERS = {
    "pdf": parse_pdf,
    "docx": parse_docx,
    "xlsx": parse_xlsx,
    "csv": parse_csv,
    "txt": parse_text,
    "md": parse_text,
}


def parse_file(source_type: str, path: Path) -> ParsedSource:
    parser = _PARSERS.get(source_type)
    if parser is None:
        raise IngestionError(f"Unsupported file type: {source_type}")
    parsed = parser(path)
    if not parsed.chunks:
        raise IngestionError(
            "No text could be extracted - this looks like a scanned/image PDF. Enable OCR with "
            "`pip install rapidocr_onnxruntime` (or `ollama pull qwen2.5vl:3b`), then click retry."
        )
    return parsed
