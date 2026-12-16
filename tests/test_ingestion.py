from pathlib import Path

import pytest

from app.ingestion import IngestionError, chunk_text, parse_file, parse_html, validate_url


def test_chunk_text_respects_size_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    # sentence aligned: no chunk starts mid-word
    assert all(c.startswith("Sentence") for c in chunks)
    # overlap: consecutive chunks share at least one sentence
    assert any(chunks[1].startswith(s) for s in chunks[0].split(". ")[-2:])


def test_chunk_text_never_drops_text():
    text = "Alpha. " + "x" * 2500 + " Omega."
    joined = " ".join(chunk_text(text, chunk_size=500, overlap=0))
    assert "Alpha." in joined and "Omega." in joined


def test_pdf_pages_map_to_locations(tmp_docs):
    parsed = parse_file("pdf", tmp_docs["pdf"])
    locs = {c["location_value"] for c in parsed.chunks}
    assert locs == {"Page 1", "Page 2"}
    page2 = next(c for c in parsed.chunks if c["location_value"] == "Page 2")
    assert "refund window is 30 days" in page2["text"]


def test_docx_tables_stay_in_their_section(tmp_docs):
    parsed = parse_file("docx", tmp_docs["docx"])
    by_loc = {c["location_value"]: c["text"] for c in parsed.chunks}
    assert "Section: Leave Policy" in by_loc
    assert "150 USD" in by_loc["Section: Expenses"]  # table belongs to Expenses, not the last section
    assert "Hotel per night" not in by_loc["Section: Security"]


def test_xlsx_rows_include_headers(tmp_docs):
    parsed = parse_file("xlsx", tmp_docs["xlsx"])
    row = next(c for c in parsed.chunks if c["location_value"] == "Tab: Products, Row: 3")
    assert "SKU: B-200" in row["text"] and "Price: 120" in row["text"]


def test_html_strips_boilerplate_and_keeps_sections():
    html = """<html><head><title>Docs</title><script>var x=1</script></head><body>
    <nav>Home | About</nav><main><h1>Install</h1><p>Run pip install acme.</p>
    <h2>Configure</h2><p>Set ACME_KEY in your env.</p></main><footer>(c) 2026</footer></body></html>"""
    parsed = parse_html(html, "https://example.com")
    by_loc = {c["location_value"]: c["text"] for c in parsed.chunks}
    assert by_loc["Section: Install"] == "Run pip install acme."
    assert "ACME_KEY" in by_loc["Section: Configure"]
    assert not any("Home | About" in t or "var x" in t for t in by_loc.values())


def test_validate_url():
    assert validate_url("example.com/page") == "https://example.com/page"
    with pytest.raises(IngestionError):
        validate_url("ftp://example.com")
    with pytest.raises(IngestionError):
        validate_url("not a url")


def test_empty_file_raises(tmp_path: Path):
    p = tmp_path / "empty.txt"
    p.write_text("   \n  ")
    with pytest.raises(IngestionError):
        parse_file("txt", p)


def test_rapidocr_output_is_rebuilt_in_reading_order(monkeypatch):
    import app.ingestion as ing

    # boxes: (x, y) corners; two words on line 1 given out of order, one low-confidence junk item
    def box(x, y, w=50, h=20):
        return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]

    fake = lambda img: ([
        [box(120, 10), "Tree", 0.98],
        [box(10, 12), "Decision", 0.97],
        [box(10, 60), "Gini = 1 - sum p^2", 0.95],
        [box(300, 300), "@@", 0.2],
    ], 0.1)
    monkeypatch.setattr(ing, "_rapid_engine", fake)
    assert ing._rapidocr(b"img") == "Decision Tree\nGini = 1 - sum p^2"
