"""Test setup: isolated data dir + helpers that build sample documents."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# Must happen before the app is imported so it uses a throwaway database.
_TMP = tempfile.mkdtemp(prefix="ka-tests-")
os.environ["KA_DATA_DIR"] = _TMP
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Write a minimal valid PDF with one line of Helvetica text per page."""
    objs: list[bytes] = []
    n_pages = len(pages)
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(n_pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    font_id = 3 + n_pages * 2
    for i, text in enumerate(pages):
        content_id = 4 + i * 2
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 11 Tf 50 740 Td ({safe}) Tj ET".encode()
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


def make_docx(path: Path) -> Path:
    from docx import Document

    d = Document()
    d.add_heading("Leave Policy", level=1)
    d.add_paragraph("Employees receive 24 days of paid annual leave per calendar year.")
    d.add_heading("Expenses", level=1)
    d.add_paragraph("Travel must be booked through the internal portal.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Item", "Limit"
    t.cell(1, 0).text, t.cell(1, 1).text = "Hotel per night", "150 USD"
    d.add_heading("Security", level=1)
    d.add_paragraph("Laptops must use full-disk encryption.")
    d.save(path)
    return path


def make_xlsx(path: Path) -> Path:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Products"
    ws.append(["SKU", "Name", "Price"])
    ws.append(["A-100", "Widget Pro", 49.5])
    ws.append(["B-200", "Gadget Max", 120])
    wb.save(path)
    return path


@pytest.fixture
def tmp_docs(tmp_path: Path) -> dict[str, Path]:
    return {
        "pdf": make_pdf(tmp_path / "handbook.pdf", ["Welcome to Acme Corp onboarding.", "The refund window is 30 days from purchase."]),
        "docx": make_docx(tmp_path / "policy.docx"),
        "xlsx": make_xlsx(tmp_path / "catalog.xlsx"),
    }
