import io
from pathlib import Path


def load_pages(name: str, data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text). Only PDFs have real page numbers."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [(n, p.extract_text() or "") for n, p in enumerate(reader.pages, 1)]
    if suffix == ".docx":
        from docx import Document
        return [(1, "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs))]
    if suffix in {".txt", ".md"}:
        return [(1, data.decode("utf-8", errors="replace"))]
    raise ValueError(f"Unsupported file type: {suffix}")
