"""Minimal reusable document loader from Milestone 1."""
from pathlib import Path

def read_file(filepath: str) -> dict:
    path = Path(filepath)
    try:
        if not path.is_file():
            return {"success": False, "error": "File not found"}
        ext = path.suffix.lower()
        if ext in (".md", ".txt"):
            text = path.read_text(encoding="utf-8")
        elif ext == ".pdf":
            from pypdf import PdfReader
            text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
        elif ext == ".docx":
            from docx import Document
            doc = Document(str(path))
            parts = [p.text for p in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text for c in row.cells))
            text = "\n".join(parts)
        else:
            return {"success": False, "error": "Unsupported format"}
        return {"success": True, "content": text, "metadata": {"filename": path.name, "size_bytes": path.stat().st_size}}
    except Exception as exc:
        return {"success": False, "error": str(exc)}
