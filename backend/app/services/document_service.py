import hashlib
import re
from pathlib import Path
import fitz
from ..config import settings


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_pdf(path: Path) -> tuple[str, list[str], list[str]]:
    pages, warnings = [], []
    with fitz.open(path) as pdf:
        for index, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if len(text) < 80:
                warnings.append(f"Page {index} has insufficient extracted text and may require OCR.")
            pages.append(text)
    return "\n\n".join(f"[PAGE {i}] {text}" for i, text in enumerate(pages, start=1)), pages, warnings


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\bsec(?:tion)?\s*\.\s*(\d+)", r"Section \1", text, flags=re.I)
    return text.strip()


def detect_section(text: str) -> str:
    patterns = [
        ("facts", r"\bfacts?\b"),
        ("appellant_arguments", r"\bappellant(?:'?s)? arguments?\b"),
        ("respondent_arguments", r"\brespondent(?:'?s)? arguments?\b"),
        ("issues", r"\b(questions? (before|for) (the )?(court|this court)|issues?)\b"),
        ("statutory_provisions", r"\b(statutory provisions?|articles?|sections?)\b"),
        ("court_reasoning", r"\b(court'?s? reasoning|analysis|consideration|held)\b"),
        ("final_judgment", r"\b(order|judgment|disposed of|allowed|dismissed)\b"),
    ]
    lower = text.lower()
    for section, pattern in patterns:
        if re.search(pattern, lower):
            return section
    return "unknown"


def segment_text(document_id: str, text: str, chunk_size: int | None = None, overlap: int | None = None):
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    paragraphs = re.split(r"\n\s*\n", text)
    chunks, char_pos = [], 0
    buffer = ""
    index = 0
    for paragraph in paragraphs:
        if len((buffer + "\n\n" + paragraph).split()) > chunk_size and buffer:
            char_start = char_pos - len(buffer)
            chunk = {
                "document_id": document_id,
                "chunk_index": index,
                "section_type": detect_section(buffer),
                "content": buffer.strip(),
                "page_start": text[:char_start].count("[PAGE ") + 1,
                "page_end": text[:char_start + len(buffer)].count("[PAGE ") + 1,
                "char_start": max(char_start, 0),
                "char_end": char_start + len(buffer),
                "token_count": len(buffer.split()),
            }
            chunks.append(chunk)
            words = buffer.split()
            buffer = " ".join(words[-overlap:] if len(words) > overlap else words) + "\n\n" + paragraph
            char_pos += len(paragraph) + 2
            index += 1
        else:
            buffer = (buffer + "\n\n" + paragraph).strip()
            char_pos += len(paragraph) + 2
    if buffer.strip():
        chunks.append({
            "document_id": document_id,
            "chunk_index": index,
            "section_type": detect_section(buffer),
            "content": buffer.strip(),
            "page_start": 1,
            "page_end": max(1, text.count("[PAGE ")),
            "char_start": max(0, len(text) - len(buffer)),
            "char_end": len(text),
            "token_count": len(buffer.split()),
        })
    return chunks
