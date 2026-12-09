"""
STEP 1 - DATA INGESTION
=======================
Goal: take a file (PDF, Word, text, markdown) and get plain text out of it.

Every loader returns a "document", which is just a Python dictionary:

    {"source": "my_file.pdf", "text": "all the text of the file ..."}
"""
import io
import re

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = ["pdf", "docx", "txt", "md"]


def read_pdf(file_bytes: bytes) -> str:
    """Read every page of a PDF and join the text of the pages."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def read_docx(file_bytes: bytes) -> str:
    """Read every paragraph of a Word document."""
    doc = DocxDocument(io.BytesIO(file_bytes))
    return "\n\n".join(p.text for p in doc.paragraphs)


def read_text(file_bytes: bytes) -> str:
    """Plain text / markdown: just decode the bytes into a string."""
    return file_bytes.decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    """
    Small clean-up so every chunking strategy starts from the same tidy text:
      - unify line endings
      - remove spaces/tabs at the end of lines
      - collapse 3+ empty lines into one empty line (= a paragraph break)
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(file_name: str, file_bytes: bytes) -> dict:
    """
    Pick the right reader based on the file extension and return a document dict.
    `file_bytes` is the raw content of the file (what Streamlit's uploader gives us).
    """
    extension = file_name.lower().rsplit(".", 1)[-1]

    if extension == "pdf":
        text = read_pdf(file_bytes)
    elif extension == "docx":
        text = read_docx(file_bytes)
    elif extension in ("txt", "md"):
        text = read_text(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: .{extension}  (supported: {SUPPORTED_EXTENSIONS})")

    return {"source": file_name, "text": clean_text(text)}


def load_document_from_path(path) -> dict:
    """Same as load_document, but for a file that is already on disk."""
    with open(path, "rb") as f:
        return load_document(str(path).replace("\\", "/").split("/")[-1], f.read())
