"""
document_loader.py
------------------
Loads documents from the data directory.
Supported formats: PDF, TXT, MD.

Each loaded document is returned as a dict:
    {
        "content": str,       # full text of the document
        "source":  str,       # file path
        "filename": str,      # just the filename
    }
"""

from pathlib import Path
from typing import List, Dict


def _load_pdf(path: str) -> str:
    """Extract plain text from a PDF file page by page."""
    from pypdf import PdfReader

    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def _load_text(path: str) -> str:
    """Read a plain-text or markdown file."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# Maps file extension → loader function
_LOADERS = {
    ".pdf": _load_pdf,
    ".txt": _load_text,
    ".md":  _load_text,
}


# Files that exist in data/ for documentation purposes, not as knowledge sources.
# They are excluded from loading, chunking, embedding, and entity extraction.
_SKIP_FILENAMES = {
    "README.md",
    "README.txt",
    "plant_diseases.txt",   # index/list file, not a knowledge article
}


def load_documents(data_dir: str) -> List[Dict[str, str]]:
    """
    Walk *data_dir* and load every supported knowledge file.

    Returns a list of document dicts (see module docstring).
    Skips documentation/meta files (README, etc.) and files that cannot be read.
    """
    documents: List[Dict[str, str]] = []
    data_path = Path(data_dir)

    if not data_path.exists():
        print(f"[DocumentLoader] Directory '{data_dir}' does not exist.")
        return documents

    for file_path in sorted(data_path.rglob("*")):
        if not file_path.is_file():
            continue

        if file_path.name in _SKIP_FILENAMES:
            continue  # documentation file, not a knowledge source

        ext = file_path.suffix.lower()
        loader = _LOADERS.get(ext)
        if loader is None:
            continue  # unsupported format

        try:
            content = loader(str(file_path))
            if content.strip():
                documents.append({
                    "content":  content,
                    "source":   str(file_path),
                    "filename": file_path.name,
                })
                print(f"[DocumentLoader] Loaded: {file_path.name}")
        except Exception as exc:
            print(f"[DocumentLoader] Warning – could not read {file_path.name}: {exc}")

    print(f"[DocumentLoader] Total documents loaded: {len(documents)}")
    return documents
