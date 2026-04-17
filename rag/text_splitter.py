"""
text_splitter.py
----------------
Splits raw document text into overlapping chunks so that:
  - Each chunk fits inside the embedding model's context window.
  - Overlap preserves sentence continuity at chunk boundaries.

Each chunk is returned as a dict:
    {
        "content":    str,   # the chunk text
        "source":     str,   # originating file path
        "filename":   str,   # originating filename
        "chunk_index": int,  # position within the document
    }
"""

from typing import List, Dict
from config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(
    documents: List[Dict[str, str]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Dict]:
    """
    Split each document in *documents* into fixed-size character chunks
    with *chunk_overlap* characters of overlap between adjacent chunks.

    Returns a flat list of chunk dicts (see module docstring).
    """
    chunks: List[Dict] = []

    for doc in documents:
        text = doc["content"]
        start = 0
        index = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append({
                    "content":     chunk_text,
                    "source":      doc["source"],
                    "filename":    doc["filename"],
                    "chunk_index": index,
                })
                index += 1

            # Move forward by (chunk_size - overlap) so next chunk shares
            # the last *chunk_overlap* characters with this one.
            start += chunk_size - chunk_overlap

    print(f"[TextSplitter] Created {len(chunks)} chunks from {len(documents)} document(s).")
    return chunks
