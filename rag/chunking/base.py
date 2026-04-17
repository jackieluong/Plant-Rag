"""
base.py
-------
Abstract interface every chunking strategy must implement.

Contract
--------
- split(documents) receives a list of document dicts and returns a flat
  list of chunk dicts.
- All chunk dicts must have the same four keys so the rest of the pipeline
  (embeddings, vector_store) never needs to know which strategy was used.

Adding a new strategy
---------------------
1. Create rag/chunking/<name>.py subclassing BaseChunker.
2. Implement split() and the `strategy` property.
3. Add one if-branch in factory.py.
"""

from abc import ABC, abstractmethod
from typing import List, Dict


class BaseChunker(ABC):
    """Common interface for all text-splitting strategies."""

    @abstractmethod
    def split(self, documents: List[Dict[str, str]]) -> List[Dict]:
        """
        Split *documents* into chunks.

        Parameters
        ----------
        documents:
            List of dicts with keys: content, source, filename.

        Returns
        -------
        List of chunk dicts, each with keys:
            content      str   — the chunk text
            source       str   — originating file path
            filename     str   — originating filename
            chunk_index  int   — position within the source document
        """

    @property
    @abstractmethod
    def strategy(self) -> str:
        """Human-readable strategy name, e.g. 'fixed_size', 'recursive'."""

    # ------------------------------------------------------------------
    # Shared helper — builds a chunk dict with consistent structure
    # ------------------------------------------------------------------

    @staticmethod
    def _make_chunk(
        text: str,
        source: str,
        filename: str,
        index: int,
    ) -> Dict:
        return {
            "content":     text.strip(),
            "source":      source,
            "filename":    filename,
            "chunk_index": index,
        }
