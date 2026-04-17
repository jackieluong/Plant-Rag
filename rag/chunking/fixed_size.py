"""
fixed_size.py
-------------
Splits text into fixed-size character windows with overlap.

This is the simplest strategy — it cuts every N characters regardless
of sentence or paragraph boundaries. Overlap prevents information loss
at chunk edges.

  chunk 0: chars   0 → N
  chunk 1: chars   N-overlap → 2N-overlap
  chunk 2: chars 2(N-overlap) → 3N-overlap
  ...

Best for: quick baseline, homogeneous plain text.
Weakness: may split mid-sentence or mid-topic.
"""

from typing import List, Dict
from rag.chunking.base import BaseChunker
from config import CHUNK_SIZE, CHUNK_OVERLAP


class FixedSizeChunker(BaseChunker):

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self._chunk_size    = chunk_size
        self._chunk_overlap = chunk_overlap

    @property
    def strategy(self) -> str:
        return "fixed_size"

    def split(self, documents: List[Dict[str, str]]) -> List[Dict]:
        chunks: List[Dict] = []
        step = self._chunk_size - self._chunk_overlap

        for doc in documents:
            text  = doc["content"]
            index = 0
            start = 0

            while start < len(text):
                chunk_text = text[start : start + self._chunk_size].strip()
                if chunk_text:
                    chunks.append(self._make_chunk(
                        chunk_text, doc["source"], doc["filename"], index
                    ))
                    index += 1
                start += step

        print(f"[{self.strategy}] {len(chunks)} chunks from {len(documents)} doc(s).")
        return chunks
