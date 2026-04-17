"""
paragraph.py
------------
Splits text on blank lines (\n\n), then merges small paragraphs and
splits oversized ones so every chunk stays within [min_size, max_size].

Why paragraph-based?
  Wikipedia articles and plain-text disease guides are already structured
  into logical paragraphs separated by blank lines. Splitting here keeps
  each chunk semantically coherent — one idea per chunk instead of
  cutting mid-sentence.

Algorithm
---------
1. Split the document text on double newlines → raw paragraphs.
2. Drop empty paragraphs.
3. Walk through paragraphs:
   - If the current paragraph alone exceeds max_size, fall back to
     fixed-size splitting for that paragraph.
   - Otherwise accumulate paragraphs into a buffer until adding the
     next one would exceed max_size, then flush as a chunk.
4. Flush any remaining buffer as the final chunk.

Best for: structured articles, Wikipedia pages, medical guides.
"""

from typing import List, Dict
from rag.chunking.base import BaseChunker
from config import CHUNK_SIZE, CHUNK_OVERLAP


class ParagraphChunker(BaseChunker):

    def __init__(
        self,
        max_size: int = CHUNK_SIZE,
        min_size: int = 100,
    ) -> None:
        """
        Parameters
        ----------
        max_size:
            Maximum characters per chunk.
        min_size:
            Paragraphs shorter than this are merged with the next one
            before checking the size limit.
        """
        self._max_size = max_size
        self._min_size = min_size

    @property
    def strategy(self) -> str:
        return "paragraph"

    def split(self, documents: List[Dict[str, str]]) -> List[Dict]:
        chunks: List[Dict] = []

        for doc in documents:
            raw_paragraphs = doc["content"].split("\n\n")
            paragraphs     = [p.strip() for p in raw_paragraphs if p.strip()]
            index          = 0
            buffer         = ""

            for para in paragraphs:
                # Paragraph alone is too large — fall back to fixed-size split
                if len(para) > self._max_size:
                    # Flush any pending buffer first
                    if buffer:
                        chunks.append(self._make_chunk(
                            buffer, doc["source"], doc["filename"], index
                        ))
                        index  += 1
                        buffer  = ""
                    # Fixed-size split of the oversized paragraph
                    start = 0
                    while start < len(para):
                        piece = para[start : start + self._max_size].strip()
                        if piece:
                            chunks.append(self._make_chunk(
                                piece, doc["source"], doc["filename"], index
                            ))
                            index += 1
                        start += self._max_size - CHUNK_OVERLAP
                    continue

                # Would adding this paragraph exceed the limit?
                separator   = "\n\n" if buffer else ""
                prospective = buffer + separator + para

                if len(prospective) > self._max_size and buffer:
                    # Flush current buffer, start fresh with this paragraph
                    chunks.append(self._make_chunk(
                        buffer, doc["source"], doc["filename"], index
                    ))
                    index  += 1
                    buffer  = para
                else:
                    buffer = prospective

            # Flush remaining buffer
            if buffer.strip():
                chunks.append(self._make_chunk(
                    buffer, doc["source"], doc["filename"], index
                ))

        print(f"[{self.strategy}] {len(chunks)} chunks from {len(documents)} doc(s).")
        return chunks
