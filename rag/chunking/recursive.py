"""
recursive.py
------------
Recursive character-based chunking using LangChain's
RecursiveCharacterTextSplitter.

Why LangChain's implementation?
  RecursiveCharacterTextSplitter is the industry standard for this strategy.
  It is battle-tested, handles edge cases, and is available as a lightweight
  standalone package (langchain-text-splitters) with no LangChain core needed.

Split hierarchy (tries each separator in order until chunk fits max_size):
  1. \n==  — Wikipedia section headers  (== Symptoms ==)
  2. \n##  — Markdown headers           (## Treatment)
  3. \n\n  — paragraph break
  4. \n    — line break
  5. .     — sentence boundary
  6. " "   — word boundary
  7. ""    — character-level fallback

Best for: structured Wikipedia-style articles with clear section headers.
This is the recommended default strategy for this project.
"""

from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.chunking.base import BaseChunker
from config import CHUNK_SIZE, CHUNK_OVERLAP


class RecursiveChunker(BaseChunker):

    def __init__(
        self,
        max_size: int = CHUNK_SIZE,
        overlap:  int = CHUNK_OVERLAP,
    ) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_size,
            chunk_overlap=overlap,
            separators=["\n==", "\n##", "\n\n", "\n", ".", " ", ""],
            keep_separator=True,
        )

    @property
    def strategy(self) -> str:
        return "recursive"

    def split(self, documents: List[Dict[str, str]]) -> List[Dict]:
        chunks: List[Dict] = []

        for doc in documents:
            pieces = self._splitter.split_text(doc["content"])
            for i, piece in enumerate(pieces):
                if piece.strip():
                    chunks.append(self._make_chunk(
                        piece, doc["source"], doc["filename"], i
                    ))

        print(f"[{self.strategy}] {len(chunks)} chunks from {len(documents)} doc(s).")
        return chunks
