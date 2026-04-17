"""
embeddings.py
-------------
Thin wrapper around a sentence-transformers model.

sentence-transformers runs fully locally — no API key required.
The model is downloaded once and cached by HuggingFace on first use.

Model choice: 'all-MiniLM-L6-v2'
  - Small (80 MB), fast, good semantic similarity quality.
  - Produces 384-dimensional vectors.
"""

from typing import List
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL


class EmbeddingModel:
    """Wraps a SentenceTransformer for easy encode calls."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        print(f"[EmbeddingModel] Loading '{model_name}' …")
        self._model = SentenceTransformer(model_name)
        print("[EmbeddingModel] Ready.")

    def encode(self, texts: List[str]) -> List[List[float]]:
        """
        Encode a list of strings into embedding vectors.

        Returns a list of float lists (one per input string).
        ChromaDB expects plain Python lists, not numpy arrays,
        so we call .tolist() on the result.
        """
        vectors = self._model.encode(texts, show_progress_bar=False)
        return vectors.tolist()

    def encode_single(self, text: str) -> List[float]:
        """Convenience helper for a single string."""
        return self.encode([text])[0]
