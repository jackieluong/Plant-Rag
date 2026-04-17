"""
factory.py
----------
Creates the right chunker based on the CHUNKING_STRATEGY config value.

This is the only place that imports concrete chunker classes.
Everything else (main.py, vector_store) just calls create_chunker()
and receives a BaseChunker.

Adding a new strategy: one new file + one new if-branch here.
"""

from rag.chunking.base import BaseChunker
from config import CHUNKING_STRATEGY


def create_chunker(strategy: str | None = None) -> BaseChunker:
    """
    Instantiate and return a chunker.

    Parameters
    ----------
    strategy:
        One of "fixed_size", "paragraph", "recursive".
        Defaults to CHUNKING_STRATEGY in config / .env.
    """
    selected = (strategy or CHUNKING_STRATEGY).lower()

    if selected == "fixed_size":
        from rag.chunking.fixed_size import FixedSizeChunker
        return FixedSizeChunker()

    if selected == "paragraph":
        from rag.chunking.paragraph import ParagraphChunker
        return ParagraphChunker()

    if selected == "recursive":
        from rag.chunking.recursive import RecursiveChunker
        return RecursiveChunker()

    raise ValueError(
        f"Unknown chunking strategy '{selected}'. "
        "Choose one of: fixed_size, paragraph, recursive"
    )
