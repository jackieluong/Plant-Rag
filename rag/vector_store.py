"""
vector_store.py
---------------
ChromaDB wrapper — supports two connection modes:

  Server mode  (CHROMA_USE_SERVER=true, default)
    Connects to a ChromaDB instance running in Docker via HTTP.
    Start it with:  docker compose up -d
    The data is persisted inside the Docker volume `chroma_data`.

  Local mode  (CHROMA_USE_SERVER=false)
    Uses ChromaDB's embedded PersistentClient (no Docker needed).
    Data is stored in the CHROMA_PERSIST_DIR directory on disk.
    Useful for quick local development or offline environments.

Both modes expose the same VectorStore API — the rest of the code
is unaware of which transport is being used.
"""

from typing import List, Dict
import chromadb
from chromadb.config import Settings
from config import (
    CHROMA_USE_SERVER, CHROMA_HOST, CHROMA_PORT,
    CHROMA_PERSIST_DIR, COLLECTION_NAME, TOP_K_RESULTS,
)
from rag.embeddings import EmbeddingModel


class VectorStore:
    """
    Manages a single ChromaDB collection for plant-disease knowledge.

    Usage:
        store = VectorStore(embedding_model)
        store.add_chunks(chunks)               # index documents
        results = store.search("powdery mildew on tomato", k=3)
    """

    def __init__(self, embedding_model: EmbeddingModel) -> None:
        self._embedder = embedding_model
        self._client   = self._connect()

        # get_or_create: safe to call multiple times
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},   # cosine similarity
        )
        print(
            f"[VectorStore] Collection '{COLLECTION_NAME}' "
            f"has {self._collection.count()} existing chunks."
        )

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    @staticmethod
    def _connect() -> chromadb.ClientAPI:
        """
        Return a ChromaDB client based on CHROMA_USE_SERVER.

        Server mode:  HttpClient  → talks to Docker container over HTTP.
        Local mode:   PersistentClient → embedded DB in a local directory.
        """
        if CHROMA_USE_SERVER:
            print(f"[VectorStore] Connecting to ChromaDB server at "
                  f"{CHROMA_HOST}:{CHROMA_PORT} …")
            return chromadb.HttpClient(
                host=CHROMA_HOST,
                port=CHROMA_PORT,
                settings=Settings(anonymized_telemetry=False),
            )

        print(f"[VectorStore] Using local PersistentClient at '{CHROMA_PERSIST_DIR}' …")
        return chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: List[Dict]) -> None:
        """
        Embed and insert *chunks* into the collection.

        Each chunk dict must have keys: content, source, filename, chunk_index.
        Duplicate IDs are silently skipped by ChromaDB (upsert behaviour).
        """
        if not chunks:
            return

        texts     = [c["content"]     for c in chunks]
        metadatas = [
            {
                "source":      c["source"],
                "filename":    c["filename"],
                "chunk_index": c["chunk_index"],
            }
            for c in chunks
        ]
        # Stable, unique ID for each chunk
        ids = [f"{c['filename']}__chunk{c['chunk_index']}" for c in chunks]

        print(f"[VectorStore] Embedding {len(texts)} chunks …")
        embeddings = self._embedder.encode(texts)

        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(f"[VectorStore] Indexed {len(chunks)} chunks. "
              f"Total in DB: {self._collection.count()}.")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = TOP_K_RESULTS,
    ) -> List[Dict]:
        """
        Find the *k* most relevant chunks for *query*.

        Returns a list of result dicts:
            {
                "content":     str,
                "source":      str,
                "filename":    str,
                "chunk_index": int,
                "score":       float,   # cosine distance (lower = more similar)
            }
        """
        if self._collection.count() == 0:
            return []

        query_embedding = self._embedder.encode_single(query)

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        output: List[Dict] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "content":     doc,
                "source":      meta.get("source", ""),
                "filename":    meta.get("filename", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "score":       round(dist, 4),
            })

        return output

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def is_empty(self) -> bool:
        return self._collection.count() == 0

    def clear(self) -> None:
        """Delete all vectors (useful for re-indexing)."""
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        print("[VectorStore] Collection cleared.")
