"""
graph_builder.py
----------------
Orchestrates the full offline knowledge-graph build pipeline:

  Step 1 — Schema setup          (constraints + indexes, idempotent)
  Step 2 — Entity extraction     (LLM per chunk → nodes + edges in Neo4j)
  Step 3 — Element summarization (merge per-entity descriptions → summary)
  Step 4 — Community detection   (Louvain/Leiden on entity graph)
  Step 5 — Community summaries   (LLM describes each community)

Steps 2–3 are resumable: entity extraction caches processed chunk hashes,
and element summarization only processes nodes that still have a
`descriptions` list (cleared after summarization).

Usage
-----
    builder = GraphBuilder()
    builder.build(chunks)      # first run or resume
    builder.rebuild(chunks)    # wipe + full rebuild

This class is stateless beyond injected deps — safe to use in scripts,
tests, or a future async task queue.
"""

from typing import Dict, List, Optional

from chatbot.llm.base import BaseLLM
from chatbot.llm.factory import create_llm
from graph.neo4j_client import Neo4jClient
from graph.schema import setup_schema
from graph.entity_extractor import EntityExtractor
from graph.element_summarizer import ElementSummarizer
from graph.community_detector import CommunityDetector


class GraphBuilder:
    """
    Builds and optionally rebuilds the Neo4j knowledge graph.

    Parameters
    ----------
    llm:
        Shared LLM instance injected into all three LLM-using steps
        (extraction, element summarization, community summarization).
    neo4j:
        Neo4j client.  Defaults to the singleton.
    rate_limit_delay:
        Seconds between LLM calls.  Increase for free-tier APIs.
    """

    def __init__(
        self,
        llm:              Optional[BaseLLM]    = None,
        neo4j:            Optional[Neo4jClient] = None,
        rate_limit_delay: float                 = 1.0,
    ) -> None:
        _llm              = llm or create_llm()
        self._neo4j       = neo4j or Neo4jClient.get_instance()
        self._extractor   = EntityExtractor(llm=_llm, rate_limit_delay=rate_limit_delay)
        self._summarizer  = ElementSummarizer(llm=_llm, rate_limit_delay=rate_limit_delay)
        self._community   = CommunityDetector(llm=_llm)

    # ── public API ───────────────────────────────────────────────────────

    def build(self, chunks: List[Dict]) -> None:
        """
        Run the full pipeline.  Safe to call on a partially-built graph:
        - Extraction resumes from the last cached chunk.
        - Element summarization skips already-summarised nodes.
        - Community detection re-runs from scratch (fast, seconds).

        Parameters
        ----------
        chunks:
            List of dicts with at least a `content` key.
            Produced by create_chunker().split(documents).
        """
        print(f"\n{'='*60}")
        print(f"[GraphBuilder] Build started — {len(chunks)} chunks")
        print(f"{'='*60}\n")

        # Step 1 — schema
        setup_schema(self._neo4j)

        # Step 2 — entity + relation extraction
        print("\n--- Step 2: Entity & Relation Extraction ---")
        self._extractor.extract_and_ingest(chunks, self._neo4j)

        # Step 3 — element summarization (merge per-entity descriptions)
        print("\n--- Step 3: Element Summarization ---")
        self._summarizer.summarize_all(self._neo4j)

        # Step 4+5 — community detection + summaries
        print("\n--- Steps 4+5: Community Detection & Summarization ---")
        n = self._community.detect_and_summarize(self._neo4j)

        print(f"\n{'='*60}")
        print(f"[GraphBuilder] Build complete — {n} communities")
        print(f"{'='*60}\n")

    def rebuild(self, chunks: List[Dict]) -> None:
        """
        Wipe the graph and extraction cache, then run a full build.
        Use after updating the document corpus.
        """
        print("[GraphBuilder] Clearing graph and cache …")
        self._neo4j.execute_write("MATCH (n) DETACH DELETE n")
        self._extractor.clear_cache()
        self.build(chunks)

    def graph_stats(self) -> Dict[str, int]:
        """Return node counts per label for sanity-checking."""
        labels = [
            "Disease", "Pathogen", "Treatment", "Crop",
            "Symptom", "Pest", "DetectionEvent", "Community",
        ]
        stats: Dict[str, int] = {}
        for label in labels:
            rows = self._neo4j.execute(
                f"MATCH (n:{label}) RETURN count(n) AS cnt"
            )
            stats[label] = rows[0]["cnt"] if rows else 0
        return stats
