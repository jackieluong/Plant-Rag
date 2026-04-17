"""
element_summarizer.py
---------------------
Step 3 of the GraphRAG indexing pipeline.

After entity extraction (Step 2), each entity node in Neo4j has a
`descriptions` list — one description string per document chunk where
that entity was mentioned.  The same disease can appear in dozens of
chunks with different perspectives (symptoms in one, treatments in
another, pathogen details in a third).

This step collapses those fragmented descriptions into a single unified
`summary` property on each node.  That summary is then used by:
  - CommunityDetector  (to generate community-level summaries)
  - GraphRetriever     (to surface entity-level context to the LLM)

Algorithm (from the paper — "Element Summarization")
----------------------------------------------------
1. Query all entity nodes that have >= 2 descriptions.
2. For each, ask the LLM: "Here are N descriptions of <entity>.
   Write a single unified paragraph."
3. Store result as `summary` on the node.  Clear `descriptions` list
   to avoid re-processing on subsequent runs (idempotent).

Nodes with only 1 description get that description promoted directly
to `summary` without an LLM call (saves tokens, same quality).
"""

import time
from typing import Optional

from chatbot.llm.base import BaseLLM
from chatbot.llm.factory import create_llm
from graph.neo4j_client import Neo4jClient

_SYSTEM = (
    "You are a plant pathology expert. "
    "Be factual, concise, and never invent information not present in the inputs."
)

_MERGE_PROMPT = """\
Below are {n} descriptions of "{name}" ({label}) collected from different \
agricultural documents.

{descriptions}

Write a single unified paragraph (3–5 sentences) that combines all the \
information above into one coherent description of "{name}".
Do not introduce any facts not present in the descriptions above."""


class ElementSummarizer:
    """
    Merges per-chunk entity descriptions into one unified summary per node.

    Parameters
    ----------
    llm:
        LLM instance.  Defaults to create_llm().
    min_descriptions:
        Nodes with fewer descriptions than this skip the LLM call and
        have their single description promoted directly (default 2).
    rate_limit_delay:
        Seconds between LLM calls (default 1.0).
    """

    def __init__(
        self,
        llm:               Optional[BaseLLM] = None,
        min_descriptions:  int               = 2,
        rate_limit_delay:  float             = 1.0,
    ) -> None:
        self._llm      = llm or create_llm()
        self._min      = min_descriptions
        self._delay    = rate_limit_delay

    def summarize_all(self, neo4j: Neo4jClient) -> int:
        """
        Summarize every entity node that has unsummarized descriptions.

        Returns the number of nodes updated.
        """
        # Fetch all entity nodes that still have a descriptions list
        rows = neo4j.execute(
            """
            MATCH (n)
            WHERE (n:Disease OR n:Pathogen OR n:Treatment
                OR n:Crop    OR n:Symptom  OR n:Pest)
              AND size(coalesce(n.descriptions, [])) > 0
            RETURN n.name AS name, labels(n)[0] AS label,
                   n.descriptions AS descriptions
            ORDER BY size(n.descriptions) DESC
            """
        )

        if not rows:
            print("[ElementSummarizer] No nodes with pending descriptions — skipping.")
            return 0

        total   = len(rows)
        updated = 0

        for i, row in enumerate(rows, start=1):
            name   = row["name"]
            label  = row["label"]
            descs  = row["descriptions"] or []

            print(
                f"\r[ElementSummarizer] {i}/{total} — summarising {label}: {name} "
                f"({len(descs)} descriptions) …",
                end="", flush=True,
            )

            if len(descs) < self._min:
                # Single description → promote directly, no LLM call
                summary = descs[0] if descs else ""
            else:
                summary = self._merge(name, label, descs)

            if summary:
                neo4j.execute_write(
                    """
                    MATCH (n {name: $name})
                    SET n.summary      = $summary,
                        n.descriptions = []
                    """,
                    {"name": name, "summary": summary},
                )
                updated += 1

            if len(descs) >= self._min and self._delay > 0:
                time.sleep(self._delay)

        print(f"\n[ElementSummarizer] Done. {updated}/{total} nodes summarised.")
        return updated

    # ── private ──────────────────────────────────────────────────────────

    def _merge(self, name: str, label: str, descriptions: list[str]) -> str:
        """Call LLM to merge multiple descriptions into one summary."""
        formatted = "\n".join(f"  [{i+1}] {d}" for i, d in enumerate(descriptions))
        prompt = _MERGE_PROMPT.format(
            n=len(descriptions),
            name=name,
            label=label,
            descriptions=formatted,
        )
        try:
            return self._llm.generate(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=_SYSTEM,
            ).strip()
        except Exception as exc:
            print(f"\n[ElementSummarizer] LLM error for '{name}': {exc}")
            # Fallback: join descriptions with a separator
            return " | ".join(descriptions)
