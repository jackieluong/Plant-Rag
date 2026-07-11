"""
graph_retriever.py
------------------
Queries the Neo4j knowledge graph for structured context about a detected disease.

Given a detection result {plant_type, disease_name, ...}, walks the graph
1–2 hops outward from the Disease anchor node and assembles a GraphContext
that the chatbot can inject into the LLM prompt alongside dense-vector chunks.

Failure modes are handled explicitly:
  - Neo4j not running    → returns empty GraphContext (dense fallback kicks in)
  - Disease not in graph → returns empty GraphContext
  - Any Cypher error     → logs and returns empty GraphContext

Never raises — callers can always proceed without graph context.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from graph.neo4j_client import Neo4jClient

log = logging.getLogger("rag_api.graph")


# ---------------------------------------------------------------------------
# GraphContext — the structured result returned to the chatbot
# ---------------------------------------------------------------------------

@dataclass
class GraphContext:
    """
    Structured facts retrieved from a single traversal of the knowledge graph.

    `to_prompt_section()` serialises this to a markdown block suitable for
    inclusion in an LLM prompt.  `is_empty()` lets the caller skip the block
    when the graph had no relevant data.
    """

    disease_name:          str       = ""
    plant_type:            str       = ""
    pathogens:             List[str] = field(default_factory=list)
    treatments:            List[str] = field(default_factory=list)
    symptoms:              List[str] = field(default_factory=list)
    related_diseases:      List[str] = field(default_factory=list)
    detection_history_summary: str   = ""
    community_summary:     str       = ""

    def is_empty(self) -> bool:
        return not any([
            self.pathogens,
            self.treatments,
            self.symptoms,
            self.related_diseases,
            self.detection_history_summary,
            self.community_summary,
        ])

    def to_prompt_section(self) -> str:
        """Return a formatted markdown block, or empty string if nothing to show."""
        if self.is_empty():
            return ""

        lines = [
            "### Knowledge Graph Context",
            (
                f"*Structured facts for **{self.disease_name}**"
                f" on **{self.plant_type}** — retrieved from Neo4j graph*\n"
            ),
        ]

        if self.pathogens:
            lines.append(f"**Causative agents:** {', '.join(self.pathogens)}")

        if self.symptoms:
            lines.append(f"**Key symptoms:** {', '.join(self.symptoms)}")

        if self.treatments:
            lines.append(f"**Known treatments:** {', '.join(self.treatments)}")

        if self.related_diseases:
            lines.append(
                f"**Related diseases (same knowledge-graph community):** "
                f"{', '.join(self.related_diseases)}"
            )

        if self.detection_history_summary:
            lines.append(f"\n**Detection history:** {self.detection_history_summary}")

        if self.community_summary:
            lines.append(f"\n**Disease group context:** {self.community_summary}")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# GraphRetriever
# ---------------------------------------------------------------------------

class GraphRetriever:
    """
    Retrieves a GraphContext for a given detection result.

    Parameters
    ----------
    neo4j:
        Neo4j client to use.  Defaults to the singleton.
        Pass an explicit instance (e.g. a mock) for testing.
    """

    def __init__(self, neo4j: Optional[Neo4jClient] = None) -> None:
        self._neo4j = neo4j

    def retrieve(self, detection: Dict) -> GraphContext:
        """
        Run all graph queries for a detection result.

        Returns an empty GraphContext if Neo4j is unavailable or if the
        disease is not yet indexed in the graph.
        """
        client = self._client()
        if client is None:
            log.warning("GraphRetriever — Neo4j unavailable, returning empty context")
            return GraphContext()

        disease    = detection.get("disease_name", "")
        plant_type = detection.get("plant_type",   "")
        log.info("GraphRetriever — querying for disease=%r plant=%r", disease, plant_type)

        ctx = GraphContext(disease_name=disease, plant_type=plant_type)
        try:
            ctx.pathogens                 = self._pathogens(client, disease)
            ctx.treatments                = self._treatments(client, disease)
            ctx.symptoms                  = self._symptoms(client, disease)
            ctx.related_diseases          = self._related_diseases(client, disease)
            ctx.detection_history_summary = self._detection_history(client, disease)
            ctx.community_summary         = self._community_summary(client, disease)
        except Exception as exc:
            log.error("[GraphRetriever] Query error (returning partial context): %s", exc)

        log.info(
            "GraphRetriever — result: pathogens=%s treatments=%s symptoms=%s "
            "related=%s history=%r community=%r",
            ctx.pathogens,
            ctx.treatments,
            ctx.symptoms,
            ctx.related_diseases,
            ctx.detection_history_summary or "(none)",
            ctx.community_summary[:80] + "…" if len(ctx.community_summary) > 80 else ctx.community_summary or "(none)",
        )
        if ctx.is_empty():
            log.warning("GraphRetriever — no graph data found for %r (disease not indexed yet)", disease)

        return ctx

    # ── private: client resolution ────────────────────────────────────────

    def _client(self) -> Optional[Neo4jClient]:
        try:
            c = self._neo4j or Neo4jClient.get_instance()
            return c if c.is_available() else None
        except Exception as exc:
            log.error("GraphRetriever — failed to get Neo4j client: %s", exc)
            return None

    # ── private: Cypher queries ───────────────────────────────────────────

    def _pathogens(self, client: Neo4jClient, disease: str) -> List[str]:
        rows = client.execute(
            """
            MATCH (d:Disease)-[:CAUSED_BY]->(p:Pathogen)
            WHERE toLower(d.name) CONTAINS toLower($name)
            RETURN p.name AS name
            """,
            {"name": disease},
        )
        return [r["name"] for r in rows]

    def _treatments(self, client: Neo4jClient, disease: str) -> List[str]:
        rows = client.execute(
            """
            MATCH (d:Disease)-[:TREATED_BY]->(t:Treatment)
            WHERE toLower(d.name) CONTAINS toLower($name)
            RETURN t.name AS name
            """,
            {"name": disease},
        )
        return [r["name"] for r in rows]

    def _symptoms(self, client: Neo4jClient, disease: str) -> List[str]:
        rows = client.execute(
            """
            MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom)
            WHERE toLower(d.name) CONTAINS toLower($name)
            RETURN s.name AS name
            LIMIT 8
            """,
            {"name": disease},
        )
        return [r["name"] for r in rows]

    def _related_diseases(self, client: Neo4jClient, disease: str) -> List[str]:
        """Other Disease nodes in the same Louvain community."""
        rows = client.execute(
            """
            MATCH (d:Disease)-[:BELONGS_TO_COMMUNITY]->(c:Community)
            WHERE toLower(d.name) CONTAINS toLower($name)
            MATCH (other:Disease)-[:BELONGS_TO_COMMUNITY]->(c)
            WHERE NOT toLower(other.name) CONTAINS toLower($name)
            RETURN DISTINCT other.name AS name
            LIMIT 5
            """,
            {"name": disease},
        )
        return [r["name"] for r in rows]

    def _detection_history(self, client: Neo4jClient, disease: str) -> str:
        """
        Summarise DetectionEvent nodes linked to this disease.
        Returns empty string when no history exists yet.
        """
        rows = client.execute(
            """
            MATCH (e:DetectionEvent)-[:OBSERVED_DISEASE]->(d:Disease)
            WHERE toLower(d.name) CONTAINS toLower($name)
            RETURN e.severity AS severity, count(*) AS cnt
            ORDER BY cnt DESC
            """,
            {"name": disease},
        )
        if not rows:
            return ""

        total = sum(r["cnt"] for r in rows)
        breakdown = ", ".join(
            f"{r['severity'] or 'unknown'}: {r['cnt']}"
            for r in rows
        )
        return f"{total} recorded detections ({breakdown})"

    def _community_summary(self, client: Neo4jClient, disease: str) -> str:
        rows = client.execute(
            """
            MATCH (d:Disease)-[:BELONGS_TO_COMMUNITY]->(c:Community)
            WHERE toLower(d.name) CONTAINS toLower($name)
            RETURN c.summary AS summary
            LIMIT 1
            """,
            {"name": disease},
        )
        return rows[0]["summary"] if rows else ""
