"""
community_detector.py
---------------------
Detects communities in the Neo4j knowledge graph and generates
LLM summaries for each community.

Algorithm
---------
Primary  : Louvain  (python-louvain — pure Python, no C extensions)
Fallback : NetworkX connected-components (if python-louvain not installed)

After detection:
  - Each community gets a Community node in Neo4j.
  - All member nodes are linked via [:BELONGS_TO_COMMUNITY].
  - A short LLM-generated summary is stored on the Community node.

The community summary is what GraphRetriever later surfaces to the LLM
as "context group" information — e.g., "This disease belongs to a group
of fungal diseases affecting cereals, often co-occurring with stem rust."
"""

from typing import Dict, List, Optional

import networkx as nx

from chatbot.llm.base import BaseLLM
from chatbot.llm.factory import create_llm
from graph.neo4j_client import Neo4jClient

# Singletons below MIN_SIZE get no LLM summary (reduce API calls)
_MIN_COMMUNITY_SIZE = 3

_SUMMARY_SYSTEM = (
    "You are a plant pathology expert. "
    "Be factual and concise. One short paragraph only."
)


class CommunityDetector:
    """
    Runs community detection on the graph stored in Neo4j,
    then writes Community nodes + summaries back.

    Parameters
    ----------
    llm:
        LLM used for community summary generation.
        Defaults to create_llm() (reads LLM_PROVIDER from config).
    min_size:
        Minimum community size to summarise (default 3).
    """

    def __init__(
        self,
        llm:      Optional[BaseLLM] = None,
        min_size: int                = _MIN_COMMUNITY_SIZE,
    ) -> None:
        self._llm      = llm or create_llm()
        self._min_size = min_size

    def detect_and_summarize(self, neo4j: Neo4jClient) -> int:
        """
        Full pipeline: load graph → detect communities → summarise → store.

        Returns the number of Community nodes created in Neo4j.
        """
        G = self._load_graph(neo4j)
        if G.number_of_nodes() == 0:
            print("[CommunityDetector] Graph is empty — nothing to detect.")
            return 0

        partition = self._run_louvain(G)  # {node_name: community_id}

        # Group by community
        groups: Dict[int, List[str]] = {}
        for node_name, comm_id in partition.items():
            groups.setdefault(comm_id, []).append(node_name)

        created = 0
        for comm_id, members in sorted(groups.items()):
            if len(members) < self._min_size:
                continue
            print(
                f"[CommunityDetector] Community {comm_id}: "
                f"{len(members)} members — generating summary …"
            )
            summary = self._summarize(members)
            self._store(neo4j, comm_id, members, summary)
            created += 1

        print(f"[CommunityDetector] Done. {created} communities written to Neo4j.")
        return created

    # ── private ──────────────────────────────────────────────────────────

    def _load_graph(self, neo4j: Neo4jClient) -> nx.Graph:
        """Pull entity nodes + edges from Neo4j into a NetworkX undirected graph."""
        G = nx.Graph()

        node_rows = neo4j.execute(
            """
            MATCH (n)
            WHERE n:Disease OR n:Pathogen OR n:Treatment OR n:Crop OR n:Symptom
            RETURN n.name AS name, labels(n)[0] AS label
            """
        )
        for row in node_rows:
            G.add_node(row["name"], label=row["label"])

        edge_rows = neo4j.execute(
            """
            MATCH (a)-[r]->(b)
            WHERE (a:Disease OR a:Pathogen OR a:Treatment OR a:Crop OR a:Symptom)
              AND (b:Disease OR b:Pathogen OR b:Treatment OR b:Crop OR b:Symptom)
            RETURN a.name AS src, b.name AS dst, type(r) AS rel
            """
        )
        for row in edge_rows:
            G.add_edge(row["src"], row["dst"], rel=row["rel"])

        print(
            f"[CommunityDetector] Loaded {G.number_of_nodes()} nodes, "
            f"{G.number_of_edges()} edges from Neo4j."
        )
        return G

    def _run_louvain(self, G: nx.Graph) -> Dict[str, int]:
        """
        Attempt Louvain via python-louvain; fall back to connected components.
        Returns {node_name: community_id}.
        """
        try:
            import community as community_louvain  # python-louvain
            partition = community_louvain.best_partition(G)
            n = max(partition.values()) + 1
            print(f"[CommunityDetector] Louvain found {n} communities.")
            return partition
        except ImportError as exc:
            print(
                f"[CommunityDetector] python-louvain not installed ({exc}) — "
                "falling back to connected components. "
                "Run: pip install python-louvain"
            )
            partition: Dict[str, int] = {}
            for comm_id, component in enumerate(nx.connected_components(G)):
                for node in component:
                    partition[node] = comm_id
            return partition

    def _summarize(self, members: List[str]) -> str:
        """Ask the LLM what this cluster of entities has in common."""
        member_list = "\n".join(f"  - {m}" for m in sorted(members))
        prompt = (
            "The following entities form a tightly connected community in a "
            "plant disease knowledge graph:\n\n"
            f"{member_list}\n\n"
            "Write 2-3 sentences describing what these entities have in common "
            "(shared crop host, disease type, treatment family, pathogen group, etc.). "
            "Be specific. Do not invent information not implied by the names."
        )
        try:
            return self._llm.generate(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=_SUMMARY_SYSTEM,
            )
        except Exception as exc:
            print(f"[CommunityDetector] LLM summary failed for community {members}: {exc}")
            return f"A group of {len(members)} related plant disease entities."

    def _store(
        self,
        neo4j:   Neo4jClient,
        comm_id: int,
        members: List[str],
        summary: str,
    ) -> None:
        # Upsert Community node
        neo4j.execute_write(
            """
            MERGE (c:Community {community_id: $cid})
            SET c.summary = $summary, c.size = $size
            """,
            {"cid": comm_id, "summary": summary, "size": len(members)},
        )
        # Link member nodes
        for name in members:
            neo4j.execute_write(
                """
                MATCH (n {name: $name})
                  WHERE n:Disease OR n:Pathogen OR n:Treatment OR n:Crop OR n:Symptom
                MATCH (c:Community {community_id: $cid})
                MERGE (n)-[:BELONGS_TO_COMMUNITY]->(c)
                """,
                {"name": name, "cid": comm_id},
            )
