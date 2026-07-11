"""
entity_extractor.py
-------------------
Step 2 of the GraphRAG indexing pipeline.

Implements the paper's 4-step extraction prompt:
  Step 1 — Identify entities (name, type, description)
  Step 2 — Identify relations between those entities
  Step 3 — Return single combined list
  Step 4 — Signal completion

Each extracted entity is MERGEd into Neo4j.  When the same entity appears
in multiple chunks, its description from each chunk is appended to a
`descriptions` list on the node.  This list is later consumed by
ElementSummarizer (Step 3 of the pipeline) to produce a single unified
`summary` property.

Entity types  (6, matching the paper)
--------------------------------------
  Crop, Disease, Pathogen, Pest, Symptom, Treatment

Relation types
--------------
  CAUSED_BY      Disease   → Pathogen
  TREATED_BY     Disease   → Treatment
  HAS_SYMPTOM    Disease   → Symptom
  AFFECTS_CROP   Disease   → Crop
  SPREADS_VIA    Pathogen  → anything
  PEST_DAMAGES   Pest      → Crop
  MANIFESTS_AS   Disease   → Symptom   (alias used in paper)

Design
------
- MERGE is idempotent — safe to re-run.
- SHA-256 cache avoids re-processing already-extracted chunks.
- All label/relation names are validated against allow-lists before
  Cypher interpolation (no injection possible).
- Configurable rate-limit delay for free-tier LLM APIs.
"""

import hashlib
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from chatbot.llm.base import BaseLLM
from chatbot.llm.factory import create_llm
from graph.neo4j_client import Neo4jClient

# ---------------------------------------------------------------------------
# Allow-lists  (validated before any Cypher interpolation)
# ---------------------------------------------------------------------------

_VALID_LABELS: frozenset[str] = frozenset(
    {"Disease", "Pathogen", "Treatment", "Crop", "Symptom", "Pest"}
)

_VALID_RELATIONS: frozenset[str] = frozenset({
    "CAUSED_BY",     # Disease   → Pathogen
    "TREATED_BY",    # Disease   → Treatment
    "HAS_SYMPTOM",   # Disease   → Symptom
    "AFFECTS_CROP",  # Disease   → Crop
    "SPREADS_VIA",   # Pathogen  → anything
    "PEST_DAMAGES",  # Pest      → Crop
    "MANIFESTS_AS",  # Disease   → Symptom  (paper synonym)
    "IS_A",
    "SIMILAR_TO",
})

_CACHE_FILE = os.path.join(os.path.dirname(__file__), ".extraction_cache.json")

# ---------------------------------------------------------------------------
# Extraction prompt  (4-step structure from the paper)
# ---------------------------------------------------------------------------

_SYSTEM = (
    "You are a precise agricultural information extraction assistant. "
    "Output ONLY valid JSON — no explanation, no markdown fences."
)

_PROMPT_TEMPLATE = """\
You are given a text about crop diseases and pests.
Follow these four steps exactly.

[Step 1] Identify all entities of these types:
  Crop, Disease, Pathogen, Pest, Symptom, Treatment

For each entity extract:
  - "type"        : one of the six types above (exact spelling)
  - "name"        : proper-case name as it appears in text
  - "description" : a brief phrase of YOUR OWN WORDS (max 12 words, no quoting)

[Step 2] From the entities in Step 1, identify all explicitly stated
  (source → target) relationships. Use ONLY these relation types:
  CAUSED_BY     (Disease → Pathogen)
  TREATED_BY    (Disease → Treatment)
  HAS_SYMPTOM   (Disease → Symptom)
  MANIFESTS_AS  (Disease → Symptom)
  AFFECTS_CROP  (Disease → Crop)
  SPREADS_VIA   (Pathogen → anything)
  PEST_DAMAGES  (Pest → Crop)

Rules:
  - Only extract what is EXPLICITLY stated — no inference.
  - Both ends of every relation must appear in the entities list.
  - If no entities found, return empty lists.

[Step 3] Return ONE JSON object using EXACTLY this structure.
Example format (do not copy these values — extract from TEXT):
{{
  "entities": [
    {{"type": "Disease",   "name": "Late Blight",              "description": "destructive disease of potato and tomato"}},
    {{"type": "Pathogen",  "name": "Phytophthora infestans",   "description": "oomycete causing late blight"}},
    {{"type": "Treatment", "name": "Metalaxyl",                "description": "systemic fungicide for late blight"}},
    {{"type": "Crop",      "name": "Potato",                   "description": "host crop for late blight"}},
    {{"type": "Symptom",   "name": "dark water-soaked lesions","description": "early lesion symptom on leaves"}}
  ],
  "relations": [
    {{"from_type":"Disease","from":"Late Blight","type":"CAUSED_BY",   "to_type":"Pathogen", "to":"Phytophthora infestans"}},
    {{"from_type":"Disease","from":"Late Blight","type":"HAS_SYMPTOM", "to_type":"Symptom",  "to":"dark water-soaked lesions"}},
    {{"from_type":"Disease","from":"Late Blight","type":"TREATED_BY",  "to_type":"Treatment","to":"Metalaxyl"}},
    {{"from_type":"Disease","from":"Late Blight","type":"AFFECTS_CROP","to_type":"Crop",     "to":"Potato"}}
  ]
}}

[Step 4] Output your JSON result and nothing else.

TEXT:
{text}"""


# ---------------------------------------------------------------------------
# EntityExtractor
# ---------------------------------------------------------------------------

class EntityExtractor:
    """
    Extracts entities and relations from document chunks → Neo4j.

    Each entity node gets a `descriptions` list property that accumulates
    one description string per chunk where it was mentioned.
    ElementSummarizer later collapses these into a single `summary`.

    Parameters
    ----------
    llm:
        LLM instance.  Defaults to create_llm() (reads LLM_PROVIDER).
    rate_limit_delay:
        Seconds to sleep between LLM calls (default 1.0).
        Increase to 2.0+ for free-tier Gemini/OpenAI quotas.
    """

    def __init__(
        self,
        llm:              Optional[BaseLLM] = None,
        rate_limit_delay: float             = 1.0,
    ) -> None:
        self._llm   = llm or create_llm()
        self._delay = rate_limit_delay
        self._cache: Dict[str, bool] = _load_cache()

    # ── public ───────────────────────────────────────────────────────────

    def extract_and_ingest(self, chunks: List[Dict], neo4j: Neo4jClient) -> None:
        """
        Process all chunks, skip cached ones, MERGE entities/relations into Neo4j.

        The cache is saved after every chunk so a partial run can be resumed.
        """
        total    = len(chunks)
        ingested = 0
        skipped  = 0

        for i, chunk in enumerate(chunks, start=1):
            text       = chunk.get("content", "").strip()
            chunk_hash = _sha256(text)

            if self._cache.get(chunk_hash):
                skipped += 1
                print(
                    f"\r[EntityExtractor] {i}/{total}  ({skipped} cached, {ingested} new)",
                    end="", flush=True,
                )
                continue

            print(f"\r[EntityExtractor] {i}/{total} — extracting …", end="", flush=True)
            entities, relations = self._call_llm(text)

            if entities or relations:
                self._ingest(entities, relations, neo4j)
                ingested += 1

            self._cache[chunk_hash] = True
            _save_cache(self._cache)

            if self._delay > 0:
                time.sleep(self._delay)

        print(
            f"\n[EntityExtractor] Done. "
            f"{ingested} chunks produced new data, {skipped} skipped (cached)."
        )

    def clear_cache(self) -> None:
        """Force re-extraction of every chunk on next run."""
        self._cache = {}
        if os.path.exists(_CACHE_FILE):
            os.remove(_CACHE_FILE)

    # ── private: LLM call ────────────────────────────────────────────────

    def _call_llm(self, text: str) -> Tuple[List[Dict], List[Dict]]:
        prompt = _PROMPT_TEMPLATE.format(text=text[:2000])
        try:
            raw = self._llm.generate(
                messages=[{"role": "user", "content": prompt}],
                system_prompt=_SYSTEM,
                max_tokens=4096,
            )
            return _parse_response(raw)
        except Exception as exc:
            print(f"\n[EntityExtractor] LLM error: {exc}")
            return [], []

    # ── private: Neo4j ingestion ─────────────────────────────────────────

    def _ingest(
        self,
        entities:  List[Dict],
        relations: List[Dict],
        neo4j:     Neo4jClient,
    ) -> None:
        # MERGE entity nodes; append description to the `descriptions` list
        for e in entities:
            label = e.get("type", "")
            if label not in _VALID_LABELS:
                continue
            desc = (e.get("description") or "").strip()
            # ON CREATE: initialise descriptions list
            # ON MATCH:  append new description only if not already present
            neo4j.execute_write(
                f"""
                MERGE (n:{label} {{name: $name}})
                ON CREATE SET n.descriptions = CASE WHEN $desc <> '' THEN [$desc] ELSE [] END
                ON MATCH  SET n.descriptions = CASE
                    WHEN $desc <> '' AND NOT $desc IN coalesce(n.descriptions, [])
                    THEN coalesce(n.descriptions, []) + [$desc]
                    ELSE coalesce(n.descriptions, [])
                END
                """,
                {"name": e["name"], "desc": desc},
            )

        # MERGE relationships — both label names are validated before use
        for r in relations:
            fl = r.get("from_type", "")
            tl = r.get("to_type",   "")
            rt = r.get("type",      "").upper()
            if fl not in _VALID_LABELS or tl not in _VALID_LABELS or rt not in _VALID_RELATIONS:
                continue
            neo4j.execute_write(
                f"""
                MATCH (a:{fl} {{name: $from_name}})
                MATCH (b:{tl} {{name: $to_name}})
                MERGE (a)-[:{rt}]->(b)
                """,
                {"from_name": r["from"], "to_name": r["to"]},
            )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _parse_response(raw: str) -> Tuple[List[Dict], List[Dict]]:
    """Strip markdown fences, parse JSON, validate against allow-lists."""
    clean = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
    try:
        data = json.loads(clean)
    except json.JSONDecodeError as exc:
        print(f"\n[EntityExtractor] JSON parse error ({exc}). "
              f"Response tail: …{clean[-120:]!r}")
        return [], []

    entities = [
        e for e in data.get("entities", [])
        if isinstance(e, dict)
        and e.get("type") in _VALID_LABELS
        and isinstance(e.get("name"), str)
        and e["name"].strip()
    ]
    relations = [
        r for r in data.get("relations", [])
        if isinstance(r, dict)
        and r.get("type", "").upper() in _VALID_RELATIONS
        and r.get("from_type") in _VALID_LABELS
        and r.get("to_type")   in _VALID_LABELS
        and isinstance(r.get("from"), str) and r["from"].strip()
        and isinstance(r.get("to"),   str) and r["to"].strip()
    ]
    return entities, relations


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_cache() -> Dict[str, bool]:
    if os.path.exists(_CACHE_FILE):
        try:
            with open(_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            print(f"[EntityExtractor] Failed to load cache from {_CACHE_FILE}: {exc} — starting fresh.")
    return {}


def _save_cache(cache: Dict[str, bool]) -> None:
    try:
        with open(_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception as exc:
        print(f"[EntityExtractor] Failed to save cache to {_CACHE_FILE}: {exc}")
