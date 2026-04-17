"""
query_builder.py
----------------
Converts a structured detection result into multiple targeted search queries.

Why multiple queries?
  A single query like "Tomato Late Blight" retrieves whichever chunks happen
  to score highest for that phrase — usually the symptoms section.
  Splitting into aspect-specific queries ensures we retrieve chunks for
  causes, treatment, AND prevention independently, giving the LLM complete
  information to work with.

Query aspects covered:
  1. Causes & symptoms   — what is this disease and why does it occur?
  2. Treatment           — what to apply/do right now?
  3. Prevention          — how to stop it recurring?
"""

from typing import List, Dict, Optional


# Each template has a {plant} and {disease} placeholder.
_QUERY_TEMPLATES = [
    "{plant} {disease} causes and symptoms",
    "{plant} {disease} treatment and fungicides",
    "{plant} {disease} prevention and resistant varieties",
]


def build_retrieval_queries(
    plant_type: str,
    disease_name: str,
    extra_detail: Optional[str] = None,
) -> List[str]:
    """
    Return a list of natural-language search queries derived from a
    detection result.

    Parameters
    ----------
    plant_type:
        e.g. "Tomato"
    disease_name:
        e.g. "Late Blight"
    extra_detail:
        Optional free-text from the detection result
        (e.g. "dark water-soaked lesions on leaves").
        When provided, it is appended as an additional query so that
        symptom-specific chunks are also captured.

    Returns
    -------
    List of query strings ready to pass to VectorStore.search().
    """
    queries = [
        t.format(plant=plant_type, disease=disease_name)
        for t in _QUERY_TEMPLATES
    ]

    if extra_detail and extra_detail.strip():
        queries.append(f"{plant_type} {extra_detail.strip()}")

    return queries


def multi_query_retrieve(
    detection: Dict,
    vector_store,
    k_per_query: int = 3,
) -> List[Dict]:
    """
    Run all queries derived from *detection* against *vector_store*,
    merge the results, deduplicate by chunk ID, and return them ranked
    by best score.

    Parameters
    ----------
    detection:
        Detection result dict with keys:
            plant_type, disease_name, additional_detail (optional)
    vector_store:
        An initialised VectorStore instance.
    k_per_query:
        How many chunks to retrieve per query. With 3 queries and
        k_per_query=3 you get at most 9 unique chunks.

    Returns
    -------
    Deduplicated list of chunk dicts, sorted by ascending score
    (lower cosine distance = more relevant).
    """
    queries = build_retrieval_queries(
        plant_type=detection.get("plant_type", ""),
        disease_name=detection.get("disease_name", ""),
        extra_detail=detection.get("additional_detail"),
    )

    seen_ids: set = set()
    merged: List[Dict] = []

    for query in queries:
        chunks = vector_store.search(query, k=k_per_query)
        for chunk in chunks:
            # Use (filename, chunk_index) as a unique identifier
            chunk_id = (chunk["filename"], chunk["chunk_index"])
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                merged.append(chunk)

    # Sort by score ascending (lower distance = more similar)
    merged.sort(key=lambda c: c["score"])

    return merged
