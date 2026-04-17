"""
schema.py
---------
One-time Neo4j schema setup: uniqueness constraints + lookup indexes.

All statements use IF NOT EXISTS so this is safe to call on every startup
or during a full graph rebuild — it never clobbers existing data.

Node labels used by this project
---------------------------------
  Crop          — e.g. "Tomato", "Rice"
  Disease       — e.g. "Late Blight", "Rice Blast"
  Pathogen      — e.g. "Phytophthora infestans"
  Treatment     — e.g. "Metalaxyl", "crop rotation"
  Symptom       — e.g. "dark water-soaked lesions"
  DetectionEvent — one per CV detection result
  Community     — one per Louvain community
"""

from graph.neo4j_client import Neo4jClient

# ── Uniqueness constraints (implicitly create an index too) ──────────────────
_CONSTRAINTS: list[str] = [
    "CREATE CONSTRAINT crop_name_unique        IF NOT EXISTS FOR (n:Crop)           REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT disease_name_unique     IF NOT EXISTS FOR (n:Disease)        REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT pathogen_name_unique    IF NOT EXISTS FOR (n:Pathogen)       REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT treatment_name_unique   IF NOT EXISTS FOR (n:Treatment)      REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT symptom_name_unique     IF NOT EXISTS FOR (n:Symptom)        REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT pest_name_unique        IF NOT EXISTS FOR (n:Pest)           REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT community_id_unique     IF NOT EXISTS FOR (n:Community)      REQUIRE n.community_id IS UNIQUE",
]

# ── Extra lookup indexes ─────────────────────────────────────────────────────
_INDEXES: list[str] = [
    "CREATE INDEX detection_disease_idx IF NOT EXISTS FOR (n:DetectionEvent) ON (n.disease_name)",
    "CREATE INDEX detection_ts_idx      IF NOT EXISTS FOR (n:DetectionEvent) ON (n.timestamp)",
    "CREATE INDEX detection_plant_idx   IF NOT EXISTS FOR (n:DetectionEvent) ON (n.plant_type)",
]


def setup_schema(client: Neo4jClient) -> None:
    """
    Apply all constraints and indexes.

    Safe to call multiple times — uses IF NOT EXISTS throughout.
    Prints one line per statement for visibility during build.
    """
    for stmt in _CONSTRAINTS + _INDEXES:
        try:
            client.execute_write(stmt)
        except Exception as exc:
            # Older Neo4j versions raise on "already exists"; just skip.
            if "already exist" not in str(exc).lower():
                raise
    print("[Neo4j] Schema constraints and indexes are up to date.")
