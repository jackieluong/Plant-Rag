"""
detection_ingestion.py
----------------------
Single entry point for saving a detection result to both storage layers:

  1. SQLite detection history DB  (via DetectionRepository)
  2. Neo4j knowledge graph        (DetectionEvent node + edges)

The Neo4j write is fire-and-forget — if Neo4j is unavailable the function
still returns successfully with the DB-assigned event_id.  This keeps
the real-time detection pipeline working even when the graph is offline.
"""

from typing import Dict, Optional

from detection.models import DetectionEvent
from detection.repository import DetectionRepository, create_repository
from graph.neo4j_client import Neo4jClient


def ingest_detection(
    detection: Dict,
    repo:      Optional[DetectionRepository] = None,
    neo4j:     Optional[Neo4jClient]         = None,
) -> int:
    """
    Persist a CV detection result to the history DB and the knowledge graph.

    Parameters
    ----------
    detection:
        Dict from the CV service:
          {plant_type, disease_name, confidence,
           severity, additional_detail, image_path}
    repo:
        Detection repository to use.  Defaults to create_repository().
    neo4j:
        Neo4j client.  Defaults to singleton.  Pass None to skip graph step.

    Returns
    -------
    int
        The database primary key assigned to this detection event.
    """
    _repo = repo or create_repository()

    # 1. Always save to the relational store first
    event = DetectionEvent(
        plant_type        = detection.get("plant_type",        ""),
        disease_name      = detection.get("disease_name",      ""),
        confidence        = float(detection.get("confidence",  0.0)),
        severity          = detection.get("severity"),
        additional_detail = detection.get("additional_detail"),
        image_path        = detection.get("image_path"),
    )
    event_id  = _repo.save(event)
    event.id  = event_id

    # 2. Best-effort write to Neo4j
    _write_to_graph(event, neo4j)

    return event_id


# ---------------------------------------------------------------------------
# Internal — Neo4j write (fire-and-forget)
# ---------------------------------------------------------------------------

def _write_to_graph(event: DetectionEvent, neo4j: Optional[Neo4jClient]) -> None:
    try:
        client = neo4j or Neo4jClient.get_instance()
        if not client.is_available():
            return

        # Create DetectionEvent node
        client.execute_write(
            """
            CREATE (e:DetectionEvent {
                event_id:          $event_id,
                plant_type:        $plant_type,
                disease_name:      $disease_name,
                confidence:        $confidence,
                severity:          $severity,
                additional_detail: $additional_detail,
                timestamp:         $timestamp
            })
            """,
            {
                "event_id":          event.id,
                "plant_type":        event.plant_type,
                "disease_name":      event.disease_name,
                "confidence":        event.confidence,
                "severity":          event.severity,
                "additional_detail": event.additional_detail,
                "timestamp":         event.timestamp.isoformat(),
            },
        )

        # Link to Disease node (soft match — works even if names differ slightly)
        client.execute_write(
            """
            MATCH (e:DetectionEvent {event_id: $event_id})
            MATCH (d:Disease)
            WHERE toLower(d.name) CONTAINS toLower($disease_name)
            MERGE (e)-[:OBSERVED_DISEASE]->(d)
            """,
            {"event_id": event.id, "disease_name": event.disease_name},
        )

        # Link to Crop node
        client.execute_write(
            """
            MATCH (e:DetectionEvent {event_id: $event_id})
            MATCH (c:Crop)
            WHERE toLower(c.name) CONTAINS toLower($plant_type)
            MERGE (e)-[:DETECTED_ON]->(c)
            """,
            {"event_id": event.id, "plant_type": event.plant_type},
        )

    except Exception as exc:
        print(f"[DetectionIngestion] Neo4j write skipped (non-fatal): {exc}")
