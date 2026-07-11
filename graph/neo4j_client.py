"""
neo4j_client.py
---------------
Thread-safe singleton wrapper around the official Neo4j Python driver.

Design decisions:
  - Singleton via double-checked locking — one driver per process.
  - `is_available()` pings the DB and returns False instead of raising,
    so callers can degrade gracefully when Neo4j is not running.
  - Separate `execute` (read) and `execute_write` (write) to make intent
    explicit; both return results as plain dicts.
  - Context-manager support for one-off scripting use cases.

Usage:
    client = Neo4jClient.get_instance()
    rows   = client.execute("MATCH (d:Disease) RETURN d.name LIMIT 5")
    client.execute_write("MERGE (:Crop {name: $n})", {"n": "Tomato"})
"""

import logging
import threading
from typing import Any, Dict, List, Optional

from neo4j import GraphDatabase, Driver, NotificationDisabledClassification
from neo4j.exceptions import ServiceUnavailable

from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

log = logging.getLogger("rag_api.neo4j")


class Neo4jClient:
    _instance: Optional["Neo4jClient"] = None
    _lock:     threading.Lock           = threading.Lock()

    def __init__(self) -> None:
        self._driver: Driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD),
            # Suppress UNRECOGNIZED property-name warnings — these fire when a
            # property (e.g. `descriptions`) doesn't exist on any node yet.
            # They are harmless: coalesce() handles missing properties correctly.
            notifications_disabled_categories=[NotificationDisabledClassification.UNRECOGNIZED],
        )

    # ── singleton factory ────────────────────────────────────────────────

    @classmethod
    def get_instance(cls) -> "Neo4jClient":
        """Return (and lazily create) the process-wide singleton."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        """Force re-connection — useful in tests or after a config change."""
        with cls._lock:
            if cls._instance is not None:
                cls._instance.close()
                cls._instance = None

    # ── core operations ──────────────────────────────────────────────────

    def execute(
        self,
        query:    str,
        params:   Optional[Dict[str, Any]] = None,
        database: str                       = "neo4j",
    ) -> List[Dict[str, Any]]:
        """Run a read Cypher query; return results as a list of plain dicts."""
        log.debug("Cypher READ  params=%s\n%s", params, query.strip())
        with self._driver.session(database=database) as session:
            result = session.run(query, params or {})
            rows = [record.data() for record in result]
        log.debug("Cypher READ  → %d row(s): %s", len(rows), rows)
        return rows

    def execute_write(
        self,
        query:    str,
        params:   Optional[Dict[str, Any]] = None,
        database: str                       = "neo4j",
    ) -> None:
        """Run a write Cypher query (no return value needed)."""
        log.debug("Cypher WRITE params=%s\n%s", params, query.strip())
        with self._driver.session(database=database) as session:
            session.run(query, params or {})
        log.debug("Cypher WRITE → done")

    # ── health check ─────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Return True only if the database is reachable right now."""
        try:
            self._driver.verify_connectivity()
            return True
        except ServiceUnavailable as exc:
            print(f"[Neo4jClient] Neo4j unreachable (ServiceUnavailable): {exc}")
            return False
        except Exception as exc:
            print(f"[Neo4jClient] Unexpected error during connectivity check: {exc}")
            return False

    # ── lifecycle ────────────────────────────────────────────────────────

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "Neo4jClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
