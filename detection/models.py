"""
models.py
---------
Core domain model for a disease detection event.

Stored in two places:
  1. Detection history DB  (SQLite / PostgreSQL via DetectionRepository)
  2. Neo4j knowledge graph (as a DetectionEvent node linked to Disease + Crop)
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class DetectionEvent:
    """
    A single disease detection result produced by the CV service.

    Fields
    ------
    plant_type        : crop name, e.g. "Tomato"
    disease_name      : detected disease, e.g. "Late Blight"
    confidence        : model confidence 0.0–1.0
    severity          : "mild" | "moderate" | "severe" | None
    additional_detail : free text from the CV model
    image_path        : path or URL to the source image (optional)
    timestamp         : UTC time of detection (auto-set on creation)
    user_feedback     : "correct" | "wrong" | None  (set by user later)
    id                : database primary key (set after save)
    """

    plant_type:        str
    disease_name:      str
    confidence:        float
    severity:          Optional[str] = None
    additional_detail: Optional[str] = None
    image_path:        Optional[str] = None
    timestamp:         datetime      = field(default_factory=datetime.utcnow)
    user_feedback:     Optional[str] = None
    id:                Optional[int] = None
