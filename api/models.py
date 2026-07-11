"""
api/models.py
-------------
Pydantic request / response schemas for the RAG API server.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------

class DetectionResult(BaseModel):
    plant_type:        str
    disease_name:      str
    confidence:        float
    severity:          str
    is_healthy:        bool
    additional_detail: Optional[str] = None
    inference_time_ms: Optional[float] = None
    top5: List[Dict[str, Any]] = []


class RAGResult(BaseModel):
    answer:   str
    sources:  List[str]
    mode:     str        # "detection" | "detection_graph" | "chat"
    provider: str


# ---------------------------------------------------------------------------
# /analyze
# ---------------------------------------------------------------------------

class AnalyzeResponse(BaseModel):
    session_id: str
    detection:  DetectionResult
    rag:        RAGResult


# ---------------------------------------------------------------------------
# /chat
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str
    message:    str


class ChatResponse(BaseModel):
    session_id: str
    rag:        RAGResult


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status:        str
    model_service: str
    chromadb:      str
    llm_provider:  str
