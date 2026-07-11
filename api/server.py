"""
api/server.py
-------------
FastAPI server — full plant disease pipeline.

Endpoints:
  GET  /health                    liveness + dependency check
  POST /analyze                   image → model-service → graph RAG → answer
  POST /chat                      free-form follow-up within a session
  DELETE /session/{session_id}    clear conversation memory
"""

import logging
import traceback
from contextlib import asynccontextmanager
from typing import Optional

# Configure all rag_api.* loggers to INFO so they surface in Docker logs.
# Must run at import time — before uvicorn configures the root logger.
logging.getLogger("rag_api").setLevel(logging.INFO)
logging.getLogger("llm_payload").setLevel(logging.INFO)

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from api.dependencies import (
    chromadb_status,
    get_session_store,
    init_pipeline,
)
from api.models import (
    AnalyzeResponse,
    ChatRequest,
    ChatResponse,
    DetectionResult,
    HealthResponse,
    RAGResult,
)
from config import LLM_PROVIDER
from detection.client import call_predict, check_model_service
from detection.parser import parse_prediction

log = logging.getLogger("rag_api")


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting up — initializing RAG pipeline ...")
    try:
        init_pipeline()
    except Exception:
        log.critical("Pipeline initialization failed:\n%s", traceback.format_exc())
        raise
    yield
    log.info("Shutting down.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Plant Disease RAG API",
    description=(
        "Accepts a leaf image, calls the YOLO model service for disease detection, "
        "then runs the Graph-augmented RAG pipeline to generate treatment advice."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health():
    model_ok  = await check_model_service()
    chroma_ok = chromadb_status()
    overall   = "ok" if (model_ok and chroma_ok == "ok") else "degraded"

    if overall != "ok":
        log.warning(
            "Health degraded — model_service=%s chromadb=%s",
            "ok" if model_ok else "unavailable",
            chroma_ok,
        )

    return HealthResponse(
        status=overall,
        model_service="ok" if model_ok else "unavailable",
        chromadb=chroma_ok,
        llm_provider=LLM_PROVIDER,
    )


# ---------------------------------------------------------------------------
# POST /analyze  — full pipeline
# ---------------------------------------------------------------------------

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(
    image:         UploadFile      = File(...,  description="Leaf image (jpg/png)"),
    plant_type:    Optional[str]   = Form(None, description="Skip Stage 2 if known, e.g. 'Tomato'"),
    model_version: str             = Form("v3", description="Model version: v2 or v3"),
    user_message:  Optional[str]   = Form(None, description="User question (optional)"),
    session_id:    Optional[str]   = Form(None, description="Reuse an existing session"),
):
    log.info(
        "analyze — file=%s plant_type=%s model_version=%s session_id=%s",
        image.filename, plant_type, model_version, session_id,
    )

    # 1. Read image bytes
    image_bytes = await image.read()

    # 2. Call model service
    try:
        raw = await call_predict(
            image_bytes=image_bytes,
            filename=image.filename or "image.jpg",
            plant_type=plant_type,
            model_version=model_version,
        )
        log.info(
            "model-service response — plant=%s disease=%s confidence=%.3f",
            raw.get("plant_type"), raw.get("disease"), raw.get("disease_confidence"),
        )
    except httpx.ConnectError:
        log.error("model-service unreachable:\n%s", traceback.format_exc())
        raise HTTPException(
            status_code=503,
            detail="Model service is unreachable. Make sure it is running on MODEL_SERVICE_URL.",
        )
    except httpx.HTTPStatusError as exc:
        log.error(
            "model-service returned HTTP %s: %s\n%s",
            exc.response.status_code, exc.response.text, traceback.format_exc(),
        )
        raise HTTPException(
            status_code=502,
            detail=f"Model service error {exc.response.status_code}: {exc.response.text}",
        )

    # 3. Parse into disease_context
    disease_context = parse_prediction(raw)
    log.info("parsed disease_context=%s", disease_context)

    # 4. Get or create session → chatbot (graph_enabled=True)
    sessions = get_session_store()
    sid, chatbot = sessions.get_or_create(session_id)
    log.info("session=%s (active sessions: %d)", sid, sessions.active_count())

    # 5. Run graph RAG detection turn
    query = user_message or "What should I do about this disease?"
    log.info("RAG query=%r", query)
    try:
        result = chatbot.chat(user_query=query, disease_context=disease_context)
        log.info("RAG mode=%s provider=%s sources=%s", result["mode"], result["provider"], result["sources"])
    except Exception:
        log.error("RAG pipeline error:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail="RAG pipeline error — check server logs.")

    # 6. Build response
    top5 = [
        {"disease": e.get("disease", ""), "confidence": e.get("confidence", 0.0)}
        for e in raw.get("disease_top5", [])
    ]

    return AnalyzeResponse(
        session_id=sid,
        detection=DetectionResult(
            plant_type=disease_context["plant_type"],
            disease_name=disease_context["disease_name"],
            confidence=disease_context["confidence"],
            severity=disease_context["severity"],
            is_healthy=raw.get("is_healthy", False),
            additional_detail=disease_context.get("additional_detail"),
            inference_time_ms=raw.get("inference_time_ms"),
            top5=top5,
        ),
        rag=RAGResult(
            answer=result["answer"],
            sources=result["sources"],
            mode=result["mode"],
            provider=result["provider"],
        ),
    )


# ---------------------------------------------------------------------------
# POST /chat  — free-form follow-up
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    log.info("chat — session_id=%s message=%r", body.session_id, body.message[:80])

    sessions = get_session_store()
    sid, chatbot = sessions.get_or_create(body.session_id)

    if sid != body.session_id:
        log.warning("Session not found or expired: %s", body.session_id)
        raise HTTPException(
            status_code=404,
            detail=f"Session '{body.session_id}' not found or expired. Start a new session via POST /analyze.",
        )

    try:
        result = chatbot.chat(user_query=body.message)
        log.info("chat RAG mode=%s provider=%s sources=%s", result["mode"], result["provider"], result["sources"])
    except Exception:
        log.error("RAG chat error:\n%s", traceback.format_exc())
        raise HTTPException(status_code=500, detail="RAG pipeline error — check server logs.")

    return ChatResponse(
        session_id=body.session_id,
        rag=RAGResult(
            answer=result["answer"],
            sources=result["sources"],
            mode=result["mode"],
            provider=result["provider"],
        ),
    )


# ---------------------------------------------------------------------------
# DELETE /session/{session_id}
# ---------------------------------------------------------------------------

@app.delete("/session/{session_id}")
async def delete_session(session_id: str):
    sessions = get_session_store()
    found = sessions.delete(session_id)
    if not found:
        log.warning("Delete requested for unknown session: %s", session_id)
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    log.info("Session deleted: %s", session_id)
    return {"deleted": session_id}
