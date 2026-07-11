# 🌿 Plant Disease RAG API — Full Pipeline Server

This document describes the FastAPI server that connects the **Model Service** (YOLO inference) to the **RAG chatbot** (LLM + ChromaDB), forming the complete plant disease advisory pipeline.

---

## Architecture Overview

```
Client
  │
  │  POST /analyze        (image + optional plant_type + user_message)
  ▼
RAG API Server  (this service, port 8080)
  │
  ├─── 1. POST http://model-service:8000/predict   →  YOLO detection result
  │
  ├─── 2. parse_prediction()                       →  disease_context dict
  │
  ├─── 3. chatbot.chat(disease_context=...)        →  RAG answer
  │         │
  │         ├── multi_query_retrieve()   (ChromaDB dense search)
  │         ├── build_detection_message()
  │         └── LLM.generate()
  │
  └─── 4. Return unified JSON response to client


  POST /chat              (free-form follow-up, no image)
  ▼
RAG API Server
  └─── chatbot.chat(user_query=...)   →  RAG answer (chat mode)
```

---

## Endpoints

### `GET /health`
Returns status of all downstream dependencies.

**Response:**
```json
{
  "status": "ok",
  "model_service": "ok",
  "chromadb": "ok",
  "llm_provider": "anthropic"
}
```

---

### `POST /analyze`
Full pipeline: image → detection → RAG advice.

**Request** — `multipart/form-data`:

| Field          | Type   | Required | Description                                         |
|----------------|--------|----------|-----------------------------------------------------|
| `image`        | File   | Yes      | Leaf image (jpg/png)                                |
| `plant_type`   | String | No       | Skip Stage 2 if known (e.g. `"Tomato"`)             |
| `model_version`| String | No       | `v2` or `v3` (default: `v3`)                        |
| `user_message` | String | No       | User's question (default: built-in detection prompt)|
| `session_id`   | String | No       | Reuse conversation memory across turns              |

**Response:**
```json
{
  "session_id": "abc-123",
  "detection": {
    "plant_type": "Tomato",
    "disease_name": "Early blight",
    "confidence": 0.942,
    "severity": "severe",
    "is_healthy": false,
    "top5": [
      { "disease": "Early_blight", "confidence": 0.942 },
      { "disease": "Bacterial_spot", "confidence": 0.044 }
    ],
    "inference_time_ms": 310.7
  },
  "rag": {
    "answer": "Early blight is caused by the fungus Alternaria solani...",
    "sources": ["tomato_diseases.md", "fungal_treatments.pdf"],
    "mode": "detection",
    "provider": "anthropic"
  }
}
```

---

### `POST /chat`
Free-form follow-up question within an existing session (no image).

**Request** — `application/json`:
```json
{
  "session_id": "abc-123",
  "message": "What fungicide should I use?"
}
```

**Response:**
```json
{
  "session_id": "abc-123",
  "rag": {
    "answer": "For Early blight, copper-based fungicides such as...",
    "sources": ["fungal_treatments.pdf"],
    "mode": "chat",
    "provider": "anthropic"
  }
}
```

---

### `DELETE /session/{session_id}`
Clear conversation memory for a session.

---

## File Structure

```
RAG/
├── api/
│   ├── __init__.py
│   ├── server.py          ← FastAPI app, lifespan, endpoint definitions
│   ├── dependencies.py    ← shared chatbot/vector_store instances (singleton)
│   ├── models.py          ← Pydantic request/response schemas
│   └── session_store.py   ← in-memory session → chatbot mapping
├── detection/
│   ├── parser.py          ← parse_prediction() — already exists
│   └── client.py          ← async HTTP client wrapping model-service /predict
├── config.py              ← add MODEL_SERVICE_URL here
└── docker-compose.yml     ← add rag-api service here
```

---

## Internal Flow — `/analyze`

```
1. Receive multipart/form-data (image bytes + optional fields)

2. detection/client.py
   → POST http://{MODEL_SERVICE_URL}/predict
     form: image=<bytes>, plant_type=<if given>, model_version=<if given>
   → Returns raw prediction JSON

3. detection/parser.py :: parse_prediction(raw)
   → Maps fields:
       raw.disease            → disease_context["disease_name"]  (underscore→space)
       raw.disease_confidence → disease_context["confidence"]
       raw.disease_info.severity (high/critical → "severe",
                                  medium        → "moderate",
                                  none/low      → "mild")
       raw.disease_top5[1:4]  → disease_context["additional_detail"]

4. api/session_store.py :: get_or_create(session_id)
   → Returns a PlantDiseaseRAGChatbot bound to that session

5. chatbot.chat(user_query, disease_context=disease_context)
   → Triggers _detection_turn() or _detection_turn_graph()
   → Returns { answer, sources, mode, provider }

6. Build and return unified response JSON
```

---

## Session Management

- Each `session_id` maps to one `PlantDiseaseRAGChatbot` instance.
- The chatbot holds `ConversationMemory` (last 20 turns) per session.
- If no `session_id` is provided, a new UUID is generated and returned.
- Sessions are stored **in-memory** — lost on server restart.
- Idle sessions are evicted after **30 minutes** of inactivity (TTL-based).

---

## New Config Values (add to `config.py` and `.env.example`)

| Variable              | Default                      | Description                        |
|-----------------------|------------------------------|------------------------------------|
| `MODEL_SERVICE_URL`   | `http://localhost:8001`      | Base URL of the YOLO model service |
| `MODEL_SERVICE_TIMEOUT` | `30`                       | HTTP timeout in seconds            |
| `API_PORT`            | `8080`                       | Port this server listens on        |
| `SESSION_TTL_MINUTES` | `30`                         | Idle session eviction window       |

---

## Docker Compose Addition

Add to the existing `docker-compose.yml`:

```yaml
rag-api:
  build: .
  container_name: plant_disease_rag_api
  ports:
    - "8080:8080"
  environment:
    MODEL_SERVICE_URL: http://plant_disease_model_service:8000
    CHROMA_HOST: plant_disease_chromadb
    CHROMA_PORT: 8000
    CHROMA_USE_SERVER: "true"
    LLM_PROVIDER: ${LLM_PROVIDER:-anthropic}
    ANTHROPIC_API_KEY: ${ANTHROPIC_API_KEY}
  depends_on:
    model-service:
      condition: service_healthy
    chromadb:
      condition: service_healthy
  restart: unless-stopped
  healthcheck:
    test: ["CMD-SHELL", "curl -sf http://localhost:8080/health || exit 1"]
    interval: 15s
    timeout: 10s
    retries: 5
    start_period: 40s
```

> Note: Inside Docker, services talk to each other by **container name**, not `localhost`. `MODEL_SERVICE_URL` uses `plant_disease_model_service:8000` (internal port 8000, not the host-mapped 8001).

---

## Example curl Flows

### `GET /health`
```bash
curl -s http://localhost:8080/health | python3 -m json.tool
```

Expected response:
```json
{
  "status": "ok",
  "model_service": "ok",
  "chromadb": "ok",
  "llm_provider": "gemini"
}
```

---

### `POST /analyze` — image only (minimal)
```bash
curl -s -X POST http://localhost:8080/analyze \
  -F "image=@/path/to/leaf.jpg" \
  | python3 -m json.tool
```

### `POST /analyze` — with all optional fields
```bash
curl -s -X POST http://localhost:8080/analyze \
  -F "image=@/path/to/leaf.jpg" \
  -F "plant_type=Tomato" \
  -F "model_version=v3" \
  -F "user_message=What should I do about this disease?" \
  -F "session_id=abc-123" \
  | python3 -m json.tool
```

Save the `session_id` from the response to continue the conversation:
```bash
SESSION_ID=$(curl -s -X POST http://localhost:8080/analyze \
  -F "image=@/path/to/leaf.jpg" \
  -F "plant_type=Tomato" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['session_id'])")
echo "Session: $SESSION_ID"
```

---

### `POST /chat` — follow-up within the same session
```bash
curl -s -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d "{\"session_id\": \"$SESSION_ID\", \"message\": \"Which fungicide should I use?\"}" \
  | python3 -m json.tool
```

Or with a hardcoded session ID:
```bash
curl -s -X POST http://localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "abc-123", "message": "Is this disease contagious to other plants?"}' \
  | python3 -m json.tool
```

---

### `DELETE /session/{session_id}` — clear conversation memory
```bash
curl -s -X DELETE http://localhost:8080/session/abc-123 | python3 -m json.tool
```

Expected response:
```json
{
  "deleted": "abc-123"
}
```

---

## Error Handling

| Scenario                          | HTTP Status | Behaviour                                      |
|-----------------------------------|-------------|------------------------------------------------|
| Model service unreachable         | 503         | Return error, do not call RAG                  |
| Model service returns 4xx/5xx     | 502          | Propagate message from model service           |
| RAG / LLM failure                 | 500         | Return detection result + error in `rag` field |
| Image missing from request        | 422         | FastAPI validation error                       |
| Invalid `model_version`           | 422         | FastAPI validation error                       |
| Session not found on `/chat`      | 404         | Ask client to start a new session via `/analyze` |

---

## What Is NOT in Scope Here

- Authentication / API keys for the RAG API itself (add later via FastAPI middleware)
- Persistent session storage (Redis / DB) — current design is in-memory only
- Streaming LLM responses (SSE) — current design returns full answer
- Image validation (file type, size limit) — add as middleware if needed
