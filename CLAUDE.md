# CLAUDE.md — Project Guide for Claude Code

This file gives Claude Code the context needed to work on this project without re-deriving it from scratch.

---

## What this project is

A **RAG + LLM chatbot** component of a larger plant disease detection system. The CV service (separate project) detects plant diseases from images and returns structured results. This project takes those results, retrieves relevant knowledge, and generates actionable advice via an LLM.

---

## Key architectural decisions already made

### LLM abstraction
All LLM providers go through `chatbot/llm/base.py` (`BaseLLM`). Never call provider SDKs directly outside their respective files in `chatbot/llm/`. The factory `chatbot/llm/factory.py` is the only place that imports concrete classes.

### Two chatbot modes
`PlantDiseaseRAGChatbot.chat()` has two internal paths:
- `_detection_turn()` — triggered when `disease_context` is passed; uses multi-query retrieval from `rag/query_builder.py`
- `_chat_turn()` — free-form follow-up; uses single-query retrieval

Do not collapse these into one path — they have different retrieval strategies and prompt formats.

### Multi-query retrieval
When a detection result arrives, `rag/query_builder.py` expands it into 3–4 aspect queries (causes, treatment, prevention, symptom detail). This is intentional — a single query misses relevant chunks. Do not simplify this back to one query.

### Embedding model
Using `paraphrase-multilingual-MiniLM-L12-v2` (not `all-MiniLM-L6-v2`). This is intentional for Vietnamese language support. Do not change it without also wiping and re-indexing ChromaDB.

### ChromaDB connection modes
`CHROMA_USE_SERVER=true` → `HttpClient` to Docker container.
`CHROMA_USE_SERVER=false` → `PersistentClient` to local `./chroma_db/`.
Both are handled in `rag/vector_store.py:_connect()`. Keep both modes working.

---

## File responsibilities

| File | Responsibility |
|---|---|
| `config.py` | Single source of truth for all settings. Read from env vars with defaults. |
| `rag/document_loader.py` | Load PDF/TXT/MD from `data/` recursively |
| `rag/text_splitter.py` | 500-char chunks, 50-char overlap |
| `rag/embeddings.py` | Wrap sentence-transformers, return plain `List[float]` |
| `rag/vector_store.py` | ChromaDB wrapper — `add_chunks()`, `search()`, `clear()` |
| `rag/query_builder.py` | `build_retrieval_queries()` and `multi_query_retrieve()` |
| `chatbot/memory.py` | Conversation history as `List[Dict]` for LLM API |
| `chatbot/prompt_builder.py` | `build_detection_message()` and `build_user_message()` |
| `chatbot/chatbot.py` | Orchestrates RAG + LLM + memory |
| `chatbot/llm/base.py` | `BaseLLM` ABC — `generate(messages, system_prompt) -> str` |
| `chatbot/llm/factory.py` | `create_llm(provider)` — only coupling point |
| `main.py` | CLI — `--demo`, `--reindex`, interactive loop |
| `scripts/download_knowledge.py` | Download 37 Wikipedia disease articles to `data/wikipedia/` |

---

## How to add a new LLM provider

1. Create `chatbot/llm/<name>_llm.py` subclassing `BaseLLM`
2. Implement `generate(messages, system_prompt) -> str` and `provider` property
3. Add one `if selected == "<name>"` branch in `chatbot/llm/factory.py`
4. Add `<NAME>_API_KEY` and `<NAME>_MODEL` to `config.py` and `.env.example`

---

## How to add new knowledge

Drop `.pdf`, `.txt`, or `.md` files into `data/manual/`, then run:
```bash
python main.py --reindex
```

Or extend the catalogue in `scripts/download_knowledge.py` and re-run it.

---

## Environment setup

```bash
conda create -n plant-rag python=3.11 -y
conda activate plant-rag
pip install -r requirements.txt
cp .env.example .env   # then fill in API keys
docker compose up -d   # start ChromaDB
python main.py --reindex
python main.py --demo
```

---

## Important rules when modifying this code

- **Never** hardcode API keys or model names — always use `config.py` values.
- **Never** import `anthropic`, `openai`, or `google.generativeai` outside `chatbot/llm/`.
- **Never** change the embedding model without also running `--reindex` — old vectors become invalid.
- **Always** keep `CHROMA_USE_SERVER=false` fallback working for offline use.
- The system prompt in `chatbot/prompt_builder.py` instructs the LLM to reply in the user's language — do not remove this instruction.
- `data/README.md` explains the knowledge base folder layout — keep it in sync if folders change.
- **Never** silence exceptions with a bare `except: pass`. Every `except` block must log the error with `print(f"[ClassName] <context>: {exc}")` before returning a fallback. This applies to all files — especially cache I/O, LLM calls, and Neo4j queries.
- `BaseLLM.generate()` accepts an optional `max_tokens` override — use it for extraction tasks that need large outputs (e.g. `EntityExtractor` passes `max_tokens=4096`).

---

## Known issues / decisions pending

- No hybrid search yet (BM25 + dense). Currently dense-only via ChromaDB.
- No re-ranker. Top-k chunks are ranked by cosine distance only.
- No detection history database (PostgreSQL). Detection results are not persisted.
- No feedback loop from user ratings back to CV retraining pipeline.

## Planned future work (do not implement unless explicitly asked)

### Detection History DB (PostgreSQL / SQLite)
Store every CV detection result: plant_type, disease_name, confidence,
severity, image_path, timestamp, user_feedback.
Two purposes:
  1. Analytics — which diseases are most common, by region/season.
  2. CV retraining — flagged wrong detections become training data.

### GraphRAG upgrade
Researched paper: "Crop GraphRAG" (Frontiers in Plant Science, 2025).
Technique: extract entities (Disease, Pathogen, Symptom, Treatment) and
relationships (caused_by, treated_by, spreads_via) from documents using
an LLM, build a knowledge graph, use Leiden community detection, retrieve
via adjacency subgraph traversal instead of cosine similarity.

When to implement:
  - Knowledge base grows beyond ~200 disease records.
  - Detection history DB is live — those records become graph nodes too
    (each detection event links plant_type → disease_name → treatment used).
  - Users start asking cross-disease queries
    ("which diseases share the same fungicide?").

Do NOT implement GraphRAG before the detection history DB exists —
the detection data is what makes the graph rich enough to be useful.

---

## What the CV detection service sends

```python
{
    "plant_type":        str,    # e.g. "Tomato"
    "disease_name":      str,    # e.g. "Late Blight"
    "confidence":        float,  # 0.0 – 1.0
    "severity":          str,    # "mild" | "moderate" | "severe" (optional)
    "additional_detail": str,    # free text from CV model (optional)
}
```

This dict is passed as `disease_context` to `PlantDiseaseRAGChatbot.chat()`.
