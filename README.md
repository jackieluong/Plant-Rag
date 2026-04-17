# Plant Disease RAG Chatbot

RAG (Retrieval-Augmented Generation) pipeline and LLM chatbot for a plant disease detection system. Takes structured output from a CV detection service and answers questions about the detected disease using a local knowledge base.

Supports Vietnamese and English queries out of the box.

---

## Architecture

```
CV Detection Result
  { plant_type, disease_name, confidence, severity }
          │
          ▼
    Query Builder          ← expands detection into 3 aspect queries
          │                   (causes / treatment / prevention)
          ▼
    ChromaDB (Docker)      ← multilingual vector similarity search
          │
          ▼
    LLM (Claude / GPT-4o / Gemini)   ← synthesizes answer in user's language
          │
          ▼
    Structured Disease Report + follow-up chat
```

---

## Project Structure

```
RAG/
├── config.py                   # all settings (models, ports, paths)
├── main.py                     # CLI entry point
├── docker-compose.yml          # ChromaDB vector database
├── requirements.txt
├── .env.example                # copy to .env and fill API keys
│
├── rag/
│   ├── document_loader.py      # load PDF / TXT / MD from data/
│   ├── text_splitter.py        # split docs into overlapping chunks
│   ├── embeddings.py           # sentence-transformers wrapper
│   ├── vector_store.py         # ChromaDB client (server or local)
│   └── query_builder.py        # expand detection → multiple queries
│
├── chatbot/
│   ├── chatbot.py              # main chatbot class (detection + chat modes)
│   ├── memory.py               # conversation history
│   ├── prompt_builder.py       # builds LLM prompts for both modes
│   └── llm/
│       ├── base.py             # abstract BaseLLM interface
│       ├── factory.py          # create_llm() — picks provider from config
│       ├── anthropic_llm.py    # Claude
│       ├── openai_llm.py       # ChatGPT
│       └── gemini_llm.py       # Gemini
│
├── data/
│   ├── wikipedia/              # auto-downloaded disease articles
│   ├── manual/                 # add your own PDFs here
│   └── plant_diseases.txt      # sample fallback knowledge
│
└── scripts/
    └── download_knowledge.py   # download 37 Wikipedia disease articles
```

---

## Quick Start

### 1. Create and activate Conda environment
```bash
conda create -n plant-rag python=3.11 -y
conda activate plant-rag
pip install -r requirements.txt
```

### 2. Configure environment variables
```bash
cp .env.example .env
```
Edit `.env`:
```
LLM_PROVIDER=anthropic          # anthropic | openai | gemini
ANTHROPIC_API_KEY=sk-ant-...

CHROMA_USE_SERVER=true          # true = Docker, false = local files
```

### 3. Start ChromaDB
```bash
docker compose up -d
```

### 4. Download knowledge base
```bash
python scripts/download_knowledge.py
```

### 5. Index documents
```bash
python main.py --reindex
```

### 6. Run
```bash
python main.py           # interactive chat
python main.py --demo    # demo with a pre-built detection result
```

---

## LLM Providers

Switch provider by changing `LLM_PROVIDER` in `.env` — no code changes needed.

| Provider | `.env` value | Key variable |
|---|---|---|
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` |
| OpenAI ChatGPT | `openai` | `OPENAI_API_KEY` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` |

Default model per provider can be overridden in `.env`:
```
ANTHROPIC_MODEL=claude-opus-4-6
OPENAI_MODEL=gpt-4o
GEMINI_MODEL=gemini-2.0-flash
```

---

## Adding a New LLM Provider

1. Create `chatbot/llm/your_provider_llm.py` subclassing `BaseLLM`
2. Implement `generate(messages, system_prompt) -> str` and `provider` property
3. Add one `if` branch in `chatbot/llm/factory.py`

Nothing else needs to change.

---

## Knowledge Base

Documents in `data/` are loaded, chunked, embedded, and stored in ChromaDB.

**Auto-download 37 Wikipedia articles (tomato, rice, wheat, maize, apple, grape, citrus):**
```bash
python scripts/download_knowledge.py           # download all
python scripts/download_knowledge.py --list    # preview catalogue
python scripts/download_knowledge.py --force   # re-download all
```

**Add your own documents:**
Drop `.pdf`, `.txt`, or `.md` files into `data/manual/`, then:
```bash
python main.py --reindex
```

---

## Multilingual Support

The embedding model `paraphrase-multilingual-MiniLM-L12-v2` supports 50+ languages. You can ask questions in Vietnamese (or any other language) even though the knowledge base is in English — the model maps cross-lingual queries to the same vector space.

The LLM automatically replies in the language you used to ask.

---

## ChromaDB — Docker vs Local

| Mode | When to use | How to enable |
|---|---|---|
| Docker (default) | Development, production | `CHROMA_USE_SERVER=true` + `docker compose up -d` |
| Local files | Offline / no Docker | `CHROMA_USE_SERVER=false` |

Data persists in a Docker named volume (`chroma_data`) across restarts.

---

## Integration with CV Detection Service

The chatbot exposes two modes via `PlantDiseaseRAGChatbot.chat()`:

**Detection mode** — called automatically when CV service returns a result:
```python
chatbot.chat(
    user_query="",
    disease_context={
        "plant_type":        "Tomato",
        "disease_name":      "Late Blight",
        "confidence":        0.94,
        "severity":          "moderate",
        "additional_detail": "dark water-soaked lesions",
    }
)
# Returns structured 5-section disease report
```

**Chat mode** — free-form follow-up questions:
```python
chatbot.chat(user_query="What fungicide should I use?")
```
