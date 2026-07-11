import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM provider selection
# ---------------------------------------------------------------------------
# Set LLM_PROVIDER in your .env to switch models without changing any code.
# Allowed values: anthropic | openai | gemini
LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic")

# Shared generation settings (used by all providers)
MAX_TOKENS:  int   = int(os.getenv("MAX_TOKENS", "4096"))
TEMPERATURE: float = 0.7

# --- Anthropic (Claude) ---
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL:   str = os.getenv("ANTHROPIC_MODEL",   "claude-opus-4-6")

# --- OpenAI (ChatGPT) ---
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL:   str = os.getenv("OPENAI_MODEL",   "gpt-4o")

# --- Google Gemini ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL:   str = os.getenv("GEMINI_MODEL",   "gemini-2.0-flash")

# ---------------------------------------------------------------------------
# Embeddings  (local, no API key needed)
# ---------------------------------------------------------------------------
# paraphrase-multilingual-MiniLM-L12-v2 supports 50+ languages including
# Vietnamese, so Vietnamese queries correctly match English knowledge chunks.
EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"

# ---------------------------------------------------------------------------
# Vector Store  (ChromaDB)
# ---------------------------------------------------------------------------
# CHROMA_USE_SERVER=true  → connect to ChromaDB running in Docker (HttpClient)
# CHROMA_USE_SERVER=false → use a local file-based DB (PersistentClient)
CHROMA_USE_SERVER:  bool = os.getenv("CHROMA_USE_SERVER", "true").lower() == "true"
CHROMA_HOST:        str  = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT:        int  = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_PERSIST_DIR: str  = "./chroma_db"   # used only when CHROMA_USE_SERVER=false
COLLECTION_NAME:    str  = "plant_disease_knowledge"

# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
# Chunking strategy: fixed_size | paragraph | recursive
# recursive is recommended for Wikipedia-style structured documents.
CHUNKING_STRATEGY: str = os.getenv("CHUNKING_STRATEGY", "recursive")
CHUNK_SIZE:    int = 500   # max characters per chunk
CHUNK_OVERLAP: int = 50    # overlap between consecutive chunks (fixed_size / recursive)
TOP_K_RESULTS: int = 3     # chunks retrieved per query

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
DATA_DIR: str = "./data"

# ---------------------------------------------------------------------------
# Graph RAG  (Neo4j)
# ---------------------------------------------------------------------------
# GRAPH_RAG_ENABLED=true  → use Neo4j knowledge graph for detection turns
# GRAPH_RAG_ENABLED=false → dense-vector only (current default)
GRAPH_RAG_ENABLED: bool = os.getenv("GRAPH_RAG_ENABLED", "false").lower() == "true"

NEO4J_URI:      str = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER:     str = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "plant-disease")

# ---------------------------------------------------------------------------
# Detection History DB
# ---------------------------------------------------------------------------
# SQLite by default — zero infrastructure.
# Swap to PostgreSQL by changing DETECTION_DB_BACKEND (future).
DETECTION_DB_PATH:    str = os.getenv("DETECTION_DB_PATH", "detection_history.db")
DETECTION_DB_BACKEND: str = os.getenv("DETECTION_DB_BACKEND", "sqlite")

# ---------------------------------------------------------------------------
# API Server
# ---------------------------------------------------------------------------
MODEL_SERVICE_URL:     str = os.getenv("MODEL_SERVICE_URL",     "http://localhost:8001")
MODEL_SERVICE_TIMEOUT: int = int(os.getenv("MODEL_SERVICE_TIMEOUT", "30"))
API_PORT:              int = int(os.getenv("API_PORT",              "8080"))
SESSION_TTL_MINUTES:   int = int(os.getenv("SESSION_TTL_MINUTES",   "30"))

# ---------------------------------------------------------------------------
# Debug / Logging
# ---------------------------------------------------------------------------
# Set LOG_LLM_PAYLOAD=true to log every LLM call to LOG_FILE.
LOG_LLM_PAYLOAD: bool = os.getenv("LOG_LLM_PAYLOAD", "false").lower() == "true"
LOG_FILE:        str  = os.getenv("LOG_FILE", "logs/llm_calls.log")
