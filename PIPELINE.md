# RAG + LLM Pipeline — Overview

---

## System Startup (one-time)

```
Start
  │
  ├── Load embedding model (paraphrase-multilingual-MiniLM-L12-v2)
  │
  ├── Connect to ChromaDB
  │     ├── Docker (CHROMA_USE_SERVER=true)
  │     └── Local  (CHROMA_USE_SERVER=false)
  │
  ├── If ChromaDB is empty → index documents
  │     └── data/ → chunk → embed → store in ChromaDB
  │
  └── Init chatbot (empty memory, load LLM from .env)
```

---

## Two Flows

### Flow A — CV Detection Result arrives

```
CV Service
  { plant_type: "Tomato", disease_name: "Late Blight",
    confidence: 0.94, severity: "moderate",
    additional_detail: "dark water-soaked lesions" }
          │
          ▼
    Query Builder
    Expands detection into 4 targeted queries:
      Q1 → "Tomato Late Blight causes and symptoms"
      Q2 → "Tomato Late Blight treatment and fungicides"
      Q3 → "Tomato Late Blight prevention and resistant varieties"
      Q4 → "Tomato dark water-soaked lesions"  (from additional_detail)
          │
          ▼
    ChromaDB (run each query, merge, deduplicate)
      → up to 12 unique chunks, sorted by relevance score
          │
          ▼
    Build Prompt  ◄─── see "What goes into the LLM prompt" below
          │
          ▼
    LLM → structured 5-section disease report
          │
          ▼
    Return answer + sources to user
```

---

### Flow B — User types a follow-up question

```
User: "cách trị bệnh này như thế nào?"
          │
          ▼
    Single query to ChromaDB
    (user's question is the search query)
      → top-3 relevant chunks
          │
          ▼
    Build Prompt  ◄─── see "What goes into the LLM prompt" below
          │
          ▼
    LLM → conversational answer in user's language
          │
          ▼
    Return answer + sources to user
```

---

## What goes into the LLM prompt

Every call to the LLM sends three things:

```
┌─────────────────────────────────────────────────────┐
│  1. SYSTEM PROMPT (every call, never changes)        │
│                                                      │
│  "You are a plant pathology assistant.               │
│   Reply in the same language as the user.            │
│   Base answers on the provided context only.         │
│   Cite source filenames."                            │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│  2. CONVERSATION HISTORY (from memory)               │
│                                                      │
│  turn 1  user:      <detection prompt + chunks>      │
│          assistant: <disease report>                 │
│  turn 2  user:      <chat prompt + chunks>           │
│          assistant: <previous answer>                │
│  ...                                                 │
└─────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────┐
│  3. CURRENT MESSAGE (built fresh each turn)          │
│                                                      │
│  Flow A — detection:                                 │
│    • Detection facts (plant, disease, confidence)    │
│    • Retrieved chunks  [1..12]  with source + score  │
│    • Task instruction: "write a 5-section report"    │
│                                                      │
│  Flow B — chat:                                      │
│    • Retrieved chunks  [1..3]   with source + score  │
│    • User's question                                 │
└─────────────────────────────────────────────────────┘
```

---

## Memory Management

```
Session start          memory = []

After turn 1           memory = [
                         user:      <message 1>
                         assistant: <answer 1>
                       ]

After turn 2           memory = [
                         user:      <message 1>
                         assistant: <answer 1>
                         user:      <message 2>   ← new
                         assistant: <answer 2>   ← new
                       ]

After turn 20          memory hits limit (max_turns=20)
  → oldest turn dropped from the front
  → always keeps the last 20 turns

/reset or app restart  memory = []   (not persisted to disk)
```

**Why this gives the chatbot memory:**
Every LLM call receives the full history list, not just the latest message.
So when the user says *"bệnh này"* in turn 3, the LLM can look back at
turn 1 and know it refers to Late Blight.

**Cost implication:**
Each turn sends more tokens than the last.
Turn 1 = ~500 tokens. Turn 10 = ~5000 tokens. Trim at turn 20.
