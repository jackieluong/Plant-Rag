# GraphRAG — Design for Plant Disease System

This document describes how GraphRAG would replace or augment the current dense-vector RAG once the Detection History DB is in place.

---

## Why GraphRAG?

The current pipeline retrieves chunks by cosine similarity — it finds text that *sounds like* the query. It cannot answer:

- "Which diseases on tomatoes share the same fungicide?"
- "What pathogens spread via the same vector?"
- "Which treatments have been most used for severe rice diseases in recent detections?"

These require **traversing relationships**, not matching text. A knowledge graph makes those traversals possible.

---

## Graph Schema

```
                        ┌──────────────┐
                        │    Crop      │
                        │  (e.g. Rice) │
                        └──────┬───────┘
                               │ has_disease
                               ▼
┌────────────┐   caused_by   ┌──────────────┐   treated_by   ┌─────────────┐
│  Pathogen  │◄──────────────│   Disease    │───────────────►│  Treatment  │
│(Phytophthora)              │(Late Blight) │                │(Metalaxyl)  │
└────────────┘               └──────┬───────┘                └─────────────┘
                                    │ has_symptom
                                    ▼
                             ┌──────────────┐
                             │   Symptom    │
                             │(brown lesion)│
                             └──────────────┘
                                    ▲
                                    │ observed_in
                             ┌──────────────┐
                             │  Detection   │   ← from Detection History DB
                             │  Event       │
                             │ (image_id,   │
                             │  timestamp,  │
                             │  confidence, │
                             │  severity)   │
                             └──────────────┘
```

### Node types

| Node | Source | Key attributes |
|---|---|---|
| `Crop` | Wikipedia / manual docs | name, latin_name |
| `Disease` | Wikipedia / manual docs | name, type (fungal/bacterial/viral) |
| `Pathogen` | Wikipedia / manual docs | name, species |
| `Symptom` | Wikipedia / manual docs | description |
| `Treatment` | Wikipedia / manual docs | name, chemical_class, dosage |
| `DetectionEvent` | Detection History DB | image_id, confidence, severity, timestamp, user_feedback |

### Edge types

| Edge | From → To | Source |
|---|---|---|
| `has_disease` | Crop → Disease | Documents |
| `caused_by` | Disease → Pathogen | Documents |
| `has_symptom` | Disease → Symptom | Documents |
| `treated_by` | Disease → Treatment | Documents |
| `spreads_via` | Pathogen → Pathogen/Symptom | Documents |
| `observed_in` | Symptom → DetectionEvent | DB join |
| `applied_to` | Treatment → DetectionEvent | DB (if user logs treatment used) |

---

## How Retrieval Changes

### Current (dense-vector RAG)

```
User query ──► embed query ──► cosine search ──► top-k text chunks ──► LLM
```

### With GraphRAG

```
Detection result
  { plant_type, disease_name, severity }
       │
       ▼
1. Anchor nodes — find Disease + Crop nodes in graph
       │
       ▼
2. Subgraph extraction — traverse 1-2 hops:
   Disease → Pathogen (caused_by)
   Disease → Treatment (treated_by)
   Disease → Symptom  (has_symptom)
   Disease → DetectionEvent (observed_in, recent N events)
       │
       ▼
3. Community summary — Leiden algorithm groups tightly connected
   nodes (e.g. all fungal diseases of tomato); retrieve the
   community's pre-computed summary as extra context
       │
       ▼
4. Assemble context:
   - Subgraph facts (structured)
   - Community summary (narrative)
   - Dense-vector chunks (existing RAG, as fallback)
       │
       ▼
5. LLM generates answer with richer, relationship-aware context
```

---

## Detection History as Graph Nodes

Every CV detection saved to the DB becomes a `DetectionEvent` node and is linked into the graph:

```python
# Pseudocode — what happens when a detection is saved
detection = {
    "plant_type": "Lúa",
    "disease_name": "Đạo ôn",
    "confidence": 0.96,
    "severity": "severe",
    "timestamp": "2026-04-10T08:00:00",
}

# 1. Look up existing Disease node
disease_node = graph.find("Disease", name="Đạo ôn")

# 2. Create DetectionEvent node
event_node = graph.create("DetectionEvent", **detection)

# 3. Link it
graph.create_edge(event_node, "observed_in", disease_node)
```

### What this unlocks

- **Frequency analytics**: "Đạo ôn was detected 47 times this month, 80% severe" — the graph query traverses all `DetectionEvent` nodes linked to the disease.
- **Treatment effectiveness**: If the app asks users what treatment they applied, those edges let the graph answer "Metalaxyl was used in 90% of severe Late Blight cases".
- **Seasonal patterns**: `DetectionEvent.timestamp` lets the graph surface "this disease peaks in humid season".
- **CV retraining**: Flag wrong detections (`user_feedback = wrong`) → those `DetectionEvent` nodes become the candidate pool for retraining data.

---

## Build Pipeline

```
Step 1 — Entity extraction (one-time, or nightly batch)
──────────────────────────────────────────────────────
  For each document chunk:
    LLM extracts: entities (Disease, Pathogen, Treatment, Symptom)
                  relations (caused_by, treated_by, has_symptom …)
    → insert into graph DB (Neo4j or NetworkX for prototyping)

Step 2 — Community detection (Leiden algorithm)
────────────────────────────────────────────────
  Run on the full graph → assign each node a community_id
  For each community:
    LLM generates a short summary paragraph
    → stored as a node attribute (community_summary)

Step 3 — Detection event ingestion (real-time)
───────────────────────────────────────────────
  When Detection History DB gets a new row:
    → create DetectionEvent node
    → link to Disease node (and Crop node)

Step 4 — Retrieval (per query)
───────────────────────────────
  Anchor → subgraph extract → community summary → LLM
```

---

## Implementation Prerequisites

| Prerequisite | Status |
|---|---|
| Dense-vector RAG | Done |
| Detection History DB (PostgreSQL / SQLite) | **Not yet built** |
| Graph DB (Neo4j or NetworkX) | Not started |
| Entity extraction LLM pass over documents | Not started |
| Leiden community detection | Not started |

**Do not start GraphRAG until the Detection History DB is live.**  
The detection events are what make the graph significantly richer than a knowledge graph built from documents alone.

---

## Suggested Tech Stack

| Component | Option A (simple) | Option B (production) |
|---|---|---|
| Graph storage | NetworkX (in-memory) | Neo4j (persistent, Cypher queries) |
| Entity extraction | Gemini / Claude with JSON output mode | Fine-tuned NER model |
| Community detection | `graspologic` (Leiden) | Same |
| Graph–vector hybrid | Manual merge in Python | LangChain `Neo4jGraph` + vector index |

Start with NetworkX for prototyping — no extra Docker container. Migrate to Neo4j when the graph exceeds ~10k nodes or when concurrent access is needed.

---

## Reference

> Jiao et al., *"Crop GraphRAG: A Graph-Enhanced Retrieval-Augmented Generation System for Crop Disease Diagnosis"*, Frontiers in Plant Science, 2025.

Key techniques used:
- LLM-driven entity/relation extraction from agronomic documents
- Leiden community detection for hierarchical summaries
- Subgraph traversal replacing cosine-only retrieval
- Hybrid graph + dense retrieval for queries that don't match named entities

---

---

## Paper Deep-Dive: Crop GraphRAG Pipeline (Jiao et al., 2025)

> This section documents the exact pipeline from the paper so we can use it as a precise implementation blueprint.
> Do not implement anything here until the Detection History DB is live.

---

### Overview

The paper proposes **Crop GraphRAG** — a two-mode retrieval system (local + global) built on top of a hierarchically structured knowledge graph of plant disease entities. It outperforms naive RAG by +16.8% accuracy (89.4% vs 72.6%) and dramatically outperforms LLM-only on traceability.

---

### Phase 1 — Indexing Pipeline (Offline Build)

This is the pipeline that transforms raw documents into a queryable knowledge graph. Run once, or nightly in batch.

```
Raw Documents
     │
     ▼
Step 1: Text Chunking
     │
     ▼
Step 2: Entity & Relation Extraction  (LLM per chunk → triples)
     │
     ▼
Step 3: Element Summarization         (entity linking + unified descriptions)
     │
     ▼
Step 4: Graph Community Detection     (Leiden algorithm)
     │
     ▼
Step 5: Community Summarization       (two-level: leaf + higher-level)
     │
     ▼
Outputs: entity table, relation table, text units,
         community metadata, community reports
```

---

#### Step 1 — Text Chunking

- Convert raw documents (PDFs, web articles, guidelines) into a structured CSV: columns `id` and `text`
- Clean: remove noise, redundancy, invalid content
- Chunk with fixed size + overlap to preserve entities/relations that span boundaries
- Formula: `chunks = ⌊(L + S − 1) / (S − overlap)⌋` where L = text length, S = chunk size
- Texts grouped by source ID: `T_i = {t₁, t₂, ..., t_n}` to preserve logical continuity

**Status:** Implemented in `rag/chunking/recursive.py` using `RecursiveCharacterTextSplitter`.
500-char chunks, 50-char overlap, separators `["\n==", "\n##", "\n\n", "\n", ".", " ", ""]`.
Strategy is configurable via `CHUNKING_STRATEGY` env var (fixed_size | paragraph | recursive).

---

#### Step 2 — Entity & Relation Extraction ✅ DONE

The LLM processes each chunk and outputs structured triples `(head entity, relation, tail entity)`.

**Entity types defined in the paper:**

| Type | Examples |
|---|---|
| Crop | Rice, Wheat, Maize, Tomato, Potato |
| Disease | Rice Blast, Late Blight, Wheat Stem Rust |
| Pathogen | *Phytophthora infestans*, Rice blast fungus |
| Insect Pest | Rice stem borer, wheat thrips |
| Symptom | Root rot, dark lesions, hollow stem |
| Control Measure | Metalaxyl, crop rotation, biopesticides |

**Relation types (top 5 by frequency):**

| Relation | Approx. frequency |
|---|---|
| Disease infects crop | ~18% |
| Pest damages crop | ~15% |
| Control measure targets pest/disease | ~12% |
| Disease associated with environmental factor | ~8% |
| Pathogen causes disease | — |

**Extraction prompt structure (verbatim from paper):**

```
Given a text document and a list of entity types related to crop pest and disease
activities, identify all entities of specified types in the text and the
relationships between these entities.

[Step 1] Identify all entities. For each identified entity, extract:
  - entity name
  - entity type (Crop | Disease | Pathogen | Pest | Symptom | Control Measure)
  - entity description

[Step 2] From the entities in Step 1, identify all *explicitly related*
  (source entity, target entity) pairs and their relation type.

[Step 3] Return a single list of all entities and relationships.

[Step 4] When complete, output {completion_delimiter}.
```

Output: list of JSON triples `{"head": ..., "relation": ..., "tail": ...}`

**LLM used in paper:** Qwen3-30B. We will use whichever is set in `LLM_PROVIDER`.

---

#### Step 3 — Element Summarization ✅ DONE

- Entity linking: the same disease/pathogen may be mentioned across many chunks under slightly different names
- Aggregate all descriptions of the same entity across all chunks
- LLM generates a single unified summary per entity
- Token upper bound enforced: excess truncated to context window limit
- Output: `Summary_set = {(entity_id, entity_name, unified_summary)}`

**Purpose:** Without this step, the graph has duplicate nodes (e.g., "Rice Blast", "rice blast disease", "blast of rice") and fragmented descriptions. Element summarization collapses them.

**Our mapping:** After extraction, run a deduplication + merge pass before community detection. We can do this in `graph/entity_extractor.py` post-processing.

---

#### Step 4 — Graph Community Detection (Leiden Algorithm)

- Build weighted undirected graph `G = (V, E, w)` from the extracted nodes and edges
- Run **Leiden algorithm** (not Louvain — Leiden guarantees internally well-connected communities and higher partition quality)
- Modularity objective:

```
Q = 1/(2m) × Σ_ij [ (A_ij − γ(k_i × k_j)/(2m)) × δ(c_i, c_j) ]
```

Where:
- `A_ij` = adjacency (1 if edge exists, 0 otherwise)
- `k_i` = degree of node i
- `m` = total edge weight
- `γ` = resolution parameter (default 1.0)
- `δ(c_i, c_j)` = 1 if nodes in same community

- Threshold: Q > 0.3 indicates meaningful community structure
- Result: hierarchical partition `P = {C₁, C₂, ..., C_k}`

**Why Leiden over Louvain:**
> "Louvain can produce poorly connected or even disconnected communities. Leiden addresses this instability and produces better connected, more reliable communities with higher partition quality and faster convergence."

**Our mapping:** We currently use `python-louvain`. For production, we should switch to `leidenalg` (requires `igraph`). For now: `pip install leidenalg python-igraph`.

---

#### Step 5 — Community Summarization (Two-Level Hierarchy)

**Leaf communities** (bottom level):
```
Input:  text_chunks belonging to community
      + element_summaries of member entities
      + graph structure (entity attributes + inter-entity relations)

Process: S_leaf = LLM(prompt_community, text_chunks ∪ element_summaries, graph_structure)

Output: summary covering:
  - core theme of the community
  - principal entities and their roles
  - key relationships between entities
  - salient information (treatments, risks, etc.)
```

**Higher-level communities** (aggregated):
```
Input:  merged leaf-community summaries (NOT element summaries or raw graph)

Process: S_higher = LLM(merged_leaf_summaries)

Output: macro-level synopsis of the disease group
```

**Why two levels:**
- Leaf summaries: precise, entity-focused, used for local queries
- Higher-level summaries: broad overview, used for global/analytical queries
- Hierarchical approach "reduces computational complexity and provides macro-level synopsis, significantly accelerating retrieval"

---

### Phase 2 — Query/Retrieval Pipeline (Runtime)

At query time, the system selects one of two retrieval modes based on query type.

```
User Query
     │
     ├── Factual / entity-specific ──► LOCAL QUERY path
     │
     └── Analytical / cross-disease ──► GLOBAL QUERY path
```

---

#### Local Query Path (Factual Questions)

> e.g., "Which fungicides control wheat powdery mildew?"

```
1. Embed user query → query vector q = encode(question)

2. Compute cosine similarity to all entity embeddings:
   sim(q, e_i) = (q · e_i) / (‖q‖ × ‖e_i‖)

3. Select anchor entity: e* = argmax_i sim(q, e_i)

4. Extract 1-hop subgraph:
   G_1hop = { e* } ∪ { all entities directly connected to e* }
             ∪ { all relations on those edges }

5. Retrieve supporting context:
   context = source_text_fragments ∪ community_summaries_of_e*

6. Consolidate into a structured data table

7. Build prompt:
   [domain prompt template] + [data table] → LLM → precise answer
```

**Our mapping:** `graph/graph_retriever.py` already implements steps 3–5 via Cypher. We need to add entity embedding lookup (step 2) — currently we rely on the disease name string match instead.

---

#### Global Query Path (Analytical / Cross-Disease Questions)

> e.g., "Summarise the principal disease threats to maize in humid climates."

```
1. Start at top level of community hierarchy

2. For each community C_j at the top level:
   score(C_j) = LLM(relevance_prompt, C_j.summary, question)
   → score is discrete 0–5

3. Apply pruning threshold:
   - threshold set to achieve 100% recall of relevant communities (score ≥ 3)
   - while filtering 76% of irrelevant communities (score < 3)
   - theoretical basis: Bayesian expected-risk minimisation

4. For each community passing threshold:
   → recursively traverse downward
   → add child communities to scoring queue
   → collect all relevant summaries bottom-up

5. Aggregate partial answers from summaries

6. Conflict resolution:
   - weighted consistency optimisation
   - retrieval re-ranking (prioritise high-weight evidence)
   - resolves contradictions between community summaries

7. Synthesise into final answer
```

**Our mapping:** Not yet implemented. This is the more powerful path for questions like "which diseases affect the same crop?" or "summarise all fungal diseases in our detection history".

---

### Evaluation Results (from paper)

| Method | Accuracy | Recall | F1 | BLEU-4 | Response Time |
|---|---|---|---|---|---|
| **Crop GraphRAG (Full)** | **89.4%** | **86.7%** | **88.0%** | **0.68** | **4.5s** |
| Without community summaries | 77.2% | 75.5% | 76.4% | 0.48 | 3.9s |
| Without knowledge graph | 84.1% | 80.5% | 82.2% | 0.59 | 4.1s |
| Naive RAG | 72.6% | 68.3% | 70.3% | 0.41 | 3.2s |
| LLM-only (DeepSeek-R1) | — | — | — | — | — |

**Key insight:** Removing community summaries caused the biggest drop (−12.2% accuracy). The community hierarchy is the most valuable component — more valuable than the graph itself.

---

### Implementation Plan for Our System

Based on the paper, here is the prioritised build order:

```
Priority 1 — Already done
─────────────────────────
✅ Dense-vector RAG (ChromaDB + sentence-transformers)
✅ Multi-query retrieval
✅ Detection history DB (SQLite)
✅ Text chunking (Step 1) — rag/chunking/recursive.py, 500-char / 50-char overlap

Priority 2 — Implement next
────────────────────────────
✅ Entity & relation extraction (Step 2) — graph/entity_extractor.py
    → 4-step paper prompt, 6 entity types (added Pest), descriptions stored per node
    → MERGE into Neo4j, SHA-256 cache for resume, allow-list injection prevention

✅ Element summarisation (Step 3) — graph/element_summarizer.py
    → Queries nodes with multiple descriptions, LLM merges into single summary
    → Single-description nodes promoted directly (no LLM call wasted)

□ Leiden community detection (Step 4)
    → Switch from python-louvain → leidenalg
    → Store community_id on entity nodes

□ Community summarisation — LEAF LEVEL (Step 5a)
    → This is the highest-value component (per ablation study)
    → Store community summaries in Neo4j Community nodes

Priority 3 — After leaf communities work
─────────────────────────────────────────
□ Higher-level community summaries (Step 5b)
    → Merge leaf summaries upward

□ Local query path — entity embedding lookup (Phase 2a)
    → Store entity name embeddings in Neo4j
    → Use cosine similarity to find anchor node instead of string match

Priority 4 — Advanced (later)
───────────────────────────────
□ Global query path with community scoring + pruning (Phase 2b)
    → Needed for analytical / cross-disease queries
    → Implement LLM-based relevance scoring per community (0–5)
    → Implement pruning threshold (Bayesian expected-risk minimisation)

□ Conflict resolution + retrieval re-ranking (Phase 2b, step 6)
```

---

### How Community Detection Is Calculated

Community detection groups tightly connected nodes into clusters. Here is the exact
calculation used in our current implementation (`graph/community_detector.py`).

#### Step 1 — Load graph from Neo4j into NetworkX

```python
G = nx.Graph()

# Pull entity nodes
MATCH (n)
WHERE n:Disease OR n:Pathogen OR n:Treatment OR n:Crop OR n:Symptom
RETURN n.name AS name, labels(n)[0] AS label

# Pull edges between those nodes
MATCH (a)-[r]->(b)
WHERE (a:Disease OR ...) AND (b:Disease OR ...)
RETURN a.name AS src, b.name AS dst, type(r) AS rel
```

Result: an **undirected** NetworkX graph `G = (V, E)` where:
- `V` = entity node names (e.g. "Black Rot", "Botryosphaeria obtusa", "Apple")
- `E` = relationships between them (CAUSED_BY, HAS_SYMPTOM, AFFECTS_CROP, …)

#### Step 2 — Run Louvain algorithm

```python
import community as community_louvain
partition = community_louvain.best_partition(G)
# Returns: {"Black Rot": 0, "Botryosphaeria obtusa": 0, "Apple": 1, ...}
```

Louvain maximises **Modularity Q** — a score that measures how much denser connections
are *inside* a community compared to a random graph:

```
Q = Σ_c [ (edges inside community c) / (total edges)
         − (sum of degrees in c / 2 × total edges)² ]
```

A higher Q = community structure is more meaningful (Q > 0.3 is considered significant).

The algorithm runs two phases repeatedly until Q cannot be improved:

```
Phase 1 — Local Moving
  Each node starts as its own community.
  For each node i:
    Try moving i to each neighbor's community.
    Compute ΔQ for each move.
    Keep the move with highest ΔQ > 0.
  Repeat until no move improves Q.

Phase 2 — Aggregation
  Collapse each community into a single super-node.
  Build a new graph of super-nodes.
  Repeat Phase 1 on this smaller graph.
```

**Result:** a dict `{node_name: community_id}` — every node assigned to an integer group.

#### Step 3 — Filter small communities

```python
_MIN_COMMUNITY_SIZE = 3

for comm_id, members in groups.items():
    if len(members) < _MIN_COMMUNITY_SIZE:
        continue   # skip — too small to summarise meaningfully
```

#### Step 4 — LLM generates a summary per community

```python
prompt = f"""
The following entities form a tightly connected community:
  - Black Rot
  - Botryosphaeria obtusa
  - Apple
  - brown lesions

Write 2-3 sentences describing what these entities have in common.
"""
summary = llm.generate(prompt)
```

#### Step 5 — Store Community nodes in Neo4j

```cypher
MERGE (c:Community {community_id: $cid})
SET c.summary = $summary, c.size = $size

MATCH (n {name: $name})
MATCH (c:Community {community_id: $cid})
MERGE (n)-[:BELONGS_TO_COMMUNITY]->(c)
```

#### Example result

```
Black Rot        ─┐
Botryosphaeria   ─┤─[:BELONGS_TO_COMMUNITY]──► Community 0
Apple            ─┤   summary: "A group of fungal diseases
brown lesions    ─┘   affecting apple, caused by Botryosphaeria..."

Canker           ─┐
Neonectria       ─┤─[:BELONGS_TO_COMMUNITY]──► Community 2
Apple            ─┘
```

#### Why Louvain → Leiden (future upgrade)

We currently use `python-louvain` (Louvain). The paper uses **Leiden**, which fixes a known
Louvain problem: Louvain can produce internally disconnected communities. Leiden adds a
refinement phase that guarantees every community is well-connected.

To upgrade: `pip install leidenalg python-igraph` and replace `best_partition()` call in
`community_detector.py`.

---

### How We Handle Duplicate Entities Across Chunks

Because the same entity (e.g. "Black Rot") can appear in dozens of chunks, and because
the LLM can return the same entity twice within a single response, we apply three layers
of deduplication:

#### Layer 1 — Neo4j MERGE (node-level)

Every entity is written with `MERGE`, not `CREATE`:

```cypher
MERGE (n:Disease {name: $name})
ON CREATE SET n.descriptions = [$desc]
ON MATCH  SET n.descriptions = coalesce(n.descriptions, []) + [$desc]
             -- only if $desc NOT already in the list
```

No matter how many chunks mention "Black Rot", only **one node** exists in the graph.
Each new mention appends its description to the `descriptions` list if not already present.

Same logic applies to relationships:

```cypher
MATCH (a:Disease  {name: $from_name})
MATCH (b:Pathogen {name: $to_name})
MERGE (a)-[:CAUSED_BY]->(b)
```

Running this 10 times for the same pair produces **one edge**.

#### Layer 2 — In-memory dedup before Neo4j calls (`_ingest`)

The LLM occasionally returns the same entity twice in a single JSON response.
Before writing to Neo4j, `_ingest` deduplicates within the batch using Python sets:

```python
seen_entities  = set()   # (type, name.lower())
seen_relations = set()   # (from_name, relation_type, to_name)

for e in entities:
    key = (e["type"], e["name"].strip().lower())
    if key in seen_entities:
        continue
    seen_entities.add(key)
    # ... MERGE into Neo4j

for r in relations:
    key = (r["from"], r["type"], r["to"])
    if key in seen_relations:
        continue
    seen_relations.add(key)
    # ... MERGE into Neo4j
```

This reduces unnecessary round-trips to Neo4j when the LLM hallucinates duplicates.

#### Layer 3 — ElementSummarizer (description-level)

After all chunks are processed, each node may have accumulated many descriptions
from different chunks. `element_summarizer.py` (Step 3) collapses them:

```
Node before summarization:
  Disease {
    name: "Black Rot",
    descriptions: [
      "fungal disease affecting apple fruit",       ← chunk 1
      "causes dark sunken lesions on fruit",         ← chunk 3
      "overwinters in mummified fruit on tree",      ← chunk 7
    ]
  }

After ElementSummarizer:
  Disease {
    name: "Black Rot",
    summary: "Black Rot is a fungal disease of apple caused by
              Botryosphaeria obtusa. It causes dark sunken lesions
              on fruit and overwinters in mummified fruit.",
    descriptions: []    ← cleared to avoid re-processing
  }
```

Nodes with only 1 description are promoted directly to `summary` with no LLM call.

#### Summary table

| Layer | Where | What it prevents |
|---|---|---|
| Neo4j `MERGE` on node | `_ingest()` in `entity_extractor.py` | Duplicate nodes across chunks |
| Neo4j `MERGE` on edge | `_ingest()` in `entity_extractor.py` | Duplicate relationships across chunks |
| In-memory `seen_*` sets | `_ingest()` in `entity_extractor.py` | Duplicate nodes/edges within same LLM response |
| `NOT $desc IN descriptions` | Cypher `ON MATCH SET` | Duplicate description strings on same node |
| ElementSummarizer | `element_summarizer.py` | Fragmented descriptions across chunks → single unified summary |

---

### Key Differences: Paper vs. Our Current Implementation

| Aspect | Paper (Crop GraphRAG) | Our Current State | Gap |
|---|---|---|---|
| Community detection | **Leiden** | python-louvain (Louvain) | Switch to `leidenalg` |
| Entity embeddings | Stored per entity, used for anchor lookup | Not stored — string match only | Add entity embeddings to Neo4j |
| Community summaries | **Two-level hierarchy** | Flat (single level) | Add higher-level pass |
| Element summarisation | Yes — dedup + merge across chunks | Not done | Add post-extraction merge step |
| Global query mode | LLM-scored community pruning | Not implemented | Future priority |
| Knowledge base | 3,000+ Chinese agri docs, 15M chars | 37 Wikipedia articles in English | Expand corpus |
| Detection events in graph | Linked to Disease + Crop nodes | Implemented ✅ | Done |
