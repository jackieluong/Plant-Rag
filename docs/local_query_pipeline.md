# Local Query Pipeline — Hybrid Retrieval

Pipeline mô tả cách hệ thống xử lý một câu truy vấn từ người dùng,
kết hợp Vector Database (ChromaDB) và Graph Database (Neo4j).

---

## Sơ đồ tổng quát

```mermaid
flowchart TD
    Start([User Query / Detection Result]):::input

    Start --> Parse[Parse query<br/>extract: disease_name, plant_type]:::process

    Parse --> Split{Split into<br/>parallel retrieval}:::decision

    %% ── Vector path ─────────────────────────────────────────
    Split -->|Path A: Semantic| Embed[Embed query with<br/>MiniLM-multilingual]:::process
    Embed --> VecDB[(ChromaDB<br/>Vector Store)]:::vectordb
    VecDB --> TopK[Top-k chunks<br/>by cosine similarity]:::process

    %% ── Graph path ──────────────────────────────────────────
    Split -->|Path B: Structured| Anchor[Find anchor node<br/>MATCH Disease by name]:::process
    Anchor --> GraphDB[(Neo4j<br/>Knowledge Graph)]:::graphdb

    GraphDB --> Hop1[1-hop traversal]:::process
    Hop1 --> Pathogens[Pathogens<br/>:CAUSED_BY]:::graphdata
    Hop1 --> Treatments[Treatments<br/>:TREATED_BY]:::graphdata
    Hop1 --> Symptoms[Symptoms<br/>:HAS_SYMPTOM]:::graphdata

    GraphDB --> Hop2[2-hop traversal]:::process
    Hop2 --> Related[Related diseases<br/>:BELONGS_TO_COMMUNITY]:::graphdata
    Hop2 --> CommSum[Community summary<br/>c.summary]:::graphdata

    %% ── Merge ───────────────────────────────────────────────
    TopK --> Merge[Assemble context]:::merge
    Pathogens --> Merge
    Treatments --> Merge
    Symptoms --> Merge
    Related --> Merge
    CommSum --> Merge

    Merge --> Prompt[Build LLM prompt<br/>system + context + question]:::process
    Prompt --> LLM[/LLM Generation<br/>Gemini / Claude / GPT/]:::llm
    LLM --> Answer([Final Answer]):::output

    %% ── Styling ─────────────────────────────────────────────
    classDef input      fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,color:#0d47a1
    classDef output     fill:#c8e6c9,stroke:#388e3c,stroke-width:2px,color:#1b5e20
    classDef process    fill:#fff9c4,stroke:#f9a825,color:#33691e
    classDef decision   fill:#ffe0b2,stroke:#ef6c00,color:#bf360c
    classDef vectordb   fill:#f8bbd0,stroke:#c2185b,color:#880e4f
    classDef graphdb    fill:#d1c4e9,stroke:#512da8,color:#311b92
    classDef graphdata  fill:#ede7f6,stroke:#673ab7,color:#311b92
    classDef merge      fill:#b3e5fc,stroke:#0288d1,color:#01579b
    classDef llm        fill:#ffccbc,stroke:#d84315,color:#bf360c
```

---

## Sơ đồ đơn giản hóa (Hybrid Retrieval)

```mermaid
flowchart LR
    Q[User Query] --> R{Hybrid Retriever}

    R -->|semantic search| V[(ChromaDB)]
    R -->|graph traversal| G[(Neo4j)]

    V -->|top-k chunks| C[Context Assembler]
    G -->|structured facts<br/>+ community summary| C

    C --> L[/LLM/]
    L --> A[Answer]

    style V fill:#f8bbd0,stroke:#c2185b
    style G fill:#d1c4e9,stroke:#512da8
    style L fill:#ffccbc,stroke:#d84315
    style A fill:#c8e6c9,stroke:#388e3c
```

---

## Mô tả chi tiết từng bước

### Path A — Vector Retrieval (ChromaDB)

| Bước | Thao tác | Module |
|---|---|---|
| 1 | Embed query thành vector 384-d | `rag/embeddings.py` |
| 2 | Cosine similarity với toàn bộ chunks | `rag/vector_store.py` |
| 3 | Trả về top-k chunks (k=5) | `rag/vector_store.py` |

**Output:** danh sách đoạn văn bản gốc, mỗi chunk ~500 ký tự.

### Path B — Graph Retrieval (Neo4j)

| Bước | Cypher query | Output |
|---|---|---|
| 1 | `MATCH (d:Disease) WHERE toLower(d.name) CONTAINS toLower($name)` | Anchor node |
| 2 | `MATCH (d)-[:CAUSED_BY]->(p:Pathogen)` | Pathogens |
| 3 | `MATCH (d)-[:TREATED_BY]->(t:Treatment)` | Treatments |
| 4 | `MATCH (d)-[:HAS_SYMPTOM]->(s:Symptom)` | Symptoms |
| 5 | `MATCH (d)-[:BELONGS_TO_COMMUNITY]->(c)<-[:BELONGS_TO_COMMUNITY]-(other:Disease)` | Related diseases |
| 6 | `MATCH (d)-[:BELONGS_TO_COMMUNITY]->(c:Community) RETURN c.summary` | Community summary |

**Output:** structured facts (lists of names) + 1 community summary paragraph.

### Merge & Generate

Context cuối cùng đưa vào LLM gồm:
- **Từ Graph:** danh sách Pathogens, Treatments, Symptoms, Related Diseases, Community Summary
- **Từ Vector:** top-k đoạn văn bản chi tiết
- **System prompt:** hướng dẫn LLM trả lời bằng ngôn ngữ của user

---

## Tại sao cần cả 2?

| Câu hỏi mẫu | Graph trả lời? | Vector trả lời? |
|---|---|---|
| "Black Rot do tác nhân nào gây ra?" | ✅ Tốt | ⚠️ Có thể trả về đoạn không trực tiếp |
| "Mô tả chi tiết triệu chứng Black Rot trên lá" | ⚠️ Chỉ tên symptom | ✅ Tốt (có đoạn văn dài) |
| "Bệnh nào cùng nhóm với Black Rot?" | ✅ Tốt | ❌ Khó |
| "Cách phun thuốc Metalaxyl đúng liều?" | ❌ Không có info | ✅ Tốt |

→ Hai database **bổ sung lẫn nhau**, không thay thế.
