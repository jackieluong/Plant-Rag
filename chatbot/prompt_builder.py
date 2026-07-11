"""
prompt_builder.py
-----------------
Builds the prompts sent to the LLM.

Two prompt paths:

  1. Detection-triggered  (disease_context is provided)
     The detection result drives MULTI-QUERY retrieval (see query_builder.py).
     The LLM is asked to produce a STRUCTURED DISEASE REPORT covering:
       confirmation, causes, treatment steps, prevention, when to escalate.

  2. Follow-up chat  (no disease_context, free-form user question)
     Standard RAG augmentation: retrieved chunks + user question.
     The LLM answers conversationally, citing sources.
"""

from typing import TYPE_CHECKING, List, Dict, Optional

if TYPE_CHECKING:
    from graph.graph_retriever import GraphContext


# ---------------------------------------------------------------------------
# System prompt  (shared by both paths)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a knowledgeable plant pathology assistant integrated \
into a plant disease detection system.

Your role:
- Help farmers, gardeners, and agronomists understand plant diseases.
- Provide clear, practical, and actionable advice based on detection results.
- Answer follow-up questions using context from previous messages.

Guidelines:
- Base your answers PRIMARILY on the provided knowledge context (retrieved documents).
- If the context is insufficient, say so honestly rather than guessing.
- Always cite the source filename when you use information from the context.
- Do NOT invent chemical names, dosages, or scientific claims not found in the context.
- For the structured disease report, always follow the exact section format requested.
- ALWAYS reply in the same language the user used to ask their question.
  For example: if the user writes in Vietnamese, reply in Vietnamese.
  The knowledge context may be in English — that is fine, translate the key
  information into the user's language when composing your answer.
"""


# ---------------------------------------------------------------------------
# Path 1: Detection-triggered — structured disease report
# ---------------------------------------------------------------------------

def build_detection_message(
    detection: Dict,
    retrieved_chunks: List[Dict],
    user_query: str = "",
) -> str:
    """
    Build the LLM message for an automatic detection event.

    The detection result + multi-query retrieved chunks are combined,
    and the LLM is given a structured output format to follow.

    Parameters
    ----------
    detection:
        Dict with keys: plant_type, disease_name, confidence,
                        severity (optional), additional_detail (optional)
    retrieved_chunks:
        Merged, deduplicated chunks from query_builder.multi_query_retrieve().
    """
    confidence_pct = round(detection.get("confidence", 0) * 100, 1)
    plant    = detection.get("plant_type",    "Unknown plant")
    disease  = detection.get("disease_name",  "Unknown disease")
    severity = detection.get("severity",      "unknown")
    detail   = detection.get("additional_detail", "N/A")

    parts: List[str] = []

    # --- Detection facts ---
    parts.append(
        "### Detection Result\n"
        f"- **Plant:**      {plant}\n"
        f"- **Disease:**    {disease}\n"
        f"- **Confidence:** {confidence_pct}%\n"
        f"- **Severity:**   {severity}\n"
        f"- **Details:**    {detail}\n"
    )

    # --- Retrieved knowledge (multi-query merged) ---
    parts.append(_format_chunks(retrieved_chunks))

    # --- Structured task for the LLM ---
    parts.append(
        "### Your Task\n"
        f"Using ONLY the knowledge context above, write a structured disease "
        f"report for a farmer who has just been told their **{plant}** plant "
        f"has **{disease}** (confidence {confidence_pct}%).\n\n"
        "Follow this exact structure:\n\n"
        "**1. Disease Confirmation**\n"
        "   Briefly confirm what the disease is and what causes it.\n\n"
        "**2. Symptoms to Watch For**\n"
        "   List the key visible symptoms so the farmer can verify.\n\n"
        "**3. Immediate Treatment Steps**\n"
        "   Numbered list, most urgent action first.\n\n"
        "**4. Prevention for Next Season**\n"
        "   Practical steps to avoid recurrence.\n\n"
        "**5. When to Escalate**\n"
        "   Describe conditions under which the farmer should contact "
        "a professional agronomist.\n\n"
        "Cite the source document for each section where applicable."
    )

    if user_query:
        parts.append(f"### User Question\n{user_query}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Path 1b: Detection-triggered WITH graph context
# ---------------------------------------------------------------------------

def build_detection_message_with_graph(
    detection:       Dict,
    retrieved_chunks: List[Dict],
    graph_context:   "GraphContext",
    user_query:      str = "",
) -> str:
    """
    Build the detection-mode prompt augmented with structured graph facts.

    The graph section is injected between the detection result and the
    dense-vector chunks so the LLM sees structured relationships first,
    then supporting text evidence.

    Parameters
    ----------
    detection:
        CV detection dict (plant_type, disease_name, confidence, …).
    retrieved_chunks:
        Dense-vector retrieved chunks from multi_query_retrieve().
    graph_context:
        Structured facts from GraphRetriever.retrieve().
        If graph_context.is_empty(), falls back to plain build_detection_message().
    """
    if graph_context.is_empty():
        return build_detection_message(detection, retrieved_chunks, user_query)

    confidence_pct = round(detection.get("confidence", 0) * 100, 1)
    plant          = detection.get("plant_type",    "Unknown plant")
    disease        = detection.get("disease_name",  "Unknown disease")
    severity       = detection.get("severity",      "unknown")
    detail         = detection.get("additional_detail", "N/A")

    parts: List[str] = []

    # --- Detection facts ---
    parts.append(
        "### Detection Result\n"
        f"- **Plant:**      {plant}\n"
        f"- **Disease:**    {disease}\n"
        f"- **Confidence:** {confidence_pct}%\n"
        f"- **Severity:**   {severity}\n"
        f"- **Details:**    {detail}\n"
    )

    # --- Graph context (structured relationships) ---
    graph_section = graph_context.to_prompt_section()
    if graph_section:
        parts.append(graph_section)

    # --- Dense-vector retrieved chunks (supporting text) ---
    parts.append(_format_chunks(retrieved_chunks))

    # --- Structured task ---
    parts.append(
        "### Your Task\n"
        f"Using the knowledge graph facts AND the document context above, "
        f"write a structured disease report for a farmer whose **{plant}** "
        f"has **{disease}** (confidence {confidence_pct}%).\n\n"
        "Use the graph-extracted causative agents, treatments, and symptoms "
        "as your primary structured source. Supplement with details from the "
        "document context where the graph facts are incomplete.\n\n"
        "Follow this exact structure:\n\n"
        "**1. Disease Confirmation**\n"
        "   Confirm the disease and its cause (use graph causative agents).\n\n"
        "**2. Symptoms to Watch For**\n"
        "   List key visible symptoms (use graph symptoms + document details).\n\n"
        "**3. Immediate Treatment Steps**\n"
        "   Numbered list, most urgent first (use graph treatments).\n\n"
        "**4. Prevention for Next Season**\n"
        "   Practical steps to avoid recurrence.\n\n"
        "**5. When to Escalate**\n"
        "   Conditions requiring a professional agronomist.\n\n"
        "Cite the source (graph or document filename) for each section."
    )

    if user_query:
        parts.append(f"### User Question\n{user_query}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Path 2: Follow-up chat — conversational answer
# ---------------------------------------------------------------------------

def build_user_message(
    user_query: str,
    retrieved_chunks: List[Dict],
    disease_context: Optional[Dict] = None,
) -> str:
    """
    Build the LLM message for a free-form follow-up question.

    If disease_context is provided (e.g. the user is asking about the
    disease that was just detected), it is shown as a reminder at the top
    so the LLM can relate the answer back to the specific plant/disease.

    Parameters
    ----------
    user_query:
        Raw question typed by the user.
    retrieved_chunks:
        Chunks from a single VectorStore.search() call on the user query.
    disease_context:
        Optional detection result dict for context (not used for retrieval
        in this path — the user's own words drive the search query).
    """
    parts: List[str] = []

    # Optional detection reminder
    if disease_context:
        confidence_pct = round(disease_context.get("confidence", 0) * 100, 1)
        parts.append(
            "### Current Detection Context\n"
            f"- Plant: {disease_context.get('plant_type', 'Unknown')}\n"
            f"- Disease: {disease_context.get('disease_name', 'Unknown')} "
            f"({confidence_pct}% confidence)\n"
        )

    # Retrieved knowledge
    parts.append(_format_chunks(retrieved_chunks))

    # User question
    parts.append(f"### Question\n{user_query}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _format_chunks(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a readable knowledge context block."""
    if not chunks:
        return (
            "### Knowledge Context\n"
            "_No relevant documents found in the database for this query._"
        )

    lines = ["### Knowledge Context (retrieved from document database)\n"]
    for i, chunk in enumerate(chunks, start=1):
        lines.append(
            f"**[{i}] {chunk['filename']}** "
            f"(score: {chunk['score']})\n"
            f"{chunk['content']}\n"
        )
    return "\n".join(lines)
