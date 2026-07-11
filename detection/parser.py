"""
parser.py
---------
Maps the raw JSON response from the model-service /predict endpoint
to the disease_context dict expected by PlantDiseaseRAGChatbot.chat().

Expected input  → model-service response (see DetectionServer.MD)
Expected output → { plant_type, disease_name, confidence, severity,
                    additional_detail }   (see chatbot/prompt_builder.py)
"""

from typing import Any, Dict

# Map model-service severity labels to the canonical values used by the RAG
_SEVERITY_MAP = {
    "none":     "mild",
    "low":      "mild",
    "medium":   "moderate",
    "high":     "severe",
    "critical": "severe",
}


def parse_prediction(response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert a /predict JSON response into a disease_context dict.

    Parameters
    ----------
    response : dict
        Raw JSON from POST /predict.

    Returns
    -------
    dict with keys: plant_type, disease_name, confidence,
                    severity, additional_detail
    """
    raw_severity = (response.get("disease_info") or {}).get("severity", "")
    severity = _SEVERITY_MAP.get(raw_severity, "moderate")

    disease = response.get("disease", "Unknown")
    top5 = response.get("disease_top5", [])

    # Build a short summary of the top-5 alternatives for additional_detail
    if len(top5) > 1:
        alternatives = ", ".join(
            f"{e['disease']} ({round(e['confidence'] * 100, 1)}%)"
            for e in top5[1:4]
        )
        additional_detail = f"Top alternatives: {alternatives}"
    else:
        additional_detail = None

    return {
        "plant_type":        response.get("plant_type", "Unknown"),
        "disease_name":      disease.replace("_", " "),
        "confidence":        response.get("disease_confidence", 0.0),
        "severity":          severity,
        "additional_detail": additional_detail,
    }
