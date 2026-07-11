"""
detection/client.py
-------------------
Async HTTP client for the YOLO model-service /predict endpoint.
"""

from typing import Any, Dict, Optional

import httpx

from config import MODEL_SERVICE_URL, MODEL_SERVICE_TIMEOUT


async def call_predict(
    image_bytes: bytes,
    filename:    str,
    plant_type:  Optional[str] = None,
    model_version: str = "v3",
) -> Dict[str, Any]:
    """
    POST image to the model-service /predict endpoint.

    Parameters
    ----------
    image_bytes   : raw bytes of the uploaded image
    filename      : original filename (used for Content-Type sniffing)
    plant_type    : if provided, skips Stage 2 (plant classification)
    model_version : "v2" or "v3"

    Returns
    -------
    Raw JSON dict from the model service.

    Raises
    ------
    httpx.HTTPStatusError  if model service returns 4xx / 5xx
    httpx.ConnectError     if model service is unreachable
    """
    form: Dict[str, Any] = {"model_version": model_version}
    if plant_type:
        form["plant_type"] = plant_type

    async with httpx.AsyncClient(timeout=MODEL_SERVICE_TIMEOUT) as client:
        response = await client.post(
            f"{MODEL_SERVICE_URL}/predict",
            files={"image": (filename, image_bytes)},
            data=form,
        )
        response.raise_for_status()
        return response.json()


async def check_model_service() -> bool:
    """Return True if model-service /health responds OK."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{MODEL_SERVICE_URL}/health")
            return resp.status_code == 200
    except Exception:
        return False
