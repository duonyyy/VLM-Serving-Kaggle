"""Conservative response cache policy; authenticated deployment identity is required."""
from __future__ import annotations
import hashlib
import json
from typing import Any
from packages.contracts.chat import ChatCompletionRequest, ChatCompletionResponse
from packages.contracts.extraction import ExtractionRequest, ExtractionResponse
from packages.contracts.models import canonical_model_id


def response_cache_key(endpoint: str, payload: dict[str, Any], *, model: str,
                       deployment_fingerprint: str | None, namespace: str) -> str | None:
    if not deployment_fingerprint or not namespace:
        return None
    try:
        if endpoint == "/v1/chat/completions":
            if set(payload) - set(ChatCompletionRequest.model_fields):
                return None
            request = ChatCompletionRequest.model_validate(payload)
            if request.stream or request.temperature != 0 or request.extra_params:
                return None
            sources = request.get_image_urls()
        elif endpoint == "/v1/extract":
            if set(payload) - set(ExtractionRequest.model_fields):
                return None
            request = ExtractionRequest.model_validate(payload)
            sources = [request.image_url]
        else:
            return None
        if any(not source.startswith("data:image/") for source in sources):
            return None
        normalized = request.model_dump(mode="json")
        normalized["model"] = canonical_model_id(model)
        identity = {"version": 2, "namespace": namespace, "deployment": deployment_fingerprint,
                    "endpoint": endpoint, "request": normalized}
        return hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    except (ValueError, TypeError):
        return None


def semantic_response(endpoint: str, result: dict[str, Any], model: str) -> dict[str, Any] | None:
    """Only validated successful semantic output; envelopes never enter storage."""
    try:
        if endpoint == "/v1/chat/completions":
            response = ChatCompletionResponse.model_validate(result)
            if not response.choices or any(choice.finish_reason not in {"stop", "length"} for choice in response.choices):
                return None
            semantic = response.model_dump(mode="json", exclude={"id", "created", "timing"})
        elif endpoint == "/v1/extract":
            response = ExtractionResponse.model_validate(result)
            if response.status != "completed":
                return None
            semantic = response.model_dump(mode="json", exclude={"request_id", "timing"})
        else:
            return None
        if canonical_model_id(response.model) != canonical_model_id(model):
            return None
        return semantic
    except (ValueError, TypeError):
        return None
