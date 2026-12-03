"""Shared finite transport and aggregate image budgets for serving entry points."""
from __future__ import annotations

import os
import math
from dataclasses import dataclass

MAX_MESSAGE_BYTES = 32 * 1024 * 1024
MAX_REGISTER_BYTES = 16 * 1024


class PayloadTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class ServingLimits:
    max_body_bytes: int = MAX_MESSAGE_BYTES
    max_images: int = 4
    max_image_bytes: int = 20 * 1024 * 1024
    max_total_image_bytes: int = 20 * 1024 * 1024
    max_total_pixels: int = 40_000_000
    timeout_sec: float = 60.0
    max_pending: int = 8

    @classmethod
    def from_env(cls):
        limits = cls(
            max_body_bytes=int(os.getenv("VLM_MAX_BODY_BYTES", str(MAX_MESSAGE_BYTES))),
            max_images=int(os.getenv("VLM_MAX_IMAGES", "4")),
            max_total_image_bytes=int(os.getenv("VLM_MAX_TOTAL_IMAGE_BYTES", str(20 * 1024 * 1024))),
            max_total_pixels=int(os.getenv("VLM_MAX_TOTAL_IMAGE_PIXELS", "40000000")),
            timeout_sec=float(os.getenv("VLM_JOB_TIMEOUT_SEC", "60")),
            max_pending=int(os.getenv("VLM_WORKER_MAX_PENDING", "8")),
        )
        if min(limits.max_body_bytes, limits.max_images, limits.max_total_image_bytes,
               limits.max_total_pixels, limits.timeout_sec, limits.max_pending) <= 0:
            raise ValueError("Serving budgets must be positive")
        if not math.isfinite(limits.timeout_sec):
            raise ValueError("Serving deadline must be finite")
        if limits.max_body_bytes > MAX_MESSAGE_BYTES or limits.max_total_image_bytes > limits.max_image_bytes:
            raise ValueError("Serving budgets may lower, but not exceed, the transport/image hard limits")
        return limits


def validate_image_sources(sources: list[str], limits: ServingLimits) -> None:
    if len(sources) > limits.max_images:
        raise PayloadTooLargeError(f"Image count exceeds limit of {limits.max_images}")
    total = 0
    for source in sources:
        data = source.strip()
        if data.startswith(("http://", "https://")):
            continue  # Bounded during streaming fetch at the worker.
        if data.startswith("data:"):
            data = data.partition(",")[2]
        # A valid base64 payload decodes to exactly this number of bytes.
        size = max(0, (len(data) // 4) * 3 - (len(data) - len(data.rstrip("="))))
        if size > limits.max_image_bytes:
            raise PayloadTooLargeError("Encoded image exceeds per-image byte limit")
        total += size
        if total > limits.max_total_image_bytes:
            raise PayloadTooLargeError("Images exceed aggregate byte limit")
