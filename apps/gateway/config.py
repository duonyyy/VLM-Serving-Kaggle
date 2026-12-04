"""Configuration settings for the VLM Gateway (Control Plane)."""

from __future__ import annotations

import os
from pydantic import BaseModel, ConfigDict, Field


class GatewayConfig(BaseModel):
    """Gateway runtime parameters loaded from environment or defaults."""

    model_config = ConfigDict(validate_default=True)

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    queue_max_bytes: int = Field(default_factory=lambda: int(os.getenv("VLM_QUEUE_MAX_BYTES", str(128 * 1024 * 1024))), gt=0)
    cancel_grace_sec: float = Field(default_factory=lambda: float(os.getenv("VLM_CANCEL_GRACE_SEC", "5")), gt=0, allow_inf_nan=False)
    registration_timeout_sec: float = Field(default_factory=lambda: float(os.getenv("VLM_REGISTRATION_TIMEOUT_SEC", "5")), gt=0, allow_inf_nan=False)
    worker_auth_token: str = Field(
        default_factory=lambda: os.getenv("VLM_WORKER_AUTH_TOKEN", "vlm_worker_secret_2026"),
        description="Shared secret required for workers to register",
    )
    client_api_key: str | None = Field(
        default_factory=lambda: os.getenv("VLM_CLIENT_API_KEY", None),
        description="Optional API key required from clients",
    )
    queue_max_size: int = Field(
        default_factory=lambda: int(os.getenv("VLM_QUEUE_MAX_SIZE", "100")),
        gt=0,
        description="Maximum concurrent pending jobs in queue",
    )
    job_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("VLM_JOB_TIMEOUT_SEC", "60.0")),
        gt=0, allow_inf_nan=False,
        description="Maximum wait time for worker inference",
    )
    heartbeat_timeout_sec: float = Field(
        default_factory=lambda: float(os.getenv("VLM_HEARTBEAT_TIMEOUT_SEC", "20.0")),
        gt=0, allow_inf_nan=False,
        description="TTL before worker is declared offline",
    )
    enable_cache: bool = Field(
        default_factory=lambda: os.getenv("VLM_ENABLE_CACHE", "true").lower() in ("true", "1", "yes"),
        description="Enable response caching for identical requests",
    )
    cache_max_entries: int = Field(
        default_factory=lambda: int(os.getenv("VLM_CACHE_MAX_ENTRIES", "1000")),
        ge=0,
        description="Max entries stored in response cache; zero disables storage",
    )
    cache_ttl_sec: float = Field(
        default_factory=lambda: float(os.getenv("VLM_CACHE_TTL_SEC", "3600.0")),
        ge=0, allow_inf_nan=False,
        description="TTL for cached responses in seconds; zero disables storage",
    )
    cache_max_bytes: int = Field(default_factory=lambda: int(os.getenv("VLM_CACHE_MAX_BYTES", str(64 * 1024 * 1024))), ge=0)
    cache_max_entry_bytes: int = Field(default_factory=lambda: int(os.getenv("VLM_CACHE_MAX_ENTRY_BYTES", str(1024 * 1024))), ge=0)
    cache_namespace: str = Field(default_factory=lambda: os.getenv("VLM_CACHE_NAMESPACE", "default"), min_length=1)
    scheduling_strategy: str = Field(
        default_factory=lambda: os.getenv("VLM_SCHEDULING_STRATEGY", "least_loaded"),
        description="Worker selection policy: least_loaded, round_robin, model_affinity",
    )


default_config = GatewayConfig()
