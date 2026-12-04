"""Worker Registry and Session Management for Gateway Control Plane."""

from __future__ import annotations

import time
import uuid
from secrets import compare_digest
from typing import Any, Callable
from fastapi import WebSocket
from pydantic import BaseModel, ConfigDict, Field

from packages.contracts.models import ModelCapabilities, ModelCard, matches_model_id
from packages.contracts.protocol import WorkerHeartbeat, WorkerRegister
from packages.telemetry.logging import get_logger
from packages.telemetry.metrics import global_metrics

logger = get_logger("gateway_registry")


class ConnectedWorker(BaseModel):
    """Active remote worker session."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session_id: str
    worker_id: str
    model_id: str
    capabilities: ModelCapabilities
    device_info: dict[str, Any] = Field(default_factory=dict)
    connected_at: float = Field(default_factory=time.time)
    last_heartbeat: float = Field(default_factory=time.time)
    status: str = "idle"  # idle, busy, unhealthy
    websocket: Any = None
    active_job_id: str | None = None
    in_flight_jobs: int = 0
    max_concurrency: int = 1
    gpu_vram_allocated_bytes: int = 0
    quarantined: bool = False
    protocol_version: int = 1
    cache_fingerprint: str | None = None

    @property
    def available(self) -> bool:
        return (
            not self.quarantined
            and self.in_flight_jobs < self.max_concurrency
            and (self.status == "idle" or (self.status == "busy" and self.capabilities.supports_concurrency))
        )


class WorkerRegistry:
    """Registry owned by the Gateway event loop; mutations are not cross-thread APIs."""

    def __init__(self, auth_token: str, heartbeat_ttl_sec: float = 20.0) -> None:
        self.auth_token = auth_token
        self.heartbeat_ttl_sec = heartbeat_ttl_sec
        self.sessions: dict[str, ConnectedWorker] = {}
        self.on_disconnect: Callable[[str], None] | None = None
        self._fenced_legacy_ids: set[str] = set()
        self._legacy_admission_disabled = False

    def register(
        self,
        reg: WorkerRegister,
        websocket: WebSocket,
    ) -> tuple[bool, str, str | None]:
        """Authenticate and register a remote worker.

        Returns:
            (success, session_id, rejection_reason)
        """
        if not compare_digest(reg.token.encode(), self.auth_token.encode()):
            logger.warning(f"Worker '{reg.worker_id}' rejected: invalid authentication token")
            return False, "", "Authentication failed: invalid worker_auth_token"
        if reg.protocol_version < 2 and (self._legacy_admission_disabled or reg.worker_id in self._fenced_legacy_ids):
            return False, "", "Legacy execution outcome unknown; restart with protocol version 2 worker"

        session_id = f"sess_{uuid.uuid4().hex[:12]}"
        max_conc = (
            max(1, int(getattr(reg.capabilities, "max_concurrency", 1)))
            if reg.capabilities.supports_concurrency
            else 1
        )
        worker = ConnectedWorker(
            session_id=session_id,
            worker_id=reg.worker_id,
            model_id=reg.model_id,
            capabilities=reg.capabilities,
            device_info=reg.device_info,
            websocket=websocket,
            max_concurrency=max_conc,
            protocol_version=reg.protocol_version,
            cache_fingerprint=reg.cache_fingerprint,
        )
        self.sessions[session_id] = worker
        logger.info(f"Worker '{reg.worker_id}' registered successfully (session: {session_id}, model: {reg.model_id})")
        return True, session_id, None

    def fence_legacy_worker(self, worker_id: str) -> None:
        """Bounded fencing: a v1 reconnect cannot overlap its orphaned thread."""
        if len(self._fenced_legacy_ids) < 1024:
            self._fenced_legacy_ids.add(worker_id)
        else:
            self._legacy_admission_disabled = True
        affected = [sid for sid, worker in self.sessions.items()
                    if worker.worker_id == worker_id and worker.protocol_version < 2]
        for sid in affected:
            self.deregister(sid)

    def record_heartbeat(self, hb: WorkerHeartbeat) -> bool:
        """Update last heartbeat timestamp and VRAM telemetry for session."""
        worker = self.sessions.get(hb.session_id)
        if not worker or hb.worker_id != worker.worker_id:
            return False
        worker.last_heartbeat = time.time()
        worker.status = "busy" if hb.status == "idle" and worker.in_flight_jobs > 0 else hb.status
        if hb.gpu_vram_allocated_bytes is not None:
            worker.gpu_vram_allocated_bytes = hb.gpu_vram_allocated_bytes
            global_metrics.set_gpu_vram(
                sum(w.gpu_vram_allocated_bytes for w in self.sessions.values())
            )
        return True

    def deregister(self, session_id: str) -> None:
        """Remove a disconnected worker."""
        if session_id in self.sessions:
            if self.on_disconnect is not None:
                self.on_disconnect(session_id)
            w = self.sessions.pop(session_id)
            global_metrics.set_gpu_vram(
                sum(worker.gpu_vram_allocated_bytes for worker in self.sessions.values())
            )
            logger.info(f"Worker '{w.worker_id}' (session: {session_id}) deregistered")

    def get_available_worker(self, model_id: str | None = None) -> ConnectedWorker | None:
        """Find an eligible healthy worker matching the requested model."""
        self.prune_stale_workers()
        candidates = [
            w for w in self.sessions.values()
            if w.available
            and (matches_model_id(model_id, w.model_id))
        ]
        return candidates[0] if candidates else None

    def prune_stale_workers(self) -> list[str]:
        """Disconnect and remove workers whose heartbeat timed out."""
        now = time.time()
        stale_ids = [
            sess_id for sess_id, w in self.sessions.items()
            if (now - w.last_heartbeat) > self.heartbeat_ttl_sec
        ]
        for sid in stale_ids:
            logger.warning(f"Pruning stale worker session '{sid}' (heartbeat timed out)")
            self.deregister(sid)
        return stale_ids

    def list_models(self) -> list[ModelCard]:
        """Return distinct models served across all active workers."""
        self.prune_stale_workers()
        seen_models: dict[str, ModelCard] = {}
        for w in self.sessions.values():
            if w.model_id not in seen_models:
                seen_models[w.model_id] = ModelCard(
                    id=w.model_id,
                    status="READY",
                    capabilities=w.capabilities,
                    device=w.device_info.get("name"),
                )
        return list(seen_models.values())

    @property
    def active_worker_count(self) -> int:
        self.prune_stale_workers()
        return len(self.sessions)
