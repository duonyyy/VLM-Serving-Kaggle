"""Job Dispatcher and Queue Manager for Gateway Control Plane with Caching and Scheduling."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from packages.caching.cache import InferenceCache
from packages.contracts.errors import ModelNotFoundError
from packages.contracts.models import matches_model_id
from packages.contracts.limits import PayloadTooLargeError, MAX_MESSAGE_BYTES
from packages.contracts.protocol import GatewayJobCancel, GatewayJobDispatch, WorkerJobResult, WorkerJobCancelAck
from packages.telemetry.logging import get_logger
from packages.telemetry.metrics import global_metrics
from .registry import ConnectedWorker, WorkerRegistry
from .scheduler import SchedulingStrategy, WorkerScheduler

logger = get_logger("gateway_dispatcher")


class NoWorkerAvailableError(Exception):
    """Raised when no remote worker is registered or capable of processing the request."""


class QueueFullError(Exception):
    """Raised when the gateway pending job queue exceeds capacity."""


class JobTimeoutError(Exception):
    """Raised when a worker fails to return a result within the allotted time."""


class RemoteWorkerExecutionError(Exception):
    """Raised when the remote worker returns a failed status with an error message."""


@dataclass
class JobState:
    deadline: float
    reserved_bytes: int = 0
    phase: str = "queued"
    worker: ConnectedWorker | None = None
    dispatch_attempted: bool = False
    cancel_acknowledged: bool = False
    terminal: asyncio.Event = field(default_factory=asyncio.Event)


class JobDispatcher:
    """Manages job dispatching, queueing, caching, and result resolution over WebSockets."""

    def __init__(
        self,
        registry: WorkerRegistry,
        max_queue_size: int = 100,
        default_timeout_sec: float = 60.0,
        cache: InferenceCache | None = None,
        scheduler: WorkerScheduler | None = None,
        cancel_grace_sec: float = 5.0,
        max_queue_bytes: int = 128 * 1024 * 1024,
    ) -> None:
        self.registry = registry
        self.max_queue_size = max_queue_size
        self.default_timeout_sec = default_timeout_sec
        self.cache = cache
        self.scheduler = scheduler or WorkerScheduler(SchedulingStrategy.LEAST_LOADED)
        self.cancel_grace_sec = cancel_grace_sec
        self.max_queue_bytes = max_queue_bytes
        self._reserved_bytes = 0
        self._jobs: dict[str, JobState] = {}
        self._background_tasks: set[asyncio.Task] = set()
        self._closing = False
        self.registry.on_disconnect = self.handle_worker_disconnect

        # job_id -> asyncio.Future[WorkerJobResult]
        self._pending_jobs: dict[str, asyncio.Future[WorkerJobResult]] = {}
        # job_id -> session_id
        self._job_worker_map: dict[str, str] = {}
        # job_id -> request_id
        self._job_request_map: dict[str, str] = {}
        # Concurrency / Queue lock
        self._lock = asyncio.Lock()

    @property
    def pending_count(self) -> int:
        return len(self._pending_jobs)

    def _extract_cache_key(self, endpoint: str, payload: dict[str, Any], model_id: str | None) -> str | None:
        """Construct deterministic cache key preserving message boundaries, roles, and extra params."""
        if self.cache is None:
            return None

        # Non-deterministic sampling or streaming bypasses cache
        if payload.get("stream", False):
            return None
        if payload.get("temperature", 0.0) != 0.0:
            return None

        model = model_id or payload.get("model") or "unknown"
        extra: dict[str, Any] = {
            "temp": payload.get("temperature", 0.0),
            "max_tokens": payload.get("max_tokens"),
        }
        if payload.get("extra_params"):
            extra["extra_params"] = payload["extra_params"]

        img_parts: list[str] = []
        prompt_repr = ""

        if endpoint == "/v1/chat/completions":
            messages = payload.get("messages") or []
            # Preserve message boundaries and roles canonically
            canonical_messages = []
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if isinstance(content, str):
                    canonical_messages.append({"role": role, "content": content})
                elif isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, dict):
                            if part.get("type") == "text":
                                parts.append({"type": "text", "text": part.get("text", "")})
                            elif part.get("type") == "image_url":
                                img_info = part.get("image_url", {})
                                url = img_info.get("url", "") if isinstance(img_info, dict) else ""
                                parts.append({"type": "image_url", "url": url})
                                if url:
                                    img_parts.append(url)
                    canonical_messages.append({"role": role, "content": parts})
            prompt_repr = json.dumps(canonical_messages, sort_keys=True, ensure_ascii=False)

        elif endpoint == "/v1/extract":
            prompt = payload.get("prompt") or payload.get("schema_name") or "extract"
            if payload.get("image_url"):
                img_parts.append(str(payload["image_url"]))
            extra["schema_name"] = payload.get("schema_name")
            extra["fields"] = payload.get("fields")
            prompt_repr = prompt

        if not img_parts and not prompt_repr:
            return None

        return InferenceCache.generate_key(
            endpoint=endpoint,
            model=model,
            prompt=prompt_repr,
            image_bytes_or_url="|".join(img_parts),
            extra_params=extra,
        )

    async def dispatch_job(
        self, endpoint: str, payload: dict[str, Any], request_id: str,
        model_id: str | None = None, timeout_sec: float | None = None,
        wait_for_worker_sec: float = 2.0, deadline_monotonic: float | None = None,
        payload_size_bytes: int | None = None,
    ) -> dict[str, Any]:
        """One admission deadline covers queueing, socket send, and execution."""
        timeout = self.default_timeout_sec if timeout_sec is None else timeout_sec
        deadline = time.monotonic() + timeout
        if deadline_monotonic is not None:
            deadline = min(deadline, deadline_monotonic)
        if deadline <= time.monotonic():
            raise JobTimeoutError("Request deadline exceeded before admission")
        if self._closing:
            raise NoWorkerAvailableError("Gateway is draining")
        self.registry.prune_stale_workers()
        requested_model = model_id if model_id is not None else payload.get("model")
        if self.registry.sessions and not any(
            matches_model_id(requested_model, worker.model_id) for worker in self.registry.sessions.values()
        ):
            raise ModelNotFoundError(f"Model '{requested_model}' not found in the active worker pool")
        cache_key = self._extract_cache_key(endpoint, payload, model_id)
        if cache_key and self.cache is not None:
            cached_result = self.cache.get(cache_key)
            global_metrics.record_cache(hit=cached_result is not None)
            if cached_result is not None:
                fresh_result = json.loads(json.dumps(cached_result))
                if endpoint == "/v1/chat/completions":
                    fresh_result["id"] = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                    fresh_result["created"] = int(time.time())
                elif endpoint == "/v1/extract":
                    fresh_result["request_id"] = request_id
                fresh_result["timing"] = {"preprocessing_ms": 0.0, "inference_ms": 0.0, "total_ms": 0.5}
                fresh_result["cached"] = True
                return fresh_result
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        future = asyncio.get_running_loop().create_future()
        reserved_bytes = (max(0, payload_size_bytes) if payload_size_bytes is not None
                          else len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))) + 1024
        state = JobState(deadline, reserved_bytes=reserved_bytes)
        async with self._lock:
            if self.pending_count >= self.max_queue_size or self._reserved_bytes + reserved_bytes > self.max_queue_bytes:
                raise QueueFullError("Gateway queue is full. Please try again later.")
            self._pending_jobs[job_id] = future
            self._jobs[job_id] = state
            self._reserved_bytes += reserved_bytes
        try:
            remaining = max(0.0, deadline - time.monotonic())
            worker = await self._acquire_worker(requested_model, min(wait_for_worker_sec, remaining))
            if time.monotonic() >= deadline:
                raise asyncio.TimeoutError
            if worker is None:
                raise NoWorkerAvailableError(f"No available remote worker serving model '{requested_model or 'any'}'")
            state.worker = worker
            state.phase = "running"
            self._job_worker_map[job_id] = worker.session_id
            self._job_request_map[job_id] = request_id
            worker.in_flight_jobs += 1
            worker.status = "busy"
            worker.active_job_id = job_id
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            dispatch = GatewayJobDispatch(
                job_id=job_id, request_id=request_id, endpoint=endpoint,
                payload={**payload, "model": worker.model_id}, timeout_sec=remaining,
                deadline_unix_ms=int((time.time() + remaining) * 1000), session_id=worker.session_id,
            )
            # Delivery is ambiguous once send starts. The backend still owns capacity.
            wire = dispatch.model_dump_json()
            if len(wire.encode("utf-8")) > MAX_MESSAGE_BYTES:
                raise PayloadTooLargeError("Dispatch message exceeds WebSocket byte limit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            state.dispatch_attempted = True
            await asyncio.wait_for(worker.websocket.send_text(wire), remaining)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            result = await asyncio.wait_for(asyncio.shield(future), remaining)
            if result.error_code == "deadline_exceeded":
                raise JobTimeoutError("Worker deadline exceeded")
            if result.error_code == "payload_too_large":
                raise PayloadTooLargeError(result.error or "Worker image budget exceeded")
            if result.error_code in {"worker_busy", "stale_session", "worker_shutdown", "connection_lost"}:
                raise NoWorkerAvailableError(result.error or "Worker unavailable")
            if result.status == "failed":
                raise RemoteWorkerExecutionError(result.error or "Remote worker failed without details")
            data = result.result or {}
            if cache_key and self.cache is not None:
                self.cache.set(cache_key, data)
            return data
        except asyncio.TimeoutError:
            self._request_cancel(job_id, "deadline_exceeded")
            raise JobTimeoutError(f"Worker did not respond within {timeout} seconds") from None
        except asyncio.CancelledError:
            self._request_cancel(job_id, "client_disconnected")
            raise
        except (NoWorkerAvailableError, JobTimeoutError, RemoteWorkerExecutionError, PayloadTooLargeError):
            raise
        except Exception as exc:
            self._request_cancel(job_id, "transport_failure")
            raise NoWorkerAvailableError("Worker transport failed; execution outcome may be unknown") from exc
        finally:
            if not state.dispatch_attempted:
                self._release_job(job_id)

    async def _acquire_worker(self, model_id: str | None = None, timeout_sec: float = 2.0) -> ConnectedWorker | None:
        end = time.monotonic() + timeout_sec
        while True:
            if self._closing:
                return None
            self.registry.prune_stale_workers()
            worker = self.scheduler.select_worker(list(self.registry.sessions.values()), model_id=model_id)
            if worker is not None:
                return worker
            if not self.registry.sessions or time.monotonic() >= end:
                return None
            await asyncio.sleep(min(0.02, max(0.0, end - time.monotonic())))

    def _request_cancel(self, job_id: str, reason: str) -> None:
        state = self._jobs.get(job_id)
        if state is None or not state.dispatch_attempted or state.phase in {"cancel_requested", "unknown"}:
            return
        state.phase = "cancel_requested"
        if state.worker is not None:
            state.worker.quarantined = True
        future = self._pending_jobs.get(job_id)
        if future is not None and not future.done():
            future.cancel()
        if state.worker is not None and state.worker.protocol_version < 2:
            self.registry.fence_legacy_worker(state.worker.worker_id)
            return
        task = asyncio.create_task(self._cancel_and_watch(job_id, state, reason))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _cancel_and_watch(self, job_id: str, state: JobState, reason: str) -> None:
        worker = state.worker
        if worker is None:
            return
        try:
            await asyncio.wait_for(worker.websocket.send_text(
                GatewayJobCancel(job_id=job_id, reason=reason).model_dump_json()
            ), min(0.25, self.cancel_grace_sec))
        except Exception:
            pass
        try:
            await asyncio.wait_for(state.terminal.wait(), self.cancel_grace_sec)
        except asyncio.TimeoutError:
            if state.terminal.is_set():
                return
            state.phase = "unknown"
            logger.warning(f"Job {job_id} has no terminal outcome; quarantining session {worker.session_id}")
            try:
                await asyncio.wait_for(worker.websocket.close(code=1011, reason="Execution outcome unknown"), 0.25)
            except Exception:
                pass

    def _owns(self, job_id: str, request_id: str, sender: str | None) -> bool:
        expected_session = self._job_worker_map.get(job_id)
        expected_request = self._job_request_map.get(job_id)
        return bool(expected_session and expected_request and sender == expected_session and request_id == expected_request)

    def acknowledge_cancel(self, ack: WorkerJobCancelAck, sender_session_id: str | None) -> bool:
        state = self._jobs.get(ack.job_id)
        if state is None or state.phase != "cancel_requested" or not self._owns(ack.job_id, ack.request_id, sender_session_id):
            return False
        state.cancel_acknowledged = ack.state == "cancel_requested"
        return True

    def resolve_job(self, result: WorkerJobResult, sender_session_id: str | None = None) -> bool:
        future = self._pending_jobs.get(result.job_id)
        state = self._jobs.get(result.job_id)
        if future is None or not self._owns(result.job_id, result.request_id, sender_session_id):
            return False
        if future.done() and state is None:
            return False
        if result.error_code == "execution_unknown":
            if not future.done():
                future.set_exception(NoWorkerAvailableError("Worker could not confirm backend completion; session retired"))
            self.registry.deregister(sender_session_id)
            return True
        if state is not None:
            state.phase = "completed" if result.status == "completed" else "failed"
        logger.info(f"Terminal result for job {result.job_id}: {result.status} ({result.error_code or 'no_error_code'})")
        self._release_job(result.job_id)
        if not future.done():
            if state is not None and time.monotonic() >= state.deadline:
                future.set_exception(JobTimeoutError("Request deadline exceeded"))
            else:
                future.set_result(result)
        return True

    def handle_worker_disconnect(self, session_id: str) -> None:
        worker = self.registry.sessions.get(session_id)
        for job_id in [jid for jid, sid in self._job_worker_map.items() if sid == session_id]:
            future = self._pending_jobs.get(job_id)
            if job_id in self._jobs:
                self._jobs[job_id].phase = "unknown"
            self._release_job(job_id)
            if future is not None and not future.done():
                future.set_exception(NoWorkerAvailableError("Remote worker disconnected; execution outcome unknown"))
        if worker is not None:
            worker.quarantined = True
            task = asyncio.create_task(self._close_socket(worker))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)

    async def _close_socket(self, worker: ConnectedWorker) -> None:
        try:
            await asyncio.wait_for(worker.websocket.close(code=1001), 0.25)
        except Exception:
            pass

    def _release_job(self, job_id: str) -> None:
        state = self._jobs.pop(job_id, None)
        self._pending_jobs.pop(job_id, None)
        self._job_worker_map.pop(job_id, None)
        self._job_request_map.pop(job_id, None)
        if state is not None:
            self._reserved_bytes = max(0, self._reserved_bytes - state.reserved_bytes)
            state.terminal.set()
            worker = state.worker
            if worker is not None:
                worker.in_flight_jobs = max(0, worker.in_flight_jobs - 1)
                worker.quarantined = any(
                    other.worker is worker and other.phase in {"cancel_requested", "unknown"}
                    for other in self._jobs.values()
                )
                if worker.in_flight_jobs == 0:
                    if worker.status != "unhealthy":
                        worker.status = "idle"
                    worker.active_job_id = None

    async def maintain(self) -> None:
        while True:
            self.registry.prune_stale_workers()
            await asyncio.sleep(min(1.0, max(0.02, self.registry.heartbeat_ttl_sec / 2)))

    async def close(self) -> None:
        self._closing = True
        for job_id in list(self._jobs):
            state = self._jobs.get(job_id)
            if state is None:
                continue
            if state.dispatch_attempted:
                self._request_cancel(job_id, "gateway_shutdown")
            else:
                self._pending_jobs[job_id].cancel()
                self._release_job(job_id)
        tasks = list(self._background_tasks)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for session_id in list(self.registry.sessions):
            self.registry.deregister(session_id)
        if self._background_tasks:
            await asyncio.gather(*list(self._background_tasks), return_exceptions=True)
