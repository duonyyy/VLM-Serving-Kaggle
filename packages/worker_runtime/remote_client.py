"""Outbound worker with bounded admission and execution ownership across sessions."""
from __future__ import annotations

import asyncio
from collections import deque
import json
import random
import sys
import time
import uuid
from typing import Any

import websockets

from packages.contracts.chat import ChatCompletionRequest
from packages.contracts.extraction import ExtractionRequest
from packages.contracts.limits import MAX_MESSAGE_BYTES, PayloadTooLargeError
from packages.contracts.protocol import (
    GatewayJobDispatch, GatewayJobCancel, GatewayRegisterAck, WorkerHeartbeat,
    WorkerJobResult, WorkerJobCancelAck, WorkerRegister,
)
from packages.model_adapters.base import BaseModelAdapter
from packages.contracts.control import ExecutionControl, ExecutionStopped
from packages.telemetry.context import set_request_id
from packages.telemetry.logging import get_logger
from packages.telemetry.timer import get_gpu_memory_stats
from .execution import ExecutionPool
from .executor import execute_chat_completion, execute_extraction

logger = get_logger("remote_worker_client")


def get_gpu_info() -> dict[str, Any]:
    try:
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            return {"name": props.name, "total_memory_bytes": props.total_memory, "cuda_available": True}
    except Exception:
        pass
    return {"name": "CPU/Mock", "cuda_available": False}


class RemoteWorkerClient:
    def __init__(self, gateway_ws_url: str, adapter: BaseModelAdapter, auth_token: str,
                 worker_id: str | None = None, max_reconnect_delay_sec: float = 30.0) -> None:
        self.gateway_ws_url = gateway_ws_url
        self.adapter = adapter
        self.auth_token = auth_token
        self.worker_id = worker_id or f"worker_{uuid.uuid4().hex[:8]}"
        self.max_reconnect_delay_sec = max_reconnect_delay_sec
        self.session_id: str | None = None
        self._pool = ExecutionPool(max_pending=1)
        self._execution_lock = self._pool.lock
        self._stop_event = asyncio.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._controls: dict[str, ExecutionControl] = {}
        self._seen: deque[str] = deque(maxlen=128)
        self._requests: dict[str, str] = {}

    def stop(self) -> None:
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop_event.set)
        else:
            self._stop_event.set()

    async def run(self) -> None:
        self._loop = asyncio.get_running_loop()
        attempts = 0
        try:
            while not self._stop_event.is_set():
                if self.adapter.status != "READY":
                    logger.error("Adapter is unhealthy; worker restart is required before reconnect")
                    await self._stop_event.wait()
                    break
                try:
                    await self._connect_and_serve()
                    attempts = 0
                except Exception as exc:
                    if self._stop_event.is_set():
                        break
                    attempts += 1
                    delay = min(2 ** min(attempts - 1, 10), self.max_reconnect_delay_sec) + random.uniform(0.1, 1)
                    logger.warning(f"Worker connection lost ({type(exc).__name__}); retry after {delay:.1f}s")
                    try:
                        await asyncio.wait_for(self._stop_event.wait(), delay)
                    except asyncio.TimeoutError:
                        pass
        finally:
            await self._drain("worker_shutdown")
            await self._pool.close()

    async def _drain(self, reason: str) -> None:
        for control in list(self._controls.values()):
            control.cancel(reason)
        while self._active_tasks:
            try:
                await asyncio.shield(asyncio.gather(*list(self._active_tasks.values()), return_exceptions=True))
            except asyncio.CancelledError:
                continue

    async def _connect_and_serve(self) -> None:
        # No new session may register while the prior session still owns compute.
        await self._drain("session_replaced")
        self._seen.clear()
        async with websockets.connect(self.gateway_ws_url, max_size=MAX_MESSAGE_BYTES,
                                      max_queue=1, compression=None, close_timeout=1) as ws:
            # This transport executes under one lock, even for a custom adapter
            # that advertises higher capacity through a different engine interface.
            capabilities = self.adapter.capabilities.model_copy(update={"supports_concurrency": False, "max_concurrency": 1})
            await ws.send(WorkerRegister(worker_id=self.worker_id, model_id=self.adapter.model_id,
                token=self.auth_token, capabilities=capabilities, device_info=get_gpu_info(), protocol_version=2,
                cache_fingerprint=self.adapter.cache_fingerprint).model_dump_json())
            ack = GatewayRegisterAck.model_validate(json.loads(await asyncio.wait_for(ws.recv(), 5)))
            if ack.status != "registered":
                raise RuntimeError("Worker registration rejected")
            session = ack.session_id
            self.session_id = session
            tasks = [asyncio.create_task(self._heartbeat_loop(ws, session, ack.heartbeat_interval_sec)),
                     asyncio.create_task(self._listener_loop(ws, session)), asyncio.create_task(self._stop_event.wait())]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await self._drain("worker_shutdown" if self._stop_event.is_set() else "connection_lost")
                self.session_id = None

    async def _heartbeat_loop(self, ws: Any, session: str, interval: float) -> None:
        while True:
            await asyncio.sleep(interval)
            stats = get_gpu_memory_stats()
            await ws.send(WorkerHeartbeat(worker_id=self.worker_id, session_id=session,
                status="unhealthy" if self.adapter.status != "READY" else ("busy" if self._active_tasks else "idle"),
                gpu_vram_allocated_bytes=stats.get("allocated_bytes") if stats else None).model_dump_json())

    async def _listener_loop(self, ws: Any, session: str) -> None:
        while True:
            text = await ws.recv()
            if len(text.encode("utf-8")) > MAX_MESSAGE_BYTES:
                raise ValueError("Worker protocol message exceeds byte limit")
            data = json.loads(text)
            if data.get("type") == "heartbeat_ack":
                continue
            if data.get("type") == "job_cancel":
                cancel = GatewayJobCancel.model_validate(data)
                control = self._controls.get(cancel.job_id)
                if control is not None:
                    control.cancel(cancel.reason)
                await ws.send(WorkerJobCancelAck(job_id=cancel.job_id,
                    request_id=self._requests.get(cancel.job_id, ""),
                    state="cancel_requested" if control else "not_found").model_dump_json())
            elif data.get("type") == "job_dispatch":
                await self._admit(ws, session, GatewayJobDispatch.model_validate(data))

    async def _admit(self, ws: Any, session: str, dispatch: GatewayJobDispatch) -> None:
        if dispatch.job_id in self._seen:
            return
        if dispatch.session_id is not None and dispatch.session_id != session:
            await self._failed(ws, dispatch, "stale_session")
            return
        if self._active_tasks or self.adapter.status != "READY":
            await self._failed(ws, dispatch, "worker_busy")
            return
        budget = dispatch.timeout_sec
        if dispatch.deadline_unix_ms is not None:
            budget = min(budget, dispatch.deadline_unix_ms / 1000 - time.time())
        if budget <= 0:
            await self._failed(ws, dispatch, "deadline_exceeded")
            return
        control = ExecutionControl(time.monotonic() + budget)
        self._seen.append(dispatch.job_id)
        self._controls[dispatch.job_id] = control
        self._requests[dispatch.job_id] = dispatch.request_id
        task = asyncio.create_task(self._execute_and_respond(ws, dispatch, control))
        self._active_tasks[dispatch.job_id] = task

    async def _failed(self, ws: Any, dispatch: GatewayJobDispatch, code: str) -> None:
        await ws.send(WorkerJobResult(job_id=dispatch.job_id, request_id=dispatch.request_id,
            status="failed", error=code, error_code=code).model_dump_json())

    async def _execute_and_respond(self, ws: Any, dispatch: GatewayJobDispatch, control: ExecutionControl) -> None:
        execution = None
        set_request_id(dispatch.request_id)
        try:
            if dispatch.endpoint == "/v1/chat/completions":
                request = ChatCompletionRequest.model_validate(dispatch.payload)
                execution = self._pool.submit(control, execute_chat_completion, self.adapter, request)
            elif dispatch.endpoint == "/v1/extract":
                request = ExtractionRequest.model_validate(dispatch.payload)
                execution = self._pool.submit(control, execute_extraction, self.adapter, request, dispatch.request_id)
            else:
                raise ValueError("Unsupported endpoint")
            response = await asyncio.shield(execution)
            result = WorkerJobResult(job_id=dispatch.job_id, request_id=dispatch.request_id,
                status="completed", result=response.model_dump(), timing=response.timing)
        except asyncio.CancelledError:
            control.cancel()
            if execution is not None:
                while not execution.done():
                    try:
                        await asyncio.shield(execution)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
            result = WorkerJobResult(job_id=dispatch.job_id, request_id=dispatch.request_id,
                status="failed", error="Execution cancelled", error_code="cancelled")
        except Exception as exc:
            result = WorkerJobResult(job_id=dispatch.job_id, request_id=dispatch.request_id,
                status="failed", error=str(exc), error_code="execution_unknown" if self.adapter.status == "ERROR"
                else exc.reason if isinstance(exc, ExecutionStopped)
                else ("payload_too_large" if isinstance(exc, PayloadTooLargeError) else None))
        try:
            await asyncio.wait_for(ws.send(result.model_dump_json()), 1)
        except Exception:
            pass
        finally:
            self._active_tasks.pop(dispatch.job_id, None)
            self._controls.pop(dispatch.job_id, None)
            self._requests.pop(dispatch.job_id, None)
