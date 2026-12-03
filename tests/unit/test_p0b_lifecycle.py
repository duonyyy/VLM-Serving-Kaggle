"""Adversarial lifecycle regressions; assertions concern real reservations."""
import asyncio
import json
import time

import pytest

from apps.gateway.dispatcher import JobDispatcher, JobTimeoutError
from apps.gateway.dispatcher import QueueFullError
from apps.gateway.registry import ConnectedWorker, WorkerRegistry
from apps.gateway.scheduler import WorkerScheduler
from packages.contracts.models import ModelCapabilities
from packages.contracts.protocol import WorkerHeartbeat, WorkerJobResult, WorkerRegister, WorkerJobCancelAck


class Socket:
    def __init__(self, send_delay=0):
        self.messages = asyncio.Queue()
        self.send_delay = send_delay
        self.closed = False

    async def send_text(self, text):
        await self.messages.put(json.loads(text))
        if self.send_delay:
            await asyncio.sleep(self.send_delay)

    async def close(self, **kwargs):
        self.closed = True


def setup(send_delay=0):
    registry = WorkerRegistry("token")
    socket = Socket(send_delay)
    _, sid, _ = registry.register(WorkerRegister(worker_id="worker", model_id="mock", token="token", protocol_version=2), socket)
    return registry, socket, sid, JobDispatcher(registry, default_timeout_sec=0.04)


def test_timeout_keeps_reservation_until_matching_terminal_result():
    async def run():
        registry, socket, sid, dispatcher = setup()
        job = asyncio.create_task(dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock"))
        dispatch = await asyncio.wait_for(socket.messages.get(), 1)
        with pytest.raises(JobTimeoutError):
            await job
        assert registry.sessions[sid].in_flight_jobs == 1
        assert dispatcher.pending_count == 1
        ack = WorkerJobCancelAck(job_id=dispatch["job_id"], request_id="req", state="cancel_requested")
        assert not dispatcher.acknowledge_cancel(ack, "foreign")
        assert dispatcher.acknowledge_cancel(ack, sid)
        assert registry.sessions[sid].in_flight_jobs == 1
        registry.record_heartbeat(WorkerHeartbeat(worker_id="worker", session_id=sid, status="idle"))
        assert registry.get_available_worker("mock") is None
        result = WorkerJobResult(job_id=dispatch["job_id"], request_id="req", status="failed", error="stopped")
        assert not dispatcher.resolve_job(result, "foreign")
        assert registry.sessions[sid].in_flight_jobs == 1
        assert dispatcher.resolve_job(result, sid)
        assert registry.sessions[sid].in_flight_jobs == 0
        assert dispatcher.pending_count == 0
        assert not dispatcher.resolve_job(result, sid)
        # Let cancellation housekeeping observe terminal completion.
        await asyncio.sleep(0)
    asyncio.run(run())


def test_deadline_includes_queue_wait():
    async def run():
        registry, socket, sid, dispatcher = setup()
        registry.sessions[sid].in_flight_jobs = 1
        registry.sessions[sid].status = "busy"
        start = time.monotonic()
        with pytest.raises(JobTimeoutError):
            await dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock", timeout_sec=0.04)
        assert time.monotonic() - start < 0.2
        assert socket.messages.empty()
        assert dispatcher.pending_count == 0
        assert registry.sessions[sid].in_flight_jobs == 1
    asyncio.run(run())


def test_unknown_outcome_quarantines_and_closes_socket():
    async def run():
        registry, socket, sid, dispatcher = setup()
        dispatcher.cancel_grace_sec = 0.01
        with pytest.raises(JobTimeoutError):
            await dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock")
        await asyncio.gather(*list(dispatcher._background_tasks))
        assert socket.closed
        assert registry.sessions[sid].quarantined
        assert registry.sessions[sid].in_flight_jobs == 1
        assert next(iter(dispatcher._jobs.values())).phase == "unknown"
        registry.deregister(sid)
        assert dispatcher.pending_count == 0
        await dispatcher.close()
    asyncio.run(run())


def test_expired_heartbeat_fails_assigned_waiter_and_cleans_queue():
    async def run():
        registry, socket, sid, dispatcher = setup()
        job = asyncio.create_task(dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock", timeout_sec=1))
        await socket.messages.get()
        registry.sessions[sid].last_heartbeat = time.time() - 100
        registry.prune_stale_workers()
        from apps.gateway.dispatcher import NoWorkerAvailableError
        with pytest.raises(NoWorkerAvailableError):
            await job
        assert dispatcher.pending_count == 0
        assert not registry.sessions
        await dispatcher.close()
    asyncio.run(run())


def test_deadline_also_bounds_blocked_send():
    async def run():
        registry, socket, sid, dispatcher = setup(send_delay=0.3)
        start = time.monotonic()
        with pytest.raises(JobTimeoutError):
            await dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock", timeout_sec=0.04)
        assert time.monotonic() - start < 0.2
        assert registry.sessions[sid].in_flight_jobs == 1
        # Simulate the socket closing after ambiguous delivery.
        dispatcher.handle_worker_disconnect(sid)
        await asyncio.sleep(0)
    asyncio.run(run())


@pytest.mark.parametrize("concurrent", [False, True])
def test_idle_heartbeat_never_bypasses_capacity(concurrent):
    worker = ConnectedWorker(session_id="sid", worker_id="w", model_id="mock", status="idle",
        capabilities=ModelCapabilities(supports_concurrency=concurrent), in_flight_jobs=1, max_concurrency=1)
    assert WorkerScheduler().select_worker([worker], "mock") is None


def test_cancelling_dispatch_waiter_keeps_remote_slot():
    async def run():
        registry, socket, sid, dispatcher = setup()
        job = asyncio.create_task(dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock", timeout_sec=1))
        dispatch = await asyncio.wait_for(socket.messages.get(), 1)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert registry.sessions[sid].in_flight_jobs == 1
        assert dispatcher.resolve_job(WorkerJobResult(job_id=dispatch["job_id"], request_id="req", status="failed"), sid)
        assert registry.sessions[sid].in_flight_jobs == 0
        await asyncio.sleep(0)
    asyncio.run(run())


def test_legacy_cancel_fences_reconnect_but_allows_upgraded_worker():
    async def run():
        registry, socket, sid, dispatcher = setup()
        registry.sessions[sid].protocol_version = 1
        with pytest.raises(JobTimeoutError):
            await dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock")
        assert sid not in registry.sessions
        assert dispatcher.pending_count == 0
        legacy = WorkerRegister(worker_id="worker", model_id="mock", token="token")
        assert not registry.register(legacy, Socket())[0]
        upgraded = legacy.model_copy(update={"protocol_version": 2})
        assert registry.register(upgraded, Socket())[0]
        await dispatcher.close()
    asyncio.run(run())


def test_queue_byte_reservation_survives_timeout_then_releases_once():
    async def run():
        registry, socket, sid, dispatcher = setup()
        dispatcher.max_queue_bytes = 1200
        job = asyncio.create_task(dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock", payload_size_bytes=100))
        dispatch = await socket.messages.get()
        with pytest.raises(JobTimeoutError):
            await job
        assert dispatcher._reserved_bytes == 1124
        with pytest.raises(QueueFullError):
            await dispatcher.dispatch_job("/v1/chat/completions", {}, "second", "mock", payload_size_bytes=100)
        assert dispatcher.resolve_job(WorkerJobResult(job_id=dispatch["job_id"], request_id="req", status="failed"), sid)
        assert dispatcher._reserved_bytes == 0
        await dispatcher.close()
    asyncio.run(run())


def test_unknown_backend_completion_retires_session_instead_of_reusing_it():
    async def run():
        registry, socket, sid, dispatcher = setup()
        task = asyncio.create_task(dispatcher.dispatch_job("/v1/chat/completions", {}, "req", "mock", timeout_sec=1))
        dispatch = await socket.messages.get()
        assert dispatcher.resolve_job(WorkerJobResult(job_id=dispatch["job_id"], request_id="req", status="failed",
            error_code="execution_unknown", error="CUDA completion unconfirmed"), sid)
        from apps.gateway.dispatcher import NoWorkerAvailableError
        with pytest.raises(NoWorkerAvailableError):
            await task
        assert sid not in registry.sessions
        assert dispatcher.pending_count == 0
        assert dispatcher._reserved_bytes == 0
        await dispatcher.close()
    asyncio.run(run())
