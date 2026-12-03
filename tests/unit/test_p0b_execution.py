"""Use a real blocking thread to distinguish task cancellation from compute exit."""
import asyncio
import json
from contextlib import nullcontext
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from packages.contracts.control import ExecutionControl, ExecutionStopped, execution_context
from packages.worker_runtime.execution import ExecutionPool, ExecutionCapacityError
from packages.model_adapters.qwen_vl import QwenVLAdapter
from packages.model_adapters.mock_adapter import MockAdapter
from packages.worker_runtime.remote_client import RemoteWorkerClient
from packages.contracts.protocol import GatewayJobDispatch


async def entered(event):
    end = time.monotonic() + 2
    while not event.is_set():
        assert time.monotonic() < end
        await asyncio.sleep(0.005)


def test_repeated_cancel_does_not_release_live_thread_or_admit_extra_work():
    async def run():
        pool = ExecutionPool(max_pending=1)
        start, release = threading.Event(), threading.Event()
        def block():
            start.set()
            assert release.wait(2)
        task = pool.submit(ExecutionControl(time.monotonic() + 10), block)
        try:
            await entered(start)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert pool.lock.locked()
            with pytest.raises(ExecutionCapacityError):
                pool.submit(ExecutionControl(time.monotonic() + 10), lambda: None)
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await pool.close()
        assert not pool.lock.locked()
        assert not pool.jobs
    asyncio.run(run())


def test_queued_cancel_finishes_without_starting_another_thread():
    async def run():
        pool = ExecutionPool(max_pending=2)
        start, release = threading.Event(), threading.Event()
        calls = []
        first = pool.submit(ExecutionControl(time.monotonic() + 10), lambda: (start.set(), release.wait(2)))
        try:
            await entered(start)
            control = ExecutionControl(time.monotonic() + 10)
            second = pool.submit(control, lambda: calls.append("must not execute"))
            control.cancel()
            with pytest.raises(ExecutionStopped):
                await asyncio.wait_for(asyncio.shield(second), 0.2)
            assert calls == []
            assert pool.lock.locked()
        finally:
            release.set()
            await first
            await pool.close()
    asyncio.run(run())


def test_mock_adapter_cooperatively_stops_long_execution():
    async def run():
        adapter = MockAdapter()
        adapter.load({"simulate_latency_ms": 3000})
        pool = ExecutionPool(max_pending=1)
        control = ExecutionControl(time.monotonic() + 10)
        task = pool.submit(control, adapter.infer, "hi")
        while not pool.lock.locked():
            await asyncio.sleep(0)
        control.cancel()
        with pytest.raises(ExecutionStopped):
            await asyncio.wait_for(asyncio.shield(task), 0.5)
        assert not pool.lock.locked()
        await pool.close()
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["cancelled", "deadline_exceeded"])
def test_qwen_wires_stopping_criteria_without_loading_weights(monkeypatch, reason):
    control = ExecutionControl(time.monotonic() + 10)
    # This is a generation-contract test, not real Qwen/GPU verification.
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list))
    adapter = QwenVLAdapter()
    adapter._status = "READY"
    adapter.device_name = "cpu"
    adapter.torch = SimpleNamespace(inference_mode=nullcontext, bool=bool,
        full=lambda shape, value, **kwargs: [value] * shape[0])
    class Inputs(dict):
        def to(self, device):
            return self
    ids = SimpleNamespace(shape=(1, 3), device="cpu")
    adapter.processor = SimpleNamespace(apply_chat_template=lambda *a, **k: Inputs(input_ids=ids))
    def generate(**kwargs):
        if reason == "deadline_exceeded":
            control.deadline = time.monotonic() - 1
        else:
            control.cancel()
        assert kwargs["stopping_criteria"][0](ids, None) == [True]
        return []
    adapter.model = SimpleNamespace(device="cpu", generate=generate)
    with pytest.raises(ExecutionStopped) as error, execution_context(control):
        adapter.infer("hi")
    assert error.value.reason == reason


@pytest.mark.parametrize("case", ["expired", "foreign_session", "cancel_before_start", "duplicate", "overflow"])
def test_remote_admission_never_executes_rejected_jobs(case):
    async def run():
        messages, calls = [], []
        adapter = MockAdapter()
        adapter.load({"simulate_latency_ms": 0})
        original = adapter.infer
        def infer(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)
        adapter.infer = infer
        remote = RemoteWorkerClient("ws://unused", adapter, "token")
        class Socket:
            async def send(self, value):
                messages.append(json.loads(value))
        socket = Socket()
        dispatch = GatewayJobDispatch(job_id="job", request_id="req", endpoint="/v1/chat/completions",
            session_id="session", payload={"model": "mock", "messages": [{"role": "user", "content": "hi"}]})
        if case == "expired":
            dispatch.deadline_unix_ms = int((time.time() - 1) * 1000)
        if case == "foreign_session":
            dispatch.session_id = "other"
        await remote._admit(socket, "session", dispatch)
        if case == "cancel_before_start":
            remote._controls["job"].cancel()
        if case in {"duplicate", "overflow"}:
            extra = dispatch if case == "duplicate" else dispatch.model_copy(update={"job_id": "second"})
            await remote._admit(socket, "session", extra)
        if remote._active_tasks:
            await asyncio.gather(*list(remote._active_tasks.values()))
        assert len(calls) == (1 if case in {"duplicate", "overflow"} else 0)
        assert len(remote._seen) <= 128
        assert not remote._active_tasks
        assert not remote._controls
        assert not remote._requests
        if case == "overflow":
            assert any(message.get("error_code") == "worker_busy" for message in messages)
        await remote._pool.close()
    asyncio.run(run())


@pytest.mark.parametrize("sync_fails", [False, True])
def test_qwen_confirms_correct_cuda_device_on_preprocessing_exception(sync_fails):
    adapter = QwenVLAdapter()
    adapter._status = "READY"
    adapter.device_name = "cuda:1"
    adapter.model = SimpleNamespace(device="cuda:1")
    devices = []
    def synchronize(device):
        devices.append(device)
        if sync_fails:
            raise RuntimeError("Cannot confirm device completion")
    adapter.torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=synchronize))
    def fail_before_generate(*args, **kwargs):
        raise ExecutionStopped("cancelled")
    adapter._infer = fail_before_generate
    with pytest.raises(RuntimeError):
        adapter.infer("hi")
    assert devices == ["cuda:1"]
    assert adapter.status == ("ERROR" if sync_fails else "READY")
