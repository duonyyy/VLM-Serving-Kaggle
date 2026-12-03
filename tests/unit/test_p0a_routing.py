"""Regression cases for explicit model routing and worker message identity."""

import asyncio
from unittest.mock import MagicMock

import pytest

from apps.gateway.dispatcher import JobDispatcher
from apps.gateway.registry import WorkerRegistry
from packages.contracts.models import matches_model_id
from packages.contracts.protocol import WorkerHeartbeat, WorkerJobResult, WorkerRegister
from packages.contracts.chat import ChatCompletionRequest
from packages.contracts.errors import ModelNotFoundError
from packages.contracts.extraction import ExtractionRequest
from packages.model_adapters.mock_adapter import MockAdapter
from packages.worker_runtime.executor import execute_chat_completion, execute_extraction


@pytest.mark.parametrize("requested", ["qwen", "2b", "Qwen/Qwen3-VL-2B-Instruct-AWQ", "", "   "])
def test_partial_or_empty_model_is_not_an_alias(requested):
    assert not matches_model_id(requested, "Qwen/Qwen3-VL-2B-Instruct")


@pytest.mark.parametrize("requested", ["qwen3-vl-2b", " QWEN3-VL-2B ", "Qwen/Qwen3-VL-2B-Instruct"])
def test_documented_aliases_match(requested):
    assert matches_model_id(requested, "Qwen/Qwen3-VL-2B-Instruct")


def test_custom_model_requires_exact_identity():
    assert matches_model_id("org/custom-vlm", "org/custom-vlm")
    assert not matches_model_id("custom-vlm", "org/custom-vlm")
    assert not matches_model_id("mock", "test-mock-vlm")


def test_heartbeat_worker_id_must_match_registered_identity():
    registry = WorkerRegistry("token")
    _, session, _ = registry.register(
        WorkerRegister(worker_id="owner", model_id="mock-vlm-2b", token="token"), MagicMock()
    )
    worker = registry.sessions[session]
    before = worker.last_heartbeat
    assert not registry.record_heartbeat(
        WorkerHeartbeat(worker_id="impostor", session_id=session, status="unhealthy", gpu_vram_allocated_bytes=42)
    )
    assert worker.status == "idle"
    assert worker.last_heartbeat == before
    assert worker.gpu_vram_allocated_bytes == 0


@pytest.mark.parametrize("request_id,sender", [("", "owner"), ("wrong", "owner"), ("expected", None)])
def test_job_result_requires_both_owner_and_exact_request_id(request_id, sender):
    async def run():
        dispatcher = JobDispatcher(WorkerRegistry("token"))
        future = asyncio.get_running_loop().create_future()
        dispatcher._pending_jobs["job"] = future
        dispatcher._job_worker_map["job"] = "owner"
        dispatcher._job_request_map["job"] = "expected"
        assert not dispatcher.resolve_job(
            WorkerJobResult(job_id="job", request_id=request_id, status="completed", result={}), sender
        )
        assert not future.done()

    asyncio.run(run())


def test_unassigned_pending_job_cannot_be_resolved():
    async def run():
        dispatcher = JobDispatcher(WorkerRegistry("token"))
        future = asyncio.get_running_loop().create_future()
        dispatcher._pending_jobs["job"] = future
        assert not dispatcher.resolve_job(
            WorkerJobResult(job_id="job", request_id="req", status="completed", result={}), "foreign"
        )
        assert not future.done()

    asyncio.run(run())


def test_shared_executor_rejects_wrong_model_before_decode_or_inference():
    # RemoteWorkerClient also uses these helpers; direct HTTP validation alone
    # would leave outbound workers able to execute a mismatched dispatch.
    adapter = MockAdapter()
    adapter.infer = MagicMock(side_effect=AssertionError("must not infer"))
    with pytest.raises(ModelNotFoundError):
        execute_chat_completion(adapter, ChatCompletionRequest(
            model="other-model", messages=[{"role": "user", "content": "hi"}]
        ))
    with pytest.raises(ModelNotFoundError):
        execute_extraction(adapter, ExtractionRequest(model="other-model", image_url="invalid-image"), "req")
    adapter.infer.assert_not_called()
