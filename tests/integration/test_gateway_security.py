"""Exercise P0-A through the CLI process and real HTTP/WebSocket connections.

Set VLM_TEST_GATEWAY_IMAGE to run the same cases against a built Docker image.
All credentials are disposable fixtures, not deployment secrets.
"""

import asyncio
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import NamedTuple

import httpx
import pytest
import websockets

from packages.contracts.errors import ErrorResponse
from packages.contracts.protocol import WorkerHeartbeat, WorkerJobResult, WorkerRegister
from apps.gateway.app import create_gateway_app
from fastapi.testclient import TestClient
from packages.model_adapters.mock_adapter import MockAdapter
from packages.worker_runtime.app import create_app
from packages.worker_runtime.manager import ModelManager


class Gateway(NamedTuple):
    url: str
    token: str
    key: str


@pytest.fixture(params=[False, True], ids=["env-only", "cli-overrides-env"])
def gateway(request):
    env = {
        "VLM_WORKER_AUTH_TOKEN": "fixture-env-worker",
        "VLM_CLIENT_API_KEY": "fixture-env-client",
        "VLM_ENABLE_CACHE": "false",
        "VLM_JOB_TIMEOUT_SEC": "3",
        "VLM_HEARTBEAT_TIMEOUT_SEC": "30",
    }
    token, key = env["VLM_WORKER_AUTH_TOKEN"], env["VLM_CLIENT_API_KEY"]
    flags = []
    if request.param:
        token, key = "fixture-cli-worker", "fixture-cli-client"
        flags = ["--token", token, "--client-key", key]
    image = os.getenv("VLM_TEST_GATEWAY_IMAGE")
    process = None
    container = None
    try:
        if image:
            command = ["docker", "run", "--detach", "--rm", "--publish", "127.0.0.1::8000"]
            for name, value in env.items():
                command += ["--env", f"{name}={value}"]
            command += [image, "python", "-m", "apps.gateway.server", "--host", "0.0.0.0", "--port", "8000", *flags]
            container = subprocess.check_output(command, text=True, timeout=60).strip()
            binding = subprocess.check_output(["docker", "port", container, "8000/tcp"], text=True, timeout=10)
            port = int(binding.strip().rsplit(":", 1)[1])
        else:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            process = subprocess.Popen(
                [sys.executable, "-m", "apps.gateway.server", "--host", "127.0.0.1", "--port", str(port), *flags],
                cwd=Path(__file__).resolve().parents[2],
                env={**os.environ, **env},
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 20
        with httpx.Client(base_url=url, timeout=0.5, trust_env=False) as client:
            while time.monotonic() < deadline:
                if process is not None and process.poll() is not None:
                    pytest.fail("Gateway CLI exited before startup")
                try:
                    if client.get("/health/live").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail("Gateway CLI did not start within 20 seconds")
        yield Gateway(url, token, key)
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if container is not None:
            subprocess.run(["docker", "rm", "--force", container], check=True, capture_output=True, timeout=20)


def assert_error(response, status, code):
    assert response.status_code == status, response.text
    error = ErrorResponse.model_validate(response.json())
    assert error.error.code == code
    assert error.request_id == response.headers["x-request-id"]


def test_cli_auth_and_structured_errors(gateway):
    with httpx.Client(base_url=gateway.url, trust_env=False) as client:
        invalid_auth = [None, "Bearer wrong", "Basic wrong", "Bearer", "Bearer wrong extra", "Bearer Bearer wrong"]
        if gateway.key != "fixture-env-client":
            invalid_auth.append("Bearer fixture-env-client")
        for auth in invalid_auth:
            headers = {"Authorization": auth} if auth is not None else {}
            response = client.get("/v1/models", headers=headers)
            assert_error(response, 401, "invalid_api_key")
            assert response.headers["www-authenticate"] == "Bearer"
        client.headers["Authorization"] = f"Bearer {gateway.key}"
        assert client.get("/v1/models").status_code == 200
        assert_error(client.post("/v1/chat/completions", json={}), 422, "invalid_payload")
        assert_error(client.post("/v1/chat/completions", content="{"), 422, "invalid_payload")


async def register(ws, gateway, worker_id="same-worker", token=None):
    await ws.send(WorkerRegister(
        worker_id=worker_id, model_id="Qwen/Qwen3-VL-2B-Instruct", token=token or gateway.token
    ).model_dump_json())
    return json.loads(await asyncio.wait_for(ws.recv(), 2))


async def heartbeat_barrier(ws, session):
    await ws.send(WorkerHeartbeat(worker_id="same-worker", session_id=session).model_dump_json())
    assert json.loads(await asyncio.wait_for(ws.recv(), 2))["type"] == "heartbeat_ack"


def test_worker_auth_alias_and_wrong_model(gateway):
    async def run():
        ws_url = gateway.url.replace("http://", "ws://") + "/workers/connect"
        async with websockets.connect(ws_url) as wrong:
            bad_token = "fixture-env-worker" if gateway.token != "fixture-env-worker" else "fixture-wrong-worker"
            ack = await register(wrong, gateway, token=bad_token)
            assert ack["status"] == "rejected"
        async with websockets.connect(ws_url) as owner, httpx.AsyncClient(
            base_url=gateway.url, headers={"Authorization": f"Bearer {gateway.key}"}, trust_env=False
        ) as client:
            ack = await register(owner, gateway)
            assert ack["status"] == "registered"
            for model in ["qwen", "2b", "Qwen/Qwen3-VL-2B-Instruct-AWQ", "", "missing-model"]:
                for endpoint, payload in [
                    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                    ("/v1/extract", {"image_url": "intentionally-not-decoded"}),
                ]:
                    assert_error(await client.post(endpoint, json={"model": model, **payload}), 404, "model_not_found")
            pending = asyncio.create_task(client.post("/v1/chat/completions", json={
                "model": " QWEN3-VL-2B ", "messages": [{"role": "user", "content": "hi"}]
            }))
            dispatch = json.loads(await asyncio.wait_for(owner.recv(), 2))
            assert dispatch["payload"]["model"] == "Qwen/Qwen3-VL-2B-Instruct"
            await owner.send(WorkerJobResult(
                job_id=dispatch["job_id"], request_id=dispatch["request_id"], status="completed", result={"ok": True}
            ).model_dump_json())
            assert (await pending).json() == {"ok": True}
    asyncio.run(run())


def test_result_cannot_cross_sessions_even_with_same_worker_id(gateway):
    async def run():
        ws_url = gateway.url.replace("http://", "ws://") + "/workers/connect"
        async with websockets.connect(ws_url) as first, websockets.connect(ws_url) as second:
            first_ack = await register(first, gateway)
            second_ack = await register(second, gateway)
            assert first_ack["session_id"] != second_ack["session_id"]
            # This socket may not change the other session's readiness/telemetry.
            await second.send(WorkerHeartbeat(
                worker_id="same-worker", session_id=first_ack["session_id"], status="unhealthy"
            ).model_dump_json())
            await heartbeat_barrier(second, second_ack["session_id"])
            async with httpx.AsyncClient(
                base_url=gateway.url, headers={"Authorization": f"Bearer {gateway.key}"}, trust_env=False
            ) as client:
                pending = asyncio.create_task(client.post("/v1/chat/completions", json={
                    "model": "qwen3-vl-2b", "messages": [{"role": "user", "content": "hi"}]
                }))
                # Least-loaded chooses the first (oldest heartbeat) idle session.
                dispatch = json.loads(await asyncio.wait_for(first.recv(), 2))
                result = WorkerJobResult(
                    job_id=dispatch["job_id"], request_id=dispatch["request_id"], status="completed", result={"owner": True}
                )
                await second.send(result.model_dump_json())
                await heartbeat_barrier(second, second_ack["session_id"])
                assert not pending.done()
                for request_id in ["", "foreign-request"]:
                    await first.send(result.model_copy(update={"request_id": request_id}).model_dump_json())
                    await heartbeat_barrier(first, first_ack["session_id"])
                    assert not pending.done()
                await first.send(result.model_dump_json())
                response = await pending
                assert response.status_code == 200
                assert response.json() == {"owner": True}
    asyncio.run(run())


def test_app_factory_reads_environment_at_creation_time(monkeypatch):
    monkeypatch.setenv("VLM_WORKER_AUTH_TOKEN", "factory-worker")
    monkeypatch.setenv("VLM_CLIENT_API_KEY", "factory-client")
    with TestClient(create_gateway_app()) as client:
        assert_error(client.get("/v1/models"), 401, "invalid_api_key")
        assert client.get("/v1/models", headers={"Authorization": "Bearer factory-client"}).status_code == 200


def test_direct_worker_alias_and_structured_wrong_model_errors():
    manager = ModelManager()
    manager.set_adapter(MockAdapter(), {"simulate_latency_ms": 0})
    with TestClient(create_app(manager)) as client:
        response = client.post("/v1/chat/completions", json={
            "model": "mock", "messages": [{"role": "user", "content": "hi"}]
        })
        assert response.status_code == 200
        assert response.json()["model"] == "mock-vlm-2b"
        for endpoint, payload in [
            ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/extract", {"image_url": "invalid-image"}),
        ]:
            assert_error(client.post(endpoint, json={"model": "vlm", **payload}), 404, "model_not_found")
