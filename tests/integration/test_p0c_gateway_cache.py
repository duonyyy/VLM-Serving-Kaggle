"""Real HTTP/WebSocket cache gates; optional built Gateway image, CPU/scripted worker."""
import asyncio
from contextlib import asynccontextmanager
import json
import os
import socket
import subprocess
import time

import httpx
import uvicorn
import websockets

from apps.gateway.app import create_gateway_app
from apps.gateway.config import GatewayConfig
from packages.contracts.protocol import WorkerRegister, WorkerJobResult
from packages.model_adapters.mock_adapter import MockAdapter
from packages.worker_runtime.remote_client import RemoteWorkerClient

CHAT = "/v1/chat/completions"
PAYLOAD = {"model": "mock", "messages": [{"role": "user", "content": "hello"}]}
HEADERS = {"Authorization": "Bearer cache-client"}


async def until(predicate):
    end = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < end
        await asyncio.sleep(.005)


@asynccontextmanager
async def gateway(**options):
    image = os.getenv("VLM_TEST_GATEWAY_IMAGE")
    container = server = task = None
    env = {"VLM_WORKER_AUTH_TOKEN": "cache-worker", "VLM_CLIENT_API_KEY": "cache-client", "VLM_ENABLE_CACHE": "true",
        "VLM_JOB_TIMEOUT_SEC": "2", "VLM_CACHE_NAMESPACE": "fixture-server-scope", **options}
    try:
        if image:
            command = ["docker", "run", "--detach", "--rm", "--publish", "127.0.0.1::8000"]
            for key, value in env.items():
                command += ["--env", f"{key}={value}"]
            container = subprocess.check_output([*command, image], text=True, timeout=30).strip()
            binding = subprocess.check_output(["docker", "port", container, "8000/tcp"], text=True, timeout=10)
            port = int(binding.strip().rsplit(":", 1)[1])
        else:
            from unittest.mock import patch
            with patch.dict(os.environ, env):
                app = create_gateway_app(GatewayConfig())
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
            task = asyncio.create_task(server.serve(sockets=[listener]))
        url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(base_url=url, headers=HEADERS, trust_env=False, timeout=5) as client:
            end = time.monotonic() + 20
            while True:
                try:
                    if (await client.get("/health/live")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < end
                await asyncio.sleep(.02)
            yield client, url.replace("http://", "ws://") + "/workers/connect"
    finally:
        if server is not None:
            server.should_exit = True
            await asyncio.wait_for(task, 5)
        if container:
            subprocess.run(["docker", "rm", "--force", container], capture_output=True, check=True, timeout=15)


@asynccontextmanager
async def scripted_worker(url, fingerprint="a" * 64, status="completed", label="answer"):
    calls = []
    async with websockets.connect(url) as ws:
        await ws.send(WorkerRegister(worker_id="scripted-cache", model_id="mock-vlm-2b", token="cache-worker",
            protocol_version=2, cache_fingerprint=fingerprint).model_dump_json())
        assert json.loads(await ws.recv())["status"] == "registered"
        async def serve():
            async for raw in ws:
                message = json.loads(raw)
                if message["type"] != "job_dispatch":
                    continue
                calls.append(message)
                if message["endpoint"] == CHAT:
                    result = {"id": "original", "created": 1, "model": "mock-vlm-2b", "choices": [{"message": {"content": label}}], "usage": {}}
                else:
                    result = {"request_id": message["request_id"], "model": "mock-vlm-2b", "status": status, "data": {"label": label}}
                result["timing"] = {"total_ms": 125}
                await ws.send(WorkerJobResult(job_id=message["job_id"], request_id=message["request_id"],
                    status="completed", result=result).model_dump_json())
        task = asyncio.create_task(serve())
        try:
            yield calls
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def test_real_remote_worker_hit_has_fresh_envelope_and_no_second_execution():
    async def run():
        async with gateway() as (http, url):
            adapter = MockAdapter()
            adapter.load({"simulate_latency_ms": 0})
            calls = []
            original = adapter.infer
            def counted(*args, **kwargs):
                calls.append(1)
                return original(*args, **kwargs)
            adapter.infer = counted
            remote = RemoteWorkerClient(url, adapter, "cache-worker")
            task = asyncio.create_task(remote.run())
            try:
                await until(lambda: remote.session_id is not None)
                first = await http.post(CHAT, json=PAYLOAD, headers={"X-Request-ID": "first"})
                second = await http.post(CHAT, json={**PAYLOAD, "model": "mock-vlm"}, headers={"X-Request-ID": "second"})
                assert first.status_code == second.status_code == 200
                assert second.json()["cached"] is True and len(calls) == 1
                assert first.json()["id"] != second.json()["id"]
                assert second.headers["x-request-id"] == "second"
                assert second.json()["timing"]["inference_ms"] == 0
                denied = await http.post(CHAT, json=PAYLOAD, headers={"Authorization": "Bearer wrong"})
                assert denied.status_code == 401
                stats = (await http.get("/v1/cache/stats")).json()
                assert stats["hits"] == stats["misses"] == stats["total_entries"] == 1
                assert 0 < stats["total_bytes"] <= stats["max_bytes"]
                assert stats["byte_accounting"] == "utf8_keys_and_stored_json"
                assert (await http.post("/v1/cache/clear")).status_code == 200
                await http.post(CHAT, json=PAYLOAD)
                assert len(calls) == 2
            finally:
                remote.stop()
                await asyncio.wait_for(task, 5)
    asyncio.run(run())


def test_deployment_replacement_and_legacy_do_not_reuse_old_output():
    async def run():
        async with gateway() as (http, url):
            for fingerprint, label in (("a" * 64, "revision-a"), ("b" * 64, "revision-b"), (None, "legacy")):
                async with scripted_worker(url, fingerprint=fingerprint, label=label) as calls:
                    first = await http.post(CHAT, json=PAYLOAD)
                    second = await http.post(CHAT, json=PAYLOAD)
                    assert first.status_code == second.status_code == 200
                    assert first.json()["choices"][0]["message"]["content"] == label
                    assert not first.json().get("cached")
                    assert bool(second.json().get("cached")) == bool(fingerprint)
                    assert len(calls) == (1 if fingerprint else 2)
    asyncio.run(run())


def test_mutable_images_sampling_and_custom_options_bypass_on_wire():
    async def run():
        async with gateway() as (http, url), scripted_worker(url) as calls:
            variants = [
                {**PAYLOAD, "temperature": .1}, {**PAYLOAD, "extra_params": {"top_p": 1}},
                {**PAYLOAD, "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "https://example.org/mutable.png"}}, {"type": "text", "text": "hello"}]}]},
            ]
            for payload in variants:
                for _ in range(2):
                    response = await http.post(CHAT, json=payload)
                    assert response.status_code == 200 and not response.json().get("cached")
            assert len(calls) == 6
            assert (await http.get("/v1/cache/stats")).json()["total_entries"] == 0
    asyncio.run(run())


def test_partial_extraction_bypasses_and_completed_has_fresh_request_id():
    async def run():
        async with gateway() as (http, url):
            payload = {"model": "mock", "image_url": "data:image/png;base64,AAA"}
            for status in ("partial", "completed"):
                async with scripted_worker(url, status=status) as calls:
                    first = await http.post("/v1/extract", json=payload, headers={"X-Request-ID": "extract-first"})
                    second = await http.post("/v1/extract", json=payload, headers={"X-Request-ID": "extract-second"})
                    assert first.status_code == second.status_code == 200
                    assert second.json()["request_id"] == "extract-second"
                    assert bool(second.json().get("cached")) == (status == "completed")
                    assert len(calls) == (1 if status == "completed" else 2)
    asyncio.run(run())


def test_container_env_byte_budget_rejects_large_entry_and_ttl_expires():
    async def run():
        async with gateway(VLM_CACHE_MAX_BYTES="400", VLM_CACHE_MAX_ENTRY_BYTES="400", VLM_CACHE_TTL_SEC="0.1") as (http, url), scripted_worker(url) as calls:
            for _ in range(2):
                assert (await http.post(CHAT, json=PAYLOAD)).status_code == 200
            assert len(calls) == 1
            await asyncio.sleep(.15)
            stats = (await http.get("/v1/cache/stats")).json()
            assert stats["total_bytes"] == stats["total_entries"] == 0 and stats["expirations"] == 1
            assert (await http.post(CHAT, json=PAYLOAD)).status_code == 200
            assert len(calls) == 2
        async with gateway(VLM_CACHE_MAX_BYTES="1", VLM_CACHE_MAX_ENTRY_BYTES="1") as (http, url), scripted_worker(url) as calls:
            for _ in range(2):
                assert (await http.post(CHAT, json=PAYLOAD)).status_code == 200
            stats = (await http.get("/v1/cache/stats")).json()
            assert stats["total_bytes"] == stats["total_entries"] == 0 and stats["rejections"] == 2
            assert len(calls) == 2
    asyncio.run(run())
