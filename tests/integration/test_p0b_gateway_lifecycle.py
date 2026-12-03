"""Real HTTP/WS, real blocking CPU thread; optional built Gateway container."""
import asyncio
import base64
from contextlib import asynccontextmanager
import io
import os
import socket
import subprocess
import threading
import time

import httpx
from PIL import Image
import pytest
import uvicorn
import websockets

from apps.gateway.app import create_gateway_app
from apps.gateway.config import GatewayConfig
from packages.contracts.limits import MAX_MESSAGE_BYTES
from packages.model_adapters.mock_adapter import MockAdapter
from packages.worker_runtime.remote_client import RemoteWorkerClient
from packages.worker_runtime import remote_client as worker_module
from packages.worker_runtime.app import create_app
from packages.worker_runtime.manager import ModelManager


async def until(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Condition did not become true before deadline"
        await asyncio.sleep(0.005)


@asynccontextmanager
async def gateway(timeout=2, grace=0.5, registration_timeout=0.1):
    image = os.getenv("VLM_TEST_GATEWAY_IMAGE")
    container = server_task = server = None
    try:
        if image:
            command = ["docker", "run", "--detach", "--rm", "--publish", "127.0.0.1::8000"]
            for key, value in {
                "VLM_WORKER_AUTH_TOKEN": "lifecycle-fixture", "VLM_CLIENT_API_KEY": "", "VLM_ENABLE_CACHE": "false",
                "VLM_JOB_TIMEOUT_SEC": str(timeout), "VLM_CANCEL_GRACE_SEC": str(grace),
                "VLM_REGISTRATION_TIMEOUT_SEC": str(registration_timeout),
            }.items():
                command += ["--env", f"{key}={value}"]
            container = subprocess.check_output([*command, image], text=True, timeout=30).strip()
            binding = subprocess.check_output(["docker", "port", container, "8000/tcp"], text=True, timeout=10)
            port = int(binding.strip().rsplit(":", 1)[1])
            app = None
        else:
            app = create_gateway_app(GatewayConfig(worker_auth_token="lifecycle-fixture", client_api_key=None,
                job_timeout_sec=timeout, cancel_grace_sec=grace, enable_cache=False, registration_timeout_sec=registration_timeout))
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error",
                ws_max_size=MAX_MESSAGE_BYTES, ws_max_queue=1, ws_per_message_deflate=False))
            server_task = asyncio.create_task(server.serve(sockets=[listener]))
            await until(lambda: server.started)
        url = f"http://127.0.0.1:{port}"
        async with httpx.AsyncClient(trust_env=False, timeout=1) as client:
            deadline = time.monotonic() + 15
            while True:
                try:
                    if (await client.get(url + "/health/live")).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline
                await asyncio.sleep(0.02)
        yield app, url
    finally:
        if server is not None:
            server.should_exit = True
            await asyncio.wait_for(server_task, 5)
        if container is not None:
            subprocess.run(["docker", "rm", "--force", container], check=True, capture_output=True, timeout=15)


class BlockingAdapter(MockAdapter):
    def __init__(self):
        super().__init__()
        self.load({"simulate_latency_ms": 0})
        self.entered = threading.Event()
        self.release = threading.Event()
        self.active = self.maximum_active = self.calls = 0

    def infer(self, prompt, **kwargs):
        self.active += 1
        self.calls += 1
        self.maximum_active = max(self.maximum_active, self.active)
        try:
            if prompt == "block":
                self.entered.set()
                assert self.release.wait(5), "Test failed to release blocking adapter"
            return super().infer(prompt, **kwargs)
        finally:
            self.active -= 1


@asynccontextmanager
async def worker(url, adapter):
    remote = RemoteWorkerClient(url.replace("http://", "ws://") + "/workers/connect", adapter,
        "lifecycle-fixture", worker_id="lifecycle-worker", max_reconnect_delay_sec=0.01)
    task = asyncio.create_task(remote.run())
    try:
        await until(lambda: remote.session_id is not None)
        yield remote, task
    finally:
        if hasattr(adapter, "release"):
            adapter.release.set()
        remote.stop()
        await asyncio.wait_for(task, 5)


def payload(prompt="block"):
    return {"model": "mock", "messages": [{"role": "user", "content": prompt}]}


@pytest.fixture(autouse=True)
def cpu_metadata(monkeypatch):
    monkeypatch.setattr(worker_module, "get_gpu_info", lambda: {"name": "CPU-test", "cuda_available": False})


def test_timeout_ack_does_not_free_gpu_slot_and_late_terminal_recovers():
    async def run():
        adapter = BlockingAdapter()
        async with gateway(timeout=0.12, grace=1) as (app, url), worker(url, adapter) as (remote, _), httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=3
        ) as client:
            first = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            await until(adapter.entered.is_set)
            assert (await first).status_code == 504
            assert adapter.active == 1
            assert remote._execution_lock.locked()
            if app is not None:
                await until(lambda: any(state.cancel_acknowledged for state in app.state.dispatcher._jobs.values()))
                assert app.state.dispatcher.pending_count == 1
            assert (await client.post("/v1/chat/completions", json=payload("next"))).status_code == 504
            assert adapter.calls == 1
            adapter.release.set()
            await until(lambda: not remote._active_tasks)
            if app is not None:
                await until(lambda: app.state.dispatcher.pending_count == 0)
            assert (await client.post("/v1/chat/completions", json=payload("recovered"))).status_code == 200
            assert adapter.maximum_active == 1
    asyncio.run(run())


def test_http_disconnect_propagates_cancel_while_thread_retains_capacity():
    async def run():
        adapter = BlockingAdapter()
        async with gateway() as (_, url), worker(url, adapter) as (remote, _), httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=3
        ) as client:
            request = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            await until(adapter.entered.is_set)
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            await until(lambda: any(control.should_stop for control in remote._controls.values()))
            assert next(iter(remote._controls.values())).reason == "client_disconnected"
            assert remote._execution_lock.locked()
            assert adapter.active == 1
            adapter.release.set()
            await until(lambda: not remote._active_tasks)
    asyncio.run(run())


def test_reconnect_waits_for_previous_session_compute_to_drain():
    async def run():
        adapter = BlockingAdapter()
        # Timeout + short grace forces an unknown-outcome session close.
        async with gateway(timeout=0.12, grace=0.04) as (_, url), worker(url, adapter) as (remote, _), httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=3
        ) as client:
            old_session = remote.session_id
            request = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            await until(adapter.entered.is_set)
            assert (await request).status_code == 504
            await until(lambda: any(control.reason == "connection_lost" for control in remote._controls.values()))
            assert remote.session_id == old_session
            assert adapter.active == 1
            assert (await client.get("/health")).json()["active_workers"] == 0
            adapter.release.set()
            await until(lambda: remote.session_id is not None and remote.session_id != old_session)
            assert (await client.post("/v1/chat/completions", json=payload("after reconnect"))).status_code == 200
            assert adapter.maximum_active == 1
    asyncio.run(run())


def test_stop_waits_for_actual_thread_exit():
    async def run():
        adapter = BlockingAdapter()
        async with gateway() as (_, url), worker(url, adapter) as (remote, task), httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=3
        ) as client:
            request = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
            await until(adapter.entered.is_set)
            remote.stop()
            await until(lambda: any(control.reason == "worker_shutdown" for control in remote._controls.values()))
            assert not task.done()
            assert remote._execution_lock.locked()
            adapter.release.set()
            await asyncio.wait_for(task, 3)
            await request
            assert not remote._pool.jobs
    asyncio.run(run())


def test_image_above_one_mib_crosses_real_gateway_and_worker_websocket():
    async def run():
        adapter = MockAdapter()
        adapter.load({"simulate_latency_ms": 0})
        buffer = io.BytesIO()
        Image.frombytes("RGB", (768, 768), os.urandom(768 * 768 * 3)).save(buffer, "PNG")
        assert len(buffer.getvalue()) > 1024 * 1024
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        async with gateway(timeout=3) as (_, url), worker(url, adapter), httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=5
        ) as client:
            response = await client.post("/v1/chat/completions", json={"model": "mock", "messages": [{"role": "user", "content": [
                {"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": uri}}
            ]}]})
            assert response.status_code == 200, response.text
            assert "768x768" in response.json()["choices"][0]["message"]["content"]
    asyncio.run(run())


def test_registration_size_and_handshake_deadline():
    async def run():
        async with gateway(registration_timeout=0.05) as (_, url):
            target = url.replace("http://", "ws://") + "/workers/connect"
            async with websockets.connect(target) as ws:
                with pytest.raises(websockets.exceptions.ConnectionClosed) as error:
                    await asyncio.wait_for(ws.recv(), 1)
                assert error.value.rcvd.code == 1008
            async with websockets.connect(target) as ws:
                await ws.send("x" * 17000)
                with pytest.raises(websockets.exceptions.ConnectionClosed) as error:
                    await asyncio.wait_for(ws.recv(), 1)
                assert error.value.rcvd.code == 1009
    asyncio.run(run())


def test_direct_http_timeout_retains_bounded_pool_until_thread_exit(monkeypatch):
    monkeypatch.setenv("VLM_JOB_TIMEOUT_SEC", "0.12")
    monkeypatch.setenv("VLM_WORKER_MAX_PENDING", "1")
    async def run():
        adapter = BlockingAdapter()
        manager = ModelManager()
        manager.active_adapter = adapter
        app = create_app(manager)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://worker") as client:
            try:
                first = asyncio.create_task(client.post("/v1/chat/completions", json=payload()))
                await until(adapter.entered.is_set)
                assert (await first).status_code == 504
                assert manager.lock.locked()
                assert (await client.post("/v1/chat/completions", json=payload("next"))).status_code == 503
            finally:
                adapter.release.set()
                await until(lambda: not app.state.execution_pool.jobs)
            assert (await client.post("/v1/chat/completions", json=payload("recovered"))).status_code == 200
        await app.state.execution_pool.close()
        assert adapter.maximum_active == 1
    asyncio.run(run())
