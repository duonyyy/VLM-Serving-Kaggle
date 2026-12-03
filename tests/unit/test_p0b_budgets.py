import asyncio
import base64
import io
from unittest.mock import Mock

import httpx
from PIL import Image
import pytest
from fastapi.testclient import TestClient

from packages.contracts.limits import PayloadTooLargeError
from packages.image_processing import decoder
from packages.model_adapters.mock_adapter import MockAdapter
from packages.worker_runtime.app import create_app
from packages.worker_runtime.ingress import IngressLimitsMiddleware
from packages.worker_runtime.manager import ModelManager


def image_uri(size=(20, 20)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "navy").save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_oversized_base64_is_rejected_before_decoding(monkeypatch):
    decode = Mock(side_effect=AssertionError("must not allocate decoded payload"))
    monkeypatch.setattr(decoder.base64, "b64decode", decode)
    with pytest.raises(PayloadTooLargeError):
        decoder.decode_image("data:image/png;base64," + "A" * 1000, max_bytes=100)
    decode.assert_not_called()


@pytest.mark.parametrize("declared", [False, True])
def test_remote_fetch_is_bounded_before_full_buffer(monkeypatch, declared):
    reads = []
    class Stream(httpx.SyncByteStream):
        def __iter__(self):
            for index in range(100):
                reads.append(index)
                yield b"x" * 65536
    transport = httpx.MockTransport(lambda request: httpx.Response(200,
        headers={"content-length": "6553600"} if declared else {}, stream=Stream()))
    client_class = httpx.Client
    monkeypatch.setattr(decoder, "is_safe_url", lambda *a, **k: (True, "fixture"))
    monkeypatch.setattr(decoder.httpx, "Client", lambda **kwargs: client_class(transport=transport, **kwargs))
    with pytest.raises(PayloadTooLargeError):
        decoder.decode_image("https://fixture.invalid/image", max_bytes=100)
    assert len(reads) == (0 if declared else 1)


@pytest.mark.parametrize("declared", [False, True])
def test_http_limit_precedes_app_and_stops_reading_more_chunks(declared):
    async def run():
        calls, reads, responses = [], [], []
        async def app(*args):
            calls.append(1)
        async def receive():
            reads.append(1)
            return {"type": "http.request", "body": b"x" * 80, "more_body": True}
        async def send(message):
            responses.append(message)
        scope = {"type": "http", "method": "POST", "headers": [(b"content-length", b"1000")] if declared else []}
        await IngressLimitsMiddleware(app, 100, 1)(scope, receive, send)
        assert not calls
        assert len(reads) == (0 if declared else 2)
        assert responses[0]["status"] == 413
    asyncio.run(run())


def test_stalled_body_has_its_own_deadline():
    async def run():
        responses = []
        async def app(*args):
            raise AssertionError("must not parse body")
        async def receive():
            await asyncio.Event().wait()
        async def send(message):
            responses.append(message)
        await IngressLimitsMiddleware(app, 100, 0.02)({"type": "http", "method": "POST", "headers": []}, receive, send)
        assert responses[0]["status"] == 408
    asyncio.run(run())


@pytest.mark.parametrize("budget", ["count", "bytes", "pixels"])
def test_aggregate_image_budget_blocks_inference(monkeypatch, budget):
    monkeypatch.setenv("VLM_MAX_IMAGES", "1" if budget == "count" else "4")
    monkeypatch.setenv("VLM_MAX_TOTAL_IMAGE_BYTES", "100" if budget == "bytes" else "20971520")
    monkeypatch.setenv("VLM_MAX_TOTAL_IMAGE_PIXELS", "500" if budget == "pixels" else "40000000")
    manager = ModelManager()
    adapter = MockAdapter()
    manager.set_adapter(adapter)
    adapter.infer = Mock(side_effect=AssertionError("must not infer"))
    parts = [{"type": "text", "text": "describe"}] + [
        {"type": "image_url", "image_url": {"url": image_uri()}} for _ in range(2)
    ]
    with TestClient(create_app(manager)) as client:
        response = client.post("/v1/chat/completions", json={"model": "mock", "messages": [{"role": "user", "content": parts}]})
    assert response.status_code == 413, response.text
    adapter.infer.assert_not_called()


def test_serving_rejects_local_path_but_trusted_decoder_preserves_it(tmp_path):
    path = tmp_path / "private.png"
    Image.new("RGB", (8, 8)).save(path)
    image, _ = decoder.decode_image(path)
    assert image.size == (8, 8)
    manager = ModelManager()
    adapter = MockAdapter()
    manager.set_adapter(adapter)
    adapter.infer = Mock(side_effect=AssertionError("must not infer"))
    with TestClient(create_app(manager)) as client:
        response = client.post("/v1/extract", json={"model": "mock", "image_url": str(path)})
    assert response.status_code == 400
    adapter.infer.assert_not_called()
