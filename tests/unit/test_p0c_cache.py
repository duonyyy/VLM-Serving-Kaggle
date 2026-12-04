"""P0-C cache regressions: policy, ownership, byte bounds and dispatch lifecycle."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import time
from unittest.mock import patch

import pytest

from apps.gateway.config import GatewayConfig
from apps.gateway.dispatcher import JobDispatcher, JobTimeoutError, NoWorkerAvailableError
from apps.gateway.registry import WorkerRegistry
from packages.caching.cache import InferenceCache, CacheEntry
from packages.contracts.protocol import WorkerRegister, WorkerJobResult

CHAT = "/v1/chat/completions"
EXTRACT = "/v1/extract"
PAYLOAD = {"model": "mock", "messages": [{"role": "user", "content": "hello"}]}


def test_owned_copy_on_write_and_read():
    cache = InferenceCache()
    value = {"nested": [{"a": 1}]}
    cache.set("key", value)
    value["nested"][0]["a"] = 2
    read = cache.get("key")
    assert read["nested"][0]["a"] == 1
    read["nested"].clear()
    assert cache.get("key")["nested"] == [{"a": 1}]


@pytest.mark.parametrize("kwargs", [{"max_entries": 0}, {"max_bytes": 0}, {"max_entry_bytes": 0}, {"default_ttl_sec": 0}])
def test_zero_capacity_does_not_crash_or_store(kwargs):
    cache = InferenceCache(**kwargs)
    cache.set("key", {"x": 1})
    assert len(cache) == 0
    assert cache.stats.total_bytes == 0


def test_legacy_key_has_structural_boundaries_and_preserves_whitespace():
    key = InferenceCache.generate_key
    assert key("a", "bc", "d", "e") != key("ab", "c", "d", "e")
    assert key("a", "b", " c", "d") != key("a", "b", "c", "d")


def test_monotonic_expiry_sweeps_before_lru_and_stats():
    with patch("packages.caching.cache.time.monotonic", return_value=10):
        cache = InferenceCache(max_entries=2)
        cache.set("alive", {"x": 1}, ttl_seconds=20)
        cache.set("dead", {"x": 2}, ttl_seconds=1)
    with patch("packages.caching.cache.time.monotonic", return_value=11), patch("time.time", return_value=-10**12):
        cache.set("new", {"x": 3})
        assert cache.get("alive") is not None
        assert cache.get("dead") is None
        assert cache.stats.expirations == 1
        assert cache.stats.evictions == 1
        assert cache.stats.total_entries == 2
    assert CacheEntry("k", {}, 0).is_expired()


def test_byte_limit_replacement_and_oversize_accounting():
    size = CacheEntry("a", {"x": "é" * 20}).size_bytes
    cache = InferenceCache(max_bytes=size * 2, max_entry_bytes=size)
    for key in ("a", "b", "c"):
        cache.set(key, {"x": "é" * 20})
    assert len(cache) == 2
    assert cache.get("a") is None
    assert cache.stats.total_bytes == 2 * size
    cache.set("b", {"x": "small"})
    assert cache.stats.total_bytes == size + CacheEntry("b", {"x": "small"}).size_bytes
    assert not cache.set("b", {"x": "z" * 1000})
    assert cache.get("b") is None
    assert cache.stats.total_bytes == size
    snapshot = cache.stats
    snapshot.total_bytes = -1
    assert cache.stats.total_bytes == size
    cache.clear()
    assert cache.stats.total_bytes == len(cache) == 0


def test_threaded_mutations_remain_bounded():
    cache = InferenceCache(max_entries=5, max_bytes=1000)
    def use(index):
        for n in range(100):
            key = str((index + n) % 10)
            cache.set(key, {"x": [index, n]})
            cache.get(key)
            if n % 17 == 0:
                cache.clear()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(use, range(8)))
    stats = cache.stats
    assert 0 <= stats.total_entries <= 5
    assert 0 <= stats.total_bytes <= 1000
    assert stats.total_bytes == sum(entry.size_bytes for entry in cache._cache.values())


@pytest.mark.parametrize("latency", [None, "125", float("inf"), -1, 10**1000])
def test_latency_estimate_never_fabricates_fallback_or_breaks_valid_output(latency):
    cache = InferenceCache()
    assert cache.set("key", {"answer": "ok"}, source_latency_ms=latency)
    assert cache.get("key") == {"answer": "ok"}
    assert cache.stats.saved_latency_ms == 0


@pytest.mark.parametrize("kwargs", [{"cache_max_entries": -1}, {"cache_max_bytes": -1}, {"cache_max_entry_bytes": -1}, {"cache_ttl_sec": -1}, {"cache_ttl_sec": float("nan")}, {"cache_ttl_sec": float("inf")}, {"cache_namespace": ""}])
def test_config_rejects_invalid_cache_limits(kwargs):
    with pytest.raises(ValueError):
        GatewayConfig(**kwargs)


class Socket:
    def __init__(self):
        self.messages = asyncio.Queue()
    async def send_text(self, text):
        await self.messages.put(json.loads(text))
    async def close(self, **kwargs):
        pass


def setup(fingerprint="a" * 64):
    registry = WorkerRegistry("token")
    socket = Socket()
    _, sid, _ = registry.register(WorkerRegister(worker_id="worker", model_id="mock-vlm-2b", token="token",
        protocol_version=2, cache_fingerprint=fingerprint), socket)
    return registry, socket, sid, JobDispatcher(registry, cache=InferenceCache())


def test_canonical_request_policy_and_identity_dimensions():
    from packages.caching.policy import response_cache_key
    def key(payload=PAYLOAD, endpoint=CHAT, **kwargs):
        args = dict(model="mock-vlm-2b", deployment_fingerprint="a" * 64, namespace="server-tenant-a")
        args.update(kwargs)
        return response_cache_key(endpoint, payload, **args)
    original = key()
    assert original
    assert original == key({**PAYLOAD, "model": "mock-vlm", "temperature": 0, "max_tokens": 256, "stream": False, "extra_params": {}})
    assert original != key(namespace="server-tenant-b")
    assert original != key(deployment_fingerprint="b" * 64)
    for messages in ([{"role": "system", "content": "hello"}], [{"role": "user", "content": " hello"}],
                     [{"role": "user", "content": "he"}, {"role": "user", "content": "llo"}]):
        assert original != key({**PAYLOAD, "messages": messages})
    assert original != key({**PAYLOAD, "max_tokens": 128})
    assert key(deployment_fingerprint=None) is None
    for options in ({"stream": True}, {"temperature": 0.2}, {"extra_params": {"top_p": 1}}, {"unknown": True}):
        assert key({**PAYLOAD, **options}) is None
    for source in ("https://host/image.png", "http://host/image.png", "C:/image.png"):
        assert key({**PAYLOAD, "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": source}}]}]}) is None
        assert key({"model": "mock", "image_url": source}, endpoint=EXTRACT) is None
    parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA", "detail": "low"}},
             {"type": "text", "text": "a"}]
    image_payload = {**PAYLOAD, "messages": [{"role": "user", "content": parts}]}
    image_key = key(image_payload)
    assert image_key
    assert image_key != key({**image_payload, "messages": [{"role": "user", "content": list(reversed(parts))}]})
    changed = copy.deepcopy(image_payload)
    changed["messages"][0]["content"][0]["image_url"]["detail"] = "high"
    assert image_key != key(changed)
    extract = {"model": "mock", "image_url": "data:image/png;base64,AAA", "fields": ["a", "b"]}
    assert key(extract, endpoint=EXTRACT) != key({**extract, "fields": ["b", "a"]}, endpoint=EXTRACT)
    assert key(extract, endpoint=EXTRACT) != key({**extract, "schema_name": "general"}, endpoint=EXTRACT)
    assert key(extract, endpoint=EXTRACT) != key({**extract, "prompt": "custom"}, endpoint=EXTRACT)


def test_unknown_heterogeneous_and_unhealthy_pools_bypass():
    registry, _, sid, dispatcher = setup()
    assert dispatcher._extract_cache_key(CHAT, PAYLOAD, "mock")
    registry.sessions[sid].cache_fingerprint = None
    assert dispatcher._extract_cache_key(CHAT, PAYLOAD, "mock") is None
    registry.sessions[sid].cache_fingerprint = "a" * 64
    registry.register(WorkerRegister(worker_id="other", model_id="mock", token="token", cache_fingerprint="b" * 64), Socket())
    assert dispatcher._extract_cache_key(CHAT, PAYLOAD, "mock") is None
    registry.sessions.clear()
    assert dispatcher._extract_cache_key(CHAT, PAYLOAD, "mock") is None


def response(endpoint=CHAT, status="completed"):
    if endpoint == EXTRACT:
        return {"request_id": "old", "model": "mock-vlm-2b", "status": status, "data": {"a": 1},
                "timing": {"total_ms": 123}}
    return {"id": "old", "created": 1, "model": "mock-vlm-2b", "choices": [{"message": {"content": "answer"},
        "finish_reason": status if status != "completed" else "stop"}], "usage": {}, "timing": {"total_ms": 123}}


def test_fresh_envelopes_semantic_only_and_clear_during_flight():
    async def run():
        registry, socket, sid, dispatcher = setup()
        for endpoint, payload in ((CHAT, PAYLOAD), (EXTRACT, {"model": "mock", "image_url": "data:image/png;base64,AAA"})):
            task = asyncio.create_task(dispatcher.dispatch_job(endpoint, payload, "first", "mock"))
            wire = await socket.messages.get()
            result = response(endpoint)
            dispatcher.resolve_job(WorkerJobResult(job_id=wire["job_id"], request_id="first", status="completed", result=result), sid)
            assert await task == result
            stored = next(reversed(dispatcher.cache._cache.values())).value
            assert not set(stored) & {"id", "created", "request_id", "timing", "cached"}
            hit = await dispatcher.dispatch_job(endpoint, payload, "second", "mock-vlm")
            assert hit["cached"] and socket.messages.empty()
            assert hit["timing"]["inference_ms"] == 0
            assert hit["timing"]["total_ms"] < 123
            if endpoint == CHAT:
                assert hit["id"] != "old" and hit["created"] > 1
            else:
                assert hit["request_id"] == "second"
        dispatcher.cache.clear()
        task = asyncio.create_task(dispatcher.dispatch_job(CHAT, PAYLOAD, "inflight", "mock"))
        wire = await socket.messages.get()
        dispatcher.cache.clear()
        dispatcher.resolve_job(WorkerJobResult(job_id=wire["job_id"], request_id="inflight", status="completed", result=response()), sid)
        await task
        assert len(dispatcher.cache) == 0
        await dispatcher.close()
    asyncio.run(run())


@pytest.mark.parametrize("endpoint,status", [(EXTRACT, "partial"), (EXTRACT, "failed"), (CHAT, "error"), (CHAT, "content_filter")])
def test_incomplete_or_filtered_output_is_never_cached(endpoint, status):
    async def run():
        _, socket, sid, dispatcher = setup()
        payload = PAYLOAD if endpoint == CHAT else {"model": "mock", "image_url": "data:image/png;base64,AAA"}
        task = asyncio.create_task(dispatcher.dispatch_job(endpoint, payload, "req", "mock"))
        wire = await socket.messages.get()
        result = response(endpoint, status)
        dispatcher.resolve_job(WorkerJobResult(job_id=wire["job_id"], request_id="req", status="completed", result=result), sid)
        assert await task == result
        assert len(dispatcher.cache) == 0
        await dispatcher.close()
    asyncio.run(run())


def test_timeout_late_result_and_no_worker_do_not_replay_cache():
    async def run():
        registry, socket, sid, dispatcher = setup()
        task = asyncio.create_task(dispatcher.dispatch_job(CHAT, PAYLOAD, "req", "mock", timeout_sec=.02))
        wire = await socket.messages.get()
        with pytest.raises(JobTimeoutError):
            await task
        dispatcher.resolve_job(WorkerJobResult(job_id=wire["job_id"], request_id="req", status="completed", result=response()), sid)
        assert len(dispatcher.cache) == 0
        cache_key = dispatcher._extract_cache_key(CHAT, PAYLOAD, "mock")
        dispatcher.cache.set(cache_key, response())
        registry.deregister(sid)
        with pytest.raises(NoWorkerAvailableError):
            await dispatcher.dispatch_job(CHAT, PAYLOAD, "next", "mock")
        await dispatcher.close()
    asyncio.run(run())


def test_cancel_one_concurrent_request_keeps_other_job_owned_and_cacheable():
    async def run():
        registry, first_socket, first_sid, dispatcher = setup()
        other_socket = Socket()
        _, second_sid, _ = registry.register(WorkerRegister(worker_id="second", model_id="mock-vlm-2b", token="token",
            protocol_version=2, cache_fingerprint="a" * 64), other_socket)
        first = asyncio.create_task(dispatcher.dispatch_job(CHAT, PAYLOAD, "first", "mock"))
        wire1 = await first_socket.messages.get()
        second = asyncio.create_task(dispatcher.dispatch_job(CHAT, PAYLOAD, "second", "mock"))
        wire2 = await other_socket.messages.get()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert registry.sessions[first_sid].in_flight_jobs == registry.sessions[second_sid].in_flight_jobs == 1
        assert dispatcher.pending_count == 2
        cancelled_result = response()
        cancelled_result["choices"][0]["message"]["content"] = "cancelled-output"
        dispatcher.resolve_job(WorkerJobResult(job_id=wire1["job_id"], request_id="first", status="completed", result=cancelled_result), first_sid)
        assert len(dispatcher.cache) == 0
        dispatcher.resolve_job(WorkerJobResult(job_id=wire2["job_id"], request_id="second", status="completed", result=response()), second_sid)
        assert not (await second).get("cached")
        hit = await dispatcher.dispatch_job(CHAT, PAYLOAD, "third", "mock")
        assert hit["cached"] and hit["choices"][0]["message"]["content"] == "answer"
        assert dispatcher.pending_count == 0
        await dispatcher.close()
    asyncio.run(run())


@pytest.mark.parametrize("result", [{}, {"choices": []}, {**response(), "model": "other"},
    {**response(), "choices": []}])
def test_malformed_or_wrong_model_response_cannot_enter_semantic_cache(result):
    from packages.caching.policy import semantic_response
    assert semantic_response(CHAT, result, "mock") is None


def test_cache_hit_still_obeys_current_request_deadline():
    async def run():
        _, _, _, dispatcher = setup()
        key = dispatcher._extract_cache_key(CHAT, PAYLOAD, "mock")
        dispatcher.cache.set(key, response())
        original = dispatcher.cache.get
        def slow_get(key):
            result = original(key)
            time.sleep(.02)
            return result
        with patch.object(dispatcher.cache, "get", side_effect=slow_get):
            with pytest.raises(JobTimeoutError):
                await dispatcher.dispatch_job(CHAT, PAYLOAD, "req", "mock", timeout_sec=.01)
        assert dispatcher.pending_count == 0
        await dispatcher.close()
    asyncio.run(run())
