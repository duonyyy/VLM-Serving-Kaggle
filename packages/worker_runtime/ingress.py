"""Bound HTTP before JSON buffering and monitor disconnected unary clients."""
from __future__ import annotations

import asyncio
import time

from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse

from packages.contracts.errors import ErrorDetail, ErrorResponse
from packages.telemetry.context import get_request_id, set_request_id


class IngressLimitsMiddleware:
    def __init__(self, app, max_body_bytes: int, timeout_sec: float):
        self.app = app
        self.max_body_bytes = max_body_bytes
        self.timeout_sec = timeout_sec

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            return await self.app(scope, receive, send)
        request_id = get_request_id() or set_request_id(dict(scope.get("headers", [])).get(b"x-request-id", b"").decode("latin1"))
        deadline = time.monotonic() + self.timeout_sec
        scope.setdefault("state", {})["deadline_monotonic"] = deadline

        async def reject(status, code, message):
            response = JSONResponse(status_code=status, content=ErrorResponse(
                error=ErrorDetail(message=message, type="invalid_request_error", code=code), request_id=request_id
            ).model_dump(), headers={"x-request-id": request_id})
            await response(scope, receive, send)

        headers = dict(scope.get("headers", []))
        if b"content-length" in headers:
            try:
                length = int(headers[b"content-length"])
                if length < 0:
                    raise ValueError
            except ValueError:
                return await reject(400, "invalid_content_length", "Invalid Content-Length")
            if length > self.max_body_bytes:
                return await reject(413, "payload_too_large", "HTTP body exceeds byte limit")
        body = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return await reject(408, "deadline_exceeded", "Request body deadline exceeded")
            try:
                message = await asyncio.wait_for(receive(), remaining)
            except asyncio.TimeoutError:
                return await reject(408, "deadline_exceeded", "Request body deadline exceeded")
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_body_bytes:
                return await reject(413, "payload_too_large", "HTTP body exceeds byte limit")
            body.extend(chunk)
            if not message.get("more_body", False):
                break
        data = bytes(body)
        scope["state"]["body_bytes"] = len(data)
        del body
        replayed = False
        disconnected = asyncio.Event()
        scope["state"]["client_disconnected"] = disconnected

        async def monitor_disconnect():
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    disconnected.set()
                    return

        async def bounded_receive():
            nonlocal replayed
            if replayed:
                await disconnected.wait()
                return {"type": "http.disconnect"}
            replayed = True
            return {"type": "http.request", "body": data, "more_body": False}

        monitor = asyncio.create_task(monitor_disconnect())
        try:
            await self.app(scope, bounded_receive, send)
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)


async def await_connected(request, awaitable):
    task = asyncio.ensure_future(awaitable)
    stopping = asyncio.Event()

    async def watch_disconnect():
        disconnected = getattr(request.state, "client_disconnected", None)
        if disconnected is not None:
            await disconnected.wait()
            return
        while not stopping.is_set():
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.05)

    watcher = asyncio.create_task(watch_disconnect())
    try:
        done, _ = await asyncio.wait([task, watcher], return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            return await task
        raise ClientDisconnect()
    finally:
        stopping.set()
        watcher.cancel()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)
