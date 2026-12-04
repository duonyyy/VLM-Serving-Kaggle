"""FastAPI Gateway Application (Control Plane) for Remote VLM Workers."""

from __future__ import annotations

import json
import time
import uuid
import asyncio
from contextlib import asynccontextmanager
from secrets import compare_digest
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from packages.contracts.chat import ChatCompletionRequest, ChatCompletionResponse
from packages.contracts.errors import ErrorDetail, ErrorResponse, ModelNotFoundError
from packages.contracts.extraction import ExtractionRequest, ExtractionResponse
from packages.contracts.models import ModelListResponse
from packages.contracts.limits import ServingLimits, PayloadTooLargeError, validate_image_sources, MAX_MESSAGE_BYTES, MAX_REGISTER_BYTES
from packages.worker_runtime.ingress import IngressLimitsMiddleware, await_connected
from packages.contracts.protocol import (
    GatewayHeartbeatAck,
    GatewayRegisterAck,
    WorkerHeartbeat,
    WorkerJobResult,
    WorkerJobCancelAck,
    WorkerRegister,
)
from packages.caching.cache import InferenceCache
from packages.telemetry.context import get_request_id, set_request_id
from packages.telemetry.logging import get_logger
from packages.telemetry.metrics import global_metrics


from .config import GatewayConfig
from .dispatcher import (
    JobDispatcher,
    JobTimeoutError,
    NoWorkerAvailableError,
    QueueFullError,
    RemoteWorkerExecutionError,
)
from .registry import WorkerRegistry
from .scheduler import SchedulingStrategy, WorkerScheduler

logger = get_logger("gateway_app")


def create_gateway_app(config: GatewayConfig | None = None) -> FastAPI:
    """Factory creating and configuring the Gateway FastAPI application."""
    cfg = config if config is not None else GatewayConfig()

    registry = WorkerRegistry(
        auth_token=cfg.worker_auth_token,
        heartbeat_ttl_sec=cfg.heartbeat_timeout_sec,
    )
    cache = (
        InferenceCache(max_entries=cfg.cache_max_entries, default_ttl_sec=cfg.cache_ttl_sec,
                       max_bytes=cfg.cache_max_bytes, max_entry_bytes=cfg.cache_max_entry_bytes)
        if cfg.enable_cache
        else None
    )
    scheduler = WorkerScheduler(strategy=SchedulingStrategy(cfg.scheduling_strategy))
    dispatcher = JobDispatcher(
        registry=registry,
        max_queue_size=cfg.queue_max_size,
        default_timeout_sec=cfg.job_timeout_sec,
        cache=cache,
        scheduler=scheduler,
        cancel_grace_sec=cfg.cancel_grace_sec,
        max_queue_bytes=cfg.queue_max_bytes,
        cache_namespace=cfg.cache_namespace,
    )
    limits = ServingLimits.from_env()

    @asynccontextmanager
    async def lifespan(app):
        maintenance = asyncio.create_task(dispatcher.maintain())
        try:
            yield
        finally:
            maintenance.cancel()
            await asyncio.gather(maintenance, return_exceptions=True)
            await dispatcher.close()

    app = FastAPI(

        title="VLM Serving Gateway",
        description="Control plane dispatching inference jobs across outbound-connected remote workers.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Attach instances to app state for testing and inspection
    app.state.config = cfg
    app.state.registry = registry
    app.state.dispatcher = dispatcher

    @app.middleware("http")
    async def request_id_and_timing_middleware(request: Request, call_next: Any) -> Response:
        req_id = set_request_id(request.headers.get("x-request-id") or f"gw_{uuid.uuid4().hex[:12]}")
        start_time = time.time()

        response = await call_next(request)
        duration_sec = time.time() - start_time
        duration_ms = duration_sec * 1000.0
        response.headers["x-request-id"] = req_id
        response.headers["x-gateway-latency-ms"] = f"{duration_ms:.2f}"

        # Record metrics
        model_label = getattr(request.state, "model", "default")
        global_metrics.record_request(
            endpoint=request.url.path,
            model=model_label,
            status_code=response.status_code,
            duration_sec=duration_sec,
        )
        global_metrics.set_active_workers(registry.active_worker_count)
        global_metrics.set_pending_jobs(dispatcher.pending_count)

        return response

    @app.exception_handler(PayloadTooLargeError)
    async def payload_limit_handler(request: Request, exc: PayloadTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content=ErrorResponse(
            error=ErrorDetail(message=str(exc), type="invalid_request_error", code="payload_too_large"),
            request_id=get_request_id()).model_dump())

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error=ErrorDetail(
                    message=str(exc.detail),
                    type="AuthenticationError" if exc.status_code == 401 else "invalid_request_error",
                    code="invalid_api_key" if exc.status_code == 401 else "http_error",
                ),
                request_id=get_request_id(),
            ).model_dump(),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        message = "; ".join(
            f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}" for err in exc.errors()
        )
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error=ErrorDetail(message=message, type="validation_error", code="invalid_payload"),
                request_id=get_request_id(),
            ).model_dump(),
        )

    async def verify_client_api_key(authorization: str | None = Header(None)) -> None:
        """Validate optional Bearer token from external client callers."""
        if not cfg.client_api_key:
            return
        parts = authorization.split() if authorization else []
        if len(parts) != 2 or parts[0].lower() != "bearer" or not compare_digest(
            parts[1].encode(), cfg.client_api_key.encode()
        ):
            raise HTTPException(
                status_code=401,
                detail="Missing or invalid Bearer API key",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        """Expose Prometheus format platform telemetry."""
        global_metrics.set_active_workers(registry.active_worker_count)
        global_metrics.set_pending_jobs(dispatcher.pending_count)
        content = global_metrics.render_prometheus_text()
        return Response(content=content, media_type="text/plain; version=0.0.4")

    @app.get("/health")
    async def health() -> dict[str, Any]:
        """Gateway health check and worker cluster status."""
        active_workers = registry.active_worker_count
        return {
            "status": "healthy" if active_workers > 0 else "degraded",
            "active_workers": active_workers,
            "pending_jobs": dispatcher.pending_count,
            "timestamp": time.time(),
        }

    @app.get("/health/live")
    async def liveness() -> dict[str, Any]:
        """Liveness probe confirming Gateway process responsiveness."""
        return {"status": "alive", "timestamp": time.time()}

    @app.get("/health/ready")
    async def readiness() -> Response:
        """Readiness probe returning 503 until at least one worker is connected."""
        active_workers = registry.active_worker_count
        if active_workers == 0:
            return JSONResponse(
                status_code=503,
                content={"status": "not_ready", "active_workers": 0, "timestamp": time.time()},
            )
        return JSONResponse(
            status_code=200,
            content={"status": "ready", "active_workers": active_workers, "timestamp": time.time()},
        )

    @app.get("/v1/models", dependencies=[Depends(verify_client_api_key)])
    async def list_models() -> ModelListResponse:
        """List active models served by currently connected remote workers."""
        models = registry.list_models()
        return ModelListResponse(data=models)

    @app.get("/v1/cache/stats", dependencies=[Depends(verify_client_api_key)])
    async def cache_stats() -> dict[str, Any]:
        """Return cache hit/miss statistics and memory footprint."""
        if dispatcher.cache is None:
            return {"enabled": False}
        stats = dispatcher.cache.stats
        return {"enabled": True, **stats.model_dump(), "hit_rate": stats.hit_rate,
                "byte_accounting": "utf8_keys_and_stored_json", "single_flight": False,
                "saved_latency_kind": "sum_source_total_ms_on_hits_estimate"}


    @app.post("/v1/cache/clear", dependencies=[Depends(verify_client_api_key)])
    async def clear_cache() -> dict[str, str]:
        """Manually flush the inference response cache."""
        if dispatcher.cache is not None:
            dispatcher.cache.clear()
            return {"status": "cleared"}
        return {"status": "cache_disabled"}



    async def _dispatch_with_error_handling(
        request: Request,
        endpoint: str,
        payload: dict[str, Any],
        model_id: str | None,
    ) -> JSONResponse:
        request_id = get_request_id() or f"req_{uuid.uuid4().hex[:12]}"
        request.state.model = model_id or "default"
        try:
            result = await await_connected(request, dispatcher.dispatch_job(
                endpoint=endpoint,
                payload=payload,
                request_id=request_id,
                model_id=model_id,
                timeout_sec=cfg.job_timeout_sec,
                deadline_monotonic=getattr(request.state, "deadline_monotonic", None),
                payload_size_bytes=getattr(request.state, "body_bytes", None),
            ))
            return JSONResponse(status_code=200, content=result)
        except ClientDisconnect:
            return JSONResponse(status_code=499, content=ErrorResponse(
                error=ErrorDetail(message="Client disconnected", type="invalid_request_error", code="client_disconnected"),
                request_id=request_id).model_dump())
        except ModelNotFoundError as exc:
            return JSONResponse(
                status_code=404,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(exc), type="not_found_error", code="model_not_found", param="model"),
                    request_id=request_id,
                ).model_dump(),
            )
        except NoWorkerAvailableError as exc:
            return JSONResponse(
                status_code=503,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(exc), type="ServiceUnavailableError", code="no_workers_available"),
                    request_id=request_id,
                ).model_dump(),
            )
        except QueueFullError as exc:
            return JSONResponse(
                status_code=429,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(exc), type="RateLimitError", code="gateway_queue_full"),
                    request_id=request_id,
                ).model_dump(),
            )
        except JobTimeoutError as exc:
            return JSONResponse(
                status_code=504,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(exc), type="TimeoutError", code="worker_timeout"),
                    request_id=request_id,
                ).model_dump(),
            )
        except RemoteWorkerExecutionError as exc:
            return JSONResponse(
                status_code=500,
                content=ErrorResponse(
                    error=ErrorDetail(message=str(exc), type="InternalServerError", code="remote_worker_error"),
                    request_id=request_id,
                ).model_dump(),
            )

    @app.post("/v1/chat/completions", dependencies=[Depends(verify_client_api_key)])
    async def chat_completions(request: Request, req: ChatCompletionRequest) -> Any:
        """OpenAI-compatible chat completions endpoint routed to a remote worker."""
        validate_image_sources(req.get_image_urls(), limits)
        return await _dispatch_with_error_handling(
            request=request,
            endpoint="/v1/chat/completions",
            payload=req.model_dump(exclude_none=True),
            model_id=req.model,
        )

    @app.post("/v1/extract", dependencies=[Depends(verify_client_api_key)])
    async def extract(request: Request, req: ExtractionRequest) -> Any:
        """Document information extraction endpoint routed to a remote worker."""
        validate_image_sources([req.image_url], limits)
        return await _dispatch_with_error_handling(
            request=request,
            endpoint="/v1/extract",
            payload=req.model_dump(exclude_none=True),
            model_id=req.model,
        )


    @app.websocket("/workers/connect")
    async def worker_websocket_endpoint(websocket: WebSocket) -> None:
        """WebSocket endpoint receiving outbound connections from remote workers."""
        await websocket.accept()
        session_id: str | None = None

        try:
            # Step 1: Handshake
            init_text = await asyncio.wait_for(websocket.receive_text(), cfg.registration_timeout_sec)
            if len(init_text.encode("utf-8")) > MAX_REGISTER_BYTES:
                await websocket.close(code=1009)
                return
            data = json.loads(init_text)
            if data.get("type") != "register":
                await websocket.send_text(
                    GatewayRegisterAck(
                        status="rejected", reason="First message must be type 'register'"
                    ).model_dump_json()
                )
                await websocket.close(code=4000)
                return

            reg_msg = WorkerRegister.model_validate(data)
            success, sid, reason = registry.register(reg_msg, websocket=websocket)

            if not success:
                await websocket.send_text(
                    GatewayRegisterAck(status="rejected", reason=reason).model_dump_json()
                )
                await websocket.close(code=4001)
                return

            session_id = sid
            await websocket.send_text(
                GatewayRegisterAck(
                    status="registered",
                    session_id=session_id,
                    heartbeat_interval_sec=5.0,
                ).model_dump_json()
            )

            # Step 2: Message loop
            while True:
                msg_text = await websocket.receive_text()
                if session_id not in registry.sessions:
                    await websocket.close(code=1008)
                    return
                if len(msg_text.encode("utf-8")) > MAX_MESSAGE_BYTES:
                    await websocket.close(code=1009)
                    return
                msg_data = json.loads(msg_text)
                msg_type = msg_data.get("type")

                if msg_type == "heartbeat":
                    hb = WorkerHeartbeat.model_validate(msg_data)
                    if hb.session_id != session_id:
                        logger.warning(
                            f"Rejecting heartbeat with mismatched session_id '{hb.session_id}' on socket '{session_id}'"
                        )
                    elif registry.record_heartbeat(hb):
                        await websocket.send_text(GatewayHeartbeatAck().model_dump_json())

                elif msg_type == "job_cancel_ack":
                    dispatcher.acknowledge_cancel(WorkerJobCancelAck.model_validate(msg_data), session_id)

                elif msg_type == "job_result":
                    res = WorkerJobResult.model_validate(msg_data)
                    resolved = dispatcher.resolve_job(res, sender_session_id=session_id)
                    if not resolved:
                        logger.warning(
                            f"Result for job '{res.job_id}' from session '{session_id}' was rejected or not pending"
                        )

                else:
                    logger.warning(f"Unrecognized message type '{msg_type}' from session '{session_id}'")

        except asyncio.TimeoutError:
            await websocket.close(code=1008, reason="Worker registration timed out")
        except WebSocketDisconnect:
            logger.info(f"Worker session '{session_id}' disconnected")
        except Exception as exc:
            logger.error(f"Protocol error in worker session '{session_id}': {type(exc).__name__}")
            try:
                await websocket.close(code=1008)
            except RuntimeError:
                pass
        finally:
            if session_id:
                registry.deregister(session_id)

    app.add_middleware(IngressLimitsMiddleware, max_body_bytes=limits.max_body_bytes, timeout_sec=cfg.job_timeout_sec)
    return app


app = create_gateway_app()
