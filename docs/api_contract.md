# VLM Serving Platform — API Contract (Phase 1)

**Version:** 1.0  
**Status:** Implemented & Verified  
**Compatibility:** OpenAI Multimodal Chat Completions API (`/v1/chat/completions`)

---

## 1. Overview & Headers

The VLM Worker API provides a low-latency, strictly validated HTTP serving interface for Vision-Language Models (e.g. Qwen3-VL-2B).

### Standard Headers
* `Content-Type`: `application/json`
* `X-Request-ID` *(optional in request, guaranteed in response)*: Tracing ID (`req_<uuid>`).
* `X-Process-Time-Ms` *(response)*: Total wall-clock time spent processing request in milliseconds.
* `Authorization` *(optional)*: `Bearer <token>` (if API token authentication is configured).

---

## 2. Endpoints

### 2.1. Health Check
* **Method:** `GET`
* **Path:** `/health`
* **Description:** Returns worker status, active model state, uptime, and GPU allocation statistics.

#### Response `200 OK`
```json
{
  "status": "healthy",
  "worker_id": "worker_01a",
  "uptime_seconds": 128.45,
  "active_model": "Qwen/Qwen3-VL-2B-Instruct",
  "active_model_status": "READY",
  "cuda_available": true,
  "gpu": {
    "device_name": "Tesla T4",
    "vram_allocated_bytes": 7365998592,
    "vram_reserved_bytes": 8128561152
  },
  "timestamp": "2026-10-26T15:40:00Z"
}
```

---

### 2.2. List Models
* **Method:** `GET`
* **Path:** `/v1/models`
* **Description:** Lists all loaded and available models conforming to OpenAI `/v1/models`.

#### Response `200 OK`
```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen/Qwen3-VL-2B-Instruct",
      "object": "model",
      "created": 1728800000,
      "owned_by": "vlm-platform",
      "status": "READY",
      "capabilities": {
        "image_chat": true,
        "ocr_markdown": true,
        "structured_json": true,
        "max_image_edge": 1280,
        "supports_concurrency": false
      },
      "revision": "89644892e4d85e24eaac8bacfd4f463576704203",
      "device": "cuda:0"
    }
  ]
}
```

---

### 2.3. Multimodal Chat Completion
* **Method:** `POST`
* **Path:** `/v1/chat/completions`
* **Description:** Standard OpenAI-compatible multimodal endpoint accepting text and image inputs.

#### Request Body
```json
{
  "model": "qwen3-vl-2b",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "Mô tả hai vật nổi bật nhất trong ảnh."},
        {
          "type": "image_url",
          "image_url": {
            "url": "data:image/jpeg;base64,/9j/4AAQSkZJRg...",
            "detail": "auto"
          }
        }
      ]
    }
  ],
  "max_tokens": 128,
  "temperature": 0.0
}
```

#### Image Input Rules:
1. **Data URI:** `data:image/jpeg;base64,...`, `data:image/png;base64,...`, `data:image/webp;base64,...`
2. **Raw Base64:** Valid base64 encoded byte string.
3. **HTTP/HTTPS URL:** Validated against SSRF (private/loopback/metadata IPs blocked).
4. **Limits:** Maximum 20 MiB bytes, maximum 20,000,000 pixels.
5. **Preprocessing:** Longest edge resized to at most 1280 pixels using Lanczos resampling (Phase 0 policy).

#### Response `200 OK`
```json
{
  "id": "chatcmpl-7c19ba820f12",
  "object": "chat.completion",
  "created": 1728800000,
  "model": "Qwen/Qwen3-VL-2B-Instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Ảnh hiển thị một toa cáp treo màu đỏ và dãy núi phía sau."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 312,
    "completion_tokens": 24,
    "total_tokens": 336
  },
  "timing": {
    "preprocessing_ms": 12.35,
    "inference_ms": 345.82,
    "total_ms": 361.20
  }
}
```

---

### 2.4. Structured Extraction
* **Method:** `POST`
* **Path:** `/v1/extract`
* **Description:** Specialized endpoint for extracting structured fields (e.g. Vietnamese invoices).

#### Request Body
```json
{
  "model": "qwen3-vl-2b",
  "image_url": "data:image/png;base64,...",
  "schema_name": "invoice",
  "fields": ["seller_name", "invoice_date", "total_amount", "currency"]
}
```

#### Response `200 OK`
```json
{
  "request_id": "req_f8120b12",
  "model": "qwen3-vl-2b",
  "status": "completed",
  "data": {
    "seller_name": "Công ty TNHH Cà Phê Việt",
    "invoice_number": "HD-2026-9921",
    "invoice_date": "2026-10-13",
    "total_amount": 150000.0,
    "currency": "VND"
  },
  "usage": {
    "prompt_tokens": 340,
    "completion_tokens": 45,
    "total_tokens": 385
  },
  "timing": {
    "preprocessing_ms": 10.2,
    "inference_ms": 412.0,
    "total_ms": 425.5
  }
}
```

---

## 3. Error Handling

Gateway authentication and payload validation errors, and worker inference/validation/model errors, return the `ErrorResponse` schema:

```json
{
  "error": {
    "message": "Image size 25165824 bytes exceeds limit of 20971520 bytes (20 MiB)",
    "type": "invalid_request_error",
    "param": "image_url",
    "code": "bad_input"
  },
  "request_id": "req_88a912bd"
}
```

### HTTP Status Codes
| Code | Error Type | Cause |
|---|---|---|
| `401 Unauthorized` | `AuthenticationError` | Missing, malformed or incorrect Gateway Bearer API key. Includes `WWW-Authenticate: Bearer`. |
| `400 Bad Request` | `invalid_request_error` | Corrupted image, unsupported format, SSRF violation, oversize payload. |
| `404 Not Found` | `not_found_error` | Model ID not found. |
| `422 Unprocessable` | `validation_error` | Pydantic payload schema violation. |
| `503 Service Unavailable` | `runtime_error` | Model not loaded or worker initializing. |
| `500 Internal Error` | `internal_failure` | Unexpected model crash or GPU driver fault. |

### Model routing and worker identity (P0-A, 2026-12-04)

Model selection accepts exact identifiers and the explicit aliases in
`packages/contracts/models.py`, ignoring case and surrounding whitespace.
For example, `qwen3-vl-2b` matches `Qwen/Qwen3-VL-2B-Instruct`.
Substring matching is disabled: `qwen`, `2b`, an empty ID, or an unregistered
`-AWQ` suffix cannot select that model. Existing `any` / `default` selectors remain supported.
Custom model identifiers require an exact normalized match or a configured alias.

Gateway returns `404` with `error.code=model_not_found` when workers are connected
but none serves the requested ID. An empty worker pool or unavailable capacity
returns `503` with `error.code=no_workers_available`.
After scheduling, the dispatch payload contains the selected worker's model ID.
The shared executor checks the model again before image decoding or inference,
covering both direct HTTP and outbound WebSocket workers.

A result can resolve a pending job only when its sending socket session owns the
job and its `request_id` exactly matches the dispatch, including rejection of an
empty `request_id`. Heartbeats must name that socket's session and the registered
`worker_id`. Reconnecting with the same `worker_id` creates a different session
and grants no authority over jobs assigned to another session.

---

## 4. Serving Lifecycle and Limits

### P0-B serving lifecycle and resource limits (2026-12-04)

One monotonic deadline starts when the serving ingress begins reading the request
body. It covers upload, parsing, admission, worker acquisition, WebSocket send and
inference. Gateway dispatch includes optional `deadline_unix_ms` and `session_id`;
the worker uses the smaller of its relative budget and the remaining absolute
deadline. Keep server clocks synchronized. These internal fields do not change
the public request or unary success response schemas.

Gateway retains assigned capacity after HTTP timeout/disconnect. A version-2
worker's `job_cancel_ack` acknowledges receipt, not compute termination. Only a
matching terminal `job_result` or removal of that session releases its reservation.
If no terminal outcome arrives within `VLM_CANCEL_GRACE_SEC` (default 5 seconds),
Gateway closes and quarantines the session with an unknown execution outcome.
No job is automatically replayed. A reconnecting worker drains the prior session's
actual execution before registering its next session.

Updated workers register `protocol_version=2`. Missing version means legacy v1;
ordinary v1 unary requests remain supported. After a v1 timeout/cancellation,
Gateway disconnects all v1 sessions with that worker ID and fences v1 reconnects:
their previous implementation may acknowledge cancellation before its thread stops.
Upgrade/restart that worker with version 2. Fences and jobs are in memory and do
not survive a Gateway restart; do not restart Gateway to clear an unknown execution
while an old worker process may still be running.

| Budget | Default | Configuration |
|---|---|---|
| HTTP request body | 32 MiB, checked while reading before JSON parsing | `VLM_MAX_BODY_BYTES`, may lower the hard limit |
| WS message | 32 MiB, one buffered message per connection, compression disabled in CLI | Fixed shared hard limit; external Uvicorn launches must set equivalent WS flags |
| Worker registration | 16 KiB, 5 seconds | `VLM_REGISTRATION_TIMEOUT_SEC` controls time |
| Retained Gateway requests | 100 slots; 128 MiB logical encoded-payload budget including 1 KiB/job overhead | `VLM_QUEUE_MAX_SIZE`, `VLM_QUEUE_MAX_BYTES`; this is not an RSS cap |
| Direct HTTP worker executions | 8 admitted jobs including the running job; one inference lock | `VLM_WORKER_MAX_PENDING` |
| Outbound worker executions | One admitted job; duplicate IDs retained for the last 128 dispatches of the session | Single-thread backend transport; no unbounded waiting task queue |
| Image count | 4 per request | `VLM_MAX_IMAGES` |
| Decoded image bytes | 20 MiB/image and 20 MiB/request | `VLM_MAX_TOTAL_IMAGE_BYTES` may lower the aggregate limit |
| Aggregate image pixels | 40,000,000/request; existing 20,000,000/image limit remains | `VLM_MAX_TOTAL_IMAGE_PIXELS` |

Serving rejects file paths; local callers retain `decode_image(..., allow_local_files=True)`
by default. The SDK reads local images and sends a data URI. URL downloads stream
under the remaining byte budget, reject oversized Content-Length and unexpected
HTTP content compression, and close the response on rejection. Base64 length is
checked before decoding. Existing URL safety validation remains; this change does
not add DNS pinning or claim to eliminate DNS-rebinding TOCTOU.

Additional HTTP outcomes: body upload deadline `408`; body/image/WS-dispatch budget
`413`; Gateway admission count/bytes exhausted `429`; disconnected client `499`
(normally observable only in server logs); execution deadline `504`. Direct worker
capacity exhaustion returns `503`. Third-party adapters that ignore cooperative
cancellation keep their execution lock until their real thread returns. Qwen checks
stopping criteria between generation steps; an in-progress kernel/prefill is not
forcibly interrupted. Graceful worker shutdown drains the thread and can wait
indefinitely for a hung backend; use a supervisor to terminate the old process
before starting a replacement on the same device.

If CUDA synchronization cannot confirm completion, Qwen marks the adapter ERROR.
The worker reports `execution_unknown`, Gateway retires that session with 503,
and the unhealthy worker waits for shutdown rather than reconnecting to accept
more jobs. This path is covered by scripted CUDA-contract tests, not GPU execution.

## 5. Python Client Usage

```python
from client import VLMClient

client = VLMClient(base_url="http://127.0.0.1:8000")

# 1. Health
print(client.get_health())

# 2. Chat with Image
resp = client.chat_image(
    image="path/to/invoice.jpg",
    prompt="Đọc tổng tiền trên hóa đơn.",
    model="qwen3-vl-2b"
)
print(resp.choices[0].message.content)

# 3. Structured Extraction
data = client.extract(
    image="path/to/invoice.jpg",
    schema_name="invoice"
)
print(data.data)
```


## Gateway response cache (P0-C)

Gateway-only: `GET /v1/cache/stats` and `POST /v1/cache/clear` use the same
Bearer authentication as inference. Public unary request/response schemas and SDK
return types remain compatible. Hits add `cached: true`; chat receives a new
`id`/`created`, extraction receives the current `request_id`, and `timing.total_ms`
is measured for the current Gateway lookup, with zero model preprocessing/inference.
Usage on a hit describes the stored generation, not a newly billed execution.

Keys preserve full validated message roles/order/boundaries, image detail/order,
max tokens, extraction prompt/schema/field order and canonical model aliases.
Eligible requests are unary deterministic chat (`temperature=0`, no `extra_params`)
or extraction, with text-only or inline `data:image/` images. Mutable HTTP(S) URLs,
local paths, custom options, streaming and unknown deployment identity bypass.
Only valid successful chat (`stop`/`length`) or extraction `status=completed`
responses are stored; failures, partial, filtered and cancelled output bypass.

Worker registration adds optional `cache_fingerprint` (64 lowercase hex digits).
Legacy registrations stay valid and bypass caching. Authenticated workers produce
this fingerprint from loaded deployment metadata, immutable model/processor
revisions, engine/dtype/quantization, preprocessing/prompt/schema sources and
runtime dependency versions. The shipped Mock adapter labels its identity CPU_MOCK.
Qwen advertises an identity only after a pinned 40-character model AND processor
revision is loaded; floating revisions and custom adapters bypass. Do not mutate
weights/config/source in a connected worker; restart/re-register for a new deployment.

Cache lookup requires one unambiguous canonical model/fingerprint across the
matching connected pool. Mixed deployments or unhealthy/quarantined sessions
bypass lookup; a successful miss may populate only its actual assigned worker's
identity. No workers means 503 even when an old entry exists. Wrong model remains
404 when the pool exists. The server-owned `VLM_CACHE_NAMESPACE` defines one
shared authorization domain for the Gateway's single client API key (or public
callers when auth is disabled). Client headers/body cannot select a tenant namespace.
This is not a multi-tenant authentication system; introducing multiple identities
requires a server-authenticated namespace resolver before sharing one cache.

Stats include `evictions`, `expirations`, `rejections`, `total_bytes`, `max_bytes`
and `max_entry_bytes`. `byte_accounting=utf8_keys_and_stored_json` counts retained
UTF-8 key and response JSON bytes, not process RSS. `saved_latency_ms` is an
estimate: the sum of observed original `timing.total_ms` for hits, with no invented
fallback. It is not measured end-to-end latency reduction. Expiry uses monotonic
time, runs before LRU and during Gateway maintenance/stats; reads/writes own copies.
Zero count/bytes/TTL disables storage safely. Clear also invalidates writes from
jobs admitted before the clear. Concurrent misses remain independent jobs;
`single_flight=false`, so one request's cancellation never cancels another's work.
