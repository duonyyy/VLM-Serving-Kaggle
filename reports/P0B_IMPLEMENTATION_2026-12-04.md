# P0-B: lifecycle, deadline, cancellation và transport budgets

Ngày **04/12/2026, Asia/Bangkok**. Base: `main`, HEAD `c328fe7`, worktree sạch trước
triển khai. Phạm vi bản công bố P0-B trên `main`: source, tests và bằng chứng
kiểm chứng; không bao gồm deployment production.

## Hành vi đã thay đổi

Lỗi gốc là hủy coroutine rồi trả lại slot trong khi `asyncio.to_thread` vẫn có thể
chạy. Bản sửa phân biệt HTTP waiter, ownership của job và thread inference. Client
có thể nhận 504 trước; capacity không được tái sử dụng trên session đó cho đến
terminal outcome hợp lệ. Queue count và logical byte reservation cũng được giữ
khi HTTP waiter đã rời đi.

| Owner / file | Triển khai |
|---|---|
| `apps/gateway/dispatcher.py` | Job state và assignment theo session/request; deadline monotonic bao gồm queue/send/result; absolute deadline gửi worker; cancel ACK không release; late terminal chỉ giải phóng reservation, không trả lại/cache như một request thành công mới. Send lỗi có thể mang outcome unknown, không tự retry. |
| `apps/gateway/registry.py`, `scheduler.py` | Capacity được enforce cả khi heartbeat nói idle; quarantine không bị heartbeat ghi đè; mất heartbeat gọi cleanup các waiter/job và đóng socket. Callback/mutation thuộc Gateway event loop. |
| `packages/contracts/protocol.py` | Thêm optional `deadline_unix_ms`, `session_id`, `error_code`; registration version mặc định v1, worker mới gửi v2; thêm nonterminal `WorkerJobCancelAck`. Unary public request/response và SDK signatures giữ nguyên. |
| `packages/contracts/control.py` | Control dùng thread-safe Event, monotonic deadline và ContextVar theo execution. Caller không thể thay control bằng `extra_params`. |
| `packages/worker_runtime/execution.py` | Admission hữu hạn; shield thread và giữ lock qua cả cancellation lặp; queued job bị hủy không chạy inference; background failure được thu nhận sau khi client rời đi. |
| `packages/worker_runtime/remote_client.py` | Một admitted job, không tạo hàng đợi task vô hạn; chống dispatch trùng trong cửa sổ 128 IDs/session; deadline/session check; drain thread của session cũ trước reconnect; graceful stop cũng drain. CPU/mock registration không import Torch chỉ để lấy metadata. |
| `packages/worker_runtime/app.py`, `ingress.py` | Worker HTTP trực tiếp dùng cùng ownership; timeout trả 504 nhưng pool vẫn bận; quan sát disconnect ở ASGI receive sau khi đọc body; body count/deadline được chặn trước JSON parsing. |
| `packages/model_adapters/{mock_adapter,qwen_vl}.py` | Mock dùng interruptible wait; Qwen gắn stopping criteria, kiểm trước/sau generation và synchronize CUDA trước terminal. Không thêm abstract method buộc adapter cũ phải đổi interface. |
| `packages/image_processing/decoder.py`, `worker_runtime/executor.py` | Chặn base64 lớn trước decode; URL fetch streaming có byte budget và đóng response khi vượt; aggregate image count/bytes/pixels; serving không đọc local file path; trusted local decoder giữ chế độ cũ. |
| `.github/workflows/ci.yml` | Sau build Gateway, chạy cả bộ auth/session P0-A và lifecycle P0-B trong chế độ container. GitHub Actions chưa được thực thi từ phiên này. |

Control Qwen dùng extension [StoppingCriteria/StoppingCriteriaList của Transformers](https://huggingface.co/docs/transformers/main/internal/generation_utils).
Kiểm thử adapter dùng scripted generation để xác nhận wiring; **chưa chứng minh
Qwen/GPU thật đã abort được trên T4**. Stopping criteria chạy giữa các bước generate,
không cưỡng bức ngắt một kernel/prefill đang chạy.

Finalizer Qwen xác nhận đúng CUDA device cả khi preprocessing lỗi. Nếu không thể
xác nhận completion, adapter chuyển ERROR, worker báo `execution_unknown`, Gateway
retire session và trả 503; worker không reconnect để nhận job mới khi adapter lỗi.
Nhánh này có kiểm thử CUDA-contract giả lập, chưa có runtime GPU.

## Safety và tương thích khi hủy

V2: `cancel_requested` → ACK chỉ xác nhận đã nhận → terminal sau khi thread kết
thúc. Gateway giữ slot và không schedule worker đang quarantine. Hết cancel grace
mà chưa có terminal thì outcome thành unknown và socket bị đóng. Worker v2 không
đăng ký session mới trước khi compute session cũ đã drain. Không blind replay.

V1 vẫn chạy unary bình thường. Khi v1 gặp timeout/cancel, Gateway không tin nhánh
terminal của code cũ là bằng chứng compute dừng: đóng các v1 session cùng worker ID
và fence reconnect v1 của ID đó. Worker phải nâng cấp/restart với protocol v2.
Fencing có giới hạn bộ nhớ 1024 IDs; khi đầy, Gateway từ chối toàn bộ registration
v1 tiếp theo nhưng vẫn nhận v2. Job/fence đều ở RAM, không có bảo đảm qua Gateway
restart. Durability/fencing nhiều Gateway vẫn thuộc P3.

Adapter bên thứ ba không hợp tác vẫn được hỗ trợ, nhưng lock chỉ nhả sau khi
thread thực sự trả về. Graceful stop có thể chờ vô hạn với backend treo; cần
supervisor kết thúc tiến trình cũ trước khi dùng cùng GPU cho tiến trình mới.
Không báo cancelled/completed chỉ vì đã gọi `Task.cancel()` hay hết grace period.

## Giới hạn và mã lỗi

Mặc định: HTTP/WS 32 MiB; WS queue 1 và tắt compression ở CLI; registration 16 KiB/5s;
Gateway 100 slots và 128 MiB logical payload budget; direct Worker 8 admitted jobs,
remote Worker 1; 4 ảnh/request, 20 MiB/ảnh và tổng 20 MiB/request, tổng 40 triệu pixels
với trần cũ 20 triệu/ảnh. Byte budget dispatcher không phải trần RSS: HTTP buffers,
JSON objects, thread/engine memory và connection concurrency có ownership khác.

Upload deadline → 408; payload/image budget → 413; Gateway admission count/bytes →
429; client disconnected → 499 (thường chỉ thấy trong log); execution deadline →
504; direct worker hết capacity → 503. Cấu hình, rolling upgrade và lệnh Uvicorn
riêng được ghi tại [API contract](../docs/api_contract.md) và
[deployment runbook](../docs/deployment_runbook.md).

URL fetch đã bounded nhưng DNS validation rồi HTTP resolve lại vẫn còn TOCTOU;
P0-B không bổ sung DNS pinning/egress enforcement. Reverse proxy connection/body
limits, real Qwen abort, soak/load, GPU OOM/recovery và production deployment chưa
được xác minh. Cache identity/provenance/streaming/HA không được tuyên bố đã sửa.

## Bằng chứng nghiệm thu

- Trước sửa: **5/5 ca tái hiện thất bại**, chứng minh release capacity sớm, send nằm
  ngoài deadline và idle heartbeat vượt capacity.
- **VERIFIED_TEST:** `python -m pytest -q --junitxml=reports/p0b_2026-12-04/pytest.xml`
  → **151 passed, 3 warnings in 77.83s**. Giữ đủ 111 tests cũ, thêm 40 ca P0-B.
  Cảnh báo cũ: hai Tkinter destructor và một Pillow pixel-limit.
- **VERIFIED_RUNTIME (CPU/mock, real transport):** thread bị chặn thật; hủy lặp;
  cancel trước thread start; queue deadline; socket send timeout; ACK/late result;
  mất heartbeat; expired/duplicate/overflow/session sai; client HTTP disconnect;
  drain trước reconnect/shutdown; direct HTTP pool còn bận sau 504; ảnh PNG lớn hơn
  1 MiB qua Gateway → WS → RemoteWorkerClient → MockAdapter; handshake timeout/size.
- **VERIFIED_RUNTIME (Gateway container):** image `vlm-gateway:p0b-20261204`, SHA
  `e03541c6cc4a5b6e1de073a9351674a79a748b154474542bfa99ef36bcedd87c`;
  suite P0-A + P0-B → **15 passed in 19.25s**. Có 12 ca qua Gateway container và
  3 ca app factory/direct-worker ở host. Worker inference là CPU/mock, không phải GPU.
- **VERIFIED_SOURCE:** SHA-256 của cả 44 file Python trong apps/packages/client
  khớp giữa source cuối và image được kiểm thử; môi trường và hash nằm trong JSON.
- Các container tạm đã được xóa. Bằng chứng máy đọc được:
  [pytest.xml](p0b_2026-12-04/pytest.xml), [container.xml](p0b_2026-12-04/container.xml),
  [verification.json](p0b_2026-12-04/verification.json).

Chạy lại container suite từ root repository (PowerShell):

```powershell
docker build --tag vlm-gateway:p0b-20261204 --file infra/docker/Dockerfile.gateway .
$env:VLM_TEST_GATEWAY_IMAGE = 'vlm-gateway:p0b-20261204'
try {
    python -m pytest -q tests/integration/test_gateway_security.py tests/integration/test_p0b_gateway_lifecycle.py --junitxml=reports/p0b_2026-12-04/container.xml
} finally {
    Remove-Item Env:VLM_TEST_GATEWAY_IMAGE -ErrorAction SilentlyContinue
}
```
