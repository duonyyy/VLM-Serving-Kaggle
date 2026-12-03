# P0-A: auth, model routing và worker session ownership

Ngày: **04/12/2026, Asia/Bangkok**. Phạm vi: bước đầu tiên của roadmap kiến trúc.

## Kết quả triển khai

Checkout khi bắt đầu sạch, HEAD `68f56b9`. Commit này đã có một phần sửa auth/env,
alias, sender session và 88 tests. Vì vậy bản triển khai này bổ sung các chỗ còn
hở, không ghi nhận lại những sửa có sẵn là công việc mới.

| Hành vi | Triển khai hiện tại |
|---|---|
| Env / CLI | Giữ ưu tiên CLI được truyền rõ ràng → env → default; app factory đọc env lúc tạo app thay vì dùng config chụp tại import. Kiểm thử CLI xác nhận cả client key và worker token. |
| Client authentication | Phân tích Bearer đúng hai phần, so sánh token bằng `compare_digest`; key thiếu/sai/header lỗi trả 401, `WWW-Authenticate: Bearer`, `ErrorResponse` và request ID nhất quán. |
| Model selection | Chỉ exact ID hoặc alias khai báo; bỏ substring match. Giữ alias Qwen/Mock, custom exact IDs và selector `any`/`default`. Không chọn model khác chỉ vì trùng một phần tên. |
| Gateway dispatch | Model không khớp pool đang kết nối trả 404 trước cache/dispatch; pool rỗng hoặc hết capacity giữ 503. Payload gửi worker dùng ID thực tế của worker được chọn. |
| Worker validation | Executor dùng chung chặn model sai trước decode/inference, cho cả direct HTTP và RemoteWorkerClient. HTTP model error có `error.code=model_not_found`. |
| Job results | Bắt buộc có assignment và đúng sending session; request ID phải đúng tuyệt đối, rỗng cũng bị từ chối. Hai socket có cùng worker ID vẫn có quyền sở hữu job riêng biệt. |
| Heartbeats | Session trong heartbeat phải là session của socket; worker ID phải trùng registration. Heartbeat bị từ chối không sửa status/VRAM/timestamp của session đích. |
| Gateway image | Dockerfile copy README, packages, client và apps trước `pip install .`; image build và chạy được CLI thật. |
| CI | Chạy pytest để thu thập cả test mới và suite cũ; sau build Gateway chạy lại suite HTTP/WebSocket với container. GitHub Actions chưa được kích hoạt từ phiên làm việc này. |

Success response unary và chữ ký SDK hiện có được giữ. Hành vi lỗi có chủ đích
thay đổi: substring model trước đây chọn nhầm nay bị từ chối; lỗi auth/validation
Gateway dùng envelope `ErrorResponse` thay cho `detail`; model HTTP Worker cũng
trả envelope đó. Client key không đặt/rỗng vẫn giữ chế độ không yêu cầu client auth.

## Bằng chứng kiểm chứng

- Baseline trước sửa: **88 passed, 3 warnings in 53.69s** trên Windows/Python 3.13.2.
- Test tái hiện mới trước sửa: **9 failed, 5 passed**; lỗi nằm ở substring/empty
  model, heartbeat worker ID, request ID rỗng và pending job chưa có assignment.
- Suite mới sau sửa: **23 passed** (15 unit và 8 integration).
- Toàn bộ suite trên source cuối: **111 passed, 3 warnings in 66.61s**.
  Ba cảnh báo giống baseline: hai Tkinter destructor và một Pillow pixel-limit.
  Chi tiết tại [pytest.xml](p0a_2026-12-04/pytest.xml).
- Build Gateway image: **VERIFIED_RUNTIME**, image
  `vlm-gateway:p0a-20261204`, ID
  `sha256:99af75aaa9e42dc97be4970720c51b9089e09d9fd11cb77edd50bceef74f51eb`.
- Suite ở chế độ Docker: **8 passed in 10.34s**, gồm 6 ca HTTP/WebSocket kết nối
  Gateway container và 2 ca app factory/direct worker chạy ở host.
  Chi tiết: [container.xml](p0a_2026-12-04/container.xml).
- Ca transport dùng subprocess CLI, HTTP và WebSocket thật; worker trả kết quả
  scripted hoặc dùng MockAdapter. Không có inference Qwen/GPU trong bằng chứng này.
- SHA-256 của cả **40 Python files** trong apps/packages/client khớp giữa source
  cuối và image đã kiểm tra; số test/failure được đọc lại từ XML, ghi tại
  [verification.json](p0a_2026-12-04/verification.json).
- Container tạm do tests tạo đã được xóa; không triển khai production stack.

Host dùng FastAPI 0.140.0, Pydantic 2.13.5, Uvicorn 0.51.0, websockets 16.1.1,
HTTPX 0.28.1. Container dùng Python 3.11.18, FastAPI 0.165.1, Pydantic 2.14.4,
Starlette 1.10.0, Uvicorn 0.55.0, websockets 17.4, HTTPX 0.29.0.
Đây là hai môi trường đã kiểm tra, không phải xác nhận mọi tổ hợp dependency.

## Chạy lại

Từ repository root, PowerShell:

```powershell
python -m pytest -q --junitxml=reports/p0a_2026-12-04/pytest.xml
docker build --tag vlm-gateway:p0a-20261204 --file infra/docker/Dockerfile.gateway .
$env:VLM_TEST_GATEWAY_IMAGE = 'vlm-gateway:p0a-20261204'
try {
    python -m pytest -q tests/integration/test_gateway_security.py --junitxml=reports/p0a_2026-12-04/container.xml
} finally {
    Remove-Item Env:VLM_TEST_GATEWAY_IMAGE -ErrorAction SilentlyContinue
}
```

Docker tests dùng port loopback ngẫu nhiên và fixture credentials; không đọc secret
production. CI dùng cùng cơ chế qua biến `VLM_TEST_GATEWAY_IMAGE=vlm-gateway:ci`.

## Phạm vi còn lại

P0-B vẫn cần sửa lifecycle/deadline/cancel và transport budgets. Hủy asyncio task
không chứng minh thread inference đã dừng; phần đó chưa được xử lý trong P0-A.
Cache deployment/tenant identity, benchmark provenance, streaming, engine sidecar
và HA tiếp tục theo roadmap. P0-A không phải chứng nhận production readiness.
