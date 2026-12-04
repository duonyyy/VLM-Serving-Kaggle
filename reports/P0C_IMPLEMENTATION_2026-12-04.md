# P0-C: response cache identity, policy, envelope và giới hạn bộ nhớ

Ngày **04/12/2026, Asia/Bangkok**. Base: `main`, HEAD `3e629ee`, worktree sạch
trước khi triển khai. Phạm vi bản công bố P0-C trên `main`: source, tests và
bằng chứng kiểm chứng cục bộ; không bao gồm deployment production.

## Kết quả triển khai

Cache hit chỉ được trả khi request khớp model canonical, namespace phía server và
fingerprint của một deployment xác định. Ví dụ: cùng prompt nhưng đảo thứ tự ảnh,
đổi `detail`, thay processor revision hoặc image policy đều không dùng chung key.
Đổi worker sang revision mới không lấy kết quả của revision trước. Worker cũ không
có fingerprint vẫn inference bình thường và bỏ qua cache.

| File / owner | Thay đổi |
|---|---|
| `packages/caching/policy.py` | Key v2 từ toàn bộ request đã validate/normalize; giữ roles, boundaries, content order, whitespace, image detail, max tokens và extraction prompt/schema/field order. Canonical aliases và các default đồng nghĩa dùng chung key. Chỉ lưu semantic output hợp lệ và thành công. |
| `packages/caching/identity.py` | Fingerprint từ immutable artifact/config manifest, serving sources, validator/limits policy, runtime dependency versions, Python/platform và effective image budgets. Không đọc request-client để chọn deployment. Lỗi định danh dẫn đến bypass. |
| `model_adapters/{base,mock_adapter,qwen_vl}.py` | Base có optional property trả `None`, không thêm abstract requirement. Mock nhận diện CPU_MOCK. Qwen chỉ công bố identity sau load model và processor cùng pinned 40-character revision; có dtype/quant/attention/generation config, resolution/device/hardware. Revision và fingerprint được reset ở mỗi load. Custom subclasses mặc định bypass. |
| `contracts/protocol.py`, `worker_runtime/remote_client.py`, `gateway/registry.py` | Registration thêm optional SHA-256 `cache_fingerprint`; gửi từ loaded adapter qua worker-authenticated socket và giữ theo session. Legacy payload vẫn hợp lệ. |
| `apps/gateway/dispatcher.py` | Lookup cần matching pool có một model/fingerprint duy nhất và không unhealthy/quarantined. Sau acquire, key ghi cache tính lại theo worker thực sự được chọn. Không có worker thì không replay cache cũ. Timeout/cancel/failed không ghi cache; giữ lifecycle P0-B. |
| `packages/caching/cache.py` | RLock cho mutation/snapshot, JSON ownership ở cả read/write, monotonic TTL, expiry trước LRU và maintenance, count/global-byte/per-entry bounds. Zero capacity/TTL không crash; clear dùng generation để ngăn job đã admitted ghi ngược cache cũ. |
| `gateway/{config,app}.py` | Cấu hình cache từ env được validate, kể cả default factory; stats cho biết loại byte accounting và latency estimate. Auth cache stats/clear giữ cùng policy inference. |
| `.github/workflows/ci.yml`, docs, README | Thêm cache integration vào bước container CI; mô tả chính sách, budgets và migration. CI remote chưa được quan sát từ phiên này. |

## Chính sách cache

- **Cho phép:** unary chat deterministic (`temperature=0`, không custom options),
  text-only hoặc inline `data:image/`; extraction cùng kiểu ảnh inline.
- **Bypass:** streaming, sampling, mọi `extra_params` không rỗng, mutable HTTP(S)
  URL/local path, unknown identity, pool không xác định duy nhất deployment.
- **Chỉ lưu:** chat có choices hợp lệ và finish `stop`/`length`; extraction
  `status=completed`. Partial/failed/filtered, malformed hoặc wrong-model result
  không được lưu. Terminal lỗi, late result, cancellation không populate cache.
- **Envelope mới khi hit:** chat ID và created mới, extraction request_id hiện tại;
  inference/preprocessing bằng 0, total_ms đo lần lookup này. Stored JSON không
  chứa ID/created/request_id/timing/cached. Usage giữ mô tả lần generation gốc.
- **Namespace:** lấy từ `VLM_CACHE_NAMESPACE` phía server. Gateway hiện có một
  client key, tương ứng một shared authorization domain; khi bỏ auth thì public
  callers chia sẻ domain đó. Không nhận tenant do client tự khai. Đây chưa phải
  hệ xác thực đa tenant; nhiều identity cần server-side resolver trước khi share cache.

## Giới hạn tài nguyên và compatibility

Mặc định **1000 entries / 64 MiB tổng / 1 MiB mỗi entry / TTL 3600 giây**.
`VLM_CACHE_MAX_ENTRIES`, `VLM_CACHE_MAX_BYTES`, `VLM_CACHE_MAX_ENTRY_BYTES` và
`VLM_CACHE_TTL_SEC` nhận 0 để tắt storage; âm/TTL NaN/Inf bị từ chối.
Dung lượng đo là UTF-8 key + retained JSON; **không phải RSS cap**. Python metadata,
latency scalar và container overhead bị giới hạn thêm bằng entry count; transient
serialization còn chịu WS/body budget P0-B. Entry lớn vẫn trả về client, không giữ lại.

TTL dùng monotonic, sweep khi read/write/stats và trong Gateway maintenance;
không lệ thuộc thay đổi đồng hồ hệ thống. `saved_latency_ms` cộng source
`timing.total_ms` quan sát được cho mỗi hit, không còn fallback bịa 250 ms;
đây là **ước lượng**, không phải phép đo end-to-end speedup.

Không bật single-flight. Các concurrent misses là job độc lập, cùng admission và
deadline P0-B; hủy một request không hủy execution của request khác. Không thêm
Redis, cache persistence hoặc coi cache là idempotency guarantee. Không hot-swap
weights/config/source trên worker đã kết nối: drain/restart và re-register khi đổi
deployment. Unpinned Qwen/custom adapters tiếp tục phục vụ nhưng bypass cache.

`InferenceCache.generate_key()` giữ call signature cũ nhưng dùng structured
serialization để sửa collision do nối chuỗi và strip whitespace. Entry RAM không
cần migration. Public unary schemas và SDK return types không đổi.

## Bằng chứng kiểm chứng

Kết quả cuối và source/image hashes được ghi tại
[verification.json](p0c_2026-12-04/verification.json), với JUnit
[pytest.xml](p0c_2026-12-04/pytest.xml) và [container.xml](p0c_2026-12-04/container.xml).

| Kiểm chứng cuối | Kết quả |
|---|---|
| Full suite `tests` + OCR research tests | **200 passed**, 1 warning, **42.92 s** |
| Container auth/lifecycle/cache suite | **20 passed**, **34.90 s** |
| Tăng so với base P0-B | 49 tests mới; không xóa test cũ. Architecture regression về custom options đổi từ distinct keys sang bypass theo policy mới. |
| Warning | Pillow decompression warning chủ động từ pixel-limit test; suite exit 0. |
| Image đã build và chạy tests | `vlm-gateway:p0c-20261204`, `sha256:b647466253e3f9b629cd0c0906789baf620ea33a580ec9c6e8d1d3ff5587695d` (ID từ build output) |
| Source/test provenance | SHA-256 snapshot lưu trong verification.json; toàn bộ Python source `apps/packages/client` và test files |
| So hash trực tiếp với image | **NOT_RUN**: Docker daemon/service đã dừng sau khi container tests hoàn tất; named pipe không còn. Không khẳng định hash equality. |

Trong 20 container-suite cases, 17 dùng HTTP/WebSocket đến Gateway container
(12 ca P0-A/P0-B và 5 ca P0-C); 3 ca factory/direct-worker chạy trên host.
Toàn bộ inference dùng CPU MockAdapter/scripted worker. Không restart Docker/service
chỉ để chạy bước so hash bổ sung. JUnit test results vẫn được giữ nguyên.

**Reproduction trước sửa:** 7/7 selected regression cases thất bại trên source
`3e629ee`: copy-on-write, zero count/bytes/entry/TTL, legacy concatenation collision
và expiry-before-LRU. Các assertions đó đã qua sau sửa.

Các checks bao gồm ownership read/write, concurrent threads và byte accounting,
expiry trước eviction, config từ env, namespace/deployment separation, pinned
model/processor load wiring, validator/image-budget identity, full request keys,
fresh envelopes, partial bypass, clear trong lúc job chạy, deadline trên cache hit,
timeout/late terminal và hai request đồng thời hủy riêng một request.

Integration dùng HTTP/WebSocket thật: actual `RemoteWorkerClient` + CPU MockAdapter
đếm một inference cho hai requests cacheable; scripted workers đổi deployment và
legacy identity; authentication trước cache; URL/options bypass; extraction IDs;
byte rejection và expiry qua env. Scripted worker không tải URL hay chạy model thật.

**NOT_RUN:** real Qwen weights/GPU/T4 inference, production deploy/load/soak và
GitHub Actions. Không có số throughput/VRAM hoặc claim GPU mới. Qwen fingerprint
wiring chỉ được xác minh bằng scripted loader; Docker xác minh Gateway transport
và cache, không phải GPU worker image.
