# Sổ Tay Vận Hành Triển Khai Production (Deployment Runbook)

Tài liệu này cung cấp quy trình chuẩn hóa để chuyển dịch hệ thống **VLM Serving Platform** từ môi trường thực nghiệm Kaggle sang GPU Server Production được phép vận hành lâu dài (AWS EC2, RunPod, Lambda Labs hoặc máy chủ On-Premise).

---

## 1. Yêu Cầu Hạ Tầng Phần Cứng (Hardware Requirements)

| Thành phần | Cấu hình tối thiểu | Khuyến nghị Production | Ghi chú |
|---|---|---|---|
| **GPU** | 1x NVIDIA Tesla T4 (16GB VRAM) | 1x NVIDIA A10G (24GB) hoặc A100 | Hỗ trợ CUDA 12.1+, CC >= 7.5 |
| **CPU** | 4 vCPU | 8 vCPU | Xử lý image decoding và WebSocket serialization |
| **RAM** | 16 GB | 32 GB | Tránh OOM khi nạp nhiều ảnh đồng thời |
| **Disk** | 50 GB SSD (NVMe) | 100 GB NVMe SSD | Cache model weights (Qwen-VL ~4.5GB - 9GB) |
| **Hệ điều hành** | Ubuntu 22.04 LTS | Ubuntu 22.04 LTS | Cài đặt NVIDIA Container Toolkit |

---

## 2. Quản Trị Bí Mật và Biến Môi Trường (Secrets Management)

> [!CAUTION]
> Tuyệt đối không commit token hay API key vào Git repository hoặc notebook.

Tạo file `.env.prod` trên server production với quyền truy cập nghiêm ngặt (`chmod 600 .env.prod`):

```bash
# Gateway Auth Secret
VLM_WORKER_AUTH_TOKEN="sec_prod_vlm_worker_xyz789_2026"
# Client API Key (nếu mở public ingress)
VLM_CLIENT_API_KEY="sec_prod_client_key_abcdef123"

# Model & Optimization Settings
VLM_MODEL_ID="Qwen/Qwen2-VL-2B-Instruct"
VLM_ENABLE_CACHE="true"
VLM_CACHE_MAX_ENTRIES="5000"
VLM_SCHEDULING_STRATEGY="least_loaded"
```

Gateway dùng thứ tự **cờ CLI được truyền rõ ràng → biến môi trường → giá trị mặc định**.
Khi không truyền `--token` / `--client-key`, CLI giữ các giá trị
`VLM_WORKER_AUTH_TOKEN` / `VLM_CLIENT_API_KEY`. `create_gateway_app()` cũng đọc env
tại lúc tạo app. Client key rỗng hoặc không đặt giữ chế độ không yêu cầu client auth;
worker token mặc định chỉ phục vụ cấu hình phát triển hiện có.

Sau khi khởi động, kiểm tra `/v1/models`: không có key phải nhận `401`, còn header
`Authorization: Bearer <VLM_CLIENT_API_KEY>` đúng phải nhận `200`. `/health/live`
không yêu cầu key. HTTP 200 khi chưa đặt client key không chứng minh auth đã bật.

---

## 3. Quy Trình Cài Đặt GPU Server Lần Đầu

### Bước 1: Cài đặt NVIDIA Driver & NVIDIA Container Toolkit
```bash
# 1. Cập nhật hệ thống
sudo apt update && sudo apt install -y curl git docker.io docker-compose-plugin

# 2. Cài đặt NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt update && sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 3. Kiểm tra GPU trong Docker
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

### Bước 2: Clone Repository và Chuẩn Bị Môi Trường
```bash
git clone https://github.com/your-org/vlm-serving-platform.git /opt/vlm-serving
cd /opt/vlm-serving
```

---

## 4. Khởi Chạy Production Stack Bằng Docker Compose

```bash
# Khởi chạy toàn bộ cụm: Gateway, GPU Worker và Prometheus
docker compose -f infra/docker/docker-compose.prod.yml --env-file .env.prod up -d --build
```

Kiểm tra trạng thái các container:
```bash
docker compose -f infra/docker/docker-compose.prod.yml ps
```

---

## 5. Giám Sát và Kiểm Tra Sức Khỏe (Healthcheck & Observability)

1. **Liveness & Readiness Check:**
   ```bash
   curl -s http://localhost:8000/health | jq .
   ```
   *Kỳ vọng:* `status: "healthy"`, `active_workers >= 1`.

2. **Kiểm tra Danh mục Model đang phục vụ:**
   ```bash
   curl -s http://localhost:8000/v1/models | jq .
   ```

3. **Thu thập Prometheus Metrics:**
   ```bash
   curl -s http://localhost:8000/metrics | head -n 30
   ```
   Truy cập Prometheus UI tại `http://<server-ip>:9090`.

4. **Kiểm tra Cache Hiệu Năng:**
   ```bash
   curl -s http://localhost:8000/v1/cache/stats | jq .
   ```

---

## 6. Quy Trình Khôi Phục Khi Có Sự Cố (Rollback & Incident Recovery)

### P0-B: deadline, drain và rolling upgrade

Nâng cấp worker trước Gateway để worker mới đăng ký `protocol_version=2` và giữ
ownership của thread đến khi dừng thật. Worker cũ vẫn chạy unary bình thường nhưng
sau timeout/cancel sẽ bị đóng session và chặn reconnect v1 cùng worker ID. Gateway
không tin terminal do nhánh hủy coroutine cũ tạo ra là bằng chứng GPU đã dừng.

Các env phục vụ P0-B, đặt nhất quán cho Gateway và worker khi áp dụng:

```bash
VLM_JOB_TIMEOUT_SEC="60"
VLM_CANCEL_GRACE_SEC="5"
VLM_REGISTRATION_TIMEOUT_SEC="5"
VLM_QUEUE_MAX_SIZE="100"
VLM_QUEUE_MAX_BYTES="134217728"
VLM_MAX_BODY_BYTES="33554432"
VLM_MAX_IMAGES="4"
VLM_MAX_TOTAL_IMAGE_BYTES="20971520"
VLM_MAX_TOTAL_IMAGE_PIXELS="40000000"
VLM_WORKER_MAX_PENDING="8"
```

CLI `apps.gateway.server` đã đặt WS max size 32 MiB, max queue 1 và tắt compression.
Nếu khởi chạy ASGI bằng lệnh Uvicorn riêng, phải dùng cùng giới hạn:

```bash
uvicorn apps.gateway.app:app --host 0.0.0.0 --port 8000 \
  --ws-max-size 33554432 --ws-max-queue 1 --no-ws-per-message-deflate
```

HTTP 504 chỉ chứng minh deadline đã hết. `job_cancel_ack` cũng chưa chứng minh
inference đã dừng. Gateway giữ slot và byte reservation đến terminal hợp lệ; hết
cancel grace thì đánh dấu unknown và đóng session. Worker v2 phải drain execution
của session cũ trước reconnect. Không tự gửi lại job có kết quả unknown.

Khi backend treo và không hợp tác với cancellation, graceful shutdown có thể chờ
mãi. Dừng tiến trình cũ bằng supervisor rồi xác minh nó đã thoát trước khi tạo
worker thay thế trên cùng GPU. Không restart Gateway để xóa fencing khi thread cũ
còn chạy: registry/job/fence hiện chỉ ở RAM. Durability và HA thuộc P3.

Byte budget của dispatcher tính payload mã hóa và overhead bảo thủ, không phải
tổng RSS của Python/HTTP sockets/JSON objects. Giới hạn connection/concurrency và
body size tại reverse proxy vẫn phải phù hợp dung lượng máy.

### Kịch bản 1: GPU Worker bị lỗi OOM hoặc treo
1. Khóa hàng đợi Gateway và khởi động lại container worker:
   ```bash
   docker restart vlm-worker-gpu-01
   ```
2. Gateway sẽ tự động nhận diện worker ngắt kết nối, dọn dẹp các job dở dang và tái đăng ký phiên mới sau 1-2 giây mà không cần khởi động lại Gateway.

### Kịch bản 2: Model Version bị lỗi, cần Rollback phiên bản cũ
1. Sửa biến `VLM_MODEL_ID` hoặc git commit SHA trong `.env.prod`.
2. Khởi chạy lại container worker:
   ```bash
   docker compose -f infra/docker/docker-compose.prod.yml up -d --no-deps worker-gpu
   ```
3. Xác minh qua API `/v1/models` xem model cũ đã sẵn sàng phục vụ hay chưa.

### Kịch bản 3: Xả bộ nhớ đệm (Flush Cache)
Nếu phát hiện kết quả suy luận cũ bị lưu cache không đúng:
```bash
curl -X POST http://localhost:8000/v1/cache/clear
```


### Response-cache configuration (P0-C)

| Environment | Default | Meaning |
|---|---:|---|
| `VLM_ENABLE_CACHE` | `true` | Gateway response-cache switch |
| `VLM_CACHE_NAMESPACE` | `default` | Server-owned, single authorization domain; never take from a client header |
| `VLM_CACHE_MAX_ENTRIES` | `1000` | Count bound; zero disables storage |
| `VLM_CACHE_MAX_BYTES` | `67108864` | Total retained UTF-8 keys + JSON bytes (64 MiB) |
| `VLM_CACHE_MAX_ENTRY_BYTES` | `1048576` | Per-entry key + JSON bytes (1 MiB) |
| `VLM_CACHE_TTL_SEC` | `3600` | Monotonic TTL; zero disables storage |

Negative capacities, negative TTL and non-finite TTL fail validation, including
values read from environment. Entry overhead/RSS is additional to serialized byte
accounting and is also constrained by the entry-count bound. Oversized responses
still return normally but are not retained. No Redis or persistent cache is added.

Use the same configured Bearer token on cache stats/clear when auth is enabled.
Clear does not cancel inference; it prevents already-admitted jobs from repopulating
the cleared cache. On deployment replacement, stop/drain the old worker and start
one loaded at the desired immutable revision. New fingerprint means a distinct key;
old unreachable entries remain bounded until TTL/LRU/clear. Do not hot-swap an
adapter's weights/config inside an established worker session.

Qwen's existing `revision` load setting must pin a 40-character commit SHA for
response caching. Model and processor use that same revision. Unpinned Qwen,
legacy registrations and custom adapters continue inference while bypassing cache.
Mixed-fingerprint pools intentionally bypass cache lookup. CPU/mock checks prove
cache/transport behavior, not GPU quality or throughput. See
[the P0-C implementation evidence](../reports/P0C_IMPLEMENTATION_2026-12-04.md).
