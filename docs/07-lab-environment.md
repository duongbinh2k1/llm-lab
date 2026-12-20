# 07. Môi trường lab (Podman trên WSL2 + GPU NVIDIA)

> **Lưu ý:** các lệnh và Containerfile dưới đây là **thiết kế tham chiếu, chưa được chạy thử**. Tên gói, tag image, phiên bản driver thay đổi theo thời gian; kiểm tra tài liệu chính thức của NVIDIA, Podman, PyTorch khi dựng. Mỗi bước có lệnh kiểm tra đi kèm để biết đã đúng chưa.

## Nguyên tắc

- **Một container "lab"** chứa backend, frontend đã build, và toàn bộ công cụ (Python, g++, CUDA toolkit, PyTorch, Triton).
- **Dữ liệu sống ngoài container** (bind mount) để xóa/dựng lại container không mất gì.
- **Rootless Podman**: không cần quyền root khi chạy lab.
- **Cổng chỉ mở trên 127.0.0.1.**

## Cài đặt một lần

### 1. Trên Windows
- Cài driver NVIDIA bản có hỗ trợ WSL. **Không** cài driver Linux bên trong WSL; GPU được cấp qua `/dev/dxg`.
- Bật WSL2, cài một distro Ubuntu.
- Kiểm tra trong WSL: `nvidia-smi` phải liệt kê GPU.

### 2. Trong WSL (Ubuntu)
1. Cài Podman từ kho của distro; kiểm tra `podman info` chạy rootless.
2. Cài **NVIDIA Container Toolkit**.
3. Sinh CDI spec: `sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`
4. Kiểm tra CDI thấy GPU: `nvidia-ctk cdi list` (phải có `nvidia.com/gpu=all`).
5. Thử nhanh: `podman run --rm --device nvidia.com/gpu=all docker.io/nvidia/cuda:<tag> nvidia-smi` (chọn `<tag>` có sẵn trên Docker Hub, bản `base` là đủ để thử).

> **Để project trong hệ file của WSL** (ví dụ `~/llm-lab`), **không** để dưới `/mnt/c/...`. Bind mount qua `/mnt/c` chậm và hay sai quyền; build C++ và PyTorch cảm nhận rõ.

## Image

Hai giai đoạn build: dựng frontend bằng Node, rồi runtime trên image CUDA.

```Dockerfile
# container/Containerfile  (phác thảo)

# ---- Giai đoạn 1: build frontend ----
FROM docker.io/library/node:<lts> AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build                      # → /web/dist

# ---- Giai đoạn 2: runtime ----
FROM docker.io/nvidia/cuda:<ver>-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-venv python3-pip build-essential cmake git curl \
      gdb valgrind htop tmux \
    && rm -rf /var/lib/apt/lists/*

# môi trường Python riêng
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# PyTorch bản CUDA (chọn đúng index theo CUDA của image)
RUN pip install torch --index-url https://download.pytorch.org/whl/<cuXXX>
COPY backend/requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt   # fastapi, uvicorn, pydantic, pyyaml, numpy, pytest, ...

# người dùng thường, UID khớp với user WSL (xem --userns bên dưới)
RUN useradd -m -u 1000 lab
WORKDIR /app
COPY backend/ /app/backend/
COPY --from=web /web/dist /app/frontend/dist

ENV LAB_CONTENT_DIR=/app/content LAB_DATA_DIR=/data LAB_WORKSPACE_DIR=/workspace \
    LAB_FRONTEND_DIST=/app/frontend/dist PYTHONPATH=/app/backend
USER lab
EXPOSE 8000
HEALTHCHECK CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
```

Ghi chú:
- Dùng bản `devel` của image CUDA vì cần `nvcc`, header; bản `runtime` không đủ cho bài CUDA.
- `--host 0.0.0.0` **bên trong** container là bình thường; cô lập nằm ở chỗ cổng chỉ được publish lên `127.0.0.1` của máy chủ (bên dưới).
- Triton đi kèm bản PyTorch tương ứng; kiểm tra `python -c "import triton"` sau khi build.
- Thêm Nsight (Compute/Systems) hoặc công cụ khác vào image nếu cần, **sau khi kiểm tra** chúng chạy được trên WSL2 (xem "Giới hạn đã biết").

## Chạy

```bash
podman run -d --name lab \
  --device nvidia.com/gpu=all \
  --userns=keep-id \
  -p 127.0.0.1:8000:8000 \
  --shm-size=2g \
  --init \
  --memory=24g --cpus=8 --pids-limit=4096 \
  -v "$PWD/content:/app/content:ro" \
  -v "$PWD/data:/data" \
  -v "$PWD/workspace:/workspace" \
  -v lab-cache:/home/lab/.cache \
  localhost/llm-lab:latest
```

| Tùy chọn | Vì sao |
|---|---|
| `--device nvidia.com/gpu=all` | Cấp GPU qua CDI |
| `--userns=keep-id` | File tạo trong bind mount thuộc user WSL của bạn, không bị lệch quyền |
| `-p 127.0.0.1:8000:8000` | Chỉ máy này truy cập được; trình duyệt Windows vào `http://localhost:8000` |
| `--shm-size=2g` | PyTorch DataLoader và nhiều thư viện cần `/dev/shm` lớn hơn mặc định |
| `--init` | Tiến trình init (tini) làm PID 1, dọn tiến trình mồ côi do code bài tập để lại |
| `--memory`, `--cpus`, `--pids-limit` | Chặn code bài tập ăn hết máy; chỉnh theo máy bạn (đừng đặt sát tổng RAM). **Bắt buộc**: backend không tự giới hạn RAM và số tiến trình |
| `content:ro` | Nội dung chỉ đọc từ phía lab; bạn sửa nội dung từ ngoài container |
| `data`, `workspace` | Tiến độ và file làm việc tồn tại qua các lần dựng lại |
| `lab-cache` | Cache pip/Hugging Face, tránh tải lại model và wheel |

Kiểm tra sau khi chạy:
1. `curl -s http://127.0.0.1:8000/api/health` trả `status: ok`.
2. `podman exec lab nvidia-smi` thấy GPU.
3. `podman exec lab python -c "import torch; print(torch.cuda.is_available())"` in `True`.
4. Mở `http://localhost:8000`, vào `/lab` xem panel thông tin máy.

## Script điều khiển

`container/lab.sh` (WSL) với các lệnh: `build`, `up`, `down`, `restart`, `shell`, `logs`, `reset-data` (xóa `data/`, hỏi xác nhận), `doctor` (chạy các bước kiểm tra ở trên). `container/lab.ps1` là lớp mỏng trên Windows gọi `wsl -- ./container/lab.sh <lệnh>` để bạn không phải mở terminal WSL.

## Chế độ phát triển

Hai chế độ, chọn theo việc đang làm:

| Việc | Cách |
|---|---|
| Viết nội dung | Sửa file trong `content/` từ editor bất kỳ; tải lại trang là thấy (backend đọc lại file mỗi request) |
| Sửa backend | Mount thêm `backend/` vào container và chạy `uvicorn --reload`; hoặc chạy backend trực tiếp trong venv của WSL, trỏ `LAB_*` tới thư mục repo |
| Sửa frontend | `npm run dev` (Vite) trên WSL; proxy `/api` và `/api/terminal` về backend; chỉ build lại khi cần phát hành |

Khi chạy backend **ngoài** container (chế độ phát triển), bài tập sẽ chạy trên máy WSL chứ không trong lab; chỉ dùng chế độ này để dev giao diện và logic, không để làm bài thật.

## Giới hạn đã biết (cần kiểm tra trước khi hứa hẹn)

- **Profiler trên WSL2:** Nsight Systems/Compute và một số bộ đếm phần cứng có thể bị hạn chế trên WSL2 so với Linux thật. Kiểm tra tài liệu NVIDIA cho phiên bản đang dùng. Phương án dự phòng luôn có: `torch.profiler`, CUDA events, `nvidia-smi dmon`.
- **Multi-GPU / NVLink:** chỉ có ý nghĩa nếu máy có nhiều GPU; bài về tensor parallel cần thiết kế để chạy được (chậm, minh họa) trên 1 GPU hoặc thuần lý thuyết.
- **Dung lượng:** image CUDA devel + PyTorch nặng nhiều GB; dành chỗ ổ đĩa cho image và cache model.
- **Đồng hồ GPU và độ ổn định benchmark:** WSL2 cộng thêm tiến trình Windows khác làm số đo nhiễu hơn Linux thuần. Bài benchmark vì vậy chấm theo **tỉ lệ**, không theo số tuyệt đối (xem [03](03-content-model.md)).
