# 07. Môi trường lab (Podman trên WSL2 + GPU NVIDIA)

> **Trạng thái:** `container/Containerfile`, `container/lab.sh`, `container/lab.ps1` đã có (C0). Image đã build và chạy thử trên Podman (macOS, base Ubuntu 24.04 + PyTorch CPU, không GPU); chuỗi kiểm tra GPU (`./container/lab.sh doctor`) còn phải chạy trên Windows + WSL2 + GPU thật. Tên gói, tag image, phiên bản driver thay đổi theo thời gian; mỗi bước có lệnh kiểm tra đi kèm.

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

`container/Containerfile`, build từ gốc repo bằng `./container/lab.sh build`. Ba giai đoạn:

| Giai đoạn | Nội dung |
|---|---|
| `web` | `node:22` chạy `npm ci` + `npm run build` → `frontend/dist` |
| `runtime` | `nvidia/cuda:13.2.1-devel-ubuntu24.04` (cần `nvcc`, header; bản `runtime` không đủ), Python 3.12 của Ubuntu, một venv `/opt/venv`: trước tiên `torch==2.16.0` từ index `cu132` (Triton đi kèm; lớp riêng để sửa `uv.lock` không tải lại torch), rồi `uv sync --frozen --no-dev --no-install-project --inexact` từ `backend/uv.lock` (gói nào lock cũng ghim thì về đúng bản trong lock) và `uv pip check`; công cụ terminal (`gdb`, `valgrind`, `tmux`, `htop`, `cmake`, `git`). Người dùng `lab` uid 1000. Đây là image chạy lab |
| `test` | `runtime` + nhóm dev của uv + `backend/tests`; `./container/lab.sh test` chạy pytest trên Linux, gồm test dọn session của terminal (cần `/proc`) |

- Một venv cho cả server lẫn code người học: bài tập import `numpy`, `pandas`, `pyarrow`, `pytest`, `torch` từ đúng môi trường đó; thư viện bài tập cần là dependency runtime trong `backend/pyproject.toml`. Venv thuộc root nên người học không làm hỏng gói của server; cần thêm gói thì tạo venv riêng trong `/workspace` và nối `site-packages` của `/opt/venv` vào nó bằng một file `.pth`: `python -m venv .venv && echo /opt/venv/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/lab-base.pth`. Venv không lồng nhau được: `python -m venv` luôn dựng từ Python gốc, nên `--system-site-packages` chỉ cho thấy gói của `/usr`, không thấy PyTorch trong `/opt/venv`.
- Image base theo tag, không theo digest: build lại có thể nhận bản vá. Muốn dựng lại y hệt thì truyền `tên@sha256:…` qua `LAB_BASE_IMAGE`.
- Phiên bản đổi bằng build arg, không sửa file: `LAB_BASE_IMAGE`, `LAB_TORCH_INDEX`, `LAB_TORCH_VERSION`. Driver Windows phải hỗ trợ CUDA của image (`nvidia-smi` dòng "CUDA Version" ≥ 13.2); driver cũ hơn thì build cặp cũ hơn, ví dụ `LAB_BASE_IMAGE=docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04 LAB_TORCH_INDEX=https://download.pytorch.org/whl/cu130 LAB_TORCH_VERSION=2.14.1`. Máy không có GPU NVIDIA (thử trên macOS): `LAB_BASE_IMAGE=docker.io/library/ubuntu:24.04 LAB_TORCH_INDEX=https://download.pytorch.org/whl/cpu`.
- `uvicorn --host 0.0.0.0 --workers 1` **bên trong** container: cô lập nằm ở chỗ cổng chỉ publish lên `127.0.0.1` của máy chủ; một worker vì giới hạn terminal và số lượt chạy nằm trong tiến trình.
- `HEALTHCHECK` gọi `/api/health` với Host `127.0.0.1`, qua được middleware chỉ-localhost (build với `--format docker`, vì định dạng OCI bỏ qua HEALTHCHECK). Podman rootless chạy healthcheck bằng timer systemd: WSL không bật `systemd=true` thì `status` mãi là `starting`; `lab.sh` không dựa vào nó mà tự gọi `/api/health`.
- Nội dung không nằm trong image: `content/` là bind mount chỉ đọc, sửa từ ngoài, tải lại trang là thấy.
- Thêm Nsight (Compute/Systems) hoặc công cụ khác **sau khi kiểm tra** chúng chạy được trên WSL2 (xem "Giới hạn đã biết").

## Chạy

`./container/lab.sh up` (WSL) hoặc `.\container\lab.ps1 up` (PowerShell, gọi `lab.sh` trong WSL). Lệnh tương đương:

```bash
podman run -d --name lab \
  --init \
  --userns=keep-id:uid=1000,gid=1000 \
  -p 127.0.0.1:8000:8000 \
  --shm-size=2g --memory=<3/4 RAM> --cpus=<tối đa 8> --pids-limit=4096 \
  --security-opt no-new-privileges --cap-drop ALL \
  -v "$PWD/content:/app/content:ro,z" \
  -v "$PWD/data:/data:z" \
  -v "$PWD/workspace:/workspace:z" \
  -v lab-cache:/home/lab/.cache \
  --device nvidia.com/gpu=all \
  localhost/llm-lab:latest
```

| Tùy chọn | Vì sao |
|---|---|
| `--device nvidia.com/gpu=all` | Cấp GPU qua CDI. `LAB_GPU_DEVICE=` (rỗng) để chạy không GPU |
| `--userns=keep-id:uid=1000,gid=1000` | User WSL của bạn thành `lab` (uid 1000) trong container, nên file tạo trong bind mount thuộc về bạn, dù uid của bạn ngoài kia là gì |
| `-p 127.0.0.1:8000:8000` | Chỉ máy này truy cập được; trình duyệt Windows vào `http://localhost:8000` |
| `--shm-size=2g` | PyTorch DataLoader và nhiều thư viện cần `/dev/shm` lớn hơn mặc định |
| `--init` | Tiến trình init làm PID 1, dọn tiến trình mồ côi (job `setsid` từ terminal, code bài tập) |
| `--memory`, `--cpus`, `--pids-limit` | Chặn code bài tập ăn hết máy. Mặc định theo máy WSL (có thể bị `.wslconfig` giới hạn): 3/4 RAM, tối đa 8 CPU; chỉnh bằng `LAB_MEMORY`, `LAB_CPUS`, `LAB_PIDS`. **Bắt buộc**: backend không tự giới hạn RAM và số tiến trình |
| `--security-opt no-new-privileges`, `--cap-drop ALL` | Shell và code bài tập chạy ở đây: không leo quyền qua binary setuid, không capability nào. `gdb`, `valgrind` vẫn chạy (đã kiểm) |
| `content:ro` | Nội dung chỉ đọc từ phía lab; bạn sửa nội dung từ ngoài container |
| `data`, `workspace` | Tiến độ và file làm việc tồn tại qua các lần dựng lại |
| `lab-cache` | Cache pip/Hugging Face của người học (`~/.cache`), tránh tải lại model và wheel |
| `:z` | Gắn nhãn SELinux nếu distro có; không SELinux thì vô hại |

Trên Windows: chạy `lab.ps1` từ đường dẫn `\\wsl$` có thể bị execution policy chặn; `Unblock-File .\container\lab.ps1` một lần. Tham số cho `lab.sh` trông như switch PowerShell (`-v`, `-d`) đặt sau `--`.

Các lệnh của `lab.sh`: `build`, `up` (build nếu chưa có image, chờ `/api/health`), `down` (`data/`, `workspace/` còn nguyên), `restart`, `status`, `shell` (bash trong lab, ở `/workspace`), `logs [-f]`, `test`, `doctor`, `reset-data` (xóa `data/`, phải gõ `delete` để xác nhận, từ chối khi lab đang chạy). Mọi thiết lập đổi được bằng biến môi trường cùng tên ở đầu script (`LAB_PORT`, `LAB_IMAGE`, …).

## Kiểm tra (`./container/lab.sh doctor`)

Chạy từng bước, in `ok`/`FAIL` kèm vài dòng lỗi:

1. Repo nằm trong hệ file WSL, không dưới `/mnt/<ổ>`.
2. Podman chạy rootless.
3. `nvidia-smi` trên máy chủ thấy GPU; `nvidia-ctk cdi list` có `nvidia.com/gpu=all`.
4. `GET /api/health` trả lời trên `127.0.0.1:8000`.
5. `data/` và `workspace/` ghi được từ trong lab.
6. Một chương trình C++ nhỏ có `fork` và một luồng chạy được dưới ASan/UBSan và dưới TSan: các bài tập C++ chạy mỗi trường hợp test trong một tiến trình con dưới sanitizer, và runtime TSan của GCC 13 có thể dừng ngay lúc khởi động trên một số kernel (`FATAL: ThreadSanitizer: unexpected memory mapping` khi `vm.mmap_rnd_bits` cao). Nếu bước này hỏng trên WSL2, chạy `sudo sysctl vm.mmap_rnd_bits=28` trên máy chủ WSL rồi thử lại.
7. Trong lab: `nvidia-smi`, `nvcc --version`, `torch.cuda.is_available()` là `True`, `import triton`.

Sau đó mở `http://localhost:8000/lab`: panel "Máy" hiện GPU, terminal gõ `nvidia-smi` thấy GPU.

## Chế độ phát triển

Hai chế độ, chọn theo việc đang làm:

| Việc | Cách |
|---|---|
| Viết nội dung | Sửa file trong `content/` từ editor bất kỳ; tải lại trang là thấy (backend đọc lại file mỗi request) |
| Sửa backend | Chạy backend trực tiếp trong venv của WSL (`make dev`), trỏ `LAB_*` tới thư mục repo; `./container/lab.sh build && ./container/lab.sh restart` để đưa thay đổi vào lab |
| Sửa frontend | `npm run dev` (Vite) trên WSL; proxy `/api` và `/api/terminal` về backend; chỉ build lại khi cần phát hành |

Khi chạy backend **ngoài** container (chế độ phát triển), bài tập sẽ chạy trên máy WSL chứ không trong lab; chỉ dùng chế độ này để dev giao diện và logic, không để làm bài thật.

## Giới hạn đã biết (cần kiểm tra trước khi hứa hẹn)

- **Profiler trên WSL2:** Nsight Systems/Compute và một số bộ đếm phần cứng có thể bị hạn chế trên WSL2 so với Linux thật. Kiểm tra tài liệu NVIDIA cho phiên bản đang dùng. Phương án dự phòng luôn có: `torch.profiler`, CUDA events, `nvidia-smi dmon`.
- **Multi-GPU / NVLink:** chỉ có ý nghĩa nếu máy có nhiều GPU; bài về tensor parallel cần thiết kế để chạy được (chậm, minh họa) trên 1 GPU hoặc thuần lý thuyết.
- **Dung lượng:** image CUDA devel + PyTorch nặng nhiều GB; dành chỗ ổ đĩa cho image và cache model.
- **Đồng hồ GPU và độ ổn định benchmark:** WSL2 cộng thêm tiến trình Windows khác làm số đo nhiễu hơn Linux thuần. Bài benchmark vì vậy chấm theo **tỉ lệ**, không theo số tuyệt đối (xem [03](03-content-model.md)).
