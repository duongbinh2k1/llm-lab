# Container và GPU

Lock file ghi lại mọi gói Python, nhưng không ghi phiên bản của chính Python, của glibc, của thư viện hệ thống như `libgomp`, của compiler, hay của CUDA. Một job chạy được trên máy bạn có thể hỏng trên cluster chỉ vì một trong những thứ đó khác đi. **Container** đóng gói tất cả, từ hệ điều hành người dùng trở lên, thành một **image** có ID cố định. Bài này đi qua container thật ra là gì, image được dựng thành lớp ra sao và vì sao thứ tự lệnh trong Containerfile quyết định build mất 5 giây hay 20 phút, cách chạy container cho đúng, rồi chồng GPU: driver, CUDA, PyTorch ghép với nhau thế nào. Chính Lab bạn đang dùng là một container, nên ví dụ lấy từ `container/Containerfile` của nó.

## Container không phải máy ảo

Máy ảo giả lập cả phần cứng và chạy một nhân (kernel) riêng. Container thì chỉ là **một tiến trình bình thường** trên nhân của máy chủ, được nhân cho một **góc nhìn riêng** về hệ thống:

- **Namespace** cô lập những gì tiến trình thấy: `pid` (bên trong, tiến trình đầu tiên là PID 1 và không thấy tiến trình nào của máy chủ), `mount` (một cây thư mục riêng, gốc là file của image), `net` (card mạng và cổng riêng), `user` (uid riêng: root bên trong có thể là một người dùng thường bên ngoài), `uts` (hostname riêng).
- **cgroup** giới hạn những gì nó dùng: RAM, CPU, số tiến trình. Vượt giới hạn RAM thì nhân giết tiến trình (OOM kill, mã thoát 137 như bài trước).

Vì dùng chung nhân, container khởi động trong vài trăm mili giây và không tốn RAM cho một hệ điều hành thứ hai. Cũng vì thế mà **driver nhân** (như driver GPU) không nằm trong container: nó thuộc về máy chủ, và mục GPU bên dưới xoay quanh chuyện này. Trên Windows, Lab chạy trong WSL2, tức một máy ảo Linux nhẹ do Windows quản lý; container của Lab chạy trên nhân Linux của máy ảo đó.

**Podman** (Lab dùng) và **Docker** dùng chung định dạng image (chuẩn OCI) và gần như cùng câu lệnh. Khác biệt chính là Podman chạy **rootless** mặc định: không cần một dịch vụ chạy bằng root, và root trong container được ánh xạ về uid của bạn trên máy chủ.

:::question container-vs-vm

## Image là một chồng lớp

Một image gồm một **cấu hình** (biến môi trường, người dùng, lệnh mặc định, thư mục làm việc) và một chồng **lớp** (layer), mỗi lớp là một bản ghi những file được thêm, sửa, xóa so với lớp dưới. Khi chạy, các lớp được xếp chồng thành một cây thư mục duy nhất (overlay filesystem), cộng một lớp ghi được ở trên cùng dành riêng cho container đó; xóa container là mất lớp ghi đó, nên dữ liệu cần giữ phải nằm ở **bind mount** hay **volume** (mục chạy container).

Mỗi lớp và mỗi image được định danh bằng SHA-256 của nội dung, đúng ý tưởng của kho đối tượng Git: hai image dùng chung lớp CUDA 2 GB chỉ lưu lớp đó một lần, và `nvidia/cuda@sha256:…` luôn chỉ đúng một nội dung. Còn **tag** như `nvidia/cuda:13.2.1-devel-ubuntu24.04` chỉ là một con trỏ có thể được dời sang image khác (khi có bản vá bảo mật chẳng hạn), giống một nhánh Git. Đừng dùng tag `latest` trong Containerfile: hôm nay và tháng sau nó có thể là hai hệ điều hành khác nhau. Ghi rõ phiên bản, hoặc ghi digest khi cần dựng lại y hệt từng byte.

## Containerfile và build cache

Containerfile (Docker gọi là Dockerfile, cùng cú pháp) là danh sách lệnh dựng image. Phần lõi của Lab, rút gọn:

```dockerfile
# Base image: Ubuntu + CUDA toolkit
FROM docker.io/nvidia/cuda:13.2.1-devel-ubuntu24.04
# One layer; the apt index is cleaned inside it
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv git g++ \
 && rm -rf /var/lib/apt/lists/*
# The uv binary, taken from an image named "uv" earlier in the file
COPY --from=uv /uv /usr/local/bin/uv
# Only the dependency files first...
COPY backend/pyproject.toml backend/uv.lock /app/backend/
# ...so this slow step (download and install) reruns only when they change
RUN cd /app/backend && uv sync --frozen --no-install-project
# The code last: it changes the most
COPY backend/app /app/backend/app
USER lab
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
```

Trong Containerfile, `#` chỉ là chú thích khi đứng **đầu dòng**: viết chú thích ở cuối một dòng `FROM` hay `COPY` biến nó thành đối số thừa, còn ở cuối `CMD [...]` thì làm hỏng JSON và lặng lẽ chuyển sang shell form.

Mỗi `RUN`, `COPY`, `ADD` tạo một lớp; `ENV`, `USER`, `WORKDIR`, `CMD` chỉ sửa cấu hình. Điều quan trọng nhất về Containerfile là **build cache**. Với mỗi bước, trình build tính một **khóa cache** từ:

1. Khóa của bước ngay trước (nên các bước thành một **chuỗi**: một bước đổi thì mọi bước sau nó đều đổi);
2. Chính dòng lệnh;
3. Với `COPY`/`ADD`: **nội dung** (checksum) của mọi file được sao chép. Không phải thời điểm sửa file, và không phải những file khác trong thư mục.
4. Giá trị của các `ARG` đang có hiệu lực: đổi `--build-arg TORCH_VERSION=…` làm hỏng cache từ bước dùng nó trở đi (Lab tách việc cài torch thành một bước riêng chỉ phụ thuộc vào các build arg đó).

Khóa đã có trong cache thì bước được dùng lại tức thì, không chạy. Hai hệ quả:

**Thứ tự lệnh là tất cả.** Đặt thứ ít đổi lên trước, thứ hay đổi xuống sau. Nếu viết `COPY backend/ /app/backend/` rồi mới `RUN uv sync`, thì sửa một dòng code là đổi checksum của bước COPY, kéo theo chạy lại toàn bộ việc tải và cài hàng GB gói. Tách ra như trên thì sửa code chỉ chạy lại bước COPY cuối, vài giây; chỉ khi `uv.lock` đổi mới cài lại gói.

**`RUN` chỉ được nhận diện bằng chuỗi lệnh.** `RUN apt-get update` được cache mãi mãi: tuần sau build lại vẫn dùng danh sách gói cũ. `RUN pip install torch` không tải bản mới khi PyTorch phát hành. Đó là lý do `apt-get update` và `apt-get install` phải nằm **cùng một** `RUN` (tách ra thì `update` cũ được cache còn `install` mới chạy với danh sách cũ, cài phiên bản cũ hay lỗi 404), và lý do việc cài gói Python phải đi từ lock file: chuỗi lệnh `uv sync --frozen` không đổi nhưng nội dung `uv.lock` được COPY ngay trước đó thì có đổi. Muốn ép chạy lại thì `podman build --no-cache`.

:::question cache-order

### Build context và `.containerignore`

`podman build .` gửi **cả thư mục** (build context) cho trình build trước khi chạy bước nào, và `COPY . .` sao chép tất cả. Trong một repo ML, thư mục đó có thể chứa `.git` (đổi sau **mỗi** commit), `data/` hàng chục GB, checkpoint, `.venv`, `__pycache__`, file `.env` chứa key. Hậu quả: build chậm vì gửi GB dữ liệu, cache của `COPY . .` vỡ sau mỗi commit, image phình to, và bí mật nằm trong image. File `.containerignore` (Podman) hay `.dockerignore` ở gốc context loại chúng ra (Docker **chỉ** đọc `.dockerignore` và lặng lẽ bỏ qua `.containerignore`; Podman đọc `.dockerignore` khi không có `.containerignore`, nên repo dùng cả hai engine chỉ cần `.dockerignore`), với cú pháp gần giống `.gitignore` nhưng có một khác biệt dễ sai: mọi mẫu được **neo ở gốc context**. Trong `.gitignore`, `*.pem` loại file `.pem` ở mọi thư mục; trong `.containerignore` nó chỉ loại file ở gốc, nên `backend/certs/server.pem` vẫn lọt vào. Muốn khớp ở mọi cấp thì viết `**/*.pem`. `.dockerignore` của Lab (rút gọn):

```text
.git
**/node_modules
**/.venv
**/__pycache__
frontend/dist
data
workspace
**/.env*
**/*.pem
```

Quy tắc: mỗi dòng là một mẫu tính từ gốc context; `*` khớp một đoạn tên không chứa `/`, `**` khớp bất kỳ số thư mục nào; một mẫu khớp một thư mục thì loại cả thư mục đó; dòng bắt đầu bằng `!` đưa lại thứ đã loại; mẫu **khớp sau cùng** quyết định.

### Kích thước và bí mật: lớp chỉ cộng thêm

Một lớp ghi lại thay đổi so với lớp dưới, nên **xóa một file ở lớp sau không làm image nhỏ đi**: file vẫn nằm trong lớp cũ, chỉ bị che. `RUN apt-get update` rồi một `RUN rm -rf /var/lib/apt/lists/*` riêng vẫn mang theo 50 MB danh sách gói; phải xóa **trong cùng** `RUN` tạo ra chúng, như ở trên.

Với bí mật thì điều này nguy hiểm: `COPY .env .` rồi `RUN rm .env` vẫn để key trong image, ai có image là đọc được. Giá trị của `ARG` và `ENV` cũng lộ: `ENV` nằm trong cấu hình image (`podman inspect`), và `ARG` được dùng trong một `RUN` hiện ra trong `podman history`. Cần một token lúc build (tải model riêng tư chẳng hạn) thì dùng **secret mount**, chỉ tồn tại trong lúc chạy đúng một `RUN`:

```dockerfile
RUN --mount=type=secret,id=hf_token \
    HF_TOKEN="$(cat /run/secrets/hf_token)" python download.py
```

```bash
podman build --secret id=hf_token,src="$HOME/.hf_token" .
```

Hai kỹ thuật nữa: **multi-stage build** (nhiều `FROM` trong một file; stage sau chỉ `COPY --from=` đúng thứ nó cần từ stage trước, nên Node.js dùng để build frontend của Lab không có trong image cuối), và **cache mount** (`RUN --mount=type=cache,target=/root/.cache/uv uv sync …`) giữ cache tải gói giữa các lần build mà không đưa nó vào image.

:::question layer-secrets

## Chạy container

```bash
podman run --rm -it \
  --init --shm-size=2g --memory=24g \
  -v "$PWD/data:/data" \
  -p 127.0.0.1:8000:8000 \
  --device nvidia.com/gpu=all \
  localhost/llm-lab:latest
```

- **Bind mount** `-v máy_chủ:container` đưa một thư mục của máy chủ vào; dữ liệu, checkpoint, kết quả phải ghi vào đó, không vào lớp ghi của container. **Volume** (`-v tên:/đường/dẫn`) là thư mục do Podman quản lý, dùng cho cache (Lab dùng `lab-cache` cho `~/.cache` để không tải lại model Hugging Face). Trọng số model không bao giờ nên nằm trong image: image 30 GB vì một checkpoint thì kéo về chậm, mỗi lần đổi model là một image mới, và mọi lớp sau đó vỡ cache. Để model ở một volume hay bind mount và chỉ đường cho thư viện bằng biến môi trường, ví dụ `HF_HOME=/data/hf`.
- **Cổng**: `-p 8000:8000` mở cổng trên **mọi** địa chỉ mạng của máy, kể cả với mạng ngoài; `-p 127.0.0.1:8000:8000` chỉ cho chính máy này. Một Jupyter hay một server không có mật khẩu luôn đi với `127.0.0.1`.
- **Người dùng**: chạy bằng root trong container là mặc định của nhiều image nhưng không cần thiết. `USER` trong Containerfile hay `--user` khi chạy. Với Podman rootless, `--userns=keep-id` làm uid của bạn trên máy chủ trùng với uid trong container, nên file ghi vào bind mount thuộc về bạn thay vì một uid lạ; Lab làm đúng như vậy với người dùng `lab`.
- **PID 1 và tín hiệu**: tiến trình đầu tiên trong container là PID 1 của namespace, và nhân **không giao** tín hiệu có hành động mặc định cho PID 1 (chỉ những tín hiệu nó đã cài handler). Python không cài handler cho `SIGTERM`, nên `podman stop` gửi `SIGTERM`, chờ 10 giây vô ích rồi `SIGKILL`. Tiến trình PID 1 cũng phải dọn tiến trình mồ côi (zombie). `--init` đặt một tiến trình init nhỏ làm PID 1, chuyển tín hiệu cho chương trình của bạn và dọn zombie: `podman stop` dừng ngay. Nhưng "dừng ngay" là bị `SIGTERM` giết với hành động mặc định, vẫn không lưu gì. Muốn lưu checkpoint khi bị dừng (cluster cũng gửi `SIGTERM` trước khi thu hồi máy), chương trình phải tự cài handler, `signal.signal(signal.SIGTERM, handler)`, đặt một cờ để vòng lặp huấn luyện lưu và thoát ở bước kế tiếp. Ngoài ra viết `CMD` ở **exec form** (`["python", "train.py"]`) chứ không phải shell form (`CMD python train.py`, chạy qua `/bin/sh -c`, có thể để lại một shell đứng giữa không chuyển tín hiệu).
- **`/dev/shm`** mặc định chỉ 64 MB trong container. DataLoader của PyTorch với `num_workers > 0` truyền batch giữa các tiến trình qua bộ nhớ chia sẻ ở đó, và hết chỗ thì báo lỗi kiểu "Bus error" hay "unable to write to file </torch_…>". Tăng bằng `--shm-size`.
- **Giới hạn**: `--memory`, `--cpus`, `--pids-limit` chặn một job lỗi ăn hết máy. Container bị OOM kill thoát với 137; `podman inspect --format '{{.State.OOMKilled}}' tên` xác nhận.

:::question run-flags

## Chồng GPU: driver, CUDA, framework

Để `torch.matmul` chạy trên GPU, năm tầng phải khớp nhau:

| Tầng | Là gì | Nằm ở đâu |
|---|---|---|
| Phần cứng | GPU, với **compute capability** như 8.6 (RTX 30xx), 8.9 (RTX 40xx), 9.0 (H100), 12.0 (RTX 50xx) | Máy |
| Driver nhân | `nvidia.ko`; trên WSL2 là driver Windows, cấp GPU qua `/dev/dxg` | Máy chủ, **không bao giờ** trong image |
| Driver user-mode | `libcuda.so`, `nvidia-smi`, đi kèm và phải cùng phiên bản với driver nhân | Máy chủ; được **gắn vào** container khi chạy |
| CUDA runtime và thư viện | `libcudart`, cuBLAS, cuDNN, NCCL | Trong image, hoặc đi kèm wheel PyTorch |
| Framework | PyTorch, biên dịch sẵn kernel cho một danh sách kiến trúc GPU | Trong image |

Vì driver user-mode phải khớp đúng driver nhân của máy chủ, nó không được nằm sẵn trong image (image sẽ chỉ chạy trên máy có đúng phiên bản driver đó). Thay vào đó, **NVIDIA Container Toolkit** gắn các file của driver máy chủ vào container lúc chạy. Với Podman, cách gắn được mô tả bằng một file **CDI** (Container Device Interface) sinh bởi `nvidia-ctk cdi generate`, và `--device nvidia.com/gpu=all` yêu cầu dùng nó. Không có cờ đó, container không thấy GPU nào.

### Ba câu hỏi tương thích

**1. Driver có đủ mới cho CUDA runtime không?** Dòng "CUDA Version: 12.8" trên `nvidia-smi` là phiên bản CUDA **cao nhất** mà driver này hỗ trợ, không phải CUDA đã cài. Driver mới chạy được runtime cũ hơn (tương thích ngược). Driver cũ hơn runtime thì: từ CUDA 11, trong cùng một bản lớn có **tương thích bản nhỏ** (minor version compatibility): runtime 12.8 vẫn chạy được trên driver chỉ hỗ trợ tới 12.4 (driver ≥ 525 trên Linux), trừ các tính năng mới của 12.8 và việc dịch PTX mới (câu 2). Khác bản lớn (runtime 13 trên driver chỉ hỗ trợ 12) thì không chạy: `torch.cuda.is_available()` là `False` kèm cảnh báo driver quá cũ. Cách chữa là cập nhật driver trên máy chủ (với WSL2: driver Windows), hoặc dùng bản PyTorch build cho CUDA cũ hơn. Image của Lab dựa trên CUDA 13.2, nên cần driver hỗ trợ CUDA 13 (nhánh r580 trở lên); `lab.sh` cho phép build cặp image và PyTorch cũ hơn cho driver cũ.

**2. Có kernel cho GPU này không?** Mã GPU được biên dịch thành hai dạng: **cubin** (mã máy cho một kiến trúc, ghi là `sm_86`) và **PTX** (mã trung gian, ghi là `compute_86`). cubin `sm_XY` chạy được trên GPU cùng bản lớn X với bản nhỏ ≥ Y: `sm_80` chạy trên 8.6 và 8.9, nhưng không trên 9.0. PTX được driver dịch tại chỗ (JIT) cho mọi GPU có capability ≥ của nó, chậm ở lần đầu, và driver phải đủ mới để hiểu PTX đó. PyTorch ghi danh sách kiến trúc đã biên dịch trong `torch.cuda.get_arch_list()`. GPU quá mới so với bản PyTorch (ví dụ RTX 50xx, capability 12.0, với một bản PyTorch build trước khi có `sm_120`) cho lỗi kinh điển "no kernel image is available for execution on the device". Cách chữa: cài bản PyTorch có kiến trúc đó (với RTX 50xx: bản cho CUDA 12.8 trở lên).

**3. Có cần CUDA toolkit không?** Chạy PyTorch thì **không**: wheel mang theo runtime và thư viện. Cần `nvcc` và header khi **biên dịch** mã CUDA: extension C++/CUDA, `torch.utils.cpp_extension`, các gói build từ mã nguồn như flash-attention. Image `nvidia/cuda` có ba loại: `base` (chỉ runtime tối thiểu), `runtime` (thêm thư viện), `devel` (thêm `nvcc` và header). Lab dùng `devel` vì các bài CUDA sau này phải biên dịch.

### Kiểm tra từ trên xuống

Khi GPU "không chạy", đi theo thứ tự các tầng và dừng ở tầng đầu tiên hỏng:

```bash
nvidia-smi                       # 1. on the host: driver works, highest CUDA version it supports
podman run --rm --device nvidia.com/gpu=all docker.io/nvidia/cuda:13.2.1-base-ubuntu24.04 nvidia-smi
                                 # 2. a container sees the GPU through CDI
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
                                 # 3. the framework and its CUDA runtime, inside your image
python -c "import torch; print(torch.cuda.get_device_capability(), torch.cuda.get_arch_list())"
                                 # 4. a kernel for this exact GPU
```

`./container/lab.sh doctor` chạy đúng chuỗi này cho Lab. Biến `CUDA_VISIBLE_DEVICES=1` giới hạn những GPU một tiến trình thấy (và đánh số lại chúng từ 0); `CUDA_VISIBLE_DEVICES=""` giấu hết, hữu ích để thử nhánh CPU của code. Biến này chỉ có tác dụng nếu được đặt **trước** khi CUDA khởi tạo (đặt trong shell, hoặc ở đầu chương trình trước lần dùng GPU đầu tiên). Thứ tự GPU của CUDA mặc định là "nhanh nhất trước", có thể khác thứ tự của `nvidia-smi`; đặt `CUDA_DEVICE_ORDER=PCI_BUS_ID` để hai bên khớp nhau.

:::question gpu-stack

:::question gpu-errors

## Bài tập

Bạn sẽ viết một trình mô phỏng build cache: lọc build context theo `.containerignore` (gồm `*`, `**`, thư mục, `!`), rồi tính khóa cache của từng bước theo đúng các nguyên tắc ở trên. `run.py` dùng nó để so hai cách viết Containerfile cho cùng một dự án: sửa một dòng code thì mỗi cách phải chạy lại những bước nào.

:::exercise layer-cache

## Tóm tắt

- Container là một tiến trình trên nhân của máy chủ, cô lập bằng namespace và giới hạn bằng cgroup; driver nhân luôn thuộc máy chủ.
- Image là chồng lớp định danh bằng hash nội dung; tag là con trỏ có thể dời, digest thì không. Không dùng `latest`.
- Khóa cache của một bước = khóa bước trước + dòng lệnh + (với COPY) nội dung file. Đặt thứ ít đổi lên trước: lock file, cài gói, rồi mới tới code. `RUN` chỉ được nhận diện bằng chuỗi lệnh.
- `.containerignore` giữ `.git`, dữ liệu, venv, bí mật khỏi context. Lớp chỉ cộng thêm: dọn trong cùng `RUN`, không COPY bí mật, dùng secret mount.
- Chạy với `--init`, `CMD` dạng exec, `--shm-size` cho DataLoader, giới hạn RAM, cổng trên `127.0.0.1`, dữ liệu trong bind mount, người dùng thường.
- GPU: driver máy chủ phải hỗ trợ bản CUDA của runtime (cùng bản lớn thì có tương thích bản nhỏ), PyTorch phải có cubin hay PTX cho capability của GPU, và chỉ cần CUDA toolkit khi biên dịch. Kiểm tra từ `nvidia-smi` trên máy chủ xuống tới `torch.cuda.get_arch_list()`.
