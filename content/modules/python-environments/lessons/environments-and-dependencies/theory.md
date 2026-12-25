# Môi trường và phụ thuộc

Một dự án ML phụ thuộc vào vài chục gói trực tiếp và vài trăm gói gián tiếp, mỗi gói có phiên bản riêng, một số gói chứa hàng trăm MB mã máy biên dịch sẵn cho đúng một phiên bản Python, một hệ điều hành và một phiên bản CUDA. "Chạy được trên máy tôi" không phải là điều tự nhiên: nó đến từ ba thứ bài này đi qua. **Môi trường ảo** cô lập các gói của từng dự án. **Đặc tả phiên bản và bộ giải phụ thuộc** chọn một tổ hợp phiên bản tương thích. **Lock file** ghi lại tổ hợp đó để dựng lại y hệt ở máy khác.

## Môi trường ảo là gì

Một Python "cài" gói bằng cách đặt chúng vào thư mục `site-packages` của nó. Nếu mọi dự án dùng chung một Python hệ thống, dự án A cần `numpy<2` và dự án B cần `numpy>=2` không thể sống chung, và cập nhật gói cho dự án này có thể làm hỏng dự án kia, hay hỏng cả công cụ của hệ điều hành viết bằng Python. **Môi trường ảo** (virtual environment, venv) là một thư mục có `site-packages` riêng, dùng chung trình thông dịch với một Python gốc. Bên trong `python -m venv .venv`:

```text
.venv/
├── pyvenv.cfg                 # home = thư mục của Python gốc; include-system-site-packages = false
├── bin/
│   ├── python -> python3.12   # symlink tới trình thông dịch gốc
│   ├── pip
│   └── activate               # script cho shell
└── lib/python3.12/site-packages/
```

Không có gì ma thuật. Khi khởi động, Python tìm `pyvenv.cfg` ở thư mục cha của file chạy (`.venv/bin/python` → `.venv/pyvenv.cfg`; nó không lần theo symlink), nên đặt `sys.prefix` thành `.venv` và dùng `site-packages` của `.venv` thay cho của Python gốc. Thư viện chuẩn vẫn lấy từ Python gốc (`sys.base_prefix`). Một cách kiểm tra đang ở trong venv: `sys.prefix != sys.base_prefix`.

`source .venv/bin/activate` cũng không làm gì sâu xa: nó đặt `.venv/bin` lên đầu `PATH` (mục 0.1, bài 3), đặt biến `VIRTUAL_ENV` và đổi dấu nhắc. Vì vậy bạn **không cần** activate: `.venv/bin/python train.py` dùng đúng môi trường đó, và đây là cách nên dùng trong script, cron, Containerfile, nơi không có shell tương tác. Ngược lại, activate xong mà gọi một đường dẫn tuyệt đối khác (`/usr/bin/python3`) thì bạn đang ở ngoài venv.

:::question venv-mechanics

### `pip` nào, `python` nào

Lỗi kinh điển: `pip install torch` báo thành công, `python -c "import torch"` báo `ModuleNotFoundError`. Lệnh `pip` và lệnh `python` là hai file khác nhau tìm thấy qua `PATH`, và có thể thuộc hai Python khác nhau. Luôn cài bằng **`python -m pip install ...`**: chạy pip **của chính** Python mà bạn sẽ dùng. Khi nghi ngờ:

```bash
which -a python python3 pip      # mọi bản tìm thấy theo PATH, theo thứ tự
python -c "import sys; print(sys.executable, sys.prefix)"
python -m pip --version          # in cả đường dẫn site-packages mà pip này cài vào
python -c "import torch; print(torch.__file__)"
```

Trong Jupyter, kernel là một tiến trình Python riêng, có thể khác Python của terminal. `%pip install x` cài vào môi trường **của kernel**; `!pip install x` chạy lệnh `pip` đầu tiên trên `PATH`, có thể là của môi trường khác.

### Python hệ thống và PEP 668

Trên Ubuntu 23.04 trở đi (và Debian 12, Fedora), `pip install` vào Python hệ thống báo `error: externally-managed-environment`. Đó là **PEP 668**: Python hệ thống thuộc về trình quản lý gói của distro (`apt`), và pip ghi vào đó có thể làm hỏng công cụ của hệ điều hành. Câu trả lời đúng gần như luôn là một venv, **không phải** `--break-system-packages`.

### Môi trường trong Lab

Lab có một venv duy nhất ở `/opt/venv`, chứa PyTorch, NumPy, pytest và các gói của server; nó đứng đầu `PATH` nên `python` trong terminal là Python của venv đó. Nó thuộc root, nên bạn không cài thêm gói vào đó được, và không thể vô tình làm hỏng server.

Venv **không lồng nhau được**: `python -m venv` luôn tạo venv mới từ **Python gốc** (`home` trong `pyvenv.cfg` là `/usr/bin`), kể cả khi bạn gọi nó bằng Python của một venv khác. Cờ `--system-site-packages` vì thế chỉ cho thấy gói của Python hệ thống, **không** thấy PyTorch trong `/opt/venv`. Muốn một venv riêng mà vẫn dùng PyTorch đã cài sẵn, thêm `site-packages` của `/opt/venv` bằng một file `.pth`: mỗi dòng của file `.pth` trong `site-packages` là một thư mục được nối vào **cuối** `sys.path`, nên gói cài trong venv của bạn vẫn được ưu tiên:

```bash
cd /workspace
python -m venv .venv
echo /opt/venv/lib/python3.12/site-packages > .venv/lib/python3.12/site-packages/lab-base.pth
.venv/bin/python -m pip install einops        # only einops goes into .venv
.venv/bin/python -c "import torch, einops"    # both import
```

Dùng cách này khi gói nặng (PyTorch, 2+ GB) đã có sẵn và bạn chỉ thêm vài gói nhỏ; dự án thật thì nên có venv đầy đủ của riêng nó.

## Phiên bản và đặc tả phiên bản

Phiên bản Python tuân theo **PEP 440**. Phần chính là các số cách nhau bởi dấu chấm (**release segment**), so sánh theo từng số, và số 0 ở cuối không làm đổi giá trị: `1.10 > 1.9` (so số, không so chuỗi), `2.0 == 2.0.0`. Thêm vào đó có bản thử nghiệm (`2.1.0rc1`, `b2`, `a1`, đứng **trước** `2.1.0`), bản sửa đóng gói (`.post1`), bản phát triển (`.dev0`), và **nhãn cục bộ** sau dấu `+` (`2.5.1+cu124`), thứ mà PyTorch dùng để đánh dấu bản build cho CUDA 12.4.

Một **đặc tả** (specifier) là một hay nhiều điều kiện, cách nhau bởi dấu phẩy, **tất cả** phải đúng:

| Đặc tả | Nghĩa | Ví dụ khớp | Không khớp |
|---|---|---|---|
| `==2.1.0` | Đúng bản đó (nhãn `+...` của ứng viên được bỏ qua) | `2.1`, `2.1.0+cu124` | `2.1.1` |
| `==2.*` | Tiền tố | `2.0`, `2.9.3` | `3.0` |
| `!=2.1.0` | Khác | `2.1.1` | `2.1` |
| `>=1.26,<2` | Khoảng | `1.26.4` | `2.0.0` |
| `~=2.2` | "Tương thích": `>=2.2, ==2.*` | `2.9` | `3.0`, `2.1` |
| `~=1.4.5` | `>=1.4.5, ==1.4.*` | `1.4.9` | `1.5` |

Chú ý `~=` bỏ **số cuối** để tạo tiền tố, nên `~=2.2` và `~=2.2.0` khác nhau rất nhiều. Bản thử nghiệm bị bỏ qua mặc định: pip không chọn `2.1.0rc1` cho `>=2.0` trừ khi bạn thêm `--pre`, ghi rõ một bản thử nghiệm trong đặc tả, hoặc không có bản chính thức nào thỏa đặc tả.

Một **yêu cầu** (requirement, PEP 508) ghép tên gói, **extra**, đặc tả và **điều kiện môi trường**:

```text
transformers[torch]>=4.40,<5
triton>=3.0; sys_platform == "linux"
tomli>=2; python_version < "3.11"
```

`[torch]` bật một nhóm phụ thuộc tùy chọn mà gói khai báo; phần sau `;` làm yêu cầu chỉ có hiệu lực trên một số nền tảng.

:::question specifiers

### Ghim chặt hay để lỏng

Đặc tả nằm ở hai chỗ với hai mục đích khác nhau:

- **Thư viện** (thứ người khác import, như `tinytok`) khai báo khoảng **rộng nhất mà nó thật sự chạy được** trong `dependencies`: `numpy>=1.26`. Ghim chặt `numpy==1.26.4` trong một thư viện là bắt mọi dự án dùng nó phải theo đúng bản đó, và hai thư viện ghim hai bản khác nhau thì không cài chung được.
- **Ứng dụng** (thứ bạn chạy: một job huấn luyện, server của Lab) thì cần **chính xác** từng gói, kể cả gián tiếp, để lần chạy tuần sau giống lần chạy hôm nay. Việc đó không làm bằng cách viết `==` trong `dependencies`, mà bằng lock file (mục sau).

Cận trên (`<2`) là chuyện tranh cãi. Không có nó, một bản lớn mới có thể làm hỏng bạn: khi NumPy 2.0 ra (6/2024), mọi gói có phần mở rộng C biên dịch với NumPy 1.x mà chưa build lại đều hỏng khi import với lỗi "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.0.0". Có nó, bạn chặn người dùng nâng cấp cả khi code của bạn vẫn chạy tốt. Quy tắc thực dụng: chỉ đặt cận trên khi biết chắc bản lớn tiếp theo phá vỡ bạn, còn lại để lock file của ứng dụng lo.

## Wheel và tag nền tảng

Phần lớn gói ML không phải Python thuần: NumPy, PyTorch, tokenizers chứa mã C, C++, CUDA hay Rust đã biên dịch. Mã máy đó chỉ chạy trên đúng loại máy nó được biên dịch cho, nên một gói có nhiều wheel, và tên wheel nói rõ nó dành cho đâu:

```text
numpy-2.1.3-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
└─tên┘ └bản┘ └─python─┘ └abi┘ └──────────────── platform ─────────────────┘
```

| Phần | Nghĩa |
|---|---|
| python `cp312` | CPython 3.12. `py3` là mọi Python 3 |
| abi `cp312` | Giao diện nhị phân của CPython 3.12 (mã C gọi thẳng vào nó). `abi3` là ABI ổn định, dùng được cho 3.x mới hơn; `none` là không có mã C |
| platform `manylinux_2_17_x86_64` | Linux x86-64 có glibc ≥ 2.17. Wheel ghi nhiều platform (nối bằng `.`) hợp nếu máy chấp nhận **bất kỳ** tag nào trong đó |
| khác | `macosx_11_0_arm64` (Apple Silicon), `win_amd64`, `musllinux_1_2_x86_64` (Alpine, dùng musl thay glibc), `any` (Python thuần) |

pip tính danh sách tag mà máy hiện tại chấp nhận (xem bằng `python -m pip debug --verbose`) và chọn wheel hợp nhất. Không có wheel nào hợp thì nó tải **sdist** và **build từ mã nguồn** ngay trên máy bạn: cần compiler, header, có khi cả CUDA toolkit, và có thể mất cả giờ hay hỏng với một lỗi biên dịch dài. Khi thấy pip bắt đầu "Building wheel for ...", hãy hỏi vì sao không có wheel: Python quá mới (gói chưa phát hành wheel `cp313`), kiến trúc lạ, hay distro dùng musl (image Alpine), cũng là lý do image ML hầu như luôn dựa trên Ubuntu hay Debian.

### PyTorch và CUDA

PyTorch phát hành một bản build cho mỗi phiên bản CUDA. Wheel Linux x86-64 trên PyPI đã là một bản CUDA (bản mặc định của phiên bản đó, không có nhãn `+cu…`); các bản cho CUDA khác và bản chỉ có CPU nằm trên **index riêng**:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # build cho CUDA 12.8
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu     # không GPU, nhỏ hơn nhiều
```

Phiên bản cài ra mang nhãn cục bộ, `torch.__version__ == "2.8.0+cu128"`, và `torch.version.cuda == "12.8"`. Vì `==2.8.0` bỏ qua nhãn cục bộ, lock file và `pip freeze` ghi rõ cả nhãn để không lẫn bản CPU với bản CUDA. Wheel PyTorch mang theo thư viện CUDA runtime, cuBLAS, cuDNN của nó (dưới dạng các gói `nvidia-*`), nên máy chỉ cần **driver** NVIDIA, không cần cài CUDA toolkit; bài sau nói driver và runtime ghép với nhau thế nào.

Với uv, chọn index của PyTorch ngay trong `pyproject.toml` để lock file ghi đúng bản CUDA:

```toml
[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true                    # only packages that name this index use it

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
```

`explicit = true` quan trọng: không có nó, uv tìm **mọi** gói trên index của PyTorch, nơi có bản cũ của nhiều gói phổ biến.

### Build từ mã nguồn và build isolation

Khi phải build (gói có extension CUDA như flash-attention không có wheel cho tổ hợp torch, CUDA, Python của bạn), pip làm theo PEP 517: tạo một **môi trường build tạm, cô lập**, cài vào đó những gì `[build-system] requires` khai báo, rồi gọi backend. Với extension của PyTorch, điều đó có nghĩa là build với **một bản torch khác** vừa tải về, không phải bản trong venv của bạn, và extension sinh ra có thể không khớp ABI. Cách thường dùng:

```bash
python -m pip install ninja packaging           # what the build needs, into your env
TORCH_CUDA_ARCH_LIST="8.6;8.9" MAX_JOBS=4 \
  python -m pip install flash-attn --no-build-isolation
```

`--no-build-isolation` build bằng gói đang có trong môi trường (gồm torch của bạn); `TORCH_CUDA_ARCH_LIST` chỉ biên dịch cho kiến trúc GPU bạn cần (ít kiến trúc thì build nhanh hơn nhiều); `MAX_JOBS` giới hạn số tiến trình biên dịch song song, vì mỗi tiến trình `nvcc` có thể ăn vài GB RAM và build hết lõi dễ bị OOM kill.

:::question wheel-tags

## Bộ giải phụ thuộc

Bạn yêu cầu `transformers` và `torch`; `transformers` lại cần `tokenizers`, `huggingface-hub`, `safetensors`, mỗi gói có đặc tả riêng cho các gói khác. Chọn một phiên bản cho **mọi** gói sao cho **mọi** đặc tả đều đúng là việc của **bộ giải phụ thuộc** (resolver). Đây là bài toán khó (NP-đầy đủ trong trường hợp tổng quát), nên các bộ giải dùng tìm kiếm có quay lui:

1. Lấy một gói chưa chọn phiên bản, thử phiên bản **mới nhất** thỏa mọi đặc tả đang có cho nó.
2. Thêm các phụ thuộc của phiên bản đó vào tập đặc tả. Nếu một đặc tả mới mâu thuẫn với một gói đã chọn, phiên bản này không dùng được.
3. Không còn phiên bản nào thử được cho một gói: **quay lui** (backtrack), bỏ lựa chọn gần nhất và thử phiên bản cũ hơn của nó.
4. Mọi gói đều đã chọn: xong. Quay lui hết mà không có lời giải: báo lỗi xung đột.

Ví dụ nhỏ: bạn cần `A` và `B`. `A 2.0` cần `C<2`. `B 2.0` cần `C>=2`, còn `B 1.0` cần `C>=1`. Bộ giải chọn `A 2.0`, rồi `B 2.0`, rồi không có `C` nào vừa `<2` vừa `>=2`: quay lui, thử `B 1.0`, chọn được `C 1.x`. Kết quả không phải "mới nhất của mọi thứ" mà là một tổ hợp **hợp lệ**, ưu tiên bản mới.

pip dùng resolver có quay lui từ bản 20.3 (2020); trước đó nó lặng lẽ cài những tổ hợp sai. uv dùng thuật toán PubGrub, giải thích xung đột rõ hơn và nhanh hơn nhiều. Hai hệ quả thực tế:

- Lỗi `ResolutionImpossible` (pip) hay "No solution found" (uv) là thật: hai yêu cầu của bạn mâu thuẫn. Đọc chuỗi lý do, rồi nới một đặc tả hay đổi phiên bản một gói, đừng đoán bừa.
- Cài thêm từng gói một bằng `pip install x` chỉ giải cho **x và những gì nó cần**, có thể nâng hay hạ gói đã có mà không kiểm lại toàn bộ. `python -m pip check` (hay `uv pip check`) phát hiện gói nào đang có phụ thuộc không thỏa. Ghi mọi yêu cầu vào một chỗ và giải một lần thì an toàn hơn.

:::question resolver-trace

## Lock file và tái lập môi trường

Đặc tả trong `pyproject.toml` nói "những gì chạy được"; **lock file** ghi "chính xác những gì đã được chọn": mọi gói kể cả gián tiếp, phiên bản chính xác, nguồn tải, và **hash** của từng file wheel. Cùng một lock file thì ở máy nào, tháng nào cũng ra cùng một môi trường, và hash làm cho một file bị thay trên đường tải về bị từ chối.

| Công cụ | Ghi lock | Dựng lại từ lock |
|---|---|---|
| uv | `uv lock` → `uv.lock` (dùng cho mọi nền tảng) | `uv sync --frozen` |
| pip-tools | `pip-compile --generate-hashes` → `requirements.txt` | `pip-sync` hay `pip install --require-hashes -r requirements.txt` |
| pip thuần | `pip freeze > requirements.txt` | `pip install -r requirements.txt` |

`--frozen` cài đúng như lock mà không giải lại và **không kiểm** lock có còn khớp `pyproject.toml`; `--locked` thì báo lỗi nếu lock đã lệch (dùng trong CI để bắt việc sửa pyproject mà quên `uv lock`).

`pip freeze` là cách tệ nhất: nó chụp **mọi thứ đang cài**, kể cả gói bạn cài thử rồi quên, không có hash, và chỉ đúng cho nền tảng hiện tại. Lab dùng uv: `backend/pyproject.toml` khai báo đặc tả, `backend/uv.lock` ghi lời giải, và Containerfile chạy `uv sync --frozen`.

Lock file cần được commit, cập nhật có chủ ý (`uv lock --upgrade-package torch`), và xem diff của nó như xem diff code: một dòng đổi trong lock có thể là một phiên bản CUDA khác.

Còn những thứ lock file của Python **không** ghi: phiên bản của chính Python (ghi trong `requires-python` và `.python-version`), driver GPU, thư viện hệ thống như `libgomp`. Lớp đó là việc của container, bài sau.

### conda

conda (và mamba, pixi) quản lý cả gói **không phải Python**: CUDA toolkit, MKL, compiler, thậm chí chính Python. Nó hữu ích khi cần một thư viện C mà distro không có. Cái giá là một hệ sinh thái gói riêng: trộn `pip install` vào môi trường conda có thể ghi đè file của conda mà conda không biết. Nếu dùng conda, cài mọi thứ có thể bằng conda trước, pip sau cùng; còn với PyTorch, wheel từ pip đã mang theo CUDA runtime nên venv + pip/uv là đủ cho phần lớn công việc.

:::question reproducibility

## Bài tập

Bạn sẽ viết một bộ giải phụ thuộc thu nhỏ: so sánh phiên bản theo PEP 440 (phần số), kiểm tra đặc tả (`==`, `!=`, `<`, `<=`, `>`, `>=`, `~=`, `==X.*`), và giải bằng tìm kiếm có quay lui, ưu tiên bản mới. Test so kết quả với thư viện `packaging` mà pip dùng, và với một bộ giải vét cạn trên hàng trăm chỉ mục ngẫu nhiên.

:::exercise dependency-resolver

## Tóm tắt

- Venv là một thư mục có `site-packages` riêng và `pyvenv.cfg`; activate chỉ sửa `PATH`. Gọi `.venv/bin/python` trực tiếp trong script.
- Cài bằng `python -m pip` để chắc chắn cài vào đúng Python; trong notebook dùng `%pip`. Không cài vào Python hệ thống (PEP 668).
- PEP 440: so phiên bản theo số, `2.0 == 2.0.0`, nhãn `+cu124` bị bỏ qua khi khớp `==2.0`; `~=` bỏ số cuối thành tiền tố. Thư viện khai báo khoảng rộng, ứng dụng khóa chính xác.
- Tên wheel ghi Python, ABI và platform; không có wheel hợp thì pip build từ sdist. PyTorch có index riêng cho từng bản CUDA và mang theo CUDA runtime.
- Bộ giải chọn bản mới nhất thỏa đặc tả, quay lui khi xung đột; kết quả là một tổ hợp hợp lệ, không nhất thiết mới nhất của mọi gói.
- Lock file (uv.lock, requirements có hash) ghi mọi gói, phiên bản và hash; commit nó, dựng lại bằng `uv sync --frozen`, và kiểm trong CI bằng `--locked`.
