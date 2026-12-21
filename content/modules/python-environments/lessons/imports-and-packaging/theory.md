# Import và đóng gói

`python train.py` chạy tốt, nhưng `python -m project.train` báo `ModuleNotFoundError`. Notebook import được `utils`, script ở thư mục khác thì không. Thêm một file tên `tokenize.py` vào dự án và cả thư viện chuẩn bắt đầu hỏng theo những cách khó hiểu. Những lỗi này không ngẫu nhiên: chúng đều đến từ một thuật toán tìm module ngắn và rõ ràng. Bài này đi qua thuật toán đó, rồi từ một thư mục code tới một package cài được, có phiên bản và lệnh chạy riêng.

## Module, package và `sys.modules`

- **Module** là một file `.py` (hoặc một thư viện C mở rộng như `_C.cpython-312-x86_64-linux-gnu.so` của PyTorch). Tên module là tên file bỏ đuôi.
- **Package** là một thư mục chứa module, có thể lồng nhau: `torch.nn.functional` là module `functional` trong package `nn` trong package `torch`. Thư mục có file `__init__.py` là **package thường** (regular package); file đó chạy khi package được import. Thư mục không có `__init__.py` vẫn import được, dưới dạng **namespace package**, một tính năng dành cho việc chia một package qua nhiều thư mục. Với code của bạn, luôn đặt `__init__.py`: namespace package làm lỗi gõ sai đường dẫn thành một package rỗng âm thầm thay vì một lỗi rõ ràng.

Khi chạy `import tinytok.vocab`, Python làm theo thứ tự:

1. Nhìn vào **`sys.modules`**, một dict từ tên module tới đối tượng module đã nạp. Có rồi thì trả về ngay. Đó là lý do code ở cấp cao nhất của một module **chỉ chạy một lần** mỗi tiến trình, dù bị import ở 50 chỗ.
2. Chưa có: import package cha trước (`tinytok`, chạy `tinytok/__init__.py`), rồi tìm `vocab` bên trong nó.
3. Tạo đối tượng module, **đặt nó vào `sys.modules` trước khi chạy code của nó**, rồi chạy code của file từ trên xuống.
4. Gán tên `tinytok` vào namespace của nơi gọi import.

Bước 3 có một hệ quả quan trọng ở phần import vòng bên dưới.

:::question module-runs-once

## Python tìm module ở đâu: `sys.path`

Module cấp cao nhất (như `tinytok`, `numpy`) được tìm trong danh sách thư mục **`sys.path`**, theo thứ tự, và **thắng ở chỗ tìm thấy đầu tiên**. Danh sách đó được dựng lúc khởi động:

1. **Phần tử đầu tiên phụ thuộc cách bạn chạy Python**:

   | Cách chạy | `sys.path[0]` |
   |---|---|
   | `python path/to/script.py` | Thư mục **chứa script** (`path/to/`), không phải thư mục hiện tại |
   | `python -m pkg.mod` | **Thư mục hiện tại** |
   | `python -c "..."`, REPL, Jupyter | Thư mục hiện tại (chuỗi rỗng `''`) |
   | thêm `-P` hoặc `PYTHONSAFEPATH=1` (3.11+) | Không thêm phần tử nào |

2. Các thư mục trong biến môi trường `PYTHONPATH`.
3. Thư viện chuẩn.
4. `site-packages` của môi trường đang dùng: nơi `pip install` đặt các gói (bài sau).

Bảng ở bước 1 giải thích phần lớn lỗi import của người mới. Với cấu trúc:

```text
project/
├── train.py              # import utils
└── utils.py
```

`python train.py` chạy được từ bất kỳ đâu, vì thư mục của script là `project/`. Nhưng với `project/scripts/train.py` cần `import utils` ở `project/`, `python scripts/train.py` hỏng (`sys.path[0]` là `project/scripts/`), dù bạn đang đứng ở `project/`. Còn notebook thì dùng thư mục hiện tại, nên một import chạy trong notebook có thể hỏng trong script và ngược lại. Cách chữa **không phải** là rắc `sys.path.append(...)` vào đầu file, mà là biến code thành một package và chạy bằng `-m` hoặc cài nó (mục sau).

:::question sys-path-zero

### Đặt tên trùng thư viện chuẩn

Vì thư mục của script đứng **trước** thư viện chuẩn trong `sys.path`, một file tên `random.py`, `json.py`, `tokenize.py`, `queue.py` đặt cạnh script sẽ **che** module cùng tên của thư viện chuẩn. `import random` nạp file của bạn. Tệ hơn, những module của thư viện chuẩn có import `random` hay `tokenize` (và PyTorch, transformers import rất nhiều thứ) cũng nhận phải file của bạn, và lỗi hiện ra ở một chỗ không liên quan gì. Cách kiểm tra nhanh: `python -c "import random; print(random.__file__)"`. (Không phải module nào cũng che được: module dựng sẵn trong trình thông dịch như `sys`, và những module đã được nạp lúc khởi động như `os`, đã nằm trong `sys.modules` trước khi script chạy, nên `os.py` của bạn không có tác dụng. Đừng vì thế mà yên tâm: đa số thư viện chuẩn và mọi gói bên thứ ba đều che được.) Quy tắc: không đặt tên module trùng thư viện chuẩn hay trùng gói bạn dùng (`torch.py`, `datasets.py`, `transformers.py` là những cái tên bẫy phổ biến trong repo ML).

:::question shadowing

## Import tuyệt đối, tương đối và `python -m`

Trong package `tinytok`, file `cli.py` có ba cách nhắc tới `vocab.py`:

| Cách viết | Hoạt động khi |
|---|---|
| `from tinytok.vocab import encode` (tuyệt đối) | `tinytok` tìm thấy được qua `sys.path`: chạy bằng `-m` từ thư mục cha, hoặc package đã được cài |
| `from .vocab import encode` (tương đối) | File được nạp **như một phần của package**, tức qua import hay `-m`. Chạy thẳng `python tinytok/cli.py` thì báo "attempted relative import with no known parent package" |
| `from vocab import encode` | Chỉ khi thư mục `tinytok/` nằm trong `sys.path`, tức khi chạy thẳng `python tinytok/cli.py`. Chạy bằng `-m` hay import từ chỗ khác thì hỏng |

Cách thứ ba là cái bẫy: nó chạy được đúng lúc bạn thử, và hỏng khi người khác dùng. Hai cách đầu đều đúng; nhiều dự án chọn tuyệt đối cho dễ đọc. Và chạy module trong package bằng `python -m tinytok.cli` thay vì đường dẫn file: `-m` nạp nó như một phần của package, với `__name__ == "__main__"`.

`if __name__ == "__main__":` nghĩa là "chỉ chạy đoạn này khi file được chạy trực tiếp, không khi bị import". Module nào cũng nên tách phần định nghĩa (hàm, lớp) khỏi phần hành động (đọc tham số, chạy huấn luyện), để import nó không gây tác dụng phụ. Điều này còn bắt buộc với `multiprocessing` và DataLoader nhiều worker ở chế độ `spawn` (mặc định trên macOS và Windows) hay `forkserver` (mặc định trên Linux từ Python 3.14): mỗi worker import lại script chính, và nếu việc huấn luyện nằm ở cấp cao nhất thì mỗi worker lại bắt đầu một lần huấn luyện.

:::question relative-import

## Import vòng

`tinytok/__init__.py` import `vocab` để đưa `encode` ra ngoài; `vocab.py` lại import `__version__` từ `tinytok`:

```python
# tinytok/__init__.py
from tinytok.vocab import decode, encode
__version__ = "0.1.0"

# tinytok/vocab.py
from tinytok import __version__
```

Lần theo các bước import: `import tinytok` đặt module `tinytok` (còn rỗng) vào `sys.modules`, bắt đầu chạy `__init__.py`; dòng đầu import `tinytok.vocab`; `vocab.py` chạy, xin `__version__` từ `tinytok`, tìm thấy `tinytok` trong `sys.modules` nhưng module đó mới chạy tới dòng đầu, chưa có `__version__`:

```text
ImportError: cannot import name '__version__' from partially initialized module 'tinytok'
(most likely due to a circular import)
```

Các cách gỡ, từ tốt tới tạm:

1. **Sửa hướng phụ thuộc.** Module cấp thấp (`vocab`) không nên import từ `__init__` của package; đưa thứ dùng chung (`__version__`, hằng số, kiểu dữ liệu) vào một module riêng không import gì của package, ví dụ `tinytok/_version.py`, và cả `__init__` lẫn `vocab` cùng import từ đó.
2. Đổi thứ tự trong `__init__.py` (định nghĩa `__version__` trước khi import `vocab`). Chạy được, nhưng mong manh: ai đó sắp xếp lại import (công cụ format làm việc này tự động) là hỏng lại.
3. Import bên trong hàm, chỉ khi cần. Dùng được khi phá vòng là không thể, và để trì hoãn import nặng (`import torch` mất cả giây).

:::question circular-import

## Tác dụng phụ khi import và file dữ liệu

Hai lỗi phổ biến trong code ML:

**Đọc file theo thư mục hiện tại.** `open("tinytok/data/vocab.txt")` là đường dẫn tương đối, tính từ **thư mục hiện tại của tiến trình** (bài tiến trình), không phải từ file code. Nó chạy khi bạn đứng ở gốc repo và hỏng ở mọi chỗ khác: trong job chạy từ thư mục khác, trong test, khi package đã được cài vào `site-packages`. Tìm file đi kèm package theo vị trí của module:

```python
from importlib.resources import files
from pathlib import Path

text = files("tinytok").joinpath("data/vocab.txt").read_text(encoding="utf-8")   # cách chuẩn
text = (Path(__file__).parent / "data" / "vocab.txt").read_text(encoding="utf-8")  # cũng được với package thường
```

`importlib.resources` còn chạy được cả khi package nằm trong một file zip.

**Làm việc nặng hay in ra khi import.** Nạp một vocab 50 MB, kết nối tới cơ sở dữ liệu, hay `print("loaded!")` ở cấp cao nhất của module: mọi nơi import module đó trả giá, kể cả `--help` của CLI và mọi test. In ra stdout khi import còn làm bẩn đầu ra của chương trình dùng nó (bài luồng dữ liệu: stdout là kết quả). Hãy nạp **lười** (lazy) khi lần đầu cần, ví dụ bằng `functools.cache`:

```python
from functools import cache

@cache
def load_vocab() -> dict[str, int]:
    words = files("tinytok").joinpath("data/vocab.txt").read_text(encoding="utf-8").split()
    return {word: index for index, word in enumerate(words)}
```

## Từ thư mục code tới package cài được

Để `import tinytok` chạy ở mọi nơi mà không cần đứng đúng thư mục hay sửa `PYTHONPATH`, hãy **cài** nó vào môi trường. Thông tin để cài nằm trong `pyproject.toml` ở gốc repo:

```toml
[project]
name = "tinytok"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26"]

[project.scripts]
tinytok = "tinytok.cli:main"            # cài xong có lệnh `tinytok` gọi hàm main

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- `[project]`: tên, phiên bản, phiên bản Python hỗ trợ, phụ thuộc (theo chuẩn PEP 621, công cụ nào cũng đọc được).
- `[build-system]`: **build backend** biến cây mã nguồn thành gói cài được (hatchling, setuptools, flit, hay `uv_build` của uv). pip hay uv chỉ là **frontend**: chúng gọi backend.
- `[project.scripts]`: **entry point**. Khi cài, Python sinh một file chạy được tên `tinytok` trong thư mục `bin/` của môi trường, gọi `tinytok.cli:main`.

Gói được phân phối dưới hai dạng:

| Dạng | Là gì | Cài thì |
|---|---|---|
| **sdist** (`tinytok-0.1.0.tar.gz`) | Mã nguồn + `pyproject.toml` | Phải build trên máy cài (với gói có C/C++/CUDA: cần compiler, header, có khi cả giờ) |
| **wheel** (`tinytok-0.1.0-py3-none-any.whl`) | File zip đã build sẵn, giải nén thẳng vào `site-packages` | Nhanh, không cần compiler; bài sau đọc tên của nó |

Khi đang phát triển, cài ở **chế độ editable**: `pip install -e .` hoặc `uv pip install -e .` (uv `sync` tự làm điều này với dự án của bạn). Gói được "cài" bằng một con trỏ về thư mục mã nguồn của bạn, nên sửa code là có hiệu lực ngay mà không cần cài lại; chỉ cần cài lại khi đổi `pyproject.toml` (thêm phụ thuộc, thêm entry point).

### Bố cục `src/`

Đặt package trong thư mục `src/` (`src/tinytok/...`) thay vì ngay ở gốc repo là một quy ước đáng theo. Với package ở gốc, chạy `python -m pytest` hay Python từ gốc repo sẽ import **bản trong thư mục** (vì thư mục hiện tại đứng đầu `sys.path`), không phải bản đã cài, kể cả khi bạn đã cài một wheel vào môi trường. Với `src/`, thư mục `src/` không nằm trên `sys.path`, nên chỉ bản đã **cài** là import được: không còn chuyện import nhầm bản trong repo. Lưu ý giới hạn: bản cài editable vẫn trỏ về `src/`, nên nó thấy mọi file trong đó, kể cả file mà wheel quên đóng gói. Muốn bắt lỗi đóng gói (thiếu file dữ liệu, quên khai báo phụ thuộc) thì trong CI hãy build wheel (`uv build`) rồi chạy test trên bản cài từ wheel đó (hoặc `uv sync --no-editable`). Chính backend của Lab cũng là một package (`app`), cài editable vào `backend/.venv`.

:::question packaging-pieces

:::question src-layout

## Bài tập

Tác giả của package `tinytok` dưới đây chỉ từng thử nó trong trình soạn thảo, và mọi cách người dùng chạy nó đều hỏng. Nó có bốn lỗi của bài: import vòng, import chỉ đúng khi chạy thẳng file, đọc file dữ liệu theo thư mục hiện tại, và in ra khi bị import. Test chạy `python -m tinytok.cli` và `import tinytok` từ một thư mục khác, như người dùng thật.

:::exercise debug-package-imports

## Tóm tắt

- Import tra `sys.modules` trước (code cấp cao nhất của module chạy một lần), rồi tìm theo `sys.path`, thắng ở chỗ thấy đầu tiên.
- `sys.path[0]` là thư mục của script khi chạy `python file.py`, là thư mục hiện tại khi chạy `-m`, `-c`, REPL. File trùng tên thư viện chuẩn che mất nó.
- Dùng import tuyệt đối hoặc tương đối và chạy bằng `python -m pkg.mod`; tránh `from sibling import x` và `sys.path.append`.
- Import vòng: module được đặt vào `sys.modules` trước khi chạy xong, nên vòng import thấy một module dở dang. Sửa hướng phụ thuộc.
- Tìm file dữ liệu bằng `importlib.resources` hay `Path(__file__)`, không theo thư mục hiện tại; không làm việc nặng hay in ra khi import.
- `pyproject.toml` khai báo tên, phiên bản, phụ thuộc, entry point và build backend; cài editable khi phát triển; ưu tiên bố cục `src/`.
