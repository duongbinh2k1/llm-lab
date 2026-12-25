# 05. Thực thi code và bảo mật

Trang này chạy code tùy ý do chính người học viết. Hiểu rõ ranh giới an toàn nằm ở đâu quan trọng hơn mọi chi tiết cài đặt.

## Mô hình đe dọa

| Nguy cơ | Mức độ | Cách xử lý |
|---|---|---|
| Code bài tập lỡ tay treo máy (vòng lặp vô hạn, ăn RAM) | **Thực tế, hay gặp** | Timeout cứng, giới hạn CPU/file, container giới hạn tài nguyên |
| Code bài tập xóa nhầm file | Có thể | Mỗi lần chạy trong thư mục tạm riêng; container chỉ mount những thư mục cần thiết |
| Trang web ngoài (mở trong cùng trình duyệt) gọi vào `localhost:8000` để chạy code | **Nghiêm trọng nếu bỏ sót** | Middleware kiểm tra `Host` và `Origin`; chỉ publish cổng trên `127.0.0.1` |
| Người khác trong mạng LAN truy cập | Nghiêm trọng | Chỉ bind `127.0.0.1` |
| Kẻ xấu chủ động thoát sandbox | Ngoài phạm vi | Không phải mục tiêu: chỉ chạy code của chính chủ |

Kết luận thiết kế: **ranh giới an toàn là container Podman rootless**, không phải tiến trình con. Các giới hạn trong code chỉ để giữ lab khỏi bị treo.

## Vòng đời một lần chạy

```
1. workspace(base=runs_dir, starter, user_files[, tests])   # tạo thư mục tạm run-XXXX
2. runner.run(...) hoặc runner.test(...)                    # chạy trong thư mục đó
3. xóa thư mục tạm (luôn luôn, kể cả khi lỗi)
```

- Thư mục tạm nằm trong `workspace/.runs/`, tên ngẫu nhiên.
- `safe_join` từ chối đường dẫn tuyệt đối và `..` khi ghi file; mỗi file tối đa 512 KB.
- Chỉ những file khai báo trong `files:` của bài tập mới được người học ghi đè; file khác bị từ chối (422).

## Giới hạn tiến trình

Áp dụng cho mọi lần chạy (qua `execution/process.py`):

| Giới hạn | Giá trị |
|---|---|
| Thời gian thực (wall clock) | `timeout_s` của bài, mặc định 20 giây; quá hạn thì `SIGKILL` cả nhóm tiến trình |
| Thời gian CPU | `timeout_s * 4 + 10` giây (`RLIMIT_CPU`) |
| Kích thước file tạo ra | 200 MB (`RLIMIT_FSIZE`) |
| Core dump | tắt |
| stdout/stderr | cắt ở 60.000 ký tự, kèm dòng "[output truncated]" |
| stdin | đóng (`/dev/null`) |

Tiến trình chạy trong session riêng (`setsid`) để diệt gọn cả cây tiến trình con. Các `rlimit` được đặt bởi một shim Python nhỏ (đặt giới hạn rồi `exec` chương trình thật), không dùng `preexec_fn`, vì `preexec_fn` không an toàn trong server đa luồng.

Giới hạn theo nhóm tiến trình có một lỗ hổng đã biết: code tự gọi `setsid()` (daemon hóa) sẽ thoát khỏi nhóm và sống sót sau timeout. Đây là lý do `--pids-limit` và `--init` của container ([07](07-lab-environment.md)) là **bắt buộc**, và vì sao không nên chạy bài thật bằng backend ngoài container. Tương tự, `RLIMIT_FSIZE` giới hạn từng file chứ không giới hạn tổng dung lượng; thư mục chạy luôn bị xóa sau mỗi lần chạy.

Request bị giới hạn kích thước ngay ở `api/schemas.py`: tối đa 32 file, mỗi file hoặc mỗi đoạn code 512 KB ký tự, ghi chú 100.000 ký tự, và mọi chuỗi phải là Unicode hợp lệ (JSON cho phép surrogate lẻ như `"\ud800"`, sẽ làm hỏng việc ghi file); sai thì trả 422.

Số lần chạy đồng thời (Run, Check, scratch) bị giới hạn bởi `LAB_MAX_CONCURRENT_RUNS` (mặc định 2); request vượt quá sẽ chờ lượt. Giới hạn **RAM và số tiến trình** được áp ở cấp container (xem [07](07-lab-environment.md)), vì `setrlimit` trên bộ nhớ không đáng tin với PyTorch/CUDA. GPU thì **không** bị giới hạn: container chỉ chọn card nào được thấy, còn VRAM và mức tải của card đó là của mọi tiến trình trong lab (xem [07](07-lab-environment.md), "GPU không bị chia").

## Runner

Giao diện (`execution/base.py`):

```python
class Runner(Protocol):
    name: str
    def run(self, workdir, entry, options) -> ProcessResult: ...
    def test(self, workdir, test_entry, options) -> CheckReport: ...
```

| Runner | Run | Test |
|---|---|---|
| `python` | `python <entry>` | `python -m pytest -q --junitxml=... <test_entry hoặc tests>`; đọc JUnit XML ra từng test case |
| `cpp` | `g++ -std=c++20 -O2 -pthread -I. <flags> <entry> -o program` rồi chạy | biên dịch `test_entry` (mặc định `tests/test_main.cpp`), chạy, đọc các dòng `[PASS]`/`[FAIL]` |
| `cuda` | `nvcc -std=c++20 -O2 -arch=native -I. <flags> <entry> -o program` rồi chạy | như `cpp`, mặc định `tests/test_main.cu` |

Một bài **pass** khi: có ít nhất một test, mọi test pass, tiến trình không timeout. "Không có test nào" là **fail**, để lỗi cú pháp trong file test không bị tính nhầm là pass. Với C++ và CUDA, chương trình test crash hay thoát với mã khác 0 cũng là **fail** (thêm một kết quả `test program exit` báo tín hiệu hay mã thoát), kể cả khi nó đã in vài dòng `[PASS]` trước khi dừng.

Biên dịch có timeout tối thiểu, 30 giây với C++ và 60 giây với CUDA (biên dịch template nặng có thể lâu hơn timeout chạy). Hai runner này là lớp con của `CompiledRunner` (`execution/compiled_runner.py`), chỉ khác tên, cờ biên dịch, file test mặc định và timeout đó. Thiếu trình biên dịch là lỗi build nêu tên nó. `-arch=native` sinh mã cho đúng GPU đang có.

### Hợp đồng với tác giả bài tập

- Test Python dùng `import` trực tiếp file người học (cùng thư mục gốc workspace); đặt `conftest.py` trong `tests/` nếu cần chỉnh `sys.path`.
- Test C++ dùng `#include "<file>.hpp"` hoặc `.cpp`; `-I.` đã được thêm.
- Test CUDA theo đúng hợp đồng của C++, với file `.cu` và `.cuh`; bài phải đặt `requires_gpu: true` (`verify_content` báo lỗi nếu thiếu) để phần chạy được bỏ qua trên máy không có GPU. Mỗi lần gọi CUDA trong test phải kiểm tra mã lỗi: kernel hỏng chỉ báo lỗi ở lần gọi sau. Triton dùng runner `python`, cũng với `requires_gpu: true`.
- Test hiệu năng đo tỉ lệ với baseline cùng lần chạy; đặt `warmup` rõ ràng.
- Code người học chạy cùng tiến trình với test, nên code **cố tình gian lận** (ghi đè báo cáo JUnit lúc thoát, tự in `[PASS]`) vẫn làm được. Điều này nằm ngoài phạm vi: người học là chính chủ. Thiết kế chỉ bảo đảm không *file* nào của người học thay được test.

## Terminal

Terminal là shell thật trên pty, chạy với quyền của user trong container, thư mục gốc là `workspace/`. Nó không có sandbox riêng; chính container là sandbox. Đây là lý do cổng chỉ publish trên `127.0.0.1` và WebSocket cũng bị middleware Origin/Host chặn.

- Không áp rlimit của `process.py`: terminal được phép chạy việc dài (huấn luyện, profiler). RAM, PID giới hạn ở mức container; GPU dùng trọn (xem [07](07-lab-environment.md), "GPU không bị chia").
- Tối đa `LAB_MAX_TERMINALS` shell cùng lúc, để các tab bị quên không cộng dồn.
- Shell có session riêng ngay từ lúc fork (`start_new_session`), rồi một shim nhận pty làm terminal điều khiển và `exec` shell; không dùng `preexec_fn`. Nhờ vậy Ctrl+C và job control chạy đúng, và nhóm tiến trình của shell luôn gửi tín hiệu được.
- Khi đọc pty không kịp gửi (client chậm), backend ngừng đọc thay vì đệm vô hạn; shell khi đó bị chặn ở lệnh ghi như trên terminal thật. Input chờ shell đọc tối đa 1 MiB. Nhận input không bao giờ chờ shell, nên client rời đi luôn được phát hiện.
- Đóng kết nối: SIGHUP (bash chuyển cho các job), chờ 1 giây, SIGKILL shell, rồi SIGKILL **mọi tiến trình còn trong session của shell** (đọc `/proc`, Linux), kể cả job nền bỏ qua SIGHUP hay chạy bằng `nohup`. Chỉ tiến trình rời session (`setsid`, tmux) mới sống tiếp; đó là cách chạy việc dài qua khi đóng tab. Việc dọn này chạy cả khi server tắt giữa chừng.
- Container nên chạy với `--init` để tiến trình mồ côi (từ `setsid`) được thu dọn (C0).

## Middleware localhost

`api/security.py` áp cho cả HTTP và WebSocket:

- `Host` header phải thuộc `localhost`, `127.0.0.1`, `[::1]` (chống DNS rebinding: một trang web độc hại trỏ tên miền của nó về 127.0.0.1 rồi gọi API).
- Nếu có `Origin`, nó phải **cùng origin** với chính server (host:port trùng `Host`), hoặc nằm trong `LAB_ALLOWED_ORIGINS` (dùng cho Vite dev server, ví dụ `http://localhost:5173`). Một cổng localhost khác (app local khác, dev server khác) cũng bị chặn, vì POST vẫn chạy code dù không đọc được response.
- Sai thì HTTP trả 403, WebSocket đóng với mã 1008.

Không có CORS: frontend và API cùng origin (backend phục vụ luôn file tĩnh). Khi phát triển frontend bằng Vite dev server, dùng proxy của Vite, không mở CORS.

## Dữ liệu và riêng tư

- SQLite nằm ở `data/lab.sqlite3`, chỉ chứa tiến độ, ghi chú, milestone. Không có thông tin nhạy cảm.
- Không gọi dịch vụ bên ngoài lúc chạy (trừ khi người học tự `pip install`/tải model trong terminal).
- Không log nội dung code người học.
