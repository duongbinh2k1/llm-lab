# Tiến trình và tín hiệu

Bạn `kill` PID của launcher để dừng một job huấn luyện chạy nền, nhưng `nvidia-smi` vẫn báo 20 GB bộ nhớ GPU đang bị chiếm. Một server inference trong container mất đúng 10 giây mới tắt, dù code xử lý tắt chỉ cần nửa giây. Một job chết với mã thoát 137 mà không để lại dòng log nào. Cả ba hiện tượng đều có cùng một gốc: cách Linux quản lý **tiến trình** (process) và gửi **tín hiệu** (signal) cho chúng. Bài này đi từ một lệnh đơn giản trong shell tới việc dừng sạch cả một cây tiến trình.

## Chương trình và tiến trình

**Chương trình** là một file trên đĩa, ví dụ `/usr/bin/python3`. **Tiến trình** là một lần chạy chương trình đó: có vùng nhớ riêng, các file đang mở, biến môi trường, thư mục hiện tại, và một số định danh:

- **PID** (process ID): số nguyên duy nhất của tiến trình trong lúc nó còn tồn tại.
- **PPID**: PID của tiến trình cha, tiến trình đã tạo ra nó.
- Người dùng sở hữu (UID), quyết định nó được đọc, ghi, giết những gì.

Cùng một chương trình có thể chạy thành nhiều tiến trình cùng lúc: bốn worker của DataLoader là bốn tiến trình Python, mỗi tiến trình một PID.

Linux cho xem mọi thứ về một tiến trình qua thư mục ảo `/proc/<pid>/`:

| Đường dẫn | Nội dung |
|---|---|
| `/proc/<pid>/cmdline` | Lệnh đã chạy, các tham số cách nhau bằng byte 0 |
| `/proc/<pid>/environ` | Biến môi trường lúc tiến trình khởi động |
| `/proc/<pid>/status` | Trạng thái, PPID, bộ nhớ (`VmRSS`), số luồng |
| `/proc/<pid>/fd/` | Các file đang mở, mỗi file một số (bài sau) |

Lệnh `ps -ef` hay `ps -o pid,ppid,stat,cmd` chỉ đọc lại các file này và in cho dễ nhìn. Trong Lab, terminal của bạn chạy trong container; thử `ps -o pid,ppid,stat,cmd` để thấy shell của chính bạn và tiến trình `ps` là con của nó.

## Shell chạy một lệnh thế nào: fork, exec, wait

Khi bạn gõ `python train.py` rồi Enter, shell không "biến thành" Python. Nó làm ba bước:

1. **fork**: tạo một bản sao của chính shell. Tiến trình con có PID mới, nhưng giống cha gần như hoàn toàn: cùng biến môi trường, cùng file đang mở, cùng thư mục hiện tại. Bộ nhớ không thật sự bị chép ngay: Linux dùng **copy-on-write**, cha và con dùng chung các trang nhớ cho tới khi một bên ghi vào.
2. **exec**: tiến trình con thay toàn bộ chương trình của nó bằng `python`, giữ nguyên PID và các file đang mở; biến môi trường được truyền vào lời gọi exec, thường chính là bản hiện có của tiến trình. Từ đây nó là Python.
3. **wait**: shell (tiến trình cha) chờ con kết thúc, rồi lấy **mã thoát** (exit status) của con.

Tách fork và exec ra hai bước là có chủ ý: giữa hai bước, tiến trình con có thể tự chỉnh môi trường của nó trước khi chạy chương trình mới, ví dụ đổi stdout sang một file (`> log.txt`), đổi thư mục, hay đặt biến môi trường. Đó chính là cách shell cài đặt chuyển hướng.

`subprocess.run` trong Python cũng làm đúng các bước đó (trên Linux, CPython dùng `fork` + `exec` hoặc `posix_spawn`).

:::question fork-exec-order

### Biến môi trường chỉ đi xuống

Tiến trình con **nhận một bản sao** biến môi trường của cha tại thời điểm fork. Con đổi biến của nó thì cha không thấy. Vài hệ quả rất thực tế:

- `CUDA_VISIBLE_DEVICES=1 python train.py` đặt biến chỉ cho tiến trình con đó; shell không bị ảnh hưởng.
- `export VAR=x` đánh dấu biến để các tiến trình con **sau này** thấy nó.
- `cd` không thể là một chương trình riêng: nếu là chương trình, nó chạy trong tiến trình con, đổi thư mục của con rồi thoát, và shell đứng yên chỗ cũ. Vì vậy `cd` là một **builtin**, chạy ngay trong shell. Tương tự, `source env.sh` (hay `. env.sh`) chạy script trong chính shell hiện tại để các `export` trong đó có tác dụng, còn `bash env.sh` chạy trong tiến trình con và mọi thay đổi mất khi nó thoát.

:::question why-cd-builtin

Nhiều biến môi trường điều khiển trực tiếp hiệu năng: `OMP_NUM_THREADS` và `MKL_NUM_THREADS` quyết định số luồng của thư viện đại số tuyến tính, `CUDA_VISIBLE_DEVICES` quyết định tiến trình thấy GPU nào, `PYTHONUNBUFFERED=1` tắt bộ đệm của stdout (bài sau). Chúng phải được đặt **trước khi thư viện được nạp hoặc khởi tạo**, vì thư viện chỉ đọc chúng một lần: cách chắc nhất là đặt trước khi tiến trình khởi động; gán `os.environ["CUDA_VISIBLE_DEVICES"]` ngay đầu script, trước `import torch` và trước lần dùng CUDA đầu tiên, cũng có tác dụng, nhưng gán sau đó thì không.

## Mã thoát

Khi kết thúc, tiến trình trả về cho cha một số nguyên. Quy ước:

- `0` là thành công; mọi giá trị khác là lỗi.
- Chương trình tự thoát (`exit(n)`, `sys.exit(n)`) thì mã thoát là `n` lấy theo modulo 256: chỉ 8 bit được giữ. `exit 300` cho ra 44.
- Tiến trình bị **giết bởi tín hiệu** số $N$ thì không có mã thoát thường. Shell báo nó bằng giá trị $128 + N$. Python `subprocess` báo bằng `returncode = -N`.

Shell lưu mã thoát của lệnh vừa chạy trong biến `$?`. Vài mã gặp thường xuyên:

| Mã thoát trong shell | Nghĩa |
|---|---|
| 0 | Thành công |
| 1 | Lỗi chung (ví dụ exception Python không được bắt) |
| 2 | Dùng sai lệnh, sai tham số (quy ước của nhiều công cụ, kể cả `argparse`) |
| 126 / 127 | File không có quyền chạy / không tìm thấy lệnh |
| 130 | Chết vì SIGINT (2), tức Ctrl-C |
| 137 | Chết vì SIGKILL (9): thường là OOM killer hoặc `kill -9` |
| 143 | Chết vì SIGTERM (15): bị yêu cầu dừng và không tự xử lý |

Mã 137 không kèm dòng log nào là dấu hiệu kinh điển của **OOM killer**: khi hết RAM (hoặc vượt giới hạn bộ nhớ của container), kernel chọn một tiến trình và gửi SIGKILL. Tiến trình không có cơ hội in gì. Bằng chứng nằm ở log của kernel (`dmesg` có dòng "Out of memory: Killed process") hoặc ở trạng thái container (`OOMKilled`). Nguồn thứ hai của 137 là bước cuối của một lần dừng có trật tự: chương trình không thoát kịp trong thời gian ân hạn nên bị SIGKILL (mục dưới).

:::question exit-code-signal

:::question exit-300

## Tín hiệu

Tín hiệu là một thông báo nhỏ, chỉ là một con số, mà kernel gửi tới tiến trình. Khi nhận, tiến trình làm một trong ba việc: hành động mặc định của tín hiệu đó (thường là chết), bỏ qua, hoặc chạy một **handler** (hàm xử lý) do chương trình đăng ký. Những tín hiệu cần biết:

| Tín hiệu | Số | Ai gửi, khi nào | Bắt được? |
|---|---|---|---|
| SIGINT | 2 | Terminal, khi bạn bấm Ctrl-C | Có |
| SIGTERM | 15 | `kill <pid>` mặc định; Kubernetes, Podman, systemd khi dừng dịch vụ | Có |
| SIGKILL | 9 | `kill -9`, OOM killer, bước cuối khi dừng container | **Không** |
| SIGHUP | 1 | Terminal bị đóng (mất kết nối SSH) | Có |
| SIGSTOP / SIGCONT | 19 / 18 | Tạm dừng / chạy tiếp (Ctrl-Z gửi SIGTSTP, cũng tạm dừng) | SIGSTOP: không |
| SIGCHLD | 17 | Kernel báo cho cha rằng một con vừa kết thúc | Có (mặc định bỏ qua) |
| SIGPIPE | 13 | Ghi vào pipe mà đầu đọc đã đóng (bài sau) | Có |

(Số tín hiệu ở đây là trên Linux x86 và ARM; vài số như SIGSTOP khác trên macOS. Trong code, luôn dùng tên `signal.SIGTERM` thay vì số.)

SIGKILL và SIGSTOP không thể bắt, không thể bỏ qua: kernel thực hiện chúng thẳng, không hỏi tiến trình. Đó là lý do SIGKILL luôn giết được, và cũng là lý do nó nguy hiểm: tiến trình không kịp ghi checkpoint, không kịp xóa file tạm, không kịp báo cho các tiến trình khác.

:::question signal-catchable

:::question signal-sources

### Dừng có trật tự: SIGTERM trước, SIGKILL sau

Mọi hệ thống quản lý tiến trình đều dừng theo cùng một mẫu:

1. Gửi **SIGTERM**: "hãy dừng". Chương trình tốt bắt tín hiệu này, lưu trạng thái, đóng kết nối, rồi thoát.
2. Chờ một **thời gian ân hạn** (grace period): 10 giây với `podman stop` và `docker stop`, 30 giây với Kubernetes (`terminationGracePeriodSeconds`), 90 giây mặc định với systemd.
3. Nếu còn sống, gửi **SIGKILL**.

Một job huấn luyện tử tế đăng ký handler cho SIGTERM: đặt một cờ, để vòng lặp huấn luyện thấy cờ đó ở cuối bước hiện tại, ghi checkpoint rồi thoát. Không nên làm việc nặng ngay trong handler; handler của Python chạy giữa hai bytecode của luồng chính, nên cách an toàn là chỉ đặt cờ:

```python
import signal

stop_requested = False


def on_sigterm(signum, frame):
    global stop_requested
    stop_requested = True


signal.signal(signal.SIGTERM, on_sigterm)

for step in range(start_step, total_steps):
    train_step()
    if stop_requested:
        save_checkpoint(step)
        break
```

Server inference cũng vậy: khi nhận SIGTERM, ngừng nhận request mới, xử lý nốt các request đang chạy, rồi thoát. Đó là "graceful shutdown".

## Cây tiến trình, nhóm tiến trình và session

Tiến trình tạo ra tiến trình, nên chúng làm thành một cây: shell sinh `torchrun`, `torchrun` sinh tám tiến trình huấn luyện, mỗi tiến trình sinh bốn worker DataLoader. Điểm quan trọng nhất của bài: **giết tiến trình cha không giết các con**. Khi cha chết, các con trở thành **mồ côi** (orphan) và được "nhận nuôi" bởi tiến trình số 1 (hoặc một tiến trình được đánh dấu là subreaper), rồi chạy tiếp như không có gì xảy ra. Nếu chúng đang giữ bộ nhớ GPU, bộ nhớ đó vẫn bị chiếm, và `nvidia-smi` vẫn thấy chúng.

Để dừng cả một cây, Linux có hai lớp gom nhóm:

- **Nhóm tiến trình** (process group, PGID): một tập tiến trình có thể nhận tín hiệu cùng lúc. Mặc định con thuộc nhóm của cha. Shell tương tác (có job control) đặt mỗi lệnh hoặc mỗi pipeline vào một nhóm riêng.
- **Session**: một tập nhóm tiến trình, thường gắn với một terminal. Lệnh `setsid` (hay `start_new_session=True` trong Python) tạo session mới, đồng thời tạo nhóm mới, với tiến trình đó làm trưởng nhóm: PGID bằng PID của nó.

Ctrl-C không gửi SIGINT cho "chương trình đang chạy", mà cho **cả nhóm tiến trình đang ở foreground** của terminal. Đó là lý do một Ctrl-C dừng được cả pipeline `cat log | grep loss | head`.

Gửi tín hiệu cho cả nhóm: `kill -TERM -- -<pgid>` (dấu trừ trước số nghĩa là nhóm), hay trong Python `os.killpg(pgid, signal.SIGTERM)`. Cách chuẩn để chạy một job mà sau này dừng sạch được:

1. Khởi động job trong session mới (`start_new_session=True`), nên PGID = PID của job.
2. Khi cần dừng: `killpg(pgid, SIGTERM)`, chờ thời gian ân hạn, rồi `killpg(pgid, SIGKILL)`.
3. `wait` tiến trình con trực tiếp để lấy mã thoát.

Chính backend của Lab chạy code của bạn theo cách này (`setsid` rồi giết cả nhóm khi quá thời gian). Một giới hạn cần biết: một tiến trình con có thể tự tạo session mới để thoát khỏi nhóm, và khi đó `killpg` không với tới nó. Muốn chắc chắn tuyệt đối thì phải dùng cgroup, thứ mà container và systemd làm: dừng một container là giết mọi tiến trình trong cgroup của nó.

:::question process-group

### Zombie

Khi một tiến trình kết thúc, kernel giải phóng bộ nhớ của nó nhưng giữ lại một mục nhỏ (PID và mã thoát) cho tới khi cha gọi `wait` để đọc mã thoát. Trong khoảng đó tiến trình là **zombie**, trạng thái `Z` trong `ps`. Zombie không tốn RAM hay CPU, chỉ tốn một PID. Nhưng nếu cha không bao giờ `wait` (code tự viết quên đợi con, chẳng hạn), zombie tích lũy dần. Trong container điều này đến sớm hơn nhiều so với giới hạn PID của cả hệ thống: zombie vẫn tính vào giới hạn số tiến trình của container (`--pids-limit`; Lab đặt giới hạn này), và khi chạm trần thì mọi `fork` mới đều thất bại với lỗi "Resource temporarily unavailable".

Khi cha chết, zombie được chuyển cho tiến trình số 1, và tiến trình số 1 có trách nhiệm `wait` để dọn chúng.

:::question zombie-name

### Tiến trình số 1 trong container

Trong container, chương trình bạn chạy thường chính là PID 1 của container. PID 1 có hai đặc quyền dễ gây bất ngờ:

- Kernel **không áp dụng hành động mặc định** của tín hiệu cho PID 1. Nếu chương trình không tự đăng ký handler cho SIGTERM, SIGTERM bị bỏ qua. `podman stop` gửi SIGTERM, không có gì xảy ra, chờ hết 10 giây ân hạn, rồi SIGKILL. Đó là server "mất đúng 10 giây mới tắt" ở đầu bài.
- PID 1 phải dọn zombie của các tiến trình mồ côi. Một server Python bình thường không làm việc này.

Cách sửa: chạy container với `--init` (Podman dùng `catatonit`, Docker dùng `tini`). Một tiến trình init rất nhỏ làm PID 1, chuyển tín hiệu cho chương trình của bạn và dọn zombie. Hoặc chương trình tự đăng ký handler cho SIGTERM.

:::question pid1-container

## Script bọc và `exec`

Job thật hiếm khi được chạy trực tiếp: thường có một script `run.sh` đặt biến môi trường rồi gọi `python serve.py`, hay một Containerfile viết `CMD` ở dạng chuỗi (`CMD python serve.py`, Podman và Docker chạy nó qua `/bin/sh -c`). Khi đó cây tiến trình là `sh` (hoặc `bash`) → `python`, và tín hiệu dừng tới **shell**, không tới Python. Bash không chuyển tiếp SIGTERM cho tiến trình con đang chạy ở foreground: hoặc nó chết và Python thành mồ côi chạy tiếp, hoặc (khi là PID 1 không có handler) nó lờ đi và cả container chờ hết ân hạn rồi bị SIGKILL. Handler dọn dẹp của Python không bao giờ chạy.

Sửa bằng `exec` ở lệnh cuối của script bọc:

```bash
#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=8
exec python serve.py "$@"
```

`exec` của shell thay chính tiến trình shell bằng Python (bước exec ở đầu bài, không có fork): Python giữ PID của script, trở thành PID 1 nếu script là PID 1, và nhận tín hiệu trực tiếp. Mẫu `exec "$@"` ở cuối một entrypoint làm đúng việc đó với lệnh được truyền vào. Trong Containerfile, dạng mảng `CMD ["python", "serve.py"]` chạy Python trực tiếp, không qua shell.

Chiều ngược lại cũng có công cụ: trên Linux, tiến trình con có thể xin kernel gửi cho nó một tín hiệu khi cha chết (`prctl(PR_SET_PDEATHSIG, SIGTERM)`). Worker DataLoader của PyTorch tự theo dõi tiến trình chính và thoát khi nó biến mất, nhưng code tự viết thì phải tự lo.

:::question wrapper-exec

## Chạy job dài: nền, `nohup`, `tmux`

Trong một shell tương tác:

| Thao tác | Tác dụng |
|---|---|
| `cmd &` | Chạy ở nền (background): shell trả lại dấu nhắc ngay; `$!` là PID của job |
| `jobs` | Liệt kê các job của shell này |
| Ctrl-Z, rồi `bg` | Tạm dừng job foreground (SIGTSTP), rồi cho nó chạy tiếp ở nền |
| `fg %1` | Đưa job số 1 lên foreground |
| `nohup cmd > out.log 2>&1 &` | Chạy với SIGHUP bị bỏ qua: sống sót khi terminal đóng |
| `disown %1` | Bỏ job khỏi danh sách của shell, để shell không gửi SIGHUP cho nó khi thoát |

Một job chạy nền vẫn thuộc session của terminal. Khi kết nối SSH rơi, terminal gửi SIGHUP và job chết, trừ khi được chạy với `nohup` hay `disown`. Cách tốt hơn cho việc huấn luyện kéo dài nhiều giờ là chạy trong **tmux** (có sẵn trong Lab): tmux giữ một terminal ảo sống trên máy, bạn ngắt kết nối (`Ctrl-b d`) rồi gắn lại sau (`tmux attach`) và thấy nguyên màn hình cũ. Với dịch vụ chạy lâu dài thì giao cho trình quản lý thật sự: systemd, Kubernetes, hay một container với chính sách khởi động lại.

## Tiến trình và luồng

Một tiến trình có thể có nhiều **luồng** (thread). Các luồng dùng chung bộ nhớ, file đang mở và PID của tiến trình; mỗi luồng có ngăn xếp và trạng thái CPU riêng. So sánh:

| | Nhiều tiến trình | Nhiều luồng |
|---|---|---|
| Bộ nhớ | Riêng, phải truyền dữ liệu qua pipe, shared memory | Chung, đọc ghi trực tiếp |
| Hỏng một cái | Các tiến trình khác sống tiếp | Segfault hay abort trong một luồng giết cả tiến trình (exception Python trong một luồng thì chỉ dừng luồng đó) |
| Python | Chạy song song thật trên nhiều lõi | Bị GIL giới hạn với code Python thuần (trừ bản free-threaded 3.13+) |
| Ví dụ | Worker DataLoader, mỗi GPU một tiến trình | Luồng của BLAS, luồng I/O của server |

Đó là lý do PyTorch dùng **tiến trình** cho worker DataLoader (để chạy song song code Python tiền xử lý dữ liệu) và cho huấn luyện phân tán (mỗi GPU một tiến trình), còn các thư viện C như BLAS dùng **luồng** bên trong một tiến trình.

## Bài tập

Viết hàm chạy một lệnh với thời hạn, và khi quá hạn thì dừng **cả cây tiến trình** theo đúng mẫu SIGTERM, ân hạn, SIGKILL. Test sẽ chạy những lệnh tự sinh tiến trình cháu, bỏ qua SIGTERM, hay dọn dẹp khi nhận SIGTERM, rồi kiểm tra không còn tiến trình nào sống sót.

:::exercise run-with-timeout

## Tóm tắt

- Shell chạy một lệnh bằng fork (bản sao), exec (thay chương trình), wait (lấy mã thoát). Biến môi trường được chép xuống con, không bao giờ đi ngược lên cha; vì vậy `cd` và `source` phải chạy trong chính shell.
- Mã thoát 0 là thành công; tự thoát thì lấy modulo 256; chết vì tín hiệu $N$ thì shell báo $128 + N$, Python báo $-N$. 137 không log là OOM killer.
- SIGTERM xin dừng và bắt được; SIGKILL giết thẳng, không bắt được. Mọi trình quản lý đều gửi SIGTERM, chờ ân hạn, rồi SIGKILL.
- Giết cha không giết con. Chạy job trong session mới rồi gửi tín hiệu cho cả nhóm tiến trình; cgroup (container) là cách chắc chắn nhất.
- Zombie là tiến trình đã chết chờ cha `wait`. PID 1 trong container bỏ qua SIGTERM nếu không tự xử lý: dùng `--init`.
- Script bọc phải kết thúc bằng `exec`, để chương trình thật nhận tín hiệu; job dài chạy trong tmux hoặc dưới một trình quản lý dịch vụ.
