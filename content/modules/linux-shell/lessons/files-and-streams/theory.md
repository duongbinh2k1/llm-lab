# File, file descriptor và luồng dữ liệu

Log của job huấn luyện chạy bằng `nohup python train.py > train.log &` không có dòng nào suốt 20 phút, rồi đột ngột xuất hiện cả trăm dòng một lúc. Ổ đĩa báo đầy 100%, nhưng `du` chỉ đếm được một nửa: nửa kia biến đâu mất? `python eval.py | head -5` in xong 5 dòng rồi phun ra một traceback `BrokenPipeError`. Ba chuyện này đều xoay quanh cách Unix nhìn mọi thứ như **file** và cách dữ liệu chảy qua **file descriptor**.

## File, inode và tên file

Trên đĩa, thông tin (metadata) của một file (kích thước, quyền, chủ sở hữu, thời điểm sửa, và vị trí các khối chứa nội dung) nằm trong một cấu trúc gọi là **inode**; nội dung nằm ở các khối dữ liệu mà inode trỏ tới. Tên file **không** nằm trong inode. Một thư mục chỉ là một bảng ánh xạ *tên → số inode*. `ls -i` cho xem số inode.

Từ đó có hai loại liên kết:

- **Hard link** (`ln a b`): thêm một tên nữa trỏ tới **cùng inode**. Hai tên ngang hàng nhau, không có "bản gốc". Inode đếm số tên trỏ tới nó (link count, cột thứ hai của `ls -l`).
- **Symlink** (`ln -s a b`): một file nhỏ chứa **đường dẫn** tới file kia. Xóa file đích thì symlink trỏ vào hư không. Thư mục cache của Hugging Face dùng symlink: `snapshots/<commit>/model.safetensors` trỏ tới `blobs/<hash>`, nên hai phiên bản model dùng chung file không đổi mà không tốn thêm chỗ.

`rm` không "xóa file". Nó gỡ **một tên** khỏi thư mục và giảm link count. Dữ liệu chỉ thật sự được giải phóng khi link count về 0 **và không còn tiến trình nào đang mở file**.

:::question link-count

Điều kiện thứ hai giải thích chuyện ổ đĩa đầy ở đầu bài. Một job đang ghi log (hoặc giữ một checkpoint cũ đang mở), và ai đó `rm` file đó để giải phóng chỗ. Tên biến mất, `du` (đếm theo cây thư mục) không thấy nó nữa, nhưng `df` (hỏi filesystem còn bao nhiêu khối trống) vẫn báo đầy, vì inode vẫn sống trong khi tiến trình còn giữ nó. Tìm thủ phạm bằng `lsof +L1` (file đang mở có link count 0), hoặc không cần công cụ gì ngoài `/proc`: `find /proc/[0-9]*/fd -lname '*(deleted)' -printf '%p -> %l\n' 2>/dev/null` in đường dẫn fd (chứa PID) cùng tên file đã xóa. Cách xử lý: khởi động lại tiến trình, hoặc cắt file qua chính fd của nó (`: > /proc/<pid>/fd/<n>`).

## Quyền truy cập

Mỗi file có chủ (user), nhóm (group) và ba bộ quyền `rwx` cho chủ, nhóm, người khác. Viết bằng số bát phân, mỗi chữ số là tổng của r = 4, w = 2, x = 1:

| Ký hiệu | Số | Dùng cho |
|---|---|---|
| `rw-r--r--` | 644 | File thường: chủ sửa được, ai cũng đọc |
| `rwxr-xr-x` | 755 | Script, chương trình, thư mục |
| `rw-------` | 600 | Khóa SSH, file chứa token |

Với **thư mục**, nghĩa của các bit khác đi: `r` là được liệt kê tên, `w` là được tạo và xóa tên bên trong, `x` là được **đi qua** (mở file bên trong nếu biết tên). Không có `x` trên một thư mục cha thì không mở được file nào bên dưới, dù chính file đó cho phép đọc.

:::note
Trong Lab bạn chạy với tên người dùng thường `lab` (uid 1000), nên quyền có tác dụng thật: thử `echo hi > f; chmod 000 f; cat f` sẽ thấy "Permission denied", rồi `chmod 600 f` để lấy lại. Riêng **root** thì bỏ qua các kiểm tra quyền đọc và ghi (và chỉ cần một bit `x` bất kỳ để chạy). Nhiều container khác chạy bằng root, nên ở đó `chmod 000` không chặn được gì: đừng dựa vào quyền file để bảo vệ dữ liệu trong một container chạy bằng root.
:::

Quyền của file mới tạo bắt đầu từ 666 (file) hoặc 777 (thư mục), rồi **tắt** mọi bit có trong **umask** (`mode & ~umask`; đây là phép tắt bit, không phải phép trừ: umask 033 cho file 644, không phải 633). Với umask 022 phổ biến, file mới là 644 và thư mục mới là 755. Một script vừa viết chưa có `x`, nên `./run.sh` báo "Permission denied" (mã thoát 126) cho tới khi `chmod +x run.sh`; còn `bash run.sh` vẫn chạy, vì lúc đó chương trình được chạy là `bash`, nó chỉ cần đọc script.

:::question octal-permissions

## File descriptor

Khi tiến trình mở một file, kernel trả về một số nguyên nhỏ gọi là **file descriptor** (fd). Mọi thao tác đọc ghi sau đó dùng số này. Ba fd đầu tiên có sẵn khi tiến trình khởi động, theo quy ước:

| fd | Tên | Mặc định |
|---|---|---|
| 0 | stdin | Bàn phím của terminal |
| 1 | stdout | Màn hình của terminal |
| 2 | stderr | Màn hình của terminal |

Quy ước quan trọng: **stdout là kết quả, stderr là thông báo** (tiến độ, cảnh báo, lỗi). Tách như vậy để người dùng có thể đưa kết quả vào file hay chương trình khác mà log vẫn hiện trên màn hình. Một công cụ in thanh tiến độ ra stdout sẽ làm hỏng file kết quả của bất kỳ ai chuyển hướng nó.

fd không chỉ trỏ tới file trên đĩa. Nó có thể là terminal, pipe, socket mạng, hay thiết bị như `/dev/null` (nuốt mọi thứ ghi vào) và `/dev/nvidia0`. "Mọi thứ là file" nghĩa là: cùng một bộ lệnh `read`/`write` dùng được cho tất cả. Xem các fd của một tiến trình bằng `ls -l /proc/<pid>/fd`.

:::question fd-matching

fd được **thừa kế qua fork và giữ nguyên qua exec** (trừ khi được đánh dấu close-on-exec). Đó là cơ chế của chuyển hướng ở bài trước, và cũng là lý do một tiến trình cháu có thể vô tình giữ một pipe mở rất lâu sau khi cha đã thoát.

### Chuyển hướng

| Cú pháp | Nghĩa |
|---|---|
| `cmd > out.txt` | fd 1 trỏ tới `out.txt` (ghi đè) |
| `cmd >> out.txt` | fd 1 trỏ tới `out.txt` (ghi nối) |
| `cmd 2> err.txt` | fd 2 trỏ tới `err.txt` |
| `cmd > all.txt 2>&1` | fd 1 tới `all.txt`, rồi fd 2 trỏ tới **nơi fd 1 đang trỏ** |
| `cmd < in.txt` | fd 0 đọc từ `in.txt` |
| `cmd 2>/dev/null` | Vứt stderr |

Shell xử lý chuyển hướng **từ trái sang phải**, và `2>&1` nghĩa là "chép đích hiện tại của fd 1 sang fd 2", không phải "nối fd 2 vào fd 1 mãi mãi". Vì thế:

- `cmd > all.txt 2>&1`: fd 1 thành `all.txt` trước, rồi fd 2 chép theo. Cả hai vào file.
- `cmd 2>&1 > all.txt`: fd 2 chép đích hiện tại của fd 1, tức **terminal**, rồi fd 1 mới đổi sang file. stderr vẫn ra màn hình.

:::question redirect-order

## Pipe

`a | b` tạo một **pipe**: một bộ đệm trong kernel với một đầu ghi và một đầu đọc. Shell nối stdout của `a` vào đầu ghi và stdin của `b` vào đầu đọc, rồi chạy **cả hai cùng lúc**. Một vài tính chất quyết định hành vi:

- **Dung lượng có hạn**: trên Linux mặc định 64 KiB. Khi pipe đầy, tiến trình ghi bị chặn (block) cho tới khi bên đọc lấy bớt. Đó là áp lực ngược (backpressure) tự nhiên: `a` không thể chạy trước `b` quá xa.
- **Kết thúc**: `b` đọc thấy hết dữ liệu (EOF) khi **mọi** đầu ghi đã đóng. Nếu một tiến trình cháu của `a` vẫn giữ một bản sao đầu ghi, `b` chờ mãi. (Bài tập trước gặp đúng chuyện này với pipe stdout.)
- **Đầu đọc đóng trước**: `head -5` đọc đủ 5 dòng rồi thoát. Lần ghi tiếp theo của `a` vào pipe không còn ai đọc, kernel gửi cho `a` tín hiệu **SIGPIPE**, mà hành động mặc định là chết (mã thoát 141 = 128 + 13). Với chương trình C, đó là kết thúc êm và đúng ý: không cần sinh thêm dữ liệu không ai đọc. Python thì đổi SIGPIPE thành bỏ qua lúc khởi động, nên lần ghi đó ném `BrokenPipeError`, và bạn thấy traceback ở đầu bài.
- **Mã thoát**: mã thoát của cả pipeline là mã của **lệnh cuối cùng**. `python train.py | tee log.txt` thành công miễn là `tee` thành công, dù `train.py` có crash. `set -o pipefail` (bài sau) đổi quy tắc: mã thoát là của lệnh thất bại nằm bên phải nhất, và chỉ là 0 khi mọi lệnh đều thành công.

Cách Python xử lý `BrokenPipeError` mà tài liệu chính thức khuyên: bắt nó, trỏ stdout sang `/dev/null` (để lần flush cuối cùng lúc thoát không ném lỗi lần nữa), rồi thoát.

```python
import os
import sys

try:
    main()
    sys.stdout.flush()  # an EPIPE in this last flush is still caught below
except BrokenPipeError:
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, sys.stdout.fileno())
    sys.exit(1)
```

:::question pipe-exit-status

:::question sigpipe-code

## Bộ đệm: vì sao log đến muộn

Gọi `write` vào kernel cho từng dòng nhỏ là tốn. Vì thế thư viện chuẩn (stdio của C, `sys.stdout` của Python) gom dữ liệu vào một **bộ đệm** trong tiến trình rồi mới ghi một lần. Chế độ đệm phụ thuộc stdout trỏ tới đâu:

| stdout là | Chế độ | Khi nào thật sự ghi |
|---|---|---|
| Terminal | Đệm theo dòng (line-buffered) | Mỗi khi gặp `\n` |
| File hoặc pipe | Đệm theo khối (block-buffered) | Khi đầy bộ đệm (8 KiB với Python 3.12), hoặc khi thoát |
| stderr | Đệm theo dòng (Python 3.9 trở đi) | Mỗi khi gặp `\n` |

Chạy thử trong terminal thì từng dòng hiện ngay. Chạy với `> train.log` hay `| tee` thì cùng code đó gom 8 KiB rồi mới ghi: nếu mỗi bước in một dòng 80 byte và mỗi bước mất 10 giây, 100 dòng đầu đứng trong bộ đệm gần 17 phút. Đó là log "đến muộn" ở đầu bài. Tệ hơn, nếu tiến trình bị SIGKILL (OOM killer), phần còn trong bộ đệm **mất hẳn**: dòng log cuối cùng bạn thấy không phải dòng cuối cùng chương trình đã in.

Các cách sửa, từ cục bộ tới toàn cục:

- `print(..., flush=True)` cho dòng cần hiện ngay.
- `sys.stdout.reconfigure(line_buffering=True)` một lần đầu chương trình.
- Chạy `python -u train.py` hoặc đặt biến môi trường `PYTHONUNBUFFERED=1` (Dockerfile của nhiều dịch vụ Python có dòng này).
- Ghi log qua module `logging` ra stderr: handler của nó flush sau mỗi bản ghi.

:::question buffering-delay

## Page cache

Lần đầu nạp một model 16 GB từ đĩa mất 30 giây; lần thứ hai chỉ mất 3 giây. Đó là **page cache**: kernel giữ lại nội dung file vừa đọc trong RAM còn trống, và lần đọc sau lấy từ RAM. Vì thế `free -h` thường cho thấy rất ít RAM "free" nhưng nhiều "buff/cache": phần đó sẵn sàng nhường lại cho chương trình ngay khi cần, nên không phải là thiếu bộ nhớ. Con số đáng xem là cột "available".

Hai hệ quả khi đo hiệu năng:

- Đo thời gian nạp model hay đọc dữ liệu thì lần đầu (cache lạnh) và các lần sau (cache nóng) khác nhau cả chục lần. Phải nói rõ đang đo trường hợp nào.
- `mmap` ánh xạ thẳng file vào bộ nhớ của tiến trình qua page cache, không chép thêm một bản: định dạng safetensors được thiết kế để nạp theo cách này, nên mở một file trọng số gần như tức thời và chỉ các trang thật sự được dùng mới được đọc từ đĩa.

### Ghi checkpoint an toàn

Page cache còn có chiều ghi. `write` trả về ngay khi dữ liệu đã nằm trong page cache (các trang "bẩn", dirty pages); kernel ghi chúng xuống đĩa sau đó vài giây. Nếu máy mất điện hay kernel crash trong khoảng đó, phần chưa ghi mất, dù chương trình đã "ghi xong". `fsync(fd)` chờ tới khi dữ liệu của file thật sự nằm trên đĩa.

Nguy hiểm hơn là ghi đè trực tiếp lên checkpoint cũ: job bị giết giữa chừng để lại một file nửa cũ nửa mới, không nạp được, và bản tốt cuối cùng cũng mất. Mẫu chuẩn là ghi ra file tạm trong **cùng thư mục**, `fsync`, rồi đổi tên:

```python
import os


def save_atomically(data: bytes, path: str) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()  # Python's buffer -> kernel
        os.fsync(f.fileno())  # kernel page cache -> disk
    os.replace(tmp, path)  # rename: readers see the old file or the new one, never a mix
```

`os.replace` (lời gọi `rename`) là **nguyên tử** trên cùng một filesystem: tên `path` trỏ sang inode mới trong một bước. Tiến trình nào đang mở file cũ vẫn đọc file cũ cho tới khi đóng (mục inode ở trên). File tạm phải cùng filesystem với đích, vì `rename` không đi qua ranh giới filesystem. Muốn chắc cả việc đổi tên cũng đã xuống đĩa thì `fsync` thêm thư mục chứa nó.

:::question atomic-save

## Giới hạn tài nguyên hay gặp

Hai lỗi kinh điển khi chạy huấn luyện trong container:

- **`/dev/shm` quá nhỏ.** Worker DataLoader gửi tensor cho tiến trình chính qua bộ nhớ chia sẻ, chính là các file trong `/dev/shm` (một filesystem nằm trong RAM). Docker mặc định cho container chỉ 64 MB `/dev/shm`. Batch lớn hơn thế làm worker chết với "Bus error" hay "DataLoader worker (pid …) is killed by signal: Bus error". Sửa bằng `--shm-size` (Lab đặt sẵn tham số này) hoặc `--ipc=host`. Xem dung lượng bằng `df -h /dev/shm`.
- **Hết file descriptor.** Mỗi tiến trình có giới hạn số fd đang mở (`ulimit -n`, thường mặc định 1024). Một server mở nhiều kết nối, hay code mở file mà quên đóng, sẽ gặp "Too many open files" (`EMFILE`). Kiểm tra bằng `ls /proc/<pid>/fd | wc -l` so với `ulimit -n`; sửa gốc bằng `with open(...)`, rồi mới tới nâng giới hạn.

## Bài tập

Một công cụ dòng lệnh nhỏ đang vi phạm cả ba quy ước của bài: in tiến độ lẫn vào kết quả, để kết quả nằm trong bộ đệm khi chạy qua pipe, và phun traceback khi bị `head` cắt ngang. Sửa nó.

:::exercise debug-cli-streams

## Tóm tắt

- Tên file chỉ là một mục trong thư mục trỏ tới inode. `rm` gỡ tên; dữ liệu chỉ được giải phóng khi không còn tên nào **và** không còn tiến trình nào mở file (`lsof +L1`, hoặc tìm `(deleted)` trong `/proc/*/fd`).
- Quyền `rwx` viết bằng bát phân (644, 755, 600); `x` trên thư mục là quyền đi qua; file mới có quyền mặc định trừ umask.
- fd 0, 1, 2 là stdin, stdout, stderr: kết quả ra stdout, thông báo ra stderr. Chuyển hướng xử lý từ trái sang phải: `> f 2>&1` khác `2>&1 > f`.
- Pipe có dung lượng hạn chế, kết thúc khi mọi đầu ghi đóng, gửi SIGPIPE khi đầu đọc đóng trước; mã thoát của pipeline là của lệnh cuối trừ khi bật `pipefail`.
- stdout ghi vào file hoặc pipe được đệm theo khối: dùng `flush=True`, `-u` hay `PYTHONUNBUFFERED=1` khi log cần hiện ngay.
- Page cache làm lần đọc thứ hai nhanh hơn nhiều; luôn nói rõ cache nóng hay lạnh khi đo.
- Ghi checkpoint bằng file tạm cùng thư mục, `fsync`, rồi `os.replace`. `/dev/shm` nhỏ gây Bus error ở DataLoader; `ulimit -n` giới hạn số fd.
