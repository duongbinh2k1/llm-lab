# Shell script

Script khởi động job, script dọn checkpoint cũ, script gom kết quả của một loạt thí nghiệm: phần lớn công việc quanh huấn luyện và phục vụ model được dán lại bằng shell. Shell rất mạnh khi nối các chương trình lại với nhau, nhưng cũng có những cái bẫy âm thầm. Một biến không đặt trong dấu nháy làm script xóa nhầm thư mục khi gặp tên file có khoảng trắng. Một lệnh hỏng ở giữa chừng mà script vẫn chạy tiếp như không có gì. Bài này dạy viết script đúng ngay từ đầu, và các công cụ xử lý văn bản đi kèm.

## Cấu trúc một script

```bash
#!/usr/bin/env bash
set -euo pipefail

log_dir="${1:?usage: summarize.sh LOG_DIR}"
echo "summarizing $log_dir" >&2
```

- Dòng đầu (**shebang**) cho kernel biết chạy file bằng chương trình nào khi gọi `./script.sh`. `/usr/bin/env bash` tìm `bash` trong `PATH`, chạy được cả khi bash không nằm ở `/bin/bash`.
- `chmod +x script.sh` để chạy được trực tiếp (bài trước: thiếu `x` thì mã thoát 126).
- `$1`, `$2`, ... là tham số; `$#` là số tham số; `$0` là tên script. `${1:?message}` dừng script với thông báo nếu thiếu tham số.
- Thông báo cho người dùng ghi ra stderr bằng `>&2`, đúng như quy ước của bài trước.

## Biến, dấu nháy và tách từ

Gán biến **không có khoảng trắng** quanh dấu bằng: `lr=3e-4`. Viết `lr = 3e-4` là chạy lệnh tên `lr` với hai tham số.

Điều quan trọng nhất của cả bài: khi shell thay `$var` **không nằm trong dấu nháy kép**, nó làm thêm hai việc với giá trị đó:

1. **Tách từ** (word splitting): cắt giá trị ở mọi khoảng trắng, tab, xuống dòng, thành nhiều tham số.
2. **Mở rộng glob**: từ nào chứa `*`, `?`, `[` bị thay bằng danh sách file khớp.

Với `f="run 1.log"`:

| Lệnh | Shell thật sự chạy |
|---|---|
| `rm $f` | `rm run 1.log`: xóa file `run` và file `1.log` |
| `rm "$f"` | `rm "run 1.log"`: đúng một file |

Quy tắc đơn giản và gần như không có ngoại lệ: **luôn đặt biến trong nháy kép**: `"$var"`, `"$1"`, `"$(cmd)"`. Nháy đơn `'...'` giữ nguyên mọi ký tự, không thay biến: `echo '$HOME'` in ra `$HOME`.

Nháy kép không cứu được một biến **rỗng**. `rm -rf "$ckpt_dir"/*` với `ckpt_dir` chưa đặt (gõ sai tên biến, quên truyền tham số) thành `rm -rf /*`: xóa mọi thứ mà người chạy có quyền xóa. Một bản cài đặt Steam trên Linux từng xóa sạch thư mục nhà của người dùng theo đúng cách này. Hai lớp bảo vệ: `set -u` (mục dưới) biến biến chưa đặt thành lỗi, và `${ckpt_dir:?}` dừng script ngay nếu biến rỗng hoặc chưa đặt: `rm -rf "${ckpt_dir:?}"/*`.

Danh sách tham số dùng `"$@"`: mỗi tham số gốc thành đúng một tham số, kể cả khi có khoảng trắng. Mảng của bash giữ được nguyên vẹn các phần tử theo cùng cách:

```bash
args=(--lr 3e-4 --run-name "baseline v2")
python train.py "${args[@]}"     # 4 tham số, "baseline v2" là một
```

:::question quoting-split

### Mở rộng tham số

Bash có sẵn các phép biến đổi chuỗi trên biến, không cần gọi chương trình ngoài:

| Cú pháp | Kết quả với `f=runs/exp1/train.log` |
|---|---|
| `${f##*/}` | `train.log` (bỏ phần dài nhất khớp `*/` ở đầu: như `basename`) |
| `${f%/*}` | `runs/exp1` (bỏ phần ngắn nhất khớp `/*` ở cuối: như `dirname`) |
| `${f%.log}` | `runs/exp1/train` (bỏ đuôi) |
| `${lr:-3e-4}` | Giá trị của `lr`, hoặc `3e-4` nếu `lr` rỗng hay chưa đặt |
| `${#f}` | Độ dài chuỗi |

`$(cmd)` thay bằng stdout của `cmd` (đã bỏ các dòng trống ở cuối); `$(( ... ))` tính số nguyên: `steps=$(( epochs * batches ))`. Bash không tính số thực: `$(( 3 / 2 ))` là 1. Cần số thực thì dùng `awk` hoặc Python.

:::question param-expansion

## Điều kiện và vòng lặp

`if` trong shell không kiểm tra một giá trị đúng sai, mà kiểm tra **mã thoát** của một lệnh: 0 là đúng.

```bash
if grep -q "CUDA out of memory" train.log; then
    echo "OOM" >&2
fi
[[ -d "$log_dir" ]] || { echo "no such directory: $log_dir" >&2; exit 2; }
```

`[[ ... ]]` là lệnh kiểm tra của bash: `-f` file thường tồn tại, `-d` thư mục, `-z` chuỗi rỗng, `==` so chuỗi (có hỗ trợ glob), `-lt`/`-gt` so số. `a && b` chạy `b` chỉ khi `a` thành công; `a || b` chạy `b` chỉ khi `a` thất bại.

Duyệt file: dùng **glob**, không dùng `ls`:

```bash
for f in "$log_dir"/*.log; do      # tên có khoảng trắng vẫn là một phần tử
    [[ -e "$f" ]] || continue      # không có file nào khớp: glob giữ nguyên chuỗi "*.log"
    echo "$f"
done
```

`for f in $(ls $dir)` hỏng theo cả hai cách ở mục trước: `$dir` bị tách, và output của `ls` bị tách ở mọi khoảng trắng. Chú ý dòng `[[ -e "$f" ]] || continue`: khi không có file nào khớp, bash mặc định để nguyên mẫu `…/*.log` như một chuỗi, và vòng lặp chạy một lần với "file" không tồn tại đó. Cách khác là bật `shopt -s nullglob` ở đầu script: mẫu không khớp gì thành danh sách rỗng.

:::question glob-no-match

Đọc từng dòng của một file hay output của lệnh:

```bash
while IFS= read -r line; do
    echo "got: $line"
done < input.txt
```

`IFS=` giữ khoảng trắng ở đầu và cuối dòng, `-r` giữ nguyên dấu `\`. Với rất nhiều file, hoặc tên file chứa cả ký tự xuống dòng, dùng `find ... -print0 | xargs -0 cmd`: các tên được ngăn cách bằng byte 0, ký tự duy nhất không thể có trong tên file.

## Chế độ nghiêm ngặt: `set -euo pipefail`

Mặc định, bash chạy tiếp sau một lệnh thất bại. Script `cd "$ckpt_dir"; rm -rf *` với `cd` thất bại (thư mục không tồn tại) sẽ xóa sạch thư mục hiện tại. Ba tùy chọn làm script dừng sớm khi có chuyện:

| Tùy chọn | Tác dụng |
|---|---|
| `set -e` | Thoát ngay khi một lệnh thất bại (mã thoát khác 0) |
| `set -u` | Dùng biến chưa đặt là lỗi, thay vì âm thầm thành chuỗi rỗng |
| `set -o pipefail` | Pipeline thất bại nếu bất kỳ lệnh nào trong đó thất bại (bài trước) |

`-e` không phải phép màu, và có những ngoại lệ cần thuộc:

- Lệnh nằm trong điều kiện (`if cmd`, `cmd || ...`, `cmd && ...`, `while cmd`) không kích hoạt `-e`. Đó là cách viết có chủ đích "lệnh này được phép thất bại".
- `grep` không tìm thấy gì trả về mã 1. Trong `count=$(grep -c ERROR log)` với `-e`, không có lỗi nào là script chết. Viết `count=$(grep -c ERROR log || true)`.
- `(( i++ ))` khi `i` đang là 0 có giá trị biểu thức là 0, tức "sai", mã thoát 1: với bash 4.1 trở đi, script chết (bash 3.2 của macOS thì không, nên script chạy được trên Mac lại hỏng trên Linux). Viết `i=$(( i + 1 ))`.
- `local out=$(cmd)` trong một hàm: mã thoát là của lệnh `local`, luôn 0, nên lỗi của `cmd` bị che. Tách làm hai dòng: `local out` rồi `out=$(cmd)`.
- Với `pipefail`, `cmd | head -1` có thể thất bại vì `cmd` nhận SIGPIPE (bài trước).

:::question strict-mode

:::question grep-under-e

### Dọn dẹp bằng `trap`

```bash
tmp_dir="$(mktemp -d)"
trap 'rm -rf "$tmp_dir"' EXIT
```

`mktemp -d` tạo thư mục tạm với tên không đoán trước được. `trap ... EXIT` chạy lệnh dọn dẹp **mỗi khi script kết thúc**, dù thành công, thất bại vì `set -e`, hay bị Ctrl-C. Đây là bản shell của `try/finally`, và cũng là nơi tự nhiên để dừng các tiến trình nền script đã khởi động (bài tiến trình).

## Công cụ xử lý văn bản

Sức mạnh của shell nằm ở việc ghép các công cụ nhỏ bằng pipe. Những công cụ dùng hằng ngày:

| Công cụ | Việc | Ví dụ |
|---|---|---|
| `grep` | Lọc dòng khớp mẫu | `grep -E 'loss=[0-9.]+' train.log`; `-v` đảo, `-c` đếm, `-o` chỉ in phần khớp |
| `sed` | Sửa từng dòng | `sed -E 's/.*loss=([0-9.]+).*/\1/'` |
| `awk` | Tách cột, tính toán | `awk '{ s += $2; n++ } END { if (n) print s / n }'` |
| `sort` | Sắp xếp | `-n` theo số, `-k2,2` theo cột 2, `-r` giảm dần, `-u` bỏ trùng |
| `uniq -c` | Đếm các dòng **liền kề** giống nhau | Luôn đi sau `sort` |
| `cut`, `head`, `tail`, `wc` | Cắt cột, lấy đầu, lấy cuối, đếm | `tail -f` đọc theo file đang được ghi |

Ví dụ: năm loại lỗi xuất hiện nhiều nhất trong một log.

```bash
grep -oE 'ERROR [A-Za-z]+' server.log | sort | uniq -c | sort -rn | head -5
```

`awk` đáng học kỹ hơn cả: nó tự tách mỗi dòng thành các cột `$1`, `$2`, ... (`$0` là cả dòng, `NF` là số cột, `NR` là số thứ tự dòng), chạy khối `{...}` cho mỗi dòng khớp mẫu, và khối `END {...}` một lần ở cuối. Lấy loss nhỏ nhất từ các dòng `step=120 loss=2.345`:

```bash
awk '{
    for (i = 1; i <= NF; i++)
        if ($i ~ /^loss=/) {
            v = substr($i, 6) + 0
            if (n == 0 || v < best) best = v
            n++
        }
} END { if (n) print best; else print "NA" }' train.log
```

`substr($i, 6)` bỏ 5 ký tự `loss=`; `+ 0` ép thành số để so sánh theo giá trị (so chuỗi thì `"10" < "9"`).

:::question pipeline-reading

:::question awk-average

Hai mẹo hiệu năng: `LC_ALL=C sort` nhanh hơn nhiều lần với file lớn vì so sánh từng byte thay vì theo quy tắc ngôn ngữ; và `xargs -P 8` hay `cmd &` rồi `wait` chạy nhiều việc song song.

## Gỡ lỗi script

- `bash -x script.sh` (hoặc `set -x` trong script) in từng lệnh **sau khi đã thay biến**, có dấu `+` ở đầu, ra stderr. Đây là cách nhanh nhất để thấy `rm $f` thật sự thành `rm run 1.log`.
- `bash -n script.sh` chỉ kiểm tra cú pháp, không chạy gì.
- **shellcheck** là công cụ phân tích tĩnh cho shell: nó bắt gần như mọi lỗi trong bài này (biến thiếu nháy, `for f in $(ls)`, `local x=$(cmd)`, `cd` không kiểm tra lỗi) và giải thích từng cảnh báo bằng một mã như SC2086. Nên chạy nó trên mọi script trước khi dùng thật, hoặc cho vào CI.

Với script khởi động một chương trình chạy lâu (server, job huấn luyện), nhớ quy tắc của bài tiến trình: dòng cuối là `exec python ... "$@"`, để chương trình nhận tín hiệu trực tiếp thay vì nằm sau một tiến trình bash.

## Khi nào thôi dùng shell

Shell tốt cho việc gọi chương trình và nối chúng lại. Nên chuyển sang Python khi:

- script dài quá khoảng 50-100 dòng, hay cần hàm có giá trị trả về phức tạp;
- cần cấu trúc dữ liệu (dict, list lồng nhau), số thực, JSON;
- cần xử lý lỗi chi tiết hơn "dừng khi có lỗi".

Một mẫu phổ biến: shell lo khởi động, biến môi trường và đường dẫn; Python lo logic.

## Bài tập

Script tổng hợp log dưới đây chạy đúng với tên file đơn giản, nhưng hỏng ngay khi gặp tên có khoảng trắng, thư mục không tồn tại, hay thư mục không có log nào. Sửa nó để đúng trong mọi trường hợp đó.

:::exercise debug-log-summary

## Tóm tắt

- Luôn đặt biến trong nháy kép; dùng `"$@"` và mảng `"${arr[@]}"` để giữ nguyên tham số. Duyệt file bằng glob, không bằng `ls`.
- `if` và `&&`/`||` dựa trên mã thoát. `[[ -e "$f" ]] || continue` chặn trường hợp glob không khớp gì.
- `set -euo pipefail` ở đầu mọi script, nhưng nhớ các ngoại lệ: lệnh trong điều kiện, `grep` không khớp, `(( i++ ))` từ 0.
- `trap '...' EXIT` để dọn dẹp; thông báo ra stderr; mã thoát khác 0 khi lỗi.
- `bash -x` để thấy lệnh thật sự chạy; shellcheck trước khi dùng; script khởi động kết thúc bằng `exec`.
- `grep`, `sed`, `awk`, `sort | uniq -c | sort -rn` giải quyết phần lớn việc phân tích log. Logic phức tạp thì chuyển sang Python.
