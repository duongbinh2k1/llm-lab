# Đối tượng và commit

Phần lớn người dùng Git thuộc một loạt lệnh mà không biết chúng làm gì bên dưới, nên khi có chuyện (rebase hỏng, "detached HEAD", repo phình lên 5 GB vì lỡ commit một checkpoint) thì chỉ còn cách xóa repo và clone lại. Thật ra lõi của Git rất nhỏ: một **kho đối tượng** (object store) trong đó mỗi đối tượng được định danh bằng hash của chính nội dung nó, cộng một ít **con trỏ** (ref) có tên trỏ vào kho đó. Bài này mở `.git/` ra và dựng lại một commit bằng tay.

## Định danh bằng nội dung

Git lưu mọi thứ dưới dạng **đối tượng** (object). ID của một đối tượng là hash SHA-1 của nội dung nó, kèm một phần đầu nhỏ:

$$
\text{id} = \text{SHA-1}(\texttt{"<type> <size>\textbackslash 0"} \;\|\; \text{nội dung})
$$

`<type>` là loại đối tượng, `<size>` là số byte của nội dung viết bằng chữ số thập phân, `\0` là một byte 0. Ví dụ, file chỉ chứa `hello` và một ký tự xuống dòng (6 byte):

```bash
$ printf 'hello\n' | git hash-object --stdin
ce013625030ba8dba906f756967f9e9ca394464a
```

```python
import hashlib
data = b"hello\n"
hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
# 'ce013625030ba8dba906f756967f9e9ca394464a'
```

Hai dòng trên cho cùng một kết quả, trên mọi máy, mọi lúc. Đó là **định danh bằng nội dung** (content addressing), và nó kéo theo ba hệ quả:

- **Không lưu trùng.** Cùng một file xuất hiện trong 1000 commit, hay trong 10 thư mục, chỉ có một đối tượng.
- **Kiểm tra toàn vẹn được.** Băm lại một đối tượng; ID không khớp nghĩa là dữ liệu đã hỏng. Git không băm lại ở mỗi lần đọc, nhưng `git fsck` kiểm tra cả kho, và có thể bật kiểm tra mọi đối tượng nhận qua mạng (`transfer.fsckObjects`).
- **Đối tượng không bao giờ sửa được.** Sửa một byte thì ra đối tượng khác, ID khác. Git chỉ thêm đối tượng mới, không sửa đối tượng cũ.

SHA-1 đã bị phá về mặt va chạm (SHAttered, 2017: hai file PDF khác nhau có cùng SHA-1). Git dùng một bản SHA-1 có phát hiện va chạm (sha1dc), và hỗ trợ định dạng repo dùng SHA-256 (`git init --object-format=sha256`), dù phần lớn repo và dịch vụ vẫn dùng SHA-1. Với mục đích của bài, hãy coi ID là duy nhất.

:::question blob-header

## Bốn loại đối tượng

| Loại | Nội dung | Tương ứng |
|---|---|---|
| **blob** | Các byte của một file, không có tên, không có quyền | Nội dung file |
| **tree** | Danh sách mục: quyền, tên, ID của blob hoặc tree con | Một thư mục |
| **commit** | ID của tree gốc, các commit cha, tác giả, thời điểm, thông điệp | Một ảnh chụp của cả dự án |
| **tag** | ID của một đối tượng khác, tên tag, người tạo, thông điệp | Tag có chú thích (`git tag -a`) |

Chú ý blob **không chứa tên file**. Tên nằm trong tree. Đổi tên một file không tạo blob mới, chỉ tạo tree mới.

### Tree

Mỗi mục của tree có dạng `<mode> <tên>\0<20 byte ID>`: chế độ viết bằng chữ số bát phân ASCII, một khoảng trắng, tên, byte 0, rồi ID ở dạng **20 byte nhị phân** (không phải 40 ký tự hex). Các chế độ hợp lệ:

| Mode | Nghĩa |
|---|---|
| `100644` | File thường |
| `100755` | File chạy được |
| `120000` | Symlink (blob chứa đường dẫn đích) |
| `40000` | Thư mục con (một tree). `git ls-tree` hiển thị là `040000`, nhưng trong đối tượng không có số 0 ở đầu |
| `160000` | Submodule: ID là một commit của repo khác |

Git chỉ ghi lại bit chạy được (755 hay 644), không ghi đủ bộ quyền `rwx` như ở bài trước. Các mục được **sắp theo tên tính bằng byte**, với một chi tiết hay bị quên: tên của tree con được so sánh như thể có thêm `/` ở cuối. Vì thế file `a.txt` đứng trước thư mục `a`, vì `.` (0x2E) nhỏ hơn `/` (0x2F). Thứ tự này là một phần của nội dung, nên viết sai thứ tự thì ra ID khác với Git.

Thư mục rỗng không có tree, vì không có gì để trỏ tới: Git không lưu thư mục rỗng, nên người ta hay đặt một file `.gitkeep` vào.

### Commit

Một commit là văn bản thuần. Commit đầu tiên của một repo chỉ có file `a.txt` chứa `hello`, do A tạo lúc 00:00 ngày 1/1/2026 giờ Việt Nam, là:

```text
tree 2e81171448eb9f2ee3821e3d447aa6b2fe3ddba1
parent 4a7c1e9e0a2b...            (không có ở commit đầu tiên; hai dòng ở commit merge)
author A <a@x> 1767200400 +0700
committer A <a@x> 1767200400 +0700

first
```

và ID của nó là `b89aefa15a2fbc98d359725bbe3dd3133e9500ba` trên mọi máy: bài tập sẽ tính lại đúng số này. Thời điểm là số giây kể từ 1970 (Unix time) cộng múi giờ. **author** là người viết thay đổi, **committer** là người tạo commit này; hai người khác nhau khi bạn rebase hay cherry-pick commit của người khác. Xem nội dung bất kỳ đối tượng nào bằng `git cat-file -p <id>`, loại của nó bằng `git cat-file -t <id>`.

Vì commit chứa ID của cha, và ID của commit là hash của chính văn bản đó, nên các commit tạo thành một **chuỗi hash** (giống blockchain, chỉ không có đồng thuận). Hệ quả quan trọng nhất của bài: **sửa một commit cũ thì ID của nó đổi, nên ID của mọi commit con cháu cũng đổi**. Không có cách "sửa" lịch sử: chỉ có thể tạo một lịch sử mới. Đó là bản chất của `commit --amend` và `rebase` ở bài sau.

:::question object-types

:::question tree-order

:::question amend-ids

## Dạo một vòng trong `.git/`

Sau `git init`, thêm hai file (`a.txt` và `src/m.py`) và commit một lần:

```text
.git/
├── HEAD                 ref: refs/heads/main
├── index                vùng chuẩn bị (staging area), dạng nhị phân
├── objects/
│   ├── ce/013625030b…   blob "hello\n"
│   ├── 89/…  8a/…  c9/… blob của m.py, tree src, tree gốc
│   ├── b9/…             commit
│   ├── info/
│   └── pack/
└── refs/
    ├── heads/main       ID của commit mới nhất trên main
    └── tags/
```

`git count-objects -v` báo **5 đối tượng**: 2 blob, 2 tree (gốc và `src`), 1 commit. Mỗi đối tượng là một file trong `objects/`, tên thư mục là 2 ký tự hex đầu của ID, tên file là 38 ký tự còn lại, nội dung là phần đầu + dữ liệu được nén bằng zlib. Đọc lại bằng Python:

```python
import zlib
raw = zlib.decompress(open(".git/objects/ce/013625030ba8dba906f756967f9e9ca394464a", "rb").read())
raw        # b'blob 6\x00hello\n'
```

Các file rời này gọi là **loose object**. Khi repo lớn dần, `git gc` gom chúng (Git tự chạy `git gc --auto` sau một số lệnh, khi số loose object vượt ngưỡng, mặc định khoảng 6700) vào **packfile** trong `objects/pack/`: một file chứa nhiều đối tượng, trong đó một đối tượng có thể được lưu dưới dạng **delta** so với một đối tượng giống nó, rồi nén. Nhờ vậy 1000 phiên bản của một file mã nguồn gần giống nhau chỉ tốn chỗ cỡ vài phiên bản. Delta hoạt động tốt với văn bản, rất kém với dữ liệu nhị phân đã nén hay số thực ngẫu nhiên như trọng số model: mỗi checkpoint được lưu gần như nguyên vẹn, **mãi mãi**, kể cả khi commit sau xóa nó đi (bài cuối nói cách xử lý).

:::question count-objects

## Ref, HEAD và nhánh

Kho đối tượng chỉ có ID 40 ký tự. Tên dễ nhớ nằm ở **ref**: một file nhỏ chứa một ID.

- `refs/heads/main` là **nhánh** main: chỉ là một file 41 byte chứa ID của commit mới nhất. Tạo nhánh là tạo một file; đó là lý do nhánh trong Git rẻ tới mức gần như miễn phí.
- `refs/tags/v1.0` là tag. Khác với nhánh, tag không tự di chuyển.
- `refs/remotes/origin/main` là bản ghi nhớ của Git về nhánh main trên remote `origin` lúc fetch gần nhất.
- `git gc`, `git pack-refs` và `git clone` có thể gom ref vào một file `packed-refs`, khi đó không còn file riêng trong `refs/heads/`; vì thế đừng đọc thẳng `refs/heads/` trong script: dùng `git rev-parse main` hoặc `git for-each-ref`.

**HEAD** là "bạn đang ở đâu". Thường nó là một **ref tượng trưng** (symbolic ref) trỏ tới một nhánh: `ref: refs/heads/main`. Khi bạn commit, Git tạo commit mới với cha là commit hiện tại, rồi dịch chuyển **nhánh mà HEAD trỏ tới** sang commit mới. HEAD không đổi, nhánh đổi.

`git checkout <id>` (hay `git switch --detach <id>`) cho HEAD chứa thẳng một ID thay vì tên nhánh: đó là **detached HEAD**. Bạn vẫn commit được, nhưng không có nhánh nào đi theo các commit mới. Chuyển sang nhánh khác thì không còn tên nào trỏ tới chúng, và sau một thời gian Git dọn chúng đi. Cứu lại thế nào là chuyện của bài cuối; muốn giữ thì tạo nhánh ngay: `git switch -c tên-nhánh`.

:::question branch-is-file

## Index: commit tiếp theo

Giữa thư mục làm việc và kho đối tượng có **index** (staging area, file `.git/index`): một danh sách phẳng các đường dẫn, mỗi đường dẫn kèm mode và ID blob, cộng thông tin để phát hiện nhanh file nào đã đổi (kích thước, thời điểm sửa). Index chính là **tree của commit tiếp theo**, ở dạng chưa đóng gói.

| Lệnh | Việc thật sự làm |
|---|---|
| `git add f` | Ghi nội dung `f` thành blob vào kho, cập nhật mục `f` trong index |
| `git commit` | Dựng tree từ index (`write-tree`), tạo commit với cha là HEAD (`commit-tree`), dịch nhánh hiện tại (`update-ref`) |
| `git status` | So ba thứ: HEAD với index ("Changes to be committed"), index với thư mục làm việc ("Changes not staged") |
| `git diff` | Thư mục làm việc so với index; `git diff --staged` là index so với HEAD |

Các lệnh có tên dễ nhớ như `add`, `commit` gọi là lệnh **porcelain**; các lệnh làm một việc nhỏ bên dưới như `hash-object`, `write-tree`, `commit-tree`, `update-ref`, `cat-file` gọi là lệnh **plumbing**. Dựng một commit hoàn toàn bằng plumbing. Commit cần tên và email; trong terminal của Lab hãy đặt một lần `git config --global user.name "Tên"` và `git config --global user.email "ban@example.com"`, nếu không `commit-tree` (và `git commit`) báo "unable to auto-detect email address".

```bash
blob=$(printf 'hello\n' | git hash-object -w --stdin)        # -w: ghi vào kho
tree=$(printf '100644 blob %s\ta.txt\n' "$blob" | git mktree)
commit=$(echo "first" | git commit-tree "$tree")             # thêm -p <cha> cho commit sau
git update-ref refs/heads/main "$commit"
```

Không có `add`, không có `commit`, không đụng tới thư mục làm việc, nhưng `git log main` hiện commit đó như thường. Các lệnh plumbing là nền để viết công cụ: chúng ổn định, đầu ra dễ đọc bằng máy, và không động tới thư mục làm việc hay nhánh của bạn khi bạn không yêu cầu.

:::question plumbing-order

## Commit ID và khả năng tái lập

Commit ID xác định **toàn bộ** cây mã nguồn: hai lần chạy cùng commit ID là cùng một bộ code, byte nào cũng giống nhau. Vì thế mọi hệ thống theo dõi thí nghiệm (W&B, MLflow, hay một file JSON tự ghi) đều lưu commit ID của mỗi lần chạy (mục 12.1, bài 1 nói những gì khác phải lưu cùng). Nhưng chỉ ID là chưa đủ: nếu thư mục làm việc có thay đổi chưa commit, lần chạy đó dùng code không nằm trong commit nào. Một script huấn luyện cẩn thận ghi lại cả hai:

```python
import subprocess

def code_version() -> dict[str, object]:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout != ""
    return {"commit": commit, "dirty": dirty}
```

Khi `dirty` đúng, `git diff HEAD` chưa đủ: nó bỏ qua file mới chưa được theo dõi, mà `--porcelain` lại tính là bẩn. Cách gọn nhất là chụp **cả** cây hiện tại thành một commit bằng plumbing, dùng một index tạm để không đụng tới index thật của bạn:

```bash
export GIT_INDEX_FILE="$(mktemp)"                  # an index of our own
git read-tree HEAD                                  # start from the current commit
git add -A                                          # stage every change, new files included
snapshot=$(git commit-tree "$(git write-tree)" -p HEAD -m "run snapshot")
git update-ref "refs/runs/$RUN_ID" "$snapshot"     # a ref so that gc keeps it
rm "$GIT_INDEX_FILE"; unset GIT_INDEX_FILE
```

Lần chạy ghi lại `snapshot`, và `git checkout $snapshot` dựng lại đúng code đã chạy. Ref `refs/runs/…` giữ commit đó khỏi bị dọn; đẩy nó lên remote (`git push origin 'refs/runs/*'`) nếu cần chia sẻ. Hoặc đơn giản hơn: từ chối chạy thí nghiệm "chính thức" từ một cây bẩn.

## Bài tập

Tự cài phép băm đối tượng của Git: blob, tree (đúng định dạng nhị phân và đúng thứ tự), commit, và đọc một loose object từ `.git/objects`. Test so kết quả của bạn với chính `git` chạy trên một repo tạm.

:::exercise git-objects

## Tóm tắt

- Git là kho đối tượng định danh bằng nội dung: ID = SHA-1 của `"<type> <size>\0"` + nội dung. Không lưu trùng, tự kiểm tra toàn vẹn, không sửa được.
- blob là nội dung file (không tên), tree là thư mục (mode, tên, ID 20 byte, sắp theo tên với tree con coi như có `/` ở cuối), commit là tree gốc + cha + tác giả + thông điệp.
- Commit chứa ID của cha, nên sửa một commit cũ đổi ID của mọi commit sau nó: lịch sử chỉ có thể viết mới.
- Nhánh là một file chứa một ID; HEAD trỏ tới nhánh hiện tại, hoặc thẳng tới một commit (detached).
- Index là tree của commit tiếp theo; `add` ghi blob, `commit` dựng tree, tạo commit, dịch nhánh.
- Packfile nén delta rất tốt cho văn bản, rất tệ cho checkpoint; mọi thứ đã commit nằm trong lịch sử mãi mãi.
- Ghi commit ID và trạng thái bẩn của cây cho mỗi lần chạy thí nghiệm.
