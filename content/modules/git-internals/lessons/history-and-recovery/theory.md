# Lịch sử, cứu hộ và những thứ không nên commit

Hai bài trước dựng lên một sự thật đơn giản: Git chỉ **thêm** đối tượng, không sửa đối tượng cũ, và mọi thao tác trên nhánh chỉ là dịch con trỏ. Bài này khai thác sự thật đó theo hai chiều. Chiều tốt: gần như không có gì thật sự mất. Một `reset --hard` nhầm hay một lần rebase hỏng đều cứu được, và một lỗi lạ xuất hiện "đâu đó trong 300 commit gần đây" tìm được bằng khoảng chín lần chạy test. Chiều xấu: thứ đã commit thì cũng không mất, kể cả một checkpoint 4 GB hay một API key bạn muốn nó biến mất.

## Ba kiểu `reset`

`git reset <commit>` dịch **nhánh hiện tại** tới `<commit>` (HEAD đi theo vì nó trỏ vào nhánh). Ba chế độ khác nhau ở chỗ nó có đụng tới index và thư mục làm việc hay không:

| Lệnh | Nhánh | Index | Thư mục làm việc | Dùng khi |
|---|---|---|---|---|
| `git reset --soft HEAD~1` | Dịch | Giữ | Giữ | Gộp lại commit vừa tạo: thay đổi vẫn đã được stage, commit lại là xong |
| `git reset HEAD~1` (`--mixed`, mặc định) | Dịch | Đặt theo commit đích | Giữ | Bỏ commit, giữ thay đổi ở dạng chưa stage để sắp xếp lại |
| `git reset --hard HEAD~1` | Dịch | Đặt theo commit đích | **Đặt theo commit đích** | Vứt hẳn commit và mọi thay đổi chưa commit |

Chỉ `--hard` phá dữ liệu, và chỉ phá phần **chưa commit**: file đang sửa dở mà chưa từng `add` thì không có blob nào trong kho, mất là mất. Phần đã commit thì vẫn còn, như mục sau cho thấy. Ngược lại, `--hard` không đụng tới file **chưa được theo dõi** (untracked): chúng nằm nguyên tại chỗ. Muốn dọn cả chúng thì dùng `git clean -n` (xem trước) rồi `git clean -fd`, và lệnh này thì xóa thật.

Các lệnh liên quan: `git restore file` bỏ thay đổi chưa stage của một file (lấy lại bản trong index); `git restore --staged file` bỏ stage (lấy lại bản trong HEAD cho index); `git stash` cất tạm các thay đổi chưa commit của file đã được theo dõi (thành hai commit đặc biệt: một cho index, một cho thư mục làm việc, lưu ở `refs/stash`) rồi trả thư mục về sạch, `git stash pop` lấy lại. File mới chưa theo dõi không được cất trừ khi thêm `-u`.

:::question reset-modes

## Reflog: nhật ký của các con trỏ

Mỗi lần HEAD hay một nhánh dịch chuyển (commit, reset, rebase, checkout, merge, pull), Git ghi một dòng vào **reflog** (`.git/logs/HEAD`, `.git/logs/refs/heads/<nhánh>`). Sau ba commit rồi một `reset --hard HEAD~2`:

```text
$ git reflog
98418b8 HEAD@{0}: reset: moving to HEAD~2
1079940 HEAD@{1}: commit: c3
ca0d97f HEAD@{2}: commit: c2
98418b8 HEAD@{3}: commit (initial): c1
```

Commit `c3` không còn nhánh nào trỏ tới, nhưng vẫn nằm trong kho, và reflog nhớ ID của nó. Cứu lại:

```bash
git reset --hard HEAD@{1}       # hoặc: git reset --hard 1079940
git branch rescue 1079940       # hoặc giữ nhánh hiện tại, tạo nhánh mới ở chỗ cũ
```

Cùng cách đó cứu được một rebase hỏng (trong `git reflog`, mới nhất ở trên cùng; commit cần lấy lại nằm ở dòng **ngay bên dưới** dòng "rebase (start)" đầu tiên của lần rebase đó. Nhanh hơn: ngay sau rebase, `ORIG_HEAD` trỏ vào đỉnh cũ của nhánh, nên `git reset --hard ORIG_HEAD` hoàn tác được; reflog riêng của nhánh, `exp@{1}`, cũng là vị trí trước đó của nó), một nhánh lỡ xóa (`git branch -D` in ra ID của nhánh vừa xóa; reflog của HEAD cũng có), hay commit làm trong detached HEAD rồi bỏ đi. Ký pháp `main@{2.hours.ago}` cũng dùng được.

Giới hạn cần biết:

- Reflog là **cục bộ**: không đi theo `push`, `clone` không có reflog của người khác.
- Nó hết hạn: mặc định 90 ngày cho mục còn tới được từ một nhánh, 30 ngày cho mục không còn tới được (`gc.reflogExpire`, `gc.reflogExpireUnreachable`). Khi không còn mục reflog nào trỏ tới, đối tượng không còn ai trỏ tới bị `git gc` xóa, nếu file của nó đã cũ hơn 2 tuần (`gc.pruneExpire`, tính theo thời điểm file đối tượng được ghi).
- Thay đổi chưa từng commit hay stage không có trong reflog. Nếu đã `git add` rồi mới mất, blob vẫn có trong kho: `git fsck --lost-found` liệt kê các đối tượng lơ lửng (dangling).

:::question reflog-rescue

## Bisect: tìm commit gây lỗi bằng tìm kiếm nhị phân

Loss của bản huấn luyện tối nay phân kỳ, còn bản tuần trước thì không. Ở giữa có 300 commit. Đọc diff của 300 commit là không thể; chạy thử từng commit là 300 lần chạy. **`git bisect`** dùng tìm kiếm nhị phân trên lịch sử: biết một commit tốt và một commit xấu, nó chọn commit ở giữa để bạn thử, rồi bỏ đi một nửa tùy kết quả.

```bash
git bisect start
git bisect bad HEAD               # bản hiện tại hỏng
git bisect good v1.3              # bản này chạy tốt
# Git checkout một commit ở giữa; bạn chạy thử rồi báo:
git bisect good                   # hoặc: git bisect bad
# … lặp lại cho tới khi Git in "<id> is the first bad commit"
git bisect reset                  # quay về nhánh ban đầu
```

Với $n$ commit chưa biết nằm giữa, commit xấu đầu tiên là một trong $n + 1$ vị trí (một trong $n$ commit đó, hoặc chính commit xấu đã biết), nên số lần thử trong trường hợp xấu nhất là $\lceil \log_2 (n + 1) \rceil$: 300 commit cần 9 lần. Điều kiện để kết quả đúng: lỗi phải **đơn điệu**, tức mọi commit sau commit gây lỗi đều lỗi (nếu lỗi xuất hiện rồi biến mất rồi xuất hiện lại, bisect chỉ trả về **một** điểm chuyển từ tốt sang xấu). Với lịch sử có merge, Git chia đôi theo số commit trên đồ thị chứ không theo một đường thẳng, nhưng ý tưởng giống hệt.

Tự động hóa hoàn toàn bằng `git bisect run <lệnh>`: Git chạy lệnh ở mỗi bước và đọc **mã thoát** (mục 0.1, bài 1):

| Mã thoát | Nghĩa với bisect |
|---|---|
| 0 | Commit tốt |
| 1-127, trừ 125 | Commit xấu |
| 125 | Không thử được (build hỏng vì lý do khác): **bỏ qua** commit này, thử commit lân cận |
| 128 trở lên | Dừng bisect (lỗi nghiêm trọng của chính script thử) |

Nên một script thử cho bài toán "loss phân kỳ" trông như sau. Chú ý nó trả 125 khi không cài được dependencies, để một commit có `requirements.txt` hỏng không bị coi là "commit gây phân kỳ":

```bash
#!/usr/bin/env bash
pip install -q -e . || exit 125
python train.py --steps 200 --seed 0 --check-loss-below 4.0    # thoát 1 nếu loss vượt ngưỡng
```

Vài kinh nghiệm: làm cho phép thử **nhanh và tất định** (ít bước, cố định seed, tắt những nguồn ngẫu nhiên khác), vì nó chạy khoảng $\log_2 n$ lần. Không làm tất định được thì phải lặp lại nó ở mỗi commit: mục 28–30, bài 3 tính số lần. Ba cái bẫy của `bisect run`:

- Script thử phải nằm **ngoài** repo (hoặc ít nhất không bị theo dõi): mỗi bước Git checkout một commit khác, và một script nằm trong repo có thể bị đổi hay biến mất ở những commit cũ.
- Script thiếu hay không có quyền chạy cho mã 127 hay 126, mà bisect coi là **xấu**: mọi commit đều "xấu" và kết quả vô nghĩa. Chạy thử script một lần bằng tay trước.
- Một lần huấn luyện bị OOM killer giết thoát với 137, từ 128 trở lên, nên bisect **dừng hẳn**. Bắt trường hợp đó trong script và quy về 125 hay 1 tùy ý nghĩa.

Và đó là lý do mỗi commit trên main nên tự build được: một lịch sử đầy commit "wip" hỏng biến bisect thành một chuỗi 125.

:::question bisect-steps

:::question bisect-exit

## Những thứ không nên commit

Vì mọi đối tượng đã commit nằm trong lịch sử mãi mãi (và trong mọi bản clone), có ba loại thứ không bao giờ nên vào repo.

**File lớn và nhị phân thay đổi thường xuyên**: checkpoint, dataset, file `.npy`, log của TensorBoard. Delta compression của packfile gần như không nén được chúng (bài đầu). Commit một checkpoint 2 GB rồi xóa ở commit sau: repo vẫn nặng thêm 2 GB với mọi người clone về, mãi mãi. GitHub cảnh báo với file trên 50 MB và từ chối file trên 100 MB. Cách đúng:

- `.gitignore` chặn ngay từ đầu: `checkpoints/`, `wandb/`, `*.pt`, `*.safetensors`, `data/`. File `.gitignore` chỉ có tác dụng với file **chưa** được theo dõi; một file đã commit thì phải `git rm --cached` nó trước.
- Lưu checkpoint và dữ liệu ở nơi dành cho chúng (object storage, Hugging Face Hub, một hệ thống quản lý dữ liệu như DVC), và commit **con trỏ**: đường dẫn, phiên bản, hash.
- **Git LFS** là một cách làm sẵn: file khớp mẫu (`git lfs track "*.safetensors"`) được thay bằng một file con trỏ nhỏ trong repo, nội dung thật nằm trên một máy chủ LFS và chỉ được tải khi checkout.

**Bí mật**: API key, token, mật khẩu, file `.env`. Một khi đã đẩy lên một remote (dù chỉ vài giây, dù repo riêng tư), hãy coi bí mật đó **đã lộ**: đã có người hay bot có thể đã clone, và các dịch vụ quét bí mật tự động quét các repo công khai liên tục. Việc đầu tiên là **thu hồi và tạo lại** (rotate) bí mật đó ở nhà cung cấp. Xem nhật ký sử dụng của nhà cung cấp để biết bí mật đã bị dùng chưa. Xóa nó khỏi lịch sử chỉ là việc tiếp theo, và đòi hỏi viết lại toàn bộ lịch sử từ commit đó bằng `git filter-repo` (cài riêng, không đi kèm Git): `--invert-paths --path .env` để bỏ cả file, `--replace-text` khi key nằm lẫn trong một file code. Rồi force-push và mọi người clone lại, vì mọi commit ID từ đó trở đi đều đổi (bài đầu). Kể cả vậy, trên GitHub các commit cũ vẫn có thể truy cập bằng ID qua fork, qua `refs/pull/*` của các pull request và qua các trang đã cache, cho tới khi bộ phận hỗ trợ của GitHub dọn chúng: thêm một lý do để coi việc thu hồi, không phải việc xóa, là biện pháp thật sự. Phòng ngừa: `.env` trong `.gitignore`, đọc bí mật từ biến môi trường, và một **pre-commit hook** quét bí mật (gitleaks, detect-secrets) trước mỗi commit.

**File sinh ra**: `__pycache__/`, `build/`, `.venv/`, notebook có output lớn. Chúng làm diff nhiễu và gây xung đột vô nghĩa. Với notebook, xóa output trước khi commit (`nbstripout`) hoặc giữ logic trong file `.py`.

:::question never-commit

:::question secret-leak

## Làm việc với repo lớn và nhiều thí nghiệm

Vài công cụ ít người biết nhưng dùng hằng ngày khi làm việc với code huấn luyện và model:

- **Clone nông và clone một phần.** `git clone --depth 1` chỉ lấy commit mới nhất (đủ để chạy, không có lịch sử). `git clone --filter=blob:none` lấy đủ commit và tree nhưng chỉ tải blob khi thật sự cần (khi checkout hay xem diff): có đủ lịch sử để `log` và `bisect` mà không tải mọi phiên bản của mọi file. `git sparse-checkout set src/ configs/` chỉ đưa vài thư mục ra thư mục làm việc.
- **Repo model trên Hugging Face** là repo Git dùng LFS cho trọng số. `GIT_LFS_SKIP_SMUDGE=1 git clone …` chỉ lấy các file con trỏ, rồi `git lfs pull --include "*.json"` tải đúng những file cần. Thường thì `huggingface-cli download` hay thư viện `huggingface_hub` tiện hơn clone.
- **Nhiều bản làm việc cùng lúc.** `git worktree add ../exp-lr exp-lr` tạo thêm một thư mục làm việc cho nhánh `exp-lr`, dùng chung kho đối tượng với repo chính. Chạy song song hai thí nghiệm trên hai nhánh mà không phải `stash` và checkout qua lại, và không có nguy cơ một job đang chạy đọc phải code vừa bị đổi nhánh dưới chân nó.
- **Tìm trong lịch sử.** `git log -S "warmup_steps"` liệt kê các commit làm thay đổi **số lần xuất hiện** của chuỗi đó (thêm hay xóa nó); `git log -G "lr\s*="` tìm theo regex trong diff; `git blame -L 40,60 train.py` cho biết commit nào viết từng dòng; `git log --follow -p file` theo một file qua các lần đổi tên.
- **Windows và WSL2.** Windows dùng `CRLF` cho cuối dòng, Linux dùng `LF`; một script shell có `CRLF` chạy trên Linux báo lỗi khó hiểu như `$'\r': command not found`. Ghi rõ trong `.gitattributes` (`* text=auto eol=lf`, `*.sh text eol=lf`) thay vì dựa vào `core.autocrlf` của từng máy. Repo đặt trên ổ Windows (`/mnt/c/…`) dưới WSL2 còn chậm hơn nhiều và làm Git thấy mọi file đổi bit chạy được; hãy để repo trong filesystem của WSL (`~/…`), hoặc đặt `core.filemode false` nếu buộc phải dùng `/mnt/c`.

:::question worktree-use

## Bài tập

Một hàm bisect viết tay để tìm commit đầu tiên làm hỏng một phép thử có ba lỗi: trả về sai commit ở một số độ dài lịch sử, gọi phép thử (một lần chạy huấn luyện ngắn) nhiều hơn cần thiết, và coi một commit "không thử được" là commit tốt. Sửa nó.

:::exercise debug-bisect

## Tóm tắt

- `reset --soft` chỉ dịch nhánh, `--mixed` thêm index, `--hard` thêm cả thư mục làm việc; chỉ phần chưa commit là thật sự mất.
- Reflog ghi mọi lần HEAD và nhánh dịch chuyển: cứu commit sau reset, rebase, xóa nhánh bằng `git reset --hard HEAD@{n}` hay `git branch`. Nó là cục bộ và hết hạn (90/30 ngày).
- `git bisect` tìm commit gây lỗi trong khoảng $\log_2 n$ lần thử; `bisect run` đọc mã thoát: 0 tốt, 1-127 xấu, 125 bỏ qua. Phép thử phải nhanh, tất định, và lỗi phải đơn điệu.
- Không commit file lớn, bí mật, file sinh ra: dùng `.gitignore`, LFS hay kho dữ liệu riêng. Bí mật đã đẩy lên thì thu hồi trước, xóa khỏi lịch sử sau.
- Clone một phần, sparse checkout, worktree, `log -S` và `.gitattributes` giúp làm việc với repo lớn, nhiều thí nghiệm, và giữa Windows với Linux.
