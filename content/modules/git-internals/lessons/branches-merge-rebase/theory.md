# Nhánh, merge và rebase

Bài trước cho thấy commit là một đối tượng chứa ID của các cha, và nhánh là một file chứa ID của một commit. Từ hai điều đó, mọi lệnh làm việc với nhiều nhánh (merge, rebase, cherry-pick, pull, push) đều quy về các thao tác trên một **đồ thị**. Bài này dựng đồ thị đó, rồi giải thích từng lệnh bằng nó, kể cả chuyện vì sao `git push` đôi khi bị từ chối và vì sao "đừng rebase những gì đã đẩy lên".

## Đồ thị commit

Mỗi commit trỏ tới các cha của nó. Nối các mũi tên lại ta có một **đồ thị có hướng không chu trình** (DAG): không thể có vòng, vì một commit chỉ có thể nhắc tới cha đã tồn tại trước nó (ID của cha nằm trong nội dung con). Commit đầu tiên (root) không có cha; commit thường có một cha; **commit merge** có hai cha hoặc hơn.

```text
A ─ B ─ C ─ F        main
     \     /
      D ─ E          exp
```

Ở đây `F` là commit merge với hai cha `C` và `E`. **Tổ tiên** (ancestor) của một commit là mọi commit đi tới được bằng cách lần theo các mũi tên cha; Git coi mỗi commit là tổ tiên của chính nó. Tổ tiên của `E` là `{E, D, B, A}`.

`git log --oneline --graph --all` vẽ đồ thị này trong terminal. Vài ký pháp để chỉ các tập commit:

| Ký pháp | Nghĩa | Ví dụ thường dùng |
|---|---|---|
| `main~2` | Cha của cha của main (đi theo cha thứ nhất) | `git reset HEAD~1` |
| `F^2` | Cha thứ hai của commit merge `F` | Xem nhánh đã được merge vào |
| `main..exp` | Commit tới được từ `exp` nhưng **không** tới được từ `main` | `git log main..exp`: exp có gì mà main chưa có |
| `main...exp` | Với `git log`: tới được từ một trong hai nhưng không phải cả hai. Riêng `git diff main...exp` nghĩa là diff từ merge base tới exp | `git diff main...exp`: thay đổi của riêng exp kể từ lúc tách |

:::question range-notation

## Merge base

**Merge base** của hai commit là tổ tiên chung **tốt nhất**: một tổ tiên chung mà không phải là tổ tiên của một tổ tiên chung khác. Trong trường hợp thường gặp, đó là điểm hai nhánh tách ra. Ở hình trên, trước khi merge, merge base của `C` và `E` là `B`.

Tính bằng tay: lấy tập tổ tiên của mỗi bên, giao lại thành tập tổ tiên chung, rồi bỏ những commit là tổ tiên (thật sự) của một commit khác trong tập đó. Phần còn lại là các merge base. Thường chỉ có một, nhưng với "criss-cross merge" (hai nhánh từng merge qua lại lẫn nhau) có thể có hai. `git merge-base --all X Y` liệt kê tất cả.

Merge base là đầu vào quan trọng nhất của một lần merge, như mục sau cho thấy.

:::question merge-base-value

## Merge

`git merge exp` khi đang ở `main` có ba trường hợp. Trường hợp tầm thường: exp là tổ tiên của main (main đã có mọi thứ của exp), Git báo "Already up to date" và không làm gì. Hai trường hợp còn lại:

**Fast-forward.** Nếu `main` là tổ tiên của `exp` (main không có commit nào mà exp chưa có), không có gì để gộp: Git chỉ dịch `main` tới chỗ `exp`. Không có commit mới. `git merge --no-ff` buộc tạo một commit merge kể cả khi fast-forward được, để lịch sử giữ dấu "đây từng là một nhánh".

**Merge ba chiều** (three-way merge). Nếu hai nhánh đều có commit riêng, Git lấy ba phiên bản của mỗi file: ở **merge base**, ở `main` (gọi là *ours*), ở `exp` (*theirs*). Với từng đoạn của file:

| Base | Ours | Theirs | Kết quả |
|---|---|---|---|
| X | X | X | X |
| X | Y | X | Y (chỉ ours sửa) |
| X | X | Z | Z (chỉ theirs sửa) |
| X | Y | Y | Y (hai bên sửa giống nhau) |
| X | Y | Z | **Xung đột** |

Đó là lý do cần base: chỉ nhìn hai phiên bản Y và X thì không biết bên nào đã sửa. Nếu mọi đoạn đều giải quyết được, Git tạo một **commit merge** có hai cha (ours trước, theirs sau). Từ Git 2.34, thuật toán mặc định là `ort`; nó còn xử lý cả đổi tên file và trường hợp có nhiều merge base (gộp chúng thành một base ảo trước).

### Xung đột

Khi cả hai bên sửa cùng một đoạn, Git dừng lại, ghi các bên vào file và để bạn quyết định. Với `git config merge.conflictStyle zdiff3`, bạn thấy cả phiên bản base, điều gần như bắt buộc để hiểu mỗi bên đã muốn gì:

```text
<<<<<<< HEAD
lr = 5e-4
||||||| 96c9b12
lr = 1e-3
=======
lr = 3e-4
>>>>>>> exp
batch = 32
```

Đọc: gốc là `1e-3`; main đổi thành `5e-4`, exp đổi thành `3e-4`. Sửa file thành nội dung đúng (xóa hết các dòng đánh dấu), `git add cfg.py`, rồi `git commit` (hoặc `git merge --continue`). `git merge --abort` quay về trạng thái trước khi merge.

Xung đột là xung đột **văn bản**, không phải xung đột ngữ nghĩa. Git vui vẻ merge một nhánh đổi tên hàm `load_data` thành `load_dataset` và một nhánh thêm lời gọi mới tới `load_data`: không có đoạn nào đụng nhau, merge "thành công", và code hỏng. Chỉ test mới bắt được loại lỗi này, nên luôn chạy test **sau** merge, không chỉ trên từng nhánh.

:::question three-way

:::question conflict-reading

## Rebase

`git rebase main` khi đang ở `exp` làm việc khác hẳn: thay vì gộp hai lịch sử, nó **viết lại** các commit của exp như thể chúng được bắt đầu từ đỉnh của main.

```text
Trước:   A ─ B ─ C          main          Sau:   A ─ B ─ C                main
              \                                           \
               D ─ E        exp                            D' ─ E'        exp
```

Từng bước:

1. Tìm các commit của exp không có trong main: `main..exp`, tức `D` và `E`.
2. Chuyển HEAD tới `C`.
3. Áp lần lượt thay đổi của `D` lên `C`, tạo commit mới `D'`; rồi thay đổi của `E` lên `D'`, tạo `E'`. Mỗi bước là một **cherry-pick**: một lần merge ba chiều thu nhỏ với base là **cha của commit được áp** (ours là đỉnh hiện tại, theirs là commit đó), nên có thể xung đột ở từng commit (`git rebase --continue` sau khi sửa, `--abort` để bỏ). Rebase còn tự bỏ qua những commit mà thay đổi đã có sẵn ở main (so bằng patch-id, ví dụ khi ai đó đã cherry-pick nó), và mặc định làm phẳng các commit merge của nhánh (bỏ chúng, chỉ áp các commit thường; muốn giữ thì dùng `--rebase-merges`).
4. Dịch nhánh exp sang `E'`.

`D'` có cùng thay đổi với `D` nhưng là **commit khác**: cha khác nên ID khác (bài trước), thường committer date cũng khác. `D` và `E` vẫn nằm trong kho, chỉ không còn nhánh nào trỏ tới.

Kết quả là lịch sử thẳng, dễ đọc, và nhánh exp giờ fast-forward được vào main. Cái giá: lịch sử bị viết lại. Nếu ai đó đã lấy `D`, `E` về và làm tiếp trên đó, lịch sử của họ và của bạn giờ tách nhau, và lần merge tiếp theo sẽ kéo cả `D, E` lẫn `D', E'` (cùng thay đổi, hai lần). Từ đó có **quy tắc vàng**: chỉ rebase những commit chưa ai khác dựa vào, thường là nhánh riêng của bạn chưa đẩy, hoặc nhánh feature chỉ bạn làm.

Các biến thể hay dùng:

- `git rebase -i main`: rebase tương tác, sửa danh sách commit trước khi áp: `squash`/`fixup` (gộp vào commit trước), `reword` (sửa thông điệp), `drop`, đổi thứ tự. Dùng để dọn một nhánh nhiều commit "wip" trước khi mở PR.
- `git rebase --onto main old-base exp`: chỉ chuyển các commit `old-base..exp` sang main. Hữu ích khi nhánh của bạn tách ra từ một nhánh khác đã bị squash-merge.
- `git cherry-pick <commit>`: áp thay đổi của một commit lên nhánh hiện tại, tạo commit mới. Ví dụ: mang một bản sửa lỗi từ main sang nhánh release.
- `git revert <commit>`: tạo commit **mới** làm ngược lại một commit cũ. Khác rebase, revert không viết lại lịch sử, nên là cách đúng để hoàn tác thứ đã đẩy lên.

:::question rebase-ids

:::question undo-published

## Remote, fetch, pull, push

Remote là một repo khác (thường trên GitHub) mà repo của bạn biết địa chỉ. Git không "đồng bộ" với remote một cách liên tục; nó trao đổi đối tượng và ref vào những lúc bạn ra lệnh:

- `git fetch origin`: tải các đối tượng mới và cập nhật **ref theo dõi từ xa** `origin/main`, `origin/exp`… Nhánh `main` của bạn không bị đụng tới.
- `git pull`: `fetch`, rồi gộp nhánh theo dõi (upstream) vào nhánh hiện tại, bằng merge hoặc rebase tùy cấu hình (`git pull --rebase`, hay `git config pull.rebase true`). Từ khoảng Git 2.33, nếu hai bên đã rẽ nhánh mà bạn chưa cấu hình `pull.rebase` hay `pull.ff`, `git pull` dừng với lỗi và yêu cầu bạn chọn: nó không tự quyết thay bạn nữa.
- `git push origin main`: gửi các đối tượng còn thiếu, rồi đề nghị remote dịch `main` của nó sang commit của bạn. Remote **chỉ chấp nhận nếu đó là fast-forward**: commit cũ của remote phải là tổ tiên của commit mới. Nếu ai đó đã đẩy commit mới trước bạn, push bị từ chối ("non-fast-forward"); bạn phải fetch, gộp (merge hoặc rebase), rồi đẩy lại.

`git push --force` bỏ qua kiểm tra đó và ghi đè nhánh trên remote: commit của người khác vừa đẩy lên có thể biến mất khỏi nhánh. Sau khi rebase một nhánh đã đẩy, dùng `git push --force-with-lease`: nó chỉ ghi đè nếu nhánh trên remote vẫn đúng là commit mà `origin/<nhánh>` của bạn đang ghi nhớ. Lưu ý kẽ hở: nếu một lần `fetch` chạy ngầm (nhiều IDE tự fetch định kỳ) đã cập nhật `origin/<nhánh>`, lease vẫn qua dù bạn chưa từng nhìn thấy commit mới đó. Thêm `--force-if-includes` (Git 2.30 trở lên) để Git kiểm tra thêm rằng commit trên remote đã nằm trong lịch sử nhánh của bạn, hoặc ghi rõ commit bạn mong đợi: `--force-with-lease=exp:<id>`.

:::question push-rejected

## Chọn merge hay rebase

Không có đáp án chung; các nhóm thường chọn một quy ước:

- **Merge commit**: giữ nguyên lịch sử thật, biết chính xác nhánh nào vào lúc nào; đồ thị rối khi nhiều người làm song song.
- **Rebase rồi fast-forward**: lịch sử thẳng; mỗi commit cần tự đứng được (build và test qua), nếu không `bisect` ở bài sau sẽ vấp phải những commit hỏng ở giữa.
- **Squash merge** (mặc định của nhiều dự án trên GitHub): cả nhánh thành một commit trên main. Lịch sử main gọn, mỗi commit là một PR, dễ revert; mất các bước nhỏ bên trong PR.

Với repo nghiên cứu và huấn luyện, một quy ước hữu ích: nhánh ngắn ngày, squash merge, và **commit ID ghi trong mọi lần chạy thí nghiệm quan trọng**. Cẩn thận: thí nghiệm thường chạy trên nhánh feature, và sau squash merge cùng việc xóa nhánh, các commit đó không còn ref nào trỏ tới, rồi bị `gc` dọn đi. ID đã ghi thành vô dụng. Với lần chạy cần giữ, gắn tag (`git tag run-2026-03-01 <id>`) hoặc một ref riêng như `refs/runs/<id>` (bài trước) và đẩy nó lên remote.

## Bài tập

Tự cài các phép tính trên đồ thị commit mà Git dùng: tập tổ tiên, kiểm tra tổ tiên (điều kiện fast-forward của `push`), merge base (kể cả trường hợp có hai), và `a..b`. Test so kết quả với `git merge-base` và `git rev-list` trên một repo thật, và có một lịch sử 5 000 commit nên đệ quy hay thuật toán bậc hai sẽ không qua.

:::exercise merge-base

## Tóm tắt

- Commit và các cha tạo thành một DAG. `a..b` là những gì b có mà a không có; `a...b` là phần khác nhau của hai bên.
- Merge base là tổ tiên chung tốt nhất; merge ba chiều so từng đoạn với base để biết bên nào đã sửa, xung đột khi cả hai sửa cùng chỗ. Bật `zdiff3` để thấy cả base.
- Fast-forward chỉ dịch nhánh; push chỉ được nhận khi là fast-forward, trừ khi ép bằng `--force` (hãy dùng `--force-with-lease`, tốt hơn nữa là kèm `--force-if-includes`).
- Rebase áp lại từng commit thành commit mới (ID mới). Không rebase thứ người khác đã dựa vào; hoàn tác thứ đã đẩy bằng `revert`.
- Merge thành công về văn bản không có nghĩa là code đúng: chạy test sau khi merge.
