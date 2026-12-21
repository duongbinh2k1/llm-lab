# Bảng băm

`dict` và `set` là cấu trúc dữ liệu được dùng nhiều nhất trong Python: biến toàn cục, thuộc tính đối tượng, từ vựng của tokenizer, bộ đếm tần suất, khử trùng lặp dữ liệu, bộ nhớ đệm. Chúng cho tra cứu, chèn, xóa trong thời gian $O(1)$ **trung bình**, bất kể có bao nhiêu khóa. Bài này mở hộp đen đó: hàm băm, va chạm và hai cách xử lý, hệ số tải và vì sao bảng phải giãn ra, xóa trong địa chỉ mở và "bia mộ", `dict` của CPython được xây thế nào, hợp đồng giữa `__hash__` và `__eq__`, và vài cái bẫy riêng của công việc ML, như dùng `hash()` để chia tập huấn luyện.

## Từ mảng tới bảng băm

Nếu khóa là số nguyên nhỏ, từ 0 tới $m - 1$, ta chỉ cần một mảng: phần tử của khóa $k$ nằm ở ô $k$, tra cứu $O(1)$. Bảng băm tổng quát hóa ý đó cho khóa bất kỳ (chuỗi, tuple, đối tượng): một **hàm băm** $h$ biến khóa thành một số nguyên, và ô của khóa là $h(k) \bmod m$, với $m$ là số ô (dung lượng). Khi $m$ là lũy thừa của 2, phép mod là phép AND rẻ tiền: `h & (m - 1)`.

Một hàm băm tốt phải: **tất định** (cùng khóa luôn cho cùng giá trị, ít nhất trong một tiến trình), **nhanh**, và **rải đều** các khóa khác nhau ra các ô. Nhưng vì có vô số khóa mà chỉ $m$ ô, hai khóa khác nhau rơi vào cùng một ô (**va chạm**, collision) là chuyện chắc chắn xảy ra, và xảy ra **sớm** hơn trực giác. Đó là **nghịch lý ngày sinh**: chỉ cần 23 người là xác suất hai người trùng ngày sinh vượt 50%. Tổng quát, với $m$ ô và hàm băm ngẫu nhiên, va chạm đầu tiên đến sau khoảng $\sqrt{\pi m / 2}$ khóa: với $m = 2^{32}$, chỉ khoảng 82 000 khóa. Vì vậy mọi bảng băm đều phải xử lý va chạm.

:::question birthday

## Hai cách xử lý va chạm

**Nối chuỗi** (separate chaining): mỗi ô giữ một danh sách các cặp khóa, giá trị rơi vào đó. Tra cứu: băm ra ô, duyệt danh sách của ô. Đơn giản, xóa dễ, chịu được bảng khá đầy. Nhược điểm là mỗi phần tử là một nút cấp phát riêng, và duyệt danh sách là pointer chasing (bài trước). `std::unordered_map` của C++ làm theo cách này, và nó chậm hơn đáng kể so với các bảng địa chỉ mở hiện đại chính vì lý do đó.

**Địa chỉ mở** (open addressing): mọi phần tử nằm ngay trong mảng ô. Nếu ô $h(k)$ đã có khóa khác, thử ô khác theo một **dãy dò** (probe sequence) cố định, tới khi gặp khóa $k$ (tìm thấy) hay một ô trống (không có). Các cách dò:

- **Dò tuyến tính**: $h, h+1, h+2, \dots$ Thân thiện với cache nhất (các ô dò liền nhau), nhưng sinh **cụm sơ cấp** (primary clustering): các khóa va chạm nối thành những đoạn dài liên tiếp, và đoạn càng dài càng dễ bị nối thêm.
- **Dò bậc hai** $h + i^2$, hay **băm kép** $h_1 + i \cdot h_2(k)$: phá cụm, đổi lại kém cục bộ hơn.
- CPython dùng một biến thể riêng (mục sau).

Số lần dò phụ thuộc vào **hệ số tải** $\alpha = n / m$ (tỉ lệ ô đã dùng). Với dò tuyến tính và hàm băm tốt, số ô phải xem trung bình là (Knuth):

$$\text{tìm thấy} \approx \frac{1}{2}\left(1 + \frac{1}{1 - \alpha}\right), \qquad \text{không có} \approx \frac{1}{2}\left(1 + \frac{1}{(1 - \alpha)^2}\right).$$

Mô phỏng với 65 536 ô và khóa là chuỗi ngẫu nhiên, khớp gần như tuyệt đối:

| $\alpha$ | Tìm thấy (đo / công thức) | Không có (đo / công thức) |
|---|---|---|
| 0,5 | 1,49 / 1,5 | 2,47 / 2,5 |
| 2/3 | 1,98 / 2,0 | 4,8 / 5,0 |
| 0,9 | 5,44 / 5,5 | 47 / 50,5 |

Từ 2/3 lên 0,9, tra một khóa không có đắt lên gấp 10. Vì vậy bảng địa chỉ mở luôn giữ $\alpha$ dưới một ngưỡng, thường từ 1/2 tới 7/8, và khi vượt ngưỡng thì **giãn ra**: cấp mảng gấp đôi và chèn lại mọi khóa (vị trí phụ thuộc $m$, nên không chép nguyên được). Giống mảng động, việc giãn nở theo hệ số làm chi phí khấu hao vẫn $O(1)$ mỗi lần chèn.

Lưu ý chữ "trung bình": $O(1)$ ở đây là kỳ vọng với giả định hàm băm rải đều. Trường hợp xấu nhất, mọi khóa cùng một giá trị băm, mọi thao tác là $O(n)$, và $n$ lần chèn là $O(n^2)$.

:::question probe-count

### Xóa trong địa chỉ mở: bia mộ

Xóa không thể chỉ đặt ô về trống. Giả sử $A$, $B$, $C$ cùng băm ra ô 5 và nằm ở 5, 6, 7. Xóa $B$ bằng cách làm trống ô 6, rồi tìm $C$: dò ô 5 (là $A$), ô 6 trống, kết luận $C$ không có. Sai.

Cách chuẩn là đặt một dấu **bia mộ** (tombstone): ô đó "đã từng có khóa". Khi **tìm**, bia mộ được coi như ô có khóa: dò tiếp qua nó. Khi **chèn**, có thể tái dùng ô bia mộ đầu tiên gặp trên đường dò (sau khi đã chắc khóa chưa có ở phía sau). Bia mộ vẫn chiếm chỗ trong dãy dò, nên chúng phải được tính vào hệ số tải: một bảng chỉ có 3 khóa nhưng đầy bia mộ sau nhiều lần chèn rồi xóa vẫn chậm như bảng đầy, và nếu không còn ô trống nào thì tìm một khóa vắng mặt sẽ lặp mãi. Lần dựng lại bảng tiếp theo dọn sạch chúng.

:::question tombstone

## Bên trong `dict` của CPython

- **Bố trí gọn** (từ 3.6): một mảng chỉ mục nhỏ (mỗi ô 1, 2, 4 hay 8 byte tùy kích thước bảng) trỏ vào một mảng các bản ghi `(hash, khóa, giá trị)` xếp theo **thứ tự chèn**. Tiết kiệm bộ nhớ, duyệt nhanh, và là lý do `dict` giữ thứ tự chèn (được ngôn ngữ bảo đảm từ 3.7).
- **Dãy dò**: `i = (5*i + 1 + perturb) & mask`, với `perturb` khởi đầu bằng giá trị băm và bị dịch phải 5 bit mỗi bước. Các bit cao của giá trị băm dần dần ảnh hưởng tới dãy dò, nên các khóa chỉ khác nhau ở bit cao vẫn tách ra được. (`set` dò tuyến tính 9 ô trước rồi mới nhảy, để tận dụng cache line.)
- **Ngưỡng tải** 2/3: vượt quá thì dựng lại bảng, lớn gấp khoảng 3 lần số phần tử, làm tròn lên lũy thừa 2.
- **Lưu giá trị băm** trong bản ghi: so sánh hai khóa bắt đầu bằng `is` (rẻ nhất), rồi so giá trị băm (rẻ), chỉ khi giá trị băm trùng mới gọi `__eq__` (có thể đắt).
- **Băm số**: giá trị băm của số nguyên nhỏ là chính nó (trừ `hash(-1) == -2`, vì -1 là mã lỗi trong C API); số học được thiết kế để các số bằng nhau có cùng giá trị băm dù khác kiểu: `hash(1) == hash(1.0) == hash(True)`.
- **Băm chuỗi có muối ngẫu nhiên**: từ Python 3.3, giá trị băm của `str` và `bytes` được trộn với một khóa bí mật chọn ngẫu nhiên khi tiến trình khởi động (từ 3.4 thuật toán là SipHash, PEP 456). Lý do là bảo mật: nếu kẻ tấn công biết hàm băm, họ gửi hàng nghìn khóa cùng giá trị băm (ví dụ tên tham số trong một request HTTP), biến mọi thao tác thành $O(n)$ và làm treo server với vài KB dữ liệu (**hash flooding**, 2011). Hệ quả: `hash("tokenizer")` cho số **khác nhau** ở mỗi lần chạy Python. Biến môi trường `PYTHONHASHSEED=0` tắt việc này cho cả tiến trình, nhưng đó là cách để tái hiện lỗi khi debug, không phải cách để làm dữ liệu ổn định: mọi tiến trình con, mọi máy, mọi lần chạy đều phải nhớ đặt nó, và thuật toán băm vẫn có thể đổi giữa các phiên bản Python.

:::question dict-keys

## Hợp đồng `__hash__` và `__eq__`

Bảng băm chỉ đúng nếu: **hai đối tượng bằng nhau thì có cùng giá trị băm** ($a = b \Rightarrow h(a) = h(b)$; chiều ngược lại không cần). Vi phạm thì `x in s` có thể trả `False` cho một phần tử có trong `s`, vì nó tìm ở sai ô.

- Định nghĩa `__eq__` mà không định nghĩa `__hash__`, Python đặt `__hash__ = None`: lớp đó không băm được. Lớp mặc định băm theo **danh tính** (`id`), nhất quán với `__eq__` mặc định là `is`.
- Đối tượng **có thể thay đổi** (list, dict, set) không băm được: nếu khóa đổi giá trị sau khi được chèn, nó nằm ở ô ứng với giá trị băm cũ và không bao giờ được tìm thấy nữa. Dùng tuple, `frozenset`, hay `@dataclass(frozen=True)` (tự sinh `__hash__` từ các trường).
- Giá trị băm nên được tính từ **đúng** những trường mà `__eq__` so sánh.

:::question hash-contract

Một cái bẫy với số thực: `float("nan") != float("nan")`, nên hai đối tượng NaN khác nhau là hai khóa khác nhau, và `{float("nan"): 1}[float("nan")]` báo `KeyError`. Cùng **một** đối tượng NaN thì vẫn tìm được, vì phép so `is` đi trước `__eq__`.

## Bảng băm trong công việc ML

- **Từ vựng** của tokenizer (token sang id) là một dict; tokenizer viết bằng Rust dùng bảng băm của Rust (một Swiss table: địa chỉ mở, so khớp 8 hay 16 ô một lúc bằng SIMD trên một mảng byte "siêu dữ liệu").
- **Feature hashing** (hashing trick): thay vì giữ từ vựng của hàng triệu đặc trưng, ánh xạ thẳng mỗi đặc trưng tới `h(f) % D` trong một vector cố định $D$ chiều. Va chạm được chấp nhận như một chút nhiễu; đổi lại không cần từ điển và mô hình có kích thước cố định. Hàm $h$ phải cố định giữa lúc huấn luyện và lúc phục vụ (`FeatureHasher` của scikit-learn dùng MurmurHash3 với hạt giống cố định), không phải `hash()` của Python, vì lý do ở mục kế tiếp.
- **Khử trùng lặp** dữ liệu huấn luyện: băm nội dung đã chuẩn hóa của mỗi văn bản bằng một hàm băm mật mã (SHA-256) hay một hàm nhanh cố định (xxHash), giữ một `set` các giá trị băm. (Trùng lặp **gần** đúng cần MinHash, chương dữ liệu.)
- **Đừng dùng `hash()` của Python cho thứ cần ổn định giữa các tiến trình.** Chia tập train/validation bằng `hash(doc_id) % 10 == 0`, hay chia dữ liệu cho các worker bằng `hash(key) % n_workers`, cho kết quả **khác nhau ở mỗi lần chạy** và giữa các worker chạy song song, vì mỗi tiến trình có muối riêng. Kết quả là validation lẫn dữ liệu huấn luyện, hay một mẫu bị xử lý hai lần. Dùng `hashlib` (`int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")`) hoặc một thư viện băm có hạt giống cố định.

:::question stable-split

## Bài tập

Bạn sẽ viết một bảng băm địa chỉ mở dò tuyến tính, có bia mộ và tự dựng lại bảng, không dùng `dict` hay `set`. Test so nó với `dict` trên hàng chục nghìn thao tác ngẫu nhiên, ép mọi khóa va chạm vào cùng một ô, và **đếm số ô phải dò** để kiểm tra chi phí $O(1)$ trung bình và việc dọn bia mộ.

:::exercise open-addressing

## Tóm tắt

- Bảng băm đặt khóa $k$ ở ô $h(k) \bmod m$; va chạm đến sớm (khoảng $\sqrt{m}$ khóa), nên phải xử lý: nối chuỗi hay địa chỉ mở.
- Dò tuyến tính thân thiện cache nhưng tạo cụm; số lần dò tăng vọt khi hệ số tải gần 1, nên bảng giãn gấp đôi khi vượt ngưỡng, khấu hao $O(1)$. $O(1)$ là trung bình, xấu nhất là $O(n)$.
- Xóa trong địa chỉ mở dùng bia mộ; bia mộ tính vào hệ số tải và được dọn khi dựng lại bảng.
- `dict` của CPython: bố trí gọn giữ thứ tự chèn, dò với nhiễu từ bit cao, ngưỡng 2/3, lưu giá trị băm; băm chuỗi có muối ngẫu nhiên chống hash flooding.
- Bằng nhau thì phải cùng giá trị băm; khóa phải bất biến; `1`, `1.0`, `True` là cùng một khóa.
- `hash()` của Python đổi giữa các tiến trình: dùng `hashlib` cho việc chia tập, chia shard, khử trùng lặp.
