# Độ phức tạp và phân tích khấu hao

Một script tiền xử lý chạy 2 giây trên 10 000 mẫu. Trên 1 triệu mẫu, nó chạy 3 phút hay 6 tiếng? Câu trả lời không nằm ở việc máy nhanh bao nhiêu, mà ở chỗ thời gian **tăng theo** kích thước đầu vào ra sao: tăng 100 lần dữ liệu thì tuyến tính là 200 giây, bậc hai là 5,5 tiếng. Bài này là công cụ để trả lời câu hỏi đó trước khi chạy: ký hiệu big-O, các quy tắc tính, những thao tác Python trông vô hại mà thật ra tốn O(n), cách kiểm chứng bằng đo đạc, và **phân tích khấu hao**, lý do một mảng động có thể vừa phải sao chép cả mảng thỉnh thoảng vừa có `append` tốn O(1).

## Đo chi phí theo kích thước đầu vào

Ta đếm số **thao tác cơ bản** (một phép so sánh, một phép cộng, một lần đọc phần tử) mà thuật toán làm, như một hàm $T(n)$ của kích thước đầu vào $n$. Đếm chính xác thì vô ích (nó phụ thuộc trình biên dịch, CPU), nên ta chỉ giữ **tốc độ tăng**:

- $T(n) = O(f(n))$ (cận trên): tồn tại hằng số $c$ và $n_0$ sao cho $T(n) \le c \cdot f(n)$ với mọi $n \ge n_0$.
- $T(n) = \Omega(f(n))$ (cận dưới): $T(n) \ge c \cdot f(n)$ với $n$ đủ lớn.
- $T(n) = \Theta(f(n))$: cả hai, tức $T$ tăng **đúng** như $f$.

Vì thế $3n^2 + 100n + 7 = \Theta(n^2)$: bỏ hằng số nhân và các số hạng tăng chậm hơn. Trong thực tế người ta hay viết O khi ý là Θ; khi đọc "thuật toán này O(n log n)", hiểu là "tăng như n log n".

"Kích thước đầu vào" phải được nói rõ. Sắp xếp $n$ số là $\Theta(n \log n)$; nhân hai ma trận $n \times n$ là $\Theta(n^3)$ phép tính trên đầu vào có $n^2$ số; self-attention với chuỗi dài $n$ và chiều $d$ là $\Theta(n^2 d)$ phép tính và $\Theta(n^2)$ bộ nhớ cho ma trận điểm. Khi có nhiều tham số, giữ cả: "O(n·d)" khác hẳn "O(n)".

Thời gian cũng có thể phụ thuộc vào **dữ liệu cụ thể**, không chỉ kích thước: tìm tuần tự trong danh sách là 1 bước nếu phần tử ở đầu, $n$ bước nếu không có. Ta phân biệt trường hợp **xấu nhất** (thường dùng, vì nó là bảo đảm), **trung bình** (trên một phân phối đầu vào, như bảng băm ở bài sau), và **khấu hao** (trung bình trên một chuỗi thao tác, cuối bài này).

### Bảng cảm giác về con số

Một CPU làm cỡ $10^9$ thao tác đơn giản mỗi giây trong C++; Python thuần chậm hơn khoảng 10 đến 50 lần, cỡ $3 \cdot 10^7$ đến $10^8$ vòng lặp đơn giản mỗi giây (một vòng `for` cộng một triệu số mất khoảng 12 ms trên Python 3.12), vì mỗi thao tác đi qua trình thông dịch. Với $n = 10^6$:

| Độ phức tạp | Ví dụ | Số thao tác | Python thuần |
|---|---|---|---|
| $O(1)$ | đọc `a[i]`, tra dict | 1 | tức thì |
| $O(\log n)$ | tìm nhị phân | 20 | tức thì |
| $O(n)$ | duyệt một lần | $10^6$ | khoảng 0,01 tới 0,03 giây |
| $O(n \log n)$ | sắp xếp | $2 \cdot 10^7$ | khoảng 0,3 giây (`sorted` viết bằng C nên nhanh hơn nhiều) |
| $O(n^2)$ | so mọi cặp | $10^{12}$ | khoảng 3 tới 10 tiếng |
| $O(2^n)$ | thử mọi tập con | | không bao giờ xong |

Hàng $O(n^2)$ là hàng đáng nhớ: với $n$ chỉ cỡ vài chục nghìn, một thuật toán bậc hai trong Python đã đủ làm bạn chờ.

:::question complexity-classes

## Quy tắc tính

- **Nối tiếp thì cộng**, giữ số hạng lớn nhất: một vòng $O(n)$ rồi một lần sắp xếp $O(n \log n)$ là $O(n \log n)$.
- **Lồng nhau thì nhân**: vòng ngoài $n$ lần, mỗi lần vòng trong $m$ lần, là $O(nm)$. Vòng trong chạy $j$ từ $i$ tới $n$ vẫn là $\sum_i (n - i) = n(n+1)/2 = \Theta(n^2)$.
- **Mỗi bước chia đôi** là $O(\log n)$: tìm nhị phân, `while n > 1: n //= 2`.
- **Đệ quy** cho một phương trình truy hồi. Merge sort chia đôi, giải hai nửa, rồi trộn trong $O(n)$: $T(n) = 2T(n/2) + O(n)$. Cây đệ quy có $\log_2 n$ tầng, mỗi tầng tổng cộng $O(n)$ việc, nên $T(n) = O(n \log n)$. Tìm nhị phân là $T(n) = T(n/2) + O(1) = O(\log n)$. Fibonacci đệ quy ngây thơ $T(n) = T(n-1) + T(n-2) + O(1)$ tăng như $\phi^n \approx 1{,}618^n$: hàm mũ, vì cùng một giá trị bị tính lại vô số lần (chương quy hoạch động sửa điều này).

**Bộ nhớ** cũng được đo như vậy. Heapsort dùng $O(1)$ bộ nhớ phụ, quicksort $O(\log n)$ cho ngăn xếp đệ quy; merge sort và Timsort (`list.sort`) dùng $O(n)$; một hàm đệ quy sâu $d$ tầng dùng $O(d)$ bộ nhớ ngăn xếp (và Python dừng ở độ sâu mặc định 1000 với `RecursionError`).

:::question loop-count

## Những thao tác O(n) trông như O(1)

Phần lớn chương trình Python chậm không vì chọn sai thuật toán lớn, mà vì một thao tác $O(n)$ nằm trong một vòng lặp $n$ lần, thành $O(n^2)$ mà không ai để ý:

| Viết | Chi phí | Thay bằng |
|---|---|---|
| `x in some_list` | $O(n)$, duyệt tuần tự | `set` hay `dict`: $O(1)$ trung bình |
| `lst.insert(0, x)`, `lst.pop(0)` | $O(n)$, dịch mọi phần tử | `collections.deque`: $O(1)$ ở cả hai đầu |
| `lst[a:b]` | $O(b - a)$, **sao chép** | duyệt bằng chỉ số, `itertools.islice`, memoryview (cho bytes, bytearray), view của NumPy |
| `s += piece` trong vòng lặp | có thể $O(\text{len}(s))$ mỗi lần | gom vào list rồi `"".join(parts)` |
| `sum(list_of_lists, [])` | $O(n^2)$, mỗi bước tạo list mới | `itertools.chain.from_iterable` |
| `lst.index(x)`, `lst.count(x)`, `lst.remove(x)` | $O(n)$ | dict từ giá trị tới vị trí |
| `np.concatenate`, `torch.cat` trong vòng lặp | $O(\text{tổng})$ mỗi lần | gom vào list, nối **một lần** cuối cùng; hoặc cấp phát trước |
| `sorted(...)` bên trong vòng lặp | $O(n \log n)$ mỗi lần | sắp một lần, hoặc dùng heap |

Đo thật trên CPython 3.12, dựng một list $n$ phần tử:

| $n$ | `insert(0, x)` | `append(x)` |
|---|---|---|
| 20 000 | 30 ms | 0,6 ms |
| 40 000 | 132 ms | 1,2 ms |
| 80 000 | 537 ms | 2,4 ms |

Tăng $n$ gấp đôi, `append` mất gấp đôi thời gian (tuyến tính), `insert(0)` mất gấp bốn (bậc hai). Ở $n = 10^6$, cột thứ nhất là khoảng 1,5 phút; cột thứ hai là 30 ms.

`s += piece` đáng nói riêng: CPython có một tối ưu cho phép nối thêm vào chuỗi tại chỗ khi không còn ai khác tham chiếu tới `s`, nên nó thường **trông** tuyến tính. Nhưng đó là chi tiết của một trình thông dịch: nó mất tác dụng khi chuỗi có tham chiếu khác (ví dụ khi `s` là thuộc tính của một đối tượng), và không có ở PyPy. Đừng dựa vào nó; `"".join` luôn tuyến tính.

:::question hidden-quadratic

## Kiểm chứng bằng đo đạc

Phân tích cho bạn giả thuyết; đo đạc kiểm chứng nó. Cách đơn giản nhất là **tăng gấp đôi** $n$ và xem tỉ lệ thời gian: gần 2 là tuyến tính, gần 4 là bậc hai, gần 8 là bậc ba, hơi hơn 2 là $n \log n$. Tổng quát hơn, vẽ thời gian theo $n$ trên trục **log-log**: $T = c \cdot n^k$ thành $\log T = \log c + k \log n$, một đường thẳng có độ dốc $k$.

Vài nguyên tắc để số đo đáng tin:

- Dùng `time.perf_counter()` (đồng hồ đơn điệu, độ phân giải cao), không dùng `time.time()`. Với đoạn code ngắn, `timeit` lặp nhiều lần và lấy kết quả tốt nhất.
- Đo ở **nhiều** kích thước, đủ lớn để thời gian vượt xa nhiễu (ít nhất vài chục mili giây), và chạy lặp lại vài lần.
- Lần chạy đầu thường chậm hơn (bộ nhớ đệm lạnh, cấp phát lần đầu, biên dịch JIT của PyTorch hay Triton). Chạy khởi động (warm-up) trước khi đo.
- Trên GPU, các lệnh chạy **bất đồng bộ**: `torch.cuda.synchronize()` trước khi dừng đồng hồ, nếu không bạn chỉ đo thời gian **gửi** lệnh.

Và nhớ rằng big-O bỏ hằng số, còn đồng hồ thì không. Một thuật toán $O(n \log n)$ viết bằng Python có thể thua một thuật toán $O(n^2)$ viết bằng C với $n$ nhỏ; `sorted` dùng insertion sort cho các đoạn ngắn chính vì lý do đó. Bài tiếp theo cho thấy cách truy cập bộ nhớ có thể đổi hằng số đó tới cả chục lần.

:::question doubling-test

## Phân tích khấu hao: mảng động

`list` của Python, `std::vector` của C++, `ArrayList` của Java đều là **mảng động**: một vùng nhớ liên tục có **dung lượng** (capacity) lớn hơn hoặc bằng số phần tử đang dùng (**kích thước**, size). `append` khi còn chỗ chỉ ghi một ô: $O(1)$. Khi đầy, phải cấp một vùng lớn hơn và **sao chép** cả $n$ phần tử sang: $O(n)$. Vậy `append` là O(1) hay O(n)?

Câu trả lời phụ thuộc vào **dung lượng mới lớn hơn bao nhiêu**.

**Tăng thêm một hằng số** (mỗi lần thêm $k$ ô): cứ $k$ lần append lại sao chép toàn bộ. Tổng số lần sao chép khi append $n$ phần tử là $k + 2k + 3k + \dots \approx n^2 / (2k)$: bậc hai, dù $k$ lớn cỡ nào.

**Nhân lên một hệ số** (mỗi lần gấp đôi): dung lượng đi qua 1, 2, 4, …, và việc sao chép xảy ra khi kích thước là 1, 2, 4, …, $2^m < n$. Tổng số phần tử được sao chép là

$$1 + 2 + 4 + \dots + 2^m < 2 \cdot 2^m < 2n.$$

Cộng $n$ lần ghi của chính các append, toàn bộ chuỗi $n$ thao tác tốn dưới $3n$ lần ghi. Chia đều, mỗi append tốn **khấu hao** $O(1)$, dù thỉnh thoảng một append cụ thể tốn $O(n)$. Đó là ý nghĩa của "chi phí khấu hao": **tổng** chi phí của mọi chuỗi $n$ thao tác bị chặn bởi $n$ lần một hằng số. Nó là một bảo đảm, không phải một kỳ vọng: không có xác suất nào ở đây.

Hai cách lập luận khác cho cùng kết quả, hữu ích cho các cấu trúc phức tạp hơn:

- **Kế toán** (accounting): "thu" mỗi append 3 đơn vị. Một đơn vị trả cho lần ghi của chính nó, hai đơn vị để dành. Khi mảng đầy ở kích thước $n$, một nửa số phần tử ($n/2$, những phần tử thêm vào từ lần mở rộng trước) mỗi phần tử còn để dành 2 đơn vị: đủ trả cho việc sao chép cả $n$ phần tử.
- **Thế năng** (potential): định nghĩa $\Phi = 2 \cdot \text{size} - \text{capacity}$. Chi phí khấu hao của một thao tác là chi phí thật cộng độ thay đổi của $\Phi$. Một append thường: chi phí 1, $\Phi$ tăng 2, tổng 3. Một append làm mở rộng từ dung lượng $n$ (đầy) lên $2n$: chi phí $n + 1$, $\Phi$ đi từ $n$ xuống $2$, tổng 3. Mọi append đều khấu hao 3.

Hệ số không nhất thiết là 2. `std::vector` của libstdc++ (GCC) gấp đôi; của MSVC nhân 1,5; CPython chỉ tăng khoảng **1,125 lần** cộng một hằng số nhỏ (đo được: các dung lượng 4, 8, 16, 24, 32, 40, 52, 64, 76, …, 1584, 1788, 2016). Hệ số nào lớn hơn 1 cũng cho khấu hao $O(1)$: hệ số nhỏ phí ít bộ nhớ hơn (ít ô trống) nhưng sao chép thường hơn.

:::question amortized-copies

### Thu nhỏ và hiện tượng đập qua lại

Khi `pop` làm mảng gần rỗng, ta muốn trả bớt bộ nhớ. Thu nhỏ còn một nửa **ngay khi** kích thước xuống một nửa dung lượng nghe có vẻ đối xứng, nhưng sai. Ở ngay ranh giới (mảng vừa đầy, dung lượng $c$), một append làm dung lượng lên $2c$ (sao chép $c$), một pop đưa kích thước về $c$, đúng một nửa của $2c$, nên thu nhỏ (sao chép $c$ lần nữa), và cứ thế: mỗi thao tác tốn $O(n)$ mãi mãi. Hiện tượng này gọi là **đập qua lại** (thrashing).

Cách chữa là để **khoảng trễ** (hysteresis): chỉ thu nhỏ còn một nửa khi kích thước xuống **một phần tư** dung lượng. Sau khi thu, mảng đầy một nửa: cần thêm $c/2$ append mới phải mở rộng, hay thêm $c/4$ pop mới phải thu lần nữa, đủ để "trả" cho lần sao chép vừa rồi. Cả append và pop đều khấu hao $O(1)$.

### Khấu hao không phải là độ trễ

Khấu hao bảo đảm **tổng** thời gian, không phải thời gian của **từng** thao tác. Lần append làm mở rộng một mảng 1 tỷ phần tử vẫn tốn cả giây. Với một server đang trả lời request, đó là một khoảng dừng thấy được; với một vòng lặp huấn luyện, nó vô hại. Các hệ thống cần độ trễ đều đặn **cấp phát trước**: `list` có kích thước biết trước thì tạo một lần (`[None] * n`), `torch.empty(n)` thay vì `torch.cat` dần, và các engine phục vụ LLM như vLLM chia trước bộ nhớ GPU thành các **khối** cố định cho KV cache, phần dữ liệu phải nhớ cho mỗi request (PagedAttention, mục 18.1), không bao giờ phải dời cả cache của một request khi nó dài ra.

:::question shrink-policy

## Bài tập

Lớp `DynamicArray` dưới đây đúng về kết quả nhưng chính sách dung lượng sai: tăng thêm 1 ô mỗi lần, và thu nhỏ ngay khi còn một nửa. Bạn sửa nó cho đúng hai quy tắc của bài. Test không đo thời gian mà **đếm số lần ghi** vào vùng nhớ, nên kết quả không phụ thuộc máy.

:::exercise debug-dynamic-array

## Tóm tắt

- Big-O mô tả tốc độ tăng của chi phí theo kích thước đầu vào; bỏ hằng số và số hạng nhỏ, nhưng phải nói rõ "kích thước" là gì (n, d, số cặp…).
- Nối tiếp thì cộng, lồng nhau thì nhân, chia đôi là log, đệ quy cho phương trình truy hồi. Bộ nhớ đo cùng cách.
- $O(n^2)$ với $n$ cỡ vài chục nghìn đã đủ chậm trong Python. Thủ phạm thường là một thao tác $O(n)$ ẩn trong vòng lặp: `in list`, `insert(0)`, slicing, `+=` chuỗi, `torch.cat`.
- Kiểm chứng bằng cách tăng gấp đôi $n$ hay vẽ log-log; đo đủ lâu, khởi động trước, đồng bộ GPU.
- Mảng động nhân dung lượng theo một hệ số > 1 nên append khấu hao $O(1)$ (tổng < 3n lần ghi); tăng thêm hằng số thì bậc hai. Thu nhỏ khi còn một phần tư để tránh đập qua lại.
- Khấu hao bảo đảm tổng, không bảo đảm từng thao tác: hệ thống cần độ trễ đều thì cấp phát trước.
