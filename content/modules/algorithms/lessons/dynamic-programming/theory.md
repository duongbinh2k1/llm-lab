# Quy hoạch động

**Quy hoạch động** (dynamic programming, DP) giải một bài toán bằng cách chia nó thành các bài toán con **chồng lấn**, giải mỗi bài toán con **một lần**, lưu kết quả lại, và ghép chúng thành lời giải. Nó là cách tính edit distance và word error rate (WER) để đánh giá nhận dạng tiếng nói, là giải thuật Viterbi ở bài trước, là cách chọn kích thước bucket để giảm padding khi phục vụ mô hình, là cách tính tối ưu việc **lưu lại hay tính lại** activation khi huấn luyện, và có cùng cấu trúc với phép quét của các mô hình state space. Bài này dạy cách nhận ra một bài toán DP, cách thiết kế **trạng thái** và **công thức truy hồi**, hai cách cài đặt (memoization và bảng), cách khôi phục lời giải, cách tiết kiệm bộ nhớ, và các bẫy thường gặp trong Python.

## Từ đệ quy hàm mũ tới tuyến tính

Số Fibonacci $F(n) = F(n - 1) + F(n - 2)$, viết thẳng thành đệ quy:

```python
def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)
```

`fib(30)` gọi hàm 2 692 537 lần, vì cây lời gọi có số nút tăng theo $\varphi^n \approx 1{,}618^n$: `fib(28)` được tính 2 lần, `fib(27)` 3 lần, `fib(26)` 5 lần, và cứ thế. Chỉ có 31 bài toán con khác nhau. Lưu kết quả của mỗi bài toán con lại thì mỗi cái chỉ tính một lần: $O(n)$.

Hai điều kiện làm DP có ích:

- **Bài toán con chồng lấn**: cùng một bài toán con xuất hiện nhiều lần. (Merge sort cũng chia nhỏ, nhưng các nửa không chồng lấn, nên lưu lại không được gì.)
- **Cấu trúc con tối ưu** (optimal substructure): lời giải tối ưu của bài toán lớn được ghép từ lời giải tối ưu của các bài toán con. Đường ngắn nhất có tính chất này (bài trước); **đường đơn dài nhất** trong một đồ thị có chu trình thì không: đoạn con dài nhất có thể đi qua những đỉnh mà phần còn lại cần dùng, nên ghép không được, và bài toán đó NP-khó.

:::question fib-calls

## Thiết kế: trạng thái, truy hồi, thứ tự

Mọi lời giải DP trả lời bốn câu hỏi, theo thứ tự:

1. **Trạng thái**: một bài toán con được xác định bởi những gì? Đây là quyết định khó nhất. Trạng thái phải chứa **đủ** thông tin để phần còn lại của bài toán không phụ thuộc vào cách ta đi tới nó, và **không thừa**, vì số trạng thái nhân với chi phí mỗi trạng thái là độ phức tạp.
2. **Công thức truy hồi**: giá trị của một trạng thái tính từ các trạng thái nhỏ hơn thế nào, thường là một $\min$ hay $\max$ trên các **lựa chọn** cuối cùng.
3. **Trường hợp cơ sở**: các trạng thái nhỏ nhất có giá trị trực tiếp.
4. **Thứ tự tính**: mỗi trạng thái chỉ dùng các trạng thái đã tính. Các trạng thái và quan hệ "dùng" giữa chúng tạo thành một **DAG** (nếu có chu trình thì công thức tự tham chiếu và không phải DP), và thứ tự tính là một **thứ tự topo** của DAG đó. DP chính là tìm đường tốt nhất trên một DAG ngầm, như bài trước.

### Đổi tiền: tham lam không đủ

Với các mệnh giá $\{1, 3, 4\}$, cần ít đồng nhất để được 6. Tham lam (lấy đồng lớn nhất còn vừa) cho $4 + 1 + 1$, ba đồng; tối ưu là $3 + 3$, hai đồng. Trạng thái: số tiền $a$ còn phải đổi. Lựa chọn cuối: đồng $c$ nào được dùng sau cùng.

$$\text{best}(a) = \min_{c \le a} \bigl(\text{best}(a - c) + 1\bigr), \qquad \text{best}(0) = 0.$$

```python
def min_coins(coins: list[int], amount: int) -> float:
    best = [0.0] + [float("inf")] * amount
    for a in range(1, amount + 1):           # every a - c < a is already computed
        best[a] = min((best[a - c] + 1 for c in coins if c <= a), default=float("inf"))
    return best[amount]
```

$O(\text{amount} \cdot |\text{coins}|)$. Hệ mệnh giá thật (1, 2, 5, 10, ...) được thiết kế để tham lam luôn đúng; một hệ bất kỳ thì không.

:::question coin-change

## Memoization và bảng

**Memoization** (top-down): viết đệ quy như định nghĩa, thêm bộ nhớ đệm. Trong Python là `functools.cache` (hay `lru_cache(maxsize=None)`):

```python
from functools import cache


@cache
def fib(n: int) -> int:
    return n if n < 2 else fib(n - 1) + fib(n - 2)
```

**Bảng** (tabulation, bottom-up): cấp phát mảng cho mọi trạng thái, điền theo thứ tự topo bằng vòng lặp, như `min_coins` ở trên.

| | Memoization | Bảng |
|---|---|---|
| Viết | sát định nghĩa, dễ đúng | phải tự chọn thứ tự điền |
| Trạng thái được tính | chỉ những cái thật sự cần | tất cả |
| Độ sâu | đệ quy: `fib(5000)` có `@cache` vẫn báo `RecursionError` | vòng lặp, không giới hạn |
| Chi phí mỗi trạng thái | lời gọi hàm + băm khóa: chậm hơn nhiều lần | truy cập mảng |
| Tiết kiệm bộ nhớ | khó | dễ: chỉ giữ những hàng còn cần |

Một cách làm hay: viết memoization trước để chắc công thức đúng, dùng nó làm cài đặt tham chiếu trong test (bài tập edit distance làm đúng vậy), rồi chuyển sang bảng khi cần tốc độ hay bộ nhớ.

### Bẫy của `functools.cache`

- **Đối số phải băm được**: truyền một `list` báo `TypeError: unhashable type`. Đổi thành `tuple`, hoặc tốt hơn, để dữ liệu ngoài hàm và chỉ truyền **chỉ số** (`i`, `j`) làm đối số.
- **Bộ nhớ không bao giờ được giải phóng**: cache sống cùng hàm. Một hàm `@cache` cấp module được gọi với nhiều đầu vào khác nhau là một rò rỉ bộ nhớ; định nghĩa hàm đệ quy **bên trong** hàm ngoài để cache được thu hồi sau khi hàm ngoài trả về (hàm đệ quy tự tham chiếu tạo một vòng tham chiếu, nên bộ gom rác chu trình của Python thu hồi nó, không phải ngay lập tức), hoặc gọi `cache_clear()`.
- **Trên phương thức**: `@cache` trên một method giữ `self` trong khóa, nên giữ mọi đối tượng sống mãi.
- **Độ sâu đệ quy** 1000 theo mặc định: một trạng thái phụ thuộc vào trạng thái ngay trước nó (như `fib`) cần độ sâu bằng số trạng thái.

:::question memo-pitfalls

## Edit distance: DP trên hai dãy

**Khoảng cách Levenshtein** giữa hai dãy $a$ và $b$ là số thao tác chèn, xóa, thay một phần tử ít nhất để biến $a$ thành $b$. Trạng thái $D[i][j]$: khoảng cách giữa $a[:i]$ và $b[:j]$. Lựa chọn cuối cùng trong một kịch bản tối ưu là một trong ba:

$$D[i][j] = \min \begin{cases} D[i-1][j] + 1 & \text{xóa } a_i \\ D[i][j-1] + 1 & \text{chèn } b_j \\ D[i-1][j-1] + [a_i \ne b_j] & \text{giữ hay thay} \end{cases}, \qquad D[i][0] = i,\ D[0][j] = j.$$

Ví dụ "kitten" → "sitting" có khoảng cách 3: thay k bằng s, thay e bằng i, chèn g. Bảng có $(n + 1)(m + 1)$ ô, mỗi ô $O(1)$: thời gian $O(nm)$.

**Khôi phục lời giải.** Bảng cho con số; để biết **các thao tác**, đi ngược từ $D[n][m]$: ở mỗi ô, chọn một lựa chọn mà giá trị ô trước cộng chi phí bằng đúng giá trị ô này, rồi lùi về ô đó. Khi nhiều lựa chọn cùng hợp lệ, có nhiều kịch bản tối ưu; một quy tắc ưu tiên cố định làm kết quả ổn định giữa các lần chạy. Cách khác là lưu lựa chọn đã thắng ở mỗi ô (như `parent` trong Dijkstra).

**Tiết kiệm bộ nhớ.** Hàng $i$ chỉ dùng hàng $i - 1$, nên để tính **khoảng cách** chỉ cần giữ hai hàng: $O(\min(n, m))$ bộ nhớ nếu hàng chạy theo dãy ngắn hơn. So hai văn bản 100 000 token với nhau, bảng đầy đủ là $10^{10}$ ô, hai hàng là 200 000 ô. Muốn cả kịch bản mà vẫn tiết kiệm bộ nhớ thì có giải thuật Hirschberg (chia đôi, $O(nm)$ thời gian, $O(n + m)$ bộ nhớ); `difflib` và `git diff` (giải thuật Myers) giải một bài toán gần giống, chỉ với chèn và xóa (không có thay), và nhanh hơn nhiều khi hai bản giống nhau nhiều.

**Word error rate.** Chạy edit distance trên **từ** thay vì ký tự, chia cho số từ của câu tham chiếu:

$$\text{WER} = \frac{S + D + I}{N}.$$

Đây là thước đo chuẩn cho nhận dạng tiếng nói (Whisper báo WER) và vẫn dùng cho dịch máy hay OCR (CER là phiên bản theo ký tự). WER có thể lớn hơn 1 khi bản nhận dạng chèn nhiều từ thừa. Edit distance theo token cũng dùng để đo độ khác nhau giữa hai câu trả lời, gom các prompt gần trùng, hay so sánh đầu ra trước và sau khi lượng tử hóa một mô hình.

:::question edit-distance-value

:::question wer-trace

## Một số mẫu DP kinh điển

Nhận ra mẫu giúp chọn trạng thái nhanh:

- **Dãy con tăng dài nhất** (LIS): trạng thái "LIS kết thúc ở phần tử $i$", $O(n^2)$; hay giữ mảng `tails[k]` = phần tử cuối nhỏ nhất của một dãy tăng dài $k + 1$ và cập nhật bằng tìm kiếm nhị phân (bài sắp xếp và tìm kiếm), $O(n \log n)$.
- **Cái túi 0/1** (knapsack): chọn đồ vật có trọng lượng và giá trị, tổng trọng lượng không quá $W$, tổng giá trị lớn nhất. Trạng thái "giá trị tốt nhất với sức chứa $c$ sau khi xét $i$ đồ vật", $O(nW)$. Chỉ giữ một mảng theo $c$ được nếu duyệt $c$ **giảm dần**, để mỗi đồ vật chỉ dùng một lần; duyệt tăng dần là bài toán cho phép lấy một đồ vật nhiều lần. Đây là thời gian **giả đa thức**: $O(nW)$ là hàm mũ theo số bit của $W$. Chọn tập ví dụ cho một prompt few-shot vừa giới hạn token là một bài toán cái túi.
- **Chia một dãy thành đoạn**: trạng thái "chi phí tốt nhất cho tiền tố dài $j$ dùng $b$ đoạn", lựa chọn là vị trí bắt đầu đoạn cuối. Bài tập chọn bucket padding dùng đúng mẫu này, và cũng là cách chia các tầng của một mô hình thành các stage của **pipeline parallelism** sao cho stage chậm nhất nhanh nhất có thể. Riêng bài "cực tiểu hóa đoạn lớn nhất" này còn có cách nhanh hơn từ bài đầu tiên của module: tìm kiếm nhị phân trên đáp án $T$, với vị từ "chia tham lam thành các đoạn có tổng $\le T$ thì cần không quá $k$ đoạn", đơn điệu theo $T$.
- **Khoảng** (interval DP): trạng thái là một đoạn $[i, j]$, như thứ tự nhân một chuỗi ma trận (chọn cách đặt ngoặc để ít phép nhân nhất), và cũng là thứ tự rút gọn của `einsum` khi các tensor tạo thành một chuỗi. Với một mạng tensor tổng quát thì không còn cấu trúc khoảng; `opt_einsum` dùng DP trên **tập con** các tensor hoặc heuristic tham lam.

:::question dp-patterns

## Quy hoạch động trong hệ thống ML

**Chọn bucket padding.** Một batch các chuỗi dài khác nhau phải được pad về cùng độ dài, và phần pad là tính toán thừa. Server suy luận thường chỉ biên dịch sẵn vài kích thước (CUDA graph, profile TensorRT, kích thước tĩnh của XLA/TPU), nên phải chọn $k$ kích thước. Với 100 000 chuỗi có độ dài lệch (phân phối log-normal, tối đa 2048), một bucket duy nhất tính 6,1 lần số token thật; các lũy thừa của 2 (6 bucket) 1,43 lần; 8 bucket đặt theo phân vị 1,52 lần, tệ hơn cả lũy thừa của 2; 8 bucket chọn bằng DP 1,23 lần. Bài toán là chia dãy độ dài **đã sắp** thành tối đa $k$ đoạn liên tiếp (một bucket tối ưu luôn phủ một đoạn liên tiếp), và điểm mấu chốt về trạng thái: chạy trên các độ dài **khác nhau** (tối đa 2048) kèm số lần xuất hiện, không phải trên 100 000 request.

**Ghép chuỗi khi huấn luyện** (sequence packing) là bài toán đối xứng ở phía huấn luyện: thay vì pad, nối nhiều chuỗi ngắn vào các hàng dài cố định (ví dụ 2048 token) với mặt nạ attention ngăn chúng nhìn thấy nhau. Đây là bài toán **xếp thùng** (bin packing), NP-khó, nên không dùng DP mà dùng tham lam: sắp chuỗi giảm dần rồi đặt mỗi chuỗi vào hàng **vừa khít nhất** còn chỗ (best-fit decreasing, tìm hàng bằng tìm kiếm nhị phân trên danh sách chỗ trống đã sắp). Với cùng 100 000 chuỗi ở trên, cách này lấp 99,97% số token của 16 339 hàng. Hai bài toán cạnh nhau cho thấy một bài học chung: khi cấu trúc cho phép (các bucket phủ đoạn liên tiếp), DP tìm được tối ưu; khi không (thùng nhận bất kỳ tổ hợp nào), một heuristic tốt thường đã đủ gần tối ưu.

**Lưu hay tính lại activation.** Lan truyền ngược cần activation của mọi tầng. Lưu hết thì tốn bộ nhớ; **gradient checkpointing** chỉ lưu một số tầng và tính lại phần còn lại trong lượt ngược. Cách đơn giản (Chen và cộng sự, 2016) chia $n$ tầng thành $\sqrt{n}$ đoạn và chỉ lưu đầu mỗi đoạn: $O(\sqrt{n})$ bộ nhớ với khoảng một lượt xuôi thêm. Chọn **tối ưu** những tầng cần lưu với ngân sách bộ nhớ cho trước là một bài toán DP trên dãy tầng (giải thuật revolve của Griewank, và Gruslys và cộng sự, 2016, cho lan truyền ngược qua thời gian); với đồ thị tính toán tổng quát, Checkmate giải bằng quy hoạch tuyến tính nguyên.

**Phép quét tuyến tính.** Các mô hình như Mamba cập nhật một trạng thái ẩn qua từng token theo một truy hồi tuyến tính $h_t = A_t h_{t-1} + B_t x_t$. Đây không phải bài toán tối ưu (không có lựa chọn nào), nhưng có cùng cấu trúc với DP một chiều: mỗi trạng thái tính từ trạng thái trước. Vì phép ghép hai bước truy hồi có tính kết hợp, nó tính được bằng **quét song song** (parallel scan) trên GPU thay vì tuần tự (mục 3.1, bài 2 gặp lại phép quét này). Cùng một ý tưởng nối các bài trong module: đường ngắn nhất và Viterbi dùng cặp phép toán $(\min, +)$, tổng trên mọi đường như lượt xuôi của CTC dùng $(+, \times)$, phép quét dùng $(+, \times)$ trên ma trận; cả ba đều kết hợp, nên đều quét song song được.

**Giải mã có ràng buộc và căn chỉnh.** Viterbi (bài trước), CTC loss trong nhận dạng tiếng nói (tổng trên mọi căn chỉnh giữa khung âm thanh và ký tự, tính bằng DP xuôi-ngược), và căn chỉnh thời gian giữa văn bản và âm thanh đều là DP trên một lưới hai chiều như edit distance.

## Bài tập

Hai bài: edit distance với bộ nhớ $O(\min(n, m))$, khôi phục kịch bản sửa với quy tắc ưu tiên cố định, và WER; rồi chọn $k$ bucket padding tối ưu cho 100 000 độ dài, được so với vét cạn trên hàng trăm trường hợp nhỏ.

:::exercise edit-distance

:::exercise padding-aware-batching

## Tóm tắt

- DP có ích khi có bài toán con chồng lấn và cấu trúc con tối ưu; nó giải mỗi bài toán con một lần.
- Thiết kế theo thứ tự: trạng thái (đủ và không thừa), truy hồi trên lựa chọn cuối cùng, trường hợp cơ sở, thứ tự tính (một thứ tự topo của DAG các trạng thái).
- Memoization sát định nghĩa và làm cài đặt tham chiếu tốt; bảng nhanh hơn, không giới hạn độ sâu, và dễ tiết kiệm bộ nhớ. `@cache` cần đối số băm được, giữ bộ nhớ mãi, và vẫn đệ quy.
- Khôi phục lời giải bằng cách đi ngược qua các lựa chọn đã thắng; giữ hai hàng khi chỉ cần giá trị.
- Edit distance và WER, LIS, cái túi, chia dãy thành đoạn, DP trên khoảng là các mẫu nên nhận ra ngay.
- Trong hệ thống ML: bucket padding, gradient checkpointing, pipeline stage, phép quét của SSM, CTC và Viterbi.
