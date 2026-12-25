# Vector hóa

Một vòng lặp Python trên một triệu số mất khoảng 50 ms; cùng phép tính bằng một biểu thức NumPy mất 0,35 ms. Khoảng cách 140 lần đó là lý do toàn bộ hệ sinh thái khoa học dữ liệu và học máy trong Python xoay quanh **vector hóa**: diễn đạt phép tính trên cả mảng, để vòng lặp thật chạy trong mã C đã biên dịch. Bài này giải thích khoảng cách đó đến từ đâu, các công cụ để vector hóa (ufunc, rút gọn theo trục, `accumulate`, `reduceat`, `at`), cách chuyển các mẫu vòng lặp quen thuộc, và hai cái bẫy của vector hóa thiếu suy nghĩ: mảng tạm ngốn bộ nhớ, và các phép tính tuần tự vốn không vector hóa được. Mọi số đo trong bài lấy từ container của Lab (CPU ARM64, NumPy 2.5).

## Vì sao vòng lặp Python chậm

Tính `x * x + 1` trên một triệu số float:

| Cách | Thời gian | Mỗi phần tử |
|---|---|---|
| Vòng lặp Python trên `list` | 49 ms | 49 ns |
| `np.vectorize(lambda v: v * v + 1)` | 120 ms | 120 ns |
| Biểu thức NumPy `x * x + 1.0` | 0,35 ms | 0,35 ns |

Mỗi bước của vòng lặp Python làm rất nhiều việc ngoài phép nhân: đọc bytecode, tra kiểu của toán hạng lúc chạy, gọi hàm nhân tương ứng, cấp phát một đối tượng `float` mới cho kết quả (mỗi số Python là một đối tượng 24 byte trên heap), cập nhật bộ đếm tham chiếu. Vòng lặp C bên trong NumPy biết trước kiểu của mọi phần tử, đọc chúng tuần tự từ một vùng nhớ liền mạch, và trình biên dịch dùng được lệnh SIMD để xử lý nhiều phần tử một lúc.

Hai hệ quả ít người để ý:

- **Lặp Python qua một ndarray còn chậm hơn lặp qua list.** Mỗi lần lấy một phần tử, NumPy phải tạo một đối tượng `np.float64` mới: `sum(arr)` trên một triệu phần tử mất 51 ms, trong khi `sum(lst)` trên list cùng giá trị mất 3 ms. Đừng viết `for v in arr` trên dữ liệu lớn.
- **`np.vectorize` không vector hóa gì cả.** Nó chỉ là một vòng lặp Python bọc quanh hàm của bạn, cho tiện broadcasting, và chậm hơn cả vòng lặp viết tay.

Ngược lại, mỗi lời gọi NumPy có một **chi phí cố định** khoảng một micro giây (kiểm tra kiểu, chọn vòng lặp, cấp phát kết quả). Trên 8 phần tử, `s * s + 1.0` bằng NumPy mất 1,0 µs, chậm hơn list comprehension (0,33 µs). Quy tắc thực hành: vector hóa theo các trục **lớn**, và nếu phải lặp thì lặp trên một số ít khối lớn chứ không phải trên từng phần tử; 1000 phép NumPy trên mảng 16 phần tử mất 0,7 ms, gần như toàn bộ là chi phí cố định.

:::question python-loop-cost

## Ufunc và rút gọn theo trục

Một **ufunc** (universal function) là một hàm theo từng phần tử với broadcasting: `np.add`, `np.multiply`, `np.exp`, `np.maximum`, các phép so sánh. Các toán tử `+`, `*`, `<` gọi các ufunc tương ứng. Ngoài cách gọi trực tiếp, ufunc có năm phương thức (`reduce`, `accumulate`, `reduceat` và `outer` chỉ dành cho ufunc hai ngôi; `at` dùng được cả với ufunc một ngôi, như `np.negative.at`):

| Phương thức | Ý nghĩa | Ví dụ |
|---|---|---|
| `reduce` | gộp theo một trục | `np.add.reduce(x, axis=0)` là `x.sum(axis=0)` |
| `accumulate` | giữ mọi kết quả trung gian | `np.maximum.accumulate(x)`: max chạy |
| `reduceat` | gộp từng đoạn liên tiếp | tổng từng câu trong một batch đã nối |
| `at` | cộng không đệm tại các chỉ số | `np.add.at(out, idx, v)`, chỉ số lặp vẫn cộng dồn |
| `outer` | mọi cặp | `np.subtract.outer(a, b)` |

Các phép rút gọn nhận `axis` (một trục hay một tuple trục) và `keepdims=True` để giữ trục đã rút gọn với kích thước 1, nhờ đó kết quả broadcast ngược lại được với đầu vào: `x - x.max(axis=-1, keepdims=True)` là bước đầu của softmax ổn định (mục 2.6). Max chạy trên một triệu số bằng `np.maximum.accumulate` mất 3,5 ms, vòng lặp Python 57 ms.

:::question keepdims

## Chuyển các mẫu vòng lặp

Phần lớn vòng lặp trong mã xử lý dữ liệu rơi vào vài mẫu, mỗi mẫu có một cách viết NumPy:

| Mẫu vòng lặp | NumPy | Số đo |
|---|---|---|
| `if v > 0: v else: 0.01 * v` | `np.where(x > 0, x, 0.01 * x)` hay `np.maximum(x, 0.01 * x)` | 1,9 ms và 1,7 ms cho $10^6$ phần tử |
| Đếm số lần mỗi id xuất hiện | `np.bincount(ids, minlength=V)` | 5 triệu id: 7 ms; `np.unique(..., return_counts=True)` 68 ms; `collections.Counter` 476 ms |
| Cộng theo nhóm | `np.add.at`, `np.bincount(ids, weights=w)`, hay sắp xếp rồi `np.add.reduceat` | xem dưới |
| Tìm khoảng chứa một giá trị | `np.searchsorted(edges, x)` | bài lấy mẫu ở mục 2.3 |
| Top-k | `np.argpartition` rồi chỉ sắp $k$ phần tử | $64 \times 50\,000$, $k = 50$: 27 ms so với 200 ms của `argsort` |
| Mặt nạ padding | `np.arange(T) < lengths[:, None]` | 62 µs so với 120 µs vòng lặp trên 256 hàng |
| Trung bình trượt | tổng tích lũy $c$ có thêm $c_0 = 0$: $(c_{i+w} - c_i)/w$ | bài 1: 5,8 ms so với 87 ms |

Hai chi tiết đáng nhớ:

**`out[idx] += v` mất các chỉ số lặp lại.** Biểu thức này được dịch thành `out[idx] = out[idx] + v`: đọc mọi ô, cộng, rồi ghi; một ô xuất hiện ba lần trong `idx` chỉ được ghi giá trị cuối cùng, tức chỉ cộng một lần. `np.add.at` làm phép cộng **không đệm**, mỗi lần xuất hiện cộng một lần. Gom tổng của một triệu hàng 16 chiều vào 1000 nhóm: vòng lặp Python theo hàng 780 ms, `np.add.at` 110 ms, sắp xếp rồi `reduceat` 153 ms, `bincount` từng cột 71 ms. Đây chính là phép `index_add_` / `scatter_add_` của PyTorch, và là backward của một lớp embedding: một token xuất hiện nhiều lần trong batch thì gradient của mọi lần xuất hiện phải cộng dồn vào cùng một hàng của ma trận embedding.

**`argpartition` là $O(n)$.** `np.argpartition(x, -k, axis=-1)[..., -k:]` cho chỉ số của $k$ phần tử lớn nhất, nhưng không theo thứ tự: nó chỉ bảo đảm phần tử ở vị trí `-k` đứng đúng chỗ, mọi phần tử lớn hơn nằm sau nó; sắp xếp lại $k$ phần tử đó tốn $O(k \log k)$. `torch.topk` làm việc tương tự trên GPU, và là bước đầu của top-k sampling (mục 8.8, bài 1).

:::question scatter-add

:::question loop-patterns

## Mảng tạm và bộ nhớ đỉnh

Mỗi phép toán trong một biểu thức NumPy cho ra một mảng mới. `2.0 * a * a + 3.0 * a + 1.0` trên 10 triệu số float64 (80 MB) gồm năm phép; bộ nhớ đỉnh đo bằng `tracemalloc` là 160 MB, gấp đôi kết quả, và mất 17,8 ms. Đỉnh chỉ gấp đôi nhờ hai điều. Một mảng tạm được giải phóng ngay khi không còn ai tham chiếu. Và NumPy **tái dùng tại chỗ** một mảng tạm mà không ai khác giữ (temporary elision, với mảng từ 256 KiB trở lên): trong `2.0 * a * a`, phép nhân thứ hai ghi thẳng vào mảng tạm của `2.0 * a`. Đặt tên cho các bước trung gian tắt cơ chế đó, vì tên vẫn giữ mảng: `t = 2.0 * a; r = t + 3.0; r = r * a; r = r + 1.0` có đỉnh 240 MB và mất 20 ms. Ba cách giảm:

- **Viết lại để ít phép hơn.** Dạng Horner `(2.0 * a + 3.0) * a + 1.0` có bốn phép thay vì năm, và mỗi mảng tạm đều được tái dùng: đỉnh 80 MB, 11,5 ms.
- **Ghi tại chỗ** bằng toán tử `*=`, `+=` hay tham số `out=`: `r = a * 2.0; r += 3.0; r *= a; r += 1.0` có bộ nhớ đỉnh 80 MB, đúng bằng kết quả. Elision là một tối ưu tự động, không phải lời hứa: mảng nhỏ, mảng tạm có tên hay một tham chiếu giữ ở đâu đó đều tắt nó. Ghi tại chỗ cho đúng hành vi đó một cách tường minh, và là cách duy nhất khi kết quả phải ghi vào một mảng có sẵn (một buffer cấp phát trước, một lát của mảng lớn hơn).
- **Chia khối**: khi chính kết quả cũng quá lớn (ví dụ softmax trên $20\,000 \times 4096$ số float32 mất 287 ms và 328 MB cho mỗi mảng trung gian), xử lý từng khối hàng rồi ghi vào một mảng kết quả có sẵn, hay rút gọn ngay trong từng khối. Khối nên đủ lớn (trên $10^5$ phần tử) để chi phí cố định của mỗi lời gọi không đáng kể.

Cái bẫy lớn nhất là **broadcasting tạo ra mảng tạm có số chiều cao hơn cả đầu vào lẫn kết quả.** Khoảng cách bình phương giữa mọi cặp hàng của $A$ $(n, d)$ và $B$ $(m, d)$ viết tự nhiên là `((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)`, nhưng mảng hiệu ở giữa có shape $(n, m, d)$:

| $n \times m \times d$ | Cách | Thời gian | Bộ nhớ đỉnh |
|---|---|---|---|
| $500 \times 1000 \times 128$ | broadcast rồi rút gọn | 60 ms | 516 MB |
| $500 \times 1000 \times 128$ | khai triển $\lVert a \rVert^2 + \lVert b \rVert^2 - 2\,a \cdot b$ | 2,9 ms | 12,5 MB |
| $2000 \times 3000 \times 128$ | broadcast rồi rút gọn | tiến trình bị kill: cần 6 GB | |

Cách khai triển dồn phần nặng vào một phép nhân ma trận (BLAS, mục 2.1, bài 2): nhanh hơn 20 lần, ít bộ nhớ hơn 40 lần. Cái giá là **triệt tiêu**: với các vector nằm quanh 1000, $\lVert a \rVert^2 \approx 1{,}3 \times 10^8$, nên khoảng cách từ một điểm tới chính nó ra $1{,}2 \times 10^{-7}$ thay vì 0, và có ô ra số âm $-8{,}9 \times 10^{-8}$; phải kẹp về 0 trước khi lấy căn. Đây cũng là cách các thư viện tìm kiếm vector (mục 10.1, bài 2) tính khoảng cách.

:::question broadcast-memory

:::question temporaries

## Khi không vector hóa được

Vector hóa đòi hỏi các phần tử được tính **độc lập** với nhau. Một phép tính mà bước $t$ cần kết quả của bước $t - 1$ thì không:

$$m_t = \alpha x_t + (1 - \alpha) m_{t-1}$$

(trung bình trượt hàm mũ, chính là cập nhật moment của Adam theo thời gian, hay trạng thái của một RNN). Vòng lặp Python trên 100 000 phần tử mất 25 ms. Các lựa chọn:

- **Tìm dạng đóng.** Khai triển hồi quy cho $m_t = \sum_{s=1}^{t} \alpha (1 - \alpha)^{t-s} x_s + (1 - \alpha)^t m_0$: một tổng có trọng số, tính được bằng tổng tích lũy của $\alpha x_s / (1 - \alpha)^s$ rồi nhân lại với $(1 - \alpha)^t$. Trên dãy dài, $(1 - \alpha)^{-s}$ tràn số nhanh, nên trong thực tế phải chia khối; dạng đóng hiếm khi miễn phí. Trung bình trượt cửa sổ cố định (bài tập) cũng dùng tổng tích lũy, và tổng tích lũy có rủi ro riêng: với float32 quanh $10^6$, tổng chạy tới $10^{11}$ và sai số làm tròn của nó (mục 2.6) lên tới 576 đơn vị trong trung bình cửa sổ 64. Phải cộng dồn trong float64.
- **Dùng `ufunc.accumulate`** khi bước cập nhật là một phép hai ngôi có sẵn (`np.add`, `np.maximum`, `np.multiply`).
- **Đổi thứ tự lặp:** lặp theo trục tuần tự nhưng vector hóa theo các trục còn lại. Một RNN chạy vòng lặp theo thời gian, nhưng mỗi bước xử lý cả batch và cả chiều ẩn bằng một phép nhân ma trận.
- **Biên dịch vòng lặp:** Numba, Cython, viết bằng C++ (các module 1.3, 1.4), hay `torch.compile`. Vòng lặp biên dịch trên mảng có kiểu cố định chạy ở tốc độ C.
- **Quét song song** (parallel scan): mỗi bước là một ánh xạ affine $m \mapsto a m + b$, và phép hợp các ánh xạ affine có tính kết hợp, nên cả dãy tính được trong $O(\log n)$ bước song song. Các mô hình không gian trạng thái như Mamba dựa vào đúng điều này để huấn luyện song song trên GPU.

## Quy trình

1. Viết phiên bản vòng lặp **rõ ràng nhất**, chậm cũng được: đó là tham chiếu.
2. Viết phiên bản vector hóa, so với tham chiếu bằng `np.allclose` trên đầu vào ngẫu nhiên, kể cả các trường hợp biên (mảng rỗng, chỉ số lặp lại, cửa sổ dài bằng cả mảng).
3. Đo cả **thời gian** và **bộ nhớ đỉnh** (`tracemalloc`) trên kích thước thật. Một phiên bản vector hóa nhanh hơn 10 lần nhưng cần 40 lần bộ nhớ có thể không chạy nổi ở kích thước thật.

## Bài tập

Bài tập vector hóa năm phép: khoảng cách bình phương giữa mọi cặp hàng mà không tạo mảng $(n, m, d)$ (test đo bộ nhớ đỉnh), top-k nhanh hơn một nửa `argsort` toàn bộ, tổng theo nhóm với id lặp lại (test so với vòng lặp Python đo trong cùng lần chạy), mặt nạ padding, và trung bình trượt có chi phí không đổi theo độ dài cửa sổ và đúng với float32 quanh $10^6$.

:::exercise vectorize-ops

## Tóm tắt

- Vòng lặp Python trả giá cho từng phần tử, còn mỗi lời gọi NumPy tốn khoảng một micro giây cố định: vector hóa theo trục lớn, và nếu phải lặp thì lặp trên ít khối lớn.
- `out[idx] += v` làm mất các chỉ số lặp lại; cộng theo nhóm thì dùng `np.add.at` hay `np.bincount`.
- Broadcasting có thể tạo mảng tạm lớn hơn cả đầu vào lẫn kết quả. Khai triển thành phép nhân ma trận tránh được điều đó, với cái giá là triệt tiêu.
- Khi bước sau cần kết quả của bước trước, hãy đổi trục lặp, tìm dạng đóng, hoặc biên dịch vòng lặp.
- Đo cả thời gian lẫn bộ nhớ đỉnh. Tìm kiếm vector ở mục 10.1, bài 2 dùng lại cách khai triển khoảng cách này.
