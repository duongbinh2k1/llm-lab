# Bố trí bộ nhớ, stride và view

NumPy và PyTorch dùng cùng một mô hình cho mảng nhiều chiều: một vùng nhớ phẳng, cộng một bộ **shape** và **strides** cho biết cách đọc vùng nhớ đó thành một mảng. Hiểu mô hình này giải thích được một loạt hiện tượng tưởng như ngẫu nhiên: vì sao `x.T` tốn 0,3 micro giây còn `np.ascontiguousarray(x.T)` tốn nửa giây, vì sao `tensor.view(...)` báo lỗi sau một `transpose`, vì sao sửa một biến lại làm thay đổi một mảng khác, vì sao một lát cắt mười phần tử giữ 400 MB không được giải phóng, và vì sao một "ma trận" 2 GB lại không chiếm byte nào. Các module 1.1, 1.3 và 2.1 đã nhắc tới stride; bài này đi hết mô hình, từ công thức địa chỉ tới quy tắc reshape không chép. Bài tập cài đặt chính các phép đó bằng số học trên stride và kiểm tra với NumPy trên vài nghìn trường hợp. Mọi số đo trong bài được đo trong container của Lab (CPU ARM64, NumPy 2.5, PyTorch 2.16).

## Giải phẫu một ndarray

Một `ndarray` gồm:

- **Vùng nhớ** (buffer): một dãy byte liền nhau, và một con trỏ tới byte đầu tiên mà mảng này dùng.
- **dtype**: kiểu và kích thước một phần tử (`itemsize`), ví dụ `float32` là 4 byte.
- **shape**: số phần tử theo mỗi trục.
- **strides**: số **byte** phải nhảy để tăng chỉ số của mỗi trục thêm 1 (PyTorch đếm bằng **số phần tử**, không phải byte).
- **base**: mảng sở hữu vùng nhớ, nếu mảng này chỉ mượn; **flags** ghi lại mảng có liền mạch không, có ghi được không.

Địa chỉ của phần tử $(i_0, i_1, \dots, i_{n-1})$ là

$$\text{địa chỉ} = \text{đầu} + \sum_k i_k \cdot \text{strides}_k$$

Với `x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)`, strides là `(48, 16, 4)`: sang phần tử kế theo trục cuối nhảy 4 byte, sang hàng kế nhảy 16 byte (một hàng 4 phần tử), sang "trang" kế nhảy 48 byte. Đây là thứ tự **C** (row-major, trục cuối nhanh nhất), mặc định của NumPy và PyTorch. Thứ tự **F** (column-major, của Fortran, MATLAB, và của BLAS khi nói tới ma trận cột) làm ngược lại: trục đầu nhanh nhất, với cùng shape đó strides là `(4, 8, 24)`.

Vì shape và strides chỉ là siêu dữ liệu, nhiều phép toán chỉ cần **tính strides mới** mà không chạm vào dữ liệu:

- `x.T` đảo thứ tự trục, strides thành `(4, 16, 48)`.
- `x[:, ::2, 1:]` giữ strides của trục đầu và trục cuối, nhân đôi stride trục giữa thành 32, và dời con trỏ đầu thêm 4 byte: strides `(48, 32, 4)`.
- `x[:, 1]` bỏ một trục và dời con trỏ đầu thêm 16 byte.

Các mảng như vậy là **view**: chúng dùng chung vùng nhớ với mảng gốc. Tạo một view `big[::2, ::2]` của một ma trận 8192 × 8192 float32 (268 MB) mất 0,3 micro giây; chép nó bằng `.copy()` mất 10 ms, khoảng 33 000 lần lâu hơn.

:::question strides-arithmetic

:::question strides-of-a-view

## View hay copy

Quy tắc tổng quát: một phép toán trả về view nếu kết quả mô tả được bằng một bộ (con trỏ đầu, shape, strides) trên vùng nhớ cũ; nếu không, nó phải chép.

| Phép toán | Kết quả |
|---|---|
| Slicing cơ bản `x[a:b:c, i]`, `x[..., None]` | view |
| `transpose`, `.T`, `swapaxes`, `moveaxis` | view |
| `reshape`, `ravel` | view nếu được, không thì copy |
| `flatten`, `.copy()`, `np.array(x)` | luôn copy |
| `np.broadcast_to`, `sliding_window_view` | view chỉ đọc |
| Fancy indexing `x[[0, 2]]`, mặt nạ bool `x[x > 0]` | luôn copy |
| `x.astype(...)` khác dtype | copy |

Fancy indexing luôn chép vì các chỉ số tùy ý không tạo thành một cấp số cộng, nên không có stride nào mô tả được. Cũng vì vậy, **gán** qua fancy indexing (`x[[0, 2]] = 0`) sửa mảng gốc, còn **đọc** qua nó rồi sửa (`y = x[[0, 2]]; y[:] = 0`) thì không.

Đừng đoán: `np.shares_memory(a, b)` cho biết chắc chắn hai mảng có dùng chung byte nào không (`np.may_share_memory` nhanh hơn nhưng chỉ so khoảng địa chỉ, có thể báo dương tính giả).

:::question view-or-copy

## Khi nào reshape phải chép

`reshape` đổi shape mà giữ nguyên thứ tự đọc C của các phần tử. Nó làm được bằng view khi và chỉ khi các trục bị **gộp** lại với nhau vốn đã nằm liền nhau trong bộ nhớ. Cách kiểm tra: ghép các trục cũ và các trục mới thành từng nhóm có cùng số phần tử (ví dụ `(2, 3, 4) → (6, 4)` ghép trục cũ `2, 3` với trục mới `6`). Trong mỗi nhóm, các trục cũ phải thỏa $\text{strides}_k = \text{dims}_{k+1} \cdot \text{strides}_{k+1}$, tức trục ngoài nhảy đúng bằng kích thước của trục trong. Các trục kích thước 1 được bỏ qua, stride của chúng không quan trọng. Tách một trục ra (`(6, 4) → (2, 3, 4)`) thì luôn được.

Hệ quả quen thuộc: `x.T.reshape(-1)` của một ma trận không thể là view, vì sau transpose các phần tử theo thứ tự đọc C không còn cách đều nhau. NumPy 2 cho phép đòi rõ ràng không được chép:

```python
np.reshape(x.transpose(0, 2, 1), (2, 12), copy=False)
# ValueError: Unable to avoid creating a copy while reshaping.
```

PyTorch tách hai ý này thành hai hàm. `tensor.view(shape)` **chỉ** làm view và báo lỗi nếu không được; `tensor.reshape(shape)` làm view nếu được, không thì chép, giống `np.reshape`:

```python
t = torch.arange(24.).reshape(2, 3, 4).transpose(1, 2)   # strides (12, 1, 4), không liền mạch
t.view(2, 12)
# RuntimeError: view size is not compatible with input tensor's size and stride
# (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
```

Đây là lỗi kinh điển khi viết lại attention nhiều đầu (mục 2.1, bài 3): sau `transpose(1, 2)` để gộp các đầu lại, phải gọi `.contiguous().view(...)` hoặc `.reshape(...)`. Cả hai đều chép; `.view` chỉ bắt bạn thấy rõ điều đó.

:::question reshape-needs-copy

## Liền mạch và hiệu năng

Một mảng **liền mạch** (C-contiguous) là mảng mà đọc theo thứ tự chỉ số C cũng là đọc tuần tự trong bộ nhớ: `x.flags.c_contiguous`, `tensor.is_contiguous()`. Như module 1.1 đã đo, đọc tuần tự tận dụng trọn từng cache line và bộ prefetch, còn nhảy cóc thì không. Đo trên ma trận 8192 × 8192 float32:

| Thao tác | Thời gian |
|---|---|
| Tổng 1024 hàng `x[i].sum()` (đọc liền) | 2,8 ms |
| Tổng 1024 cột `x[:, i].sum()` (nhảy 32 KB mỗi phần tử) | 70 ms |
| `x.copy()` (chép tuần tự 268 MB) | 13 ms |
| `np.ascontiguousarray(x.T)` (chép kèm chuyển vị) | 578 ms |

Chép kèm chuyển vị chậm hơn chép thường **44 lần** dù cùng số byte, vì một phía đọc hoặc ghi theo cột. Các phép rút gọn của NumPy thì khéo hơn: `x.sum(axis=0)` (5,7 ms) và `x.T.sum(axis=1)` (5,6 ms) đều nhanh, vì NumPy tự chọn thứ tự duyệt theo bộ nhớ chứ không theo chỉ số.

Vì vậy:

- **Không gọi** `ascontiguousarray` hay `.contiguous()` "cho chắc": nếu mảng đã liền mạch, nó không làm gì; nếu chưa, nó tốn một lần chép đầy đủ.
- **Có gọi** khi một hàm bên dưới đòi bộ nhớ liền mạch và sẽ phải chép đằng nào cũng vậy, hay khi cùng một mảng chuyển vị được đọc rất nhiều lần: chép một lần rẻ hơn nhảy cóc mãi. Các kernel C, CUDA hay Triton viết tay thường giả định đầu vào liền mạch; truyền vào một view chuyển vị là một lỗi âm thầm cho ra kết quả sai.
- PyTorch còn có `memory_format=torch.channels_last` cho ảnh: cùng shape `(N, C, H, W)` nhưng strides đặt kênh là trục nhanh nhất, kiểu bố trí mà nhiều kernel tích chập trên GPU chạy nhanh hơn.

## Stride 0 và stride tricks

Stride không nhất thiết dương hay khác 0. **Stride 0** nghĩa là tăng chỉ số mà không di chuyển: mọi phần tử theo trục đó là cùng một ô nhớ. Đó là cách broadcasting hoạt động (mục 2.1, bài 3): `np.broadcast_to(np.arange(4.0), (3, 4))` có strides `(0, 8)` và là view **chỉ đọc**, vì ghi vào một ô sẽ thay đổi cả cột.

`numpy.lib.stride_tricks.as_strided(x, shape, strides)` cho phép tự đặt shape và strides tùy ý. Ví dụ kinh điển là **cửa sổ trượt**: với `x` một chiều, `shape = (n - w + 1, w)` và `strides = (s, s)` (với $s$ là stride của `x`) cho mỗi hàng là một cửa sổ dài $w$ bắt đầu sau hàng trước một phần tử. Với một triệu số float32 và cửa sổ 512, `sliding_window_view` cho shape `(999489, 512)` và `nbytes` báo 2047 MB, nhưng không chiếm thêm byte nào. Đó là cách tạo các khung âm thanh, các đoạn văn bản chồng lấp để huấn luyện, hay các mảng `im2col` cho tích chập; trong PyTorch là `tensor.unfold(dim, size, step)` (ví dụ `torch.arange(10.).unfold(0, 4, 2)` có shape `(4, 4)`, strides `(2, 1)`).

Hai cảnh báo:

- **View rẻ không có nghĩa là tính trên nó rẻ.** Trung bình mọi cửa sổ trên view đó vẫn đọc $(n - w + 1) \cdot w \approx 5 \times 10^8$ phần tử: 87 ms. Cùng kết quả bằng tổng tích lũy, $(c_{i+w} - c_i)/w$, chỉ tốn 5,8 ms. Bài 2 quay lại kiểu biến đổi này.
- **`as_strided` không kiểm tra biên.** Strides sai sẽ đọc ra ngoài vùng nhớ: dữ liệu rác, hay chương trình chết. Luôn tính shape cẩn thận, ưu tiên `sliding_window_view` hay `broadcast_to` khi có, và đặt `writeable=False` cho mọi view có các phần tử chồng lấp, vì ghi vào một ô sẽ hiện ra ở nhiều vị trí.

## Aliasing khi ghi tại chỗ

View dùng chung bộ nhớ, nên **ghi vào view là ghi vào mảng gốc**. Đây vừa là tính năng (cập nhật một phần mảng mà không chép) vừa là nguồn lỗi kinh điển:

```python
col = data[:, 0]     # view
col -= col.mean()    # vừa chuẩn hóa luôn cột đầu của data
```

Muốn một bản độc lập thì phải `.copy()` rõ ràng.

Trường hợp khó hơn là khi vế trái và vế phải của một phép ghi tại chỗ **chồng lấp** nhau. NumPy (từ bản 1.13) phát hiện chồng lấp và dùng một bản tạm, nên kết quả luôn **như thể** vế phải được chép trước: `a += a.T` cho một ma trận đối xứng đúng, và với `v = np.arange(10)`, `v[1:] += v[:-1]` cho `[0, 1, 3, 5, 7, ...]` (mỗi phần tử cộng giá trị **cũ** của phần tử trước nó), chứ không phải tổng tích lũy. PyTorch thì từ chối hẳn:

```
RuntimeError: unsupported operation: some elements of the input tensor and the
written-to tensor refer to a single memory location. Please clone() the tensor ...
```

Các tham số `out=` của NumPy (`np.add(a, b, out=a)`) cho phép ghi kết quả vào một mảng có sẵn, tránh cấp phát mảng tạm; với dữ liệu lớn, đó là cách giảm bộ nhớ đỉnh (bài 2).

:::question aliasing

## View giữ sống bộ nhớ

Một view giữ một tham chiếu tới mảng gốc (`.base`), nên vùng nhớ gốc không được giải phóng chừng nào view còn sống. Đo bằng `tracemalloc`: cấp phát 50 triệu số float64 (400 MB), lấy `small = a[:10]`, rồi `del a`: **400 MB vẫn bị giữ**. `small = small.copy()` giải phóng tất cả, chỉ còn 1 KB.

Lỗi này hay gặp khi đọc một tệp lớn rồi giữ lại một mẩu nhỏ, hay khi lưu cache các lát cắt của một batch. Bản PyTorch của nó tệ hơn một bậc: `torch.save` lưu cả **storage** bên dưới một tensor, nên lưu một view nhỏ của một tensor lớn ghi ra đĩa toàn bộ tensor lớn. Gọi `.clone()` trước khi lưu.

## Bảng đối chiếu với PyTorch

| NumPy | PyTorch | Ghi chú |
|---|---|---|
| `x.strides` (byte) | `t.stride()` (phần tử) | |
| con trỏ đầu, `x.base` | `t.storage_offset()`, `t.untyped_storage()` | `torch.arange(10.)[3:].storage_offset()` là 3 |
| `x.flags.c_contiguous` | `t.is_contiguous()` | |
| `np.reshape` | `t.reshape` | view nếu được, không thì copy |
| `np.reshape(..., copy=False)` | `t.view` | lỗi nếu cần copy |
| `np.ascontiguousarray` | `t.contiguous()` | không làm gì nếu đã liền mạch |
| `np.broadcast_to` | `t.expand` | stride 0, không chép |
| `np.tile` | `t.repeat` | chép thật |
| `sliding_window_view` | `t.unfold` | |
| `as_strided` | `t.as_strided` | chỉ kiểm tra không vượt quá storage; không kiểm tra chồng lấp hay phạm vi của tensor gốc |

:::question torch-equivalents

## Bài tập

Bài tập cài đặt bằng tay những gì NumPy làm bên dưới: `contiguous_strides` cho thứ tự C và F, `reshape_strides` quyết định một reshape có làm được bằng view không và nếu được thì với strides nào (thuật toán gom nhóm ở trên, so với `np.reshape(..., copy=False)` trên khoảng 5000 view ngẫu nhiên), `broadcast_view` với stride 0, và `sliding_windows` có bước nhảy trên cả mảng không liền mạch, tất cả là view chỉ đọc qua `as_strided`.

:::exercise strided-views

## Tóm tắt

- Mảng nhiều chiều là một vùng nhớ phẳng cộng shape và strides. Phép nào chỉ cần đổi con trỏ đầu, shape và strides thì cho view, gần như miễn phí.
- `reshape` chỉ là view khi các trục bị gộp vốn nằm liền nhau trong bộ nhớ. Sau `transpose` thường phải chép, và chép kèm chuyển vị chậm hơn chép thường 44 lần trên máy đo.
- Ghi vào view là ghi vào mảng gốc, và một view nhỏ giữ sống cả vùng nhớ lớn. Cần bản độc lập thì `.copy()`; nghi ngờ thì hỏi `np.shares_memory`.
- Stride 0 và cửa sổ trượt tạo mảng lớn mà không chiếm thêm bộ nhớ, nhưng tính trên chúng vẫn phải đọc từng phần tử. Bài 2 thay phép tính đó bằng tổng tích lũy.
