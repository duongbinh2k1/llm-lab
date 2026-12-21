# Broadcasting và einsum

Code của một transformer là một chuỗi phép toán trên tensor bốn chiều `(batch, heads, seq, head_dim)`, và phần lớn lỗi trong đó **không** báo lỗi: một shape lệch một chút được NumPy hay PyTorch âm thầm "broadcast" thành một shape khác, và mô hình vẫn chạy, chỉ là học sai. Bài này dạy quy tắc broadcasting chính xác, các lỗi im lặng kinh điển, cái giá bộ nhớ của mảng trung gian khi broadcast, sự khác nhau giữa `reshape` và `transpose` khi tách đầu attention, và `einsum`: một ngôn ngữ nhỏ để viết mọi phép nhân và rút gọn tensor bằng chỉ số. Bài tập là một file có năm lỗi kiểu này, lấy từ code transformer thật.

## Quy tắc broadcasting

Khi hai mảng có shape khác nhau tham gia một phép toán từng phần tử (`+`, `-`, `*`, `/`, so sánh, `np.maximum`...), NumPy và PyTorch so shape **từ phải sang trái**:

1. Nếu một mảng có ít chiều hơn, coi như nó có thêm các chiều kích thước 1 **ở bên trái**.
2. Ở mỗi vị trí, hai kích thước phải **bằng nhau**, hoặc một trong hai **bằng 1**. Nếu không: lỗi.
3. Chiều kích thước 1 được "kéo dài" thành kích thước của mảng kia. Shape kết quả là kích thước lớn hơn ở mỗi vị trí.

| Shape A | Shape B | Kết quả | Ví dụ thực tế |
|---|---|---|---|
| `(n, d)` | `(d,)` | `(n, d)` | cộng bias, nhân `gamma` của LayerNorm |
| `(n, d)` | `(n, 1)` | `(n, d)` | chia mỗi hàng cho chuẩn của nó (bài 1) |
| `(n, 1)` | `(1, m)` | `(n, m)` | tích ngoài, bảng khoảng cách |
| `(b, h, s, s)` | `(s, s)` | `(b, h, s, s)` | cộng mask nhân quả vào điểm attention |
| `(4, 3)` | `(4,)` | lỗi | căn từ phải: 3 và 4 khác nhau, không cái nào là 1 |

"Kéo dài" không chép dữ liệu: NumPy dùng **stride 0** cho chiều được broadcast, nên cùng một ô nhớ được đọc lại nhiều lần. `np.broadcast_to(np.arange(3.0), (1000, 3))` có strides `(0, 8)`: đi xuống một hàng không tiến chút nào trong bộ nhớ. Nhưng **kết quả** của phép toán là một mảng đầy đủ, và đó là chỗ bộ nhớ có thể nổ tung (phần sau).

:::question broadcast-shapes

## Lỗi im lặng

Quy tắc trên đủ mạnh để cho qua những thứ bạn không định viết. Ba lỗi gặp thường xuyên nhất:

**Cột trừ vector.** Mô hình hồi quy trả về dự đoán shape `(n, 1)`, nhãn có shape `(n,)`:

```python
y = np.array([1.0, 2.0, 3.0])          # (3,)
p = np.array([[1.1], [1.9], [3.2]])    # (3, 1)
np.mean((y - p) ** 2)                  # 1.42: (3,) - (3, 1) broadcasts to (3, 3)
np.mean((y - p[:, 0]) ** 2)            # 0.02: the intended MSE
```

Phép trừ tạo ra một ma trận $3 \times 3$ của mọi cặp (dự đoán $i$, nhãn $j$), và trung bình của nó gần như không liên quan gì tới lỗi thật. Mô hình vẫn huấn luyện được (gradient vẫn có), chỉ là về một mục tiêu sai. `nn.MSELoss` của PyTorch in một cảnh báo cho đúng trường hợp này, vì nó quá phổ biến.

**Rút gọn mà mất chiều.** `x.mean(axis=-1)` trên `x` shape `(n, d)` cho shape `(n,)`. Trừ nó khỏi `x` thì căn từ phải: `(n,)` được ghép với chiều **cuối** `d`, không phải chiều đầu `n`. Nếu $n \ne d$, lỗi shape lộ ra ngay. Nếu $n = d$ (ví dụ một batch vuông trong test), phép trừ chạy, và mỗi **cột** bị trừ đi trung bình của một **hàng**. Cách sửa luôn là `keepdims=True`, cho shape `(n, 1)`.

**Ma trận vuông che lỗi chuyển vị.** Điểm attention có shape `(..., seq_q, seq_k)`. Khi tự kiểm tra với `seq_q = seq_k`, một kết quả bị chuyển vị có đúng shape và không bị phát hiện bởi phép kiểm tra shape nào.

Phòng tránh: kiểm tra shape bằng `assert` ở biên các hàm quan trọng, **test với các chiều khác nhau** (`n = 3, d = 5` thay vì `n = d = 4`), và đặt tên chiều trong comment hay trong tên biến. Thư viện `jaxtyping` cho phép chú thích kiểu như `Float[Array, "batch seq d_model"]` và kiểm tra lúc chạy.

:::question silent-bug

## Cái giá bộ nhớ của broadcasting

Khoảng cách bình phương giữa mọi điểm của $A$ $(n, d)$ và mọi điểm của $B$ $(m, d)$ viết bằng broadcasting rất gọn:

```python
d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1)    # (n, m, d) temporary, then (n, m)
```

Nhưng hiệu `a[:, None, :] - b[None, :, :]` là một mảng **$(n, m, d)$** thật. Với $n = 2000$, $m = 3000$, $d = 128$ ở float32, đó là 3 GB, và đo trong container Lab cả phép tính mất 2,5 giây. Khai triển bình phương, như bài 1 đã làm với vector đơn vị:

$$\|x - y\|^2 = \|x\|^2 - 2\, x \cdot y + \|y\|^2$$

Số hạng giữa của mọi cặp là **một phép nhân ma trận** `a @ b.T`; hai số hạng còn lại là hai vector broadcast thành $(n, m)$:

```python
d2 = (a * a).sum(1)[:, None] - 2 * a @ b.T + (b * b).sum(1)[None, :]    # only (n, m) temporaries
```

Cùng dữ liệu: 9,4 ms, nhanh hơn 260 lần, và mảng tạm lớn nhất chỉ là kết quả $(n, m)$.

Cái giá của cách khai triển là **sai số do triệt tiêu** (mục 2.6). Khi hai điểm gần nhau nhưng xa gốc tọa độ, $\|x\|^2$ và $2\,x \cdot y$ là hai số lớn gần bằng nhau, và hiệu của chúng mất hầu hết chữ số. Đo với các điểm quanh tọa độ 1000 ở float32: khoảng cách của một điểm tới chính nó ra 32, $-16$, $-32$ thay vì 0, và một khoảng cách đúng 254 ra 224. Ba biện pháp: trừ trung bình khỏi dữ liệu trước (khoảng cách không đổi khi tịnh tiến), tính trong float64, và kẹp kết quả về $\ge 0$ bằng `np.maximum`, vì khoảng cách bình phương âm sẽ làm `np.sqrt` trả `nan`. Vì đúng lý do này, `torch.cdist` có tham số `compute_mode` để chọn giữa hai cách tính, `sklearn.metrics.pairwise.euclidean_distances` dùng khai triển nhưng tính lại bằng float64 khi đầu vào là float32, còn `scipy.spatial.distance.cdist` tính trực tiếp từng hiệu (chính xác nhưng chậm).

Quy tắc chung: trước khi broadcast, nhân kích thước các chiều của **kết quả** lại. Nếu con số đó lớn hơn hẳn đầu vào và đầu ra, hãy tìm cách diễn đạt phần đắt nhất thành một phép nhân ma trận.

:::question broadcast-memory

## Reshape, transpose và tách đầu attention

Multi-head attention chia vector $d_\text{model}$ chiều của mỗi token thành $h$ đầu, mỗi đầu $d_\text{head} = d_\text{model} / h$ chiều. Tensor `(batch, seq, d_model)` phải thành `(batch, heads, seq, head_dim)`, với đầu $j$ nhận các đặc trưng $j \cdot d_\text{head}$ tới $(j+1) \cdot d_\text{head} - 1$ của **mỗi** token.

Hai thao tác khác nhau về bản chất:

- **`reshape`** không di chuyển dữ liệu. Nó cắt lại dãy số theo **thứ tự trong bộ nhớ** thành shape mới. Một mảng `(seq, d_model)` lưu theo hàng có các đặc trưng của token 0 trước, rồi token 1, và cứ thế.
- **`transpose`** (hay `swapaxes`, `permute` trong PyTorch) giữ nguyên từng phần tử nhưng đổi thứ tự các trục, bằng cách hoán đổi strides: vẫn là view, không chép.

Cách đúng: tách chiều **cuối** thành `(heads, head_dim)`, rồi đổi trục:

```python
x.reshape(batch, seq, heads, head_dim).transpose(0, 2, 1, 3)    # (batch, heads, seq, head_dim)
```

Cách sai, `x.reshape(batch, heads, seq, head_dim)`, chạy không lỗi và có đúng shape, nhưng cắt dãy số sai chỗ: "đầu 0" nhận $\text{seq}/\text{heads}$ token **đầu tiên** (mọi đặc trưng của chúng), không phải $d_\text{head}$ **đặc trưng** đầu của mọi token. Mô hình vẫn huấn luyện, nhưng các "vị trí" mà attention nhìn thấy giờ chứa đặc trưng của những token khác. Trong một mô hình nhân quả, điều đó đưa thông tin của token **tương lai** vào các vị trí phía trước, vượt qua mask: loss huấn luyện có thể đẹp một cách đáng ngờ, rồi mô hình hỏng khi sinh văn bản thật.

Sau `transpose`, mảng **không còn liền kề** trong bộ nhớ. Một số thao tác (`.view` của PyTorch, nhiều kernel GPU) đòi mảng liền kề, nên khi ghép đầu lại người ta viết `x.transpose(1, 2).contiguous().view(batch, seq, d_model)`: `contiguous()` chép dữ liệu đúng một lần. Mục 3.1 (NumPy) đi sâu vào strides và view.

:::question reshape-heads

## einsum: phép toán tensor bằng chỉ số

Nhiều phép tính trên tensor dễ viết nhất bằng **ký hiệu chỉ số**: điểm attention là $S_{bhqk} = \sum_d Q_{bhqd} K_{bhkd}$. `np.einsum` (và `torch.einsum`) nhận đúng ký hiệu đó:

```python
scores = np.einsum("bhqd,bhkd->bhqk", q, k)
```

Quy tắc chỉ có hai câu:

1. Mỗi chữ cái là một trục. Các trục cùng chữ cái phải cùng kích thước.
2. Chữ cái xuất hiện ở đầu vào nhưng **không** có sau `->` thì bị **cộng dồn**; thứ tự chữ cái sau `->` là thứ tự trục của kết quả.

| Biểu thức | Phép toán |
|---|---|
| `"i,i->"` | tích vô hướng |
| `"i,j->ij"` | tích ngoài |
| `"ij->ji"` | chuyển vị |
| `"ii->"` | vết (tổng đường chéo) |
| `"ij,j->i"` | nhân ma trận với vector |
| `"ij,jk->ik"` | nhân ma trận |
| `"bij,bjk->bik"` | nhân ma trận theo batch |
| `"bhqd,bhkd->bhqk"` | điểm attention $QK^\top$ |
| `"bhqk,bhkd->bhqd"` | trọng số attention nhân V |

Lợi ích lớn nhất là **tự tài liệu hóa**: chuỗi chỉ số nói rõ trục nào khớp với trục nào, không cần `swapaxes` và `reshape` rải rác. Lỗi chuyển vị trong bài tập nằm đúng ở đây: `"bhqd,bhkd->bhkq"` là một phép tính hợp lệ, chỉ là trả về $(QK^\top)^\top$.

**Hiệu năng.** Mặc định, `np.einsum` tự lặp qua các chỉ số mà không gọi BLAS. Đo trong container Lab với `q`, `k` shape `(8, 32, 512, 128)`:

| Cách viết | Thời gian |
|---|---|
| `q @ k.swapaxes(-1, -2)` | 72 ms |
| `np.einsum("bhqd,bhkd->bhqk", q, k)` | 1065 ms |
| như trên, thêm `optimize=True` | 73 ms |

Với `optimize=True`, NumPy viết lại phép tính thành các lời gọi BLAS. Với **ba** toán hạng trở lên, nó còn chọn **thứ tự** gộp (bài trước: $(AB)x$ so với $A(Bx)$). Ví dụ `np.einsum("ij,jk,kl->il", A, B, C)` với $A$ $(64, 512)$, $B$ $(512, 512)$, $C$ $(512, 8)$: không tối ưu, NumPy lặp qua cả bốn chỉ số cùng lúc, khoảng $4 \times 10^8$ FLOP, mất 163 ms; `optimize=True` gộp $BC$ trước rồi nhân với $A$, khoảng $4{,}7 \times 10^6$ FLOP, mất 0,1 ms. `np.einsum_path` in ra thứ tự nó chọn. `torch.einsum` đưa từng cặp toán hạng về `bmm`; khi có nhiều hơn hai toán hạng, nó chỉ chọn thứ tự tốt nếu gói `opt_einsum` được cài (kiểm tra bằng `torch.backends.opt_einsum.is_available()`), còn không thì gộp từ trái sang phải.

:::question einsum-meaning

:::question einsum-order

## Bài tập

File `tensor_ops.py` có năm hàm, mỗi hàm một lỗi: MSE của dự đoán `(n, 1)` với nhãn `(n,)`, LayerNorm rút gọn mất chiều, khoảng cách bình phương tạo mảng tạm $(n, m, d)$, tách đầu bằng một `reshape` sai, và điểm attention bị chuyển vị trong `einsum`. Test dùng các chiều khác nhau (và một trường hợp vuông cố ý) để lỗi không trốn được, đo bộ nhớ đỉnh bằng `tracemalloc`, và kiểm tra khoảng cách không bao giờ âm.

:::exercise debug-broadcasting

## Tóm tắt

- Broadcasting căn shape từ phải sang trái; mỗi vị trí phải bằng nhau hoặc bằng 1; chiều kích thước 1 được kéo dài bằng stride 0.
- Lỗi nguy hiểm nhất là lỗi không báo: `(n, 1)` trừ `(n,)`, rút gọn không `keepdims`, kết quả bị chuyển vị trên ma trận vuông. Test với các chiều khác nhau.
- Một mảng trung gian broadcast có thể lớn hơn đầu vào hàng nghìn lần; khai triển thành phép nhân ma trận khi có thể, và cẩn thận sai số do triệt tiêu.
- `reshape` cắt lại theo thứ tự bộ nhớ, `transpose` đổi trục; tách đầu attention là reshape chiều cuối rồi transpose.
- `einsum` viết phép toán bằng chỉ số: chữ cái không có ở đầu ra bị cộng dồn. Dùng `optimize=True` trong NumPy để có BLAS và thứ tự gộp tốt.
