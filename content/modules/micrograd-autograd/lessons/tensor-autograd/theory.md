# Một engine autograd trên tensor

Mục 2.2, bài 1 dựng autograd trên từng số; mục 2.2, bài 2 viết tay hàm backward của lớp tuyến tính, softmax và cross-entropy rồi tự ghép chúng theo đúng thứ tự. Bài 1 của mục này dựng một tape có quản lý bộ nhớ nhưng chỉ với các phép toán từng phần tử cùng shape.

Bài này ghép tất cả thành một engine trên tensor đủ để huấn luyện một mô hình nhỏ: mỗi phép toán khai báo VJP của nó, engine lo thứ tự. Phần khó nằm ở chỗ các phép toán thật không giữ nguyên shape: broadcast, nhân ma trận có trục batch, phép rút gọn, tra bảng embedding với chỉ số lặp lại, và log-softmax cần một backward riêng để vừa ổn định vừa tiết kiệm bộ nhớ. Cuối bài, engine huấn luyện một bộ phân loại trên embedding và cho cùng dãy loss với PyTorch tới 10 chữ số.

## Hợp đồng của một phép toán

Mỗi phép toán trong engine gồm hai phần: lượt forward tính một mảng NumPy từ các mảng đầu vào, và một hàm backward nhận $\bar y$ (gradient theo đầu ra, **cùng shape với đầu ra**) và trả về một gradient cho mỗi đầu vào, **cùng shape với đầu vào đó**. Đây chính là VJP $J^\top \bar y$ của bài 2, viết riêng cho từng phép toán mà không bao giờ dựng $J$. Engine chỉ làm ba việc: ghi các nút cha, sắp thứ tự tô pô, và cộng dồn gradient ở nút có nhiều nơi dùng.

Engine trong bài tập còn kiểm tra shape của mọi gradient trả về và báo `RuntimeError` khi sai, vì đó là triệu chứng của gần như mọi lỗi trong một hàm backward.

Mỗi nút tốn một lời gọi Python ở mỗi lượt, cỡ vài micro giây chi phí cố định của Python và NumPy. Với mô hình nhỏ của bài tập (đồ thị 17 nút, batch 24 chuỗi 5 token), gần như toàn bộ thời gian một bước là chi phí đó chứ không phải phép tính.

Với tensor lớn, chi phí này chìm đi trong phép nhân ma trận; với mô hình nhỏ hay batch nhỏ, nó là phần lớn thời gian. Đó là lý do PyTorch viết engine autograd bằng C++, và lý do `torch.compile` và CUDA Graphs (ghi một chuỗi kernel GPU một lần rồi phát lại) có ích: gộp nhiều nút nhỏ thành ít lời gọi lớn.

## Broadcast ở forward, unbroadcast ở backward

Mục 2.2, bài 2 đã nêu quy tắc: một giá trị được broadcast thì được dùng ở nhiều chỗ, nên gradient của nó là tổng. Trong một engine, quy tắc đó phải thành một thuật toán áp dụng được cho mọi cặp shape. NumPy căn shape theo bên phải (mục 2.1, bài 3): $(3, 1)$ với $(2, 1, 4)$ cho $(2, 3, 4)$. Để đưa gradient $\bar y$ cỡ $(2, 3, 4)$ về shape $s$ của một đầu vào, hàm `unbroadcast`:

1. Cộng theo các trục **thêm vào ở đầu**: $\bar y$ có 3 chiều, $s = (3, 1)$ có 2, nên cộng theo trục 0, được $(3, 4)$.
2. Cộng, **giữ chiều** (`keepdims=True`), theo mọi trục mà $s$ có cỡ 1 còn gradient thì không: trục cuối, được $(3, 1)$.

Ví dụ tính tay: `a` cỡ $(3, 1)$ toàn số 1, `b` cỡ $(2, 1, 4)$ toàn số 1, loss là tổng của `a * b`. Mỗi phần tử của `a` được dùng $2 \times 4 = 8$ lần, mỗi lần với hệ số 1, nên `a.grad` là $(3, 1)$ toàn số 8.

Bước "giữ chiều" là chỗ hay sai. Quên `keepdims` thì gradient của `a` có shape $(3,)$ thay vì $(3, 1)$; phép cộng `a.grad + g` với `a.grad` cỡ $(3, 1)$ không báo lỗi mà broadcast thành $(3, 3)$, một ma trận vô nghĩa có đúng số chiều. NumPy chỉ báo lỗi khi cộng in-place (`+=`), nên engine phải tự kiểm tra shape.

:::question unbroadcast-grad

## Nhân ma trận có trục batch

Với $Y = X W$ trên hai trục cuối, mục 2.2, bài 2 cho $\bar X = \bar Y W^\top$ và $\bar W = X^\top \bar Y$, với chuyển vị chỉ trên hai trục cuối (`np.swapaxes(x, -1, -2)`). Khi các trục batch phía trước được broadcast, ví dụ $X$ cỡ $(B, T, d_\text{in})$ nhân trọng số $W$ cỡ $(d_\text{in}, d_\text{out})$ dùng chung, công thức cho $\bar W$ cỡ $(B, d_\text{in}, d_\text{out})$: một gradient riêng cho mỗi chuỗi. `unbroadcast` cộng chúng lại theo trục batch, đúng như quy tắc.

Kết quả đúng, nhưng có một cái giá về bộ nhớ: mảng trung gian lớn gấp $B$ lần gradient của $W$. Với $d_\text{in} = d_\text{out} = 4096$ và $B = 8$ ở float32, đó là $8 \times 64$ MiB = 512 MiB tạm thời cho một gradient 64 MiB. Cài đặt thật gộp các trục batch vào trục hàng trước (`reshape(-1, d_in)`, mục 2.2, bài 2) để có ngay một phép nhân $(d_\text{in}, B T) \times (B T, d_\text{out})$; engine của bài tập dùng cách tổng quát cho đơn giản, vì nó chỉ chạy với tensor nhỏ.

:::question matmul-batch

## Phép rút gọn và reshape

Phép rút gọn là đối ngẫu của broadcast. Lượt forward của `sum(axis)` gộp các phần tử; lượt backward phát lại gradient của tổng cho mọi phần tử đã góp vào: nếu không `keepdims` thì chèn lại trục đã mất (`np.expand_dims`), rồi `broadcast_to` shape đầu vào. `mean` là `sum` nhân với $1/k$, với $k$ là số phần tử được gộp, nên gradient chia cho $k$. `reshape` không đổi dữ liệu, chỉ đổi cách nhìn (mục 3.1, bài 1), nên backward chỉ reshape gradient về shape cũ.

`max` thì khác: gradient chỉ đi vào phần tử đạt cực đại, các phần tử khác nhận 0. Khi nhiều phần tử hòa, mỗi framework có quy ước riêng (PyTorch chia đều gradient của `amax` cho các phần tử bằng nhau). Log-softmax ổn định trừ đi max, nhưng như phần sau cho thấy, backward gộp của nó không cần đi qua max.

## Gather và scatter-add: lượt backward của embedding

Lớp embedding là một phép **gather**: với ma trận $E$ cỡ $(V, d)$ và các id token cỡ $(B, T)$, đầu ra là $E[\text{ids}]$ cỡ $(B, T, d)$. Không có phép nhân nào, nhưng vẫn có gradient: dòng $v$ của $E$ được dùng ở mọi vị trí có id bằng $v$, nên

$$\bar E_v = \sum_{(b, t)\,:\, \text{ids}_{bt} = v} \bar Y_{bt}$$

Đó là một **scatter-add**: rải các gradient về đúng dòng của chúng, cộng dồn khi trùng. Dòng không xuất hiện trong batch nhận gradient 0, nên gradient của embedding thưa: một batch 8 192 token chạm tới nhiều nhất 8 192 trong số $V$ dòng (`nn.Embedding(sparse=True)` tận dụng điều này).

Cái bẫy nằm ở NumPy: `grad[ids] += g` **không** cộng dồn khi `ids` có phần tử lặp. Phép gán theo chỉ số mảng chỉ ghi mỗi vị trí một lần, với giá trị của lần xuất hiện cuối. Cách đúng là `np.add.at(grad, ids, g)`, cộng không đệm (unbuffered).

Với 8 192 token rút theo phân phối Zipf ($p_v \propto 1/v$) từ từ vựng 32 000: chỉ 3 121 id khác nhau, id thường gặp nhất xuất hiện 787 lần, và gradient tính bằng `+=` có sai số tương đối 78 % (theo chuẩn) so với bản đúng. Văn bản thật cũng phân bố gần Zipf, nên lỗi này không phải trường hợp hiếm: nó làm sai gradient đúng ở các token phổ biến nhất.

`np.add.at` chậm hơn các phép vector hóa khác: trên cùng dữ liệu (gradient rộng 64), sắp xếp id rồi cộng theo nhóm bằng `np.add.reduceat` cho cùng kết quả và nhanh hơn trong mọi lần đo, dù chênh lệch nhỏ. Trên GPU, scatter-add dùng phép cộng nguyên tử (atomic), nên thứ tự cộng thay đổi giữa các lần chạy; vì phép cộng float không có tính kết hợp (mục 2.6, bài 2), gradient của embedding có thể khác nhau ở bit cuối giữa hai lần chạy giống hệt. Tài liệu của `torch.use_deterministic_algorithms` liệt kê backward của `nn.Embedding`, `scatter_add_` và `index_add` trên CUDA là không tất định theo mặc định; bật cờ đó buộc dùng bản tất định, chậm hơn.

Cross-entropy dùng cùng cặp phép toán theo trục cuối: `gather_last` lấy $\log p$ của nhãn đúng ở mỗi hàng (`np.take_along_axis`), và backward của nó rải gradient về đúng một vị trí mỗi hàng.

:::question scatter-add

## Log-softmax gộp

Mục 2.6, bài 3 tính log-softmax ổn định bằng cách trừ max: $o = (z - m) - \log \sum_k e^{z_k - m}$. Ghép nó từ các phép toán nhỏ (trừ, exp, tổng, log, trừ) thì đúng về giá trị nhưng tốn bộ nhớ: mỗi phép toán giữ một tensor cỡ $(N, V)$. Viết thẳng VJP của cả khối thì gọn hơn nhiều. Với $p = \text{softmax}(z)$, $\partial o_i / \partial z_j = \delta_{ij} - p_j$, nên

$$\bar z_j = \sum_i \bar o_i (\delta_{ij} - p_j) = \bar o_j - p_j \sum_i \bar o_i, \qquad p = e^{o}$$

Lượt backward chỉ cần **đầu ra** $o$: giữ một tensor cỡ $(N, V)$, không cần max, không cần đầu vào. Với cross-entropy, $\bar o$ chỉ khác 0 ở nhãn đúng, bằng $-1/N$, và công thức cho lại $(p - \text{onehot}(y))/N$ của mục 2.2, bài 2. Ví dụ tính tay: $p = (0{,}5;\ 0{,}25;\ 0{,}25)$ và $\bar o = (1, 0, 0)$ cho $\bar z = (0{,}5;\ -0{,}25;\ -0{,}25)$.

Với logits $(1024, 32\,000)$ float32 (một tensor 125 MiB), PyTorch cho: `log_softmax` giữ 125 MiB, còn công thức ghép tay `log(exp(z) / exp(z).sum(-1, keepdim=True))` giữ 375 MiB. Về số học: với logits $(-1000, 0, 1000)$, `torch.log(torch.softmax(z, -1))[0]` cho $-\infty$ và gradient `nan` ở mọi phần tử, vì $p_0$ tràn dưới về 0 rồi mới lấy log. `log_softmax` cho đúng $-2000$ và gradient $(1, 0, -1)$. Ở cỡ từ vựng của LLM, khoảng cách 3 lần bộ nhớ đó là lý do các thư viện huấn luyện gộp cả log-softmax, cross-entropy và backward của chúng vào một kernel (mục 16.1, bài 2 viết một kernel softmax gộp bằng Triton).

:::question log-softmax-backward

## Function tự viết

Khi một khối phép toán đáng có backward riêng (để tiết kiệm bộ nhớ, để ổn định số học, hay vì forward là một kernel viết bằng Triton, ngôn ngữ viết kernel GPU của mục 16.1), PyTorch cho viết nó thành một `torch.autograd.Function`:

```python
class SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        s = torch.sigmoid(x)
        ctx.save_for_backward(x, s)   # exactly what backward needs
        return x * s

    @staticmethod
    def backward(ctx, grad):
        x, s = ctx.saved_tensors
        return grad * s * (1 + x * (1 - s))  # one gradient per forward input

y = SiLU.apply(x)
```

Đạo hàm suy từ quy tắc tích: $\frac{d}{dx}\, x\sigma(x) = \sigma(x) + x\sigma(x)(1 - \sigma(x)) = s(1 + x(1 - s))$. Hợp đồng giống hệt các phép toán có sẵn: `backward` trả về đúng một giá trị cho mỗi đầu vào của `forward`, `None` cho đầu vào không cần gradient; `ctx` mang những gì forward muốn giữ. Bài tập cài đặt cơ chế `apply` đó và lớp `SiLU` (hàm kích hoạt của khối SwiGLU, mục 5.2, bài 1).

Ba lỗi hay gặp. Trả sai số lượng gradient (PyTorch báo lỗi; engine của bài tập cũng vậy). Sửa in-place một tensor đã `save_for_backward` (bộ đếm phiên bản của bài 1 bắt được). Và backward sai công thức mà không ai biết: luôn chạy `torch.autograd.gradcheck` trên float64, tức kiểm tra bằng sai phân trung tâm của mục 2.2, bài 1, cho mọi Function tự viết. Ngoài ra, backward viết bằng các phép toán không được ghi đồ thị thì không vi phân được lần hai (bài 2), và có thể cho đạo hàm bậc hai sai mà không báo lỗi.

:::question custom-function

## Huấn luyện và đối chiếu với PyTorch

Bài tập ghép mọi phần thành một mô hình: embedding các token của mỗi chuỗi, lấy trung bình theo trục chuỗi, một lớp ẩn với SiLU, một lớp ra, cross-entropy; huấn luyện bằng SGD với learning rate 0,5 trên batch đầy đủ. Mô hình nhỏ (từ vựng 12, $d = 8$, lớp ẩn 16, 4 lớp, 24 chuỗi 5 token), nhưng đi qua mọi phép toán của bài: id lặp lại trong embedding, broadcast của bias, trung bình theo một trục, gather của cross-entropy, Function tự viết.

Cùng tham số khởi tạo, chạy trong PyTorch float64 với `F.embedding`, `F.silu`, `F.cross_entropy` và `torch.optim.SGD`: loss đi từ 1,5208 ở bước đầu xuống 0,9964 ở bước thứ 30. Engine của bài tập phải cho cùng 30 giá trị loss với sai số tương đối $10^{-10}$, và cùng chuẩn gradient của từng tham số ở bước đầu. Khớp tới mức đó nghĩa là mọi VJP đúng tới sai số làm tròn của float64, không chỉ "gần đúng".

:::question backward-order

## Bài tập

Bài tập cài đặt engine trong `tensor.py`:

- `unbroadcast`, và lượt backward của `add`, `mul`, `matmul` (có broadcast trục batch), `tsum`, `reshape`, `exp`, `log`, `relu`.
- `Tensor.backward`: thứ tự tô pô không đệ quy, cộng dồn, kiểm tra shape của gradient.
- `embedding` và `gather_last` với backward scatter-add bằng `np.add.at`.
- `log_softmax` gộp, backward chỉ từ đầu ra; `cross_entropy` ghép từ nó.
- `Function.apply` và lớp `SiLU`; `train` chạy SGD.

Test kiểm tra mọi gradient bằng sai phân trung tâm, id lặp lại, logits cỡ ±1000, số lượng gradient của Function, cộng dồn gradient qua hai lần backward, và so loss của 30 bước huấn luyện với các số PyTorch đã tính sẵn.

:::exercise tensor-engine

## Tóm tắt

- Mỗi phép toán chỉ cần khai báo VJP của nó: nhận gradient cùng shape với đầu ra, trả gradient cùng shape với từng đầu vào. Kiểm tra shape bắt được phần lớn lỗi backward.
- Giá trị được dùng ở nhiều chỗ thì gradient là tổng: broadcast ở forward thành phép cộng ở backward, tra bảng embedding thành scatter-add. Trong NumPy, `grad[ids] += g` làm mất phần của id lặp lại.
- Log-softmax gộp chỉ cần giữ đầu ra; bản ghép tay giữ gấp 3 lần bộ nhớ và có thể cho `nan`.
- Function tự viết có thể sai mà không báo gì: luôn chạy `gradcheck` ở float64.
- Mục 16.1, bài 2 gộp softmax vào một kernel Triton.
