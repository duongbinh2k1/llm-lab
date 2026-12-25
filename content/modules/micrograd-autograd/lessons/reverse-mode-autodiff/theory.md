# Forward mode, reverse mode, đạo hàm bậc hai và gradient checkpointing

Mục 2.2, bài 2 đã đặt backpropagation vào ngôn ngữ Jacobian: quy tắc chuỗi là một tích các Jacobian, reverse mode nhân từ trái sang bằng các **vector-Jacobian product** (VJP), forward mode nhân từ phải sang bằng các **Jacobian-vector product** (JVP), và Hessian-vector product (HVP) tính được bằng "double backward" với giá cỡ vài lần một gradient.

Bài này đi sâu vào ba điểm mà bài đó chỉ nêu tên. Thứ nhất, forward mode chạy thế nào (số đối ngẫu, dual numbers), tốn gì, và khi nào nó thắng reverse mode, đo trên Jacobian đầy đủ. Thứ hai, đạo hàm bậc hai: autograd vi phân chính lượt backward của nó ra sao, và hai cách tính Hessian-vector product. Thứ ba, cái giá bộ nhớ của reverse mode và cách trả bớt nó bằng **gradient checkpointing**, có số đo.

## JVP, VJP và chi phí của một Jacobian đầy đủ

Với $f: \mathbb{R}^n \to \mathbb{R}^m$ có Jacobian $J$ cỡ $m \times n$ tại $x$:

- **JVP**: nhận một hướng $v \in \mathbb{R}^n$ (vector tiếp tuyến, tangent), trả về $Jv \in \mathbb{R}^m$: đầu ra thay đổi bao nhiêu khi nhích $x$ theo hướng $v$. Một lượt **forward** mang theo tangent.
- **VJP**: nhận một vector $u \in \mathbb{R}^m$ (vector đối tiếp tuyến, cotangent, ví dụ gradient của loss theo đầu ra), trả về $J^\top u \in \mathbb{R}^n$. Một lượt forward ghi tape, rồi một lượt **backward**.

Mỗi JVP hay VJP tốn cỡ vài lần chi phí một lượt forward, bất kể $n$ và $m$, và không bao giờ dựng $J$. Chúng liên hệ qua đẳng thức $u^\top (J v) = (J^\top u)^\top v$; bài tập dùng đẳng thức này để kiểm tra hai hàm của bạn khớp nhau mà không cần $J$.

Muốn cả ma trận $J$ thì phải lặp: $n$ JVP với các vector đơn vị $e_j$ cho $n$ cột, hoặc $m$ VJP với $e_i$ cho $m$ hàng. Chọn mode có ít lượt hơn. Số lượt mà `torch.func.jacfwd` và `torch.func.jacrev` cần:

| Hàm | `jacfwd` ($n$ JVP) | `jacrev` ($m$ VJP) |
|---|---|---|
| $\mathbb{R}^{2000} \to \mathbb{R}^{10}$ | 2 000 lượt | 10 lượt |
| $\mathbb{R}^{10} \to \mathbb{R}^{2000}$ | 10 lượt | 2 000 lượt |

Đo bằng đồng hồ (mạng hai lớp $\tanh$, lớp ẩn 256, float64, một luồng CPU), mode ít lượt hơn luôn nhanh hơn, cỡ hàng chục lần với ma trận "rộng" và cỡ 10 lần với ma trận "cao", dao động giữa các lần chạy. Tỉ lệ không đúng bằng $n/m = 200$ vì cả hai hàm đã gộp các lượt thành một lượt trên batch vector (`vmap`), nhưng hướng thì rõ. Với loss, $m = 1$: reverse mode cần một lượt, forward mode cần một lượt cho mỗi tham số.

Jacobian "cao" xuất hiện khi số đầu vào nhỏ: độ nhạy của cả một vector đầu ra theo một siêu tham số (nhiệt độ, một hệ số trộn), hay Jacobian của logits theo trạng thái ẩn ở một lớp giữa mạng. Ngay cả ở đó, thường người ta chỉ cần vài JVP theo vài hướng chứ không cần cả ma trận.

:::question jacobian-passes

## Số đối ngẫu: forward mode từ bên trong

Forward mode được cài đặt bằng **số đối ngẫu** (dual numbers): các số dạng $a + b\varepsilon$ với quy ước $\varepsilon^2 = 0$. Phần $a$ là giá trị, phần $b$ là tangent. Khai triển Taylor cho thấy vì sao nó hoạt động: với $\varepsilon^2 = 0$, mọi số hạng bậc hai trở lên biến mất, nên

$$f(a + b\varepsilon) = f(a) + f'(a)\, b\, \varepsilon$$

Các phép toán trên số đối ngẫu tự động áp dụng quy tắc đạo hàm: $(a + b\varepsilon) + (c + d\varepsilon) = (a + c) + (b + d)\varepsilon$, $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ (quy tắc tích), $e^{a + b\varepsilon} = e^a + e^a b\,\varepsilon$, $\tanh(a + b\varepsilon) = \tanh a + (1 - \tanh^2 a)\, b\,\varepsilon$.

Ví dụ tính tay $f(x) = x^2 e^x$ tại $x = 2$, đặt $x = 2 + \varepsilon$ (tangent 1 nghĩa là đạo hàm theo $x$). Thì $x^2 = 4 + 4\varepsilon$, $e^x = e^2 + e^2 \varepsilon$, và tích là $4e^2 + (4e^2 + 4e^2)\varepsilon = 4e^2 + 8e^2 \varepsilon$. Vậy $f(2) = 4e^2 \approx 29{,}556$ và $f'(2) = 8e^2 \approx 59{,}112$, khớp với $(2x + x^2)e^x$. PyTorch có đúng cơ chế này dưới tên forward-mode AD:

```python
import torch
import torch.autograd.forward_ad as fwAD

with fwAD.dual_level():
    x = fwAD.make_dual(torch.tensor(2.0), torch.tensor(1.0))  # value 2, tangent 1
    value, tangent = fwAD.unpack_dual(x * x * torch.exp(x))
print(value.item(), tangent.item())  # 29.556... 59.112...
```

Với tensor, tangent có cùng shape với giá trị, và mỗi phép toán đẩy tangent đi bằng đạo hàm cục bộ của nó: lớp $h' = \tanh(W h)$ cho $\dot h' = (1 - h'^2) \odot (W \dot h)$. Đó là toàn bộ hàm `jvp` trong bài tập.

**Bộ nhớ là ưu điểm lớn của forward mode.** Tangent đi cùng chiều với giá trị, nên khi một lớp tính xong, giá trị và tangent của lớp trước có thể bỏ ngay: bộ nhớ cỡ hai lần một lượt inference, không có tape, không có activation memory. Reverse mode thì phải giữ activation của mọi lớp cho tới khi lượt backward đi qua (bài 1).

Một số nghiên cứu thử huấn luyện chỉ bằng forward mode với các hướng ngẫu nhiên ("forward gradient", Baydin và cộng sự, 2022) chính vì điều này, nhưng ước lượng gradient theo một hướng ngẫu nhiên có phương sai tăng theo số tham số, nên với mô hình lớn backprop vẫn là cách thực tế duy nhất ở quy mô đó.

:::question dual-numbers

## Đạo hàm bậc hai: vi phân chính lượt backward

Lượt backward cũng là một chuỗi phép toán trên tensor (nhân, cộng, `tanh'`...). Nếu autograd **ghi** cả các phép toán đó vào đồ thị, gradient trở thành một hàm khả vi của đầu vào, và ta lại backward được qua nó. Trong PyTorch, đó là `create_graph=True`:

```python
x = torch.tensor(2.0, requires_grad=True)
(g,) = torch.autograd.grad(x**3, x, create_graph=True)  # g = 3x² = 12, and g has a grad_fn
(g2,) = torch.autograd.grad(g, x)                        # d(3x²)/dx = 6x = 12
```

Điều kiện là hàm backward của mọi phép toán phải tự nó được viết bằng các phép toán khả vi có ghi đồ thị. Các phép toán có sẵn của PyTorch thỏa điều này; một `torch.autograd.Function` tự viết với backward bằng NumPy hay đánh dấu `@once_differentiable` thì không. Khi Function đó là đường duy nhất, lần backward thứ hai báo lỗi.

Tệ hơn, khi còn đường khác cũng khả vi, phần đóng góp của nó bị **bỏ mất mà không báo gì**. Đo trên PyTorch 2.16 với $y = \text{NpExp}(x) + x^3$ tại $x = 1$ ($\text{NpExp}$ là $e^x$ với backward bằng NumPy): đạo hàm bậc hai ra 6 thay vì $e + 6 \approx 8{,}718$, và `@once_differentiable` cho cùng số 6. Bài 3 viết một Function như vậy.

Đạo hàm bậc hai có mặt trong vài kỹ thuật cụ thể: phạt chuẩn của gradient (gradient penalty) trong WGAN-GP, một biến thể của mạng sinh đối nghịch (GAN) (Gulrajani và cộng sự, 2017), meta-learning (học cách học) vi phân qua một bước gradient descent (MAML, Finn và cộng sự, 2017), hàm ảnh hưởng (influence function) đo ảnh hưởng của một mẫu huấn luyện lên dự đoán (Koh và Liang, 2017), và đo độ sắc của vùng loss qua trị riêng lớn nhất của Hessian (mục 2.2, bài 3).

Cả bốn chỉ cần tích của một ma trận đạo hàm bậc hai với một vector (**Hessian-vector product**, hay với WGAN-GP là khối hỗn hợp $\partial^2 D/\partial\theta\,\partial x$ nhân một vector), tính bằng double backward, không cần dựng ma trận.

## Hessian-vector product: hai cách

Với loss vô hướng $L(\theta)$ có gradient $g(\theta) = \nabla L$, Hessian $H$ chính là Jacobian của hàm $g$. Vậy $Hv$ là một JVP của $g$, và cũng là gradient của hàm vô hướng $g(\theta)^\top v$. Hai cách tương ứng (Pearlmutter, 1994):

- **Reverse-over-reverse**: backward với `create_graph=True` để có $g$, tính $g^\top v$, rồi backward lần nữa. Đây là cách ở mục 2.2, bài 2.
- **Forward-over-reverse**: chạy lượt backward với số đối ngẫu, tức đẩy một tangent qua cả lượt forward lẫn lượt backward. Mỗi đại lượng $q$ của lượt backward có thêm tangent $\dot q$. Trong `torch.func`: `jvp(grad(f), (θ,), (v,))`.

Bài tập làm cách thứ hai bằng tay cho mạng $\tanh$ với $L = \tfrac12\|f(x)\|^2$. Lượt backward có $g_a = (1 - h^2) \odot g$ và $g_\text{in} = W^\top g_a$ (gradient theo đầu vào của lớp); lấy đạo hàm theo hướng của cả hai vế (quy tắc tích cho $(1 - h^2) \odot g$, với $\tfrac{d}{dt}(1 - h^2) = -2h \odot \dot h$):

$$\dot g_a = (1 - h^2) \odot \dot g - 2\, h \odot \dot h \odot g, \qquad \dot g_\text{in} = W^\top \dot g_a$$

với $\dot h$ lấy từ JVP ở lượt forward và $\dot g$ khởi đầu bằng $\dot h_n$ (vì $\partial L/\partial h_n = h_n$). Số hạng $-2 h \odot \dot h \odot g$ chính là độ cong của $\tanh$. Bỏ nó đi ta được $J^\top J v$, xấp xỉ **Gauss-Newton**: nửa xác định dương, hay dùng trong tối ưu bậc hai, nhưng không phải Hessian thật; test của bài tập phân biệt hai thứ này.

Trên một MLP 18 944 tham số không bias (64 → 256 → 10, $\tanh$, cross-entropy, batch 128, float64), hai cách cho cùng $Hv$ (chênh $1{,}7 \times 10^{-16}$), sai số tương đối $1{,}2 \times 10^{-8}$ so với sai phân trung tâm của gradient. Về chi phí, reverse-over-reverse chạy thêm một lượt forward và một lượt backward qua đồ thị của gradient, nên một HVP tốn cỡ 2–3 lần một gradient (mục 2.2, bài 2 đo được 2,3 lần trên một MLP 530 000 tham số); trên mạng nhỏ này, forward-over-reverse của `torch.func` chậm hơn reverse-over-reverse trong mọi lần đo.

Về lý thuyết forward-over-reverse không đắt hơn (tài liệu của JAX khuyên dùng nó); trên CPU với mạng nhỏ như vậy, chi phí cố định của `torch.func` lấn át. Còn dựng Hessian đầy đủ cho chính mạng nhỏ này là $18\,944^2 \approx 3{,}6 \times 10^8$ phần tử, 2,9 GB ($10^9$ byte) ở float64, và cần 18 944 lượt HVP.

:::question hvp-methods

## Gradient checkpointing

Reverse mode giữ mọi activation tới khi backward dùng (bài 1). Trong phần này $n$ là số lớp (không còn là số đầu vào như ở phần Jacobian). Với $n$ lớp, bộ nhớ activation tỉ lệ với $n$. **Gradient checkpointing** (hay activation checkpointing) đổi bộ nhớ lấy tính toán: lượt forward chỉ giữ activation ở một số lớp gọi là **checkpoint**, bỏ phần còn lại; lượt backward, tới mỗi đoạn, tính lại các activation của đoạn đó từ checkpoint đầu đoạn rồi backward qua chúng như thường.

Chia $n$ lớp thành các đoạn $s$ lớp. Lúc đỉnh, bộ nhớ giữ $\lceil n/s \rceil$ checkpoint cộng $s$ activation của đoạn đang tính lại:

$$\text{đỉnh}(s) = \lceil n/s \rceil + s, \qquad \text{nhỏ nhất khi } s \approx \sqrt{n}: \ \text{đỉnh} \approx 2\sqrt n$$

Cái giá: mỗi lớp được tính forward hai lần. Một bước huấn luyện thường tốn khoảng 3 lượt forward (mục 2.2, bài 1: backward gấp đôi forward), nên thêm một lượt forward là khoảng $4/3$, tức chậm thêm khoảng 33 %, để bộ nhớ activation đi từ $O(n)$ xuống $O(\sqrt n)$. Chen và cộng sự (2016) phổ biến lựa chọn $\sqrt n$ này cho mạng nơ-ron; Griewank và Walther (2000, thuật toán `revolve`) cho lịch đặt checkpoint tối ưu với một số checkpoint cho trước; khi số checkpoint cỡ $\log n$, bộ nhớ là $O(\log n)$ với chi phí tính toán $O(n \log n)$.

Bảng sau chạy lời giải của bài tập trên 64 lớp $\tanh$ rộng 64, batch 512 hàng, float64 (một activation là 0,25 MiB), đỉnh cấp phát đo bằng `tracemalloc` (gồm cả 2 MiB gradient của trọng số và các mảng tạm):

| $s$ | activation giữ cùng lúc | lượt tính lớp | đỉnh cấp phát |
|---|---|---|---|
| không checkpoint | 65 | 64 | 21,2 MiB |
| 1 | 65 | 128 | 21,0 MiB |
| 2 | 34 | 128 | 13,7 MiB |
| 4 | 20 | 128 | 10,2 MiB |
| 8 | **16** | 128 | **9,2 MiB** |
| 16 | 20 | 128 | 10,2 MiB |
| 64 | 65 | 128 | 21,2 MiB |

Bảng đối xứng quanh $s = 8 = \sqrt{64}$ đúng như công thức: $s = 1$ giữ mọi lớp làm checkpoint (không tiết kiệm gì mà vẫn tính lại), $s = 64$ chỉ có một checkpoint nhưng phải tính lại cả mạng cùng lúc. Về thời gian, cột lượt tính lớp cho thấy $s = 8$ tính forward 128 lượt lớp thay vì 64; cộng lượt backward (khoảng gấp đôi forward, tức 128 lượt tương đương) được $256/192 = 4/3$, đúng con số ở trên. Đồng hồ trên máy chạy bài cho tỉ lệ cao hơn và dao động mạnh giữa các lần chạy, vì mỗi lớp nhỏ nên chi phí gọi NumPy chiếm phần lớn.

Trong PyTorch, `torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)` bọc một đoạn: đo trên MLP 8 lớp của bài 1 ($B = 512$), chia thành 4 đoạn 2 lớp, activation được giữ giảm từ 18 MiB xuống 10 MiB (bốn đầu vào đoạn cộng đầu ra cuối). Tài liệu của PyTorch khuyên truyền `use_reentrant` tường minh và cảnh báo một điều cần nhớ: lượt tính lại phải cho **đúng** kết quả như lượt forward. Dropout được xử lý bằng cách lưu và khôi phục trạng thái RNG (`preserve_rng_state=True`, mặc định); còn nếu đoạn được bọc đọc một biến toàn cục đã đổi giữa hai lượt, gradient sai mà không báo lỗi. Mục 5.3 dùng hàm này trong một vòng lặp huấn luyện thật.

Với transformer, không phải activation nào cũng đáng tính lại. Korthikanti và cộng sự (2022) chỉ ra rằng các tensor của attention (ma trận điểm số, softmax, dropout trên chúng) chiếm phần lớn activation memory nhưng rẻ để tính lại so với các phép nhân ma trận, nên chỉ tính lại phần đó (**selective recomputation**) giữ được phần lớn lợi ích bộ nhớ với chi phí tính toán thêm nhỏ hơn nhiều so với tính lại cả lớp.

FlashAttention (mục 2.6, bài 4) đẩy ý này vào trong kernel: ma trận điểm số không bao giờ được lưu, lượt backward tính lại nó từ $Q$, $K$, $V$ và thống kê log-sum-exp của từng hàng. Với kernel đó, phần còn lại đáng cân nhắc tính lại là các activation của MLP và chuẩn hóa.

PyTorch có API cho cách chọn này: `checkpoint(fn, *args, use_reentrant=False, context_fn=...)` với một `context_fn` dựng bằng `torch.utils.checkpoint.create_selective_checkpoint_contexts`, nhận danh sách các phép toán được giữ lại (ví dụ phép nhân ma trận); các phép còn lại được tính lại ở backward.

:::question checkpoint-peak

:::question checkpoint-tradeoffs

:::question mode-choice

## Bài tập

Bài tập cài đặt bằng NumPy, trên mạng $h_{i+1} = \tanh(h_i W_i^\top)$:

- `jvp` và `vjp`: một lượt mang tangent, và một lượt forward giữ activation rồi một lượt backward.
- `jacobian`: ghép $n$ JVP hay $m$ VJP thành Jacobian đầy đủ, chọn mode ít lượt hơn khi `mode="auto"`.
- `hvp`: Hessian-vector product của $\tfrac12\|f(x)\|^2$ theo forward-over-reverse, với công thức ở trên.
- `checkpointed_grad`: gradient theo $x$ và mọi trọng số, chỉ giữ checkpoint mỗi $s$ lớp, báo số activation giữ cùng lúc và số lượt tính lớp.

Test kiểm tra JVP, VJP, Jacobian và Hessian với sai phân trung tâm, đẳng thức $u^\top(Jv) = (J^\top u)^\top v$, số lượt của mỗi mode, gradient của mọi cỡ đoạn khớp bản không checkpoint, các con số đỉnh và lượt tính chính xác, và bộ nhớ đo bằng `tracemalloc` với $s = \sqrt n$ dưới một nửa bản không checkpoint.

:::exercise forward-reverse-checkpoint

## Tóm tắt

- Chọn mode theo hình dạng Jacobian: forward mode tốn một lượt cho mỗi đầu vào, reverse mode một lượt cho mỗi đầu ra. Loss chỉ có một đầu ra nên huấn luyện dùng reverse mode.
- Forward mode mang tangent đi cùng giá trị nên không cần tape; reverse mode phải giữ activation tới khi backward đi qua.
- Hessian-vector product tốn cỡ vài lần một gradient, không cần dựng Hessian. Một Function có backward không ghi đồ thị có thể làm đạo hàm bậc hai sai mà không báo lỗi.
- Gradient checkpointing với đoạn cỡ $\sqrt n$ lớp đưa activation từ $O(n)$ xuống $O(\sqrt n)$, đổi lấy khoảng một lượt forward. Lượt tính lại phải cho đúng kết quả cũ.
- Mục 5.3, bài 3 dùng nó khi huấn luyện bằng PyTorch.
