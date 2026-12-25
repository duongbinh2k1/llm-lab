# Gradient, Jacobian và backprop trên ma trận

Bài trước chạy backpropagation trên từng số. Một mạng thật làm việc trên tensor: một lớp tuyến tính nhận một ma trận activation và một ma trận trọng số, softmax nhận cả một hàng logits. Bài này nâng các ý tưởng của bài 1 lên nhiều chiều: **gradient** (đạo hàm của một số theo cả một vector), **Jacobian** (đạo hàm của một vector theo một vector), quy tắc chuỗi thành **tích các ma trận**, và nhận xét quan trọng nhất: backprop không bao giờ dựng Jacobian, nó chỉ nhân một vector với Jacobian. Sau đó ta suy ra bằng tay gradient của ba thành phần có mặt trong mọi LLM: lớp tuyến tính, softmax và cross-entropy, rồi nhìn sang đạo hàm bậc hai (Hessian), thứ quyết định gradient descent chạy nhanh hay chậm ở bài 3. Bài tập viết tay toàn bộ lượt backward của một MLP bằng NumPy.

## Đạo hàm riêng và gradient

Với một hàm nhiều biến $f(w_1, \dots, w_n)$, **đạo hàm riêng** $\partial f / \partial w_i$ là đạo hàm theo $w_i$ khi giữ mọi biến khác cố định. Gom chúng lại được **gradient**:

$$\nabla f(w) = \left( \frac{\partial f}{\partial w_1}, \dots, \frac{\partial f}{\partial w_n} \right)$$

Ví dụ: $f(w) = w_1^2 + 10\,w_2^2$. Thì $\partial f / \partial w_1 = 2 w_1$, $\partial f / \partial w_2 = 20\,w_2$, và tại $w = (1, 1)$: $\nabla f = (2, 20)$.

Xấp xỉ tuyến tính của bài 1 trở thành một tích vô hướng (mục 2.1):

$$f(w + \Delta) \approx f(w) + \nabla f(w) \cdot \Delta$$

Mỗi thành phần của gradient là hệ số khuếch đại của một hướng trục; một bước nhỏ $\Delta$ bất kỳ đổi $f$ một lượng bằng tổng có trọng số của các thành phần đó.

**Quy ước shape.** Với hàm mất mát $L$ (một số) theo một tham số $W$ (ma trận, tensor bất kỳ), gradient $\partial L / \partial W$ được xếp **cùng shape với $W$**: phần tử $(i, j)$ là $\partial L / \partial W_{ij}$. PyTorch giữ đúng quy ước này: `w.grad.shape == w.shape`. Nhờ vậy bước cập nhật `w -= lr * w.grad` có nghĩa, và shape trở thành công cụ kiểm tra mạnh khi suy ra gradient bằng tay (phần sau).

## Gradient là hướng dốc nhất

**Đạo hàm theo hướng** của $f$ theo một vector đơn vị $u$ là tốc độ thay đổi của $f$ khi đi theo $u$: $D_u f = \nabla f \cdot u$. Theo công thức hình học của tích vô hướng (mục 2.1), với $u$ đơn vị: $\nabla f \cdot u = \|\nabla f\| \cos\theta$, lớn nhất khi $u$ cùng hướng với $\nabla f$. Vậy:

- $\nabla f$ chỉ hướng **tăng nhanh nhất**, và độ lớn $\|\nabla f\|$ là tốc độ tăng theo hướng đó.
- $-\nabla f$ là hướng **giảm nhanh nhất**: hướng mà gradient descent đi.
- Theo mọi hướng vuông góc với $\nabla f$, $f$ không đổi (ở bậc một): gradient vuông góc với **đường mức** (tập các điểm có cùng giá trị $f$).

Với $f(w) = w_1^2 + 10\,w_2^2$ tại $(1, 1)$: các đường mức là những elip dẹt, dài theo trục $w_1$ gấp $\sqrt{10}$ lần theo trục $w_2$. Gradient $(2, 20)$ chỉ gần như thẳng theo trục $w_2$, **không** chỉ về điểm cực tiểu $(0, 0)$. "Dốc nhất tại chỗ" không phải là "đường ngắn nhất tới đáy": đây là gốc rễ của việc gradient descent chạy zíc zắc trên các thung lũng dẹt, chủ đề của bài 3.

:::question directional-derivative

## Jacobian

Khi đầu ra cũng là một vector, $f: \mathbb{R}^n \to \mathbb{R}^m$, các đạo hàm riêng xếp thành một ma trận $m \times n$, **Jacobian**:

$$J_{ij} = \frac{\partial f_i}{\partial x_j}$$

Hàng $i$ là gradient của đầu ra thứ $i$. Jacobian là xấp xỉ tuyến tính của $f$: $f(x + \Delta) \approx f(x) + J\,\Delta$. Vài ví dụ sẽ dùng suốt bài:

| Phép toán | Jacobian | Ghi chú |
|---|---|---|
| $y = Wx$, $W$ cỡ $m \times n$ | $W$ | hàm tuyến tính là xấp xỉ tuyến tính của chính nó |
| $y_i = \phi(x_i)$ từng phần tử ($\tanh$, ReLU...) | $\text{diag}(\phi'(x))$ | $n \times n$ nhưng chỉ có đường chéo |
| $y = \text{softmax}(z)$ | $\text{diag}(p) - p\,p^\top$ | mỗi đầu ra phụ thuộc mọi đầu vào |
| $y = \sum_i x_i$ | hàng toàn số 1, $1 \times n$ | |

Jacobian của softmax suy ra từ $p_i = e^{z_i} / \sum_k e^{z_k}$: $\partial p_i / \partial z_i = p_i(1 - p_i)$ (giống sigmoid), còn $\partial p_i / \partial z_j = -p_i p_j$ với $j \ne i$: tăng một logit làm mọi xác suất khác giảm, vì tổng luôn bằng 1.

:::question jacobian-shapes

## Quy tắc chuỗi là tích các Jacobian

Với hàm hợp $y = f(g(x))$, quy tắc chuỗi trở thành một tích ma trận:

$$J_{f \circ g}(x) = J_f(g(x)) \; J_g(x)$$

Một mạng là một chuỗi dài: $L = \ell(f_k(\dots f_2(f_1(x))))$, với loss $\ell$ cho ra một số. Gradient theo $x$ là

$$\nabla_x L^\top = \underbrace{\nabla \ell^\top}_{1 \times m_k} \; J_{f_k} \; \cdots \; J_{f_2} \; J_{f_1}$$

Tích này có thể tính theo hai thứ tự, và đây chính là bài toán thứ tự nhân ma trận của mục 2.1 ($(AB)x$ so với $A(Bx)$):

- **Từ trái sang phải**: bắt đầu bằng vector hàng $\nabla \ell^\top$, nhân lần lượt với từng Jacobian. Mỗi bước là **vector nhân ma trận**, và kết quả luôn chỉ là một vector. Đây là **reverse mode**, và mỗi bước được gọi là một **vector-Jacobian product** (VJP).
- **Từ phải sang trái**: bắt đầu bằng $J_{f_1}$ và nhân dồn các Jacobian với nhau, hay nhân với một vector hướng $v$ (một **Jacobian-vector product**, JVP), là **forward mode**: mỗi lượt cho đạo hàm theo một hướng của đầu vào.

Với một đầu ra vô hướng, VJP từ trái sang phải luôn rẻ nhất. Một lớp chỉ cần trả lời câu hỏi: "cho gradient theo đầu ra của tôi, $\bar y = \partial L / \partial y$, gradient theo đầu vào $\bar x = J^\top \bar y$ là gì?" Đó là đúng hợp đồng của hàm `backward` trong PyTorch, và của các hàm `*_backward` trong bài tập: nhận một tensor cùng shape với đầu ra, trả về các tensor cùng shape với đầu vào.

**Không bao giờ dựng Jacobian.** Jacobian của softmax trên một hàng 8192 logits là ma trận $8192 \times 8192$: 268 MB ở float32. Đo trong container Lab: dựng nó rồi nhân với vector mất từ 46 ms tới hơn 1 giây tùy lần đo (phần lớn là cấp phát và ghi 268 MB); tính VJP trực tiếp,

$$\bar z = J^\top \bar p = p \odot \left(\bar p - (p \cdot \bar p)\right)$$

mất 5 µs và cho cùng kết quả (chênh $6{,}5 \times 10^{-9}$). Với từ vựng 128 256 token của Llama 3, Jacobian của một hàng ở float32 là 66 GB. Tương tự, VJP của một hàm từng phần tử là phép nhân từng phần tử $\bar x = \phi'(x) \odot \bar y$, không phải nhân với một ma trận đường chéo.

:::question vjp-order

## Gradient của lớp tuyến tính

Lớp tuyến tính $Y = X W^\top + b$, với $X$ cỡ $(B, d_\text{in})$, $W$ cỡ $(d_\text{out}, d_\text{in})$ theo quy ước của `nn.Linear` (mục 2.1, bài 2), $b$ cỡ $(d_\text{out},)$. Cho $\bar Y = \partial L / \partial Y$ cỡ $(B, d_\text{out})$, ta cần $\bar X$, $\bar W$, $\bar b$.

Viết theo chỉ số: $Y_{ij} = \sum_k X_{ik} W_{jk} + b_j$. Phần tử $X_{ik}$ ảnh hưởng tới mọi $Y_{ij}$ của hàng $i$, với hệ số $W_{jk}$; theo quy tắc cộng các đường đi:

$$\bar X_{ik} = \sum_j \bar Y_{ij} W_{jk} \quad\Longrightarrow\quad \bar X = \bar Y\, W$$

Tương tự $W_{jk}$ ảnh hưởng tới $Y_{ij}$ của **mọi** hàng $i$, với hệ số $X_{ik}$, nên $\bar W_{jk} = \sum_i \bar Y_{ij} X_{ik}$, tức $\bar W = \bar Y^\top X$. Và $b_j$ được cộng vào mọi hàng, nên $\bar b_j = \sum_i \bar Y_{ij}$.

$$\bar X = \bar Y\, W, \qquad \bar W = \bar Y^\top X, \qquad \bar b = \textstyle\sum_\text{hàng} \bar Y$$

**Mẹo kiểm tra bằng shape.** Không cần nhớ công thức: chỉ có đúng một cách ghép các ma trận cho ra shape cần thiết. $\bar W$ phải cỡ $(d_\text{out}, d_\text{in})$, và từ $\bar Y$ $(B, d_\text{out})$ với $X$ $(B, d_\text{in})$, chỉ $\bar Y^\top X$ cho shape đó, gộp qua chiều batch. Viết $X^\top \bar Y$ ra $(d_\text{in}, d_\text{out})$: sai shape, nghĩa là sai công thức.

Hai hệ quả:

- Backward của một lớp tuyến tính là **hai** phép nhân ma trận cùng cỡ với forward: đây là lý do một bước huấn luyện tốn khoảng 3 lần forward (bài 1). Khi không cần $\bar X$ (lớp đầu tiên, đầu vào là dữ liệu), framework bỏ phép nhân cho $\bar X$; khi $W$ bị đóng băng (như $W$ gốc trong LoRA), nó bỏ phép nhân cho $\bar W$, nhưng vẫn phải tính $\bar X$ để truyền gradient về các adapter và các lớp trước.
- $\bar W$ là **tổng qua batch** của các tích ngoài $\bar y_i\, x_i^\top$, mỗi tích có hạng 1 (mục 2.1, bài 4). Hạng của nó không vượt quá số token trong batch. Với LLM, số token đó lớn hơn $d$ rất nhiều nên giới hạn này không ràng buộc gì; GaLore dựa trên một quan sát thực nghiệm khác: phổ của gradient tập trung vào một số ít hướng.

:::question matmul-backward

## Broadcast ở forward, cộng ở backward

Bias $b$ cỡ $(d_\text{out},)$ được **broadcast** (mục 2.1, bài 3) lên mọi hàng của $Y$, và gradient của nó là **tổng** qua các hàng. Đây là một quy tắc chung, nhìn từ góc đồ thị tính toán: broadcast nghĩa là một giá trị được **dùng ở nhiều chỗ**, nên gradient của nó cộng dồn từ mọi chỗ (bài 1).

- Forward **broadcast** theo một chiều thì backward **cộng** theo chiều đó (`sum(axis=...)`, và `keepdims` nếu chiều đó có kích thước 1).
- Forward **cộng** (hay lấy trung bình) theo một chiều thì backward **broadcast** gradient ra lại chiều đó (với trung bình thì chia cho số phần tử).

Trong một transformer, $X$ có shape $(\text{batch}, \text{seq}, d)$, và cùng một $W$ được dùng cho mọi token của mọi chuỗi. Gradient của $W$ là tổng qua cả batch lẫn seq: gộp hai chiều đầu lại (`reshape(-1, d)`) rồi dùng đúng công thức ở trên. Quên một chiều trong số đó là một lỗi im lặng: shape có thể vẫn khớp nhờ broadcasting, nhưng gradient chỉ là của một phần dữ liệu.

## Gradient của softmax cross-entropy

Với logits $z \in \mathbb{R}^V$ của một token, nhãn đúng $y$, xác suất $p = \text{softmax}(z)$, loss là $\ell = -\log p_y = -z_y + \log \sum_k e^{z_k}$. Đạo hàm theo $z_j$: số hạng đầu cho $-1$ nếu $j = y$, số hạng sau cho $e^{z_j} / \sum_k e^{z_k} = p_j$. Vậy

$$\frac{\partial \ell}{\partial z} = p - \text{onehot}(y)$$

Kết quả gọn đến bất ngờ, và có ý nghĩa trực quan: gradient đẩy logit của nhãn đúng **lên** một lượng $1 - p_y$ (càng tự tin đúng thì đẩy càng ít), và đẩy mọi logit khác **xuống** một lượng bằng chính xác suất mô hình đang gán cho chúng. Các thành phần luôn nằm trong $[-1, 1]$ và tổng bằng 0. Với loss là **trung bình** qua $B$ token, gradient của mỗi token chia cho $B$ (quy tắc "trung bình ở forward" ở trên).

Đây là lý do `F.cross_entropy` nhận logits chứ không nhận xác suất: gộp softmax với log và với backward cho một công thức vừa ổn định (trừ max, mục 2.6) vừa rẻ, thay vì đi qua VJP của softmax rồi chia cho $p_y$, có thể rất nhỏ. Với từ vựng lớn, chính ma trận logits $(B \cdot \text{seq}, V)$ và gradient của nó mới là thứ tốn bộ nhớ: $8 \times 2048$ token với $V = 128\,000$ là 8,4 GB ở float32, nên các thư viện huấn luyện tính loss và gradient theo từng khối token mà không bao giờ dựng cả ma trận, thường bằng một kernel gộp (mục 16.1).

:::question softmax-ce

## Hessian: đạo hàm bậc hai

Gradient cho độ dốc; **Hessian** cho độ cong. Với $f: \mathbb{R}^n \to \mathbb{R}$, Hessian là ma trận $n \times n$ các đạo hàm bậc hai $H_{ij} = \partial^2 f / \partial w_i \partial w_j$, đối xứng với các hàm trơn. Nó cho xấp xỉ bậc hai:

$$f(w + \Delta) \approx f(w) + \nabla f^\top \Delta + \tfrac{1}{2}\, \Delta^\top H\, \Delta$$

Với $f(w) = w_1^2 + 10\,w_2^2$: $H = \text{diag}(2, 20)$. Các trị riêng của $H$ (mục 2.1, bài 4) là độ cong theo các hướng vector riêng: ở đây cong gấp 10 lần theo $w_2$ so với $w_1$. Tỉ lệ giữa trị riêng lớn nhất và nhỏ nhất là **số điều kiện** $\kappa$ của bài toán, và bài 3 cho thấy nó quyết định gradient descent cần bao nhiêu bước.

Tại một **điểm tới hạn** ($\nabla f = 0$), Hessian phân loại:

- Mọi trị riêng dương: **cực tiểu địa phương** (hình cái bát ngửa).
- Mọi trị riêng âm: cực đại.
- Có cả dương lẫn âm: **điểm yên ngựa** (saddle), đi xuống được theo những hướng có độ cong âm.
- Có trị riêng bằng 0: bậc hai không đủ để kết luận.

Một lập luận theo ma trận ngẫu nhiên (Dauphin và cộng sự, 2014) gợi ý rằng trong không gian hàng triệu chiều, các điểm tới hạn có loss cao gần như luôn có ít nhất một hướng cong âm: chúng là yên ngựa, không phải cực tiểu cục bộ xấu. Đây là một trực giác có cơ sở thực nghiệm, không phải một định lý cho mọi mạng. Nhiễu của SGD (bài 3) giúp thoát khỏi chúng.

**Không ai dựng Hessian của một mạng.** Một mạng 530 000 tham số (một MLP 3 lớp nhỏ) có Hessian $530\,000^2$ phần tử, 1,1 TB ở float32; với 8 tỉ tham số thì vô nghĩa. Nhưng **Hessian-vector product** $Hv$ tính được với chi phí cỡ vài lần một gradient, mà không dựng $H$: $Hv$ là gradient của hàm vô hướng $\nabla f \cdot v$, nên chạy backward một lần để có $\nabla f$ (giữ đồ thị), rồi backward lần nữa qua tích vô hướng đó ("double backward"). Trong PyTorch:

```python
g = torch.autograd.grad(loss, params, create_graph=True)       # keep the graph of the gradient itself
hv = torch.autograd.grad(sum((gi * vi).sum() for gi, vi in zip(g, v)), params)
```

Đo trên MLP 530 000 tham số ở trên: một gradient 3,1 ms, một Hessian-vector product 7,2 ms, tức 2,3 lần. Với $Hv$, ta ước lượng được trị riêng có trị tuyệt đối lớn nhất của Hessian bằng phép lặp lũy thừa (gần một cực tiểu, nơi $H$ nửa xác định dương, đó chính là trị riêng lớn nhất) (độ "sắc" của vùng loss, liên quan tới learning rate tối đa ở bài 3), hay chạy các phương pháp bậc hai không cần lưu $H$.

:::question hessian-size

## Bài tập

Bài tập viết tay lượt backward của một MLP hai lớp bằng NumPy: `linear_backward` (với số chiều đứng trước bất kỳ, nên phải cộng qua chúng), `relu_backward`, `softmax_backward` (VJP mà không dựng Jacobian, test đo bộ nhớ đỉnh), `cross_entropy` (loss và gradient theo logits, ổn định với logits cỡ 1000), rồi ghép chúng thành `mlp_loss_and_grads`. Mọi gradient được so với sai phân trung tâm trong float64 (bài 1), và một vòng gradient descent 200 bước phải giảm loss ít nhất một nửa. Đây đúng là việc PyTorch làm ở mỗi lời gọi `backward()`, chỉ khác là mỗi hàm backward ở đó là một kernel GPU.

:::exercise manual-backprop

## Tóm tắt

- Gradient có cùng shape với tham số và chỉ hướng tăng nhanh nhất tại chỗ; ngược hướng đó thường không chỉ thẳng về cực tiểu.
- Mỗi lớp chỉ cần cài vector-Jacobian product, không dựng Jacobian: với softmax trên 8192 logits, ma trận đó đã chiếm 268 MB.
- Kiểm tra công thức gradient bằng shape. Forward broadcast theo chiều nào thì backward cộng theo chiều đó; quên một chiều có thể là lỗi im lặng.
- Gradient của cross-entropy theo logits là $p - \text{onehot}(y)$, nên hàm loss nhận logits để vừa ổn định vừa rẻ.
- Hessian đo độ cong. Dựng nó cho cả mạng là không thể, nhưng $Hv$ chỉ tốn cỡ vài lần một gradient. Bài 3 cho thấy các trị riêng của nó giới hạn learning rate và quyết định số bước.
