# Đạo hàm, quy tắc chuỗi và backpropagation

Huấn luyện một mạng nơ-ron là lặp đi lặp lại một việc: tính hàm mất mát (loss) trên một batch, hỏi "nếu nhích mỗi tham số một chút thì loss thay đổi bao nhiêu", rồi nhích các tham số theo hướng làm loss giảm. Câu hỏi giữa chính là **đạo hàm**, và với 8 tỉ tham số, câu trả lời phải là 8 tỉ con số, tính trong thời gian cỡ một lượt chạy mô hình. Thuật toán làm được điều đó là **backpropagation**, tức **reverse-mode automatic differentiation**: không gì khác ngoài quy tắc chuỗi, áp dụng có hệ thống trên đồ thị tính toán theo đúng thứ tự. Bài này đi từ định nghĩa đạo hàm tới backpropagation, giải thích vì sao nó rẻ, các bẫy của hàm kích hoạt, và cách kiểm tra một gradient bằng số. Bài tập là một engine autograd nhỏ, cùng cơ chế với `torch.autograd`.

## Đạo hàm là hệ số khuếch đại cục bộ

Đạo hàm của $f$ tại $x$ là

$$f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

Cách nhìn hữu ích nhất cho kỹ sư: $f'(x)$ là **hệ số khuếch đại** của một thay đổi nhỏ. Nhích đầu vào một lượng $\Delta x$ thì đầu ra đổi khoảng $f'(x)\,\Delta x$:

$$f(x + \Delta x) \approx f(x) + f'(x)\,\Delta x$$

Đây là **xấp xỉ tuyến tính** (bậc một) của $f$ quanh $x$: gần $x$, mọi hàm trơn trông như một đường thẳng có độ dốc $f'(x)$. Với $f(x) = x^2$ tại $x = 3$: $f'(3) = 6$, nên $f(3{,}01) \approx 9 + 6 \cdot 0{,}01 = 9{,}06$; giá trị đúng là $9{,}0601$. Phần chênh $0{,}0001$ là số hạng bậc hai, nhỏ đi bốn lần mỗi khi $\Delta x$ nhỏ đi hai lần.

Dấu của đạo hàm cho biết hướng: $f'(x) > 0$ thì tăng $x$ làm $f$ tăng, nên muốn giảm $f$ thì phải giảm $x$. Đó là toàn bộ ý tưởng của gradient descent (bài 3): đi ngược dấu đạo hàm.

## Các quy tắc tính

Không ai tính đạo hàm bằng giới hạn. Mọi biểu thức trong một mạng nơ-ron được dựng từ một số ít phép toán cơ bản, mỗi phép có một **đạo hàm cục bộ** đã biết:

| Hàm | Đạo hàm | Ghi chú |
|---|---|---|
| $c$ (hằng số) | $0$ | |
| $x^n$ | $n x^{n-1}$ | đúng cả với $n$ âm hay không nguyên |
| $e^x$ | $e^x$ | dùng lại giá trị đã tính |
| $\ln x$ | $1/x$ | |
| $\tanh x$ | $1 - \tanh^2 x$ | dùng lại giá trị đã tính |
| $\sigma(x) = 1/(1 + e^{-x})$ | $\sigma(x)\,(1 - \sigma(x))$ | dùng lại giá trị đã tính |
| $\text{ReLU}(x) = \max(x, 0)$ | $1$ nếu $x > 0$, $0$ nếu $x < 0$ | |

Và các quy tắc ghép:

- **Tổng**: $(f + g)' = f' + g'$.
- **Tích**: $(f g)' = f' g + f g'$. Với $a \cdot b$: đạo hàm theo $a$ là $b$, theo $b$ là $a$.
- **Thương**: viết $f / g = f \cdot g^{-1}$ rồi dùng quy tắc tích và lũy thừa, không cần nhớ công thức riêng.

Để ý ba dòng "dùng lại giá trị đã tính": đạo hàm của $e^x$, $\tanh$ và sigmoid viết được qua chính **đầu ra** của hàm. Backpropagation tận dụng điều đó: lượt forward đã lưu đầu ra, lượt backward chỉ cần một phép nhân, không phải tính lại hàm mũ.

:::question local-derivatives

## Quy tắc chuỗi

Phần lớn các hàm là **hàm hợp**: đầu ra của bước này là đầu vào của bước sau. Với $y = f(u)$ và $u = g(x)$:

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

Theo cách nhìn "hệ số khuếch đại", điều này hiển nhiên: nhích $x$ một lượng $\Delta x$ thì $u$ đổi $g'(x)\,\Delta x$, và thay đổi đó đi qua $f$ được khuếch đại thêm $f'(u)$ lần. Qua một chuỗi $n$ bước, các hệ số khuếch đại **nhân với nhau**.

Ví dụ: $y = (3x + 1)^2$. Đặt $u = 3x + 1$, $y = u^2$. Thì $dy/du = 2u$, $du/dx = 3$, nên $dy/dx = 6(3x + 1)$. Tại $x = 1$: $u = 4$, $dy/dx = 24$.

:::question chain-rule-by-hand

Khi một biến ảnh hưởng tới đầu ra qua **nhiều đường**, các đóng góp **cộng lại**. Với $y = f(u, v)$, $u = g(x)$, $v = h(x)$:

$$\frac{dy}{dx} = \frac{\partial y}{\partial u}\frac{du}{dx} + \frac{\partial y}{\partial v}\frac{dv}{dx}$$

Ký hiệu $\partial$ là **đạo hàm riêng**: đạo hàm theo một biến khi giữ các biến khác cố định (bài 2 nói kỹ). Ví dụ đơn giản nhất: $y = x \cdot x$. Hai "đầu vào" của phép nhân đều là $x$; mỗi đường đóng góp $x$, tổng là $2x$, đúng là đạo hàm của $x^2$. Trong một mạng, một tham số dùng chung (trọng số embedding dùng lại ở lớp đầu ra, hay một trọng số áp lên mọi token của chuỗi) nhận tổng đạo hàm từ mọi chỗ nó được dùng.

## Đồ thị tính toán

Để máy áp dụng quy tắc chuỗi, ta viết phép tính thành một **đồ thị tính toán**: mỗi nút là một giá trị trung gian, mỗi cạnh nối đầu vào với phép toán dùng nó. Đồ thị không có chu trình (DAG, mục 1.2). Ví dụ một nơ-ron: $y = \tanh(w_1 x_1 + w_2 x_2 + b)$ với $x_1 = 2$, $x_2 = 0$, $w_1 = -3$, $w_2 = 1$, $b = 6{,}88$:

| Nút | Phép toán | Giá trị (forward) |
|---|---|---|
| $p_1$ | $w_1 \cdot x_1$ | $-6$ |
| $p_2$ | $w_2 \cdot x_2$ | $0$ |
| $s$ | $p_1 + p_2$ | $-6$ |
| $z$ | $s + b$ | $0{,}88$ |
| $y$ | $\tanh(z)$ | $0{,}7064$ |

**Lượt forward** tính các giá trị từ đầu vào tới đầu ra, và lưu lại những gì lượt backward sẽ cần. **Lượt backward** đi ngược lại, với mỗi nút $v$ tính $\bar v = \partial y / \partial v$, đạo hàm của đầu ra theo nút đó, thường gọi là **gradient** hay "adjoint" của $v$:

1. Bắt đầu với $\bar y = 1$ (đạo hàm của $y$ theo chính nó).
2. $\bar z = \bar y \cdot (1 - y^2) = 1 - 0{,}7064^2 = 0{,}5010$.
3. Phép cộng chuyển nguyên gradient cho cả hai đầu vào: $\bar s = \bar b = 0{,}5010$, rồi $\bar p_1 = \bar p_2 = 0{,}5010$.
4. Phép nhân đổi chéo: $\bar w_1 = \bar p_1 \cdot x_1 = 1{,}0019$, $\bar x_1 = \bar p_1 \cdot w_1 = -1{,}503$, $\bar w_2 = \bar p_2 \cdot x_2 = 0$, $\bar x_2 = \bar p_2 \cdot w_2 = 0{,}5010$.

Mỗi nút chỉ cần biết **đạo hàm cục bộ** của phép toán của nó, và gradient đã tính xong ở đầu ra của nó. Quy tắc tại mỗi nút luôn là: gradient của đầu vào **cộng thêm** đạo hàm cục bộ nhân gradient của đầu ra. Không nút nào cần biết phần còn lại của mạng trông thế nào. Đó là lý do một framework như PyTorch chỉ cần mỗi phép toán (`matmul`, `softmax`, `layer_norm`...) khai báo hàm backward của riêng nó.

Vài quy luật nhìn thấy ngay trên ví dụ, và đúng trong mọi mạng:

- **Phép cộng phân phối** gradient: mỗi đầu vào nhận nguyên gradient. Đó là lý do kết nối tắt (residual) $x + f(x)$ giúp huấn luyện mạng sâu: gradient đi qua nhánh $x$ không bị nhân với gì cả.
- **Phép nhân hoán đổi**: gradient của $a$ tỉ lệ với $b$ và ngược lại. $x_2 = 0$ nên $\bar w_2 = 0$: trọng số nhân với một đầu vào bằng 0 không học được gì từ mẫu đó.
- **Hàm kích hoạt điều tiết**: $\bar z = (1 - y^2)\,\bar y$. Nếu $y$ gần $\pm 1$, gần như không gradient nào đi qua (phần sau).

## Thứ tự duyệt: vì sao cần thứ tự tô pô

Một nút chỉ được đẩy gradient về các đầu vào của nó khi gradient của chính nó đã **đầy đủ**, tức mọi nút dùng nó đã xử lý xong. Thứ tự đúng là thứ tự tô pô của đồ thị (mục 1.2), duyệt ngược: đầu ra trước, đầu vào sau.

Nếu bỏ qua điều này và đi đệ quy "theo từng đường" từ đầu ra về đầu vào, kết quả vẫn đúng về toán (vì gradient cộng dồn), nhưng chi phí tỉ lệ với **số đường đi**, có thể tăng theo hàm mũ. Đồ thị $y = x$ nhân đôi 40 lần ($y \leftarrow y + y$) chỉ có 41 nút nhưng $2^{40}$ đường đi từ $y$ về $x$; duyệt theo thứ tự tô pô thì mỗi nút xử lý đúng một lần, 41 bước. Mạng thật luôn có những "kim cương" như vậy: mỗi kết nối residual tạo hai đường, và một transformer 32 lớp có hai residual mỗi lớp.

Còn một chi tiết thực tế: đồ thị của một mạng thật có hàng chục nghìn tới hàng triệu nút xếp nối tiếp. Duyệt đệ quy trong Python sẽ vướng giới hạn đệ quy mặc định 1000 tầng, nên phải dùng một ngăn xếp tường minh (bài tập yêu cầu đúng điều này).

## Vì sao reverse mode rẻ

Có hai cách áp dụng quy tắc chuỗi cho một chuỗi phép tính:

- **Forward mode**: đi cùng chiều với phép tính, mang theo đạo hàm của mỗi giá trị trung gian theo **một** đầu vào. Một lượt cho đạo hàm của mọi đầu ra theo một đầu vào.
- **Reverse mode** (backpropagation): chạy forward, rồi đi ngược, mang theo đạo hàm của **một** đầu ra theo mỗi giá trị trung gian. Một lượt cho đạo hàm của một đầu ra theo mọi đầu vào.

Huấn luyện có **một** đầu ra (loss là một số) và **hàng tỉ** đầu vào (tham số). Reverse mode cho cả 8 tỉ đạo hàm trong một lượt backward; forward mode cần 8 tỉ lượt. Bài 2 đặt việc này vào ngôn ngữ ma trận Jacobian; ở đây chỉ cần con số.

Một lượt backward tốn bao nhiêu? Mỗi phép toán ở lượt forward sinh ra một vài phép toán ở lượt backward, cùng cỡ chi phí. Với một lớp tuyến tính $Y = XW^\top$, lượt backward cần **hai** phép nhân ma trận cùng cỡ: một cho gradient theo $X$ (để truyền tiếp về lớp trước), một cho gradient theo $W$. Nên backward tốn khoảng gấp đôi forward, và một bước huấn luyện tốn khoảng **3 lần** forward: đó là nguồn gốc của quy tắc "6 × tham số × token" FLOP cho huấn luyện, so với "2 × tham số" mỗi token cho forward (mục 2.1, bài 2). Đo trong container Lab với 8 lớp `Linear(1024, 1024)` trên batch 512: forward 25 ms, forward cộng backward 78 ms, tỉ lệ 3,1.

So với cách "ngây thơ" ước lượng gradient bằng cách nhích từng tham số rồi chạy lại mô hình (phần cuối bài): cần $2N$ lượt forward cho $N$ tham số. Với một MLP nhỏ 176 tham số viết bằng Python thuần, một lượt forward mất 13 µs và ước lượng cả gradient mất 4,6 ms (352 lượt forward). Với 8 tỉ tham số, đó là 16 tỉ lượt forward cho **một** bước huấn luyện.

Cái giá của reverse mode là **bộ nhớ**: lượt backward cần các giá trị trung gian của lượt forward (đầu vào $X$ để tính gradient theo $W$, đầu ra của $\tanh$ để tính đạo hàm của nó...), nên chúng phải được giữ lại tới khi backward đi qua. Đó là **activation memory**, thường là phần lớn bộ nhớ khi huấn luyện với chuỗi dài, và là lý do có kỹ thuật **activation checkpointing**: bỏ bớt các giá trị trung gian rồi tính lại chúng trong lượt backward, tốn thêm tối đa một lượt forward, tức khoảng 1/3 chi phí một bước, để đổi lấy bộ nhớ (mục 5.1, bài 2; mục 5.3 dùng nó trong PyTorch).

:::question reverse-mode

## Backpropagation trong PyTorch

Mọi thứ ở trên là đúng cách `torch.autograd` làm việc:

```python
import torch

w1 = torch.tensor(-3.0, requires_grad=True)
w2 = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(6.88, requires_grad=True)
x1, x2 = torch.tensor(2.0), torch.tensor(0.0)

y = torch.tanh(w1 * x1 + w2 * x2 + b)  # forward: build the graph, save what backward needs
y.backward()                            # reverse pass in topological order
print(w1.grad, w2.grad, b.grad)         # tensor(1.0019) tensor(0.) tensor(0.5010)
```

Mỗi tensor sinh ra từ một phép toán có `grad_fn` trỏ tới nút đã tạo ra nó, chính là `_parents` và `_backward` trong bài tập. Ba hành vi của PyTorch đến thẳng từ cơ chế này:

- **Gradient cộng dồn** vào `.grad` qua nhiều lần gọi `backward()`. Vì vậy vòng lặp huấn luyện luôn gọi `optimizer.zero_grad()` trước mỗi bước; quên nó thì gradient của các batch trước dồn vào. Ngược lại, chính hành vi này cho phép **gradient accumulation**: chạy backward trên nhiều micro-batch rồi mới cập nhật một lần, để mô phỏng một batch lớn không vừa bộ nhớ.
- **Đồ thị bị giải phóng** sau `backward()` để trả lại bộ nhớ của các activation; gọi `backward()` lần hai trên cùng đồ thị báo lỗi trừ khi truyền `retain_graph=True`.
- Trong `torch.no_grad()` (hay `torch.inference_mode()`), không đồ thị nào được dựng và không activation nào được giữ: dùng cho inference và cho bước cập nhật tham số.

:::question backprop-order

## Đạo hàm của các hàm kích hoạt và bão hòa

Đạo hàm của sigmoid là $\sigma(x)(1 - \sigma(x))$, lớn nhất bằng $0{,}25$ tại $x = 0$, và tại $x = 10$ chỉ còn $4{,}5 \times 10^{-5}$. Khi đầu vào lớn về trị tuyệt đối, sigmoid **bão hòa**: đầu ra gần 0 hay 1 và gần như không đổi, nên đạo hàm gần 0 và gradient đi qua nó tắt. Tanh cũng vậy, với đạo hàm lớn nhất bằng 1.

Qua một chuỗi nhiều lớp, các hệ số khuếch đại nhân với nhau (quy tắc chuỗi). Mười lớp sigmoid, mỗi lớp nhiều nhất $0{,}25$, cho tối đa $0{,}25^{10} \approx 9{,}5 \times 10^{-7}$: các lớp đầu gần như không nhận được gradient. Đó là **vanishing gradient**, lý do các mạng sâu trước 2010 khó huấn luyện. Ngược lại, khi các hệ số lớn hơn 1 ta có **exploding gradient**. Lời giải hiện đại là tổ hợp của: ReLU và các biến thể (đạo hàm bằng 1 trên nửa trục dương), kết nối residual (gradient đi thẳng qua phép cộng), chuẩn hóa (LayerNorm, RMSNorm giữ activation ở thang đo hợp lý), khởi tạo cẩn thận, và gradient clipping (bài 3).

ReLU có vấn đề riêng: đạo hàm bằng 0 trên cả nửa trục âm. Một nơ-ron mà đầu vào luôn âm (vì bias bị đẩy quá âm sau một bước cập nhật lớn) có gradient bằng 0 cho mọi trọng số của nó, nên tự nó không hồi lại được, trừ khi các lớp phía trước tình cờ đổi đầu vào của nó về phía dương: **ReLU chết**. Tại $x = 0$ ReLU không khả vi; các framework quy ước đạo hàm ở đó bằng 0, và vì xác suất rơi đúng vào 0 gần như bằng 0 nên điều này không quan trọng. Các LLM hiện đại dùng GELU hay SiLU/Swish (trong khối SwiGLU), các hàm trơn có đạo hàm khác 0 một chút ở phía âm.

:::question saturation

**Viết lại công thức để đạo hàm ổn định.** Bão hòa còn gây lỗi số học. Tính $\log \sigma(x)$ theo đúng định nghĩa với $x = -800$: $e^{800}$ tràn thành `inf`, $\sigma$ ra 0, và $\log 0 = -\infty$, kéo theo gradient `nan`. Viết lại $\log \sigma(x) = -\log(1 + e^{-x}) = -\text{softplus}(-x)$, rồi tính softplus bằng `np.logaddexp(0, -x)`, ta được $-800$, đúng. Cùng ý tưởng với softmax ổn định (mục 2.6): các framework cung cấp `F.logsigmoid`, `F.log_softmax`, `F.cross_entropy` (nhận logits, không nhận xác suất) và `F.binary_cross_entropy_with_logits` chính vì lý do này, và cả hàm backward của chúng cũng được viết theo dạng ổn định. Đạo hàm của cross-entropy theo logits gộp lại rất gọn: $\text{softmax}(z) - \text{onehot}(y)$; bài 2 tính nó.

## Kiểm tra gradient bằng sai phân hữu hạn

Khi tự viết hàm backward cho một phép toán (một kernel CUDA, một hàm `torch.autograd.Function`), làm sao biết nó đúng? So với **sai phân hữu hạn**, tức tính gần đúng đạo hàm từ định nghĩa với một $h$ nhỏ:

- **Sai phân tiến**: $\dfrac{f(x + h) - f(x)}{h}$, sai số **cắt cụt** (truncation) cỡ $\tfrac{h}{2}|f''|$, tỉ lệ với $h$.
- **Sai phân trung tâm**: $\dfrac{f(x + h) - f(x - h)}{2h}$, sai số cắt cụt cỡ $\tfrac{h^2}{6}|f'''|$: các số hạng bậc chẵn trong khai triển Taylor triệt tiêu nhau.

Nhưng $h$ không thể nhỏ tùy ý: tử số là hiệu của hai số gần bằng nhau, nên mất chữ số (mục 2.6). Sai số **làm tròn** cỡ $\varepsilon |f| / h$, với $\varepsilon \approx 2{,}2 \times 10^{-16}$ cho float64, **tăng** khi $h$ giảm. Đo đạo hàm của $e^x$ tại $x = 1$:

| $h$ | Sai số tiến (float64) | Sai số trung tâm (float64) | Sai số trung tâm (float32) |
|---|---|---|---|
| $10^{-1}$ | $1{,}4 \times 10^{-1}$ | $4{,}5 \times 10^{-3}$ | $4{,}5 \times 10^{-3}$ |
| $10^{-2}$ | $1{,}4 \times 10^{-2}$ | $4{,}5 \times 10^{-5}$ | $3{,}6 \times 10^{-5}$ |
| $10^{-3}$ | $1{,}4 \times 10^{-3}$ | $4{,}5 \times 10^{-7}$ | $4{,}7 \times 10^{-5}$ |
| $10^{-4}$ | $1{,}4 \times 10^{-4}$ | $4{,}5 \times 10^{-9}$ | $8{,}8 \times 10^{-4}$ |
| $10^{-5}$ | $1{,}4 \times 10^{-5}$ | $5{,}9 \times 10^{-11}$ | $1{,}2 \times 10^{-2}$ |
| $10^{-8}$ | $6{,}6 \times 10^{-9}$ | $6{,}6 \times 10^{-9}$ | |
| $10^{-12}$ | $4{,}3 \times 10^{-4}$ | $2{,}1 \times 10^{-4}$ | |

Hai xu hướng đối nghịch cho một $h$ tối ưu: với sai phân tiến, cân bằng $h$ với $\varepsilon/h$ cho $h \approx \sqrt{\varepsilon} \approx 10^{-8}$ và sai số tốt nhất cỡ $10^{-8}$; với sai phân trung tâm, cân bằng $h^2$ với $\varepsilon/h$ cho $h \approx \varepsilon^{1/3} \approx 6 \times 10^{-6}$ và sai số cỡ $10^{-11}$. Trong float32 ($\varepsilon \approx 1{,}2 \times 10^{-7}$), sai số tốt nhất chỉ cỡ $10^{-5}$ tại $h \approx 10^{-2}$, và $h = 10^{-5}$ cho sai số tuyệt đối $10^{-2}$, gần 0,5% của giá trị đúng: **luôn kiểm tra gradient trong float64**. `torch.autograd.gradcheck` làm đúng như vậy: sai phân trung tâm với $h = 10^{-6}$, cảnh báo nếu đầu vào không phải float64, so với gradient giải tích theo sai số tương đối và tuyệt đối.

Ba lưu ý khi kiểm tra gradient: so bằng sai số **tương đối** (gradient có thể rất lớn hay rất nhỏ); tránh các điểm không khả vi (ReLU gần 0, `max`, `abs`), nơi sai phân "nhảy qua" chỗ gãy; và tắt mọi tính ngẫu nhiên (dropout) để $f$ là cùng một hàm ở cả hai lần gọi.

:::question finite-differences

:::question fan-out

## Bài tập

Bài tập dựng một engine autograd trên số vô hướng: lớp `Value` nhớ các nút cha và một closure backward, các phép toán ở bảng đạo hàm ở trên, `backward()` theo thứ tự tô pô không đệ quy, và hàm kiểm tra gradient bằng sai phân trung tâm. Test so mọi gradient với sai phân hữu hạn, kiểm tra cộng dồn ở nút dùng nhiều lần, đếm số lần mỗi nút được xử lý, và chạy một chuỗi 40 000 nút. Engine này chậm (một MLP 176 tham số mất khoảng 2 ms cho forward và backward, vì mỗi số là một đối tượng Python); bài 2 chuyển cùng ý tưởng sang ma trận, nơi mỗi nút là một phép nhân ma trận và chi phí Python được chia cho hàng triệu phần tử.

:::exercise scalar-autograd

## Tóm tắt

- Đạo hàm là hệ số khuếch đại cục bộ. Qua một chuỗi bước, các hệ số nhân với nhau; qua nhiều đường, các đóng góp cộng lại.
- Backprop duyệt ngược thứ tự tô pô để gradient của mỗi nút đầy đủ trước khi truyền tiếp. Một bước huấn luyện tốn khoảng 3 lần forward, cộng bộ nhớ giữ activation.
- Sigmoid và tanh bão hòa khi đầu vào lớn về trị tuyệt đối, làm gradient tắt dần qua nhiều lớp.
- Kiểm tra gradient bằng sai phân trung tâm trong float64, $h$ cỡ $10^{-6}$ tới $10^{-5}$: $h$ lớn thì sai số cắt cụt tăng, $h$ nhỏ thì sai số làm tròn tăng.
- Bài 2 chuyển cùng cơ chế sang ma trận; mục 5.1, bài 2 giảm bộ nhớ activation bằng checkpointing.
