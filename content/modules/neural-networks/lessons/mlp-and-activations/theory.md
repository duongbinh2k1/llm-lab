# MLP và hàm kích hoạt

Mục 4.1 dừng ở các mô hình tuyến tính: hồi quy tuyến tính, hồi quy logistic và softmax regression, trong đó đặc trưng $x$ do con người chọn và mô hình chỉ học một tổ hợp tuyến tính của chúng. Một **mạng nơ-ron nhiều lớp** (multilayer perceptron, MLP) học luôn cả đặc trưng: các lớp đầu biến $x$ thành một biểu diễn mới, lớp cuối vẫn là softmax regression quen thuộc trên biểu diễn đó. Mục 2.2, bài 2 đã viết tay backprop cho một MLP với ReLU và softmax cross-entropy, nên bài này không lặp lại cơ chế tính gradient.

Bài này hỏi những câu tiếp theo: MLP biểu diễn được những hàm nào và vì sao độ sâu giúp ích, chọn hàm kích hoạt nào (ReLU, GELU, SiLU) và vì sao, unit "chết" xảy ra khi nào và đo nó thế nào, và vì sao khối feed-forward của mọi LLM hiện đại là một MLP có cổng (SwiGLU) rộng gấp 8/3 lần chiều mô hình. Bài tập cài đặt các hàm kích hoạt cùng đạo hàm của chúng và một khối SwiGLU có backward viết tay, khớp với PyTorch tới 12 chữ số.

## Từ mô hình tuyến tính tới MLP

Một lớp tuyến tính (linear layer) biến $x \in \mathbb{R}^{d_\text{in}}$ thành $z = W x + b$ với $W \in \mathbb{R}^{d_\text{out} \times d_\text{in}}$. Chồng hai lớp tuyến tính không cho gì mới:

$$W_2 (W_1 x + b_1) + b_2 = (W_2 W_1)\, x + (W_2 b_1 + b_2)$$

vẫn là **một** lớp tuyến tính, với ma trận $W_2 W_1$ có hạng không quá hạng nhỏ hơn trong hai ma trận (mục 2.1, bài 4). Muốn có thêm sức biểu diễn, giữa hai lớp phải có một **hàm kích hoạt** (activation function) phi tuyến $\phi$, áp từng phần tử:

$$\text{MLP}(x) = W_2\, \phi(W_1 x + b_1) + b_2$$

Mỗi thành phần của $\phi(W_1 x + b_1)$ là một **unit** (nơ-ron ẩn); số unit $d_\text{ff}$ là **độ rộng** (width) của lớp ẩn. Lớp cuối $W_2$ là một mô hình tuyến tính trên các đặc trưng mà lớp ẩn vừa học: với bài toán phân loại, cho nó đi qua softmax và cross-entropy là đúng softmax regression của mục 4.1, bài 2. Số tham số của MLP trên là $d_\text{ff}(d_\text{in} + 1) + d_\text{out}(d_\text{ff} + 1)$; với $d_\text{in} = 784$, $d_\text{ff} = 256$, $d_\text{out} = 10$ là $200\,960 + 2\,570 = 203\,530$.

Một MLP sâu hơn lặp lại cặp "tuyến tính rồi kích hoạt" $L$ lần. Trong transformer, khối **feed-forward** (FFN) của mỗi lớp là đúng một MLP hai lớp như trên, áp riêng cho từng token, với $d_\text{in} = d_\text{out} = d$ (chiều của mô hình) và $d_\text{ff}$ lớn hơn $d$ vài lần; phần cuối bài giải thích con số đó.

## MLP là một hàm xấp xỉ

**Định lý xấp xỉ phổ quát** (universal approximation; Cybenko, 1989 cho sigmoid; Leshno và cộng sự, 1993 cho mọi hàm kích hoạt liên tục không phải đa thức, kể cả ReLU) nói rằng một MLP **một** lớp ẩn, đủ rộng, xấp xỉ được mọi hàm liên tục trên một miền đóng và bị chặn tới sai số tùy ý. Định lý này chỉ nói hàm xấp xỉ **tồn tại**; nó không nói cần bao nhiêu unit, cũng không nói gradient descent có tìm được trọng số đó không.

Với ReLU, $\phi(z) = \max(z, 0)$, có thể thấy cụ thể hàm được biểu diễn. Trên đầu vào một chiều, mỗi unit $\max(w_j x + c_j, 0)$ là một hàm tuyến tính từng khúc với một điểm gãy tại $x = -c_j / w_j$. Tổng có trọng số của $d_\text{ff}$ unit như vậy là một hàm tuyến tính từng khúc với **nhiều nhất $d_\text{ff} + 1$ đoạn**. Muốn bám một hàm uốn lượn nhiều lần thì cần nhiều điểm gãy, tức nhiều unit.

**Độ sâu nhân số đoạn lên.** Hàm "lều" $t(x) = 2\,\text{ReLU}(x) - 4\,\text{ReLU}(x - 0{,}5)$ trên $[0, 1]$ đi lên từ 0 tới 1 rồi xuống về 0: hai đoạn, dùng hai unit. Ghép nó với chính nó, $t(t(x))$, mỗi đoạn của lớp trước lại bị gập đôi: bốn đoạn. Đếm trên một lưới $2^{16} + 1$ điểm, ghép $k$ lớp cho đúng $2^k$ đoạn: 2, 4, 8, 32 và 1 024 đoạn với $k = 1, 2, 3, 5, 10$.

Mười lớp, mỗi lớp hai unit, tức 20 unit, cho 1 024 đoạn; một lớp ẩn duy nhất cần ít nhất 1 023 unit cho cùng số đoạn đó. Telgarsky (2016) dùng đúng cấu trúc này để chứng minh có những hàm mà mạng sâu biểu diễn được với ít unit, còn mạng nông cần số unit tăng theo hàm mũ.

:::question depth-pieces

**Biểu diễn được không có nghĩa là học được.** Thí nghiệm: học $\sin(6\pi x)$ trên 512 điểm cách đều trong $[0, 1]$ bằng MLP ReLU, khởi tạo mặc định của PyTorch, Adam với learning rate $3 \times 10^{-3}$ và lịch cosine trong 4 000 bước, 20 lần với 20 seed. Hàm có 6 nửa chu kỳ; MSE của dự đoán hằng số 0 là $0{,}5$.

| Lớp ẩn | Tham số | MSE trung vị | MSE tốt nhất | Số lần MSE < 0,05 (trên 20) |
|---|---|---|---|---|
| 1 × 4 | 13 | 0,465 | 0,433 | 0 |
| 1 × 16 | 49 | 0,377 | 0,113 | 0 |
| 1 × 64 | 193 | 0,0555 | 0,0021 | 8 |
| 1 × 256 | 769 | 0,0045 | 0,0003 | 20 |
| 2 × 16 | 321 | 0,260 | 0,0019 | 2 |
| 2 × 32 | 1 153 | 0,027 | 0,0013 | 12 |

16 unit đủ cho 17 đoạn, đủ để bám thô 6 nửa chu kỳ, nhưng huấn luyện không lần nào tìm ra cách xếp các điểm gãy: với khởi tạo mặc định, phần lớn điểm gãy $-c_j / w_j$ rơi ngoài $[0, 1]$ hay dồn vào một chỗ, và gradient không dịch chúng đi đủ xa. Mạng rộng hơn có sẵn điểm gãy ở khắp nơi ngay từ đầu, nên dễ huấn luyện hơn nhiều: 256 unit thành công cả 20 lần.

Hai lớp 32 unit thành công 12/20 lần và thất bại hẳn ở các lần còn lại (MSE trung vị của các lần thất bại là 0,23): kết quả có hai mode, tùy seed. Với ít seed, trung vị có thể rơi đúng vào mode thất bại, nên thí nghiệm kiểu này cần nhiều lần chạy. Lợi thế của độ sâu có thật nhưng không chắc chắn khi tối ưu; mạng một lớp rất rộng thì đáng tin hơn.

Đây là một lý do thực tế để mô hình lớn **quá tham số hóa**: thừa tham số giúp gradient descent tìm được nghiệm tốt (mục 4.2, bài 3 thấy mặt thống kê của cùng hiện tượng). Hai bài sau xử lý phần còn lại của bài toán huấn luyện: khởi tạo, chuẩn hóa và optimizer.

## Các hàm kích hoạt

Ba hàm kích hoạt đáng biết cho LLM, với $\Phi$ là hàm phân phối tích lũy của phân phối chuẩn tắc và $\sigma$ là sigmoid:

- **ReLU**: $\max(z, 0)$. Rẻ, đạo hàm 0 hoặc 1, không bão hòa ở phía dương. Mục 2.2, bài 1 đã nói về đạo hàm của nó và vanishing gradient của sigmoid và tanh.
- **GELU** (Gaussian Error Linear Unit; Hendrycks và Gimpel, 2016): $z\,\Phi(z)$, tức nhân $z$ với xác suất một biến chuẩn tắc nhỏ hơn $z$. Bản xấp xỉ $\tfrac{1}{2} z \left(1 + \tanh\!\left(\sqrt{2/\pi}\,(z + 0{,}044715\, z^3)\right)\right)$ được dùng trong GPT-2 và BERT; PyTorch gọi nó là `F.gelu(x, approximate="tanh")`. Hai bản chênh nhau nhiều nhất $4{,}7 \times 10^{-4}$ trên $[-6, 6]$: không quan trọng khi huấn luyện, nhưng đủ lớn để logit vượt dung sai khi so với bản tham chiếu, nếu nạp trọng số của một mô hình vào code dùng bản kia.
- **SiLU** (Sigmoid Linear Unit; Elfwing và cộng sự, 2018), cũng gọi là **Swish** (Ramachandran và cộng sự, 2017): $z\,\sigma(z)$. Llama, Mistral và Qwen dùng nó bên trong khối SwiGLU.

Giá trị và đạo hàm tại vài điểm, tính bằng PyTorch ở float64:

| $z$ | −3 | −1 | −0,5 | 0 | 0,5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0,5 | 1 | 3 |
| GELU | −0,0040 | −0,1587 | −0,1543 | 0 | 0,3457 | 0,8413 | 2,9960 |
| GELU′ | −0,0119 | −0,0833 | 0,1325 | 0,5 | 0,8675 | 1,0833 | 1,0119 |
| SiLU | −0,1423 | −0,2689 | −0,1888 | 0 | 0,3112 | 0,7311 | 2,8577 |
| SiLU′ | −0,0881 | 0,0723 | 0,2600 | 0,5 | 0,7400 | 0,9277 | 1,0881 |

Ba điều đọc được từ bảng:

- Với $|z|$ lớn, GELU và SiLU gần như trùng ReLU: $\Phi(z)$ và $\sigma(z)$ tiến về 0 hay 1. Khác biệt nằm ở vùng $|z| \lesssim 3$.
- Cả hai **không đơn điệu**: GELU đạt cực tiểu $-0{,}1700$ tại $z \approx -0{,}752$, SiLU đạt $-0{,}2785$ tại $z \approx -1{,}278$. Đạo hàm của GELU tại $-1$ âm.
- Cả hai trơn và có đạo hàm khác 0 trên một phần trục âm: một unit có đầu vào hơi âm vẫn nhận gradient. Đạo hàm của chúng có thể **lớn hơn 1** (GELU′(1) = 1,083), điều ReLU không có.

Đạo hàm của SiLU suy ra từ quy tắc tích và $\sigma' = \sigma(1 - \sigma)$ (mục 2.2, bài 1):

$$\frac{d}{dz}\, z\,\sigma(z) = \sigma(z) + z\,\sigma(z)(1 - \sigma(z)) = \sigma(z)\big(1 + z(1 - \sigma(z))\big)$$

Của GELU là $\Phi(z) + z\,\varphi(z)$ với $\varphi$ là mật độ chuẩn tắc. Cả hai dùng lại giá trị đã tính ở forward. Khi cài đặt, $\sigma$ phải tính ổn định: `1 / (1 + np.exp(-z))` gây cảnh báo overflow ở $z = -1000$, còn dạng tương đương `np.exp(z) / (1 + np.exp(z))` cho `nan` ở $z = 1000$; viết theo $e^{-|z|}$ thì không có cả hai vấn đề (cùng ý tưởng với softmax ổn định của mục 2.6, bài 3).

:::question activation-properties

:::question gelu-silu-code

Không có bằng chứng chung rằng hàm kích hoạt trơn luôn tốt hơn ReLU. Lý do thực tế để LLM dùng GELU hay SiLU là các so sánh trực tiếp trên mô hình ngôn ngữ, mà nổi bật nhất là các biến thể có cổng của Shazeer (2020) ở phần sau.

## Unit chết

Mục 2.2, bài 1 đã mô tả **ReLU chết**: một unit mà tiền kích hoạt (pre-activation) $z$ âm trên mọi đầu vào thì có đầu ra 0 và gradient 0 cho mọi trọng số của nó, nên không tự hồi phục (với lớp đầu tiên; unit ở lớp sau có thể sống lại khi các lớp trước làm đổi đầu vào của nó, nên số đo là "chết trên tập này tại thời điểm này"). Trong thực tế đo nó rất dễ: chạy mô hình trên một tập đầu vào và đếm những unit có $z \le 0$ ở **mọi** hàng.

Thí nghiệm: phân loại 10 lớp trên 4 000 điểm 20 chiều (nhãn sinh từ một mạng "thầy" (teacher) ngẫu nhiên, cách dựng dữ liệu "thầy và trò"), MLP $20 \to 256 \to 256 \to 10$ với ReLU, batch 64, 3 000 bước, trung vị của 3 seed. Lúc khởi tạo không unit nào chết.

Nhãn là một hàm tất định của $x$ nhưng phức tạp: mạng thầy có một lớp ẩn tanh 64 unit với tiền kích hoạt phương sai khoảng 21 (trọng số và bias chuẩn tắc), nên gần như bão hòa, và 64 siêu phẳng chia không gian 20 chiều thành rất nhiều vùng. 4 000 điểm đủ để học thuộc nhưng không đủ để tổng quát hóa: bảng dưới đo độ chính xác **trên tập huấn luyện**, còn bài 2, với 20 000 mẫu huấn luyện, chỉ đạt khoảng 62 % trên tập kiểm tra (đoán ngẫu nhiên được 10 %, lớp đông nhất chiếm khoảng 18 %).

| Optimizer, learning rate | Unit chết, lớp 1 | Unit chết, lớp 2 | Loss huấn luyện | Độ chính xác huấn luyện |
|---|---|---|---|---|
| SGD, 0,1 | 0 % | 0 % | 0,236 | 94,0 % |
| SGD, 0,5 | 0 % | 0 % | 0,003 | 100 % |
| SGD, 1,0 | 0 % | 0 % | 0,046 | 98,6 % |
| Adam, 0,001 | 0 % | 2,0 % | 0,065 | 99,6 % |
| Adam, 0,01 | 0 % | 30,9 % | 0,128 | 96,5 % |
| Adam, 0,03 | 0,4 % | 87,5 % | 0,817 | 76,6 % |

Với Adam, mỗi tham số đi một bước cỡ learning rate bất kể gradient lớn hay nhỏ (mục 2.2, bài 3), nên learning rate quá lớn đẩy bias và trọng số của nhiều unit sang vùng âm trong vài bước. Ở 0,03 gần 9/10 unit của lớp 2 chết và độ chính xác rơi xuống 76,6 %.

Cùng thí nghiệm với GELU: ở learning rate 0,01, không unit nào có $z \le 0$ trên mọi đầu vào nhưng loss là 0,174, không tốt hơn ReLU (0,128); ở 0,03, 81,2 % unit lớp 2 âm trên mọi đầu vào và loss 0,921. Đạo hàm nhỏ ở phía âm không đủ kéo chúng về. Hàm kích hoạt trơn không chữa được learning rate quá lớn; giảm learning rate, warmup (mục 2.2, bài 3) và khởi tạo đúng (bài 2) mới chữa.

Unit chết là sức chứa bị lãng phí: lớp 2 với 30,9 % unit chết thực chất chỉ còn khoảng 177 unit. Trong LLM, tỉ lệ unit **không bao giờ kích hoạt** của FFN là một chỉ số đáng ghi lại khi theo dõi huấn luyện, cùng với chuẩn của gradient. Unit không bao giờ kích hoạt có thể cắt bỏ hẳn, còn việc phần lớn unit bằng 0 với từng token (độ thưa theo ngữ cảnh) là cơ sở của các kỹ thuật bỏ qua phép tính khi suy luận.

:::question dead-units

## Unit có cổng: GLU và SwiGLU

Một **gated linear unit** (GLU; Dauphin và cộng sự, 2017) nhân từng phần tử hai phép chiếu tuyến tính của cùng một đầu vào, một phép đi qua hàm kích hoạt làm "cổng":

$$\text{FFN}_\text{SwiGLU}(x) = \big(\text{SiLU}(x W_\text{gate}) \odot x W_\text{up}\big)\, W_\text{down}$$

với $x$ là vector hàng $1 \times d$, $W_\text{gate}, W_\text{up} \in \mathbb{R}^{d \times d_\text{ff}}$, $W_\text{down} \in \mathbb{R}^{d_\text{ff} \times d}$, không có bias. Thay SiLU bằng GELU được GEGLU, bằng sigmoid được GLU gốc. Shazeer (2020) so các biến thể này trên T5 (một transformer encoder–decoder của Google) và thấy GEGLU và SwiGLU cho perplexity tốt hơn FFN với ReLU hay GELU ở cùng số tham số và cùng lượng tính toán. Tác giả viết rõ rằng bài báo không đưa ra giải thích vì sao các kiến trúc này tốt hơn; kết quả là thực nghiệm.

FFN có cổng có **ba** ma trận thay vì hai. Muốn giữ nguyên số tham số, độ rộng giảm còn $2/3$: FFN gốc có $2 d \cdot 4d = 8 d^2$ tham số, FFN có cổng với $d_\text{ff} = \tfrac{8}{3} d$ có $3 d \cdot \tfrac{8}{3} d = 8 d^2$. Shazeer dùng $d_\text{ff} = 2\,048$ thay cho 3 072 với $d = 768$; con số "8/3" của Llama đến từ đây. Code của Llama làm tròn như sau:

```python
hidden = int(2 * (4 * d_model) / 3)          # 8/3 of d_model, truncated
if ffn_dim_multiplier is not None:
    hidden = int(ffn_dim_multiplier * hidden)
hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)  # round up
```

Llama 2 7B: $d = 4\,096$, $\lfloor 2 \cdot 16\,384 / 3 \rfloor = 10\,922$, làm tròn lên bội của 256 được **11 008**. Llama 3 8B: cùng $d$, hệ số 1,3 và bội 1 024: $\lfloor 1{,}3 \cdot 10\,922 \rfloor = 14\,198$, làm tròn lên được **14 336**. Làm tròn lên bội của 256 hay 1 024 để tránh các kích thước chạy chậm trên GPU, nhất là số lẻ (mục 13.2, bài 3 và mục 15.2, bài 3), và để chia đều cho các GPU khi song song hóa theo tensor (tensor parallelism, mục 23.1, bài 2).

:::question swiglu-hidden

**Backward qua cổng.** Với $a = x W_\text{gate}$, $u = x W_\text{up}$, $h = \text{SiLU}(a) \odot u$ và gradient $g$ của loss theo đầu ra, quy tắc chuỗi trên ma trận (mục 2.2, bài 2) cho:

$$\frac{\partial \ell}{\partial W_\text{down}} = h^\top g, \quad \frac{\partial \ell}{\partial h} = g W_\text{down}^\top, \quad \frac{\partial \ell}{\partial u} = \frac{\partial \ell}{\partial h} \odot \text{SiLU}(a), \quad \frac{\partial \ell}{\partial a} = \frac{\partial \ell}{\partial h} \odot u \odot \text{SiLU}'(a)$$

rồi $\partial \ell / \partial W_\text{gate} = x^\top\, \partial \ell / \partial a$, $\partial \ell / \partial W_\text{up} = x^\top\, \partial \ell / \partial u$, và gradient theo $x$ là **tổng** của hai nhánh, $\tfrac{\partial \ell}{\partial a} W_\text{gate}^\top + \tfrac{\partial \ell}{\partial u} W_\text{up}^\top$, vì $x$ được dùng hai lần (mục 2.2, bài 1). Backward cần giữ lại $x$, $a$ và $u$ từ forward: với $d_\text{ff} = \tfrac{8}{3} d$, $a$ và $u$ chiếm $\tfrac{16}{3}$ lần bộ nhớ của $x$ cho mỗi token, một phần lớn bộ nhớ activation (activation memory) của một lớp transformer. Mục 5.1, bài 2 và mục 5.3, bài 3 bàn về cách đánh đổi bộ nhớ đó lấy tính toán (activation checkpointing, còn gọi là gradient checkpointing).

:::question silu-grad

## Vì sao FFN rộng gấp 4 lần

Transformer gốc (Vaswani và cộng sự, 2017) dùng $d = 512$ và $d_\text{ff} = 2\,048$; GPT-2 và GPT-3 giữ tỉ lệ $d_\text{ff} = 4d$. Tỉ lệ này là một lựa chọn thiết kế được giữ lại vì chạy tốt, không phải kết quả của một định lý. Hệ quả của nó thì tính được chính xác.

Một lớp attention có bốn ma trận $d \times d$ (Q, K, V và chiếu đầu ra), tức $4d^2$ tham số; FFN có $8d^2$. FFN chiếm **2/3** tham số của mỗi lớp. Với Llama 2 7B: FFN có $3 \cdot 4\,096 \cdot 11\,008 = 135\,266\,304$ tham số mỗi lớp, attention có $4 \cdot 4\,096^2 = 67\,108\,864$, tức FFN chiếm 66,8 % mỗi lớp; nhân 32 lớp được $4{,}33$ tỉ trên tổng $6{,}74$ tỉ tham số (64,2 %; phần còn lại gồm hai ma trận embedding và đầu ra $32\,000 \times 4\,096$ và các vector của RMSNorm).

Vì mỗi tham số tốn khoảng 2 FLOP cho mỗi token ở forward (một phép nhân, một phép cộng), FFN cũng chiếm phần lớn tính toán khi ngữ cảnh ngắn; khi ngữ cảnh dài, phần $QK^\top$ của attention (mục 8.3–8.6) lớn dần lên.

FFN áp riêng cho từng token, không trộn thông tin giữa các vị trí: việc đó là của attention. Đó cũng là lý do các mô hình **mixture-of-experts** (MoE, nhiều FFN "chuyên gia" và một bộ định tuyến (router) chọn vài cái cho mỗi token) thay FFN, không thay attention: chọn vài trong nhiều FFN cho mỗi token tăng tham số mà không tăng FLOP mỗi token (mục 8.10). Mục 8.2, bài 3 ghép SwiGLU, RMSNorm và kết nối residual thành một khối decoder hoàn chỉnh.

:::question ffn-share

## Bài tập

Bài tập cài đặt bằng NumPy các thành phần của bài:

- `sigmoid` ổn định, `gelu` và `gelu_grad` (bản chính xác và bản tanh), `silu` và `silu_grad`.
- `swiglu_forward` và `swiglu_backward`: khối SwiGLU không bias với backward viết tay.
- `swiglu_hidden_dim`: quy tắc làm tròn của Llama; `ffn_param_count`: số tham số của FFN thường và có cổng.
- `dead_unit_mask`: unit có tiền kích hoạt không dương trên mọi hàng của một batch.

Test kiểm tra giá trị và đạo hàm so với PyTorch và với sai phân trung tâm, cùng các con số 11 008 và 14 336 của bài.

:::exercise activations

## Tóm tắt

- Không có hàm kích hoạt phi tuyến thì chồng bao nhiêu lớp tuyến tính cũng chỉ là một lớp. Biểu diễn được một hàm chưa có nghĩa là gradient descent tìm ra nó.
- GELU và SiLU gần trùng ReLU khi $|z|$ lớn và vẫn có gradient ở một phần trục âm, nhưng không cứu được learning rate quá lớn. Đo unit chết bằng cách đếm unit có $z \le 0$ trên mọi đầu vào.
- SwiGLU có ba ma trận, nên $d_\text{ff}$ giảm còn $\tfrac{8}{3}d$ để giữ $8d^2$ tham số. Lợi thế của nó là kết quả thực nghiệm.
- FFN chiếm phần lớn tham số mỗi lớp và không trộn các token; mục 8.2, bài 3 ghép nó vào khối decoder, mục 8.10 thay nó bằng MoE.
