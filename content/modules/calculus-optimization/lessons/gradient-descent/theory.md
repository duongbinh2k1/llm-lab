# Gradient descent, momentum và Adam

Hai bài trước tính được gradient của loss theo mọi tham số. Bài này trả lời câu hỏi tiếp theo: dùng gradient đó thế nào. Câu trả lời đơn giản nhất, "đi một bước nhỏ ngược hướng gradient", là **gradient descent**, và mọi optimizer dùng để huấn luyện LLM (SGD với momentum, Adam, AdamW) là những biến thể của nó. Để hiểu vì sao cần các biến thể, ta phân tích gradient descent trên bài toán dễ nhất có thể, một hàm bậc hai, và thấy ngay hai giới hạn: learning rate không được vượt $2/\lambda_\text{max}$, và số bước tăng theo số điều kiện $\kappa$ (mục 2.1, bài 4). Sau đó là momentum, nhiễu của minibatch, Adam và AdamW, lịch learning rate, gradient clipping, và cấu hình thật của một LLM. Bài tập viết lại phần lõi của `torch.optim` bằng NumPy và so với PyTorch tới 9 chữ số.

## Gradient descent

Cập nhật của **gradient descent** với **learning rate** (bước học) $\eta$:

$$w_{t+1} = w_t - \eta\, \nabla L(w_t)$$

Theo xấp xỉ tuyến tính (bài 2), một bước làm loss đổi khoảng $-\eta\,\|\nabla L\|^2 < 0$: với $\eta$ đủ nhỏ, loss luôn giảm. Câu hỏi thực tế là "đủ nhỏ" là bao nhiêu, và đi nhanh được tới đâu.

**Một chiều.** Với $L(w) = \tfrac{\lambda}{2} w^2$ (độ cong $\lambda > 0$, cực tiểu tại 0), gradient là $\lambda w$ và

$$w_{t+1} = w_t - \eta \lambda w_t = (1 - \eta\lambda)\, w_t$$

Sau $t$ bước, $w_t = (1 - \eta\lambda)^t w_0$. Mọi thứ phụ thuộc vào hệ số $r = 1 - \eta\lambda$:

- $0 < \eta\lambda < 1$: $0 < r < 1$, $w$ tiến đơn điệu về 0.
- $\eta\lambda = 1$: tới đáy trong đúng một bước (đây là phương pháp Newton: $\eta = 1/\lambda$, chia gradient cho độ cong).
- $1 < \eta\lambda < 2$: $-1 < r < 0$, $w$ đổi dấu mỗi bước, nảy qua lại nhưng vẫn hội tụ.
- $\eta\lambda \ge 2$: $|r| \ge 1$, $w$ không hội tụ, và **phân kỳ** khi $\eta\lambda > 2$.

Vậy gradient descent có một giới hạn cứng cho learning rate, $\eta < 2/\lambda$, và nó đến từ **độ cong**: chỗ nào loss cong gắt thì chỉ đi được bước nhỏ.

## Nhiều chiều: số điều kiện quyết định tốc độ

Với một hàm bậc hai nhiều chiều $\mathcal{L}(w) = \tfrac{1}{2} w^\top H w$, Hessian $H$ đối xứng xác định dương có các trị riêng $\mu = \lambda_\text{min} \le \dots \le \lambda_\text{max}$ (bài 2; nhiều tài liệu gọi $\lambda_\text{max}$ là hằng số trơn $L$, ở đây dùng $\lambda_\text{max}$ để khỏi nhầm với loss). Viết $w$ theo các vector riêng của $H$, mỗi tọa độ chạy **độc lập** theo phân tích một chiều ở trên, với hệ số $1 - \eta\lambda_i$ của riêng nó. Từ đó:

- Ổn định cần $\eta < 2/\lambda_\text{max}$ cho **mọi** hướng, nên hướng cong nhất quyết định learning rate tối đa.
- Với $\eta$ đó, hướng phẳng nhất chỉ co lại một hệ số $1 - \eta\mu \approx 1 - 2\mu/\lambda_\text{max} = 1 - 2/\kappa$ mỗi bước, với $\kappa = \lambda_\text{max}/\mu$.

Learning rate tốt nhất cân bằng hai đầu, $\eta = 2/(\lambda_\text{max} + \mu)$, cho hệ số co $(\kappa - 1)/(\kappa + 1)$ ở cả hai hướng cực, và số bước để giảm sai số đi $10^6$ lần là khoảng $\tfrac{\kappa}{2} \ln 10^6 \approx 7\kappa$: **tuyến tính theo $\kappa$**. Đo trên một hàm bậc hai 100 chiều với các trị riêng trải đều (theo thang log) từ 1 tới $\kappa$, đếm số bước tới khi $\|w\|$ giảm $10^6$ lần:

| $\kappa$ | GD, $\eta = 1/\lambda_\text{max}$ | GD, $\eta = 2/(\lambda_\text{max}+\mu)$ | Heavy-ball momentum |
|---|---|---|---|
| 10 | 113 | 61 | 24 |
| 100 | 1 165 | 598 | 83 |
| 1 000 | 11 608 | 5 955 | 282 |

Mỗi lần $\kappa$ tăng 10 lần, gradient descent cần gấp 10 lần số bước. Đây là cái thung lũng dẹt của bài 2 ($w_1^2 + 10\,w_2^2$): gradient chỉ gần như thẳng sang vách thung lũng, nên các bước nảy qua lại giữa hai vách và chỉ nhích rất chậm dọc đáy.

Và ranh giới $2/\lambda_\text{max}$ là thật, sắc như dao: với $\kappa = 100$, $\eta = 1{,}9/\lambda_\text{max}$ hội tụ sau 611 bước; $\eta = 2{,}0/\lambda_\text{max}$ không hội tụ sau 5000 bước (hướng cong nhất nảy qua lại mãi với biên độ không đổi); $\eta = 2{,}1/\lambda_\text{max}$ phân kỳ ra vô cùng.

:::question max-learning-rate

**Ngoài bài toán bậc hai.** Loss của một mạng nơ-ron không phải hàm bậc hai, nhưng quanh mỗi điểm nó được xấp xỉ bằng hàm bậc hai (khai triển Taylor bậc hai, bài 2), nên các kết luận vẫn đúng **cục bộ**: learning rate tối đa bị giới hạn bởi trị riêng lớn nhất của Hessian tại chỗ đó, gọi là **độ sắc** (sharpness). Thí nghiệm còn cho thấy một hiện tượng thú vị: huấn luyện bằng gradient descent đầy đủ với learning rate cố định, độ sắc thường tăng dần lên khoảng $2/\eta$ rồi dao động quanh đó ("edge of stability"): mạng tự đẩy mình tới đúng mép ổn định của learning rate đang dùng. Với SGD và Adam, hiện tượng tương tự xuất hiện ở dạng phức tạp hơn. Vượt mép ổn định có thể là một nguyên nhân của các lần loss **tăng vọt** (loss spike) khi huấn luyện mô hình lớn, cùng với những nguyên nhân đã được ghi nhận khác như logit của attention tăng quá lớn; đó là lý do các lần huấn luyện lớn cần gradient clipping và warmup (phần sau).

## Momentum

Ý tưởng: thay vì đi theo gradient hiện tại, đi theo một **vận tốc** tích lũy các gradient trước đó. Phiên bản "heavy ball" (cũng là `torch.optim.SGD` với `momentum`):

$$v_{t+1} = \beta\, v_t + \nabla L(w_t), \qquad w_{t+1} = w_t - \eta\, v_{t+1}$$

Trực giác vật lý: một quả bóng nặng lăn xuống thung lũng. Theo hướng vách thung lũng, gradient đổi dấu mỗi bước nên các thành phần đó **triệt tiêu** nhau trong $v$; theo hướng dọc đáy, gradient nhỏ nhưng luôn cùng dấu nên **cộng dồn**, và quả bóng tăng tốc. Với gradient không đổi $g$, vận tốc tiến tới $g / (1 - \beta)$: $\beta = 0{,}9$ làm bước dài gấp 10 lần theo các hướng ổn định.

Momentum cũng nới giới hạn ổn định: với một hàm bậc hai, heavy-ball ổn định khi $\eta\lambda < 2(1 + \beta)$, nên learning rate được phép vượt $2/\lambda_\text{max}$. Với lựa chọn tối ưu $\beta = \left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^2$ và $\eta = \frac{4}{(\sqrt{\lambda_\text{max}} + \sqrt{\mu})^2}$ (với $\kappa = 1000$ là khoảng $3{,}75/\lambda_\text{max}$), số bước giảm từ cỡ $\kappa$ xuống cỡ $\sqrt\kappa$: cột cuối của bảng trên, 282 bước thay vì 5955 với $\kappa = 1000$, nhanh hơn 21 lần. Trong thực tế không ai biết $\kappa$; $\beta = 0{,}9$ là giá trị mặc định gần như ở khắp nơi. **Nesterov momentum** là một biến thể tính gradient tại điểm "nhìn trước" $w_t - \eta\beta v_t$. Trên hàm bậc hai, heavy-ball tối ưu còn nhanh hơn một chút; ưu thế của Nesterov là tốc độ cỡ $\sqrt\kappa$ được **chứng minh** cho mọi hàm trơn lồi mạnh, trong khi heavy-ball có thể không hội tụ trên một số hàm ngoài lớp bậc hai.

:::question momentum

## SGD: gradient từ một minibatch

Loss huấn luyện là trung bình trên toàn bộ dữ liệu, $L(w) = \frac{1}{N}\sum_i \ell_i(w)$, và với hàng nghìn tỉ token thì không ai tính gradient đầy đủ cho một bước. **Stochastic gradient descent** dùng gradient trên một **minibatch** $B$ ví dụ chọn ngẫu nhiên:

$$g_B = \frac{1}{|B|} \sum_{i \in B} \nabla \ell_i(w)$$

$g_B$ là một ước lượng **không chệch** của gradient đầy đủ (kỳ vọng đúng bằng nó), với nhiễu có độ lệch chuẩn giảm theo $1/\sqrt{|B|}$, như mọi trung bình mẫu. Đo trên một bài hồi quy tuyến tính 100 000 mẫu, 20 chiều, sai số tương đối $\|g_B - g\| / \|g\|$:

| Kích thước batch | 1 | 16 | 256 | 4096 |
|---|---|---|---|---|
| Sai số tương đối | 3,67 | 1,13 | 0,285 | 0,072 |

Từ batch 16 trở lên, mỗi lần batch tăng 16 lần thì nhiễu giảm đúng 4 lần (từ 1 lên 16 giảm ít hơn, vì gradient của từng mẫu đơn lẻ có phân phối đuôi dài). Với batch 1, nhiễu lớn gấp gần 4 lần chính gradient, nhưng SGD vẫn hội tụ vì nhiễu triệt tiêu dần qua nhiều bước. Ba hệ quả thực tế:

- **Tăng batch có lợi tức giảm dần.** Batch lớn gấp 4 lần tốn tính toán gấp 4 lần cho mỗi bước nhưng chỉ giảm nhiễu 2 lần. Dưới một **batch size tới hạn** (critical batch size), tăng batch gần như giảm số bước cần thiết theo tỉ lệ (với SGD là "linear scaling rule": nhân batch lên $k$ thì nhân learning rate lên $k$; với Adam, learning rate tăng chậm hơn, cỡ $\sqrt{k}$); vượt quá nó, batch lớn hơn chỉ tốn thêm tính toán. Batch tới hạn tăng dần trong quá trình huấn luyện, khi gradient nhỏ đi và nhiễu chiếm phần lớn hơn; các LLM lớn dùng batch cỡ vài triệu token.
- **Learning rate phải giảm về cuối.** Với learning rate cố định, nhiễu giữ tham số dao động quanh cực tiểu, với phương sai tỉ lệ với $\eta$. Giảm $\eta$ thu nhỏ vùng đó: đây là một lý do của lịch learning rate (phần sau).
- **Nhiễu không chỉ có hại.** Nó giúp thoát khỏi điểm yên ngựa (bài 2), và người ta quan sát được rằng nhiễu SGD có xu hướng đưa tới những vùng cực tiểu phẳng hơn.

Khi batch mong muốn không vừa bộ nhớ, **gradient accumulation** (bài 1) chạy backward trên nhiều micro-batch, để gradient cộng dồn, rồi mới cập nhật một lần; với loss là trung bình thì phải chia cho số micro-batch.

:::question minibatch-noise

## Adam: một learning rate cho mỗi tham số

Momentum xử lý zíc zắc, nhưng vẫn dùng **một** learning rate cho mọi tham số, trong khi gradient của các tham số khác nhau có thể chênh nhau nhiều bậc: embedding của một token hiếm nhận gradient khác 0 rất thưa, các ma trận ở lớp khác nhau có thang đo khác nhau. **Adam** (Kingma & Ba, 2014) chia mỗi thành phần cho một ước lượng độ lớn gradient của riêng nó:

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2$$

$$\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_t = w_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}$$

Mọi phép toán là **từng phần tử**. $m$ là momentum (trung bình động của gradient), $v$ là trung bình động của bình phương gradient, nên $\sqrt{v}$ ước lượng độ lớn điển hình của gradient ở từng tọa độ. Tỉ số $\hat m / \sqrt{\hat v}$ có độ lớn cỡ 1 bất kể gradient lớn hay nhỏ, nên **mỗi tham số đi một bước cỡ $\eta$**: learning rate của Adam là kích thước bước theo đơn vị của tham số, không phải hệ số nhân với gradient. Nhân loss với 1000 không thay đổi gì cả.

**Bias correction.** $m$ và $v$ bắt đầu từ 0, nên những bước đầu chúng bị kéo về 0. Không hiệu chỉnh, bước đầu tiên có $m_1 = 0{,}1\,g$ và $v_1 = 0{,}001\,g^2$, cho tỉ số $0{,}1 / \sqrt{0{,}001} \approx 3{,}16$: bước đầu dài gấp 3 lần mong muốn, đúng lúc mô hình nhạy nhất. Chia cho $1 - \beta^t$ đưa cả hai về đúng thang đo, và bước đầu thành đúng $\eta \cdot \text{sign}(g)$. $\epsilon$ (thường $10^{-8}$) tránh chia cho 0; với các gradient nhỏ cỡ $\epsilon$ trở xuống, nó chiếm ưu thế và Adam trở lại hành xử như SGD.

**Adam làm được gì, và không làm được gì.** Trên hàm bậc hai 100 chiều ở trên với các trục cong **thẳng hàng với các tọa độ**, Adam với $\eta = 0{,}01$ cần 351 bước cho cả $\kappa = 100$ lẫn $\kappa = 1000$: chia cho độ lớn gradient của từng tọa độ xóa hẳn ảnh hưởng của $\kappa$. Nhưng khi **xoay** cùng hàm đó đi một góc ngẫu nhiên, để các hướng cong không còn là các trục tọa độ, Adam cần 2998 và 5900 bước, không tốt hơn, thậm chí chậm hơn gradient descent với learning rate tối ưu trên cùng bài toán đã xoay (575 và 5961 bước; khác một chút so với bảng ở trên vì điểm xuất phát nằm khác đi so với các hướng riêng). Adam là một tiền điều kiện (preconditioner) **đường chéo**: nó chỉ sửa được độ cong khác nhau giữa các **tọa độ**, không sửa được độ cong theo các hướng chéo. Các optimizer mới như Shampoo hay Muon (mục 2.1, bài 4) tấn công đúng giới hạn này bằng các tiền điều kiện dạng ma trận.

Cái giá của Adam là **bộ nhớ**: hai trạng thái $m$, $v$ cùng cỡ với tham số, thường ở float32, tức thêm 8 byte mỗi tham số: 64 GB cho một mô hình 8 tỉ tham số, nhiều gấp 4 lần chính trọng số bf16 của nó. Đây là một nửa của con số "16 byte mỗi tham số" khi huấn luyện (mục 2.1, bài 4), và là thứ ZeRO hay FSDP chia nhỏ ra nhiều GPU (mục 23.1).

:::question adam-properties

## AdamW: weight decay tách rời

**Weight decay** kéo các trọng số về 0 một chút mỗi bước, một dạng điều chuẩn (regularization). Với SGD, nó tương đương với cộng điều chuẩn L2 $\tfrac{\lambda}{2}\|w\|^2$ vào loss: gradient thêm $\lambda w$, và bước cập nhật thêm $-\eta\lambda w$. Với Adam thì **không**: số hạng $\lambda w$ cộng vào gradient bị chia cho $\sqrt{\hat v}$ như mọi thứ khác, nên các tham số có gradient lớn gần như không bị decay, còn các tham số có gradient nhỏ bị decay mạnh. Đó không phải điều ta muốn.

**AdamW** (Loshchilov & Hutter, 2017) tách rời hai việc: cập nhật Adam dùng gradient của loss **không** có L2, và decay được áp trực tiếp lên trọng số:

$$w \leftarrow w\,(1 - \eta\lambda) \quad \text{rồi} \quad w \leftarrow w - \eta\, \frac{\hat m}{\sqrt{\hat v} + \epsilon}$$

Mọi trọng số co lại cùng một tỉ lệ mỗi bước, bất kể gradient của chúng. AdamW là optimizer mặc định của gần như mọi LLM. Theo quy ước, weight decay thường **không** áp lên bias, các tham số của LayerNorm/RMSNorm và đôi khi cả embedding: kéo các hệ số khuếch đại của chuẩn hóa về 0 là vô nghĩa.

:::question adamw-order

## Lịch learning rate

Gần như không ai huấn luyện LLM với learning rate cố định. Lịch phổ biến nhất có hai pha:

- **Warmup**: tăng tuyến tính từ gần 0 lên giá trị đỉnh trong vài trăm tới vài nghìn bước đầu. Lúc đầu, các ước lượng $v$ của Adam chỉ dựa trên rất ít gradient nên nhiễu, các trọng số khởi tạo ngẫu nhiên tạo ra gradient lớn và vùng loss có thể rất sắc: một learning rate lớn ngay từ bước đầu dễ làm loss tăng vọt hay phân kỳ.
- **Decay theo cosine**: từ đỉnh giảm theo nửa chu kỳ cosine về một giá trị nhỏ (thường 10% đỉnh) ở cuối huấn luyện. Giảm learning rate thu nhỏ vùng dao động do nhiễu SGD và cho loss giảm thêm một đoạn đáng kể ở cuối.

$$\eta_t = \eta_\text{min} + \tfrac{1}{2}(\eta_\text{max} - \eta_\text{min})\left(1 + \cos\left(\pi \cdot \tfrac{t - t_\text{warmup}}{T - t_\text{warmup}}\right)\right)$$

Nhược điểm của cosine là phải biết trước tổng số bước $T$. Lịch **WSD** (warmup, stable, decay), dùng trong nhiều mô hình gần đây, giữ learning rate ở đỉnh trong phần lớn quá trình và chỉ giảm nhanh trong khoảng 10 tới 20% cuối, nên có thể tiếp tục huấn luyện từ một checkpoint ở pha ổn định.

## Gradient clipping

Một batch bất thường (một chuỗi lặp lại, một đoạn dữ liệu hỏng) hay một bước làm vùng loss trở nên sắc có thể tạo ra gradient lớn gấp nhiều lần bình thường, và một bước cập nhật với gradient đó có thể phá hỏng mô hình trong một bước. **Gradient clipping** theo chuẩn toàn cục: tính chuẩn L2 của **toàn bộ** gradient (mọi tham số gộp lại thành một vector), và nếu nó vượt ngưỡng $c$ thì nhân mọi gradient với $c / \|g\|$.

Cắt theo chuẩn toàn cục giữ nguyên **hướng** của gradient và chỉ rút ngắn độ dài; cắt từng tensor riêng hay từng phần tử thì đổi hướng. Ngưỡng 1,0 là phổ biến cho LLM. Chuẩn của gradient trước khi cắt là một trong những chỉ số đáng theo dõi nhất khi huấn luyện: các đỉnh nhọn của nó thường báo trước loss spike. Khi gradient ở bf16 hay fp16, tổng bình phương phải cộng trong float32 hay float64: fp16 tràn ở 65 504, còn bf16 không tràn nhưng chỉ có khoảng 2,4 chữ số thập phân, nên cộng hàng tỉ số hạng mất gần hết độ chính xác (mục 2.6).

:::question schedule-and-clipping

## Ghép lại: cấu hình của một LLM thật

Llama 2 (2023) công bố cấu hình huấn luyện: AdamW với $\beta_1 = 0{,}9$, $\beta_2 = 0{,}95$, $\epsilon = 10^{-5}$, weight decay 0,1, gradient clipping 1,0, warmup 2000 bước, rồi cosine giảm về 10% đỉnh; learning rate đỉnh $3 \times 10^{-4}$ cho các bản 7B và 13B, $1{,}5 \times 10^{-4}$ cho 34B và 70B. Mỗi con số giờ đều có lý do:

- $\beta_2 = 0{,}95$ thay vì 0,999 mặc định: $v$ "quên" nhanh hơn (cửa sổ khoảng 20 bước thay vì 1000), nên khi gradient đột ngột lớn lên, mẫu số theo kịp ngay và bước không bị phóng đại. Đây là một biện pháp chống loss spike.
- Learning rate nhỏ hơn cho mô hình lớn hơn: với Adam, mỗi trọng số đi một bước cỡ $\eta$, nên đầu ra của một lớp, tổng của $d_\text{in}$ số hạng, đổi một lượng tăng theo độ rộng $d_\text{in}$. Lớp càng rộng thì $\eta$ càng phải nhỏ; µP (Maximal Update Parametrization) biến lập luận này thành quy tắc learning rate tỉ lệ với $1/d_\text{in}$ cho các ma trận ẩn.
- Warmup, cosine, clipping: như các phần trên.

Một vòng lặp huấn luyện trong PyTorch ghép tất cả lại:

```python
optimizer = torch.optim.AdamW(param_groups, lr=3e-4, betas=(0.9, 0.95), eps=1e-5, weight_decay=0.1)
for step, batch in enumerate(loader):
    for group in optimizer.param_groups:
        group["lr"] = warmup_cosine_lr(step, peak_lr=3e-4, warmup_steps=2000, total_steps=total, min_lr=3e-5)
    optimizer.zero_grad(set_to_none=True)
    loss = model(batch).loss
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # log it
    optimizer.step()
```

Ở đó `param_groups` tách các tham số có và không có weight decay (phần AdamW).

## Bài tập

Bài tập viết lại các thành phần trên bằng NumPy: `SGD` với momentum heavy-ball, `AdamW` với bias correction và weight decay tách rời, `clip_grad_norm` theo chuẩn toàn cục, và `warmup_cosine_lr`. Test so quỹ đạo ba bước của SGD và AdamW với `torch.optim` tới sai số $10^{-9}$, kiểm tra bước đầu của Adam bằng đúng $\eta$ bất kể thang đo của gradient, kiểm tra weight decay thật sự tách rời, và đo rằng momentum hội tụ nhanh hơn ít nhất 4 lần trên một thung lũng có $\kappa = 100$.

:::exercise optimizers

## Tóm tắt

- Trên hàm bậc hai, độ cong lớn nhất giới hạn learning rate ở $2/\lambda_\text{max}$, còn số bước của gradient descent tăng tuyến tính theo $\kappa$. Momentum với tham số tối ưu đưa số bước về cỡ $\sqrt\kappa$.
- Nhiễu của gradient minibatch giảm theo $1/\sqrt{|B|}$, nên tăng batch có lợi tức giảm dần, và learning rate phải giảm về cuối.
- Adam cho mỗi tham số một bước cỡ $\eta$ bất kể thang đo của gradient. Nó không sửa được độ cong nằm chéo so với các trục tọa độ, và tốn thêm 8 byte mỗi tham số.
- AdamW áp weight decay thẳng lên trọng số. Warmup và clipping theo chuẩn toàn cục giúp tránh loss tăng vọt.
- Mục 5.2, bài 3 dùng các optimizer này trong huấn luyện thật.
