# Hồi quy logistic và softmax

Bài trước dự đoán một số thực. Bài này dự đoán **xác suất** của một lớp: câu trả lời đúng hay sai, văn bản có độc hại không, token tiếp theo là gì. Hồi quy logistic (hai lớp) và softmax regression (nhiều lớp) là nền của phần huấn luyện LLM: lớp cuối của một mô hình ngôn ngữ, `lm_head` cộng softmax và cross-entropy, **chính là** một softmax regression trên hidden state cuối. Reward model trong RLHF là một hồi quy logistic trên hiệu hai điểm số. Hiểu kỹ mô hình nhỏ này nghĩa là hiểu gradient của loss LLM, vì sao loss phải tính từ logits, và vì sao trọng số phình ra khi dữ liệu dễ.

## Từ đường thẳng tới xác suất

Ta muốn $P(y = 1 \mid x)$ với $y \in \{0, 1\}$. Một tổ hợp tuyến tính $z = x^\top w + b$ có thể là bất kỳ số thực nào, còn xác suất phải nằm trong $(0, 1)$. Hồi quy logistic nối hai thứ bằng hàm **sigmoid**:

$$P(y = 1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}, \qquad z = x^\top w + b.$$

$z$ gọi là **logit**. Đảo ngược sigmoid cho thấy $z$ là gì:

$$z = \log \frac{p}{1 - p},$$

**log-odds**: logarit của tỉ số odds "khả năng xảy ra so với không xảy ra". Vậy hồi quy logistic là hồi quy tuyến tính **trên thang log-odds**. Hệ quả cho việc đọc hệ số: tăng $x_j$ một đơn vị (các đặc trưng khác giữ nguyên) cộng $w_j$ vào log-odds, tức **nhân odds với $e^{w_j}$**. Hệ số 0,69 nghĩa là odds gấp đôi ($e^{0{,}69} \approx 2$). Nhưng xác suất thì không thay đổi một lượng cố định: từ 50 % odds gấp đôi thành 67 %, còn từ 95 % thì thành 97,4 %. Ảnh hưởng lên xác suất lớn nhất quanh 50 % và nhỏ dần ở hai đầu.

**Biên quyết định** $\{x : P(y=1 \mid x) = 0{,}5\}$ là $\{x : x^\top w + b = 0\}$, một siêu phẳng. Hồi quy logistic là bộ phân loại tuyến tính; nó tách được hai lớp bằng một đường cong chỉ khi ta đưa đặc trưng phi tuyến vào (như bài trước), và đó chính là việc các lớp trước của một mạng nơ-ron làm cho lớp cuối.

Vài tính chất của sigmoid dùng liên tục: $\sigma(-z) = 1 - \sigma(z)$, $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ (lớn nhất bằng 0,25 tại $z = 0$, tiến về 0 ở hai đầu), và $\log \sigma(z) = -\log(1 + e^{-z})$.

## Hàm mất mát: cross-entropy, không phải MSE

Mô hình cho mỗi quan sát một phân phối Bernoulli với tham số $p_i = \sigma(z_i)$. Log-likelihood âm, chia cho $n$, là **binary cross-entropy** (BCE):

$$L(w, b) = -\frac{1}{n}\sum_{i=1}^n \big[ y_i \log p_i + (1 - y_i)\log(1 - p_i) \big].$$

Đây là MLE, cùng nguyên lý như bình phương tối thiểu dưới nhiễu chuẩn (mục 2.3, bài 2): chọn tham số làm dữ liệu quan sát được có xác suất cao nhất. Đạo hàm theo logit rất gọn:

$$\frac{\partial L_i}{\partial z_i} = p_i - y_i, \qquad \nabla_w L = \frac{1}{n} X^\top (p - y), \qquad \frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i).$$

Cùng hình dạng như gradient của hồi quy tuyến tính, $X^\top(\hat y - y)$: "đặc trưng nhân sai số". Đây không phải trùng hợp: cả hai là **mô hình tuyến tính tổng quát** (GLM) với hàm liên kết chính tắc của phân phối tương ứng (chuẩn cho hồi quy, Bernoulli cho logistic, Poisson cho đếm), và mọi GLM chính tắc đều có gradient dạng này.

Tại nghiệm, gradient theo $b$ bằng 0 cho $\frac{1}{n}\sum p_i = \frac{1}{n}\sum y_i$: **trung bình xác suất dự đoán bằng đúng tỉ lệ lớp dương** trên tập huấn luyện. Đó là một dạng hiệu chuẩn (calibration) mà hồi quy logistic có tự động.

**Vì sao không dùng MSE** $(\sigma(z) - y)^2$? Gradient của nó theo $z$ là $2(p - y)\,p(1 - p)$, có thêm thừa số $p(1-p)$. Khi mô hình sai một cách tự tin, ví dụ $y = 1$ nhưng $z = -10$ ($p = 4{,}5 \cdot 10^{-5}$), gradient MSE chỉ khoảng $-9 \cdot 10^{-5}$: sai càng nặng thì học càng chậm. Gradient BCE là $p - y \approx -1$, lớn đúng lúc cần. MSE qua sigmoid cũng không lồi theo $w$, còn BCE thì lồi: Hessian của nó là

$$\nabla^2 L = \frac{1}{n} X^\top S X, \qquad S = \text{diag}\big(p_i(1 - p_i)\big),$$

nửa xác định dương. Mọi cực tiểu địa phương là toàn cục, và Newton hội tụ rất nhanh.

:::question mse-vs-bce

## Tính loss ổn định: luôn đi từ logits

Công thức BCE ở trên, viết thẳng ra code, hỏng ở logit lớn. Với $z = 40$, float64 làm tròn $\sigma(40) = 1 - 4 \cdot 10^{-18}$ thành **đúng 1,0**, và nếu $y = 0$ thì $\log(1 - p) = \log 0 = -\infty$: loss vô cùng, gradient NaN, cả lần huấn luyện hỏng vì một mẫu. Với $z = -800$, $e^{800}$ tràn thành vô cùng ngay ở bước tính sigmoid. Đo trên năm logit $(-800, -40, 0, 40, 800)$ với nhãn $(1, 1, 0, 0, 0)$: công thức ngây thơ cho $(\infty, 40, 0{,}69, \infty, \infty)$, trong khi giá trị đúng là $(800, 40, 0{,}69, 40, 800)$.

Cách chữa là viết loss trực tiếp theo $z$. Vì $\log p = -\log(1 + e^{-z})$ và $\log(1 - p) = -\log(1 + e^{z})$, với $y \in \{0, 1\}$:

$$\ell(z, y) = \log(1 + e^{z}) - y z = \operatorname{softplus}(z) - yz.$$

`softplus` tính ổn định bằng $\max(z, 0) + \log(1 + e^{-|z|})$ (NumPy: `np.logaddexp(0, z)`, PyTorch: `F.softplus`): số mũ luôn không dương, không bao giờ tràn, và `log1p` giữ độ chính xác khi $e^{-|z|}$ nhỏ. Phép trừ $-yz$ cũng phải sắp xếp cho đúng: với $y = 1$ và $z = 50$, tính $\operatorname{softplus}(50) - 50$ là trừ hai số cỡ 50 để được $2 \cdot 10^{-22}$, và float64 cho ra đúng 0 (sai 100 %); ở $z = 20$ chỉ còn đúng 6–7 trong khoảng 16 chữ số. Viết $\max(z, 0) - yz + \log(1 + e^{-|z|})$ thì hai số lớn triệt tiêu đúng ($50 - 50 = 0$) trước khi cộng phần nhỏ. Sigmoid cũng tính theo dấu: $1/(1 + e^{-z})$ khi $z \ge 0$, $e^{z}/(1 + e^{z})$ khi $z < 0$.

Đây là lý do PyTorch có `BCEWithLogitsLoss` và `F.cross_entropy` nhận **logits** chứ không nhận xác suất, và vì sao không bao giờ nên gọi `sigmoid` rồi `BCELoss`. Bài học tổng quát (mục 2.6, bài 3 đã gặp với softmax): giữ đại lượng ở dạng log càng lâu càng tốt, và để hàm loss gộp phép biến đổi phi tuyến với logarit.

:::question stable-bce

## Huấn luyện: gradient descent và Newton

Không có công thức đóng cho nghiệm ($p$ phụ thuộc phi tuyến vào $w$), nên phải lặp. Gradient descent dùng được ngay với gradient ở trên. Nhưng với số đặc trưng vừa phải (vài trăm trở xuống), **phương pháp Newton** hiệu quả hơn hẳn: tại mỗi bước, xấp xỉ loss bằng parabol bậc hai theo Hessian $H$ và nhảy thẳng tới đỉnh parabol,

$$w \leftarrow w - H^{-1} \nabla L.$$

Với logistic, mỗi bước Newton tương đương giải một bài bình phương tối thiểu có trọng số $S$, nên trong thống kê nó có tên **IRLS** (iteratively reweighted least squares); `statsmodels` và hàm `glm` của R dùng đúng cách này. Gần nghiệm, Newton hội tụ **bậc hai**: số chữ số đúng gần như nhân đôi mỗi bước. Đo trên 500 điểm, 3 đặc trưng: Newton tới gradient $10^{-8}$ trong **5 bước**; gradient descent với learning rate 1 cần **314 bước**. Mỗi bước Newton đắt hơn ($O(np^2 + p^3)$ để tạo và giải hệ với $H$, so với $O(np)$), nên khi $p$ lên tới hàng triệu như trong mạng nơ-ron, chỉ còn các phương pháp bậc một.

Newton thuần túy có thể vượt quá khi xuất phát xa nghiệm. Bản an toàn thêm **line search lùi** (backtracking): thử bước đầy đủ, nếu loss tăng thì chia đôi bước cho tới khi loss không tăng. Bài tập cài đặt đúng cách này.

:::question newton-steps

## Dữ liệu tách được: khi trọng số phình ra vô hạn

Nếu một siêu phẳng tách **hoàn toàn** hai lớp, MLE không tồn tại. Gọi $w$ là hướng tách; nhân $w$ với $c$ càng lớn, mọi $p_i$ càng gần đúng nhãn của nó, và loss càng gần 0 mà không bao giờ chạm tới. Thuật toán cứ thế đẩy $\lVert w \rVert$ lên mãi. Đo trên 100 điểm hai chiều tách được bởi đường $x_1 + x_2 = 0$: Newton không regularization tự "hội tụ" sau 20 bước, với gradient dưới $10^{-8}$ nhưng $\lVert w \rVert \approx 540$. Kết quả báo là hội tụ, mà các hệ số vô nghĩa: mọi xác suất dự đoán gần như là 0 hay 1 (logit nhỏ nhất có trị tuyệt đối 11,7), và một điểm mới hơi lệch phía sẽ bị đoán sai với độ tự tin 100 %.

Thêm phạt L2 $\frac{\lambda}{2}\lVert w \rVert^2$ (bài 3) làm bài toán lồi chặt và có nghiệm hữu hạn. Trên cùng dữ liệu, $\lVert w \rVert$ theo $\lambda$:

| $\lambda$ | $10^{-1}$ | $10^{-2}$ | $10^{-3}$ | $10^{-4}$ |
|---|---|---|---|---|
| $\lVert w \rVert$ | 1,41 | 3,69 | 8,72 | 20,3 |

$\lambda$ càng nhỏ, mô hình càng tự tin. Hiện tượng này không chỉ có ở dữ liệu đồ chơi: với nhiều đặc trưng ($p$ gần $n$, như linear probe trên hidden state 4096 chiều với vài nghìn mẫu), dữ liệu gần như luôn tách được. Trong mạng nơ-ron, logits lớn dần khi huấn luyện lâu trên dữ liệu dễ là cùng cơ chế, và weight decay, label smoothing (mục 2.3, bài 3) hay z-loss (phạt $(\log \sum_k e^{z_k})^2$, như trong PaLM) là các cách kìm nó lại.

Một hệ quả của gradient descent trên dữ liệu tách được, không regularization: hướng của $w$ (tính cả hệ số chặn) hội tụ về **siêu phẳng lề cực đại** (max-margin, như SVM), dù độ lớn tăng mãi. Đây là một ví dụ của **implicit bias**: thuật toán tối ưu tự chọn một nghiệm cụ thể trong vô số nghiệm, một chủ đề lớn khi giải thích vì sao mạng quá nhiều tham số vẫn tổng quát hóa được.

:::question separable-data

## Nhiều lớp: softmax regression

Với $K$ lớp, mỗi lớp có một vector trọng số; xếp thành ma trận $W$ cỡ $p \times K$ (cộng một hàng hệ số chặn). Logits $z = W^\top x + b \in \mathbb{R}^K$, và

$$P(y = k \mid x) = \operatorname{softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}.$$

Loss là cross-entropy với nhãn one-hot $Y$: $L = -\frac{1}{n}\sum_i \log P(y_i \mid x_i)$, và gradient theo logits là **$P - Y$** (mục 2.2, bài 2 đã chứng minh), nên

$$\nabla_W L = \frac{1}{n} X^\top (P - Y).$$

Vẫn là "đặc trưng nhân sai số". Tính $\log \operatorname{softmax}$ ổn định bằng cách trừ cực đại mỗi hàng trước khi lấy mũ (mục 2.6, bài 3): $\log \operatorname{softmax}(z)_k = (z_k - m) - \log \sum_j e^{z_j - m}$ với $m = \max_j z_j$.

**Không định danh được.** Cộng cùng một vector $c$ vào mọi cột của $W$ không đổi softmax (mọi logit tăng cùng $c^\top x$). Mô hình có $K$ vector nhưng chỉ $K - 1$ "bậc tự do" thật; với $K = 2$, softmax regression đúng bằng logistic với $w = w_1 - w_0$. Không regularization, nghiệm không duy nhất.

L2 chọn được các hàng trọng số duy nhất, có $\sum_k W_{jk} = 0$ mỗi hàng; hàng hệ số chặn không bị phạt nên vẫn chỉ xác định tới một hằng số cộng chung, trừ khi cố định hệ số chặn của một lớp (thường là lớp 0) bằng 0. Gradient descent từ $W = 0$ cũng tự ở lại trên mặt phẳng đó, vì mỗi hàng của $P - Y$ có tổng bằng 0.

**Một-đấu-tất-cả** (one-vs-rest): huấn luyện $K$ hồi quy logistic độc lập, mỗi cái tách một lớp khỏi phần còn lại, và chọn lớp có điểm cao nhất. Đơn giản, song song được, nhưng các xác suất không cộng lại bằng 1 và không được huấn luyện cùng nhau; softmax là lựa chọn mặc định khi các lớp loại trừ nhau.

:::question softmax-facts

## Xác suất, ngưỡng và lớp mất cân bằng

Hồi quy logistic cho xác suất; quyết định cần một **ngưỡng**. Ngưỡng 0,5 chỉ tối ưu khi hai loại sai có giá như nhau. Bộ lọc nội dung độc hại, nơi bỏ sót đắt hơn chặn nhầm, cần ngưỡng thấp hơn; chọn ngưỡng theo chi phí và theo các metric của mục 4.2, bài 2, không phải theo mặc định.

Khi lớp dương hiếm (1 % dữ liệu), người ta hay lấy mẫu lại cho cân bằng. Hồi quy logistic xử lý việc này sạch: lấy thêm mẫu dương $k$ lần chỉ làm **hệ số chặn** tăng $\log k$, các hệ số khác (về kỳ vọng) không đổi. Muốn xác suất trên phân phối thật, trừ $\log k$ khỏi hệ số chặn. Quên bước này, mô hình báo xác suất dương cao gấp nhiều lần thực tế.

Xác suất từ một mô hình đúng dạng thường được hiệu chuẩn tốt, nhưng từ mạng nơ-ron thì thường quá tự tin. **Temperature scaling** chữa việc đó bằng chính hồi quy logistic: giữ nguyên mô hình, học một số $T$ trên tập validation sao cho $\operatorname{softmax}(z / T)$ có cross-entropy nhỏ nhất. Đó là softmax regression với đúng một tham số.

:::question odds-update

## Trong hệ thống LLM

- **`lm_head` là softmax regression.** Llama 3 8B có hidden state 4096 chiều và từ vựng 128 256 token: `lm_head` là ma trận $4096 \times 128\,256$, 525 triệu tham số, và loss huấn luyện là cross-entropy của softmax regression trên hidden state cuối. Gradient theo logits là $P - Y$, đúng công thức ở trên; mọi gradient chảy ngược vào mạng đều bắt đầu từ đó. Vì $K$ khổng lồ, chỉ riêng ma trận logits cho một batch 8192 token đã là $8192 \times 128\,256 \times 4$ byte $\approx 4{,}2$ GB ở float32, lý do các thư viện tính cross-entropy theo từng khối mà không tạo ra toàn bộ logits.
- **Reward model là hồi quy logistic trên hiệu điểm** (mục 9.3, bài 2; DPO ở bài 3). Với một cặp phản hồi mà con người chọn $y_w$ hơn $y_l$, mô hình Bradley–Terry đặt $P(y_w \succ y_l) = \sigma(r(y_w) - r(y_l))$, và loss là $-\log \sigma(r(y_w) - r(y_l))$: BCE với logit là hiệu hai điểm số, nhãn luôn bằng 1. DPO dùng đúng loss đó, với "điểm số" là $\beta \log(\pi_\theta(y \mid x)/\pi_{\text{ref}}(y \mid x))$: log-tỉ số xác suất giữa mô hình đang huấn luyện và mô hình tham chiếu, nhân với hệ số $\beta$.
- **Linear probe phân loại** là hồi quy logistic (hay softmax) trên hidden state đóng băng, gần như luôn cần L2 vì lý do ở mục dữ liệu tách được.
- **Bộ phân loại chất lượng dữ liệu** để lọc dữ liệu tiền huấn luyện thường là hồi quy logistic trên đặc trưng n-gram hay embedding: rẻ, chạy được trên hàng tỉ tài liệu, và điểm số của nó có nghĩa xác suất.

:::question llm-match

## Bài tập

Bài tập cài đặt từ đầu, chỉ với NumPy:

- `sigmoid` và `bce_with_logits` ổn định với mọi logit, không có cảnh báo tràn số.
- `loss_grad_hess` và `fit_logistic`: Newton có line search lùi, L2 không phạt hệ số chặn.
- `softmax_loss_grad` và `fit_softmax`: gradient descent cho nhiều lớp.

Test so nghiệm với một optimizer tổng quát của SciPy, kiểm gradient softmax bằng sai phân hữu hạn, và kiểm rằng hai lớp thì softmax trùng logistic.

:::exercise logistic

## Tóm tắt

- Hồi quy logistic là hồi quy tuyến tính trên log-odds: tăng $x_j$ một đơn vị nhân odds với $e^{w_j}$, còn xác suất đổi bao nhiêu thì tùy điểm xuất phát.
- Gradient của cross-entropy theo logit là xác suất dự đoán trừ nhãn. Luôn tính loss từ logits: đi qua xác suất thì logit lớn làm loss thành vô cùng.
- Dữ liệu tách được hoàn toàn thì trọng số phình ra mãi, dù thuật toán có thể báo đã hội tụ. Phạt L2 cho nghiệm hữu hạn.
- Ngưỡng chọn theo chi phí; nếu đã lấy thêm mẫu dương $k$ lần thì trừ $\log k$ khỏi hệ số chặn.
- `lm_head` là softmax regression trên hidden state cuối; reward model là logistic trên hiệu điểm (mục 9.3, bài 2).
