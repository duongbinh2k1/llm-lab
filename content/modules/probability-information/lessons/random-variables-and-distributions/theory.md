# Biến ngẫu nhiên, phân phối và luật số lớn

Một mô hình ngôn ngữ không dự đoán "token tiếp theo"; nó dự đoán một **phân phối xác suất** trên cả từ vựng, rồi một bộ lấy mẫu chọn token từ phân phối đó. Huấn luyện là làm cho phân phối đó gán xác suất cao cho văn bản thật (bài 2 và 3), sinh văn bản là lấy mẫu từ nó (bài 4), và đánh giá mô hình là ước lượng một con số từ một mẫu hữu hạn câu hỏi, với sai số mà rất nhiều bảng xếp hạng bỏ qua. Bài này xây nền cho cả module: biến ngẫu nhiên và phân phối, kỳ vọng và phương sai (và vì sao attention chia cho $\sqrt{d}$), xác suất có điều kiện và quy tắc chuỗi (chính là cách một LLM phân tích xác suất của một câu), vì sao luôn làm việc với log-xác suất, luật số lớn và định lý giới hạn trung tâm, và cách tính trung bình, phương sai trên một luồng dữ liệu mà không mất chữ số. Bài tập là bộ thống kê theo luồng có thể gộp từ nhiều worker.

## Biến ngẫu nhiên và phân phối

Một **biến ngẫu nhiên** $X$ là một đại lượng có giá trị phụ thuộc vào kết quả của một phép thử ngẫu nhiên: token tiếp theo mà mô hình sinh ra, độ chính xác đo được trên một tập câu hỏi chọn ngẫu nhiên, một trọng số vừa được khởi tạo. **Phân phối** của $X$ cho biết mỗi giá trị (hay mỗi khoảng giá trị) có xác suất bao nhiêu.

- Biến **rời rạc** có **hàm khối xác suất** (PMF) $p(x) = P(X = x)$, với $p(x) \ge 0$ và $\sum_x p(x) = 1$. Token tiếp theo là một biến rời rạc trên $V$ giá trị.
- Biến **liên tục** có **hàm mật độ** (PDF) $p(x)$, với $P(a \le X \le b) = \int_a^b p(x)\,dx$. Mật độ có thể lớn hơn 1 (chỉ tích phân của nó bằng 1), và xác suất của đúng một giá trị là 0.
- **Hàm phân phối tích lũy** (CDF) $F(x) = P(X \le x)$ dùng được cho cả hai loại, và là công cụ chính để lấy mẫu (bài 4).

**Đầu ra của một LLM là một phân phối categorical.** Lớp cuối cho ra một vector **logits** $z \in \mathbb{R}^V$, với $V = 128\,256$ ở Llama 3. Softmax (mục 2.6) biến nó thành một PMF: $p_i = e^{z_i} / \sum_k e^{z_k}$, mọi $p_i > 0$ và tổng bằng 1. Logits chỉ xác định tới một hằng số cộng: cộng cùng một số vào mọi logit không đổi phân phối, đó là lý do trừ max trước khi tính exp không làm sai kết quả. Hiệu $z_i - z_j$ là log của tỉ số xác suất $\log(p_i / p_j)$.

## Kỳ vọng và phương sai

**Kỳ vọng** (giá trị trung bình) của $X$ là trung bình các giá trị có trọng số theo xác suất:

$$\mathbb{E}[X] = \sum_x x\,p(x) \qquad \text{hay} \qquad \mathbb{E}[X] = \int x\,p(x)\,dx$$

Tính chất quan trọng nhất là **tuyến tính**: $\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$, **luôn** đúng, kể cả khi $X$ và $Y$ phụ thuộc nhau. Hàm mất mát huấn luyện là kỳ vọng của loss trên phân phối dữ liệu; gradient của một minibatch là ước lượng không chệch của gradient đầy đủ chính nhờ tính tuyến tính (mục 2.2, bài 3).

**Phương sai** đo độ phân tán quanh kỳ vọng, và **độ lệch chuẩn** $\sigma = \sqrt{\text{Var}}$ có cùng đơn vị với $X$:

$$\text{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big] = \mathbb{E}[X^2] - \mathbb{E}[X]^2$$

Các quy tắc: $\text{Var}(aX + b) = a^2\,\text{Var}(X)$, và với $X$, $Y$ **độc lập**, $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y)$. Không độc lập thì phải cộng thêm $2\,\text{Cov}(X, Y)$, với **hiệp phương sai** $\text{Cov}(X, Y) = \mathbb{E}[(X - \mathbb{E}X)(Y - \mathbb{E}Y)]$.

**Vì sao attention chia cho $\sqrt{d}$.** Lấy $q, k \in \mathbb{R}^d$ với các thành phần độc lập, trung bình 0, phương sai 1. Tích vô hướng $q \cdot k = \sum_{i=1}^d q_i k_i$ là tổng của $d$ số hạng độc lập, mỗi số hạng có phương sai $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$, nên $\text{Var}(q \cdot k) = d$. Đo trên 20 000 cặp vector: phương sai 63,7 với $d = 64$ và 4083 với $d = 4096$; chia cho $\sqrt{d}$ đưa cả hai về khoảng 1,00. Không chia, với $d = 128$ các điểm attention có độ lệch chuẩn khoảng 11, softmax gần như dồn hết xác suất vào một token và gradient qua nó gần bằng 0 (bão hòa, mục 2.2, bài 1). Cùng lập luận giải thích vì sao trọng số của một lớp tuyến tính được khởi tạo với phương sai cỡ $1/d_\text{in}$ (Xavier, Kaiming): mỗi đầu ra là tổng của $d_\text{in}$ số hạng, nên phương sai của từng trọng số phải nhỏ đi $d_\text{in}$ lần để activation không phình ra qua từng lớp.

:::question variance-of-dot

:::question expectation-rules

## Các phân phối hay gặp

| Phân phối | Giá trị | Tham số | Kỳ vọng | Phương sai | Gặp ở đâu |
|---|---|---|---|---|---|
| Bernoulli | $\{0, 1\}$ | $p$ | $p$ | $p(1-p)$ | trả lời đúng/sai một câu hỏi |
| Binomial | $\{0, \dots, n\}$ | $n$, $p$ | $np$ | $np(1-p)$ | số câu đúng trên $n$ câu |
| Categorical | $\{1, \dots, V\}$ | $p_1, \dots, p_V$ | | | token tiếp theo |
| Uniform liên tục | $[a, b]$ | $a$, $b$ | $(a+b)/2$ | $(b-a)^2/12$ | nguồn ngẫu nhiên cơ bản để lấy mẫu |
| Chuẩn (Gaussian) | $\mathbb{R}$ | $\mu$, $\sigma^2$ | $\mu$ | $\sigma^2$ | khởi tạo trọng số, nhiễu, giới hạn của tổng |

Mật độ của phân phối chuẩn là $p(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)$. Quy tắc 68–95–99,7: khoảng $\mu \pm \sigma$ chứa 68% xác suất, $\mu \pm 2\sigma$ (chính xác hơn là $\pm 1{,}96\sigma$) chứa 95%, $\mu \pm 3\sigma$ chứa 99,7%. Phân phối chuẩn xuất hiện khắp nơi vì định lý giới hạn trung tâm (phần sau): tổng của nhiều đại lượng độc lập nhỏ thường gần chuẩn (khi mỗi đại lượng có phương sai hữu hạn và không đại lượng nào áp đảo phần còn lại).

Tần suất token trong văn bản thật thì ngược hẳn: một số ít token rất phổ biến chiếm phần lớn văn bản, còn đa số token hiếm, gần đúng theo **luật Zipf** (tần suất của từ đứng thứ $r$ tỉ lệ với $1/r$). Hệ quả thực tế: phần lớn các hàng của ma trận embedding hiếm khi nhận gradient, và một tập đánh giá nhỏ gần như không thấy các token hiếm.

:::question distributions

## Xác suất có điều kiện, quy tắc chuỗi và Bayes

**Xác suất đồng thời** $p(x, y)$ là xác suất để cả hai cùng xảy ra. **Phân phối biên** có được bằng cách cộng qua biến kia: $p(x) = \sum_y p(x, y)$. **Xác suất có điều kiện** là xác suất của $y$ khi đã biết $x$:

$$p(y \mid x) = \frac{p(x, y)}{p(x)}$$

$X$ và $Y$ **độc lập** khi $p(x, y) = p(x)\,p(y)$, tức biết $x$ không thay đổi gì về $y$.

**Quy tắc chuỗi của xác suất** viết lại định nghĩa trên thành $p(x, y) = p(x)\,p(y \mid x)$, và áp dụng lặp lại cho một dãy:

$$p(x_1, x_2, \dots, x_n) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots p(x_n \mid x_1, \dots, x_{n-1}) = \prod_{t=1}^n p(x_t \mid x_{<t})$$

Đẳng thức này đúng với **mọi** phân phối, không cần giả thiết gì. Đó chính là cách một mô hình ngôn ngữ **tự hồi quy** (autoregressive) biểu diễn xác suất của cả một văn bản: nó chỉ cần học một hàm $p(x_t \mid x_{<t})$, phân phối của token tiếp theo khi biết mọi token trước đó, và mask nhân quả của attention (mục 8.3–8.6) bảo đảm token $t$ không nhìn thấy các token sau nó. Huấn luyện trên một chuỗi $n$ token cho $n$ bài toán dự đoán cùng lúc, mỗi vị trí một bài.

**Định lý Bayes** đảo chiều điều kiện:

$$p(y \mid x) = \frac{p(x \mid y)\,p(y)}{p(x)}$$

Ví dụ kinh điển cho thấy trực giác dễ sai thế nào: một bộ lọc phát hiện tài liệu độc hại đúng 99% với tài liệu độc hại và báo nhầm 1% với tài liệu sạch. Nếu chỉ 1% tài liệu thật sự độc hại, thì trong 10 000 tài liệu có 100 tài liệu độc hại (99 bị bắt) và 9900 tài liệu sạch (99 bị báo nhầm): một tài liệu bị gắn cờ chỉ có 50% khả năng thật sự độc hại. Tỉ lệ nền $p(y)$ quan trọng không kém độ chính xác của bộ lọc, điều cần nhớ mỗi khi lọc dữ liệu huấn luyện hay đọc kết quả của một bộ phân loại trên dữ liệu mất cân bằng.

:::question bayes

:::question chain-rule-of-probability

## Luôn làm việc với log-xác suất

Theo quy tắc chuỗi, xác suất của một văn bản là tích của hàng nghìn xác suất nhỏ hơn 1, và tích đó rơi ra ngoài khoảng biểu diễn được của số thực rất nhanh. Số float64 dương nhỏ nhất là khoảng $5 \times 10^{-324}$ (mục 2.6): $0{,}1^{1000}$ ra đúng 0, và trong float32 chỉ cần $0{,}1^{46}$. Đo trên 2000 xác suất token lấy ngẫu nhiên trong khoảng $[0{,}05; 0{,}5]$: tích bằng 0, còn tổng các log bằng $-2872{,}3$, một số hoàn toàn bình thường.

Vì vậy mọi thứ trong mô hình ngôn ngữ được tính bằng **log-xác suất**:

- Tích thành tổng: $\log p(x_{1:n}) = \sum_t \log p(x_t \mid x_{<t})$.
- Softmax được tính dưới dạng `log_softmax`: $\log p_i = z_i - \text{logsumexp}(z)$, với `logsumexp` trừ max trước (mục 2.6).
- Cộng xác suất (ví dụ xác suất của một chuỗi ký tự là tổng qua mọi cách tách nó thành token, hay tổng qua các câu trả lời tương đương) dùng `logsumexp`: $\log(p + q) = \text{logsumexp}(\log p, \log q)$.

Loss huấn luyện là **trung bình** của $-\log p(x_t \mid x_{<t})$ qua các token, một số cỡ vài đơn vị, chứ không phải xác suất của cả chuỗi. Bài 3 giải thích đại lượng đó (cross-entropy) và vì sao $e^\text{loss}$ (perplexity) dễ đọc hơn.

:::question log-space

## Luật số lớn và định lý giới hạn trung tâm

Ta hiếm khi biết phân phối thật; ta có một **mẫu** $x_1, \dots, x_n$ và tính **trung bình mẫu** $\bar x = \frac{1}{n}\sum_i x_i$. Hai định lý cho biết nó tốt tới đâu, với các mẫu độc lập cùng phân phối (i.i.d.):

- **Luật số lớn**: $\bar x$ tiến tới $\mathbb{E}[X]$ khi $n \to \infty$.
- **Định lý giới hạn trung tâm** (CLT): với $n$ đủ lớn, $\bar x$ có phân phối gần chuẩn quanh $\mathbb{E}[X]$, với độ lệch chuẩn $\sigma / \sqrt{n}$, gọi là **sai số chuẩn** (standard error). Điều này đúng **bất kể** phân phối của từng $x_i$ (miễn là phương sai hữu hạn).

Từ quy tắc cộng phương sai: $\text{Var}(\bar x) = \frac{1}{n^2} \cdot n\sigma^2 = \sigma^2 / n$. Muốn sai số nhỏ đi 10 lần thì cần gấp **100** lần số mẫu. Đo bằng cách ước lượng kỳ vọng của phân phối mũ (kỳ vọng 1, độ lệch chuẩn 1), lặp 200 lần cho mỗi $n$:

| $n$ | 10 | 100 | 1 000 | 10 000 | 100 000 |
|---|---|---|---|---|---|
| Sai số trung bình $\lvert \bar x - 1 \rvert$ | 0,259 | 0,082 | 0,028 | 0,0080 | 0,0025 |
| $\sigma / \sqrt{n}$ | 0,316 | 0,100 | 0,032 | 0,0100 | 0,0032 |

Sai số đo được bằng khoảng 0,8 lần $\sigma/\sqrt{n}$, đúng như dự đoán: với một phân phối chuẩn, trị tuyệt đối trung bình bằng $\sqrt{2/\pi} \approx 0{,}80$ lần độ lệch chuẩn. Phân phối mũ rất lệch, nhưng trung bình của nó vẫn gần chuẩn. Một minh họa khác của CLT: tổng của 12 số ngẫu nhiên đều trên $[0, 1]$, trừ 6, có kỳ vọng 0, phương sai $12 \cdot \tfrac{1}{12} = 1$; trên một triệu mẫu, 4,9% rơi ra ngoài $\pm 1{,}96$, sát con số 5% của phân phối chuẩn.

**Khoảng tin cậy.** Từ CLT, khoảng $\bar x \pm 1{,}96\, s / \sqrt{n}$ (với $s$ là độ lệch chuẩn mẫu) chứa giá trị thật khoảng 95% số lần ta lặp lại thí nghiệm. Độ lệch chuẩn **mẫu** chia cho $n - 1$ thay vì $n$ (hiệu chỉnh Bessel, bài 2 giải thích), khác biệt chỉ đáng kể với $n$ nhỏ.

## Sai số của một kết quả đánh giá

Đây là ứng dụng thực tế nhất của bài. Độ chính xác của một mô hình trên một benchmark $n$ câu hỏi là trung bình của $n$ biến Bernoulli, nên theo CLT nó có sai số chuẩn

$$\text{SE} = \sqrt{\frac{p(1 - p)}{n}}$$

Với $p = 0{,}7$ và $n = 1000$: SE $= 1{,}45$ điểm phần trăm. Mô phỏng 10 000 lần một mô hình có độ chính xác thật 70% làm 1000 câu: độ lệch chuẩn đo được 1,46 điểm, và 95% kết quả nằm giữa 67,1% và 72,8%. Hai mô hình **giống hệt nhau** về độ chính xác thật, đánh giá trên hai tập 1000 câu, chênh nhau từ 2 điểm trở lên trong **34%** số lần (một triệu cặp mô phỏng).

Hệ quả cho việc đọc bảng xếp hạng và báo cáo thí nghiệm:

- Hai mô hình đo trên hai tập 1000 câu khác nhau mà chênh 1 điểm thì chưa phân biệt được với **nhiễu**. Luôn báo cáo kèm khoảng tin cậy.
- So hai mô hình trên **cùng** một tập câu hỏi thì nên dùng so sánh cặp (paired): nhìn vào hiệu trên từng câu, vì nhiều câu cả hai cùng đúng hay cùng sai; phương sai của hiệu nhỏ hơn nhiều so với cộng hai phương sai riêng.
- Với generation có lấy mẫu, mỗi lần chạy lại cho kết quả khác: chạy nhiều seed và lấy trung bình là thêm mẫu, sai số giảm theo $1/\sqrt{\text{số lần}}$.

:::question eval-std-error

## Thống kê theo luồng

Nhiều khi ta không thể giữ cả dữ liệu trong bộ nhớ: theo dõi trung bình và phương sai của loss, của độ lớn activation hay của độ dài phản hồi trong suốt quá trình huấn luyện, hay tính chúng trên một tập dữ liệu nhiều terabyte. Công thức $\text{Var} = \mathbb{E}[X^2] - \mathbb{E}[X]^2$ cho phép cộng dồn $\sum x$ và $\sum x^2$ trong một lượt, nhưng nó là hiệu của hai số lớn gần bằng nhau, và **mất hết chữ số** khi dữ liệu nằm xa 0 (mục 2.6). Đo trên 100 000 số có phương sai 1 quanh $10^9$ trong float64: công thức đó cho **384** thay vì 1,0003; quanh $10^4$ trong float32 cho **16** thay vì 1,005.

**Thuật toán Welford** cập nhật trung bình và $M_2 = \sum (x_i - \bar x)^2$ từng phần tử một, không bao giờ trừ hai số lớn:

$$n \leftarrow n + 1, \quad \delta = x - \bar x, \quad \bar x \leftarrow \bar x + \delta / n, \quad M_2 \leftarrow M_2 + \delta\,(x - \bar x)$$

và phương sai là $M_2 / n$ (hay $M_2 / (n - 1)$ cho phương sai mẫu). Phiên bản **gộp** (Chan và cộng sự) kết hợp hai bộ thống kê rời nhau $(n_a, \bar x_a, M_{2,a})$ và $(n_b, \bar x_b, M_{2,b})$:

$$n = n_a + n_b, \quad \delta = \bar x_b - \bar x_a, \quad \bar x = \bar x_a + \delta\,\frac{n_b}{n}, \quad M_2 = M_{2,a} + M_{2,b} + \delta^2\,\frac{n_a n_b}{n}$$

Số hạng cuối là phần phương sai đến từ việc hai nhóm có trung bình khác nhau. Phép gộp này cho phép: xử lý dữ liệu theo từng batch (tính thống kê của batch bằng NumPy, rồi gộp), tính trên nhiều worker hay nhiều GPU rồi gộp kết quả (như khi đồng bộ thống kê của BatchNorm, hay tổng hợp số liệu đánh giá), và gộp theo cây thay vì tuần tự. Phép gộp có tính kết hợp, nên thứ tự không quan trọng (chỉ khác ở mức sai số làm tròn).

## Bài tập

Bài tập cài đặt `RunningStats` bất biến với `update` theo từng batch, `merge` theo công thức trên, `variance` với `ddof`, và một khoảng tin cậy 95% cho trung bình. Test so với NumPy, đưa vào các số quanh $10^9$ (công thức ngây thơ sai hoàn toàn) và dữ liệu float32 quanh $10^6$ (phải cộng dồn trong float64), kiểm tra gộp theo hai thứ tự, và chạy 2000 thí nghiệm để kiểm tra khoảng tin cậy thật sự chứa giá trị đúng khoảng 95% số lần.

:::exercise running-stats

## Tóm tắt

- Kỳ vọng luôn tuyến tính; phương sai cộng được khi các biến độc lập. Vì vậy tích vô hướng của hai vector $d$ chiều có phương sai tăng theo $d$, và attention chia cho $\sqrt{d}$.
- Xác suất của một văn bản là tích các dự đoán token tiếp theo; tính bằng tổng log, vì tích tràn dưới về 0.
- Sai số chuẩn là $\sigma/\sqrt{n}$: giảm sai số 10 lần cần gấp 100 lần số mẫu. Điểm benchmark cũng vậy, nên báo cáo kèm khoảng tin cậy.
- Tính phương sai theo luồng bằng Welford, gộp các phần bằng công thức của Chan; $\mathbb{E}[X^2] - \mathbb{E}[X]^2$ mất hết chữ số khi dữ liệu nằm xa 0.
- Mục 3.2, bài 3 dùng lại công thức gộp khi đọc log theo chunk.
