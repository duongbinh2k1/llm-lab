# Ước lượng, MLE và làm trơn

Bài trước dùng các phân phối như thể ta biết tham số của chúng. Trong thực tế ta chỉ có dữ liệu, và phải **ước lượng** tham số từ đó. Nguyên tắc ước lượng chi phối gần như toàn bộ học máy là **ước lượng hợp lý cực đại** (maximum likelihood estimation, MLE): chọn tham số làm cho dữ liệu đã quan sát có xác suất cao nhất. Huấn luyện một LLM bằng cross-entropy loss chính là MLE, chỉ khác là tham số là hàng tỉ trọng số của một mạng nơ-ron. Bài này đi từ các khái niệm cơ bản (độ chệch, phương sai) tới MLE cho các phân phối của bài 1, cho thấy MLE **quá khớp** thế nào trên một mô hình bigram thật, rồi sửa nó bằng **MAP** và làm trơn, và kết thúc bằng kỷ luật chọn siêu tham số. Bài tập là mô hình bigram MLE với làm trơn add-k, chọn trên tập validation.

## Ước lượng, độ chệch và phương sai

Giả sử dữ liệu $x_1, \dots, x_n$ được lấy độc lập từ một phân phối có tham số $\theta$ chưa biết. Một **ước lượng** (estimator) $\hat\theta$ là một hàm của dữ liệu: trung bình mẫu, tỉ lệ câu trả lời đúng, ma trận đếm chuẩn hóa. Vì dữ liệu ngẫu nhiên, $\hat\theta$ cũng là một biến ngẫu nhiên, và có thể đo chất lượng của nó:

- **Độ chệch** (bias): $\mathbb{E}[\hat\theta] - \theta$. Ước lượng **không chệch** khi trung bình qua mọi bộ dữ liệu có thể, nó đúng bằng $\theta$.
- **Phương sai**: $\text{Var}(\hat\theta)$, độ dao động giữa các bộ dữ liệu.
- **Sai số bình phương trung bình** gộp cả hai: $\mathbb{E}[(\hat\theta - \theta)^2] = \text{bias}^2 + \text{Var}(\hat\theta)$.

Trung bình mẫu là ước lượng không chệch của kỳ vọng, với phương sai $\sigma^2 / n$ (bài 1). Phương sai mẫu thì có bẫy: $\frac{1}{n}\sum_i (x_i - \bar x)^2$ **chệch**, có kỳ vọng $\frac{n-1}{n}\sigma^2$, vì $\bar x$ được chọn để gần dữ liệu nhất nên độ lệch tới $\bar x$ nhỏ hơn độ lệch tới kỳ vọng thật. Đo trên 200 000 mẫu cỡ $n = 5$ từ phân phối chuẩn chuẩn tắc: trung bình của ước lượng chia cho $n$ là 0,80, chia cho $n - 1$ là 1,00. Chia cho $n - 1$ gọi là **hiệu chỉnh Bessel**: `np.var(x, ddof=1)`, `torch.var` (mặc định `correction=1`). LayerNorm thì dùng phương sai chia cho $n$: với $n$ là hàng nghìn chiều ẩn, khác biệt không đáng kể.

Độ chệch không phải lúc nào cũng xấu. Một ước lượng hơi chệch nhưng phương sai nhỏ hơn nhiều có thể có sai số tổng thấp hơn: đó là **đánh đổi độ chệch và phương sai** (bias–variance trade-off), và là lý do của mọi kỹ thuật điều chuẩn ở phần sau.

:::question sample-variance-bias

## Hàm hợp lý và MLE

Với một mô hình $p(x \mid \theta)$ và dữ liệu độc lập, **hàm hợp lý** (likelihood) là xác suất của dữ liệu, xem như hàm của $\theta$:

$$\mathcal{L}(\theta) = \prod_{i=1}^n p(x_i \mid \theta), \qquad \log \mathcal{L}(\theta) = \sum_{i=1}^n \log p(x_i \mid \theta)$$

Likelihood không phải phân phối của $\theta$ (nó không cần tích phân bằng 1 theo $\theta$); nó chỉ đo "tham số này giải thích dữ liệu tốt tới đâu". **MLE** chọn $\hat\theta = \arg\max_\theta \log \mathcal{L}(\theta)$. Luôn làm việc với log-likelihood: tích thành tổng (bài 1), cực đại không đổi vì log tăng đơn điệu, và đạo hàm dễ hơn nhiều.

**Bernoulli.** Quan sát $k$ lần thành công trong $n$ lần thử. $\log \mathcal{L}(p) = k \log p + (n - k)\log(1 - p)$. Đặt đạo hàm bằng 0: $k/p - (n-k)/(1-p) = 0$, nên $\hat p = k / n$. MLE là tỉ lệ quan sát được, đúng như trực giác.

**Gaussian.** Với $x_i \sim \mathcal{N}(\mu, \sigma^2)$:

$$\log \mathcal{L}(\mu, \sigma^2) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i (x_i - \mu)^2$$

Cực đại theo $\mu$ là cực tiểu tổng bình phương sai số, cho $\hat\mu = \bar x$; theo $\sigma^2$ cho $\hat\sigma^2 = \frac{1}{n}\sum_i (x_i - \bar x)^2$, đúng là ước lượng **chệch** ở trên. MLE không bảo đảm không chệch. Còn một hệ quả lớn hơn: **cực tiểu sai số bình phương chính là MLE dưới giả thiết nhiễu Gaussian**. Hồi quy tuyến tính với MSE loss là MLE.

**Categorical.** Quan sát $N$ giá trị trên $V$ loại, loại $j$ xuất hiện $c_j$ lần. $\log \mathcal{L}(p) = \sum_j c_j \log p_j$, cực đại với ràng buộc $\sum_j p_j = 1$ (dùng nhân tử Lagrange) cho

$$\hat p_j = \frac{c_j}{N}$$

Đếm rồi chuẩn hóa. Một **mô hình bigram** là một phân phối categorical cho mỗi token đứng trước: $\hat p(b \mid a) = c(a, b) / c(a)$, tức chuẩn hóa từng hàng của ma trận đếm cặp. Đó là bài tập.

MLE có những tính chất tốt khi dữ liệu nhiều: nó **nhất quán** (tiến tới tham số thật khi $n \to \infty$) và có phương sai nhỏ nhất có thể về mặt tiệm cận. Sinh dữ liệu từ một chuỗi Markov 20 trạng thái đã biết rồi ước lượng ma trận chuyển bằng MLE, sai số trung bình trên mỗi phần tử là 0,0195 với 1000 token, 0,0061 với 10 000, 0,0018 với 100 000 và 0,0006 với một triệu: giảm khoảng $\sqrt{10}$ lần mỗi khi dữ liệu tăng 10 lần, đúng như bài 1 dự đoán.

:::question categorical-mle

:::question bigram-counts

## Huấn luyện một mô hình ngôn ngữ là MLE

Một mô hình ngôn ngữ nơ-ron tham số hóa $p_\theta(x_t \mid x_{<t})$ bằng một mạng. Theo quy tắc chuỗi (bài 1), log-likelihood của một kho văn bản là

$$\log \mathcal{L}(\theta) = \sum_\text{chuỗi} \sum_t \log p_\theta(x_t \mid x_{<t})$$

Cực đại nó tương đương với cực tiểu **trung bình log-likelihood âm** (negative log-likelihood, NLL) trên mỗi token:

$$\text{NLL}(\theta) = -\frac{1}{T}\sum_t \log p_\theta(x_t \mid x_{<t})$$

và đó chính xác là **cross-entropy loss** mà `F.cross_entropy(logits, targets)` tính (mục 2.2, bài 2). Bài 3 giải thích vì sao đại lượng này mang tên cross-entropy. Lấy trung bình thay vì tổng chỉ chia loss cho một hằng số, không đổi nghiệm, nhưng giữ thang đo của loss và gradient không phụ thuộc kích thước batch (đổi batch thì vẫn phải chỉnh learning rate theo các quy tắc ở mục 2.2, bài 3, nhưng gradient không phình ra theo số token).

Khác biệt duy nhất so với mô hình bigram là **cách tham số hóa**. Mô hình bigram có một tham số riêng cho mỗi cặp $(a, b)$, $V^2$ tham số độc lập: với $V = 128\,000$ là 16 tỉ ô, gần như tất cả không bao giờ được quan sát. Mạng nơ-ron **chia sẻ** tham số: các token có embedding gần nhau nhận dự đoán gần nhau, nên những gì học được từ một ngữ cảnh khái quát sang ngữ cảnh tương tự chưa từng thấy. Nhưng mục tiêu vẫn là MLE, và các vấn đề của MLE (quá khớp, xác suất cực đoan) vẫn còn đó.

:::question mle-and-loss

## MLE quá khớp

MLE gán xác suất **0** cho mọi thứ chưa từng thấy. Với một mô hình bigram mức ký tự, huấn luyện trên 90% bộ tài liệu thiết kế của chính Lab (`docs/` tại thời điểm viết: khoảng 92 000 ký tự để huấn luyện, 10 000 ký tự để validation, 194 ký tự khác nhau) và đánh giá trên 10% còn lại: chỉ 3241 trong 37 636 cặp có thể xảy ra từng xuất hiện, và **1,0%** số bước chuyển trong tập validation là các cặp chưa từng thấy. Chỉ một bước chuyển xác suất 0 là đủ làm NLL bằng $+\infty$: theo MLE, văn bản mới là **không thể xảy ra**.

Đó là dạng cực đoan của **quá khớp** (overfitting): mô hình khớp hoàn hảo với dữ liệu huấn luyện (MLE là tốt nhất có thể trên chính dữ liệu đó) nhưng tệ trên dữ liệu mới. Quy tắc không có ngoại lệ: **luôn đánh giá trên dữ liệu giữ lại** (held-out), không bao giờ trên dữ liệu đã dùng để ước lượng.

## MAP và làm trơn

Cách sửa là thêm **niềm tin tiên nghiệm** (prior) $p(\theta)$ về tham số, và cực đại xác suất hậu nghiệm thay vì likelihood. Theo Bayes (bài 1):

$$\hat\theta_\text{MAP} = \arg\max_\theta \big[\log p(\text{dữ liệu} \mid \theta) + \log p(\theta)\big]$$

Đây là **MAP** (maximum a posteriori). Số hạng $\log p(\theta)$ kéo tham số về những giá trị mà ta tin là hợp lý trước khi thấy dữ liệu, và ảnh hưởng của nó giảm dần khi dữ liệu tăng.

**Làm trơn add-k.** Với phân phối categorical, prior tự nhiên là phân phối **Dirichlet**. Cộng $k$ vào mọi ô đếm trước khi chuẩn hóa,

$$\hat p_j = \frac{c_j + k}{N + kV}$$

là kỳ vọng hậu nghiệm dưới prior Dirichlet với tham số $k$ (và là MAP dưới prior Dirichlet với tham số $k + 1$). Phân phối Dirichlet$(\alpha)$ là một phân phối trên chính các vector xác suất, với mật độ $\propto \prod_j p_j^{\alpha - 1}$. Nhân với likelihood $\prod_j p_j^{c_j}$ cho hậu nghiệm $\propto \prod_j p_j^{c_j + \alpha - 1}$, lại là một Dirichlet (prior **liên hợp** với categorical), có kỳ vọng $(c_j + \alpha)/(N + V\alpha)$ và mode $(c_j + \alpha - 1)/(N + V(\alpha - 1))$: $\alpha$ đóng vai trò số đếm giả cộng vào mọi ô. $k = 1$ là làm trơn Laplace. Mọi xác suất giờ dương, và các sự kiện hiếm được kéo về phía phân phối đều. Đo trên cùng mô hình bigram:

| $k$ | 0 | 0,001 | 0,01 | 0,1 | 0,5 | 1 | 5 |
|---|---|---|---|---|---|---|---|
| NLL huấn luyện (nat/ký tự) | 2,722 | 2,722 | 2,725 | 2,750 | 2,828 | 2,898 | 3,205 |
| NLL validation (nat/ký tự) | $\infty$ | 2,831 | 2,811 | 2,810 | 2,869 | 2,931 | 3,223 |

Hai đường cong kể đúng câu chuyện độ chệch và phương sai: NLL huấn luyện tăng đều khi $k$ tăng (thêm độ chệch về phía phân phối đều), còn NLL validation giảm rồi tăng, tốt nhất quanh $k$ từ 0,01 tới 0,1. Làm trơn Laplace ($k = 1$), lựa chọn "mặc định" trong sách giáo khoa, kém hơn rõ rệt với 194 ký tự. Để so sánh: phân phối đều cho $\ln 194 = 5{,}27$, mô hình unigram (tần suất ký tự, bỏ qua ngữ cảnh) cho 3,82, và một ký tự ngữ cảnh đã kéo xuống 2,81.

**Weight decay là MAP.** Với một prior Gaussian $\theta \sim \mathcal{N}(0, \sigma^2 I)$, $\log p(\theta) = -\|\theta\|^2 / (2\sigma^2) + \text{hằng số}$: MAP chính là cực tiểu loss cộng điều chuẩn L2. Với SGD, L2 tương đương weight decay (mục 2.2, bài 3); prior càng hẹp (σ nhỏ) thì decay càng mạnh: với loss trung bình trên $N$ token, chia mục tiêu MAP cho $N$ cho hệ số $\lambda = 1/(N\sigma^2)$ trước $\tfrac{\lambda}{2}\|\theta\|^2$, nên càng nhiều dữ liệu thì prior càng ít ảnh hưởng. Prior Laplace cho điều chuẩn L1, đẩy nhiều tham số về đúng 0. Các kỹ thuật khác như dropout, dừng sớm, hay **label smoothing** (bài 3) cũng chống quá khớp, dù không phải lúc nào cũng viết được dưới dạng một prior gọn gàng.

:::question regularization-as-prior

## Chọn siêu tham số: train, validation, test

$k$ trong add-k, hệ số weight decay hay learning rate là các **siêu tham số**: chúng không được học từ dữ liệu huấn luyện, vì trên dữ liệu huấn luyện thì $k = 0$ luôn tốt nhất (bảng trên). Quy trình chuẩn chia dữ liệu làm ba phần:

- **Train**: ước lượng tham số (đếm, hay chạy gradient descent).
- **Validation**: so các lựa chọn siêu tham số và chọn cái tốt nhất, theo dõi để dừng sớm.
- **Test**: đo kết quả cuối cùng **một lần**, sau khi mọi lựa chọn đã xong.

Chọn siêu tham số trên tập test làm con số cuối cùng lạc quan một cách có hệ thống: lấy cái tốt nhất trong nhiều lựa chọn có nhiễu là đã chọn cả may mắn (bài 1: hai mô hình giống nhau chênh từ 2 điểm trở lên trong 34% số lần). Với LLM, có thêm một dạng rò rỉ khó chịu hơn: **nhiễm bẩn** (contamination), khi câu hỏi của benchmark xuất hiện trong dữ liệu huấn luyện lấy từ internet. Mô hình khi đó có thể "nhớ" đáp án, và điểm benchmark không còn đo khả năng khái quát.

Khi dữ liệu ít, **bootstrap** cho biết độ bất định của một con số bất kỳ (NLL, độ chính xác, một hiệu số) mà không cần công thức: lấy mẫu lại có hoàn lại $n$ phần tử từ chính tập đánh giá, tính lại con số đó vài nghìn lần, và lấy khoảng giữa 2,5% và 97,5% của các kết quả làm khoảng tin cậy 95%.

:::question validation-protocol

## Bài tập

Bài tập dựng mô hình bigram: `count_bigrams` đếm các cặp bằng một phép `np.bincount` (test đếm 2 triệu token và so thời gian với chính `np.bincount` trong cùng lần chạy), `fit_bigram` với làm trơn add-k và các hàng chưa từng thấy thành phân phối đều, `nll_per_token` trả về $\infty$ đúng lúc mà không phát cảnh báo, và `choose_smoothing` chọn $k$ trên tập validation. Test sinh dữ liệu từ một chuỗi Markov đã biết, nên kiểm tra được rằng MLE khôi phục đúng xác suất chuyển, rằng mô hình thật có NLL thấp nhất trên dữ liệu giữ lại, và rằng $k$ được chọn tránh cả 0 lẫn các giá trị quá lớn.

:::exercise bigram-mle

## Tóm tắt

- MLE chọn tham số làm dữ liệu đã thấy có xác suất cao nhất. Với mô hình ngôn ngữ, đó là cực tiểu NLL trung bình mỗi token.
- MLE gán xác suất 0 cho điều chưa từng thấy, nên một bước chuyển lạ đủ làm NLL bằng $+\infty$. Luôn đánh giá trên dữ liệu giữ lại.
- Prior kéo ước lượng khỏi các giá trị cực đoan: thêm độ chệch để giảm phương sai, và ảnh hưởng của nó nhỏ dần khi dữ liệu tăng.
- Chọn siêu tham số trên validation và giữ test cho cuối cùng: lấy kết quả tốt nhất trong nhiều lựa chọn có nhiễu là chọn cả may mắn.
- Bài 3 giải thích vì sao NLL này mang tên cross-entropy.
