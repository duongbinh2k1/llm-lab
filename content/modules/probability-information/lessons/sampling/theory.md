# Lấy mẫu và Monte Carlo

Mỗi token một LLM sinh ra là một **mẫu** lấy từ phân phối categorical mà mô hình dự đoán (bài 1). Lấy mẫu còn xuất hiện ở khắp nơi khác: dropout, xáo trộn dữ liệu, khởi tạo trọng số, ước lượng một kỳ vọng mà không tính được chính xác, và cả một kỹ thuật tăng tốc suy luận quan trọng, **speculative decoding**, mà cốt lõi là một quy tắc lấy mẫu loại bỏ. Bài này trình bày các công cụ nền: ước lượng Monte Carlo và sai số của nó, lấy mẫu bằng nghịch đảo CDF, mẹo Gumbel-max, lấy mẫu loại bỏ, quy tắc chấp nhận của speculative decoding (kèm chứng minh nó không làm thay đổi phân phối đầu ra), importance sampling, và cách dùng seed. Các cách **biến đổi** phân phối trước khi lấy mẫu (temperature, top-k, top-p) thuộc về mục 8.8, bài 1. Bài tập cài đặt ba bộ lấy mẫu và kiểm chứng chúng bằng kiểm định thống kê.

## Monte Carlo

Rất nhiều đại lượng là một kỳ vọng $\mathbb{E}_{x \sim p}[f(x)]$ không tính được chính xác: loss trên toàn bộ phân phối dữ liệu, gradient đầy đủ, độ chính xác trên mọi câu hỏi có thể. **Ước lượng Monte Carlo** lấy $n$ mẫu độc lập và lấy trung bình:

$$\mathbb{E}_{x \sim p}[f(x)] \approx \frac{1}{n}\sum_{i=1}^n f(x_i), \qquad x_i \sim p$$

Theo bài 1, ước lượng này không chệch và có sai số chuẩn $\sigma_f / \sqrt{n}$, **bất kể số chiều** của $x$. Đó là lý do Monte Carlo thống trị trong không gian nhiều chiều, nơi các phương pháp lưới cần số điểm tăng theo lũy thừa của số chiều. Gradient của một minibatch là một ước lượng Monte Carlo của gradient đầy đủ (mục 2.2, bài 3); kết quả đánh giá trên một tập câu hỏi là một ước lượng Monte Carlo của độ chính xác thật.

Ví dụ kinh điển: ước lượng $\pi$ bằng tỉ lệ điểm ngẫu nhiên trong hình vuông đơn vị rơi vào góc phần tư hình tròn, nhân 4. Lặp 100 lần, sai số trung bình là 0,13 với 100 điểm, 0,012 với 10 000 điểm và 0,0012 với một triệu điểm: gấp 100 lần số mẫu chỉ được thêm một chữ số. Monte Carlo cho câu trả lời thô rất nhanh nhưng chính xác cao thì rất đắt; muốn tốt hơn phải giảm $\sigma_f$, chính là việc importance sampling làm ở cuối bài.

:::question monte-carlo-error

## Nghịch đảo CDF

Máy tính chỉ cho ta các số **đều** trên $[0, 1)$. Cách tổng quát nhất để biến chúng thành mẫu của một phân phối bất kỳ là **nghịch đảo CDF**: nếu $U$ đều trên $[0, 1)$ thì $X = F^{-1}(U)$ có CDF đúng bằng $F$, vì $P(F^{-1}(U) \le x) = P(U \le F(x)) = F(x)$.

**Liên tục.** Phân phối mũ có $F(x) = 1 - e^{-x}$, nên $X = -\ln(1 - U)$. Một triệu mẫu như vậy có trung bình 1,0016 và phương sai 1,0036, đúng với kỳ vọng và phương sai lý thuyết bằng 1.

**Rời rạc.** Với một phân phối categorical, CDF là tổng tích lũy $c_j = p_1 + \dots + p_j$, một hàm bậc thang. Lấy $u$ đều, chọn chỉ số **đầu tiên** có $c_j > u$: khoảng $[c_{j-1}, c_j)$ có độ dài đúng bằng $p_j$. Trong NumPy đó là `np.searchsorted(cdf, u, side="right")`, tìm nhị phân, $O(\log V)$ cho mỗi mẫu sau $O(V)$ để tính tổng tích lũy một lần. Lấy 100 000 mẫu từ một từ vựng 50 000 token mất khoảng 10 ms, ngang `rng.choice(V, p=p)`, vốn cũng làm đúng như vậy.

Ba chi tiết dễ sai:

- `side="right"`: một token xác suất 0 có $c_j = c_{j-1}$, nên khoảng của nó rỗng và nó không bao giờ được chọn. Với `side="left"`, $u = 0$ sẽ chọn một token xác suất 0 ở đầu.
- **Tổng không bằng 1.** Cộng 50 000 số float32 cho tổng 1,0000011; cộng mười lần 0,1 trong float64 cho 0,9999999999999999. Nhân $u$ với $c_V$ (thay vì giả sử tổng bằng 1) xử lý cả hai, và cho phép truyền vào trọng số chưa chuẩn hóa.
- **Phân phối nằm trên GPU.** `torch.multinomial(probs, 1)` làm đúng việc này cho từng hàng của một batch, không cần đưa xác suất về CPU.

:::question inverse-cdf

## Mẹo Gumbel-max

Mô hình cho ra logits, không phải xác suất. **Mẹo Gumbel-max** lấy mẫu từ $\text{softmax}(z)$ mà không cần tính softmax:

$$x = \arg\max_i \,(z_i + g_i), \qquad g_i = -\log(-\log u_i), \quad u_i \sim \text{Uniform}(0, 1) \text{ độc lập}$$

Các $g_i$ có **phân phối Gumbel**, và xác suất để $z_i + g_i$ là lớn nhất đúng bằng $e^{z_i} / \sum_k e^{z_k}$. Kiểm chứng với logits ứng với $(0{,}5; 0{,}3; 0{,}2)$: một triệu mẫu cho tần suất $(0{,}499; 0{,}301; 0{,}200)$. Ý nghĩa thực tế:

- **Ổn định với mọi logits.** Không có exp, nên logits cỡ 1000 không tràn số (cộng nhiễu trong float32: trong bf16 các số gần 1000 cách nhau 4 đơn vị, lớn hơn nhiễu Gumbel thường gặp), và một logit $-\infty$ (token bị che bởi mask) không bao giờ thắng. Cộng một hằng số vào mọi logit không đổi argmax, đúng như nó không đổi softmax.
- **Song song hoàn toàn**: một phép cộng nhiễu và một argmax, không có tổng tích lũy tuần tự. Nhiều triển khai suy luận lấy mẫu theo cách này.
- **Gumbel-top-k**: lấy $k$ chỉ số có $z_i + g_i$ lớn nhất cho $k$ mẫu **không hoàn lại**, đúng phân phối của việc rút lần lượt từng token rồi bỏ nó ra.
- Thay argmax bằng một softmax có nhiệt độ cho **Gumbel-softmax**, một xấp xỉ khả vi của việc lấy mẫu rời rạc, dùng khi cần lan truyền gradient qua một lựa chọn rời rạc.

Mỗi lần lấy mẫu cần $V$ số ngẫu nhiên thay vì một, nhưng với từ vựng cỡ trăm nghìn trên GPU, đó hiếm khi là nút thắt.

:::question gumbel

## Lấy mẫu loại bỏ

Khi lấy mẫu trực tiếp từ $p$ khó nhưng đánh giá được $p(x)$, và có một phân phối **đề xuất** $q$ dễ lấy mẫu với $p(x) \le M q(x)$ ở mọi nơi, **lấy mẫu loại bỏ** (rejection sampling) làm như sau: lấy $x \sim q$, lấy $u$ đều, **chấp nhận** $x$ nếu $u < p(x) / (M q(x))$, không thì thử lại. Các mẫu được chấp nhận có phân phối đúng bằng $p$, và tỉ lệ chấp nhận là $1/M$: $M$ càng sát thì càng ít lãng phí.

Ví dụ: lấy mẫu từ nửa phân phối chuẩn (giá trị tuyệt đối của một biến chuẩn) bằng đề xuất phân phối mũ, với $M = \sqrt{2e/\pi} \approx 1{,}315$. Một triệu đề xuất cho tỉ lệ chấp nhận 0,760 (lý thuyết $1/M = 0{,}760$) và phương sai mẫu 0,364 (lý thuyết $1 - 2/\pi = 0{,}363$).

## Speculative decoding

Sinh văn bản tự hồi quy bị giới hạn bởi băng thông bộ nhớ: mỗi token phải đọc toàn bộ trọng số của mô hình lớn (module `attention-kv-cache`, mục 17.1); mục 20.1 trình bày cả hệ thống speculative decoding. **Speculative decoding** dùng một mô hình **nháp** nhỏ $q$ đoán trước vài token, rồi mô hình lớn $p$ kiểm tra tất cả trong **một** lượt forward song song. Phần quan trọng về xác suất là quy tắc quyết định giữ token nháp nào, sao cho đầu ra có **đúng** phân phối của mô hình lớn, không phải một xấp xỉ.

Với token nháp $x \sim q$:

1. **Chấp nhận** $x$ với xác suất $\min\!\big(1, p(x) / q(x)\big)$.
2. Nếu từ chối, lấy một token mới từ **phần dư** $r(x) = \max\big(0, p(x) - q(x)\big) / Z$, với $Z$ là hằng số chuẩn hóa, và dừng lượt đoán này.

**Chứng minh đầu ra có phân phối $p$.** Xác suất một token nháp $x$ được lấy và chấp nhận là $q(x) \min(1, p(x)/q(x)) = \min(p(x), q(x))$. Tổng các số này là tỉ lệ chấp nhận $\beta = \sum_x \min(p(x), q(x))$. Vì $\sum_x p(x) = 1$, ta có $Z = \sum_x \max(0, p(x) - q(x)) = 1 - \beta$. Xác suất đầu ra là $x$:

$$\min(p, q) + (1 - \beta)\,\frac{\max(0, p - q)}{1 - \beta} = \min(p, q) + \max(0, p - q) = p(x)$$

Tỉ lệ chấp nhận $\beta = 1 - \text{TV}(p, q)$, với **khoảng cách biến phân toàn phần** $\text{TV}(p, q) = \frac{1}{2}\sum_x |p(x) - q(x)|$: mô hình nháp càng giống mô hình lớn, càng nhiều token được chấp nhận và càng nhanh. Ví dụ với $p = (0{,}5; 0{,}3; 0{,}2)$ và $q = (0{,}2; 0{,}3; 0{,}5)$: $\beta = 0{,}2 + 0{,}3 + 0{,}2 = 0{,}7$, và phần dư dồn hết vào token đầu, $(1; 0; 0)$, đúng chỗ mô hình nháp đánh giá thấp. Điều này khác lấy mẫu loại bỏ thông thường ở chỗ không cần hằng số $M$ và không bao giờ phải thử lại: mỗi bước cho ra đúng một token.

Trong thực tế mô hình nháp đoán $k$ token liên tiếp, và mô hình lớn tính $p$ cho cả $k + 1$ vị trí trong một lượt. Quy tắc trên được áp dụng **lần lượt** cho từng token nháp và dừng ở lần từ chối đầu tiên (token thay thế lấy từ phần dư tại đúng vị trí đó); nếu cả $k$ token đều được chấp nhận, lấy thêm một token **thưởng** từ $p$ ở vị trí $k + 1$. Nếu mỗi token được chấp nhận độc lập với xác suất $\beta$, số token sinh ra mỗi lượt của mô hình lớn có kỳ vọng $(1 - \beta^{k+1})/(1 - \beta)$: với $\beta = 0{,}7$ và $k = 4$ là khoảng 2,8 token thay vì 1.

:::question speculative-acceptance

:::question speculative-residual

## Importance sampling

Muốn ước lượng $\mathbb{E}_{x \sim p}[f(x)]$ nhưng lại lấy mẫu từ một phân phối khác $q$ (vì lấy mẫu từ $p$ khó, hay vì $q$ đặt mẫu vào đúng chỗ quan trọng), ta sửa lại bằng **trọng số quan trọng**:

$$\mathbb{E}_{x \sim p}[f(x)] = \mathbb{E}_{x \sim q}\!\left[\frac{p(x)}{q(x)} f(x)\right] \approx \frac{1}{n}\sum_i \frac{p(x_i)}{q(x_i)} f(x_i), \qquad x_i \sim q$$

đúng miễn là $q(x) > 0$ ở mọi nơi $p(x) f(x) \ne 0$.

**Dùng để giảm phương sai.** Ước lượng $P(X > 4)$ với $X$ chuẩn chuẩn tắc, giá trị thật $3{,}17 \times 10^{-5}$. Lấy 10 000 mẫu từ chính $p$: trung bình chỉ khoảng 0,3 mẫu rơi vào vùng đó, nên 71% số lần ước lượng bằng 0, và độ lệch chuẩn qua 200 lần lặp là $5{,}4 \times 10^{-5}$, lớn hơn cả giá trị cần ước lượng. Lấy mẫu từ $q = \mathcal{N}(4, 1)$ rồi nhân trọng số: độ lệch chuẩn $6{,}8 \times 10^{-7}$, nhỏ hơn **80 lần**, tức tương đương khoảng 6000 lần số mẫu.

**Dùng để sửa sai lệch phân phối.** Trong học tăng cường cho LLM, dữ liệu được sinh bởi chính sách cũ $\pi_\text{old}$ nhưng ta tối ưu chính sách mới $\pi_\theta$. PPO và các biến thể nhân advantage với tỉ số $\pi_\theta(y) / \pi_\text{old}(y)$, đúng là một trọng số quan trọng, rồi **cắt** tỉ số đó vào khoảng $[1 - \epsilon, 1 + \epsilon]$ (mục 9.3, bài 2). Lý do phải cắt là điểm yếu chính của importance sampling: khi $p$ và $q$ khác nhau nhiều, một vài trọng số rất lớn chi phối toàn bộ ước lượng, và phương sai bùng nổ.

:::question importance-sampling

## Seed và tính tái lập

Số "ngẫu nhiên" trên máy tính là **giả ngẫu nhiên**: một dãy xác định hoàn toàn bởi trạng thái ban đầu, **seed**. Cùng seed cho cùng dãy, điều cho phép tái lập một thí nghiệm, gỡ lỗi một lần chạy hỏng, và so sánh hai cấu hình trên cùng nhiễu.

- **Truyền generator, đừng dùng trạng thái toàn cục.** `rng = np.random.default_rng(seed)` rồi truyền `rng` vào mọi hàm cần ngẫu nhiên. Các hàm `np.random.random(...)` dùng chung một trạng thái toàn cục cho cả chương trình, nên chỉ cần thêm một lời gọi ở đâu đó là mọi số phía sau thay đổi. Trong PyTorch, `torch.Generator` đóng vai trò tương tự, và `torch.manual_seed` đặt seed toàn cục cho CPU và mọi GPU.
- **Mỗi worker một luồng riêng.** Các worker của `DataLoader` hay các tiến trình phân tán phải có luồng ngẫu nhiên khác nhau, không thì chúng sinh ra đúng cùng một dãy (cùng augmentation, cùng dropout mask). `DataLoader` tự đặt seed khác nhau cho torch, `random` và NumPy toàn cục ở mỗi worker; cái bẫy còn lại là một generator tạo trong `__init__` của dataset, được `fork` sao chép nguyên trạng thái vào mọi worker (tạo nó trong `worker_init_fn` thay vào đó). `np.random.SeedSequence(seed).spawn(n)` tạo ra $n$ seed độc lập từ một seed gốc, mỗi cái truyền vào `np.random.default_rng` để có một generator.
- **Một seed không đủ để tái lập trên GPU.** Phép cộng số thực không kết hợp (mục 2.6), và nhiều kernel GPU (phép cộng nguyên tử trong `scatter_add`, một số thuật toán tích chập của cuDNN) cộng theo thứ tự khác nhau ở mỗi lần chạy. `torch.use_deterministic_algorithms(True)` buộc dùng các thuật toán xác định (trên CUDA còn cần biến môi trường `CUBLAS_WORKSPACE_CONFIG=:4096:8`, không thì báo lỗi), với cái giá về tốc độ. Kích thước batch khác nhau khi phục vụ suy luận cũng đổi thứ tự cộng, nên cùng một prompt với temperature 0 vẫn có thể cho kết quả khác nhau tùy những yêu cầu khác đang chạy cùng batch.
- **Báo cáo qua nhiều seed.** Một kết quả trên một seed có thể là may mắn; chạy vài seed và báo cáo trung bình kèm độ lệch chuẩn (bài 1).

:::question seeds

## Bài tập

Bài tập cài đặt ba bộ lấy mẫu vector hóa: `sample_categorical` bằng nghịch đảo CDF (đúng cả với trọng số chưa chuẩn hóa, token xác suất 0 ở đầu hay cuối, và CDF float32 làm tròn), `gumbel_max` lấy mẫu thẳng từ logits cỡ 1000 và tôn trọng mask $-\infty$, và `speculative_accept` theo quy tắc ở trên. Test kiểm định chi bình phương các tần suất với seed cố định, kiểm tra tỉ lệ chấp nhận bằng $\sum \min(p, q)$ trên các cặp phân phối ngẫu nhiên, và dùng một generator giả trả về đúng 0 để kiểm tra các biên của khoảng $[0, 1)$.

:::exercise samplers

## Tóm tắt

- Sai số Monte Carlo là $\sigma_f/\sqrt{n}$, bất kể số chiều. Muốn chính xác hơn nhiều thì giảm $\sigma_f$, vì thêm mẫu rất đắt.
- Nghịch đảo CDF cần một số ngẫu nhiên mỗi mẫu. Gumbel-max lấy mẫu thẳng từ logits, không cần softmax, nhưng cần $V$ số.
- Quy tắc chấp nhận kèm phần dư của speculative decoding giữ đúng phân phối của mô hình lớn. Mô hình nháp càng giống mô hình lớn thì càng nhanh.
- Importance sampling sửa sai lệch phân phối bằng trọng số $p/q$, nhưng phương sai bùng nổ khi $p$ và $q$ khác nhau nhiều.
- Seed chưa đủ để tái lập trên GPU. Mục 8.8, bài 1 biến đổi phân phối trước khi lấy mẫu; mục 20.1 dựng cả hệ thống speculative decoding.
