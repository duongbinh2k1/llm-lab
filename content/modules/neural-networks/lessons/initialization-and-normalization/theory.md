# Khởi tạo và chuẩn hóa

Bài 1 thấy rằng một MLP biểu diễn được gần như mọi hàm, nhưng gradient descent không phải lúc nào cũng tìm ra nó. Bài này xử lý hai nguyên nhân phổ biến nhất khiến một mạng sâu không học: tín hiệu (activation ở forward, gradient ở backward) **co lại về 0 hay phình ra vô cùng** khi đi qua nhiều lớp.

Mục 2.2, bài 1 đã gọi tên hiện tượng đó (vanishing và exploding gradient) và liệt kê các cách chữa; ở đây ta tính chính xác nó xảy ra thế nào, rồi dùng hai công cụ: **khởi tạo** (initialization) đúng thang đo để tín hiệu giữ nguyên độ lớn lúc bắt đầu, và **chuẩn hóa** (normalization) để giữ nó như vậy trong suốt quá trình huấn luyện. Cùng với kết nối **residual**, đây là ba thành phần cho phép huấn luyện các mạng hàng chục, hàng trăm lớp.

Bài tập cài đặt các lược đồ khởi tạo theo đúng quy ước của `torch.nn.init`, và BatchNorm, LayerNorm, RMSNorm với backward viết tay, khớp với PyTorch.

## Phương sai qua một lớp tuyến tính

Xét một thành phần đầu ra của lớp tuyến tính, $z_i = \sum_{j=1}^{n_\text{in}} W_{ij} x_j$ (bỏ bias, thường khởi tạo bằng 0), với $n_\text{in}$ là **fan-in**, số đầu vào của mỗi unit. Giả sử các $W_{ij}$ độc lập, trung bình 0, phương sai $\operatorname{Var}(W)$, và độc lập với $x$. Khi đó mỗi số hạng có trung bình 0 và các số hạng không tương quan, nên phương sai của tổng là tổng các phương sai:

$$\operatorname{Var}(z_i) = n_\text{in}\, \operatorname{Var}(W)\, \mathbb{E}[x_j^2]$$

Đây là cùng lập luận với việc attention chia cho $\sqrt{d}$ (mục 2.3, bài 1). Chú ý số hạng cuối là **mô-men bậc hai** $\mathbb{E}[x^2]$, không phải phương sai của $x$: sau ReLU, $x$ không có trung bình 0. Ví dụ: $n_\text{in} = 512$, trọng số có độ lệch chuẩn 0,05 và $\mathbb{E}[x^2] = 1$ cho $\operatorname{Var}(z) = 512 \cdot 0{,}0025 = 1{,}28$.

Qua một ReLU, nếu $z$ đối xứng quanh 0 thì đúng một nửa khối lượng xác suất bị cắt về 0, và nửa còn lại giữ nguyên bình phương: $\mathbb{E}[\text{ReLU}(z)^2] = \tfrac{1}{2}\operatorname{Var}(z)$. Ghép lại, mô-men bậc hai của activation sau mỗi lớp nhân với

$$r = \tfrac{1}{2}\, n_\text{in} \operatorname{Var}(W)$$

Sau $L$ lớp nó nhân với $r^L$: $r < 1$ thì tín hiệu tắt theo hàm mũ, $r > 1$ thì nổ. Với ví dụ trên, $r = 0{,}64$, căn bậc hai là 0,8, và sau 50 lớp RMS (căn của trung bình bình phương) của activation chỉ còn $0{,}8^{50} \approx 1{,}4 \times 10^{-5}$ lần ban đầu.

## Khởi tạo He và Xavier

Chọn $\operatorname{Var}(W)$ sao cho $r = 1$ cho **khởi tạo He** (Kaiming; He và cộng sự, 2015):

$$\operatorname{Var}(W) = \frac{2}{n_\text{in}}$$

Với hàm kích hoạt tuyến tính hay tanh (gần tuyến tính quanh 0), không có hệ số $\tfrac{1}{2}$ của ReLU, và điều kiện cho forward là $\operatorname{Var}(W) = 1/n_\text{in}$ (khởi tạo LeCun). Ở backward, gradient theo đầu vào là $W^\top$ nhân gradient theo đầu ra, nên cùng lập luận cho điều kiện $\operatorname{Var}(W) = 1/n_\text{out}$, với $n_\text{out}$ (fan-out) là số đầu ra. **Khởi tạo Xavier** (Glorot và Bengio, 2010) lấy trung bình điều hòa của hai điều kiện: $\operatorname{Var}(W) = 2/(n_\text{in} + n_\text{out})$. Khi $n_\text{in} = n_\text{out}$, Xavier trùng LeCun.

PyTorch viết các lược đồ này dưới dạng một hệ số **gain** nhân với độ lệch chuẩn cơ sở: `kaiming_normal_` có độ lệch chuẩn $\text{gain}/\sqrt{n_\text{in}}$ với gain $\sqrt 2$ cho ReLU, `xavier_normal_` có $\text{gain} \cdot \sqrt{2/(n_\text{in} + n_\text{out})}$ (gain 5/3 cho tanh). Bản phân phối đều $U(-b, b)$ có phương sai $b^2/3$, nên cùng độ lệch chuẩn thì $b = \sqrt{3} \cdot \text{std}$. Trọng số được lưu theo dạng `(out_features, in_features)`.

:::question he-std

Thí nghiệm: 50 lớp tuyến tính $512 \times 512$ chồng lên nhau, đầu vào chuẩn tắc 1 000 hàng, đo RMS của activation sau lớp 1, 10 và 50:

| Khởi tạo | std của $W$ | ReLU: lớp 1 / 10 / 50 | tanh: lớp 1 / 10 / 50 |
|---|---|---|---|
| hằng số 0,01 | 0,01 | 0,16 / $1{,}5 \times 10^{-8}$ / $2 \times 10^{-40}$ | 0,22 / $3{,}3 \times 10^{-7}$ / $6 \times 10^{-33}$ |
| hằng số 0,05 | 0,05 | 0,80 / 0,145 / $1{,}9 \times 10^{-5}$ | 0,66 / 0,36 / 0,35 |
| LeCun = Xavier | $\sqrt{1/512}$ | 0,71 / 0,042 / $3{,}9 \times 10^{-8}$ | 0,63 / 0,23 / 0,11 |
| He | $\sqrt{2/512}$ | 1,00 / 1,35 / 1,31 | 0,72 / 0,56 / 0,56 |

Với ReLU, chỉ He giữ được tín hiệu; LeCun mất nửa mô-men bậc hai mỗi lớp, nên RMS nhân $1/\sqrt 2$ mỗi lớp: $2^{-25} \approx 3 \times 10^{-8}$ sau 50 lớp, khớp với số đo. He không giữ chính xác 1 vì độ rộng hữu hạn: mỗi lớp nhân thêm một hệ số ngẫu nhiên gần 1, và tích của 50 hệ số như vậy trôi đi một chút.

Với tanh, tín hiệu nhỏ đi chậm hơn, nhưng LeCun vẫn tắt dần (0,11 sau 50 lớp) vì tanh co mọi giá trị khác 0; gain 5/3 mà `calculate_gain("tanh")` trả về bù cho phần co đó (cùng chồng lớp với std $\tfrac{5}{3}/\sqrt{512}$ giữ RMS ở 0,65 sau 50 lớp). Hằng số 0,01, nhỏ hơn $1/\sqrt{512} \approx 0{,}044$ bốn lần, vẫn làm tín hiệu tắt sau vài lớp.

**Bẫy mặc định.** `nn.Linear` của PyTorch khởi tạo bằng `kaiming_uniform_(a=math.sqrt(5))`, tức $U(-1/\sqrt{n_\text{in}}, 1/\sqrt{n_\text{in}})$ và $\operatorname{Var}(W) = 1/(3 n_\text{in})$. Với ReLU, $r = 1/6$: một chồng sâu các `nn.Linear` + ReLU mà không chuẩn hóa sẽ tắt nhanh hơn cả LeCun: phần phụ thuộc vào đầu vào nhân 1/6 mỗi lớp, và sau vài lớp activation chỉ còn là một vector gần như hằng do bias mặc định tạo ra. Mạng nông hay có chuẩn hóa không bị ảnh hưởng nhiều, nhưng khi tự xây một mạng sâu, hãy khởi tạo tường minh.

Các mã nguồn LLM thường dùng một hằng số: cấu hình GPT-2 của Hugging Face có `initializer_range = 0.02`, nhỏ hơn mức LeCun $1/\sqrt{768} \approx 0{,}036$ của $d = 768$; chuẩn hóa và residual (phần sau) giữ cho lựa chọn này không làm tắt tín hiệu.

:::question init-diagnosis

## Residual: phương sai cộng dồn

Một **kết nối residual** (He và cộng sự, 2016) cộng đầu vào của khối vào đầu ra của nó: $x_{l+1} = x_l + f_l(x_l)$. Trên đường backward, đạo hàm của $x_{l+1}$ theo $x_l$ là $I + \partial f_l / \partial x_l$: gradient luôn có một đường đi thẳng qua phép cộng mà không bị nhân với ma trận nào (mục 2.2, bài 1). Đây là lý do mạng residual 100 lớp vẫn huấn luyện được.

Cái giá nằm ở forward. Nếu mỗi khối cộng vào một lượng có phương sai $v$, không tương quan với $x_l$, thì phương sai của **luồng residual** (residual stream) tăng tuyến tính: $\operatorname{Var}(x_L) = \operatorname{Var}(x_0) + L v$. Thí nghiệm với các khối $x \leftarrow x + W_2\,\text{ReLU}(\text{LN}(x) W_1)$, trong đó LN là LayerNorm (phần sau) đặt trước khối, cách đặt gọi là pre-LN (phần cuối bài), $d = 256$, lớp ẩn $4d = 1\,024$, $W_1$ khởi tạo He, $W_2$ khởi tạo LeCun (nên mỗi khối cộng phương sai khoảng 1), đầu vào phương sai 1:

| Số khối $L$ | $\operatorname{Var}(x_L)$, $W_2$ thường | Dự đoán $1 + L$ | $\operatorname{Var}(x_L)$, $W_2$ nhân $1/\sqrt{2L}$ |
|---|---|---|---|
| 6 | 6,64 | 7 | 1,47 |
| 24 | 25,0 | 25 | 1,49 |
| 96 | 105,4 | 97 | 1,52 |

Luồng residual phình theo $L$: với 96 khối, RMS của nó gấp khoảng 10 lần mỗi lượng cộng vào, nên các khối sau chỉ đổi được nó rất ít.

GPT-2 (Radford và cộng sự, 2019) chia trọng số của các lớp đổ vào luồng residual cho $\sqrt{N}$, với $N$ là số lớp residual; trong một transformer mỗi khối có hai lớp như vậy (đầu ra attention và đầu ra FFN), nên $N = 2L$. Mỗi lượng cộng vào khi đó có phương sai $1/(2L)$. Khối của thí nghiệm chỉ cộng vào một lượng, nên tổng của $L$ lượng là $\tfrac{1}{2}$ và $\operatorname{Var}(x_L) \approx 1{,}5$ bất kể độ sâu: cột cuối của bảng. Với hai lượng mỗi khối như trong transformer, tổng là 1, cũng không phụ thuộc độ sâu.

Một số kiến trúc đi xa hơn và khởi tạo lớp cuối của mỗi khối bằng 0 (hay hệ số khuếch đại $\gamma$ của lớp chuẩn hóa cuối khối bằng 0, xem phần BatchNorm), để lúc bắt đầu mỗi khối là hàm đồng nhất; Goyal và cộng sự (2017) khởi tạo $\gamma = 0$ cho BatchNorm cuối mỗi khối residual của ResNet.

:::question residual-var

## BatchNorm

Khởi tạo chỉ đúng ở bước 0; sau đó trọng số thay đổi và thang đo trôi đi. **Chuẩn hóa** ép thang đo lại ở mỗi bước. **BatchNorm** (Ioffe và Szegedy, 2015) chuẩn hóa từng đặc trưng (cột) $c$ theo các mẫu trong batch:

$$\hat x_{ic} = \frac{x_{ic} - \mu_c}{\sqrt{s_c^2 + \epsilon}}, \qquad y_{ic} = \gamma_c\, \hat x_{ic} + \beta_c$$

với $\mu_c$ và $s_c^2$ là trung bình và phương sai (chia cho $n$) của cột $c$ trong batch, $\gamma$ và $\beta$ là hai vector học được (hệ số khuếch đại và độ dịch) để mạng tự chọn lại thang đo và độ dịch nếu cần.

Khi suy luận, không có batch để lấy thống kê (hay batch chỉ có một mẫu), và đầu ra của một mẫu không được phụ thuộc vào các mẫu khác. Vì vậy BatchNorm có **hai chế độ**.

Lúc huấn luyện nó dùng thống kê của batch và cập nhật **thống kê chạy** (running statistics): `running_mean = (1 - momentum) * running_mean + momentum * mean`, với `momentum = 0.1` mặc định trong PyTorch, và `running_var` cập nhật tương tự bằng phương sai **không chệch** (chia cho $n - 1$), dù chính phép chuẩn hóa dùng phương sai chia cho $n$. Lúc đánh giá (`model.eval()`) nó dùng thống kê chạy, nên trở thành một phép biến đổi affine cố định ($a_c x + b_c$) theo từng cột.

Thí nghiệm: MLP $20 \to 256 \to 256 \to 10$ có BatchNorm sau mỗi lớp ẩn, huấn luyện bằng SGD với momentum trên 20 000 mẫu sinh như bài toán phân loại của bài 1 (cùng mạng thầy), rồi đo độ chính xác trên 2 000 mẫu kiểm tra:

| Cách đánh giá | Độ chính xác |
|---|---|
| `eval()`, batch 1 hay batch 500 | 61,8 % |
| quên `eval()`, batch 500 | 61,5 % |
| quên `eval()`, batch 64 | 59,4 % |
| quên `eval()`, batch 8 | 51,0 % |
| quên `eval()`, batch 2 | 34,2 % |
| quên `eval()`, batch 64 xếp theo nhãn | 11,0 % |
| `eval()` sau khi đã chạy một lượt ở chế độ huấn luyện trên các batch xếp theo nhãn | 58,8 % |

Ở chế độ đánh giá, kết quả không phụ thuộc cách chia batch. Quên `eval()` thì mỗi dự đoán phụ thuộc vào các mẫu khác trong batch: batch nhỏ cho thống kê nhiễu, và batch không đồng nhất (mọi mẫu cùng một lớp) làm hỏng hẳn mô hình. Dòng cuối cho thấy cái hại thứ hai: chạy forward ở chế độ huấn luyện, kể cả trong `torch.no_grad()`, vẫn **ghi đè** thống kê chạy, nên mô hình hỏng luôn cả khi sau đó đánh giá đúng cách. Ở chế độ huấn luyện, PyTorch từ chối batch có một mẫu với lỗi "Expected more than 1 value per channel when training".

BatchNorm hợp với mạng tích chập cho ảnh, nơi batch lớn và các mẫu độc lập. Với mô hình ngôn ngữ thì không: các chuỗi có độ dài khác nhau và có padding, thống kê theo batch trộn thông tin giữa các chuỗi, và khi sinh văn bản từng token một thì "batch" chỉ có một token. Khi huấn luyện phân tán, mỗi GPU chỉ thấy một phần batch, nên muốn thống kê đúng phải đồng bộ giữa các GPU (SyncBatchNorm).

:::question bn-modes

## LayerNorm và RMSNorm

**LayerNorm** (Ba và cộng sự, 2016) chuẩn hóa theo **chiều đặc trưng** của từng mẫu (từng token) thay vì theo batch:

$$\text{LN}(x) = \frac{x - \mu(x)}{\sqrt{\operatorname{Var}(x) + \epsilon}} \odot \gamma + \beta, \qquad \mu(x) = \frac{1}{d}\sum_{k=1}^{d} x_k$$

với $\operatorname{Var}(x)$ là phương sai theo cùng chiều đặc trưng, chia cho $d$. Mỗi token được chuẩn hóa độc lập, nên không có thống kê chạy, không có hai chế độ, và kết quả không phụ thuộc batch. **RMSNorm** (Zhang và Sennrich, 2019) bỏ bước trừ trung bình và bỏ $\beta$:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac{1}{d}\sum_k x_k^2 + \epsilon}} \odot \gamma$$

Bài báo đo RMSNorm cho chất lượng tương đương LayerNorm và giảm thời gian chạy từ 7 % tới 64 % tùy mô hình; Llama, Mistral và Qwen dùng RMSNorm. Cả hai thường được tính ở FP32 kể cả khi mô hình chạy BF16, vì tổng bình phương dễ tràn hay mất chữ số (mục 2.1, bài 1 và mục 2.6, bài 2), và $\gamma$, $\beta$ thường không bị weight decay (mục 2.2, bài 3).

**Bất biến theo thang đo.** Bỏ qua $\epsilon$, $\text{LN}(\alpha x) = \text{LN}(x)$ với mọi $\alpha > 0$, và tương tự với RMSNorm. Hệ quả: nếu $x = W u$ và $W$ bị nhân lên $\alpha$, đầu ra không đổi, còn gradient theo $W$ **chia** cho $\alpha$. Một bước cập nhật cố định đổi $W$ tương đối ít đi $\alpha^2$ lần: chuẩn của trọng số càng lớn thì learning rate hiệu dụng càng nhỏ. Weight decay kéo chuẩn đó xuống, nên với các lớp đứng trước một phép chuẩn hóa, weight decay thực chất điều khiển learning rate hiệu dụng hơn là điều chuẩn theo nghĩa của mục 4.1, bài 3.

**Backward.** Với $\hat x = (x - \mu)\,\rho$, $\rho = 1/\sqrt{\operatorname{Var}(x) + \epsilon}$ (`inv_scale` trong bài tập), và $\delta = \partial \ell/\partial \hat x = g \odot \gamma$:

$$\frac{\partial \ell}{\partial x} = \rho\Big(\delta - \operatorname{mean}(\delta) - \hat x \operatorname{mean}(\delta \odot \hat x)\Big)$$

với trung bình lấy theo chiều đặc trưng. Gradient là $\delta$ bỏ đi thành phần theo hướng vector toàn số 1 (vì đầu ra không đổi khi cộng một hằng số vào mọi $x_k$) và thành phần theo hướng $\hat x$ (vì đầu ra không đổi khi nhân $x$ lên): hai hướng mà LayerNorm "không nhìn thấy". RMSNorm chỉ bỏ hướng $\hat x$. BatchNorm có cùng công thức, với trung bình lấy theo chiều batch. $\partial \ell/\partial \gamma = \sum g \odot \hat x$ và $\partial \ell/\partial \beta = \sum g$, cộng theo mọi chiều trừ chiều đặc trưng.

:::question norm-code

:::question norm-grad

## Pre-LN và post-LN

Có hai chỗ đặt chuẩn hóa so với kết nối residual:

$$\text{post-LN: } x_{l+1} = \text{LN}\big(x_l + f_l(x_l)\big), \qquad \text{pre-LN: } x_{l+1} = x_l + f_l\big(\text{LN}(x_l)\big)$$

Transformer gốc (Vaswani và cộng sự, 2017) dùng post-LN; GPT-2 và gần như mọi LLM sau đó dùng pre-LN, kèm một lớp chuẩn hóa cuối trước lớp đầu ra. Với pre-LN, luồng residual là một tổng không bị chuẩn hóa, và đường gradient qua nó là đường đồng nhất hoàn toàn. Với post-LN, mọi gradient phải đi qua $L$ lớp chuẩn hóa.

Xiong và cộng sự (2020) phân tích gradient lúc khởi tạo: với post-LN, gradient của các tham số gần đầu ra lớn và không giảm theo độ sâu, nên một learning rate lớn ngay từ đầu dễ làm huấn luyện mất ổn định và post-LN **cần warmup**; với pre-LN gradient của mỗi lớp nhỏ đi theo $1/\sqrt{L}$, và các tác giả huấn luyện được pre-LN không cần warmup. Trên chồng khối ở phần residual (khối của post-LN là $x \leftarrow \text{LN}(x + W_2\,\text{ReLU}(x W_1))$), chuẩn gradient theo $W_2$ của khối cuối là:

| $L$ | pre-LN | post-LN |
|---|---|---|
| 6 | 0,066 | 0,122 |
| 24 | 0,034 | 0,116 |

Độ sâu tăng 4 lần thì gradient của pre-LN giảm khoảng 2 lần ($\sqrt 4$), còn của post-LN gần như không đổi. Cái giá của pre-LN là luồng residual phình theo độ sâu (phần residual), nên các khối sau đóng góp tương đối ít; khởi tạo nhỏ cho đầu ra và lớp chuẩn hóa cuối bù lại một phần. Mục 8.2 ghép RMSNorm, attention và SwiGLU thành khối decoder pre-LN hoàn chỉnh.

:::question pre-post-ln

## Bài tập

Bài tập cài đặt bằng NumPy:

- `init_std` và `init_weight`: Xavier và Kaiming, bản đều và bản chuẩn, với gain và cách rút số ngẫu nhiên cố định.
- `activation_rms`: RMS của activation sau mỗi lớp của một chồng lớp tuyến tính.
- `layernorm_forward`, `rmsnorm_forward` và `batchnorm_forward` (hai chế độ, thống kê chạy như PyTorch), cùng một `norm_backward` chung cho cả ba.

Test kiểm tra kết quả so với PyTorch và với sai phân trung tâm, cùng các tính chất của bài: hệ số $2^{-l/2}$ của LeCun so với He, bất biến theo thang đo, gradient trực giao với các hướng bị chuẩn hóa bỏ đi, và BatchNorm phụ thuộc batch ở chế độ huấn luyện nhưng không ở chế độ đánh giá.

:::exercise init-and-norm

## Tóm tắt

- Qua mỗi lớp, mô-men bậc hai của tín hiệu nhân với một hệ số; khác 1 thì tắt hay nổ theo hàm mũ. Với ReLU, khởi tạo He giữ hệ số đó bằng 1, còn mặc định của `nn.Linear` thì không.
- Residual cho gradient một đường đi thẳng, nhưng phương sai của luồng residual tăng tuyến tính theo số khối; GPT-2 thu nhỏ trọng số đổ vào đó.
- BatchNorm phụ thuộc batch và có hai chế độ: quên `eval()` làm sai dự đoán và ghi đè thống kê chạy. LayerNorm và RMSNorm chuẩn hóa từng token nên không có vấn đề này.
- Trọng số đứng trước chuẩn hóa có chuẩn càng lớn thì learning rate hiệu dụng càng nhỏ.
- Mục 8.2 ghép RMSNorm vào khối decoder pre-LN.
