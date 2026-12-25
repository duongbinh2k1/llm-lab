# Hồi quy tuyến tính

Hồi quy tuyến tính là mô hình học máy đơn giản nhất mà vẫn được dùng hằng ngày trong một nhóm làm LLM. Khi fit một **scaling law** để đoán loss của mô hình lớn hơn, ta chạy hồi quy tuyến tính trong không gian log. Khi gắn một **linear probe** lên hidden state để hỏi "lớp này có mã hóa thông tin X không", đó cũng là hồi quy tuyến tính (hay logistic, bài sau). Mỗi lớp `nn.Linear` là cùng phép tính $Xw + b$. Bài này đi từ công thức tới những chỗ hay sai trong thực tế: giải bằng normal equations làm mất hết chữ số, gradient descent không hội tụ vì đặc trưng lệch thang, thanh sai số sai khi nhiễu không đều, và một đường thẳng trong log-log ngoại suy ra con số quá lạc quan.

## Mô hình và hàm mất mát

Có $n$ quan sát, mỗi quan sát là một vector đặc trưng $x_i \in \mathbb{R}^p$ và một đích $y_i \in \mathbb{R}$. Mô hình tuyến tính dự đoán

$$\hat y_i = x_i^\top w + b,$$

với **hệ số** (coefficient) $w \in \mathbb{R}^p$ và **hệ số chặn** (intercept) $b$. Viết gọn cho cả tập: xếp các $x_i$ thành hàng của ma trận $X$ cỡ $n \times p$, thì $\hat y = Xw + b\mathbf{1}$. Thường người ta thêm một cột toàn số 1 vào $X$ để $b$ thành một hệ số như mọi hệ số khác; ở đây ta giữ $b$ riêng vì nó không bị phạt trong bài regularization và vì cách xử lý nó (trừ trung bình) giúp tính toán ổn định hơn.

**Bình phương tối thiểu** (least squares) chọn $w, b$ làm nhỏ nhất tổng bình phương phần dư (residual) $r_i = y_i - \hat y_i$:

$$\text{RSS}(w, b) = \sum_{i=1}^n (y_i - x_i^\top w - b)^2 = \lVert y - Xw - b\mathbf{1} \rVert^2.$$

Vì sao bình phương mà không phải trị tuyệt đối? Có ba lý do. RSS khả vi và lồi, nên nghiệm có công thức đóng. Bình phương phạt nặng sai số lớn, phù hợp khi sai số lớn thật sự tệ hơn nhiều sai số nhỏ. Và nếu nhiễu có phân phối chuẩn, cực tiểu RSS chính là ước lượng hợp lý cực đại (mục cuối bài). Cái giá: một điểm ngoại lai (outlier) với phần dư 10 đóng góp 100 vào RSS, bằng 100 điểm có phần dư 1, nên nó có thể kéo cả đường thẳng lệch đi. Khi dữ liệu có ngoại lai, người ta dùng Huber loss hay trị tuyệt đối (hồi quy trung vị), không có công thức đóng nhưng bền hơn.

**Hệ số chặn bằng cách trừ trung bình.** Đạo hàm RSS theo $b$ bằng 0 cho $b = \bar y - \bar x^\top w$: đường fit luôn đi qua điểm trung bình $(\bar x, \bar y)$. Thay vào, bài toán còn lại chỉ theo $w$ trên dữ liệu đã **trừ trung bình** (centered) $X_c = X - \mathbf{1}\bar x^\top$, $y_c = y - \bar y$:

$$\min_w \lVert y_c - X_c w \rVert^2, \qquad b = \bar y - \bar x^\top w.$$

Ngoài việc bớt một ẩn, trừ trung bình còn làm bài toán ổn định số học hơn nhiều: một cột như "năm" (giá trị quanh 2024) gần như song song với cột toàn 1, và trừ trung bình gỡ sự gần song song đó trước khi giải.

## Ví dụ tính tay

Với một đặc trưng, nghiệm có dạng quen thuộc:

$$w = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i (x_i - \bar x)^2} = \frac{S_{xy}}{S_{xx}}, \qquad b = \bar y - w \bar x.$$

Năm điểm $x = (1, 2, 3, 4, 5)$, $y = (1, 3, 2, 5, 4)$. Trung bình $\bar x = \bar y = 3$. Độ lệch $x - \bar x = (-2, -1, 0, 1, 2)$ và $y - \bar y = (-2, 0, -1, 2, 1)$, nên $S_{xy} = 4 + 0 + 0 + 2 + 2 = 8$ và $S_{xx} = 4 + 1 + 0 + 1 + 4 = 10$. Vậy $w = 0{,}8$ và $b = 3 - 0{,}8 \cdot 3 = 0{,}6$.

Dự đoán $\hat y = (1{,}4;\ 2{,}2;\ 3{,}0;\ 3{,}8;\ 4{,}6)$, phần dư $r = (-0{,}4;\ 0{,}8;\ -1{,}0;\ 1{,}2;\ -0{,}6)$. Hai kiểm tra nhanh mà mọi nghiệm bình phương tối thiểu có hệ số chặn đều thỏa: $\sum r_i = 0$, và $\sum x_i r_i = -0{,}4 + 1{,}6 - 3{,}0 + 4{,}8 - 3{,}0 = 0$. Mục sau giải thích vì sao. RSS $= 0{,}16 + 0{,}64 + 1 + 1{,}44 + 0{,}36 = 3{,}6$; tổng bình phương quanh trung bình $\text{TSS} = \sum (y_i - \bar y)^2 = 10$.

:::question slope-by-hand

## Hình học: bình phương tối thiểu là một phép chiếu

Xem $y$ là một điểm trong $\mathbb{R}^n$. Khi $w$ chạy khắp $\mathbb{R}^p$, các vector $Xw$ quét ra **không gian cột** của $X$, một không gian con $p$ chiều. Cực tiểu $\lVert y - Xw \rVert$ là tìm điểm gần $y$ nhất trong không gian con đó: chính là **hình chiếu vuông góc** của $y$ lên không gian cột. Phần dư $r = y - X\hat w$ khi đó vuông góc với mọi cột:

$$X^\top (y - X\hat w) = 0 \quad\Longleftrightarrow\quad X^\top X \hat w = X^\top y.$$

Đây là **normal equations** ("normal" theo nghĩa vuông góc). Khi có cột toàn 1 (hệ số chặn), điều kiện vuông góc với cột đó cho đúng $\sum r_i = 0$: phần dư cộng lại bằng 0, như trong ví dụ trên. Vì $\hat y$ là tổ hợp các cột, phần dư cũng vuông góc với chính $\hat y$, nên Pythagoras cho

$$\underbrace{\lVert y - \bar y \rVert^2}_{\text{TSS}} = \underbrace{\lVert \hat y - \bar y \rVert^2}_{\text{phần giải thích được}} + \underbrace{\lVert y - \hat y \rVert^2}_{\text{RSS}}.$$

Từ đó có **hệ số xác định** $R^2 = 1 - \text{RSS}/\text{TSS}$: tỉ lệ phương sai của $y$ mà mô hình giải thích được. Ví dụ trên có $R^2 = 1 - 3{,}6/10 = 0{,}64$. Trên dữ liệu huấn luyện, với mô hình có hệ số chặn, $R^2 \in [0, 1]$. Hai hệ quả của góc nhìn hình chiếu cần nhớ:

- **Thêm một đặc trưng không bao giờ làm $R^2$ huấn luyện giảm.** Không gian cột chỉ lớn ra, nên điểm gần nhất chỉ gần hơn hoặc như cũ. Một cột số ngẫu nhiên cũng làm $R^2$ tăng một chút. Với $p$ gần $n$, $R^2$ huấn luyện tiến tới 1 dù mô hình vô dụng. Vì vậy $R^2$ huấn luyện không dùng để chọn mô hình được; phải đo trên dữ liệu chưa thấy.
- **Trên tập kiểm tra, $R^2$ có thể âm.** Khi đó mô hình dự đoán tệ hơn cả hằng số $\bar y$ (của tập kiểm tra). Một $R^2$ kiểm tra âm là tín hiệu rõ ràng của quá khớp hay của phân phối kiểm tra lệch khỏi huấn luyện.

Ma trận chiếu $H = X(X^\top X)^{-1}X^\top$ (gọi là hat matrix vì $\hat y = Hy$) có đường chéo $h_{ii}$ gọi là **leverage**: mức một điểm kéo được đường fit về phía nó. Điểm có $x_i$ nằm xa đám đông có leverage cao; một điểm vừa leverage cao vừa có $y$ bất thường là loại ngoại lai nguy hiểm nhất, vì nó tự kéo đường fit về phía mình và để lại phần dư nhỏ, nên nhìn phần dư không thấy nó. Công cụ để tìm nó là phần dư **bỏ-một-điểm** $r_i/(1 - h_{ii})$ (sai số khi fit không có điểm $i$) hay khoảng cách Cook, đo mức các hệ số đổi đi khi bỏ từng điểm.

:::question residual-properties

## Giải cho đúng: đừng nghịch đảo $X^\top X$

Normal equations gợi ý ngay một cách giải: tính `np.linalg.inv(X.T @ X) @ X.T @ y`. Cách đó đúng về toán nhưng sai về số học, vì phép nhân $X^\top X$ **bình phương số điều kiện**: $\kappa(X^\top X) = \kappa(X)^2$. Số điều kiện $\kappa$ (mục 2.1, bài 2 và bài 4) đo sai số tương đối của đầu vào bị khuếch đại bao nhiêu lần; với float64 có khoảng 16 chữ số, giải một hệ có $\kappa = 10^k$ mất cỡ $k$ chữ số. Đo trên đặc trưng đa thức $1, x, x^2, \dots, x^d$ với 50 điểm $x$ đều trên $[0, 1]$, $y$ chính xác bằng tổng các cột (nghiệm đúng là mọi hệ số bằng 1):

| bậc $d$ | $\kappa(X)$ | $\kappa(X^\top X)$ | sai số lớn nhất, normal equations | sai số lớn nhất, QR |
|---|---|---|---|---|
| 5 | $3{,}6 \cdot 10^3$ | $1{,}3 \cdot 10^7$ | $10^{-11}$ | $3 \cdot 10^{-13}$ |
| 8 | $6{,}3 \cdot 10^5$ | $3{,}9 \cdot 10^{11}$ | $4 \cdot 10^{-6}$ | $2 \cdot 10^{-11}$ |
| 12 | $6{,}8 \cdot 10^8$ | $6{,}8 \cdot 10^{17}$ | $48$ | $5 \cdot 10^{-8}$ |

Ở bậc 12, $\kappa(X^\top X)$ vượt $1/\varepsilon_{\text{float64}} \approx 4{,}5 \cdot 10^{15}$: normal equations trả về hệ số sai tới 48 trong khi đáp án là 1, còn QR vẫn đúng tới 7 chữ số. Dữ liệu thật hiếm khi xấu như đa thức bậc 12, nhưng hai đặc trưng gần cộng tuyến (giá và giá có thuế, số token và số byte) đủ đẩy $\kappa$ lên cao.

**Phân tích QR.** Mọi ma trận $X$ cỡ $n \times p$ với $n \ge p$ viết được thành $X = QR$, với $Q$ cỡ $n \times p$ có các cột trực chuẩn ($Q^\top Q = I$) và $R$ cỡ $p \times p$ tam giác trên. Thay vào normal equations: $R^\top Q^\top Q R w = R^\top Q^\top y$, tức $R^\top R w = R^\top Q^\top y$, và nếu $R$ khả nghịch thì

$$R w = Q^\top y.$$

Hệ tam giác này giải bằng **thế ngược** (back substitution, `scipy.linalg.solve_triangular`) trong $O(p^2)$. Điểm mấu chốt: $\kappa(R) = \kappa(X)$, không bình phương, vì nhân với $Q$ trực chuẩn không làm méo độ dài. Chi phí phân tích QR là $O(np^2)$, cùng bậc với việc tạo $X^\top X$ (normal equations giải bằng Cholesky rẻ hơn khoảng hai lần).

Nói chính xác hơn: bản thân bài toán bình phương tối thiểu có độ nhạy cỡ $\kappa + \kappa^2 \tan\theta$, với $\theta$ là góc giữa $y$ và không gian cột. Normal equations luôn trả giá $\kappa^2$; QR chỉ trả $\kappa^2$ qua số hạng phần dư, nhỏ khi mô hình khớp tốt (bảng trên có phần dư bằng 0, nên QR không mất gì thêm). Vì vậy normal equations chỉ hợp lý khi $X$ được điều kiện tốt, hay khi $n$ khổng lồ và chỉ giữ được $X^\top X$ trong bộ nhớ (cộng dồn theo từng khối).

**Cột phụ thuộc tuyến tính.** Nếu một cột là tổ hợp tuyến tính của các cột khác, ví dụ one-hot đủ mọi nhóm **cùng với** hệ số chặn (các cột one-hot cộng lại bằng cột toàn 1, gọi là dummy variable trap), thì có vô số nghiệm cho cùng $\hat y$. QR lộ ra điều này: một phần tử đường chéo $R_{jj}$ gần như bằng 0 so với phần tử lớn nhất. (QR không đổi chỗ cột không phải lúc nào cũng lộ đúng hạng; bản đáng tin hơn là QR có pivoting, `scipy.linalg.qr(X, pivoting=True)`.) Cách xử lý đúng là bỏ cột thừa (one-hot bỏ một nhóm làm mốc), hay thêm regularization (bài 3). `np.linalg.lstsq` dùng SVD và trả về nghiệm có **chuẩn nhỏ nhất** trong số vô số nghiệm; nó không báo lỗi mà chỉ trả về `rank` trong kết quả, nên nếu không kiểm tra con số đó, ta dễ không biết các hệ số mình đang đọc là tùy ý.

**Nên dùng gì.** `np.linalg.lstsq` (SVD) là lựa chọn mặc định an toàn nhất, chậm hơn QR vài lần. QR là điểm cân bằng; bài tập cài đặt nó để thấy từng bước. Không bao giờ dùng `inv(X.T @ X)`.

:::question normal-equations-cond

## Gradient descent và vì sao phải chuẩn hóa

Với $n$ hay $p$ rất lớn, hay khi mô hình không còn tuyến tính, ta không giải trực tiếp mà đi theo gradient. Với **sai số bình phương trung bình** (mean squared error, MSE) $L(w, b) = \frac{1}{n}\lVert Xw + b\mathbf{1} - y \rVert^2$ và $r = Xw + b\mathbf{1} - y$:

$$\nabla_w L = \frac{2}{n} X^\top r, \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum_i r_i.$$

Hàm mất mát là một parabol nhiều chiều với Hessian $A = \frac{2}{n}X_c^\top X_c$ (trên dữ liệu đã trừ trung bình). Mục 2.2, bài 3 đã cho kết quả: gradient descent hội tụ khi learning rate $\eta < 2/\lambda_{\max}(A)$, và sai số theo hướng trị riêng $\lambda$ giảm mỗi bước một hệ số $|1 - \eta\lambda|$. Hướng có trị riêng nhỏ nhất giảm chậm nhất, với hệ số cỡ $1 - 2\lambda_{\min}/\lambda_{\max} = 1 - 2/\kappa(A)$ khi learning rate sát cận $2/\lambda_{\max}$ (learning rate tối ưu $2/(\lambda_{\min} + \lambda_{\max})$ cho hệ số $(\kappa - 1)/(\kappa + 1)$, cùng bậc). Số bước cần tỉ lệ với $\kappa(A)$.

Ví dụ đo được: 200 điểm, hai đặc trưng chuẩn, một có độ lệch chuẩn 1, một có độ lệch chuẩn 1 000 (chẳng hạn "số giờ" và "số giây"). Hessian có trị riêng $1{,}84$ và $2{,}1 \cdot 10^6$, nên $\kappa \approx 1{,}1 \cdot 10^6$. Learning rate phải dưới $2/(2{,}1 \cdot 10^6) \approx 10^{-6}$ để không nổ theo hướng đặc trưng lớn; với learning rate $0{,}95 \cdot 2/\lambda_{\max}$, hệ số của đặc trưng nhỏ cần khoảng **4,6 triệu bước** mới tới gần nghiệm sai số $10^{-3}$. Sau khi **chuẩn hóa** (standardize) từng cột về trung bình 0, độ lệch chuẩn 1, Hessian có trị riêng $1{,}87$ và $2{,}13$, $\kappa \approx 1{,}14$; với $\eta = 0{,}4$, **20 bước** đã cho sai số cỡ $3 \cdot 10^{-12}$, và khoảng 30 bước là tới chữ số cuối của float64.

Chuẩn hóa không đổi bài toán: nếu $z_j = (x_j - \mu_j)/\sigma_j$ và mô hình trên $z$ có hệ số $v_j$, chặn $c$, thì trên đặc trưng gốc

$$w_j = \frac{v_j}{\sigma_j}, \qquad b = c - \sum_j \frac{v_j \mu_j}{\sigma_j}.$$

Hai điều cần cẩn thận. Thứ nhất, $\mu$ và $\sigma$ tính **chỉ trên tập huấn luyện** rồi áp nguyên cho tập kiểm tra; tính trên toàn bộ dữ liệu là rò rỉ dữ liệu (data leakage), tuy nhỏ nhưng là thói quen xấu sẽ trả giá ở những bước tiền xử lý lớn hơn. Thứ hai, chuẩn hóa chỉ chữa được tỉ lệ thang khác nhau; nếu hai đặc trưng gần cộng tuyến, $\kappa$ vẫn lớn sau chuẩn hóa, và cần regularization.

Đây cũng là một phần động cơ của các lớp chuẩn hóa trong mạng nơ-ron (LayerNorm, RMSNorm, mục 8.2) và của các optimizer thích nghi như Adam (chia gradient theo từng tham số cho độ lớn của nó): cả hai đều cố làm bài toán tối ưu "tròn" hơn.

:::question gd-scaling

## Đặc trưng: tuyến tính theo tham số, không theo đầu vào

"Tuyến tính" nghĩa là tuyến tính theo $w$, không phải theo $x$. Mọi phép biến đổi cố định của đầu vào đều dùng được làm cột của $X$:

- **Đa thức và spline**: $x, x^2, x^3$ fit đường cong. Bậc cao làm $\kappa$ tăng vọt (bảng trên) và dao động dữ dội ở rìa dữ liệu; spline (đa thức từng đoạn) an toàn hơn.
- **Biến đổi log**: dữ liệu trải nhiều bậc độ lớn (số tham số, số token, độ trễ) thường tuyến tính hơn trong log. Hồi quy $\log y$ theo $\log x$ cho mô hình **lũy thừa** $y = a x^{-\alpha}$, mục cuối.
- **One-hot** cho biến phân loại (họ mô hình, loại GPU): một cột 0/1 cho mỗi nhóm trừ một nhóm làm mốc. Hệ số của nhóm $k$ là chênh lệch so với nhóm mốc.
- **Tương tác** $x_1 x_2$: hiệu ứng của $x_1$ phụ thuộc $x_2$, ví dụ tốc độ tăng theo batch size khác nhau giữa các loại GPU.

**Đọc hệ số cho đúng.** $w_j$ là thay đổi của $\hat y$ khi $x_j$ tăng 1 đơn vị **trong khi các đặc trưng khác giữ nguyên**. Câu "giữ nguyên" quan trọng: nếu $x_1$ (số tham số) và $x_2$ (FLOPs) gần như luôn đi cùng nhau, tăng một cái mà giữ cái kia là tình huống dữ liệu hầu như không có, và hai hệ số có thể có dấu lạ, độ lớn lớn và thanh sai số rất rộng, dù dự đoán vẫn tốt. Hệ số hồi quy cũng **không phải** quan hệ nhân quả: nó đo liên hệ có điều kiện trong dữ liệu đã thu, và một biến gây nhiễu (confounder) bị bỏ sót có thể đảo ngược dấu của nó.

## Góc nhìn xác suất: hợp lý cực đại và thanh sai số

Giả sử dữ liệu sinh ra từ $y_i = x_i^\top w + b + \varepsilon_i$ với $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$ độc lập. Log-likelihood là

$$\log p(y \mid X, w, b) = -\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i (y_i - x_i^\top w - b)^2,$$

nên cực đại hóa nó theo $w, b$ đúng là cực tiểu RSS: bình phương tối thiểu là MLE dưới nhiễu chuẩn (mục 2.3, bài 2). Nhiễu Laplace cho trị tuyệt đối; mỗi hàm mất mát tương ứng một giả định về nhiễu.

Mô hình xác suất cho ta thanh sai số của hệ số, nối với mục 3.3. Dưới các giả định trên, ước lượng $\hat w$ có ma trận hiệp phương sai $\sigma^2 (X_c^\top X_c)^{-1}$. Phương sai nhiễu ước lượng bằng

$$\hat\sigma^2 = \frac{\text{RSS}}{n - p - 1},$$

chia cho $n - p - 1$ chứ không phải $n$ vì đã tiêu $p + 1$ bậc tự do để fit $w$ và $b$ (giống $n - 1$ trong phương sai mẫu). **Sai số chuẩn** (standard error) của $\hat w_j$ là $\hat\sigma\sqrt{[(X_c^\top X_c)^{-1}]_{jj}}$, và khoảng tin cậy 95 % là $\hat w_j \pm t_{0{,}975;\,n-p-1} \cdot \text{SE}_j$. Với ví dụ năm điểm: $\hat\sigma^2 = 3{,}6/3 = 1{,}2$, $\text{SE} = \sqrt{1{,}2/10} \approx 0{,}35$, $t_{0{,}975;3} = 3{,}18$, khoảng tin cậy cho độ dốc là $0{,}8 \pm 1{,}1$: chứa cả 0, năm điểm không đủ khẳng định có xu hướng tăng.

Phân biệt hai khoảng cho một dự đoán $\hat y_0$ tại điểm mới $x_0$: **khoảng tin cậy** cho giá trị trung bình $x_0^\top w + b$ chỉ chứa sai số ước lượng hệ số, hẹp dần khi $n$ tăng; **khoảng dự đoán** cho một quan sát mới $y_0$ cộng thêm phương sai nhiễu $\sigma^2$, nên không bao giờ hẹp hơn $\pm 1{,}96\,\sigma$ dù có bao nhiêu dữ liệu. Hỏi "lần chạy tiếp theo mất bao lâu" là câu hỏi về khoảng dự đoán.

Với QR, $X_c^\top X_c = R^\top R$ nên $(X_c^\top X_c)^{-1} = R^{-1}R^{-\top}$, và phần tử đường chéo thứ $j$ chính là bình phương chuẩn của hàng $j$ của $R^{-1}$. Lại không cần tạo $X^\top X$.

**Khi giả định sai.** Công thức trên giả định nhiễu cùng phương sai ở mọi điểm (homoscedastic). Mô phỏng với $n = 30$, $p = 3$ và khoảng t 95 %: khi nhiễu chuẩn đều, khoảng phủ hệ số thật 94,5 % số lần, đúng như hứa. Khi độ lệch chuẩn của nhiễu tăng theo $|x_1|$ (từ 0,3 tới khoảng 4, gọi là heteroscedastic, rất hay gặp: độ trễ dao động mạnh hơn ở batch lớn), khoảng cho $w_1$ chỉ phủ **86–87 %**, còn các hệ số khác lại phủ quá mức (96–98 %): sai giả định có thể đẩy sai số theo cả hai chiều. Sai số chuẩn bị đánh giá thấp vì những điểm có $|x_1|$ lớn, vừa nhiễu nhất vừa có leverage cao nhất, được tính như mọi điểm khác.

Cách chữa là **sai số chuẩn bền** (heteroscedasticity-consistent, "sandwich", HC): thay $\sigma^2 X_c^\top X_c$ ở giữa bằng $\sum_i r_i^2 x_i x_i^\top$ (dạng HC0). Bản HC3 chia mỗi $r_i^2$ cho $(1 - h_{ii})^2$ để bù việc điểm leverage cao kéo phần dư của chính nó về 0, tốt hơn khi $n$ nhỏ; `statsmodels` có sẵn với `cov_type="HC3"`.

Nếu biết dạng phương sai của nhiễu, **bình phương tối thiểu có trọng số** (weighted least squares, trọng số $1/\sigma_i^2$) còn cho hệ số chính xác hơn. Định lý Gauss–Markov nói bình phương tối thiểu thường là ước lượng tuyến tính **không chệch** có phương sai nhỏ nhất khi nhiễu đều; nhiễu không đều làm mất cả tính tối ưu đó lẫn tính đúng của sai số chuẩn. Khi các quan sát đi theo cụm (nhiều câu hỏi từ một tài liệu), dùng sai số chuẩn theo cụm như mục 3.3, bài 1.

:::question concept-match

## Đánh giá một mô hình hồi quy

$R^2$ là một con số; nó không cho biết mô hình sai ở đâu. Ba thói quen tối thiểu:

1. **Tách dữ liệu trước khi làm gì khác.** Mọi thứ học từ dữ liệu, kể cả trung bình và độ lệch chuẩn để chuẩn hóa, chỉ học từ tập huấn luyện. Mục 4.2, bài 1 đi sâu vào chia tập và cross-validation.
2. **Vẽ phần dư theo giá trị dự đoán** (và theo từng đặc trưng). Một đám mây không cấu trúc là tốt. Hình cong nghĩa là thiếu một số hạng phi tuyến; hình phễu nghĩa là nhiễu không đều (dùng sai số chuẩn bền, hay biến đổi log cho $y$); vài điểm tách xa là ngoại lai cần xem tận mắt.
3. **Báo sai số trên tập kiểm tra** bằng đơn vị của $y$: RMSE hay MAE ("sai trung bình 12 ms") dễ hành động hơn $R^2 = 0{,}87$.

Và đừng ngoại suy xa khỏi vùng dữ liệu. Một đường thẳng fit tốt trên batch size 1 tới 32 không nói gì về batch size 512, nơi bộ nhớ hết và hiệu năng đổi chế độ.

:::question fit-workflow

## Ứng dụng: fit scaling law, và chỗ nó lừa ta

Scaling law nói loss giảm theo lũy thừa của số tham số $N$ (hay số token, hay compute). Dạng đơn giản nhất $L = a N^{-\alpha}$ thành tuyến tính sau khi lấy log: $\log L = \log a - \alpha \log N$. Fit bằng bình phương tối thiểu trên các cặp $(\log N, \log L)$ cho $-\alpha$ là độ dốc và $a = e^{c}$ với $c$ là hệ số chặn. Bình phương tối thiểu trong log tương ứng với nhiễu **nhân** (sai số tương đối như nhau ở mọi quy mô), thường hợp lý hơn nhiễu cộng cho loss.

Nhưng dạng thật thường có một **sàn** không giảm được: $L = E + A N^{-\alpha}$, với $E$ là entropy của chính văn bản (mục 2.3, bài 3). Lấy các hằng số kiểu Chinchilla $E = 1{,}69$, $A = 406{,}4$, $\alpha = 0{,}34$, sinh loss không nhiễu cho 9 mô hình từ $10^7$ tới $10^9$ tham số, rồi fit dạng thuần lũy thừa: ra $\alpha = 0{,}109$, và dự đoán

| $N$ | loss thật | dự đoán thuần lũy thừa |
|---|---|---|
| $10^9$ (trong vùng fit) | 2,04 | 1,97 |
| $10^{10}$ | 1,85 | 1,53 |
| $10^{11}$ | 1,76 | 1,19 |
| $10^{12}$ | 1,72 | 0,93 |

Trong vùng dữ liệu, hai đường gần nhau và đồ thị log-log trông thẳng đẹp. Ra ngoài, dạng thuần lũy thừa dự đoán loss xuyên qua cả sàn entropy, tức một điều không thể. Nếu biết (hay ước lượng được) $E$, fit $\log(L - E)$ theo $\log N$ phục hồi đúng $A$ và $\alpha$. Trong thực tế $E$ phải ước lượng cùng lúc, và bài toán thành hồi quy phi tuyến; điều cần nhớ là **độ cong trong log-log là tín hiệu, không phải nhiễu**, và mọi ngoại suy cần thanh sai số (bootstrap các mô hình nhỏ như mục 3.3, bài 1).

Hai ứng dụng khác của cùng công cụ:

- **Linear probe**: đóng băng mô hình, lấy hidden state ở một lớp làm $X$, và fit hồi quy tuyến tính (đích liên tục, ví dụ vị trí token hay năm của sự kiện) hay logistic (đích phân loại). Probe đạt điểm cao nghĩa là thông tin đó đọc ra được **tuyến tính** từ biểu diễn. Phải so với baseline (probe trên mô hình khởi tạo ngẫu nhiên, hay trên nhãn xáo trộn), vì với $p$ = vài nghìn chiều, một probe đủ mạnh học thuộc gần như mọi thứ, và cần regularization (bài 3).
- **Mô hình chi phí**: thời gian một bước huấn luyện xấp xỉ tuyến tính theo số token trong batch cộng một hằng số khởi động; fit hai hệ số này từ vài lần đo cho phép dự đoán thông lượng ở cấu hình chưa chạy, trong vùng tuyến tính.

## Bài tập

Bài tập cài đặt bình phương tối thiểu theo cách các thư viện tốt làm:

- `fit_qr`: trừ trung bình, phân tích QR, giải hệ tam giác, phát hiện cột phụ thuộc.
- `fit_gd`: gradient descent trên đặc trưng đã chuẩn hóa, rồi đổi hệ số về thang gốc.
- `r2_score` và `standard_errors`: sai số chuẩn cổ điển tính từ $R^{-1}$.
- `fit_power_law`: fit luật lũy thừa trong không gian log.

Test kiểm tra nghiệm khớp `np.linalg.lstsq`, vẫn đúng trên đa thức bậc 12 nơi normal equations hỏng, và khoảng tin cậy t phủ đúng 95 % trong mô phỏng.

:::exercise least-squares

## Tóm tắt

- Bình phương tối thiểu là phép chiếu vuông góc lên không gian cột. $R^2$ huấn luyện không giảm khi thêm đặc trưng, nên không dùng để chọn mô hình.
- Giải bằng QR hay `lstsq`, không nghịch đảo $X^\top X$: phép nhân đó bình phương số điều kiện.
- Số bước gradient descent tỉ lệ với số điều kiện của Hessian. Chuẩn hóa chữa được lệch thang, không chữa được cộng tuyến.
- Sai số chuẩn cổ điển giả định nhiễu đều; khi nhiễu không đều, dùng sai số chuẩn bền như HC3. Khoảng dự đoán không hẹp hơn mức nhiễu dù thêm dữ liệu.
- Fit luật lũy thừa bỏ qua sàn thì ngoại suy quá lạc quan, dù đồ thị log-log trông thẳng. Mục 9.1, bài 3 fit scaling law có sàn.
