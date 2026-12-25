# Regularization: ridge, lasso và weight decay

Hai bài trước cực tiểu loss trên dữ liệu huấn luyện và dừng ở đó. Bài này xử lý vấn đề lớn nhất của cách làm đó: khi mô hình có nhiều tham số so với lượng dữ liệu, nghiệm tối ưu trên tập huấn luyện học thuộc cả nhiễu, và dự đoán trên dữ liệu mới rất tệ. **Regularization** (điều chuẩn) thêm vào loss một số hạng phạt độ phức tạp, đổi một chút sai số huấn luyện lấy sai số mới nhỏ hơn nhiều. Hai dạng kinh điển, ridge (L2) và lasso (L1), có hành vi khác hẳn nhau và đều có cách tính hiệu quả. Cùng ý tưởng đó, dưới tên **weight decay**, có mặt trong cấu hình huấn luyện của mọi LLM.

## Quá khớp, đo bằng số

Lấy 20 điểm từ $y = \sin(2\pi x) + \varepsilon$ với $\varepsilon \sim \mathcal{N}(0, 0{,}2^2)$ trên $[0, 1]$, và fit đa thức bậc 15 (15 đặc trưng $x, x^2, \dots, x^{15}$, đã chuẩn hóa, cộng hệ số chặn). Mô hình có 16 tham số cho 20 điểm. Đo MSE trên 20 điểm huấn luyện và trên 1 000 điểm mới cùng phân phối, với phạt ridge $\lambda$ (định nghĩa ở mục sau) từ 0 trở lên:

| $\lambda$ | MSE huấn luyện | MSE dữ liệu mới | hệ số lớn nhất | bậc tự do hiệu dụng |
|---|---|---|---|---|
| 0 | 0,0014 | 33,3 | 10 709 | 15,0 |
| $10^{-6}$ | 0,0049 | 0,55 | 26,6 | 11,5 |
| $10^{-4}$ | 0,0062 | **0,077** | 8,0 | 9,5 |
| $10^{-2}$ | 0,0094 | 0,146 | 1,7 | 6,9 |
| 1 | 0,042 | 0,166 | 1,0 | 4,1 |
| 10 | 0,194 | 0,280 | 0,4 | 2,4 |

Không phạt, mô hình đi qua gần đúng từng điểm huấn luyện (MSE 0,0014, nhỏ hơn cả phương sai nhiễu 0,04) với các hệ số cỡ hàng chục nghìn triệt tiêu lẫn nhau, và giữa các điểm thì dao động dữ dội: MSE trên dữ liệu mới là 33, tệ gấp 800 lần mức nhiễu. Một phạt rất nhỏ ($10^{-6}$) đã kéo hệ số về cỡ chục và sai số mới giảm 60 lần. Phạt quá lớn thì mô hình quá cứng, thiếu khớp (underfit) cả trên tập huấn luyện. Ở giữa có một vùng tốt nhất, và **sai số huấn luyện luôn tăng theo $\lambda$**: nó không bao giờ chỉ cho ta vùng đó. Đây là đánh đổi độ chệch và phương sai (mục 2.3, bài 2), mà mục 4.2, bài 3 phân tích đầy đủ; ở đây ta tập trung vào chính các phương pháp phạt.

:::question overfit-signs

## Ridge: phạt bình phương

**Ridge regression** cực tiểu

$$\lVert y - Xw - b\mathbf{1} \rVert^2 + \lambda \lVert w \rVert^2.$$

Ba quy ước cần đúng ngay từ đầu:

- **Không phạt hệ số chặn.** Phạt $b$ làm kết quả phụ thuộc vào việc ta đo $y$ từ mốc nào (độ C hay độ K), vô lý. Như bài 1, trừ trung bình $X$ và $y$ rồi giải cho $w$; $b = \bar y - \bar x^\top w$.
- **Chuẩn hóa đặc trưng trước.** Phạt $\lVert w \rVert^2$ đối xử với mọi hệ số như nhau, nhưng hệ số của một đặc trưng đo bằng mét lớn gấp 1 000 lần hệ số của cùng đặc trưng đo bằng milimét. Không chuẩn hóa, $\lambda$ phạt các đặc trưng theo đơn vị đo tùy tiện của chúng.
- **Thang của $\lambda$ phụ thuộc quy ước.** Ở đây phạt cộng vào **tổng** bình phương (như `sklearn.linear_model.Ridge`); có thư viện dùng trung bình, khi đó $\lambda$ khác đi một thừa số $n$. Đọc tài liệu trước khi chép một giá trị $\lambda$ từ nơi khác.

Đạo hàm bằng 0 cho nghiệm đóng trên dữ liệu đã trừ trung bình:

$$w_\lambda = (X_c^\top X_c + \lambda I)^{-1} X_c^\top y_c.$$

Với $\lambda > 0$, ma trận $X_c^\top X_c + \lambda I$ luôn khả nghịch, kể cả khi các cột phụ thuộc tuyến tính hay khi $p > n$: ridge luôn có nghiệm duy nhất. Đó là động cơ ban đầu của ridge trong thống kê: thêm một "sống" $\lambda$ dọc đường chéo để bài toán hết suy biến (Hoerl và Kennard, 1970; tên gọi thật ra Hoerl mượn từ "ridge analysis", một kỹ thuật cũ hơn của ông).

**Nhìn qua SVD.** Với $X_c = U \Sigma V^\top$ (mục 2.1, bài 4), các giá trị kỳ dị $s_1 \ge s_2 \ge \dots$:

$$w_\lambda = \sum_j \frac{s_j}{s_j^2 + \lambda}\,(u_j^\top y_c)\, v_j, \qquad \hat y_c = \sum_j \underbrace{\frac{s_j^2}{s_j^2 + \lambda}}_{\text{hệ số co}} (u_j^\top y_c)\, u_j.$$

Bình phương tối thiểu ($\lambda = 0$) dùng hệ số $1/s_j$: những hướng có $s_j$ nhỏ, tức hướng dữ liệu gần như không trải ra, bị khuếch đại mạnh nhất, và nhiễu trên các hướng đó thành các hệ số khổng lồ. Ridge **co** (shrink) mỗi hướng theo hệ số $s_j^2/(s_j^2 + \lambda)$: gần 1 khi $s_j^2 \gg \lambda$ (hướng có thông tin, giữ nguyên), gần 0 khi $s_j^2 \ll \lambda$ (hướng nhiễu, bỏ đi). Đó là một phiên bản mềm của việc cắt SVD bỏ các giá trị kỳ dị nhỏ.

Hai hệ quả thực dụng. Một SVD (chi phí $O(np^2)$) cho nghiệm ridge với **mọi** $\lambda$, mỗi giá trị chỉ tốn $O(p^2)$ thêm: đó là cách quét cả một lưới $\lambda$ rẻ. Cùng SVD đó còn cho sai số leave-one-out cross-validation của mọi $\lambda$ dưới dạng đóng, $\frac{1}{n}\sum_i \big(r_i/(1 - h_{ii})\big)^2$ với $h_{ii}$ là đường chéo của $H_\lambda$, không cần fit lại $n$ lần. Và tổng các hệ số co

$$\text{df}(\lambda) = \sum_j \frac{s_j^2}{s_j^2 + \lambda}$$

là **bậc tự do hiệu dụng** (effective degrees of freedom), bằng vết của ma trận làm trơn $H_\lambda$ trong $\hat y_c = H_\lambda y_c$ (với $\lambda > 0$ nó không còn là phép chiếu, vì $H_\lambda^2 \ne H_\lambda$). Con số này chưa tính hệ số chặn, vốn thêm 1. Nó bằng hạng của $X_c$ khi $\lambda = 0$ và giảm liên tục về 0: số "tham số thật sự dùng" của mô hình. Cột cuối bảng ở trên là con số này: mô hình tốt nhất dùng khoảng 9,5 trong 15 bậc tự do.

**Đặc trưng cộng tuyến.** Hai đặc trưng gần trùng nhau, $x_2 = x_1 + $ nhiễu nhỏ (độ lệch chuẩn 0,01), 50 điểm, $y = x_1 + x_2 + $ nhiễu. Hai giá trị kỳ dị của $X_c$ là 9,06 và 0,051: hướng $x_1 - x_2$ gần như không có dữ liệu. Bình phương tối thiểu cho hệ số $(-37{,}6;\ 39{,}3)$: tổng gần đúng nhưng chia nhau một cách vô nghĩa, đổi dấu nếu lấy mẫu lại. Ridge với $\lambda = 1$ cho $(0{,}82;\ 1{,}02)$: hướng $x_1 - x_2$ bị co với hệ số $0{,}051^2/(0{,}051^2 + 1) \approx 0{,}003$, còn hướng $x_1 + x_2$ giữ gần nguyên.

**Góc nhìn Bayes.** Như mục 2.3, bài 2: với prior $w \sim \mathcal{N}(0, \tau^2 I)$ và nhiễu $\mathcal{N}(0, \sigma^2)$, ước lượng MAP chính là ridge với $\lambda = \sigma^2/\tau^2$: phạt L2 là niềm tin rằng các hệ số nhỏ. Prior Laplace cho lasso.

:::question ridge-dof

## Lasso: phạt trị tuyệt đối và nghiệm thưa

**Lasso** (least absolute shrinkage and selection operator) thay bình phương bằng trị tuyệt đối:

$$\frac{1}{2n}\lVert y - Xw - b\mathbf{1} \rVert^2 + \lambda \lVert w \rVert_1, \qquad \lVert w \rVert_1 = \sum_j |w_j|.$$

(Quy ước $\frac{1}{2n}$ là của `sklearn.linear_model.Lasso` và glmnet; với nó, $\lambda$ không phụ thuộc $n$.) Khác biệt quyết định: lasso cho **nghiệm thưa**, nhiều hệ số **đúng bằng 0**. Nó vừa co vừa chọn đặc trưng.

**Vì sao ra số 0.** Xét trường hợp đơn giản nhất: các cột đã chuẩn hóa và trực giao, $x_j^\top x_k / n = \delta_{jk}$. Bài toán tách thành từng tọa độ, và nghiệm là

$$w_j = S(z_j, \lambda) = \operatorname{sign}(z_j)\max(|z_j| - \lambda,\ 0), \qquad z_j = x_j^\top y_c / n,$$

với $z_j$ là nghiệm bình phương tối thiểu. Hàm $S$ là **soft thresholding**: hệ số nhỏ hơn $\lambda$ về đúng 0, hệ số lớn hơn bị trừ bớt $\lambda$. So với ridge trong cùng tình huống, $w_j = z_j/(1 + \lambda')$: nhân với một hệ số nhỏ hơn 1, không bao giờ ra đúng 0. Lý do nằm ở điểm 0: đạo hàm của $\lambda w_j^2$ bằng 0 tại $w_j = 0$, nên phạt L2 không có sức kéo nào ở đó; còn $\lambda|w_j|$ có độ dốc $\pm\lambda$ ngay cạnh 0, đủ giữ $w_j$ ở 0 khi tương quan của đặc trưng với phần dư nhỏ hơn $\lambda$. Về hình học, quả cầu L1 là một hình thoi có các góc nằm trên các trục, và đường mức của loss thường chạm nó ở một góc.

**Điều kiện tối ưu.** Lasso không khả vi tại 0, nên điều kiện "gradient bằng 0" thành điều kiện trên **dưới vi phân** (subgradient). Với phần dư $r = y - Xw - b$, nghiệm thỏa

$$\frac{1}{n} x_{c,j}^\top r = \lambda \operatorname{sign}(w_j) \ \text{ nếu } w_j \ne 0, \qquad \left|\frac{1}{n} x_{c,j}^\top r\right| \le \lambda \ \text{ nếu } w_j = 0.$$

Mọi đặc trưng đang dùng có tương quan với phần dư đúng bằng $\pm\lambda$; mọi đặc trưng bị loại có tương quan không vượt $\lambda$. Đây là cách test kiểm tra nghiệm lasso của bạn, không cần biết nghiệm đúng.

Từ điều kiện đó: tại $w = 0$, nghiệm là toàn 0 khi và chỉ khi $\lambda \ge \lambda_{\max} = \max_j |x_{c,j}^\top y_c| / n$. Đây là điểm bắt đầu tự nhiên của mọi lưới $\lambda$.

:::question soft-threshold

## Coordinate descent và đường regularization

Lasso không có nghiệm đóng, nhưng có thuật toán rất đơn giản: **coordinate descent**. Lần lượt với từng $j$, giữ mọi hệ số khác cố định và giải bài toán một biến, mà nghiệm chính là soft thresholding:

$$w_j \leftarrow \frac{S\!\left(\frac{1}{n} x_{c,j}^\top r_{(j)},\ \lambda\right)}{\frac{1}{n} x_{c,j}^\top x_{c,j}}, \qquad r_{(j)} = y_c - \sum_{k \ne j} x_{c,k} w_k.$$

Giữ phần dư $r$ và cập nhật nó sau mỗi lần đổi $w_j$ (trừ đi $x_{c,j}\Delta w_j$), mỗi lần cập nhật chỉ tốn $O(n)$ và một vòng qua mọi tọa độ tốn $O(np)$. Vì bài toán lồi và phần không khả vi tách được theo tọa độ, coordinate descent hội tụ về nghiệm. Đây chính là thuật toán của glmnet và scikit-learn.

**Đường regularization.** Ta hiếm khi chỉ cần một $\lambda$. Lấy lưới $\lambda_{\max} \cdot (1, \dots, \varepsilon)$ chia đều theo log, giải từ lớn tới nhỏ, và dùng nghiệm của $\lambda$ trước làm điểm xuất phát cho $\lambda$ sau (**warm start**). Hai $\lambda$ liền kề có nghiệm gần nhau và cùng gần như một tập đặc trưng khác 0, nên mỗi lần giải chỉ cần vài vòng; cả đường thường rẻ hơn giải một $\lambda$ nhỏ từ đầu.

Ví dụ đo được: 100 mẫu, 50 đặc trưng, chỉ 5 đặc trưng đầu có hệ số thật khác 0 ($3, -2, 1{,}5, 1, -1$), nhiễu độ lệch chuẩn 1. Đường lasso 60 điểm từ $\lambda_{\max} = 3{,}54$ xuống $0{,}0035$ chạy trong nửa giây bằng Python thuần. Đặc trưng 0 vào đầu tiên, rồi 2, rồi 1 và 4, rồi 3; đặc trưng nhiễu đầu tiên chỉ xuất hiện khi $\lambda$ đã xuống 0,27. Đo MSE trên 2 000 mẫu mới, với $\lambda$ "tốt nhất" chọn ngay trên 2 000 mẫu đó (một lựa chọn nhìn trước đáp án, chỉ để so sánh giới hạn của từng phương pháp; thực tế phải chọn trên validation như mục sau):

| mô hình | MSE mẫu mới | số hệ số khác 0 |
|---|---|---|
| bình phương tối thiểu | 1,69 | 50 |
| ridge, $\lambda$ tốt nhất | 1,65 | 50 |
| lasso, $\lambda = 0{,}094$ tốt nhất | **1,17** | 17 (đủ cả 5 đặc trưng thật) |
| bình phương tối thiểu trên đúng 5 đặc trưng thật | 1,06 | 5 |

Mức sàn là 1,0 (phương sai nhiễu). Khi tín hiệu thật sự thưa, lasso gần với "người biết trước đáp án" hơn hẳn ridge, vì ridge không loại được 45 đặc trưng nhiễu mà chỉ co chúng. Khi tín hiệu dàn trải trên rất nhiều đặc trưng nhỏ, tình thế đảo ngược và ridge thắng.

**Những chỗ lasso hay làm hỏng.**

- **Đặc trưng tương quan**: giữa hai đặc trưng gần trùng nhau, lasso thường chọn một cái gần như tùy ý và bỏ cái kia; lấy mẫu lại có thể đổi lựa chọn. Đừng đọc "lasso bỏ đặc trưng X" thành "X không quan trọng".
- **Hệ số bị chệch về 0**: các hệ số được giữ cũng bị trừ $\lambda$, nên chệch về 0 (trong ví dụ: $2{,}80$ thay vì 3). Cách hay dùng: chọn đặc trưng bằng lasso, rồi fit lại bình phương tối thiểu trên tập đó (post-lasso, trường hợp riêng của relaxed lasso).
- **Elastic net** trộn hai phạt, $\lambda(\alpha\lVert w \rVert_1 + \frac{1-\alpha}{2}\lVert w \rVert_2^2)$: giữ tính thưa nhưng chia đều hệ số giữa các đặc trưng tương quan thay vì chọn tùy ý một cái.

:::question lasso-vs-ridge

## Chọn $\lambda$

$\lambda$ là một **siêu tham số**: không học được bằng cách cực tiểu loss huấn luyện (loss đó luôn nhỏ nhất khi $\lambda = 0$). Cách chuẩn:

1. Tách tập validation (hay dùng cross-validation, mục 4.2, bài 1) khỏi tập huấn luyện; tập kiểm tra để riêng và chưa động tới.
2. Lấy lưới $\lambda$ theo **thang log**, vì ảnh hưởng của $\lambda$ đi theo bậc độ lớn: bảng đầu bài cho thấy $10^{-6}$ và $10^{-4}$ khác nhau rất nhiều, còn 1,0 và 1,1 gần như như nhau. Với lasso, bắt đầu từ $\lambda_{\max}$.
3. Fit trên tập huấn luyện cho mọi $\lambda$ (dùng SVD hay warm start), đo sai số trên validation.
4. Chọn $\lambda$ tốt nhất, hay theo **quy tắc một sai số chuẩn**: $\lambda$ lớn nhất (mô hình đơn giản nhất) có sai số validation không quá tốt nhất cộng một sai số chuẩn của nó. Các $\lambda$ gần tốt nhất khác nhau chủ yếu do nhiễu của tập validation, nên chọn mô hình đơn giản hơn trong số đó.
5. Fit lại với $\lambda$ đã chọn trên toàn bộ dữ liệu huấn luyện cộng validation, rồi báo sai số trên tập kiểm tra một lần.

Mọi bước tiền xử lý có học từ dữ liệu, kể cả chuẩn hóa, nằm **bên trong** vòng này: tính trên phần huấn luyện của mỗi lần chia.

:::question lambda-workflow

## Regularization trong huấn luyện mạng nơ-ron và LLM

- **Weight decay.** Với SGD, thêm $\frac{\lambda}{2}\lVert w \rVert^2$ vào loss tương đương nhân trọng số với $1 - \eta\lambda$ mỗi bước trước khi cập nhật: "phân rã" trọng số. Với Adam, hai cách **không** tương đương: cộng $\lambda w$ vào gradient thì phần phạt cũng bị chia cho $\sqrt{\hat v}$, tham số có gradient lớn bị phạt ít đi. AdamW (mục 2.2, bài 3) tách phần decay ra khỏi bước Adam, và là mặc định để huấn luyện LLM, thường với weight decay 0,1.
- **Không decay bias và tham số chuẩn hóa.** Cũng như hệ số chặn của ridge, bias và hệ số khuếch đại của LayerNorm/RMSNorm thường được loại khỏi weight decay; nhiều cấu hình cũng loại embedding. Đó là lý do code huấn luyện chia tham số thành hai nhóm khi tạo optimizer.
- **Early stopping là một ridge ngầm.** Gradient descent từ $w = 0$ trên bình phương tối thiểu, sau $t$ bước với learning rate $\eta$, cho hệ số co $1 - (1 - \eta s_j^2)^t$ theo mỗi hướng kỳ dị: gần 1 cho hướng $s_j$ lớn (học nhanh), gần 0 cho hướng $s_j$ nhỏ (chưa kịp học). Hình dạng giống $s_j^2/(s_j^2 + \lambda)$ với $\lambda \approx 1/(\eta t)$. Dừng sớm là chọn $\lambda$ bằng số bước, và theo dõi loss validation để dừng chính là chọn siêu tham số đó trên validation.
- **Các dạng khác**: dropout (tắt ngẫu nhiên kích hoạt khi huấn luyện; với mô hình tuyến tính, về kỳ vọng nó tương đương một phạt L2 có trọng số khác nhau theo từng đặc trưng), tăng cường dữ liệu, label smoothing. LLM tiền huấn luyện thường chỉ chạy một hai epoch trên dữ liệu khổng lồ, nên quá khớp theo nghĩa cổ điển ít gặp và dropout thường tắt; regularization quay lại vai trò lớn khi fine-tune trên tập nhỏ.
- **LoRA** (mục 2.1, bài 4) giới hạn bản cập nhật trọng số trong một không gian hạng thấp: một dạng regularization bằng cấu trúc thay vì bằng phạt.

:::question deep-match

## Bài tập

Bài tập cài đặt ridge và lasso bằng NumPy:

- `ridge_path`: nghiệm ridge cho cả một lưới $\lambda$ từ một SVD, xử lý giá trị kỳ dị bằng 0.
- `effective_dof`: bậc tự do hiệu dụng.
- `soft_threshold` và `lasso_cd`: coordinate descent có giữ phần dư và warm start.
- `lasso_lambda_max` và `lasso_path`: đường lasso từ $\lambda_{\max}$.

Test kiểm tra nghiệm lasso bằng điều kiện tối ưu (không cần đáp án mẫu), so ridge với nghiệm giải trực tiếp, và kiểm rằng trên dữ liệu thưa lasso tìm ra đúng 5 đặc trưng thật trước tiên.

:::exercise ridge-lasso

## Tóm tắt

- Sai số huấn luyện tăng theo $\lambda$ nên không chọn được $\lambda$: quét lưới theo thang log và chọn trên validation. Chuẩn hóa đặc trưng trước, không phạt hệ số chặn.
- Ridge co mỗi hướng kỳ dị theo $s_j^2/(s_j^2 + \lambda)$: giữ hướng dữ liệu trải rộng, bỏ hướng gần như chỉ có nhiễu. Một SVD cho nghiệm với mọi $\lambda$.
- Lasso đưa hệ số về đúng 0 và hợp với tín hiệu thưa; tín hiệu dàn trải trên nhiều đặc trưng nhỏ thì ridge thắng. Giữa hai đặc trưng gần trùng, lựa chọn của lasso gần như tùy ý.
- Với Adam, weight decay phải tách khỏi gradient như AdamW. Dừng sớm là một ridge ngầm.
- Mục 4.2, bài 1 bàn cách chia dữ liệu để chọn $\lambda$.
