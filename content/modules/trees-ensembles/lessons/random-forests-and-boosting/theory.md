# Random forest và gradient boosting

Bài 1 kết thúc với hai nhận xét về một cây đơn lẻ: cây sâu có độ chệch thấp nhưng phương sai cao, cây nông thì ngược lại. Bài này ghép nhiều cây thành một **ensemble** (tổ hợp nhiều mô hình) theo hai cách đối xứng nhau. **Bagging** và **random forest** huấn luyện nhiều cây sâu độc lập rồi lấy trung bình: giữ độ chệch thấp, cắt phương sai. **Boosting** cộng dần nhiều cây nông, mỗi cây sửa phần sai số còn lại của tổng các cây trước: bắt đầu từ một mô hình chệch nhiều và giảm dần độ chệch đó.

Gradient boosting trên cây, qua XGBoost và LightGBM, là phương pháp mặc định cho dữ liệu bảng, và cũng là mô hình chi phí (cost model) trong các compiler tối ưu kernel như TVM.

Mọi số đo trong bài dùng bài toán Friedman #1: 10 đặc trưng đều trên $[0, 1]$, chỉ 5 đặc trưng đầu tham gia vào $y = 10\sin(\pi x_1 x_2) + 20(x_3 - 0{,}5)^2 + 10x_4 + 5x_5 + \varepsilon$, với $\varepsilon \sim \mathcal{N}(0, 1)$. Có 500 dòng huấn luyện, 500 dòng validation và 5 000 dòng kiểm tra. Phương sai của $y$ là 24,2 và mức sàn của MSE là 1,0. Để so sánh, hồi quy tuyến tính đạt MSE 7,17 trên tập kiểm tra.

## Bagging: lấy trung bình để giảm phương sai

Lấy trung bình $B$ biến ngẫu nhiên cùng phương sai $\sigma_T^2$, mỗi cặp có hệ số tương quan $\rho$. Ở đây $T_b$ là dự đoán của cây thứ $b$ tại một điểm cố định, và $\sigma_T^2$ là phương sai dự đoán của một cây, không phải phương sai nhiễu:

$$\operatorname{Var}\Big(\frac{1}{B}\sum_{b=1}^B T_b\Big) = \frac{1}{B^2}\Big(B\sigma_T^2 + B(B-1)\rho\sigma_T^2\Big) = \rho\sigma_T^2 + \frac{1-\rho}{B}\sigma_T^2.$$

Khi các $T_b$ độc lập ($\rho = 0$), phương sai giảm theo $1/B$ như trung bình mẫu ở mục 3.3, bài 1. Khi chúng tương quan, phần $\rho\sigma_T^2$ ở lại dù $B$ lớn bao nhiêu. Còn kỳ vọng của trung bình bằng kỳ vọng của một $T_b$: lấy trung bình **không** giảm độ chệch.

**Bagging** (bootstrap aggregating, Breiman, 1996) tạo ra các cây khác nhau từ cùng một tập dữ liệu: cây thứ $b$ được huấn luyện trên một mẫu bootstrap, tức $n$ dòng rút có hoàn lại từ $n$ dòng gốc (mục 3.3, bài 1). Mỗi cây được để mọc sâu nên có độ chệch thấp, và trung bình của chúng giảm phần phương sai (phương sai theo nghĩa của mục 4.2, bài 3: dao động của dự đoán khi đổi tập huấn luyện). Với hồi quy, dự đoán là trung bình các cây; với phân loại, trung bình xác suất hay bỏ phiếu đa số.

Đo trực tiếp công thức trên: huấn luyện ensemble trên 20 tập huấn luyện độc lập (mỗi lần 50 cây, mỗi lá ít nhất 5 dòng), lấy phương sai của dự đoán tại 300 điểm cố định qua các tập đó, rồi lấy trung bình theo điểm. $\sigma_T^2$ và $\rho$ ước lượng từ chính các cây:

| $B$ | bagging, đo | bagging, công thức | random forest, đo | random forest, công thức |
|---|---|---|---|---|
| 1 | 6,18 | 6,48 | 9,85 | 9,58 |
| 5 | 1,75 | 1,90 | 2,10 | 2,19 |
| 25 | 0,96 | 0,98 | 0,69 | 0,71 |
| 50 | 0,86 | 0,86 | 0,53 | 0,53 |

Với bagging, $\sigma_T^2 = 6{,}48$ và $\rho = 0{,}116$: phương sai giảm nhanh lúc đầu rồi chững lại gần mức sàn $\rho\sigma_T^2 = 0{,}75$. Hai cây bagging nhìn cùng dữ liệu, chọn cùng những phép chia mạnh ở gần gốc, nên tương quan với nhau. Muốn đi xuống thấp hơn phải giảm $\rho$.

:::question bagging-variance

## Random forest: chọn ngẫu nhiên đặc trưng ở mỗi nút

**Random forest** (Breiman, 2001) thêm một nguồn ngẫu nhiên nữa: ở **mỗi nút**, chỉ xét $m$ đặc trưng chọn ngẫu nhiên trong $p$ (`max_features`, hay `mtry`). Gói `randomForest` của R mặc định $m = \lfloor\sqrt p\rfloor$ cho phân loại và $\lfloor p/3 \rfloor$ cho hồi quy. Một đặc trưng mạnh không còn chiếm gốc của mọi cây, nên các cây khác nhau hơn. Mặc định của scikit-learn khác: `RandomForestClassifier` dùng `max_features="sqrt"`, còn `RandomForestRegressor` dùng `max_features=1.0`, tức xét mọi đặc trưng ở mỗi nút; tài liệu của nó ghi rõ mặc định đó tương đương bagging, và muốn random forest hồi quy thì phải tự đặt giá trị nhỏ hơn.

Bảng trên cho thấy cái giá của việc đó. Với $m = 3$, $\rho$ giảm từ 0,116 xuống 0,036, nhưng mỗi cây kém hơn: $\sigma_T^2$ tăng từ 6,48 lên 9,58, và độ chệch của từng cây cũng tăng theo. MSE trên tập kiểm tra:

| $B$ | bagging ($m = 10$), kiểm tra | bagging, OOB | random forest ($m = 3$), kiểm tra | random forest, OOB |
|---|---|---|---|---|
| 1 | 10,13 | 10,57 | 13,23 | 16,28 |
| 10 | 5,74 | 6,38 | 6,64 | 9,13 |
| 50 | 5,29 | 5,08 | 5,68 | 5,68 |
| 200 | **5,19** | 4,83 | 5,54 | 5,37 |

Trên bài toán này random forest thua bagging. Một nửa số đặc trưng là nhiễu, nên với $m = 3$, mỗi nút có xác suất $\binom{5}{3}/\binom{10}{3} = 10/120 = 8{,}3\,\%$ chỉ được chọn trong ba đặc trưng nhiễu, và khi đó buộc phải chia trên nhiễu. Khi phần lớn đặc trưng có ích và tương quan với nhau, chiều đánh đổi đảo lại. Vì vậy $m$ là một siêu tham số cần chọn, không phải một hằng số đúng cho mọi bài.

Cả hai ensemble đều tốt hơn hẳn một cây (8,57 với độ sâu tốt nhất, lá ít nhất 5 dòng) và hồi quy tuyến tính (7,17), nhưng vẫn cách xa mức sàn 1,0. Phần còn lại phần lớn là độ chệch (mục 4.2, bài 3) của các cây sâu với lá ít nhất 5 dòng, thứ mà lấy trung bình không chữa được.

## Sai số out-of-bag

Một mẫu bootstrap bỏ sót mỗi dòng với xác suất $(1 - 1/n)^n \to e^{-1} \approx 0{,}368$. Đo với $n = 500$ và 200 cây: 36,7 % các cặp (cây, dòng) là **out-of-bag** (OOB). Với mỗi dòng, lấy trung bình dự đoán của riêng những cây không nhìn thấy nó, rồi tính sai số. Đó là **sai số out-of-bag** (OOB error): một ước lượng sai số trên dữ liệu mới mà không cần tách tập validation, gần như một cross-validation miễn phí (mục 4.2, bài 1).

Bảng trên cho thấy hai giới hạn của nó. Với ít cây, mỗi dòng chỉ được khoảng $0{,}37B$ cây dự đoán, nên sai số OOB là sai số của một ensemble nhỏ hơn ensemble thật, tức bi quan (6,38 so với 5,74 khi $B = 10$). Một số dòng còn không có cây OOB nào: xác suất là $(1 - 0{,}368)^{10} \approx 1\,\%$ với $B = 10$, và đúng 1 % dòng như vậy trong lần đo. Với nhiều cây, sai số OOB gần sai số kiểm tra, nhưng vẫn là ước lượng từ 500 dòng nên có nhiễu (4,83 so với 5,19). Muốn có khoảng tin cậy cho nó thì dùng mục 3.3, bài 1.

:::question oob-fraction

## Boosting: mô hình cộng dần từng bước

Boosting xây một mô hình cộng

$$F_M(x) = F_0 + \sum_{m=1}^M \nu\, f_m(x),$$

trong đó mỗi $f_m$ là một mô hình yếu (một cây nông), thêm vào **lần lượt**: ở bước $m$, giữ nguyên $F_{m-1}$, chọn $f_m$ làm giảm loss của $F_{m-1} + f_m$ nhiều nhất, rồi nhân với learning rate $\nu$ khi cộng vào (mục dưới). Cách tối ưu từng số hạng một này gọi là mô hình hóa cộng dần từng bước (**forward stagewise additive modelling**). AdaBoost (Freund và Schapire, 1997) ra đời trước; Friedman, Hastie và Tibshirani (2000) chỉ ra nó chính là cách này với exponential loss. Khác bagging, các cây không độc lập: mỗi cây được huấn luyện để sửa phần sai số còn lại của tổng các cây trước nó.

Với loss bình phương (squared loss) $\frac{1}{2}(y - F)^2$, "sửa sai số" có nghĩa đen: loss của $F_{m-1} + f$ là $\frac{1}{2}\lVert r - f \rVert^2$ với **phần dư** $r = y - F_{m-1}$, nên $f_m$ là một cây hồi quy fit vào phần dư. Cây đầu học dạng thô của hàm, các cây sau học dần những gì còn thiếu.

## Gradient boosting: gradient descent trong không gian hàm

Friedman (2001) mở rộng cách này cho mọi loss khả vi. Xem vector giá trị $F = (F(x_1), \dots, F(x_n))$ trên tập huấn luyện như tham số, thì gradient descent (mục 2.2, bài 3) cập nhật

$$F \leftarrow F - \eta\, \nabla_F L, \qquad g_i = -\frac{\partial \ell(y_i, F_i)}{\partial F_i}.$$

Nhưng một vector $g$ chỉ xác định giá trị tại các điểm huấn luyện, không dự đoán được điểm mới. Gradient boosting fit một cây hồi quy vào $g$ bằng bình phương tối thiểu, tức chiếu gradient lên tập hàm hằng từng khúc mà cây biểu diễn được, rồi bước theo cây đó. Vì vậy phương pháp này được gọi là gradient descent trong không gian hàm. Hai loss của mục 4.1:

| loss | $\ell(y, F)$ | $g = -\partial \ell/\partial F$ | $h = \partial^2 \ell/\partial F^2$ | $F_0$ |
|---|---|---|---|---|
| squared | $\frac{1}{2}(y - F)^2$ | $y - F$ (phần dư) | 1 | $\bar y$ |
| logistic, $y \in \{0, 1\}$ | $\log(1 + e^F) - yF$ | $y - \sigma(F)$ | $\sigma(F)(1 - \sigma(F))$ | $\log\frac{\bar y}{1 - \bar y}$ |

Với logistic loss, $F$ là log-odds và $g = y - p$ đúng bằng gradient âm của binary cross-entropy ở mục 4.1, bài 2. $F_0$ là hằng số tối ưu: trung bình cho squared loss, log-odds của tỉ lệ lớp dương cho logistic.

**Giá trị lá bằng bước Newton.** Cây fit vào $g$ cho cấu trúc (các vùng $R_j$). Giá trị trên mỗi lá thì nên chọn để giảm chính loss, không phải bình phương sai số với $g$. Một bước Newton cho hằng số $w_j$ trên lá $j$:

$$w_j = \frac{\sum_{i \in R_j} g_i}{\sum_{i \in R_j} h_i}.$$

Với squared loss, $h = 1$ và $w_j$ là trung bình phần dư trong lá, đúng giá trị cây đã có. Với logistic loss, lá có $p$ gần 0 hay 1 có $h$ nhỏ, và bước Newton lớn hơn bước gradient tương ứng. Friedman dùng đúng công thức này cho logistic loss.

:::question gradient-pairs

## Learning rate, số cây, độ sâu

Bước cập nhật là $F_m = F_{m-1} + \nu f_m$ với **learning rate** (shrinkage) $\nu \le 1$. Cây độ sâu 3, đo MSE validation sau mỗi bước, với tối đa 1 000 cây:

| $\nu$ | số cây tốt nhất trên validation | MSE validation | MSE kiểm tra ở số cây đó | MSE kiểm tra với 1 000 cây | MSE huấn luyện với 1 000 cây |
|---|---|---|---|---|---|
| 1,0 | 10 | 5,87 | 5,58 | 6,33 | 0,000 |
| 0,3 | 73 | 3,07 | 3,02 | 3,06 | 0,000 |
| 0,1 | 387 | 2,79 | **2,83** | 2,84 | 0,001 |

Bước nhỏ cần nhiều cây hơn nhưng tốt hơn rõ rệt: mỗi cây chỉ đóng góp một phần nhỏ, nên các cây sau có cơ hội sửa những phép chia sai của cây trước. Learning rate của mạng nơ-ron có cùng đánh đổi: bước nhỏ chậm hơn nhưng đi tới nghiệm tốt hơn. Với $\nu = 1$, sau 10 cây sai số validation bắt đầu tăng: boosting **có** quá khớp, khác bagging (với squared error, thêm cây vào bagging không bao giờ làm sai số kỳ vọng tăng). Sai số huấn luyện về 0 với cả ba $\nu$.

Độ sâu của cây quyết định bậc tương tác mà mỗi bước học được: cây độ sâu 1 (stump) chỉ cho mô hình cộng $\sum_j \phi_j(x_j)$, độ sâu $d$ cho tương tác tới $d$ đặc trưng. Với $\nu = 0{,}1$ và early stopping (dừng sớm, xem bên dưới):

| cấu hình | số cây giữ lại | MSE kiểm tra |
|---|---|---|
| độ sâu 1 | 410 | 3,55 |
| độ sâu 2 | 542 | **2,60** |
| độ sâu 3 | 387 | 2,83 |
| độ sâu 5 | 209 | 3,64 |
| độ sâu 3, $\lambda = 10$ | 755 | 2,79 |
| độ sâu 3, subsample 0,5 | 220 | 2,45 |

Friedman #1 chỉ có một tương tác bậc hai ($x_1 x_2$), nên độ sâu 2 là đủ, và stump thiếu chính tương tác đó. **Subsample** (stochastic gradient boosting, Friedman, 2002) huấn luyện mỗi cây trên một nửa số dòng chọn ngẫu nhiên không hoàn lại: rẻ gấp đôi, và nhiễu thêm vào làm các cây bớt giống nhau, như bagging. Trên một lần chia dữ liệu, khác biệt giữa 2,45 và 2,83 có thể một phần là nhiễu; so sánh cấu hình cho nghiêm túc cần lặp lại trên nhiều lần chia, như mục 4.2, bài 1.

Trên cùng dữ liệu, MSE của gradient boosting chỉ khoảng một nửa của bagging (2,45–2,83 so với 5,19). Bagging chỉ giảm phương sai của những cây đã chệch; boosting giảm chính độ chệch.

:::question boosting-vs-bagging

## Mục tiêu bậc hai kiểu XGBoost

XGBoost (Chen và Guestrin, 2016) viết bước $m$ như một bài toán tối ưu có phạt. Với cây có $T$ lá, giá trị lá $w_j$:

$$\sum_i \ell(y_i, F_i + f(x_i)) + \gamma T + \frac{\lambda}{2}\sum_j w_j^2.$$

Khai triển Taylor bậc hai quanh $F_i$, với $G_j = \sum_{i \in R_j} g_i$ và $H_j = \sum_{i \in R_j} h_i$ (cùng quy ước dấu như trên, $g$ là gradient âm), phần phụ thuộc vào lá $j$ là $-G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2$. Cực tiểu theo $w_j$:

$$w_j^* = \frac{G_j}{H_j + \lambda}, \qquad \text{mức giảm loss} = \frac{1}{2}\frac{G_j^2}{H_j + \lambda}.$$

Bài báo XGBoost định nghĩa $g_i = +\partial \ell/\partial F_i$, nên ở đó $w_j^* = -G_j/(H_j + \lambda)$. Công thức gain dưới đây không đổi, vì $G$ chỉ xuất hiện dưới dạng bình phương.

Nên gain của một phép chia là

$$\text{gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma.$$

Với squared loss ($h = 1$, nên $H$ là số dòng) và $\lambda = \gamma = 0$, đây đúng là $\frac{1}{2}$ công thức gain của bài 1, $S_L^2/n_L + S_R^2/n_R - S^2/n$, với $S$ là tổng phần dư. Cùng thuật toán sắp xếp và tổng tiền tố tìm được phép chia, chỉ cộng dồn thêm $h$.

Ba siêu tham số có nghĩa rõ ràng từ công thức. $\lambda$ co giá trị lá về 0 như ridge (mục 4.1, bài 3), mạnh nhất ở lá ít dữ liệu, nơi $H_j$ nhỏ. Với squared loss, $w^* = S/(n + \lambda)$ với $S$ là tổng phần dư và $n$ là số dòng của lá: đúng ridge của mục 4.1, bài 3 với phạt cộng vào tổng loss (không phải vào loss trung bình như hồi quy logistic ở mục 4.1, bài 2).

$\gamma$ là gain tối thiểu để một phép chia đáng giữ, tức là tỉa cây ngay trong công thức. `min_child_weight` là $H$ tối thiểu của mỗi lá: với squared loss đó là số dòng, với logistic loss nó chặn những lá mà mọi $p$ đã gần 0 hay 1, nơi bước Newton $G/H$ không ổn định.

Ví dụ tính tay: $G_L = 6$, $H_L = 2$, $G_R = -4$, $H_R = 4$, $\lambda = 1$, $\gamma = 0$. Lá trái có $w^* = 6/3 = 2$, lá phải $-4/5 = -0{,}8$, và gain $= \frac{1}{2}(36/3 + 16/5 - 4/7) = \frac{1}{2}(12 + 3{,}2 - 0{,}571) = 7{,}31$.

Bài tập dùng cách của Friedman: cấu trúc cây tìm bằng bình phương tối thiểu trên $g$, giá trị lá là $G_j/(H_j + \lambda)$. XGBoost dùng công thức gain ở trên cho cả cấu trúc, nên với logistic loss nó chọn phép chia có tính đến $h$.

:::question xgb-gain

## Early stopping

Số cây là siêu tham số quan trọng nhất của boosting, và rẻ nhất để chọn: huấn luyện với nhiều cây, theo dõi loss trên validation sau mỗi bước, dừng khi loss validation đã $k$ bước liên tiếp không tốt hơn mức tốt nhất (**patience**), và giữ đúng số cây tại điểm tốt nhất. Một lần huấn luyện cho đường cong cho mọi $M$, như đường regularization của lasso ở mục 4.1, bài 3. Với gradient descent trên bình phương tối thiểu, mục 4.1, bài 3 đã thấy dừng sớm cho hệ số co gần giống ridge với $\lambda \approx 1/(\eta t)$; ở đây số cây, cùng learning rate $\nu$, đóng vai trò đó.

Ba chi tiết dễ sai. Patience phải đủ dài: với $\nu = 0{,}1$ đường validation nhiễu, dừng sau vài bước không cải thiện thường dừng quá sớm. Tập validation dùng để dừng thì đã tham gia chọn mô hình, nên sai số trên nó lạc quan; số liệu báo cáo phải lấy từ một tập kiểm tra riêng (mục 4.2, bài 1). Và khi fit lại trên cả huấn luyện cộng validation, dùng số cây đã chọn (có thể nhân thêm theo tỉ lệ dữ liệu), vì lúc đó không còn validation để dừng.

:::question boosting-workflow

:::question ensemble-match

## Trong các thư viện

Mặc định của các thư viện khác với cấu hình trong bài. XGBoost mặc định dựng cây theo tầng (`grow_policy="depthwise"`) với `max_depth=6`, learning rate `eta=0.3`, `lambda=1`, `gamma=0`, `min_child_weight=1`, và tìm điểm cắt trên histogram (`tree_method` mặc định tương đương `"hist"`, `max_bin=256`). Như vậy XGBoost có phạt $\lambda = 1$ ngay từ đầu, trong khi bài tập mặc định $\lambda = 0$; và $\nu = 0{,}3$ lớn hơn mức 0,1 mà bảng ở mục learning rate cho thấy là tốt hơn, nên thường cần đặt lại cùng early stopping.

LightGBM dựng cây **theo lá** (leaf-wise, best-first): mỗi bước chia lá có mức giảm loss lớn nhất ở bất kỳ đâu trong cây, tới khi đủ `num_leaves` lá (mặc định 31), không giới hạn độ sâu (`max_depth=-1`). Với cùng số lá, cây theo lá thường đạt loss huấn luyện thấp hơn cây theo tầng, nhưng dễ quá khớp khi dữ liệu ít. Vì vậy siêu tham số chính của LightGBM là `num_leaves` cùng `min_data_in_leaf` (mặc định 20), không phải độ sâu. XGBoost có cách dựng tương tự với `grow_policy="lossguide"` và `max_leaves`.

Hai chi tiết khác hay gặp. Với phân loại $K$ lớp, mỗi vòng boosting dựng $K$ cây, mỗi cây cho điểm thô của một lớp, và softmax của $K$ điểm đó cho xác suất (mục 4.1, bài 2). Và XGBoost cho phép ép dự đoán đơn điệu theo một đặc trưng (`monotone_constraints`), chẳng hạn latency dự đoán không được giảm khi batch tăng.

**Độ quan trọng của đặc trưng trong thư viện.** `Booster.get_score` của XGBoost mặc định `importance_type="weight"`, tức đếm số lần một đặc trưng được dùng để chia; `"gain"` và `"total_gain"` là trung bình và tổng gain của các phép chia dùng đặc trưng đó, cùng ý với impurity importance của bài 1. Hai cách có thể xếp hạng đặc trưng khác nhau, và cả hai đều tính trên dữ liệu huấn luyện. Giá trị SHAP tính bằng TreeSHAP (Lundberg và cộng sự, 2020; `pred_contribs=True` trong XGBoost) chia dự đoán của từng dòng thành đóng góp của từng đặc trưng; cộng các đóng góp với một số hạng gốc thì được đúng điểm thô. Đó vẫn là giải thích cho mô hình, không phải cho quan hệ nhân quả trong hệ thống.

## Vì sao cây boosting vẫn thắng trên dữ liệu bảng

Trên Friedman #1 với cùng 500 dòng, MSE kiểm tra: hồi quy tuyến tính 7,17, một cây 8,57, bagging 5,19, gradient boosting 2,45 tới 2,83. Phân loại nhị phân trên cùng đặc trưng (1 000 dòng huấn luyện, 10 000 dòng kiểm tra): hồi quy logistic có log loss 0,499 và accuracy 76,1 %; gradient boosting với early stopping dừng ở 118 cây, có log loss 0,464 và accuracy 78,3 %.

Một so sánh có hệ thống trên 45 bộ dữ liệu bảng cỡ trung bình (khoảng 10 000 dòng) cho thấy mô hình dựa trên cây vẫn tốt hơn mạng nơ-ron (Grinsztajn và cộng sự, 2022).

Ba lý do bài báo đó chỉ ra khớp với những gì bài 1 đã thấy. Hàm mục tiêu trên dữ liệu bảng thường không trơn, có ngưỡng và bậc thang, thứ cây biểu diễn tự nhiên còn mạng nơ-ron có xu hướng làm trơn. Dữ liệu bảng thường có nhiều đặc trưng vô ích; cây hiếm khi chọn chúng để chia, nên ít bị chúng ảnh hưởng hơn MLP. Và mỗi cột của bảng có nghĩa riêng. Cây phụ thuộc vào hệ trục của đặc trưng, và điều đó hợp với dữ liệu bảng: quay các cột làm mất nghĩa của chúng, khác với ảnh hay embedding.

Thêm vào đó là những lợi ích thực dụng: không cần chuẩn hóa, xử lý được giá trị thiếu và đặc trưng hạng mục, huấn luyện nhanh trên CPU, và early stopping cho một lựa chọn số cây gần như tự động.

## Trong hệ thống LLM

**Cost model trong compiler.** Tối ưu một kernel (matmul, attention) cho một GPU là chọn trong một không gian cấu hình rất lớn: kích thước tile, thứ tự vòng lặp, unroll, vectorize. Đo thật một cấu hình nghĩa là biên dịch rồi chạy nó trên phần cứng, chậm hơn nhiều so với hỏi một mô hình. AutoTVM (Chen và cộng sự, 2018) huấn luyện một mô hình XGBoost trên các đặc trưng trích từ chương trình vòng lặp để dự đoán cấu hình nào chạy nhanh, rồi chỉ đo thật những ứng viên tốt nhất theo mô hình, và cập nhật mô hình bằng các số đo mới.

Mô hình được huấn luyện với mục tiêu xếp hạng thay vì hồi quy thời gian chạy, vì chỉ cần thứ tự giữa các ứng viên là đúng. Ansor, bộ tự động lập lịch (auto-scheduler) thế hệ sau của TVM, cũng dùng cost model là gradient boosting trên cây.

Lý do chọn cây là đúng những điều ở trên: vài nghìn mẫu đo, đặc trưng dạng bảng có ngưỡng rõ (tile vừa hay không vừa bộ nhớ chia sẻ), huấn luyện lại nhanh giữa các vòng tìm kiếm.

**Dữ liệu bảng từ log.** Dự đoán request nào sẽ timeout, ước lượng latency của một cấu hình serving, phát hiện lần chạy benchmark bất thường: đặc trưng là các cột như số token prompt, kích thước batch, model, loại GPU. Gradient boosting là baseline nên thử đầu tiên cho những bài như vậy, trước khi nghĩ tới một mạng nơ-ron.

Hai giới hạn từ bài 1 vẫn còn nguyên trong ensemble. Cây **không ngoại suy**: một cost model học trên batch tới 64 hay trên một thế hệ GPU sẽ dự đoán sai khi đổi miền, và trung bình hay cộng nhiều cây không sửa được điều đó. Và độ quan trọng của đặc trưng trong ensemble mang theo mọi bẫy của bài 1; dùng permutation importance trên dữ liệu mới.

## Bài tập

Bài tập cài đặt hai họ ensemble bằng NumPy, dùng `fit_tree` có sẵn trong `trees.py` (cây hồi quy của bài 1, thêm chọn ngẫu nhiên đặc trưng ở mỗi nút):

- `bootstrap_indices`, `oob_mask`, `fit_bagging`, `bagging_predict`: bagging và random forest với dự đoán out-of-bag.
- `initial_score`, `mean_loss`, `gradients`, `newton_leaf_values`, `fit_stage`: các mảnh của gradient boosting cho squared loss và logistic loss.
- `fit_gradient_boosting` với learning rate, phạt $\lambda$, subsample và early stopping, cùng `boosting_raw`.

Test kiểm tra các cây theo đúng thứ tự rút số ngẫu nhiên đã quy định, so gradient với sai phân hữu hạn và giá trị lá Newton với tính tay, kiểm rằng sai số OOB bám sát sai số trên dữ liệu mới, và rằng early stopping giữ đúng các cây tới bước tốt nhất trên validation.

:::exercise bagging-boosting

## Tóm tắt

- Trung bình nhiều cây giảm phương sai tới sàn $\rho\sigma_T^2$ và không giảm độ chệch. Random forest hạ $\rho$ nhưng làm từng cây kém đi, nên số đặc trưng xét ở mỗi nút là siêu tham số cần chọn.
- Sai số out-of-bag gần như miễn phí, nhưng bi quan khi còn ít cây.
- Boosting cộng dần cây nông theo gradient âm của loss nên giảm được độ chệch, và có thể quá khớp. Dùng learning rate nhỏ và chọn số cây bằng early stopping.
- Phạt $\lambda$ co giá trị lá như ridge, mạnh nhất ở lá ít dữ liệu; $\gamma$ là gain tối thiểu để giữ một phép chia.
- Gradient boosting là baseline đầu tiên cho dữ liệu bảng, nhưng vẫn không ngoại suy được.
