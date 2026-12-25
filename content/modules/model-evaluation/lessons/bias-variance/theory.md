# Đánh đổi độ chệch và phương sai

Hai bài trước đo sai số của một mô hình cho đúng. Bài này hỏi sai số đó **từ đâu ra**, và vì vậy phải sửa theo hướng nào. Mục 2.3, bài 2 đã phân rã sai số bình phương trung bình của một ước lượng thành độ chệch bình phương cộng phương sai; mục 4.1, bài 3 thấy hình chữ U khi tăng phạt ridge.

Ở đây ta làm cùng việc cho cả một **quy trình học**: chứng minh phân rã, đo từng thành phần bằng mô phỏng, đọc learning curve và validation curve để quyết định thêm dữ liệu hay đổi mô hình, rồi xem double descent, hiện tượng khiến bức tranh chữ U cổ điển không đủ để giải thích vì sao mô hình rất lớn vẫn dự đoán tốt trên dữ liệu mới.

## Phân rã sai số kỳ vọng

Dữ liệu sinh từ $y = f(x) + \varepsilon$ với $\mathbb{E}[\varepsilon] = 0$, $\operatorname{Var}(\varepsilon) = \sigma^2$, nhiễu độc lập với mọi thứ khác. Một quy trình học nhận tập huấn luyện $D$ và trả về hàm $\hat f_D$. Tập $D$ là ngẫu nhiên (nhiễu trong nhãn, và có thể cả các điểm $x$ được chọn), nên $\hat f_D(x)$ là một biến ngẫu nhiên. Ký hiệu $\bar f(x) = \mathbb{E}_D[\hat f_D(x)]$ là dự đoán trung bình trên mọi tập huấn luyện có thể.

Sai số kỳ vọng tại một điểm $x$, trên một nhãn mới $y$ (nhiễu mới, độc lập với $D$):

$$\mathbb{E}_{D,\varepsilon}\big[(y - \hat f_D(x))^2\big] = \underbrace{\sigma^2}_{\text{nhiễu}} + \underbrace{\big(f(x) - \bar f(x)\big)^2}_{\text{độ chệch}^2} + \underbrace{\mathbb{E}_D\big[(\hat f_D(x) - \bar f(x))^2\big]}_{\text{phương sai}}.$$

Chứng minh: viết $y - \hat f_D = \varepsilon + (f - \bar f) + (\bar f - \hat f_D)$ rồi bình phương. Ba số hạng chéo đều có kỳ vọng 0: $\varepsilon$ có trung bình 0 và độc lập với $D$; $f - \bar f$ là hằng số theo $D$ còn $\mathbb{E}_D[\bar f - \hat f_D] = 0$ theo định nghĩa của $\bar f$. Chỉ còn ba bình phương. Lấy trung bình theo $x$ trên phân phối kiểm tra thì được cùng phân rã đó cho sai số kiểm tra kỳ vọng.

Ba điều cần đọc đúng từ công thức:

- **Nhiễu** $\sigma^2$ là sàn không giảm được với bất kỳ mô hình nào dùng cùng đặc trưng $x$. Muốn hạ nó phải thêm thông tin vào $x$, không phải đổi mô hình.
- **Độ chệch** đo xem quy trình, tính trung bình trên mọi tập huấn luyện, sai lệch bao nhiêu so với hàm thật: mô hình quá cứng (đường thẳng cho một hình sin) có độ chệch lớn dù có bao nhiêu dữ liệu.
- **Phương sai** đo xem kết quả dao động bao nhiêu khi đổi tập huấn luyện: mô hình quá linh hoạt học theo nhiễu của từng tập cụ thể. Phương sai giảm khi có thêm dữ liệu; với một họ hàm cố định (số tham số cố định), độ chệch không giảm khi thêm dữ liệu.

Kỳ vọng lấy theo **tập huấn luyện**, không theo tham số của một mô hình cố định. Với một bộ dữ liệu duy nhất, ta không thấy được độ chệch hay phương sai; ta chỉ thấy tổng. Muốn tách chúng ra phải mô phỏng, hay dựa vào bootstrap như một xấp xỉ.

:::question decomp-code

## Đo bằng mô phỏng

Cách đo trực tiếp: cố định 20 điểm $x$ cách đều trên $[0, 1]$, $f(x) = \sin(2\pi x)$, $\sigma = 0{,}2$ (cùng hàm và mức nhiễu như mục 4.1, bài 3). Lặp 4 000 lần: sinh nhãn mới $y = f(x) + \varepsilon$, fit, dự đoán tại 201 điểm kiểm tra. Từ ma trận dự đoán $4\,000 \times 201$: độ chệch bình phương là bình phương hiệu giữa trung bình theo cột và $f$, phương sai là phương sai theo cột, cả hai lấy trung bình trên các điểm kiểm tra. Cột cuối đo trực tiếp sai số trên nhãn kiểm tra có nhiễu mới, để kiểm tra phân rã:

| bậc đa thức | độ chệch² | phương sai | nhiễu | tổng | sai số đo được |
|---|---|---|---|---|---|
| 1 | 0,2049 | 0,0038 | 0,04 | 0,2487 | 0,2490 |
| 3 | 0,0052 | 0,0071 | 0,04 | 0,0523 | 0,0525 |
| 5 | 0,00003 | 0,0104 | 0,04 | 0,0505 | 0,0505 |
| 7 | < 0,00001 | 0,0143 | 0,04 | 0,0543 | 0,0543 |
| 9 | < 0,00001 | 0,0188 | 0,04 | 0,0588 | 0,0588 |
| 12 | < 0,00001 | 0,0331 | 0,04 | 0,0731 | 0,0731 |

Tổng ba thành phần khớp sai số đo được tới chữ số thứ ba. Độ chệch giảm nhanh khi tăng bậc và gần như biến mất từ bậc 5; phương sai tăng đều. Tối ưu ở bậc 5, nơi phần còn lại gần như chỉ là nhiễu.

**Một trường hợp giải tích.** Với bình phương tối thiểu trên $p$ tham số (ở đây $p$ đếm cả hệ số chặn, tức $p + 1$ theo ký hiệu mục 4.1) và các điểm $x$ cố định, dự đoán tại các điểm huấn luyện là $\hat y = H y$ với $H$ là ma trận chiếu (mục 4.1, bài 1). Hiệp phương sai của $\hat y$ là $\sigma^2 H H^\top = \sigma^2 H$, nên phương sai trung bình trên $n$ điểm huấn luyện là $\sigma^2 \operatorname{tr}(H)/n = \sigma^2 p / n$. Bậc 9 có $p = 10$ tham số (9 hệ số và hệ số chặn): $0{,}04 \cdot 10/20 = 0{,}02$, gần với 0,0188 đo trên lưới kiểm tra. Mỗi tham số thêm vào cộng $\sigma^2/n$ vào phương sai; đó là cái giá của sức chứa khi dữ liệu không đổi.

Với **k láng giềng gần nhất** (k-NN: dự đoán là trung bình nhãn của $k$ điểm huấn luyện gần nhất), sức chứa đi theo chiều ngược lại: $k$ càng nhỏ, mô hình càng linh hoạt. Tại một điểm huấn luyện, dự đoán là trung bình của $k$ nhãn độc lập, nên phương sai đúng bằng $\sigma^2/k$ (đo được 0,03997 với $k = 1$, 0,00798 với $k = 5$, so với 0,04 và 0,008). Trên lưới kiểm tra:

| $k$ | độ chệch² | phương sai | tổng (cả nhiễu) |
|---|---|---|---|
| 1 | 0,0046 | 0,0399 | 0,0845 |
| 2 | 0,0047 | 0,0199 | 0,0646 |
| 5 | 0,0276 | 0,0080 | 0,0756 |
| 10 | 0,0893 | 0,0040 | 0,1333 |
| 20 | 0,4975 | 0,0021 | 0,5396 |

Với $k = 20$, mọi dự đoán là trung bình của cả 20 nhãn: phương sai $\sigma^2/20 = 0{,}002$ và độ chệch bằng phương sai của chính hình sin, gần 0,5.

:::question knn-variance

:::question ols-variance

## Sức chứa, learning curve và validation curve

**Sức chứa** (capacity) là mức linh hoạt của họ hàm mà quy trình có thể trả về: bậc đa thức, $1/k$ của k-NN, số tham số, độ sâu của cây (mục 4.3, bài 1), hay nghịch đảo của mức phạt. Tăng sức chứa thường đổi độ chệch lấy phương sai, và điểm tốt nhất phụ thuộc vào lượng dữ liệu: với nhiều dữ liệu hơn, phương sai của mỗi mức sức chứa nhỏ đi và điểm tối ưu dời về phía mô hình phức tạp hơn.

**Learning curve** vẽ sai số huấn luyện và sai số validation theo số mẫu huấn luyện, với mô hình cố định. Mỗi ô dưới đây là trung vị của 300 lần lặp (cùng bài toán, $x$ ngẫu nhiên đều trên $[0, 1]$, validation 5 000 điểm), dạng huấn luyện / validation:

| $n$ | bậc 1 | bậc 3 | bậc 9 |
|---|---|---|---|
| 12 | 0,178 / 0,269 | 0,024 / 0,062 | 0,005 / 310 |
| 20 | 0,205 / 0,257 | 0,033 / 0,054 | 0,019 / 0,669 |
| 50 | 0,221 / 0,246 | 0,041 / 0,048 | 0,031 / 0,053 |
| 100 | 0,230 / 0,241 | 0,042 / 0,046 | 0,036 / 0,044 |
| 1 000 | 0,235 / 0,238 | 0,044 / 0,044 | 0,040 / 0,040 |

Cách đọc:

- **Thiếu khớp** (bậc 1): hai đường gặp nhau sớm ở mức cao (0,24), xa sàn nhiễu 0,04. Thêm dữ liệu không giúp gì; phải tăng sức chứa hay thêm đặc trưng.
- **Quá khớp** (bậc 9 với $n$ nhỏ): sai số huấn luyện dưới cả sàn nhiễu (0,005 với $n = 12$) trong khi sai số validation rất lớn (310 với $n = 12$). Khoảng cách giữa hai đường là phần phương sai. Thêm dữ liệu, thêm regularization, hay giảm sức chứa đều thu hẹp nó.
- Sai số huấn luyện **tăng** theo $n$ (khó nhớ nhiều điểm hơn), sai số validation **giảm**; cả hai tiến về sai số tốt nhất mà họ hàm đạt được. Với bình phương tối thiểu, sai số huấn luyện kỳ vọng là $\sigma^2(1 - p/n)$ khi mô hình đúng dạng ($p$ vẫn đếm cả hệ số chặn), nên nó tiến lên $\sigma^2$ từ dưới.

**Validation curve** vẽ hai sai số theo một siêu tham số với dữ liệu cố định: sai số huấn luyện giảm đơn điệu theo sức chứa, sai số validation hình chữ U. Bảng đầu bài của mục 4.1, bài 3 (MSE theo $\lambda$ của ridge) là một validation curve, và mọi lần chọn siêu tham số ở bài 1 là chọn đáy của đường này trên dữ liệu chưa dùng để fit.

:::question curve-diagnosis

## Double descent

Bức tranh chữ U dự đoán rằng mô hình đủ lớn để nội suy hoàn toàn dữ liệu huấn luyện (sai số huấn luyện bằng 0) sẽ dự đoán tệ trên dữ liệu mới. Mạng nơ-ron hiện đại có nhiều tham số hơn số mẫu, nội suy được dữ liệu huấn luyện, mà vẫn dự đoán tốt trên dữ liệu mới. **Double descent** (Belkin và cộng sự, 2019; Nakkiran và cộng sự, 2019 cho mạng sâu) mô tả điều xảy ra sau ngưỡng nội suy (interpolation threshold).

Mô phỏng với $n = 100$ điểm huấn luyện trong 10 chiều, hàm thật gồm một phần tuyến tính và một phần phi tuyến, nhiễu $\sigma = 0{,}2$ (phương sai 0,04; phương sai của $y$ khoảng 0,67). Đặc trưng là $p$ đặc trưng ReLU ngẫu nhiên $\max(0, w_j^\top x + c_j)/\sqrt{p}$ với $w_j$, $c_j$ rút ngẫu nhiên một lần. Fit bằng bình phương tối thiểu; khi $p > n$ có vô số nghiệm nội suy và ta lấy nghiệm **chuẩn nhỏ nhất** (pseudo-inverse, như ridge với $\lambda \to 0$ ở mục 4.1, bài 3). Trung vị của 30 lần lặp:

| $p$ | MSE huấn luyện | MSE kiểm tra, chuẩn nhỏ nhất | MSE kiểm tra, ridge $\lambda = 0{,}1$ | $\lVert w \rVert$ |
|---|---|---|---|---|
| 10 | 0,343 | 0,418 | 0,416 | 3,9 |
| 40 | 0,064 | **0,201** | 0,162 | 12,1 |
| 80 | 0,014 | 0,339 | 0,126 | 31,0 |
| 100 | 0 | **9,995** | 0,118 | 270,1 |
| 150 | 0 | 0,255 | 0,109 | 31,9 |
| 400 | 0 | 0,136 | 0,097 | 20,6 |
| 10 000 | 0 | **0,111** | 0,090 | 17,4 |

Đường chuẩn nhỏ nhất đi xuống, lên một đỉnh rất cao đúng tại $p = n = 100$, rồi xuống lần thứ hai, và ở $p = 10\,000$ nó tốt hơn cả đáy của chữ U đầu tiên (0,111 so với 0,201) dù sai số huấn luyện bằng 0.

Vì sao có đỉnh: tại $p = n$, ma trận đặc trưng vuông và có giá trị kỳ dị nhỏ nhất gần 0; nghiệm nội suy duy nhất phải dùng hướng gần suy biến đó với hệ số $1/s_{\min}$ rất lớn ($\lVert w \rVert = 270$), đúng hiện tượng khuếch đại nhiễu của mục 4.1, bài 3.

Vì sao đi xuống lần hai: khi $p \gg n$, có rất nhiều nghiệm nội suy, và nghiệm chuẩn nhỏ nhất là cái "trơn" nhất trong số đó; thêm đặc trưng cho nó nhiều hướng hơn để chia nhiễu ra thành nhiều phần nhỏ, chuẩn giảm (17,4 ở $p = 10\,000$) và phương sai giảm theo. Thuật toán chọn nghiệm, ở đây là chuẩn nhỏ nhất, đóng vai một regularization ngầm (implicit bias, mục 4.1, bài 2; dừng sớm như ridge, mục 4.1, bài 3); gradient descent khởi tạo từ 0 trên bình phương tối thiểu hội tụ về đúng nghiệm này.

Cột ridge cho thấy đỉnh không phải tất yếu: với một chút phạt, sai số giảm đơn điệu theo $p$. Đỉnh xuất hiện khi không có regularization đúng tại ngưỡng nội suy. Câu "thêm tham số luôn làm tăng phương sai" chỉ đúng khi số tham số đo được sức chứa; với mô hình quá tham số hóa, thước đo đúng là chuẩn của nghiệm.

:::question double-descent

## Ý nghĩa với LLM

**Scaling law như một phân rã.** Mục 4.1, bài 1 fit loss theo dạng có sàn $L = E + A N^{-\alpha}$. Dạng đầy đủ của Chinchilla (Hoffmann và cộng sự, 2022) có thêm một số hạng theo số token huấn luyện $D$: $L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$.

Đọc theo bài này: $E$ là phần nhiễu, entropy của chính văn bản mà không mô hình nào giảm được; $A N^{-\alpha}$ là phần do sức chứa hữu hạn, giảm khi mô hình lớn hơn, giống độ chệch; $B D^{-\beta}$ là phần do số token và số bước tối ưu hữu hạn (mô hình không được huấn luyện tới hội tụ), giảm khi thêm token; nó không phải phương sai theo nghĩa của bài này. Đây là một cách đọc gần đúng chứ không phải phân rã chính xác, nhưng nó trả lời đúng câu hỏi thực tế: với ngân sách compute cố định, chia cho tham số hay cho token.

Kết luận của Chinchilla là tăng cả hai cùng nhau. Quy tắc kinh nghiệm khoảng 20 token cho mỗi tham số đến từ hai cách ước lượng đầu của bài báo (mô hình Chinchilla 70B huấn luyện trên 1,4 nghìn tỉ token); cách thứ ba, fit trực tiếp $L(N, D)$, cho một tỉ lệ khác.

**Một epoch thì gần như không có khoảng cách.** Tiền huấn luyện LLM thường chỉ đi qua dữ liệu khoảng một lần; mỗi batch là dữ liệu chưa thấy, nên loss huấn luyện gần như bằng loss validation, và learning curve chỉ còn một đường. Phần "phương sai" theo nghĩa quá khớp ít xuất hiện; vấn đề là thiếu sức chứa và thiếu compute. Khi dữ liệu chất lượng cao cạn, phải lặp lại: Muennighoff và cộng sự (2023) đo được rằng lặp lại tới khoảng 4 epoch gần như tương đương dữ liệu mới, còn lặp nhiều hơn thì lợi ích giảm nhanh. Đó là lúc khoảng cách giữa hai đường quay lại.

**Fine-tune trên tập nhỏ là chế độ cổ điển.** SFT trên vài nghìn ví dụ, reward model trên vài chục nghìn cặp, probe trên vài trăm câu: ở đây learning curve và validation curve của bài này áp dụng nguyên vẹn. Loss validation đi lên trong khi loss huấn luyện tiếp tục giảm là dấu hiệu học thuộc; dừng sớm, giảm learning rate, LoRA (mục 2.1, bài 4) hay thêm dữ liệu là các cách giảm phương sai.

**Double descent theo epoch.** Nakkiran và cộng sự (2019) cũng thấy đỉnh theo **số epoch**, không chỉ theo cỡ mô hình, đặc biệt khi nhãn có nhiễu: sai số kiểm tra giảm, tăng khi mô hình bắt đầu nội suy nhãn nhiễu, rồi giảm lại. Nhìn thấy loss validation tăng ở giữa quá trình huấn luyện không luôn có nghĩa là phải dừng; nó có nghĩa là phải đo tiếp trên dữ liệu chưa dùng, đúng như bài 1.

:::question llm-scaling

## Bài tập

Bài tập dựng một bộ mô phỏng đo độ chệch, phương sai và nhiễu cho một quy trình học bất kỳ, cùng learning curve và validation curve:

- `polynomial_fit_predict` và `knn_fit_predict`: hai quy trình học một chiều với hợp đồng chính xác (bình phương tối thiểu chuẩn nhỏ nhất, cắt hòa theo chỉ số).
- `simulate_predictions`: ma trận dự đoán trên nhiều tập huấn luyện sinh từ cùng một luồng số ngẫu nhiên.
- `decompose`: độ chệch bình phương, phương sai và nhiễu.
- `learning_curve` và `validation_curve`.

Test kiểm tra phân rã cộng lại đúng sai số đo được trên nhãn mới, và các trường hợp giải tích $\sigma^2/n$, $\sigma^2 p/n$, $\sigma^2/k$ của bài.

:::exercise bias-variance-simulation

## Tóm tắt

- Sai số kỳ vọng là nhiễu cộng độ chệch bình phương cộng phương sai, với kỳ vọng lấy theo tập huấn luyện. Một bộ dữ liệu chỉ cho thấy tổng; muốn tách phải mô phỏng.
- Hai đường learning curve gặp nhau ở mức cao thì tăng sức chứa hay thêm đặc trưng; còn cách xa nhau thì thêm dữ liệu, thêm regularization hay giảm sức chứa.
- Không regularization, sai số có đỉnh tại ngưỡng nội suy rồi có thể giảm lần nữa. Ở vùng quá tham số hóa, chuẩn của nghiệm đo sức chứa đúng hơn số tham số.
- Tiền huấn luyện một epoch gần như không có khoảng cách giữa hai loss; fine-tune trên tập nhỏ thì có. Mục 9.1, bài 3 fit scaling law.
