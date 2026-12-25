# Word embeddings

Mô hình n-gram của bài 1 coi mỗi token là một ký hiệu rời: biết "nhanh" theo sau "rất" không nói gì về "chậm" theo sau "rất". Để khái quát từ ngữ cảnh này sang ngữ cảnh tương tự, mô hình cần biết hai từ **giống nhau** ra sao, tức là cần biểu diễn mỗi từ bằng một vector sao cho từ giống nhau có vector gần nhau. Mục 2.1, bài 1 đã dùng cosine trên vector, và mục 4.4 đã đo các embedding câu thật (chuẩn hóa, bất đẳng hướng, PCA); bài này trả lời câu hỏi đứng trước đó: **các vector đó học từ đâu**.

Hai họ phương pháp, đếm rồi phân rã ma trận (PPMI và SVD) và dự đoán (word2vec skip-gram với negative sampling), hóa ra tối ưu gần như cùng một đại lượng. Cuối bài nối chúng với ma trận embedding của một LLM.

Số đo trong bài dùng cùng bản chụp 74 bài lý thuyết của Lab như bài 1, tách thành từ: chữ thường, mỗi chuỗi chữ hoặc số liền nhau là một từ (tiếng Việt viết cách theo âm tiết, nên "ma trận" là hai từ). Có 193 492 từ, 6 459 từ khác nhau; giữ 2 475 từ xuất hiện ít nhất 5 lần, phủ 186 864 vị trí. Các từ hiếm bị bỏ khỏi dãy trước khi lấy cửa sổ, như mã word2vec làm, nên một cửa sổ có thể trải qua nhiều từ hơn trong văn bản gốc.

## Giả thuyết phân bố

Ý tưởng nền tảng là **giả thuyết phân bố** (distributional hypothesis, Harris, 1954): các từ xuất hiện trong ngữ cảnh giống nhau có nghĩa giống nhau. Câu hay được trích của Firth (1957), "You shall know a word by the company it keeps", nói cùng điều đó. "nhanh" và "chậm" là trái nghĩa, nhưng cùng đứng sau "rất", "chạy", "hơn": theo nghĩa phân bố, chúng rất gần nhau. Đây là một giới hạn cần nhớ: embedding học từ ngữ cảnh đo **sự thay thế được cho nhau** trong câu, không đo đồng nghĩa.

Một từ được biểu diễn bằng phân phối các ngữ cảnh của nó. Cách đơn giản nhất: ngữ cảnh là các từ trong một **cửa sổ** $\pm L$ vị trí. Ma trận đồng xuất hiện (co-occurrence) $M$ cỡ $V \times V$ có $M_{wc}$ là số cặp vị trí $(i, j)$ với $1 \le |i - j| \le L$, từ $w$ ở $i$ và từ $c$ ở $j$. Ma trận đối xứng, và với $L = 2$ mỗi vị trí góp 4 cặp (trừ ở hai đầu), nên trên kho của Lab có 747 450 cặp. Chỉ 4,42 % số ô khác 0: ma trận rất thưa, giống bảng n-gram.

## PMI và PPMI

Số đếm thô bị các từ phổ biến chi phối: "của", "là", "một" đứng cạnh mọi thứ. Đại lượng cần đo là $w$ và $c$ đi cùng nhau **nhiều hơn mức ngẫu nhiên** bao nhiêu. Đó là **thông tin tương hỗ điểm** (pointwise mutual information, PMI):

$$\text{PMI}(w, c) = \log \frac{P(w, c)}{P(w)\,P(c)} = \log \frac{M_{wc} \cdot N}{\#w \cdot \#c},$$

với $N$ là tổng các ô, $\#w$ và $\#c$ là tổng hàng và tổng cột. PMI bằng 0 khi $w$ và $c$ độc lập; kỳ vọng của nó theo $P(w, c)$ chính là thông tin tương hỗ của mục 2.3, bài 3.

Tính tay trên kho của Lab: "ma" và "trận" đứng gần nhau 323 lần, tổng hàng của "ma" là 1 288, của "trận" là 1 284. $\text{PMI} = \ln(323 \cdot 747\,450 / (1\,288 \cdot 1\,284)) = \ln 146 = 4{,}98$: cặp này xuất hiện nhiều gấp 146 lần mức độc lập. "của" và "ma" đứng gần nhau 43 lần, nhưng "của" quá phổ biến (tổng hàng 9 748), nên PMI chỉ 0,94. "là" và "của": 150 lần, PMI 0,14, gần như độc lập.

Hai sửa đổi làm PMI dùng được:

- **PPMI** (positive PMI): $\max(\text{PMI}, 0)$, và 0 ở các ô chưa từng gặp (PMI của chúng là $-\infty$). Giá trị âm ("hai từ này tránh nhau") cần rất nhiều dữ liệu mới ước lượng tin cậy được, nên bỏ đi. Kết quả vẫn thưa.
- **Làm trơn phân phối ngữ cảnh** (context distribution smoothing, Levy, Goldberg và Dagan, 2015): thay $P(c)$ bằng $P_\alpha(c) = \#c^\alpha / \sum_{c'} \#c'^\alpha$ với $\alpha = 0{,}75$. PMI ưu ái ngữ cảnh hiếm (mẫu số nhỏ); nâng xác suất của chúng lên làm giảm sự ưu ái đó. Ví dụ: "descent" xuất hiện ít (tổng cột 200), nên PMI(gradient, descent) giảm từ 4,52 xuống 4,18 khi làm trơn, trong khi PMI(là, của) với ngữ cảnh rất phổ biến tăng từ 0,14 lên 0,78. Giá trị 0,75 mượn từ word2vec (phần sau).

:::question pmi-by-hand

## SVD cắt ngắn: từ hàng thưa tới vector dày

Mỗi hàng của ma trận PPMI đã là một vector biểu diễn từ, nhưng có $V$ chiều và hầu hết bằng 0: hai từ đồng nghĩa có ngữ cảnh chung ít khi trùng đúng ô sẽ có cosine thấp. Phân rã giá trị kỳ dị cắt ngắn (mục 2.1, bài 4) $\text{PPMI} \approx U_d \Sigma_d Q_d^\top$ cho xấp xỉ hạng $d$ tốt nhất (Eckart–Young; ở đây $Q$ thay cho $V$ của mục 2.1, bài 4, vì $V$ đã là kích thước từ vựng), và embedding của các từ là các hàng của

$$E = U_d\, \Sigma_d^{\,\beta},$$

với số mũ $\beta$ thường là 0,5 (chia đều $\Sigma$ cho từ và ngữ cảnh, $E E^\top$ khớp ma trận khi nó nửa xác định dương) hoặc 0 (chỉ giữ hướng); Levy, Goldberg và Dagan (2015) khuyên không dùng $\beta = 1$, phân rã "đúng" theo sách giáo khoa, mà dùng một biến thể đối xứng ($\beta = 0$ hay 0,5), tốt hơn rõ trên các tác vụ ngữ nghĩa. Phép chiếu xuống $d$ chiều buộc các từ có ngữ cảnh **tương tự** (không cần trùng) dùng chung các hướng.

Thí nghiệm: PPMI cửa sổ 2, $\alpha = 0{,}75$, SVD tới $d = 100$, $\beta = 0{,}5$, hàng chuẩn hóa về độ dài 1, láng giềng theo cosine:

| từ | láng giềng gần nhất (cosine) |
|---|---|
| gradient | loss 0,52, backward 0,52, descent 0,52, forward 0,50, bước 0,50 |
| numpy | float64 0,54, pytorch 0,53, np 0,52, dtype 0,51, torch 0,51 |
| nhanh | hơn 0,66, chậm 0,63, rất 0,56, ram 0,51, nhỏ 0,48 |
| tăng | giảm 0,74, dần 0,58, quá 0,51, learning 0,49 |
| lớn | nhỏ 0,68, nhất 0,57, hơn 0,54, rất 0,50 |
| thread | race 0,74, tsan 0,67, jthread 0,64, payload 0,63 |

Với chưa tới 200 000 từ, các láng giềng đã phản ánh chủ đề (thread với race và TSan, numpy với dtype và torch) và vai trò ngữ pháp ("tăng" gần "giảm", "lớn" gần "nhỏ": đúng giới hạn "thay thế được, không đồng nghĩa" ở trên). Cũng có nhiễu: "nhanh" gần "ram" vì cụm "RAM nhanh" lặp lại vài lần. Cùng phép SVD trên $\log(1 + M)$ thay cho PPMI cho láng giềng của "token" là "bước", "model", "layer", "bản": các từ phổ biến lấn át, đúng thứ PMI loại bỏ.

:::question svd-pipeline

## word2vec: skip-gram với negative sampling

Mikolov và cộng sự (2013) đi đường khác: học vector bằng cách **dự đoán**. Mỗi từ có hai vector, $\mathbf{w}$ khi nó là từ trung tâm và $\mathbf{c}$ khi nó là ngữ cảnh (hai ma trận $W$ và $C$ cỡ $V \times d$). Skip-gram gốc mô hình hóa $p(c \mid w) = \text{softmax}(\mathbf{c}^\top \mathbf{w})$ trên cả từ vựng, mỗi bước tốn $V$ tích vô hướng.

**Negative sampling** (lấy mẫu âm) thay bài toán đó bằng phân loại nhị phân: cặp $(w, c)$ thật trong cửa sổ có nhãn 1, và $k$ từ $c_1, \dots, c_k$ rút ngẫu nhiên từ một phân phối nhiễu $P_n$ có nhãn 0 ($k$ ở đây là số mẫu âm, không phải hằng số của add-k ở bài 1). Hàm mục tiêu cho mỗi cặp, viết thành loss cần cực tiểu, là

$$\ell(w, c) = -\log \sigma(\mathbf{w}^\top \mathbf{c}) - \sum_{i=1}^{k} \log \sigma(-\mathbf{w}^\top \mathbf{c}_i), \qquad c_i \sim P_n,$$

với $\sigma$ là hàm sigmoid. Mô hình này gọi tắt là SGNS (skip-gram with negative sampling). Mỗi bước chỉ tốn $k + 1$ tích vô hướng. Gradient gọn vì $\frac{d}{dx}\log\sigma(x) = \sigma(-x) = 1 - \sigma(x)$:

$$\frac{\partial \ell}{\partial \mathbf{w}} = (\sigma(\mathbf{w}^\top\mathbf{c}) - 1)\,\mathbf{c} + \sum_i \sigma(\mathbf{w}^\top\mathbf{c}_i)\,\mathbf{c}_i,\qquad \frac{\partial \ell}{\partial \mathbf{c}} = (\sigma(\mathbf{w}^\top\mathbf{c}) - 1)\,\mathbf{w},\qquad \frac{\partial \ell}{\partial \mathbf{c}_i} = \sigma(\mathbf{w}^\top\mathbf{c}_i)\,\mathbf{w}.$$

Trong một batch, một từ thường xuất hiện nhiều lần (cùng từ trung tâm, hay cùng một mẫu âm phổ biến), nên gradient phải **cộng dồn** vào đúng hàng: scatter-add với `np.add.at`, không phải `grad[ids] += g` (mục 5.1, bài 3).

Ba chi tiết của bài báo gốc (Mikolov và cộng sự, 2013, bài về negative sampling):

- **Phân phối nhiễu** $P_n(c) \propto \#c^{3/4}$: nhóm tác giả báo rằng nó tốt hơn rõ rệt cả phân phối unigram lẫn phân phối đều. Lũy thừa 3/4 làm phẳng phân phối: với số đếm 1, 16 và 81, tỉ lệ unigram là 1 : 16 : 81 còn sau lũy thừa là 1 : 8 : 27.
- **Số mẫu âm** $k$: từ 5 tới 20 cho tập dữ liệu nhỏ, 2 tới 5 cho tập lớn.
- **Lấy mẫu bớt từ phổ biến** (subsampling): mỗi lần xuất hiện của từ $w$ bị bỏ với xác suất $1 - \sqrt{t / f(w)}$, $f(w)$ là tần suất tương đối, $t$ khoảng $10^{-5}$. Từ như "của" mang ít thông tin về hàng xóm của nó, và bỏ bớt chúng vừa nhanh hơn vừa làm vector của từ hiếm tốt hơn. Ngưỡng này được chọn cho kho hàng tỉ từ: áp $t = 10^{-5}$ lên kho của Lab thì mọi từ trong 2 475 từ đều bị lấy mẫu bớt và 88 % số vị trí bị bỏ. Mã word2vec đã công bố và gensim dùng một công thức hơi khác, bỏ với xác suất $1 - \sqrt{t/f} - t/f$, và mặc định $t = 10^{-3}$, ngưỡng hợp với kho nhỏ như kho của Lab: chỉ 68 từ phổ biến nhất bị chạm và 14 % số vị trí bị bỏ (công thức của bài báo với cùng $t$: 235 từ, 26 %).

:::question noise-distribution

:::question subsampling

Huấn luyện SGNS trên cùng kho, cửa sổ 2, $d = 100$, $k = 5$, 6 epoch trên 747 450 cặp, SGD theo batch 512 dùng gradient ở trên. Loss mỗi cặp giảm từ 2,78 (epoch 1) xuống 2,15 (epoch 6). Láng giềng của "gradient" là "minibatch", "cross_entropy", "descent", "p95", "noise"; của "softmax" là "log_softmax", "online", "lse"; của "tăng" là "vọt", "giảm". Trên kho nhỏ này, SGNS sau 6 epoch nhiễu hơn PPMI-SVD (láng giềng của "thread" là "lock_guard", "sizeof", "payload", so với "race", "tsan", "jthread" của PPMI-SVD) và trả về nhiều từ hiếm hơn.

## SGNS phân rã ma trận PMI dịch đi $\log k$

Levy và Goldberg (2014) chỉ ra rằng hai cách tiếp cận này gần nhau hơn vẻ ngoài. Cộng loss trên toàn kho: cặp $(w, c)$ xuất hiện $\#(w,c)$ lần với nhãn 1, và mỗi lần $w$ xuất hiện kéo theo $k$ mẫu âm, trong đó $c$ được rút với xác suất $P_n(c)$. Phần của loss chỉ phụ thuộc $x = \mathbf{w}^\top\mathbf{c}$ là

$$-\#(w, c)\,\log\sigma(x) - k\,\#w\,P_n(c)\,\log\sigma(-x).$$

Đạo hàm theo $x$ bằng $-\#(w,c)\,\sigma(-x) + k\,\#w\,P_n(c)\,\sigma(x)$. Cho bằng 0 và dùng $\sigma(x)/\sigma(-x) = e^x$:

$$e^{x} = \frac{\#(w, c)}{k\,\#w\,P_n(c)} \quad\Longrightarrow\quad \mathbf{w}^\top\mathbf{c} = \log\frac{\#(w,c)\,N}{\#w\,\#c} - \log k = \text{PMI}(w, c) - \log k$$

khi $P_n(c) = \#c / N$. Với $P_n \propto \#c^{3/4}$, vế phải là PMI với phân phối ngữ cảnh đã làm trơn, đúng đại lượng ở phần PPMI. Kết luận: nếu số chiều $d$ đủ lớn để mỗi tích $\mathbf{w}^\top\mathbf{c}$ được chọn tự do, nghiệm tối ưu của SGNS là ma trận **PMI dịch đi $\log k$**; với $d$ nhỏ, SGNS tìm một phân rã hạng thấp có trọng số của ma trận đó. Cặp chưa từng gặp có PMI $= -\infty$, nên SGNS đẩy tích của chúng về âm; PPMI thay bằng 0.

Kiểm tra trên mô hình SGNS vừa huấn luyện: trên 4 057 cặp gặp ít nhất 20 lần, hệ số tương quan giữa $\mathbf{w}^\top\mathbf{c}$ và $\text{PMI}_{0,75} - \ln 5$ là 0,918, sai số tuyệt đối trung bình 0,49 (6 epoch chưa đủ để hội tụ, và $d = 100$ nhỏ hơn nhiều so với 2 475 từ).

Hệ quả thực tế, được Levy, Goldberg và Dagan (2015) kiểm chứng: phần lớn khác biệt giữa word2vec và PPMI-SVD đến từ siêu tham số (cửa sổ, làm trơn $\alpha$, subsampling, $\beta$), không từ bản chất "dự đoán" hay "đếm"; chuyển các lựa chọn đó sang PPMI và SVD cho mức cải thiện tương tự. Khuyến nghị của họ: luôn làm trơn với $\alpha = 0{,}75$, và coi SGNS là một baseline vững, rẻ về bộ nhớ. GloVe (Pennington và cộng sự, 2014) làm trực tiếp việc đó: hồi quy có trọng số của $\mathbf{w}^\top\mathbf{c} + b_w + b_c$ theo $\log \#(w, c)$.

:::question shifted-pmi

## Analogy và cách đánh giá

Embedding nổi tiếng nhờ **analogy**: "man : king :: woman : ?" được giải bằng tìm $x$ có vector gần nhất với $\mathbf{king} - \mathbf{man} + \mathbf{woman}$. Với vector đã chuẩn hóa về độ dài 1, cách làm thông dụng (3CosAdd) chọn

$$x = \arg\max_{x \notin \{a, b, c\}}\; \hat{\mathbf{x}}^\top(\hat{\mathbf{b}} - \hat{\mathbf{a}} + \hat{\mathbf{c}}).$$

Ở phần này $a, b, c$ là ba từ đã cho của analogy và $x$ là từ cần tìm (không phải từ ngữ cảnh và tích vô hướng của các phần trước). Điều kiện $x \notin \{a, b, c\}$ là then chốt, và bài báo giới thiệu bộ analogy (Mikolov, Chen, Corrado và Dean, 2013) nói rõ họ loại các từ đầu vào khỏi tìm kiếm.

Lý do là một số hạng tự tương đồng. Với vector đơn vị, điểm của chính $b$ là $1 + \hat{\mathbf b}^\top\hat{\mathbf c} - \hat{\mathbf a}^\top\hat{\mathbf b}$ và của $c$ là $1 + \hat{\mathbf b}^\top\hat{\mathbf c} - \hat{\mathbf a}^\top\hat{\mathbf c}$: mỗi từ đầu vào được cộng cosine với chính nó (bằng 1), còn đáp án thật chỉ có các cosine nhỏ hơn 1. Nên kết quả thường là $c$, hoặc $b$ khi $a$ gần $c$ hơn gần $b$. Linzen (2016) báo rằng trên bộ analogy đó, không loại thì 93 % số câu trả về $c$ và 5 % trả về $b$.

Đo trên kho của Lab với 8 analogy tự chọn có cả bốn từ trong từ vựng: "tăng : giảm :: lớn : nhỏ", "nhanh : chậm :: lớn : nhỏ", "float32 : float16 :: 4 : 2", "train : eval :: huấn : đánh", "forward : backward :: trước : sau", "min : max :: nhỏ : lớn", "đúng : sai :: dương : âm", "thêm : bớt :: tăng : giảm".

| embedding | đúng (loại từ đầu vào) | đúng (không loại) | trả về một từ đầu vào (không loại) |
|---|---|---|---|
| PPMI-SVD, $d = 100$ | 5 / 8 | 0 / 8 | 8 / 8 (6 lần $c$, 2 lần $b$) |
| SGNS, $d = 100$ | 3 / 8 | 0 / 8 | 8 / 8 (7 lần $c$, 1 lần $b$) |

Không loại từ đầu vào, cả 16 lần đều trả về một trong ba từ đã cho, và đúng như phân tích ở trên: kết quả là $b$ ở đúng những lần $\cos(a, c) > \cos(a, b)$. Ở phần lớn các câu, $a$ và $b$ là cặp trái nghĩa rất gần nhau, nên $c$ thắng. Một phần không nhỏ của "phép tính trên nghĩa" thật ra là "tìm láng giềng của $c$ mà không được chọn chính $c$". Tám câu là quá ít để kết luận PPMI-SVD tốt hơn; bảng chỉ cho thấy cái bẫy.

**Đánh giá.** Có hai loại. **Nội tại** (intrinsic): độ tương quan hạng giữa cosine và điểm tương tự do người chấm trên các cặp từ, hay độ chính xác analogy; bộ analogy của Mikolov, Chen, Corrado và Dean có câu hỏi ngữ nghĩa (thủ đô, quốc gia) và ngữ pháp ("quick : quickly :: slow : slowly"). **Ngoại tại** (extrinsic): dùng embedding trong một tác vụ thật và đo tác vụ đó. Hai loại thường không xếp hạng phương pháp giống nhau; với một hệ LLM, chỉ đánh giá trên tác vụ cuối cùng (tìm kiếm, phân loại) mới quyết định. Mục 10.1, bài 1 làm việc đó cho embedding dùng trong tìm kiếm.

:::question analogy-exclusion

## Từ word embedding tới ma trận embedding của LLM

word2vec cho mỗi **từ** một vector cố định: **embedding tĩnh** (static). "ma" trong "ma trận" và "ma" trong "con ma" nhận cùng một vector; trên kho của Lab, láng giềng gần nhất của "ma" theo PPMI-SVD là "trận" (cosine 0,97), vì nghĩa kia không xuất hiện. Từ không có trong từ vựng thì không có vector; fastText (Bojanowski và cộng sự, 2017) xử lý bằng cách biểu diễn từ là tổng vector của các n-gram ký tự của nó, nên dựng được vector cho từ chưa gặp.

LLM giữ đúng cấu trúc đó ở tầng đầu: ma trận embedding $E$ cỡ $V \times d$, mỗi **token** (không phải từ; tokenizer là mục 7.1) một hàng, tra bằng chỉ số. Ba khác biệt:

- $E$ không được huấn luyện riêng mà cùng với toàn bộ mạng, bằng gradient của loss dự đoán token kế tiếp (bài 3 làm điều này với một MLP).
- Các lớp phía sau biến vector tĩnh thành **vector theo ngữ cảnh** (contextual): sau vài lớp attention, "ma" của "ma trận" và của "con ma" có biểu diễn khác nhau. Mục 4.4, bài 2 đã đo cả hai loại trên một mô hình thật: vector token ở lớp 0 và embedding câu ở lớp cuối.
- Lớp đầu ra của LLM cũng là một ma trận $V \times d$, đóng vai trò của $C$ trong word2vec: logit của token $c$ là tích vô hướng giữa trạng thái ẩn và vector đầu ra của $c$. Nhiều mô hình dùng chung hai ma trận (weight tying, mục 5.3, bài 1); bài 3 giải thích vì sao điều đó hợp lý.

Những gì mục 2.1, bài 1 và mục 4.4, bài 2 đã nói về embedding thật (độ dài phản ánh tần suất từ, vector dồn vào một hình nón hẹp, nên trừ trung bình và chuẩn hóa trước khi dùng cosine) áp dụng cho cả vector của bài này.

:::question static-vs-contextual

## Bài tập

Bài tập cài cả hai họ phương pháp bằng NumPy: ma trận đồng xuất hiện theo cửa sổ bằng `np.bincount` cho từng khoảng cách vị trí, PPMI có làm trơn $\alpha$ không phát cảnh báo số học, embedding bằng SVD cắt ngắn với quy ước dấu cố định, phân phối nhiễu $\#c^{3/4}$, loss và gradient của SGNS trên một batch có mẫu âm (gradient cộng dồn đúng vào các hàng lặp lại), loss kỳ vọng của SGNS trên cả kho cho bởi ma trận đếm, và analogy 3CosAdd có hoặc không loại từ đầu vào.

Test kiểm tra các hàm đếm và PPMI với bản tính vòng lặp độc lập, gradient với sai phân hữu hạn, sự ổn định với tích vô hướng cỡ ±1 600, và tái hiện kết quả của Levy và Goldberg: chạy gradient descent bằng gradient của bạn trên loss kỳ vọng với $d = V$, ma trận $WC^\top$ phải hội tụ về đúng $\text{PMI} - \log k$.

:::exercise ppmi-and-sgns

## Tóm tắt

- Embedding học từ ngữ cảnh đo khả năng thay thế cho nhau trong câu, không đo đồng nghĩa: "tăng" nằm gần "giảm".
- PMI so số lần đi cùng nhau với mức độc lập, nên từ phổ biến không còn chi phối. PPMI bỏ giá trị âm vì khó ước lượng tin cậy; SVD cắt ngắn đưa hàng thưa về vector dày.
- Khi số chiều đủ lớn, nghiệm tối ưu của SGNS là ma trận PMI dịch đi $\log k$. Phần lớn khác biệt giữa word2vec và PPMI-SVD đến từ siêu tham số.
- Giải analogy phải loại các từ đầu vào khỏi ứng viên; đánh giá embedding bằng tác vụ cuối cùng.
- Bài 3 học ma trận embedding cùng cả mạng; mục 10.1, bài 1 đánh giá embedding cho tìm kiếm.
