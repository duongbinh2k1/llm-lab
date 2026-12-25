# PCA: phân tích thành phần chính

Một embedding câu có 384 hay 4096 chiều, nhưng dữ liệu thật hiếm khi dùng đều mọi chiều: vài hướng mang phần lớn biến thiên, nhiều hướng gần như chỉ có nhiễu. **Phân tích thành phần chính** (principal component analysis, PCA) tìm các hướng trực chuẩn theo thứ tự giảm dần của phương sai, để chiếu dữ liệu xuống ít chiều hơn mà mất ít thông tin nhất.

Mục 2.1, bài 4 đã dạy SVD và định lý Eckart–Young cho ma trận bất kỳ; bài này áp chúng vào một ma trận dữ liệu: hai cách hiểu PCA, cách tính đúng về số học, chọn số thành phần, chuẩn hóa và whitening, các chỗ PCA đánh lừa, SVD ngẫu nhiên cho ma trận lớn, và cách dùng PCA để đọc không gian embedding, đo cấu trúc hạng thấp của trọng số, và giảm chiều cho tìm kiếm.

## Hai cách nhìn: phương sai lớn nhất và sai số tái tạo nhỏ nhất

Cho ma trận dữ liệu $X$ cỡ $n \times d$ (mỗi hàng một điểm) và trung bình cột $\bar x$. Đặt $X_c = X - \mathbf{1}\bar x^\top$ và ma trận hiệp phương sai mẫu $S = X_c^\top X_c / (n - 1)$.

**Phương sai lớn nhất.** Chiếu mọi điểm lên một hướng đơn vị $w$ cho các số $X_c w$, có phương sai $w^\top S w$. Thành phần chính thứ nhất là hướng làm phương sai đó lớn nhất. Với ràng buộc $\lVert w \rVert = 1$, nhân tử Lagrange cho $Sw = \lambda w$: $w$ là một vector riêng của $S$, và phương sai đạt được chính là trị riêng $\lambda$. Vậy thành phần thứ nhất là vector riêng có trị riêng lớn nhất; thành phần thứ hai là hướng có phương sai lớn nhất trong các hướng vuông góc với thành phần thứ nhất, tức vector riêng thứ hai; và cứ thế.

**Sai số tái tạo nhỏ nhất.** Chọn một không gian con $k$ chiều với cơ sở trực chuẩn $V_k$ ($d \times k$), thay mỗi điểm bằng hình chiếu của nó, $\hat x = \bar x + V_k V_k^\top (x - \bar x)$, và đo tổng bình phương sai số $\lVert X_c - X_c V_k V_k^\top \rVert_F^2$. Theo định lý Pythagore, năng lượng của mỗi điểm chia thành phần nằm trong không gian con cộng phần vuông góc với nó; tổng năng lượng không đổi, nên cực tiểu phần sai số chính là cực đại phần giữ lại, tức tổng phương sai theo $k$ hướng.

Hai cách nhìn cho cùng một nghiệm. Eckart–Young (mục 2.1, bài 4) nói luôn nghiệm và sai số: $k$ vector kỳ dị phải đầu tiên của $X_c$, sai số $\sum_{i > k} \sigma_i^2$.

**Ví dụ tính tay.** Bốn điểm $(18, 4)$, $(2, -8)$, $(7, 2)$, $(13, -6)$. Trung bình $(10, -2)$, dữ liệu đã trừ trung bình là $(8, 6)$, $(-8, -6)$, $(-3, 4)$, $(3, -4)$. Khi đó

$$X_c^\top X_c = 2\begin{pmatrix} 64 + 9 & 48 - 12 \\ 48 - 12 & 36 + 16 \end{pmatrix} = \begin{pmatrix} 146 & 72 \\ 72 & 104 \end{pmatrix},$$

vết 250, định thức $146 \cdot 104 - 72^2 = 10\,000$, nên hai trị riêng là 200 và 50 (tổng 250, tích 10 000), giá trị kỳ dị $\sqrt{200} \approx 14{,}14$ và $\sqrt{50} \approx 7{,}07$. Thành phần thứ nhất là $(0{,}8; 0{,}6)$, thứ hai $(-0{,}6; 0{,}8)$. Phương sai giải thích là $200/3 \approx 66{,}7$ và $50/3 \approx 16{,}7$, tỉ lệ 0,8 và 0,2. Điểm số (scores) của bốn điểm trên thành phần thứ nhất là $10, -10, 0, 0$ và trên thành phần thứ hai là $0, 0, 5, -5$: hai trục mới không tương quan với nhau. Giữ một thành phần, sai số tái tạo là $5^2 + 5^2 = 50$, đúng bằng trị riêng bị bỏ.

:::question pca-by-hand

## Tính PCA bằng SVD của dữ liệu đã trừ trung bình

Với SVD mỏng $X_c = U \Sigma V^\top$:

- các hàng của $V^\top$ là các **thành phần chính** (vector riêng của $S$);
- điểm số là $X_c V = U \Sigma$, nên cột $i$ của điểm số có tổng bình phương $\sigma_i^2$ và các cột không tương quan;
- **phương sai giải thích** (explained variance) của thành phần $i$ là $\sigma_i^2 / (n - 1)$, và **tỉ lệ phương sai giải thích** là $\sigma_i^2 / \sum_j \sigma_j^2$.

**Vì sao không phân tích trị riêng của $S$.** Cùng lý do normal equations mất chữ số ở mục 4.1, bài 1 ($\kappa(X^\top X) = \kappa(X)^2$): hai cách cho cùng kết quả về toán, nhưng dựng $X_c^\top X_c$ bình phương số điều kiện: một giá trị kỳ dị nhỏ hơn giá trị lớn nhất $10^8$ lần thành một trị riêng nhỏ hơn $10^{16}$ lần, ngang sai số làm tròn của float64. Với một ma trận $1\,000 \times 5$ có giá trị kỳ dị biết trước:

| giá trị kỳ dị thật | 1 | $10^{-2}$ | $10^{-4}$ | $10^{-6}$ | $10^{-8}$ |
|---|---|---|---|---|---|
| sai số tương đối, SVD của $X$ | 0 | $5 \cdot 10^{-16}$ | $2 \cdot 10^{-15}$ | $3 \cdot 10^{-13}$ | $2 \cdot 10^{-11}$ |
| sai số tương đối, trị riêng của $X^\top X$ | $3 \cdot 10^{-16}$ | $7 \cdot 10^{-14}$ | $8 \cdot 10^{-10}$ | $1{,}2 \cdot 10^{-5}$ | 100 % |

Trị riêng nhỏ nhất ra $-9{,}6 \cdot 10^{-17}$, một số âm không có nghĩa. Với PCA để giảm chiều, các thành phần nhỏ thường bị bỏ nên sai số này ít khi gây hại; nhưng nó gây hại khi cần các thành phần nhỏ (whitening, nghịch đảo hiệp phương sai) hay khi dữ liệu là float32. scikit-learn và bài tập của bài này đều dùng SVD của $X_c$.

**Ba quy ước phải cố định.**

- **Trung bình của dữ liệu huấn luyện.** Điểm mới được biến đổi bằng $(x - \bar x_\text{train}) V_k$, không trừ trung bình của chính lô mới. Như chuẩn hóa ở mục 4.1, bài 1, mọi thứ PCA học từ dữ liệu đều chỉ học trên phần huấn luyện; fit PCA trên toàn bộ dữ liệu là một dạng rò rỉ (mục 4.2, bài 1).
- **Dấu.** Nếu $(u_i, v_i)$ là một cặp kỳ dị thì $(-u_i, -v_i)$ cũng vậy, và thư viện LAPACK có thể trả về dấu khác nhau trên hai máy hay hai phiên bản. Hai lần chạy cho cùng không gian con nhưng điểm số đổi dấu: một bộ phân loại huấn luyện trên điểm số cũ sẽ hỏng trên điểm số mới. Quy ước của bài tập: mỗi thành phần được lật để phần tử có trị tuyệt đối lớn nhất là dương (hàm `svd_flip` của scikit-learn có một lựa chọn làm đúng như vậy).
- **Mẫu số.** $n - 1$ cho phương sai giải thích, như phương sai mẫu không chệch; tỉ lệ thì không phụ thuộc mẫu số.

Chi phí: SVD mỏng của $X_c$ tốn $O(nd \min(n, d))$. Với $n$ lớn và $d$ vừa phải đó là vài phép nhân ma trận, nhưng khi cả hai cùng lớn thì cần SVD ngẫu nhiên ở phần sau.

:::question svd-not-covariance

## Phương sai giải thích và chọn số thành phần

Đường **tỉ lệ phương sai giải thích cộng dồn** cho biết $k$ thành phần đầu giữ bao nhiêu phần năng lượng của dữ liệu đã trừ trung bình; mục 2.1, bài 4 gọi nó là đường cộng dồn năng lượng. Cách chọn $k$ phổ biến nhất là $k$ nhỏ nhất giữ một ngưỡng (90 %, 95 %, 99 %). Một cách khác là tìm khuỷu tay của biểu đồ tỉ lệ theo thứ tự (scree plot). Cả hai chỉ là quy ước: ngưỡng đúng là ngưỡng mà bài toán phía sau (recall, accuracy, kích thước bộ nhớ) chấp nhận.

Hình dạng phổ quyết định PCA có ích hay không. Ba bộ dữ liệu thật:

| dữ liệu | $n \times d$ | thành phần 1 | 10 thành phần đầu | $k$ cho 90 % | $k$ cho 99 % |
|---|---|---|---|---|---|
| embedding câu, MiniLM | $4\,836 \times 384$ | 0,086 | 0,334 | 110 | 232 |
| ma trận embedding token, MiniLM | $250\,037 \times 384$ | 0,014 | 0,092 | 294 | 366 |
| ma trận embedding token, văn bản của CLIP ViT-L/14 | $49\,408 \times 768$ | 0,013 | 0,055 | 640 | 746 |

Embedding câu là đầu ra của mô hình `paraphrase-multilingual-MiniLM-L12-v2` (trung bình các vector token ở lớp cuối, như sentence-transformers làm), tính bằng một lượt forward viết bằng NumPy (tokenizer tự cài, xấp xỉ tokenizer gốc) trên 4 836 câu văn xuôi tiếng Việt lấy từ các bài lý thuyết và tài liệu thiết kế của trang này lúc viết bài. Phổ của nó dốc hơn hẳn: thành phần đầu một mình giữ 8,6 % phương sai, 10 thành phần đầu giữ một phần ba, và 110 trong 384 chiều giữ 90 %.

Ngược lại, hai ma trận embedding token gần như không có hướng nào trội: cần 294 trong 384 chiều để giữ 90 %, vì mô hình được huấn luyện để dùng hết không gian cho 250 nghìn token. Đó là lý do product quantization ở bài 1 khó đạt recall cao trên ma trận này.

:::question explained-ratio-code

## Chuẩn hóa, whitening và tái tạo

**Chuẩn hóa.** PCA tìm hướng có phương sai lớn nhất, nên nó phụ thuộc vào đơn vị đo. Một bảng 2 000 lần chạy đánh giá với bốn cột: độ trễ (trung bình 900 ms, độ lệch chuẩn 250, không liên quan tới chất lượng), số token trả lời, điểm accuracy và điểm của một LLM chấm (ba cột sau cùng phụ thuộc vào một "chất lượng" ẩn). Trên dữ liệu gốc, thành phần đầu giải thích 92,3 % phương sai và là trục độ trễ, $(1{,}00;\ -0{,}005;\ 0;\ 0)$: thành phần đầu chỉ phản ánh đơn vị đo của cột độ trễ.

Chuẩn hóa mỗi cột về độ lệch chuẩn 1 trước (tức PCA trên ma trận tương quan), thành phần đầu giải thích 61,4 % và là $(-0{,}03;\ 0{,}57;\ 0{,}58;\ 0{,}58)$: đúng trục chất lượng chung. Đây là cùng hiện tượng với k-means ở bài 1, nơi cột độ dài câu trả lời quyết định cách chia cụm.

Quy tắc: chuẩn hóa khi các cột có đơn vị khác nhau; không chuẩn hóa khi các cột cùng đơn vị và độ lớn của chúng có nghĩa, như các chiều của một embedding.

**Whitening.** Chia mỗi điểm số cho độ lệch chuẩn của thành phần đó, $z_i / \sqrt{\lambda_i}$, cho dữ liệu có ma trận hiệp phương sai đơn vị: mọi hướng có phương sai 1 và không tương quan. Khoảng cách Euclid trên dữ liệu đã whitening là **khoảng cách Mahalanobis** trên dữ liệu gốc. Cái giá: các thành phần có $\lambda_i$ rất nhỏ, thường chủ yếu là nhiễu, bị phóng to ngang với các thành phần chính, và thành phần có $\lambda_i = 0$ thì không chia được. Vì vậy whitening thường đi kèm cắt bớt $k$ thành phần, hay cộng một hằng số nhỏ vào $\lambda_i$ trước khi chia.

**Tái tạo.** $\hat x = \bar x + z V_k^\top$ (nhân lại với $\sqrt{\lambda_i}$ trước nếu đã whitening). Với $k = d$ phép biến đổi khả nghịch hoàn toàn, kể cả với điểm mới; với $k$ nhỏ hơn, tổng bình phương sai số trên dữ liệu huấn luyện đúng bằng $\sum_{i > k} \sigma_i^2$, nên không cần dựng $\hat X$ để biết nó sai bao nhiêu. Trên dữ liệu mới, sai số tái tạo là một cách phát hiện điểm bất thường: một điểm nằm xa không gian con của dữ liệu huấn luyện có sai số lớn bất thường.

:::question standardize-whiten

## Khi PCA đánh lừa

- **Ngoại lai.** PCA cực tiểu tổng **bình phương**, nên một điểm xa kéo các thành phần về phía nó, như ngoại lai kéo đường bình phương tối thiểu (mục 4.1, bài 1). 1 000 điểm Gauss hai chiều với độ lệch chuẩn 3 theo trục x và 1 theo trục y: thành phần đầu lệch khỏi trục x 0,02°. Thêm **một** điểm ở $(0, 50)$, góc là 0,12°; điểm đó ở $(0, 100)$, thành phần đầu quay 89,3° sang trục y. Một điểm duy nhất đóng góp $100^2 = 10\,000$ vào tổng bình phương theo y, nhiều hơn cả tổng bình phương theo x của 1 000 điểm kia (khoảng $1\,000 \cdot 3^2 = 9\,000$). Lọc ngoại lai trước, hay dùng PCA bền (robust PCA).
- **Cấu trúc phi tuyến.** PCA chỉ thấy không gian con tuyến tính. 2 000 điểm trên đường tròn đơn vị (một đường cong một chiều) cho tỉ lệ 0,51 và 0,49: PCA thấy hai chiều ngang nhau. Một đường cong một chiều trong 10 chiều, $(\cos 0{,}5t, \cos t, \dots, \cos 2{,}5t, \sin 0{,}5t, \dots, \sin 2{,}5t)$, chia đều 10 % phương sai cho mỗi thành phần trong 10 thành phần. Số thành phần cần để giữ 90 % là một chặn trên của số chiều nội tại, không phải số chiều đó.
- **Hình hai chiều.** Vẽ hai thành phần đầu của embedding là việc làm thường ngày, nhưng nếu hai thành phần đó chỉ giữ vài phần trăm phương sai thì hai điểm gần nhau trên hình có thể rất xa nhau trong không gian thật. t-SNE và UMAP giữ láng giềng tốt hơn cho việc nhìn, nhưng làm méo khoảng cách và mật độ theo cách khác. PCA để **nén** (chọn $k$ theo phương sai giữ lại) và PCA để **nhìn** (luôn $k = 2$) là hai việc khác nhau.
- **PCA không nhìn nhãn.** Hướng phương sai lớn nhất có thể không liên quan gì tới nhãn cần dự đoán. Giảm chiều trước khi huấn luyện một bộ phân loại có thể bỏ đúng hướng có ích; kiểm tra bằng chỉ số của bộ phân loại trên dữ liệu validation. Hồi quy trên $k$ thành phần chính là bản "cứng" của ridge: ridge co hướng $i$ theo $\sigma_i^2/(\sigma_i^2 + \lambda)$ (mục 4.1, bài 3, nơi giá trị kỳ dị viết là $s_j$), còn PCA giữ nguyên $k$ hướng đầu và bỏ hẳn phần còn lại. Cả hai chọn hướng theo phương sai của đặc trưng, không theo nhãn.

:::question pca-pitfalls

## SVD ngẫu nhiên cho ma trận lớn

Khi chỉ cần $k$ thành phần đầu của một ma trận lớn, SVD đầy đủ làm quá nhiều việc. **SVD ngẫu nhiên** (Halko, Martinsson và Tropp, 2011) tìm không gian của các hướng lớn bằng phép nhân ma trận. Trong phần này $A$ là một ma trận bất kỳ cỡ $m \times n$ (với PCA, $A = X_c$):

1. Lấy ma trận Gauss $\Omega$ cỡ $n \times \ell$, với $\ell = k + p_{\text{os}}$: $p_{\text{os}}$ cột lấy dư (oversampling, `n_oversamples` trong bài tập, thường 5 tới 10).
2. $Y = A\Omega$: mỗi cột là một tổ hợp ngẫu nhiên của các cột của $A$, nên trội về phía các hướng kỳ dị lớn. Trực chuẩn hóa: $Q = \mathrm{qr}(Y)$.
3. **Lặp lũy thừa** (power iteration) $q$ lần: $Q = \mathrm{qr}(A^\top Q)$, rồi $Q = \mathrm{qr}(AQ)$. Mỗi vòng nhân các giá trị kỳ dị lên thêm lũy thừa 2, nên khi phổ giảm chậm các hướng lớn vẫn trội hẳn. Trực chuẩn hóa sau mỗi phép nhân, nếu không các cột hội tụ về cùng một hướng và các hướng nhỏ mất hết chữ số.
4. $B = Q^\top A$ chỉ có $\ell$ hàng; SVD chính xác của nó rẻ. $B = \tilde U \Sigma V^\top$ cho $A \approx (Q\tilde U)\Sigma V^\top$.

Thí nghiệm: tìm 32 thành phần đầu của ma trận embedding token của MiniLM đã trừ trung bình ($250\,037 \times 384$), so với SVD mỏng đầy đủ mất 16,4 s trên một CPU Apple M1 Pro:

| vòng lặp lũy thừa $q$ | thời gian | sai số tương đối lớn nhất trên 32 giá trị kỳ dị | sai số tái tạo / sai số tối ưu |
|---|---|---|---|
| 0 | 2,3 s | 0,27 | 1,058 |
| 1 | 3,7 s | 0,15 | 1,025 |
| 2 | 5,4 s | 0,088 | 1,011 |
| 4 | 8,6 s | 0,038 | 1,003 |

Đây là trường hợp khó cho SVD ngẫu nhiên vì phổ của ma trận này rất phẳng (bảng ở phần trên), nên các giá trị kỳ dị riêng lẻ hội tụ chậm; nhưng xấp xỉ hạng 32 chỉ cao hơn sai số tối ưu 1,1 % ở $q = 2$, giá trị mặc định của bài tập. Với ma trận có phổ giảm nhanh, như hạng thấp cộng nhiễu, $q = 0$ hay 1 đã gần như chính xác. scikit-learn dùng thuật toán này cho `PCA(svd_solver="randomized")` và `TruncatedSVD`; `torch.svd_lowrank` cũng vậy.

:::question randomized-svd-steps

## PCA trong hệ thống LLM

**Đọc không gian embedding và activation.** Biểu diễn của các mô hình ngôn ngữ thường có tính **bất đẳng hướng** (anisotropy): chúng dồn vào một hình nón hẹp thay vì trải đều mọi hướng, nên hai câu không liên quan vẫn có cosine dương đáng kể. Ethayarajh (2019) đo hiện tượng này ở các lớp của BERT, ELMo và GPT-2. Với cùng mô hình MiniLM và 4 836 câu ở trên, bảng sau là cosine trung bình của 200 000 cặp ngẫu nhiên, với embedding câu và với vector của từng token ở các lớp khác nhau (57 626 token của 1 500 câu đầu):

| biểu diễn | cosine trung bình | sau khi trừ trung bình | tỉ lệ của thành phần 1 |
|---|---|---|---|
| embedding câu (lớp 12, trung bình các token) | 0,234 | 0,000 | 0,086 |
| vector token, lớp 0 (sau lớp embedding) | 0,057 | 0,001 | 0,051 |
| vector token, lớp 6 | 0,150 | 0,000 | 0,057 |
| vector token, lớp 12 | 0,100 | 0,002 | 0,100 |

Hai câu ngẫu nhiên của mô hình này có cosine trung bình 0,23, không phải 0: mọi embedding có chung một vector trung bình, với độ dài bằng 0,48 lần độ dài trung bình của chúng, gần một nửa. MiniLM được huấn luyện tương phản trên các cặp câu diễn đạt lại nên còn khá đẳng hướng; Ethayarajh đo được cosine trung bình rất gần 1 ở các lớp cuối của GPT-2.

Giá trị cosine tuyệt đối vì vậy không so sánh được giữa các mô hình: ngưỡng "giống nhau" 0,8 của mô hình này có thể là mức nền của mô hình khác. Trừ trung bình đưa cosine trung bình về 0, gần như theo định nghĩa (tổng các vector đã trừ trung bình bằng 0); kỹ thuật "all-but-the-top" (Mu và Viswanath, 2018) bỏ thêm vài thành phần chính đầu, nơi các hướng chung trội nhất nằm.

Ở các LLM decoder lớn, Dettmers và cộng sự (2022, LLM.int8()) còn thấy vài **chiều ngoại lai** (outlier features) trong activation có độ lớn gấp nhiều lần các chiều khác; các mô hình họ BERT cũng có những chiều như vậy (Kovaleva và cộng sự, 2021). Những chiều này có thể trội trong các thành phần chính đầu tiên, và làm hỏng lượng tử hóa int8 theo tensor hay theo hàng; LLM.int8() phải tách chúng ra tính riêng ở độ chính xác cao hơn (phân rã độ chính xác hỗn hợp, mục 21.1).

Trong phép đo này trên MiniLM (một mô hình nhỏ chuẩn hóa sau mỗi lớp, post-LN), không thấy chiều nào trội: tọa độ có phương sai lớn nhất ở lớp 12 chỉ chiếm 4,6 % tổng phương sai.

**Cấu trúc hạng thấp của trọng số.** Phổ giá trị kỳ dị cho biết một ma trận có nén được bằng xấp xỉ hạng thấp không (mục 2.1, bài 4). Với hai ma trận của MiniLM, số giá trị kỳ dị cần để giữ 50 %, 90 % và 99 % năng lượng, so với một ma trận Gauss cùng cỡ:

| ma trận | cỡ | 50 % | 90 % | 99 % |
|---|---|---|---|---|
| query, lớp 6 | $384 \times 384$ | 40 | 156 | 269 |
| Gauss cùng cỡ | $384 \times 384$ | 70 | 196 | 296 |
| FFN vào, lớp 6 | $1\,536 \times 384$ | 81 | 257 | 361 |
| Gauss cùng cỡ | $1\,536 \times 384$ | 118 | 293 | 371 |

Trọng số đã huấn luyện có phổ dốc hơn nhiễu, nhưng còn xa hạng thấp: giữ 90 % năng lượng của ma trận query vẫn cần 156 trong 384 hướng. Đây là lý do nén trọng số đã huấn luyện bằng SVD thuần ít khi đủ, còn LoRA (mục 2.1, bài 4) đặt giả thuyết hạng thấp lên **bản cập nhật** $\Delta W$ chứ không lên $W$. Cùng phép đo này, áp vào $\Delta W$ của một lần fine-tune toàn bộ, cho biết bản cập nhật đó có hạng thấp không. Nó không cho biết LoRA cần hạng bao nhiêu, vì LoRA tìm một cập nhật khác (mục 9.2, bài 2).

**Giảm chiều embedding cho tìm kiếm.** Mỗi chiều bỏ đi là bộ nhớ và chi phí tích vô hướng bỏ đi. Thí nghiệm trên 4 836 embedding câu ở trên (500 câu làm câu hỏi, 4 336 câu làm cơ sở dữ liệu, PCA fit trên cơ sở dữ liệu) so recall@10 của tìm kiếm trong không gian đã giảm với tìm kiếm chính xác 384 chiều:

| $k$ | byte mỗi vector (float32) | phương sai giữ lại | recall@10 | recall@10 sau khi xếp lại top-50 bằng vector gốc |
|---|---|---|---|---|
| 16 | 64 | 0,423 | 0,270 | 0,611 |
| 32 | 128 | 0,587 | 0,456 | 0,864 |
| 64 | 256 | 0,770 | 0,699 | 0,990 |
| 128 | 512 | 0,930 | 0,906 | 1,000 |
| 192 | 768 | 0,980 | 0,968 | 1,000 |
| 384 | 1 536 | 1,000 | 1,000 | 1,000 |

Recall đi theo phương sai giữ lại: 128 chiều (một phần ba bộ nhớ) giữ 93 % phương sai và 91 % số láng giềng đúng. Lọc bằng 64 chiều rồi xếp lại 50 ứng viên bằng vector gốc cho recall 0,990 với một phần sáu chi phí quét: cùng mẫu "lọc rẻ, xếp lại chính xác" như product quantization ở bài 1. Cùng phép đo trên 100 000 hàng của ma trận embedding token (đã chuẩn hóa về độ dài 1, phổ phẳng) cho kết quả kém hơn nhiều: 128 chiều chỉ giữ 57 % phương sai và recall@10 là 0,517. PCA giảm chiều tốt đúng tới mức phổ của dữ liệu cho phép.

Một số mô hình embedding mới (Matryoshka representation learning, `dimensions` trong API embedding của OpenAI) được huấn luyện để các chiều đầu tự chúng đã là một embedding tốt, nên cắt bớt chiều mà không cần PCA; với mô hình không huấn luyện như vậy, PCA là cách cắt hợp lý, và luôn đo recall trước khi dùng.

:::question pca-llm-uses

## Bài tập

Bài tập cài đặt PCA bằng NumPy:

- `flip_signs`: quy ước dấu cố định cho các cặp kỳ dị.
- `pca_fit`: SVD của dữ liệu đã trừ trung bình, phương sai và tỉ lệ phương sai giải thích.
- `pca_transform` và `pca_inverse_transform`: chiếu, tái tạo, có hoặc không whitening.
- `n_components_for_ratio`: số thành phần nhỏ nhất đạt một tỉ lệ cho trước.
- `randomized_svd`: tìm không gian của các hướng lớn bằng ma trận ngẫu nhiên (range finder), với lấy dư và lặp lũy thừa.

Test so kết quả với phân tích trị riêng của ma trận hiệp phương sai, kiểm rằng sai số tái tạo đúng bằng năng lượng bị bỏ và không phép chiếu nào cùng cỡ làm tốt hơn, rằng điểm mới dùng trung bình của dữ liệu huấn luyện, và rằng SVD ngẫu nhiên khớp SVD chính xác (sau khi cố định dấu), tốt hơn khi có lặp lũy thừa trên phổ phẳng.

:::exercise pca-svd

## Tóm tắt

- PCA tìm các hướng có phương sai lớn nhất, cũng là không gian con có sai số tái tạo nhỏ nhất. Tính bằng SVD của dữ liệu đã trừ trung bình; điểm mới dùng trung bình của tập huấn luyện, và dấu phải theo một quy ước.
- Chuẩn hóa khi các cột khác đơn vị. Whitening phóng to cả những thành phần chủ yếu là nhiễu.
- Phương sai lớn chưa chắc có ích cho nhãn, và một ngoại lai đủ xa quay được thành phần đầu.
- Phổ dốc thì giảm chiều tốt, phổ phẳng thì không: chọn số chiều bằng recall đo trên dữ liệu của mình.
- Trọng số MiniLM đã huấn luyện còn xa hạng thấp. LoRA đặt giả thuyết đó lên bản cập nhật (mục 9.2, bài 2).
