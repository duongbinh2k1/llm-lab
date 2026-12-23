# Hạng, SVD và xấp xỉ hạng thấp

Một ma trận trọng số $4096 \times 4096$ có 16,8 triệu số, nhưng không phải lúc nào nó cũng "chứa" nhiều thông tin đến thế. Để fine-tune một mô hình, một phần thay đổi chỉ có rất ít "hướng" độc lập thường đã đủ: đó là ý tưởng của **LoRA**, cách fine-tune phổ biến nhất hiện nay. Cùng ý tưởng đó nằm sau việc nén trọng số, sau MLA của DeepSeek (nén KV cache qua một không gian ẩn nhỏ), và sau PCA. Bài này dạy **hạng** (rank) của ma trận, **phân tích giá trị kỳ dị** (SVD) như một cách đọc cấu trúc của mọi ma trận, định lý **Eckart–Young** cho biết xấp xỉ hạng thấp tốt nhất là gì và sai bao nhiêu, hình dạng phổ giá trị kỳ dị của các loại ma trận khác nhau, LoRA, và số điều kiện. Bài tập là bộ công cụ nén hạng thấp bằng SVD.

## Độc lập tuyến tính, span và hạng

Một tập vector **độc lập tuyến tính** nếu không vector nào là tổ hợp tuyến tính của các vector còn lại. $(1, 0)$ và $(0, 1)$ độc lập; $(1, 2)$, $(2, 4)$ thì không, vì vector sau gấp đôi vector trước.

**Span** của một tập vector là tập mọi tổ hợp tuyến tính của chúng. Hai vector độc lập trong $\mathbb{R}^3$ span một mặt phẳng qua gốc; thêm một vector nằm trong mặt phẳng đó không mở rộng span.

**Không gian cột** của ma trận $A$ là span của các cột của nó: chính là tập mọi đầu ra $Ax$ có thể có (bài 2: $Ax$ là tổ hợp tuyến tính các cột với hệ số $x$). **Hạng** của $A$ là số chiều của không gian cột, tức số cột độc lập tuyến tính tối đa. Một định lý không hiển nhiên: hạng cũng bằng số **hàng** độc lập tối đa. Vì vậy với $A$ kích thước $m \times n$, hạng không vượt quá $\min(m, n)$, và $A$ gọi là **hạng đầy đủ** khi đạt mức đó.

Ví dụ:

$$\begin{pmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \end{pmatrix}$$

có hạng 1: hàng thứ hai gấp đôi hàng đầu, và mọi cột là bội của $(1, 2)$.

Hai sự thật dùng liên tục:

- **Tích ngoài $uv^\top$ có hạng 1** (với $u, v \ne 0$): mọi cột là một bội của $u$. Bài 2 đã viết mọi tích ma trận thành tổng các tích ngoài; một ma trận hạng $r$ là tổng của **$r$** ma trận hạng 1, và không ít hơn.
- **Hạng của tích không vượt quá hạng từng thừa số**: $\mathrm{rank}(AB) \le \min(\mathrm{rank}(A), \mathrm{rank}(B))$. Nhân một ma trận $100 \times 5$ với một ma trận $5 \times 100$ cho một ma trận $100 \times 100$ có hạng tối đa 5 (`np.linalg.matrix_rank` trả về đúng 5 trên dữ liệu ngẫu nhiên). Đây chính là cấu trúc của LoRA.

Trên số thực dấu phẩy động, hạng "đúng" gần như không bao giờ thấy được: nhiễu làm tròn làm mọi ma trận trông như hạng đầy đủ. `np.linalg.matrix_rank` thật ra đếm các giá trị kỳ dị lớn hơn một ngưỡng, nên ta cần SVD.

:::question rank-basics

## Phân tích giá trị kỳ dị

Mọi ma trận $A$ kích thước $m \times n$ (không cần vuông, không cần khả nghịch) đều viết được thành

$$A = U \Sigma V^\top$$

trong đó, với $k = \min(m, n)$ ở dạng "mỏng":

- $U$ ($m \times k$) có các cột **trực chuẩn** $u_1, \dots, u_k$ (bài 1): các hướng ra;
- $V$ ($n \times k$) có các cột trực chuẩn $v_1, \dots, v_k$: các hướng vào;
- $\Sigma$ là ma trận chéo với các **giá trị kỳ dị** $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_k \ge 0$.

Một ma trận vuông $Q$ có các cột trực chuẩn gọi là **ma trận trực giao**: $Q^\top Q = I$, nên $Q^{-1} = Q^\top$, và nhân với $Q$ không đổi độ dài hay góc của vector nào. Về hình học, đó là một phép quay, có thể kèm một phép lật.

**Ý nghĩa hình học.** Với $A$ vuông (hay với SVD đầy đủ, khi $U$ và $V$ là ma trận trực giao), nhân $x$ với $A$ là ba bước: $V^\top$ đổi sang hệ tọa độ của các hướng vào (một phép quay), $\Sigma$ co giãn từng trục theo $\sigma_i$, rồi $U$ quay kết quả vào các hướng ra. Khi $m \ne n$, bước giữa còn đổi số chiều: thêm các tọa độ 0 hay bỏ bớt tọa độ. Mọi phép biến đổi tuyến tính, dù trông phức tạp, chỉ là "quay, co giãn theo trục (và đổi số chiều), quay". $A$ biến vector đơn vị $v_i$ thành $\sigma_i u_i$: $\sigma_1$ là mức khuếch đại lớn nhất mà $A$ áp lên bất kỳ vector đơn vị nào, và được gọi là **chuẩn phổ** (spectral norm) của $A$, ký hiệu $\|A\|_2 = \sigma_1$.

**Dạng tổng.** Nhân ra, $A$ là tổng các ma trận hạng 1 có trọng số:

$$A = \sum_{i=1}^{k} \sigma_i\, u_i v_i^\top$$

Hạng của $A$ là số giá trị kỳ dị khác 0. Mỗi số hạng là một "thành phần" độc lập của ma trận, và $\sigma_i$ cho biết nó quan trọng tới đâu. **Năng lượng** của ma trận (bình phương chuẩn Frobenius, tổng bình phương mọi phần tử) chia đúng theo các thành phần: $\|A\|_F^2 = \sum_i \sigma_i^2$.

Trong NumPy: `u, s, vt = np.linalg.svd(a, full_matrices=False)`, với `s` giảm dần và `vt` là $V^\top$. Mặc định `full_matrices=True` trả về $U$ vuông $m \times m$: với $A$ kích thước $4000 \times 40$ đó là 128 MB cho một ma trận mà phần lớn không bao giờ dùng tới; dạng mỏng chỉ cần 1,3 MB.

**Chi phí.** SVD đắt hơn nhân ma trận nhiều. Đo trong container Lab với ma trận float32 vuông:

| $n$ | SVD đầy đủ | chỉ giá trị kỳ dị | nhân ma trận $n \times n$ |
|---|---|---|---|
| 512 | 102 ms | 58 ms | 0,8 ms |
| 1024 | 533 ms | 253 ms | 5,9 ms |
| 2048 | 2923 ms | 2030 ms | 47 ms |

Cả hai đều $O(n^3)$, nhưng SVD là thuật toán lặp với nhiều bước tuần tự, khó chia tile, nên chậm hơn khoảng 60 tới 130 lần. Phân tích một ma trận trọng số một lần, ngoại tuyến, thì chấp nhận được; tính SVD trong mỗi bước huấn luyện thì không (GaLore, một phương pháp huấn luyện tiết kiệm bộ nhớ, chiếu **gradient** lên các hướng kỳ dị chính của chính nó, và chỉ tính lại SVD của gradient sau khoảng 200 bước).

:::question svd-geometry

## Eckart–Young: xấp xỉ hạng thấp tốt nhất

Giữ lại $r$ số hạng đầu của dạng tổng:

$$A_r = \sum_{i=1}^{r} \sigma_i\, u_i v_i^\top = U_r \Sigma_r V_r^\top$$

**Định lý Eckart–Young** nói rằng $A_r$ là ma trận hạng $r$ **gần $A$ nhất**, theo cả chuẩn Frobenius lẫn chuẩn phổ, và sai số đúng bằng phần bị bỏ:

$$\|A - A_r\|_F = \sqrt{\sum_{i > r} \sigma_i^2}, \qquad \|A - A_r\|_2 = \sigma_{r+1}$$

Không cần dựng $A_r$ để biết nó sai bao nhiêu: chỉ cần các giá trị kỳ dị. Đo trong container Lab trên một ma trận $1024 \times 1024$ (hạng 32 cộng nhiễu nhỏ), sai số Frobenius tương đối đo trực tiếp và theo công thức khớp tới 4 chữ số: 0,8149 ở hạng 8, 0,0122 ở hạng 32, 0,0114 ở hạng 64. So sánh: chiếu cùng ma trận lên một không gian 32 chiều **ngẫu nhiên** cho sai số 0,98, tức gần như không giữ được gì. SVD tìm đúng các hướng quan trọng.

Trong lưu trữ, $A_r$ được giữ dưới dạng hai thừa số: $U_r \Sigma_r$ ($m \times r$) và $V_r^\top$ ($r \times n$), tổng cộng $r(m + n)$ số thay vì $mn$. Với $m = n = 1024$, hạng 32 là 65 536 số so với 1 048 576, tức 6,25%. Có lợi khi $r < mn / (m + n)$, tức dưới $n/2$ với ma trận vuông. Phép nhân cũng rẻ đi nếu giữ hai thừa số **riêng** và nhân theo thứ tự đúng (bài 2): $x (U_r \Sigma_r) V_r^\top$ tính $xU_r\Sigma_r$ trước, tốn $2r(m + n)$ FLOP mỗi vector thay vì $2mn$.

:::question eckart-young

## Hình dạng của phổ

Xấp xỉ hạng thấp tốt tới đâu phụ thuộc hoàn toàn vào việc các giá trị kỳ dị giảm nhanh thế nào. Ta đo **hạng cần để giữ một tỉ lệ năng lượng** trên ba loại ma trận $1024 \times 1024$ trong container Lab:

| Ma trận | Hạng giữ 50% | Hạng giữ 90% | Hạng giữ 99% |
|---|---|---|---|
| ngẫu nhiên Gauss (không cấu trúc) | 187 | 523 | 789 |
| hạng 32 cộng nhiễu nhỏ | 13 | 28 | 32 |
| phổ giảm theo lũy thừa $\sigma_i \propto i^{-0{,}7}$ | 3 | 72 | 665 |

- **Ma trận ngẫu nhiên** không có hướng nào nổi trội: cần nửa số hạng để giữ 90% năng lượng. Không nén được.
- **Hạng thấp cộng nhiễu**: phổ có một "vách" rõ. Giá trị kỳ dị thứ 32 là 17,6 và thứ 33 chỉ 0,098. Mọi thứ sau vách là nhiễu; cắt ở đó vừa nén vừa **khử nhiễu**.
- **Phổ lũy thừa**: không có vách, chỉ có một cái đuôi dài. Giữ 90% thì dễ, giữ 99% thì cần gần hết. Ma trận trọng số của một LLM đã huấn luyện thường gần với loại này: cắt hạng làm hỏng mô hình nhanh hơn ta mong, nên nén trọng số đã huấn luyện thuần bằng SVD ít khi dùng một mình.

**Phần thay đổi** khi fine-tune, $\Delta W = W_\text{sau} - W_\text{trước}$, là chuyện khác. Giả thuyết của LoRA là để **thích nghi** một mô hình với một tác vụ, chỉ cần một $\Delta W$ hạng thấp, và giả thuyết đó đủ đúng cho nhiều tác vụ như làm theo chỉ dẫn hay đổi văn phong. Nhưng nó không phải một định luật: các nghiên cứu năm 2024 ("LoRA Learns Less and Forgets Less") đo được rằng $\Delta W$ của fine-tune **toàn bộ** thường có hạng cao hơn hạng LoRA hay dùng từ 10 tới 100 lần, nhất là với các tác vụ xa dữ liệu gốc như lập trình hay toán. Phần sau quay lại giới hạn này.

Cùng phép tính này, áp vào dữ liệu thay vì trọng số, là **PCA**: trừ trung bình khỏi mỗi cột của ma trận dữ liệu, tính SVD, và các $v_i$ đầu là các hướng có phương sai lớn nhất; phương sai theo hướng $v_i$ tỉ lệ với $\sigma_i^2$. Biểu đồ "phần trăm phương sai được giải thích" của PCA chính là đường cộng dồn năng lượng trong bảng trên.

:::question spectrum

## LoRA: fine-tune trong một không gian hạng thấp

Fine-tune toàn bộ một mô hình 8 tỉ tham số cần, cho mọi tham số, trọng số bf16 (2 byte), gradient bf16 (2 byte), một bản sao fp32 của trọng số (4 byte) và hai moment của Adam (8 byte): khoảng 16 byte mỗi tham số, tức khoảng 128 GB, chưa tính activation. **LoRA** (Low-Rank Adaptation) đóng băng $W$ và chỉ học một cập nhật hạng thấp:

$$W' = W + \frac{\alpha}{r}\, B A, \qquad B \in \mathbb{R}^{d_\text{out} \times r},\ A \in \mathbb{R}^{r \times d_\text{in}}$$

- Số tham số học được là $r(d_\text{in} + d_\text{out})$. Với một ma trận $4096 \times 4096$ và $r = 16$: 131 072 so với 16 777 216, tức 0,78%. Với $r = 8$: 0,39%.
- $B$ khởi tạo bằng 0 và $A$ ngẫu nhiên, nên lúc đầu $BA = 0$ và mô hình y hệt mô hình gốc; $\alpha/r$ là hệ số scale để tốc độ học ít phụ thuộc vào $r$.
- Lúc forward, tính $xW^\top + \frac{\alpha}{r}(xA^\top)B^\top$: nhánh LoRA đi qua một "cổ chai" $r$ chiều, tốn $2r(d_\text{in} + d_\text{out})$ FLOP thêm mỗi token, không bao giờ dựng $BA$ đầy đủ.
- Lúc suy luận, có thể **gộp** $\frac{\alpha}{r}BA$ vào $W$ một lần, và chi phí thêm bằng 0. Hoặc giữ riêng để phục vụ nhiều adapter trên cùng một mô hình gốc: hàng trăm adapter, mỗi cái vài chục MB, dùng chung một bản trọng số (multi-LoRA serving, mục 22.1, bài 3).

Hạng $r$ là một giới hạn cứng: mọi cập nhật LoRA học được đều có hạng tối đa $r$, theo đúng quy tắc hạng của tích ở trên. Với các tác vụ xa dữ liệu gốc (dạy một ngôn ngữ mới, một miền rất khác), giới hạn đó có thể là nút thắt, và người ta tăng $r$ hoặc fine-tune toàn bộ. QLoRA kết hợp LoRA với trọng số gốc lượng tử hóa 4 bit (mục 9.2, bài 2).

:::question lora

## Trị riêng và quan hệ với SVD

Một khái niệm họ hàng mà bạn sẽ gặp liên tục: **vector riêng** của một ma trận **vuông** $A$ là vector $v \ne 0$ mà $A$ chỉ co giãn, không đổi hướng: $Av = \lambda v$, với **trị riêng** $\lambda$. Ma trận đối xứng ($A = A^\top$) có trị riêng thực và một bộ vector riêng trực chuẩn: $A = Q \Lambda Q^\top$ với $Q$ trực giao, $\Lambda$ chéo. Hessian và ma trận hiệp phương sai là hai ma trận đối xứng quan trọng nhất trong học máy.

Liên hệ với SVD: với mọi $A$, $A^\top A = V \Sigma^2 V^\top$, nên các $v_i$ là vector riêng của $A^\top A$ và $\sigma_i^2$ là trị riêng của nó. Với ma trận đối xứng nửa xác định dương (mọi trị riêng $\ge 0$), SVD và phân tích trị riêng trùng nhau. Vì vậy PCA có hai cách phát biểu tương đương: vector riêng của ma trận hiệp phương sai $\frac{1}{N} X^\top X$ (với $X$ đã trừ trung bình), hay các vector $v_i$ trong SVD của chính $X$; cách thứ hai ổn định số hơn vì không phải bình phương số điều kiện khi dựng $X^\top X$. Với ma trận không đối xứng, trị riêng có thể là số phức và vector riêng không trực giao, nên khi phân tích ma trận trọng số người ta dùng SVD.

## Số điều kiện

Bài 2 dùng số điều kiện $\kappa$ để đo một hệ phương trình nhạy tới đâu. Với SVD, định nghĩa rất gọn:

$$\kappa(A) = \frac{\sigma_\text{max}}{\sigma_\text{min}}$$

$A$ khuếch đại hướng $v_1$ lên $\sigma_1$ lần và hướng $v_k$ chỉ $\sigma_k$ lần. Giải $Ax = b$ là đảo ngược điều đó: một sai số nhỏ của $b$ theo hướng $u_k$ bị khuếch đại $1/\sigma_k$ lần trong $x$. $\sigma_\text{min} = 0$ nghĩa là $A$ suy biến (hạng không đầy đủ), $\kappa = \infty$. Ma trận Gauss ngẫu nhiên $1024 \times 1024$ (chuẩn hóa) trong bảng phổ có $\sigma_\text{max} \approx 2{,}0$ và $\sigma_\text{min}$ cỡ $0{,}001$, tức $\kappa$ khoảng 2000 (hai lần lấy mẫu đo được 1900 và 2400): chẳng có cấu trúc gì, nhưng vẫn có hướng gần như bị bẹp. Ma trận hạng 32 cộng nhiễu có $\kappa \approx 10^6$, vì nhiễu chỉ tạo ra các giá trị kỳ dị rất nhỏ ngoài 32 hướng chính.

Hai góc nhìn của bài này gặp nhau ở đây: một ma trận có $\kappa$ lớn có những giá trị kỳ dị rất nhỏ, nghĩa là nó **gần** một ma trận hạng thấp hơn (Eckart–Young: khoảng cách chuẩn phổ tới ma trận hạng $k-1$ gần nhất đúng bằng $\sigma_\text{min}$). Trong huấn luyện, $\kappa$ lớn của **Hessian** (ma trận đạo hàm bậc hai của hàm mất mát) làm gradient descent hội tụ chậm: một bước đủ nhỏ cho hướng cong nhất lại quá nhỏ cho hướng phẳng nhất (mục 2.2). Ý tưởng gần đó nằm sau các optimizer như Shampoo hay Muon: ma trận gradient của một lớp thường có phổ rất lệch, vài hướng chiếm gần hết độ lớn; Muon thay nó bằng $UV^\top$ (bỏ $\Sigma$ khỏi SVD của gradient, tính xấp xỉ bằng vài vòng lặp Newton–Schulz), để mọi hướng được bước cùng một độ dài.

:::question condition-number

## Bài tập

Bạn sẽ viết `truncated_svd` trả về hai thừa số của xấp xỉ hạng $r$ tốt nhất (bằng SVD mỏng), `rank_for_energy` tìm hạng nhỏ nhất giữ một tỉ lệ năng lượng, `relative_error` tính sai số của xấp xỉ chỉ từ các giá trị kỳ dị, và `lora_param_count`. Test kiểm tra công thức Eckart–Young trên ma trận có phổ biết trước, so với các xấp xỉ hạng $r$ khác, và đo bộ nhớ đỉnh để chắc chắn bạn không dựng $U$ đầy đủ.

:::exercise low-rank-compression

## Tóm tắt

- Hạng là số chiều của không gian cột (bằng số hàng độc lập). Tích ngoài có hạng 1; $\mathrm{rank}(AB) \le \min(\mathrm{rank}\,A, \mathrm{rank}\,B)$.
- SVD $A = U\Sigma V^\top$: quay, co giãn theo trục, quay; $A$ là tổng $\sum \sigma_i u_i v_i^\top$ và năng lượng là $\sum \sigma_i^2$. Dùng dạng mỏng; SVD đắt hơn nhân ma trận cỡ 100 lần.
- Eckart–Young: cắt $r$ thành phần đầu là xấp xỉ hạng $r$ tốt nhất, sai số $\sqrt{\sum_{i > r} \sigma_i^2}$.
- Nén được hay không phụ thuộc hình dạng phổ: có vách thì nén tốt, phổ phẳng hay đuôi dài thì không.
- LoRA học $\Delta W = BA$ hạng $r$: $r(d_\text{in} + d_\text{out})$ tham số, gộp được vào $W$ khi suy luận.
- $\kappa = \sigma_\text{max} / \sigma_\text{min}$ đo độ nhạy, và đo khoảng cách tới suy biến.
