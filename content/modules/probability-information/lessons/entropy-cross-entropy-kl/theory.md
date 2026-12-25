# Entropy, cross-entropy, KL và perplexity

Loss của mọi LLM có một cái tên: **cross-entropy**. Các báo cáo đánh giá nói về **perplexity** và **bits per byte**; distillation và RLHF dùng **KL divergence**; scaling law có một số hạng "loss không thể giảm" (irreducible loss). Tất cả đến từ lý thuyết thông tin của Shannon (1948), và đều xoay quanh một ý: một mô hình dự đoán tốt là một mô hình **nén** tốt. Bài này xây các đại lượng đó từ đầu: lượng thông tin, entropy, cross-entropy, KL, rồi các ứng dụng của chúng trong huấn luyện và đánh giá mô hình ngôn ngữ, với số đo trên chính kho tài liệu thiết kế của Lab (như ở bài 2). Bài tập cài đặt các đại lượng này sao cho đúng ở mọi trường hợp biên và ổn định với logits lớn.

## Lượng thông tin và entropy

Một sự kiện có xác suất $p$ mang **lượng thông tin** (surprisal, độ bất ngờ)

$$I = -\log p$$

Sự kiện chắc chắn ($p = 1$) không mang thông tin gì; sự kiện càng hiếm càng bất ngờ. Với log cơ số 2, đơn vị là **bit**; với log tự nhiên là **nat** ($1$ nat $= 1/\ln 2 \approx 1{,}443$ bit). Tung một đồng xu cân bằng cho 1 bit; một kết quả xác suất $1/8$ cho 3 bit; một token mà mô hình gán xác suất 1% mang $-\log_2 0{,}01 \approx 6{,}6$ bit. Log làm lượng thông tin của các sự kiện độc lập **cộng** với nhau, đúng như xác suất của chúng nhân với nhau.

**Entropy** là lượng thông tin trung bình, kỳ vọng của độ bất ngờ:

$$H(p) = -\sum_x p(x) \log p(x)$$

với quy ước $0 \log 0 = 0$ (một kết quả không bao giờ xảy ra không đóng góp gì). Entropy bằng 0 khi một kết quả chắc chắn, và lớn nhất, bằng $\log V$, khi phân phối đều trên $V$ kết quả: đó là trạng thái "không biết gì".

:::question surprisal

## Entropy là giới hạn của nén

**Định lý mã hóa nguồn** của Shannon cho entropy một ý nghĩa vận hành: để mã hóa các ký hiệu lấy từ $p$, độ dài mã trung bình không thể nhỏ hơn $H(p)$ bit mỗi ký hiệu, và có thể tiến sát tới đó. Mã tốt nhất gán cho mỗi ký hiệu khoảng $-\log_2 p(x)$ bit: ký hiệu phổ biến được mã ngắn, ký hiệu hiếm được mã dài (mã Huffman; mã hóa số học đạt được độ dài phân số). Ví dụ: với bốn ký hiệu xác suất $1/2, 1/4, 1/8, 1/8$, các mã `0`, `10`, `110`, `111` có độ dài trung bình đúng bằng entropy, 1,75 bit, thay vì 2 bit của mã độ dài cố định.

Điều này nối **dự đoán** với **nén**: bất kỳ mô hình xác suất nào cũng có thể ghép với mã hóa số học để thành một bộ nén, và mô hình dự đoán càng tốt thì file nén càng nhỏ. Một LLM chính là một bộ nén văn bản rất mạnh.

:::question entropy-by-hand

## Cross-entropy: loss của mô hình ngôn ngữ

Nếu dữ liệu đến từ $p$ nhưng ta dùng mã tối ưu cho một phân phối khác $q$, mỗi ký hiệu tốn $-\log q(x)$ bit, và độ dài trung bình là **cross-entropy**:

$$H(p, q) = -\sum_x p(x) \log q(x)$$

Bất đẳng thức Gibbs: $H(p, q) \ge H(p)$, dấu bằng khi và chỉ khi $q = p$. Dùng sai phân phối luôn tốn thêm.

Với một mô hình ngôn ngữ, $p$ là phân phối thật của văn bản (chưa biết) và $q$ là mô hình. Ta không tính được tổng theo $p$, nhưng có các mẫu từ $p$: chính dữ liệu. Trung bình mẫu của $-\log q(x_t \mid x_{<t})$ trên các token là một ước lượng của cross-entropy (bài 1), và đó chính xác là NLL mỗi token của bài 2. Vì vậy **cross-entropy loss**, **NLL trung bình** và **log-likelihood âm chia cho số token** là cùng một con số, đo bằng nat mỗi token.

Hệ quả quan trọng: loss **không thể xuống dưới** entropy của chính văn bản, $H(p)$. Ngôn ngữ có độ bất định thật (một câu có nhiều cách tiếp tục hợp lý), nên một mô hình hoàn hảo vẫn có loss dương. Trong scaling laws (mục 9.1), loss được mô hình hóa là một hằng số không giảm được cộng với các số hạng giảm dần theo kích thước mô hình và dữ liệu; hằng số đó là ước lượng của entropy của văn bản.

## KL divergence

Phần **tốn thêm** do dùng $q$ thay vì $p$ là **KL divergence** (Kullback–Leibler):

$$\text{KL}(p \,\|\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p)$$

Các tính chất:

- $\text{KL}(p \,\|\, q) \ge 0$, bằng 0 khi và chỉ khi $p = q$.
- **Không đối xứng**: với $p = (0{,}5; 0{,}5)$ và $q = (0{,}9; 0{,}1)$, $\text{KL}(p \,\|\, q) = 0{,}511$ nat nhưng $\text{KL}(q \,\|\, p) = 0{,}368$ nat. KL không phải là khoảng cách.
- **Vô cùng** khi $q(x) = 0$ ở một chỗ mà $p(x) > 0$: $q$ tuyên bố một điều có thể xảy ra là không thể. Ngược lại, chỗ $p(x) = 0$ thì không tốn gì, bất kể $q$.

Vì $H(p)$ không phụ thuộc vào mô hình, **cực tiểu cross-entropy theo $q$ đúng bằng cực tiểu $\text{KL}(p_\text{dữ liệu} \,\|\, q)$**. MLE (bài 2) là cực tiểu KL thuận từ dữ liệu tới mô hình.

:::question kl-properties

:::question kl-asymmetry

## KL thuận và KL ngược

Sự bất đối xứng có hệ quả rất cụ thể khi mô hình **không đủ sức** biểu diễn phân phối thật. Lấy $p$ là hỗn hợp hai Gaussian hẹp, đỉnh ở $-2$ và $+2$ (độ lệch chuẩn 0,5), và khớp một Gaussian duy nhất $q$ bằng cách cực tiểu từng loại KL (tìm trên lưới):

- **KL thuận** $\text{KL}(p \,\|\, q)$ cho $q$ tâm 0, độ lệch chuẩn 2,06: một Gaussian rộng **phủ cả hai đỉnh**, đặt nhiều xác suất vào vùng trống ở giữa, nơi $p$ gần như bằng 0. Lý do: KL thuận phạt nặng (tới vô cùng) mọi chỗ $p > 0$ mà $q \approx 0$, nên $q$ phải phủ mọi thứ $p$ có thể sinh ra. Đây là **mode covering**. Với $q$ Gaussian, cực tiểu KL thuận chính là **khớp mômen**: $q$ lấy đúng kỳ vọng 0 và phương sai $4 + 0{,}25$ của $p$, nên độ lệch chuẩn là $\sqrt{4{,}25} \approx 2{,}06$.
- **KL ngược** $\text{KL}(q \,\|\, p)$ cho $q$ tâm $-2$, độ lệch chuẩn 0,5: khớp đúng **một đỉnh** và bỏ hẳn đỉnh kia (tâm $+2$ tốt ngang như vậy; lời giải nào được chọn phụ thuộc điểm xuất phát). KL ngược phạt mọi chỗ $q > 0$ mà $p \approx 0$, nên $q$ chỉ dám đặt xác suất vào nơi $p$ chắc chắn có. Đây là **mode seeking**.

Trong LLM:

- **Tiền huấn luyện** (MLE) cực tiểu KL thuận, nên mô hình **rải** xác suất ra rộng: nó gán một ít xác suất cho rất nhiều phần tiếp nối kỳ quặc, vì không dám gán 0 cho bất cứ thứ gì có thể xuất hiện trong dữ liệu. Lấy mẫu thẳng từ phân phối đó thỉnh thoảng rơi vào cái đuôi dài này; đó là lý do các phương pháp lấy mẫu cắt bỏ đuôi như top-k hay top-p (mục 8.8, bài 1).
- **RLHF** và các phương pháp học tăng cường phạt $\text{KL}(\pi \,\|\, \pi_\text{ref})$, KL **ngược** từ chính sách đang học tới mô hình tham chiếu: chính sách được phép tập trung vào một số kiểu trả lời, miễn là không đi ra chỗ mô hình tham chiếu cho xác suất thấp (mục 9.3, bài 2).
- **Distillation** thường cực tiểu KL thuận từ phân phối của mô hình thầy tới mô hình trò trên từng token; một số phương pháp distillation "on-policy" dùng KL ngược để mô hình trò không cố bắt chước những thứ nó không làm được.

:::question forward-vs-reverse

## Perplexity và bits per byte

Cross-entropy bằng nat mỗi token khó hình dung. **Perplexity** là lũy thừa của nó:

$$\text{PPL} = \exp\left(-\frac{1}{T}\sum_t \log q(x_t \mid x_{<t})\right)$$

Nó là trung bình nhân của $1 / q(x_t \mid x_{<t})$, và có nghĩa "số lựa chọn hiệu dụng": một mô hình phân phối đều trên $V$ token có perplexity đúng bằng $V$, và một mô hình có perplexity 8 bất định như khi phải chọn đều trong 8 khả năng ở mỗi bước. Loss 2,0 nat mỗi token tương ứng perplexity $e^2 \approx 7{,}4$.

**Perplexity theo token không so sánh được giữa các tokenizer.** Một tokenizer gộp nhiều ký tự hơn vào mỗi token có ít token hơn cho cùng một văn bản, nên mỗi token khó đoán hơn và perplexity mỗi token cao hơn, dù mô hình không hề tệ hơn. Đại lượng so sánh được là thông tin trên một đơn vị **văn bản**: **bits per byte** (BPB), tổng NLL của cả văn bản đổi sang bit, chia cho số byte UTF-8 của nó. Với tokenizer trung bình 4 byte mỗi token và loss 2,4 nat mỗi token: $2{,}4 / \ln 2 / 4 \approx 0{,}87$ bit mỗi byte.

Số đo trên tập validation 10 000 ký tự của kho tài liệu Lab (tiếng Việt UTF-8, trung bình 1,16 byte mỗi ký tự):

| Mô hình hay bộ nén | Bit mỗi ký tự | Bit mỗi byte |
|---|---|---|
| Phân phối đều trên 194 ký tự | 7,60 | |
| Unigram (tần suất ký tự, add-1) | 5,51 | |
| Bigram MLE, add-$k$ với $k = 0{,}05$ | 4,05 | 3,48 |
| gzip -9 (cả kho) | | 2,94 |
| lzma -9 (cả kho) | | 2,61 |
| bz2 -9 (cả kho) | | 2,41 |

Mỗi bước thêm ngữ cảnh làm giảm số bit: từ "không biết gì" (7,6) xuống "biết tần suất ký tự" (5,5), xuống "biết ký tự trước" (4,05). Các bộ nén đa dụng còn tốt hơn bigram vì chúng tận dụng các đoạn lặp lại dài. Các LLM lớn đạt mức thấp hơn nhiều, dưới 1 bit mỗi byte trên văn bản tiếng Anh thông thường, và mức chúng đạt được trên một văn bản cụ thể chính là kích thước mà chúng có thể nén văn bản đó.

:::question perplexity

:::question bits-per-byte

## Label smoothing

**Label smoothing** thay nhãn one-hot bằng một phân phối mục tiêu mềm hơn: $1 - \varepsilon$ cho nhãn đúng, và $\varepsilon$ chia đều cho mọi lớp (một biến thể khác chia cho các lớp còn lại). Loss là cross-entropy giữa phân phối mục tiêu đó và mô hình. Theo bất đẳng thức Gibbs, loss này không thể xuống dưới **entropy của chính mục tiêu**: với $\varepsilon = 0{,}1$, đó là 0,50 nat khi có 10 lớp và 1,36 nat khi có 32 000 lớp. Mô hình không còn được thưởng khi đẩy logit của nhãn đúng ra vô cùng, nên logits bị giữ ở mức vừa phải và mô hình bớt tự tin thái quá; cái giá là xác suất mô hình đưa ra không còn là ước lượng trung thực của tần suất thật. Label smoothing phổ biến trong phân loại ảnh và dịch máy; phần lớn các LLM tiền huấn luyện không dùng nó, vì mục tiêu ở đó chính là một ước lượng xác suất chuẩn.

## Entropy có điều kiện và thông tin tương hỗ

**Entropy có điều kiện** $H(Y \mid X) = -\sum_{x, y} p(x, y) \log p(y \mid x)$ là độ bất định còn lại của $Y$ khi đã biết $X$, và không bao giờ lớn hơn $H(Y)$: biết thêm không làm bất định tăng lên (tính trung bình). Phần giảm đi là **thông tin tương hỗ**:

$$I(X; Y) = H(Y) - H(Y \mid X) = \text{KL}\big(p(x, y) \,\|\, p(x)\,p(y)\big)$$

bằng 0 khi và chỉ khi $X$, $Y$ độc lập. Bảng ở trên cho một ví dụ: biết ký tự trước làm số bit mỗi ký tự giảm từ 5,51 xuống 4,05 trên cùng tập validation; khoảng 1,46 bit đó là ước lượng thô (vì cả hai là cross-entropy của mô hình trên dữ liệu mới, không phải entropy thật) của thông tin mà một ký tự mang về ký tự tiếp theo. Một mô hình ngôn ngữ dài ngữ cảnh làm đúng việc đó với hàng nghìn token trước.

## Tính toán ổn định

Mọi đại lượng ở trên phải được tính trong không gian log (bài 1, mục 2.6). Với các phân phối cho bằng logits, như hai mô hình trong distillation:

$$\text{KL}(p \,\|\, q) = \sum_i p_i \left(\log p_i - \log q_i\right), \qquad \log p = \text{log\_softmax}(z_p)$$

`log_softmax` trừ max trước khi lấy exp, nên đúng với logits bất kỳ, và không bao giờ phải lấy log của một xác suất đã tràn dưới về 0. Trong PyTorch, `F.kl_div(input, target)` nhận `input` là **log-xác suất** của mô hình và tính $\text{KL}(\text{target} \,\|\, \text{input})$, một thứ tự đối số dễ nhầm; `log_target=True` cho phép truyền cả target dưới dạng log. Mặc định `reduction='mean'` chia cho cả số phần tử (batch × V) nên **không** ra KL; dùng `reduction='batchmean'` để có KL trung bình mỗi hàng.

## Bài tập

Bài tập cài đặt entropy, cross-entropy và KL theo trục cuối, với đúng các quy ước biên (0 · log 0 = 0, vô cùng ở từng hàng có xác suất 0 không hợp lệ), KL từ logits ổn định với logits cỡ ±5000, perplexity và bits per byte. Test biến mọi cảnh báo số học của NumPy thành lỗi, nên không được lấy log của 0 rồi "sửa lại" sau; chúng cũng kiểm tra đẳng thức $H(p, q) = H(p) + \text{KL}(p \,\|\, q)$ và bất đẳng thức Gibbs trên các phân phối ngẫu nhiên.

:::exercise information-measures

## Tóm tắt

- Entropy là giới hạn nén của một nguồn, và cũng là sàn của loss: mô hình hoàn hảo vẫn có loss dương vì văn bản có độ bất định thật.
- $H(p, q) = H(p) + \text{KL}(p \,\|\, q)$, nên huấn luyện bằng cross-entropy là cực tiểu KL thuận từ dữ liệu tới mô hình.
- KL không đối xứng. Khi mô hình không đủ sức biểu diễn dữ liệu, KL thuận phủ mọi đỉnh, KL ngược dồn vào một đỉnh.
- Perplexity là $e^\text{loss}$ với loss tính bằng nat. So hai mô hình khác tokenizer thì dùng bits per byte trên cùng văn bản.
- Tính KL từ `log_softmax`; với `F.kl_div`, dùng `reduction='batchmean'`. KL ngược trở lại trong RLHF ở mục 9.3, bài 2.
