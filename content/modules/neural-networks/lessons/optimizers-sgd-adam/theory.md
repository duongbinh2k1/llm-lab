# SGD và Adam khi huấn luyện mạng thật

Mục 2.2, bài 3 đã xây các optimizer từ gốc: gradient descent và giới hạn $2/\lambda_\text{max}$, momentum, nhiễu của minibatch, Adam với bias correction, AdamW, lịch warmup và cosine, gradient clipping, và cấu hình AdamW của Llama 2; bài tập ở đó viết lại chúng khớp với `torch.optim`.

Bài này không lặp lại các công thức đó. Nó trả lời các câu hỏi kỹ thuật xuất hiện khi dùng chúng trên một mạng thật: SGD hay Adam và khác biệt thực tế là bao nhiêu, chọn learning rate thế nào mà không quét cả lưới, batch bao lớn thì còn có ích, $\epsilon$ của Adam và trọng số BF16 gây ra chuyện gì, trạng thái của optimizer tốn bao nhiêu bộ nhớ và các optimizer tiết kiệm bộ nhớ làm gì, và vì sao loss thỉnh thoảng tăng vọt.

Mọi thí nghiệm của bài dùng cùng một MLP viết bằng NumPy: $20 \to 256 \to 256 \to 10$, ReLU, khởi tạo He (bài 2), cross-entropy, trên cùng kiểu bài toán "thầy và trò" của bài 1 (một mạng thầy ngẫu nhiên khác, 20 000 mẫu huấn luyện, 2 000 mẫu kiểm tra), batch 64 nếu không nói khác. Bài tập cài đặt các công cụ của bài: LR range test, gradient noise scale từ hai kích thước batch, bước cập nhật Lion, mô-men bậc hai dạng tích hàng × cột (factored) của Adafactor, làm tròn BF16 và bộ nhớ mỗi tham số.

## SGD và Adam trên cùng một mạng

Quét learning rate cho SGD với momentum 0,9 và cho Adam ($\beta_1 = 0{,}9$, $\beta_2 = 0{,}999$), 2 000 bước, trung vị của 3 seed, loss đo trên toàn bộ tập huấn luyện:

| SGD + momentum, lr | 0,003 | 0,01 | 0,03 | 0,1 | 0,3 | 1,0 |
|---|---|---|---|---|---|---|
| loss | 0,952 | 0,818 | **0,713** | 0,921 | 1,658 | 2,251 |

| Adam, lr | $10^{-4}$ | $3 \times 10^{-4}$ | $10^{-3}$ | $3 \times 10^{-3}$ | $10^{-2}$ | $3 \times 10^{-2}$ |
|---|---|---|---|---|---|---|
| loss | 1,028 | 0,918 | 0,782 | **0,709** | 0,970 | 1,206 |

Ở learning rate tốt nhất, hai optimizer ngang nhau (0,713 và 0,709). Khác biệt nằm ở hình dạng của đường cong. Với SGD, tăng learning rate gấp 10 lần quá điểm tốt nhất (từ 0,03 lên 0,3) làm loss tăng hơn gấp đôi, và ở 1,0 mô hình không học được gì (loss 2,25 gần $\ln 10 = 2{,}30$ của dự đoán đều). Với Adam, tăng gấp 10 lần quá điểm tốt nhất (từ $3 \times 10^{-3}$ lên $3 \times 10^{-2}$) làm loss tăng khoảng 70 %, và mô hình vẫn học.

Cả hai bảng tối ưu loss huấn luyện; learning rate cho độ chính xác kiểm tra tốt nhất không trùng với nó (Adam: 59,4 % ở $10^{-3}$, 58,3 % ở $3 \times 10^{-3}$), nên khi chọn learning rate thật hãy chọn theo loss trên tập validation (mục 4.2, bài 1).

Lý do là Adam chia mỗi bước cho độ lớn gradient của chính tham số đó (mục 2.2, bài 3): learning rate của nó là kích thước bước tính theo đơn vị của tham số, nên không phụ thuộc vào thang đo của loss hay của gradient, thứ thay đổi theo kiến trúc, theo lớp và theo thời gian.

Learning rate của hai optimizer không so sánh trực tiếp được: 0,03 với SGD và 0,003 với Adam là hai đại lượng khác đơn vị. Trên MLP nhỏ này SGD theo kịp Adam, nhưng trên transformer SGD thường kém Adam rõ rệt, và gần như mọi LLM được huấn luyện bằng AdamW. Zhang và cộng sự (2024) gắn khoảng cách đó với tính không đồng nhất giữa các khối tham số: phổ Hessian của embedding, attention, FFN và các lớp chuẩn hóa khác nhau nhiều, đúng trường hợp mà một learning rate chung cho mọi tham số làm không tốt, còn Adam thực chất cho mỗi khối một learning rate riêng.

:::question sgd-vs-adam

## Tìm learning rate: LR range test

Quét cả lưới như trên tốn 12 lần huấn luyện. **LR range test** (Smith, 2017) ước lượng vùng learning rate dùng được chỉ trong **một** lần chạy ngắn: bắt đầu từ một learning rate rất nhỏ, nhân nó lên một hệ số cố định sau mỗi bước, ghi loss, và dừng khi loss bùng nổ.

Thư viện fastai cài đặt nó như sau: learning rate tăng theo cấp số nhân từ $10^{-7}$ tới 10 trong 100 bước, loss được làm mượt bằng trung bình động lũy thừa có bias correction (như $m$ của Adam), dừng khi loss đã làm mượt vượt 4 lần giá trị tốt nhất. Trong các gợi ý nó trả về (mặc định là gợi ý `valley`), gợi ý `minimum` là **learning rate tại cực tiểu chia cho 10**; bài này dùng gợi ý đó.

Chia cho 10 vì tại cực tiểu của đường cong, learning rate đã ở sát mép phân kỳ: loss vẫn giảm trong vài bước nhưng sẽ không ổn định nếu giữ lâu. Chạy trên MLP của bài, từ $10^{-5}$ tới 10 trong 300 bước:

| Optimizer | lr tại cực tiểu | Gợi ý (÷ 10) | Tốt nhất trên lưới |
|---|---|---|---|
| SGD + momentum | 0,164 | 0,016 | 0,03 |
| Adam | 0,059 | 0,0059 | 0,003 |

Gợi ý nằm trong khoảng 2 lần quanh giá trị tốt nhất của lưới, với chi phí bằng 300 bước thay vì 12 lần 2 000 bước. Kết quả này là một điểm khởi đầu, không phải đáp án: nó đo trên những bước đầu tiên, nơi mạng còn ở vùng khởi tạo, nên phụ thuộc vào batch size, vào warmup và vào lịch learning rate sẽ dùng thật.

Với LLM, không ai chạy range test trên mô hình đầy đủ. Cách làm phổ biến là quét learning rate trên một loạt mô hình nhỏ rồi ngoại suy, và µP (mục 2.2, bài 3) được thiết kế để learning rate tốt nhất của mô hình nhỏ chuyển được nguyên sang mô hình rộng hơn.

:::question range-test-order

## Batch size và gradient noise scale

Mục 2.2, bài 3 đã đo rằng nhiễu của gradient minibatch giảm theo $1/\sqrt{B}$ và nêu khái niệm batch size tới hạn. McCandlish và cộng sự (2018) cho một đại lượng đo được để ước lượng nó. Gọi $G$ là gradient trên toàn bộ dữ liệu và $\Sigma$ là ma trận hiệp phương sai của gradient từng mẫu. Gradient trên một batch $B$ mẫu có $\mathbb{E}\big[\|G_B\|^2\big] = \|G\|^2 + \operatorname{tr}(\Sigma)/B$. **Gradient noise scale** (thang đo nhiễu của gradient) đơn giản hóa là

$$B_\text{simple} = \frac{\operatorname{tr}(\Sigma)}{\|G\|^2}$$

tức batch size mà tại đó phần nhiễu bằng phần tín hiệu. Batch nhỏ hơn nhiều so với $B_\text{simple}$ thì gradient chủ yếu là nhiễu, và tăng gấp đôi batch giảm gần một nửa số bước cần thiết. Batch lớn hơn nhiều thì gradient đã gần đúng, và tăng batch chỉ tốn thêm tính toán. Bài báo dẫn ra quan hệ đánh đổi $S/S_\text{min} - 1 = (E/E_\text{min} - 1)^{-1}$ giữa số bước $S$ và số mẫu $E$ cần để đạt cùng một mức loss, và batch size tới hạn $B_\text{crit} = E_\text{min}/S_\text{min}$, mà theo mô hình của họ xấp xỉ bằng noise scale.

**Đo với hai batch size.** Không cần tính gradient từng mẫu. Từ trung bình $\|G_B\|^2$ đo ở hai batch size $B_s < B_b$, giải hai phương trình trên được hai ước lượng không chệch (phụ lục A.1 của bài báo):

$$\|G\|^2 \approx \frac{B_b \|G_{B_b}\|^2 - B_s \|G_{B_s}\|^2}{B_b - B_s}, \qquad \operatorname{tr}(\Sigma) \approx \frac{\|G_{B_s}\|^2 - \|G_{B_b}\|^2}{1/B_s - 1/B_b}$$

Khi huấn luyện phân tán, $B_s$ có thể là batch trên mỗi GPU và $B_b$ là batch toàn cục sau khi cộng gradient, nên phép đo gần như miễn phí. Bảng sau dùng MLP của bài (Adam, lr $10^{-3}$), $B_s = 8$, $B_b = 512$, và so với giá trị tính trực tiếp từ gradient đầy đủ và 1 000 gradient từng mẫu:

| Bước | Loss | $B_\text{simple}$, hai batch size | $B_\text{simple}$, trực tiếp |
|---|---|---|---|
| 0 | 3,162 | 38 | 36 |
| 200 | 1,101 | 681 | 671 |
| 1 000 | 0,920 | 511 | 485 |
| 3 000 | 0,640 | 949 | 1 001 |

Lúc khởi tạo gradient lớn và nhất quán, noise scale chỉ khoảng 40. Khi loss giảm, $\|G\|^2$ nhỏ đi nhanh hơn $\operatorname{tr}(\Sigma)$, và noise scale tăng lên khoảng 1 000: batch có ích lớn dần theo quá trình huấn luyện, đúng như McCandlish và cộng sự quan sát. Kiểm tra trực tiếp: số bước để loss xuống dưới 1,0 (Adam, learning rate tốt nhất trong $\{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ cho mỗi batch size, trung bình 2 seed, kiểm tra mỗi 10 bước):

| Batch | 8 | 32 | 128 | 512 | 2 048 |
|---|---|---|---|---|---|
| Số bước | 3 610 | 870 | 250 | 90 | 60 |
| Số mẫu đã dùng | 28 880 | 27 840 | 32 000 | 46 080 | 122 880 |

Tới batch 128, mỗi lần tăng batch 4 lần giảm số bước khoảng 4 lần và số mẫu gần như không đổi: vùng tăng tốc tuyến tính. Từ 512 trở lên, số bước giảm chậm hẳn còn số mẫu tăng vọt: batch 2 048 chỉ nhanh hơn batch 512 1,5 lần về số bước nhưng tốn gấp 2,7 lần dữ liệu. Ngưỡng chuyển nằm quanh vài trăm, cùng cỡ với noise scale đo được ở giai đoạn đó.

Đây là lý do GPT-3 (Brown và cộng sự, 2020) **tăng dần batch size** tuyến tính từ 32 nghìn token lên giá trị đầy đủ (3,2 triệu token với mô hình lớn nhất) trong 4 tới 12 tỉ token đầu: lúc đầu noise scale nhỏ, batch lớn chỉ phí dữ liệu. Nói chung, khi chọn batch lớn hơn thì learning rate phải tăng theo (với SGD theo tỉ lệ thuận, quy tắc của Goyal và cộng sự, 2017; với Adam chậm hơn), và cần warmup; GPT-3 giữ nguyên lịch learning rate trong lúc tăng batch.

:::question noise-scale

## Adam ε và độ chính xác thấp

Bước của Adam là $\eta\, \hat m / (\sqrt{\hat v} + \epsilon)$. Khi $\sqrt{\hat v} \gg \epsilon$, $\epsilon$ không có vai trò gì; khi gradient của một tham số nhỏ cỡ $\epsilon$ trở xuống, mẫu số bị $\epsilon$ chặn dưới và bước nhỏ lại, Adam hành xử như SGD với learning rate $\eta/\epsilon$ (mục 2.2, bài 3). Một $\epsilon$ lớn hơn mặc định $10^{-8}$ giới hạn độ dài bước cho các tham số có gradient rất nhỏ: Llama 2 dùng $10^{-5}$, còn GPT-3 giữ $10^{-8}$.

**Trạng thái FP16 thì hỏng.** FP16 có số dương nhỏ nhất (subnormal) là $2^{-24} \approx 6 \times 10^{-8}$ (mục 2.6, bài 1). Một gradient $g = 10^{-4}$, hoàn toàn bình thường, có $g^2 = 10^{-8}$, làm tròn thành **0** trong FP16; chính $\epsilon = 10^{-8}$ cũng thành 0. Với $\beta_2 = 0{,}999$, mỗi bước chỉ cộng $(1-\beta_2) g^2 = 0{,}001\,g^2$ vào $v$, nên phần cộng thêm đã thành 0 với mọi $g$ nhỏ hơn khoảng $5{,}5 \times 10^{-3}$. Nếu $v$ lưu ở FP16, mọi tham số có gradient cỡ $10^{-4}$ trở xuống có $v = 0$, mẫu số bằng 0 và bước cập nhật thành `inf` hay `nan`.

Vì vậy trạng thái của optimizer thường được giữ ở FP32, kể cả khi mô hình chạy ở BF16 hay FP16; 8-bit Adam (phần sau) lượng tử hóa nó theo khối, không ép kiểu thẳng xuống FP16.

**Trọng số BF16 thì "đứng yên".** BF16 chỉ có 8 bit cho phần định trị (7 bit lưu, mục 2.6, bài 1): quanh 1,0, khoảng cách giữa hai số liên tiếp (ULP) là $2^{-7} = 0{,}0078$. Cộng $10^{-3}$ vào 1,0 rồi làm tròn về BF16 cho lại đúng 1,0: bước cập nhật biến mất. Chỉ khi bước lớn hơn nửa ULP, như 0,004, trọng số mới nhảy lên $1{,}0078$. Trên MLP của bài, Adam chạy 2 000 bước với ba cách lưu trọng số:

| Cách lưu trọng số | lr $10^{-3}$: loss | trọng số không đổi mỗi bước | lr $10^{-4}$: loss | trọng số không đổi mỗi bước |
|---|---|---|---|---|
| FP32 | 0,794 | 0 % | 1,028 | 0 % |
| chỉ BF16 | 0,847 | 58,7 % | 1,562 | 97,5 % |
| BF16 + bản chính FP32 | 0,798 | 52,1 % | 1,028 | 88,3 % |

Cột "không đổi" đo trên 100 bước cuối. Với learning rate $10^{-4}$, 97,5 % trọng số BF16 không nhúc nhích ở mỗi bước và loss dừng ở 1,56 thay vì 1,03.

Giữ một **bản chính** (master weights) FP32, cộng cập nhật vào đó rồi mới làm tròn sang BF16 để chạy forward, cho lại đúng kết quả của FP32: bản BF16 vẫn thường không đổi giữa hai bước liền nhau (88,3 %), nhưng các bước nhỏ được cộng dồn trong bản FP32 cho tới khi đủ lớn để đổi bản BF16. Đó là lý do có 4 byte "master" trong con số 16 byte mỗi tham số (mục 2.1, bài 4).

Một cách khác, ít bộ nhớ hơn, là làm tròn ngẫu nhiên (stochastic rounding) hay lưu thêm phần bù của phép làm tròn (Kahan summation, mục 2.6, bài 2); mục 5.3, bài 3 dùng autocast của PyTorch, nơi trọng số giữ ở FP32 và chỉ các phép tính chạy ở BF16.

:::question bf16-update

## Bộ nhớ trạng thái và các optimizer tiết kiệm bộ nhớ

Khi huấn luyện với độ chính xác hỗn hợp (mixed precision: tính ở BF16, giữ bản chính FP32), mỗi tham số cần trọng số BF16 (2 byte), gradient BF16 (2 byte) và bản chính FP32 (4 byte), cộng trạng thái của optimizer. Cho một mô hình 8 tỉ tham số, chưa tính activation (GB ở đây là $10^9$ byte):

| Optimizer | Trạng thái | Byte mỗi tham số | Tổng với 8 tỉ tham số |
|---|---|---|---|
| SGD | không có | 8 | 64 GB |
| SGD + momentum | momentum FP32 | 12 | 96 GB |
| AdamW | $m$, $v$ FP32 | 16 | 128 GB |
| 8-bit AdamW | $m$, $v$ 8 bit | 10 | 80 GB |
| Lion | $m$ FP32 | 12 | 96 GB |
| Adafactor (không momentum) | tổng theo hàng và cột | gần 8 | gần 64 GB |

Ba ý tưởng giảm phần trạng thái:

- **Adafactor** (Shazeer và Stern, 2018) không lưu cả ma trận $v$ cho một tham số $p \times q$, mà chỉ lưu trung bình động của **tổng theo hàng** $R$ ($p$ số) và **tổng theo cột** $C$ ($q$ số) của $g^2$, rồi dựng lại $\hat V = R\,C^\top / (\mathbf{1}^\top R)$. Ước lượng này đúng **chính xác** khi $g^2$ có hạng 1, và luôn giữ đúng tổng theo hàng và theo cột của $V$. Với ma trận $4\,096 \times 11\,008$, trạng thái giảm từ 45 triệu số xuống 15 104 số. Bản gốc còn bỏ hẳn mô-men bậc nhất ($\beta_1 = 0$); để ổn định khi không có momentum, bài báo thêm cắt độ dài cập nhật (update clipping, ngưỡng 1) và cho $\beta_2$ tăng dần theo số bước ($1 - t^{-0{,}8}$); T5 (bài 1) được huấn luyện bằng Adafactor.
- **8-bit Adam** (Dettmers và cộng sự, 2021) lượng tử hóa $m$ và $v$ xuống 8 bit theo từng khối 2 048 phần tử, mỗi khối có hệ số thang đo riêng, với một bảng lượng tử hóa phi tuyến chính xác cho cả giá trị lớn lẫn nhỏ. Bài báo báo cáo chất lượng ngang Adam 32 bit; thư viện bitsandbytes cài đặt nó.
- **Lion** (Chen và cộng sự, 2023), tìm ra bằng tìm kiếm chương trình tự động, chỉ giữ momentum và cập nhật bằng **dấu**: $w \leftarrow w - \eta\, \operatorname{sign}(\beta_1 m + (1 - \beta_1) g)$, rồi $m \leftarrow \beta_2 m + (1 - \beta_2) g$, với mặc định $\beta_1 = 0{,}9$, $\beta_2 = 0{,}99$. Mọi tham số đi đúng một bước $\eta$, nên chuẩn của cập nhật lớn hơn của Adam; bài báo khuyên learning rate nhỏ hơn AdamW 3 tới 10 lần và weight decay lớn hơn tương ứng, để tích $\eta \cdot \text{weight decay}$ giữ nguyên.

Ngoài các cách trên, cách giảm bộ nhớ phổ biến nhất khi huấn luyện LLM không đổi optimizer mà **chia** trạng thái của nó ra nhiều GPU: ZeRO (Zero Redundancy Optimizer) và FSDP (Fully Sharded Data Parallel) của PyTorch (mục 23.1, bài 2).

:::question optimizer-memory

:::question adafactor-code

## Loss spike

Một **loss spike** là lúc loss đang giảm đều bỗng tăng vọt trong vài bước, rồi hoặc tự hồi lại, hoặc phân kỳ hẳn. Báo cáo PaLM (Chowdhery và cộng sự, 2022) ghi nhận khoảng 20 lần như vậy khi huấn luyện mô hình lớn nhất dù đã bật gradient clipping. Cách xử lý của họ: quay lại checkpoint khoảng 100 bước trước spike và bỏ qua khoảng 200 tới 500 batch dữ liệu. Thí nghiệm lại cùng những batch đó từ một checkpoint khác thì không có spike, nên nguyên nhân là sự kết hợp giữa dữ liệu và trạng thái của mô hình, không phải chỉ "dữ liệu xấu".

Các nguyên nhân thường gặp:

- **Learning rate quá lớn so với độ sắc** tại chỗ đó, nhất là thiếu warmup (mục 2.2, bài 3).
- **Một gradient bất thường gặp trạng thái cũ của Adam.** Sau một thời gian dài gradient của một tham số nhỏ, $v$ cũng nhỏ; một gradient đột ngột lớn làm tỉ số $\hat m/\sqrt{\hat v}$ lớn hơn nhiều so với 1, và bước đi xa hơn bình thường nhiều lần.
- **Logit tăng không kiểm soát**: logit của attention (Dehghani và cộng sự (2023) chuẩn hóa Q và K khi huấn luyện ViT-22B, một vision transformer 22 tỉ tham số) hay logit đầu ra; PaLM thêm "z-loss" $10^{-4} \cdot \log^2 Z$ để giữ log của mẫu số softmax gần 0.
- **Tràn số** ở FP16 (mục 2.6, và GradScaler ở mục 5.3, bài 3).

**Tính tay cho trường hợp thứ hai.** Giả sử một tham số đã nhận gradient $g = 0{,}001$ suốt rất lâu, nên $m \approx 0{,}001$ và $v \approx 10^{-6}$ (bỏ qua bias correction). Bước tiếp theo nhận $g = 1$. Với $\beta_2 = 0{,}999$: $m = 0{,}9 \cdot 0{,}001 + 0{,}1 = 0{,}1009$, $v = 0{,}999 \cdot 10^{-6} + 0{,}001 \approx 0{,}001001$, và tỉ số là $0{,}1009/0{,}0316 \approx 3{,}19$: bước dài gấp 3 lần bước "chuẩn" $\eta$ của Adam, và mọi tham số có gradient tăng vọt cùng lúc đều nhảy như vậy. Với $\beta_2 = 0{,}95$: $v \approx 0{,}05$ và tỉ số $0{,}1009/0{,}2236 \approx 0{,}45$. $\beta_2$ nhỏ làm $v$ phản ứng ngay; mục 2.2, bài 3 đã nêu đây là lý do Llama 2 dùng 0,95 (GPT-3 cũng dùng 0,95).

Thí nghiệm: huấn luyện MLP của bài bằng Adam (lr $10^{-3}$), và ở bước 1 000 nhân gradient lên 1 000 lần trong đúng một bước. Chuẩn gradient bình thường khoảng 2,2. Loss trên toàn bộ tập huấn luyện ngay trước, sau 1, 10, 50 và 200 bước:

| Cấu hình | bước 999 | 1 001 | 1 010 | 1 050 | 1 200 |
|---|---|---|---|---|---|
| $\beta_2 = 0{,}999$ | 0,927 | 1,252 | **5,143** | 2,372 | 1,131 |
| $\beta_2 = 0{,}95$ | 0,923 | 0,896 | 1,016 | 1,099 | 0,890 |
| $\beta_2 = 0{,}999$, clipping 5,0 | 0,927 | 0,905 | 0,920 | 0,910 | 0,879 |
| $\beta_2 = 0{,}95$, clipping 5,0 | 0,923 | 0,901 | 0,910 | 0,903 | 0,874 |

Với $\beta_2 = 0{,}999$, loss nhảy từ 0,93 lên 5,1 sau 10 bước, và tăng suốt 10 bước đó vì $m$ mang gradient phình theo: tỉ số $\hat m/\sqrt{\hat v}$ bắt đầu khoảng 3,2 (đúng phép tính tay ở trên với gradient nhân 1 000) rồi giảm theo $0{,}9^k$, cộng lại thành khoảng $20\eta$ theo cùng một hướng trong 10 bước.

Sau đó 200 bước vẫn chưa đủ để loss về mức cũ: $v$ đã phình ra vì gradient lớn và chỉ quên nó với tốc độ $0{,}999$ mỗi bước, nên trong hàng nghìn bước sau, mẫu số quá lớn và mạng gần như không học. $\beta_2 = 0{,}95$ giới hạn thiệt hại; clipping theo chuẩn toàn cục ở ngưỡng trên mức bình thường chặn hẳn spike. Như mục 2.2, bài 3 đã nói, hãy ghi chuẩn gradient trước khi cắt ở mỗi bước: thí nghiệm này cho thấy vì sao.

:::question loss-spike

## Bài tập

Bài tập cài đặt bằng NumPy các công cụ của bài:

- `lr_range_test`: learning rate tăng theo cấp số nhân, loss làm mượt có bias correction, dừng khi vượt 4 lần mức tốt nhất, gợi ý cực tiểu chia 10.
- `noise_scale`: $\|G\|^2$, $\operatorname{tr}(\Sigma)$ và $B_\text{simple}$ từ hai batch size.
- `lion_step`: một bước Lion với weight decay tách rời.
- `adafactor_init`, `adafactor_accumulate`, `adafactor_v_hat`: mô-men bậc hai dạng tích theo hàng và cột.
- `round_to_bf16`: làm tròn về BF16 gần nhất, hòa về số chẵn, bằng thao tác bit.
- `training_bytes_per_param`: byte mỗi tham số theo optimizer trong mixed precision.

Test kiểm tra kết quả so với các cài đặt tham chiếu độc lập và với PyTorch, các trường hợp chính xác (Adafactor đúng với $g^2$ hạng 1, noise scale đúng với kỳ vọng chính xác), và các con số của bài.

:::exercise optimizer-tools

## Tóm tắt

- Learning rate của SGD và của Adam khác đơn vị, không so trực tiếp được. LR range test cho một điểm khởi đầu, không thay được việc chọn theo loss validation.
- Batch nhỏ hơn nhiều so với gradient noise scale thì tăng batch giảm số bước gần theo tỉ lệ; lớn hơn nhiều thì chỉ tốn dữ liệu.
- Trọng số chỉ lưu ở BF16 bỏ mất các cập nhật nhỏ hơn nửa ULP, nên cần bản chính FP32. Trạng thái Adam ở FP16 có thể cho $v = 0$.
- Gradient tăng vọt sau một thời gian dài nhỏ làm Adam bước quá xa; clipping và $\beta_2$ nhỏ hơn giới hạn thiệt hại. Luôn ghi chuẩn gradient trước khi cắt.
- Chia trạng thái optimizer ra nhiều GPU: mục 23.1, bài 2.
