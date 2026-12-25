# Quantization số nguyên: INT8 và INT4

Ở batch nhỏ, một bước decode của Llama 3 8B dành phần lớn thời gian để đọc trọng số (mục 14, bài 3). Trọng số BF16 tốn 16 bit mỗi số; **quantization** (lượng tử hóa) lưu chúng bằng 8 hay 4 bit, và cái giá là sai số.

Mục 2.6, bài 1 đã làm việc này với FP8, mục 4.4, bài 1 với codebook k-means, mục 9.2, bài 2 với NF4. Bài này đi vào loại lưới phổ biến nhất khi phục vụ, **số nguyên cách đều**, và trả lời một câu hỏi: sai số từ đâu ra, và những số nào nên dùng chung một bước lưới. Hai bài sau dùng câu trả lời đó cho trọng số (GPTQ, AWQ) và cho KV cache.

**Cách đo.** Mọi con số về chất lượng lấy từ mô hình byte 759 040 tham số của mục 8.7, bài 2 (ngữ cảnh 256, 2 000 bước), huấn luyện lại với ba seed. Loss tính bằng bit mỗi byte trên toàn bộ tập kiểm tra, cửa sổ 256 trượt 128; bản FP32 đạt 1,794 (1,783–1,806). Bảng ghi **phần loss tăng thêm** so với chính mô hình đó ở FP32: trung bình ba seed, trong ngoặc là thấp nhất và cao nhất. Chỉ 28 lớp tuyến tính trong khối bị quantize; embedding (cũng là `lm_head`) và chuẩn hóa giữ FP32. Phép quantize được mô phỏng: làm tròn về lưới, đổi ngược lại, rồi tính ở FP32.

## Lưới số nguyên

Gọi $b$ là số **bit** của một mã (ở mục 8.3–8.6, $b$ là số byte mỗi phần tử). Chọn một **bước** (scale) $\Delta > 0$ và một **điểm không** (zero point) nguyên $z$. Quantize và đổi ngược (dequantize) là

$$q = \text{clip}\!\left(\text{round}\!\left(\frac{x}{\Delta}\right) + z,\ q_{\min},\ q_{\max}\right), \qquad \hat x = (q - z)\,\Delta.$$

(Mục 2.6 viết bước là $s$; từ mục 18.1, $s$ là số token mỗi khối KV, nên ở đây dùng $\Delta$.) Có hai cách chọn:

- **Đối xứng** (symmetric): $z = 0$, mã từ $-m$ đến $m$ với $m = 2^{b-1} - 1$, và $\Delta = \max|x| / m$.
- **Bất đối xứng** (affine): mã từ 0 đến $m = 2^b - 1$, $\Delta = (x_{\max} - x_{\min})/m$ và $z = \text{round}(-x_{\min}/\Delta)$, sau khi nới khoảng cho chứa số 0.

**Tính tay, 4 bit.** Với $x = (0{,}31;\ -0{,}70;\ 0{,}04;\ 0{,}18)$, lưới đối xứng có $m = 7$, $\Delta = 0{,}1$, mã $(3; -7; 0; 2)$, đổi ngược thành $(0{,}3;\ -0{,}7;\ 0;\ 0{,}2)$. Với dữ liệu trong $[-0{,}32;\ 1{,}18]$, lưới bất đối xứng có $m = 15$, $\Delta = 0{,}1$, $z = 3$: giá trị $0{,}42$ có mã $4 + 3 = 7$ và đổi ngược thành $0{,}4$. Lưới đối xứng trên cùng dữ liệu phải trải tới $\pm 1{,}18$, bước $0{,}169$, và bỏ phí gần hết phần âm.

$z$ là số nguyên trong khoảng mã để **số 0 được biểu diễn đúng tuyệt đối**. Padding, đầu ra của ReLU và trọng số đã bị cắt về 0 đều cần điều đó: một số 0 biến thành 0,03 sẽ góp sai số vào mọi tổng nó tham gia.

**Sai số.** Trong khoảng của lưới, làm tròn sai tối đa nửa bước. Nếu $\Delta$ nhỏ so với độ rộng của phân phối thì sai số $e$ gần như đều trên $[-\Delta/2, \Delta/2]$, có trung bình 0 và phương sai

$$E[e^2] = \frac{1}{\Delta}\int_{-\Delta/2}^{\Delta/2} e^2\, de = \frac{1}{\Delta}\cdot\frac{2}{3}\left(\frac{\Delta}{2}\right)^3 = \frac{\Delta^2}{12}.$$

Bớt một bit thì $\Delta$ tăng khoảng gấp đôi và sai số bình phương tăng khoảng bốn lần. Và vì $\Delta$ do giá trị **lớn nhất** quyết định, một giá trị xa mọi giá trị khác làm thô cả nhóm dùng chung bước với nó. Mọi kỹ thuật trong mục này đều xử lý một trong hai điều đó: chia nhóm cho khéo, hoặc làm cho sai số còn lại ít gây hại.

:::question affine-by-hand

:::question zero-exact

## Những số nào dùng chung một bước

Nhóm càng nhỏ thì giá trị lớn nhất của nhóm càng gần các giá trị còn lại, nên $\Delta$ càng nhỏ. Nhưng mỗi nhóm phải lưu một bước. Với nhóm $G$ trọng số và bước FP16:

$$\text{bit mỗi trọng số} = b + \frac{16}{G} \quad\text{(đối xứng)}, \qquad b + \frac{16 + b}{G} \quad \text{(bất đối xứng, } z \text{ lưu bằng } b \text{ bit)}.$$

INT4 đối xứng nhóm 32 là 4,5 bit, nhóm 128 là 4,125 bit. Bước cũng phải nằm cạnh nhóm của nó trong bộ nhớ: 128 mã 4 bit là 64 byte, đúng hai giao dịch 32 byte của GPU, và một bước 2 byte để ở nơi khác kéo thêm một giao dịch nữa (mục 13.2, bài 2).

Ba mức chia thường gặp cho trọng số: một bước cho cả ma trận (per-tensor), cho mỗi hàng tức mỗi đầu ra (per-row, hay per-channel), và cho mỗi nhóm $G$ trọng số liền nhau trong hàng (per-group). Bảng dưới đo cả ba, với số bit đã tính phần bước:

| Mã | Dùng chung bước | Đối xứng: bit thật | loss tăng | Bất đối xứng: bit thật | loss tăng |
|---|---|---|---|---|---|
| 8 bit | ma trận | 8,00 | +0,0003 (+0,0000…+0,0005) | 8,00 | +0,0006 (+0,0004…+0,0007) |
| 8 bit | hàng | 8,11 | −0,0001 (−0,0003…+0,0002) | 8,16 | +0,0001 (−0,0001…+0,0002) |
| 4 bit | ma trận | 4,00 | +0,095 (+0,084…+0,105) | 4,00 | +0,073 (+0,063…+0,079) |
| 4 bit | hàng | 4,11 | +0,034 (+0,033…+0,037) | 4,13 | +0,025 (+0,023…+0,026) |
| 4 bit | nhóm 32 | 4,50 | +0,021 (+0,019…+0,022) | 4,63 | +0,016 (+0,014…+0,018) |
| 3 bit | hàng | 3,11 | +0,249 (+0,231…+0,270) | 3,13 | +0,140 (+0,137…+0,143) |
| 3 bit | nhóm 32 | 3,50 | +0,158 (+0,155…+0,163) | 3,60 | +0,078 (+0,068…+0,087) |
| 2 bit | hàng | 2,11 | +4,135 (+4,067…+4,250) | 2,12 | +1,361 (+1,319…+1,389) |
| 2 bit | nhóm 32 | 2,50 | +2,777 (+2,647…+2,960) | 2,57 | +0,711 (+0,617…+0,758) |
| 2 bit | nhóm 8 | 4,00 | +1,405 (+1,391…+1,422) | 4,25 | +0,268 (+0,250…+0,285) |

(Với nhóm 32, nhóm cuối của `down_proj` ngắn hơn vì 344 không chia hết cho 32.) Bảng cho ba điều.

**Tám bit gần như miễn phí**: loss đổi không quá 0,001 bit, ngang độ ồn giữa các seed. Ở mô hình này, INT8 cho trọng số không phải chỗ phải lo; với mô hình lớn, bằng chứng là số đo OPT-175B trong phần "Chiều ngoại lai".

**Một bước cho mỗi hàng thì đáng; bước cho từng nhóm rất nhỏ thì không thay được bit của mã.** Hai dòng cùng tốn đúng 4,00 bit thật, đối xứng: mã 4 bit với một bước cho cả ma trận tăng loss 0,095; mã 2 bit với một bước cho mỗi 8 trọng số tăng 1,41. Dồn bit vào bước không thay được các mức của mã. Ngược lại, từ một bước cho cả ma trận xuống một bước mỗi hàng chỉ thêm 0,11 bit mà loss ở 4 bit giảm từ 0,095 còn 0,034.

**Bất đối xứng lợi nhất khi có ít mức.** Lưới đối xứng dùng $2^b - 1$ mức chứ không phải $2^b$: ở 8 bit là 255 thay vì 256, không ai để ý, nhưng ở 2 bit chỉ còn ba mức $\{-\Delta, 0, \Delta\}$ thay vì bốn. Theo hàng, loss tăng 4,14 với ba mức và 1,36 với bốn. Cả hai mô hình đó đều đã hỏng; bài 2 sẽ làm tốt hơn mà không thêm bit nào.

:::question effective-bits

## Nhân ma trận bằng số nguyên

Quantize trọng số để tiết kiệm bộ nhớ là một chuyện. Muốn chính phép nhân chạy bằng số nguyên thì activation cũng phải thành số nguyên, và khi đó không phải cách chia nhóm nào cũng dùng được.

Lớp tuyến tính tính $Y = XW^\top$: $Y_{ik} = \sum_j x_{ij} w_{kj}$, với $i$ là token, $j$ là chiều đầu vào, $k$ là chiều đầu ra. Quantize activation bất đối xứng theo token (bước $\Delta^x_i$, điểm không $z_i$), trọng số đối xứng theo hàng (bước $\Delta^w_k$):

$$Y_{ik} \approx \sum_j \Delta^x_i (q^x_{ij} - z_i)\,\Delta^w_k\, q^w_{kj} = \Delta^x_i\, \Delta^w_k \Big(\underbrace{\sum_j q^x_{ij}\, q^w_{kj}}_{\text{phép nhân số nguyên}} - z_i \underbrace{\sum_j q^w_{kj}}_{\text{tính sẵn}}\Big).$$

Cả hai bước ra được ngoài tổng vì chúng **không phụ thuộc $j$**. Tổng đầu là một phép nhân ma trận số nguyên thuần túy. Tổng thứ hai chỉ phụ thuộc trọng số, tính một lần lúc nạp mô hình. Nếu trọng số cũng bất đối xứng thì có thêm số hạng $z^w_k \sum_j q^x_{ij}$, phải tính lại cho mỗi token; đó là lý do trọng số thường đối xứng.

**Khi nào thì tràn?** Mã đối xứng 8 bit có độ lớn tối đa 127, mã bất đối xứng tối đa 255. Vì vậy một tích tới $127^2 = 16\,129$ khi activation đối xứng và $255 \cdot 127 = 32\,385$ khi bất đối xứng. Cả hai không vừa 8 bit, nên tổng được cộng dồn ở **INT32**, giới hạn $2^{31} - 1$. Với $d_\text{in} = 4\,096$, tổng lớn nhất là 66 064 384 (khoảng 3 % giới hạn) hay 132 648 960 (khoảng 6 %). Chia $2^{31} - 1$ cho từng tích: chắc chắn không tràn tới 133 144 chiều nếu đối xứng, tới 66 311 chiều nếu bất đối xứng.

Trừ điểm không xong thì $|q^x_{ij} - z_i|$ cũng không quá 255, nên kết quả có cùng giới hạn. Hàm `code_matmul` trong bài tập nhận mã bất kỳ, nên nó kiểm tra cả tích của hai ma trận mã lẫn kết quả. Quên nới kiểu trước khi nhân là lỗi kinh điển: trong NumPy, tích của hai mảng `int8` vẫn là `int8` và tràn không báo gì.

Bước theo **chiều đầu vào** thì khác: $\Delta^x_{j}$ nằm trong tổng, phải nhân vào từng số hạng, và phép nhân không còn là số nguyên thuần túy. Các đơn vị nhân ma trận của phần cứng không có chỗ cho phép nhân xen giữa đó (Xiao và cộng sự, 2023). Hãy nhớ giới hạn này; nó là lý do các chiều ngoại lai ở phần sau khó xử lý.

:::question int-matmul-steps

## Weight-only và W8A8: hai mục đích khác nhau

**Weight-only** (thường là INT4) lưu trọng số ít bit, rồi đổi về BF16 ngay trước khi nhân. Số byte đọc từ bộ nhớ giảm; số FLOP không đổi. **W8A8** quantize cả hai vế và nhân bằng số nguyên. Tensor Core của H100 nhân được INT8 (cũng như FP8) với tốc độ gấp đôi BF16, nên W8A8 giảm cả byte lẫn thời gian tính.

:::question granularity-match

Loại nào có ích phụ thuộc bước đó bị giới hạn bởi gì. Dùng cận dưới của mục 14, bài 3 cho Llama 3 8B trên H100, với số đếm chính xác: một bước decode đọc 6 979 321 856 trọng số trong khối và 525 336 576 của `lm_head`, tức 15,01 GB ở BF16 (bỏ qua FLOP của attention). Chuyển phần trong khối sang INT4 đối xứng nhóm 128 (4,125 bit), phần đó còn 3,60 GB và cả bước đọc 4,65 GB. Mỗi chuỗi có 8 192 token trong cache BF16:

| Batch | Phần tuyến tính, BF16 | Phần tuyến tính, INT4 | Đọc KV cache | Cả bước, BF16 | Cả bước, INT4 |
|---|---|---|---|---|---|
| 1 | 4,48 ms | 1,39 ms | 0,32 ms | 4,80 ms | 1,71 ms |
| 32 | 4,48 ms | 1,39 ms | 10,26 ms | 14,74 ms | 11,64 ms |

Ở batch 1, trọng số INT4 làm cận dưới giảm 2,8 lần. Ở batch 32 với ngữ cảnh dài, nó chỉ giảm 21 %, vì phần lớn byte là KV cache: muốn nhanh hơn nữa phải quantize chính cache (bài 3).

Mô hình chi phí của mục 17.1, bài 1 thêm phần cố định $t_0$ của mỗi bước và hai tỉ lệ $\eta_F$, $\eta_W$ thật sự đạt được so với tốc độ tính và băng thông trên giấy. Với các hằng số giả định, không đo trên H100 ($t_0$ = 2 ms, $\eta_F$ = 0,7, $\eta_W$ = 0,8), nó cho cùng kết luận với mức lợi nhỏ hơn, vì $t_0$ không giảm: batch 1 từ 8,0 xuống 4,1 ms, batch 32 từ 20,4 xuống 16,6 ms. Cho $\eta_W$ chạy từ 0,6 tới 0,9, batch 1 vẫn nhanh lên khoảng hai lần và batch 32 vẫn chỉ giảm khoảng một phần năm.

Weight-only còn làm phần tuyến tính bị giới hạn bởi tính toán sớm hơn. Với $x$ token mỗi bước, cận dưới của phần này là $\max(2Nx/F,\ S/W)$: $N$ là số tham số tham gia phép nhân, $F$ = 989,5 TFLOP/s là tốc độ tính BF16, $S$ là số byte trọng số phải đọc, và $W$ = 3,35 TB/s là băng thông bộ nhớ (riêng ở đây $W$ không phải ma trận trọng số). Hai vế bằng nhau ở **điểm gãy**: $x \approx 295$ token với BF16, nhưng $x \approx 92$ với INT4, vì $S$ giảm mà FLOP thì không. Prefill một prompt dài đã ở xa bên kia điểm gãy, nên không được lợi gì từ trọng số 4 bit.

**Đổi ngược ở đâu cũng quan trọng.** Cận dưới giả định trọng số đi từ bộ nhớ vào thẳng thanh ghi rồi được đổi tại chỗ. Nếu viết bằng PyTorch thông thường, `q.to(bfloat16) * scale` là một kernel riêng, ghi cả ma trận BF16 ra bộ nhớ rồi phép nhân đọc lại nó. Bảng dưới đo một ma trận 14 336 × 4 096 (cỡ một ma trận MLP của Llama 3 8B, 117 MB ở BF16) trên RTX 5060 Ti bằng PyTorch 2.16.0 eager, trung vị của 200 lần sau 50 lần làm nóng (80 % số lần nằm trong 1,2 % quanh trung vị), luân phiên bốn ma trận để dữ liệu không nằm sẵn trong L2:

| Số token | BF16 | INT8, đổi rồi nhân | INT4 (hai mã mỗi byte), đổi rồi nhân |
|---|---|---|---|
| 1 | 0,28 ms | 1,52 ms | 3,10 ms |
| 256 | 0,62 ms | 1,88 ms | 3,48 ms |
| 1 024 | 2,49 ms | 3,75 ms | 5,31 ms |
| 4 096 | 10,17 ms | 11,35 ms | 12,80 ms |

Ở một token, bản INT8 **chậm gấp 5,4 lần** dù trọng số nhỏ bằng nửa. Đếm byte cho thấy lý do: đọc mã (59 MB), ghi ma trận BF16 (117), đọc lại và ghi kết quả nhân với $\Delta$ (117 + 117), rồi phép nhân đọc nó (117), tổng 528 MB, ít nhất 1,18 ms ở 448 GB/s. Bản INT4 đọc ít mã hơn mà còn chậm hơn, vì tách hai mã trong một byte rồi trừ điểm không là thêm vài kernel nữa, mỗi kernel lại đọc và ghi cả ma trận.

Phần thêm gần như không đổi theo số token, nên với 4 096 token nó chỉ còn 12 %. Vậy INT4 làm mô hình **nhỏ** hơn ngay lập tức, nhưng chỉ làm nó **nhanh** hơn khi có một kernel đổi mã ngay trong phép nhân, không ghi ma trận trung gian ra bộ nhớ.

:::question batch-and-bytes

## Chiều ngoại lai

Trọng số của một lớp thường có phân phối gọn quanh 0. Activation thì không. Dettmers và cộng sự (2022, LLM.int8()) thấy rằng trong các mô hình lớn, vài **chiều** cố định của trạng thái ẩn mang giá trị lớn hơn các chiều khác tới 20 lần: đó là các chiều ngoại lai mà mục 4.4, bài 2 đã nhắc. Trong các mô hình họ khảo sát, từ cỡ 6,7 tỉ tham số chúng có mặt ở mọi lớp và ở khoảng ba phần tư số token.

Bước theo token không cứu được: **phần lớn** token đều chứa chiều đó, nên phần lớn token đều có $\Delta$ lớn. Trong bài báo SmoothQuant (Xiao và cộng sự, 2023), OPT-175B có độ chính xác trung bình 71,6 % ở FP16 trên bốn bộ đánh giá. Activation INT8 theo token đưa nó về 31,7 %; theo chiều đầu vào thì vẫn 71,4 %, nhưng đó chính là cách chia mà phép nhân số nguyên không làm được.

**Mô hình nhỏ không có hiện tượng này.** W8A8 với activation theo token chỉ thêm 0,0004 bit vào loss của mô hình trong bài. Để thấy cơ chế, bài **dựng nhân tạo** các chiều ngoại lai mà không đổi hàm mà mô hình tính: sau mỗi RMSNorm, nhân hai chiều (5 và 77) với $c$, và chia cột trọng số tương ứng của các lớp đọc nó cho $c$. Mỗi tích $x_j w_{kj}$ giữ nguyên, nên bản FP32 cho đúng loss cũ. Chỉ độ khó của việc quantize thay đổi:

| $c$ | Một bước cho cả batch | Bước theo token | Theo token, tách chiều ngoại lai | Dời bằng SmoothQuant, một bước cho cả batch |
|---|---|---|---|---|
| 1 | +0,008 (+0,007…+0,009) | +0,0004 (+0,0002…+0,0006) | +0,0003 (+0,0001…+0,0005) | +0,0084 (+0,0076…+0,0092) |
| 10 | +0,022 (+0,021…+0,024) | +0,0022 (+0,0015…+0,0030) | +0,0002 (−0,0001…+0,0005) | +0,0084 (+0,0075…+0,0092) |
| 30 | +0,160 (+0,140…+0,173) | +0,0189 (+0,0187…+0,0193) | +0,0002 (−0,0001…+0,0005) | +0,0083 (+0,0076…+0,0091) |
| 100 | +3,548 (+3,431…+3,667) | +0,3368 (+0,2703…+0,3842) | +0,0002 (−0,0001…+0,0005) | +0,0086 (+0,0077…+0,0092) |

(Trọng số INT8 theo hàng ở mọi cột; hai cột cuối là hai cách chữa của phần sau.) Mô hình ở bốn dòng tính **cùng một hàm**, vậy mà với $c = 100$ bản W8A8 một bước mất 3,5 bit mỗi byte, tức hỏng hẳn. Bước theo token chỉ làm chậm lại cùng kiểu hỏng: 0,002, 0,019, rồi 0,34.

:::question outlier-levels

## Hai cách chữa

**Tách ra (LLM.int8()).** Gọi $O$ là tập các chiều có ít nhất một $|x_{ij}|$ vượt ngưỡng 6. Phép nhân được chia đôi:

$$XW^\top \approx \underbrace{X_{:,O}\, W_{:,O}^\top}_{\text{FP16}} + \underbrace{X_{:,\bar O}\, W_{:,\bar O}^\top}_{\text{INT8, bước theo token và theo hàng}}$$

Phần INT8 giờ có bước tính trên các chiều còn lại, nên lại mịn. Với mô hình 13 tỉ tham số của bài báo, perplexity trên C4 là 12,45 ở FP32, 16,48 với INT8 theo hàng và theo token, và 12,45 khi thêm phép tách. Cái giá là hai phép nhân và một bước chọn chiều phụ thuộc dữ liệu; bài báo ghi nhận với mô hình dưới 6,7 tỉ tham số nó có thể chậm hơn FP16. LLM.int8() vì vậy là cách để mô hình **vừa** bộ nhớ, không phải để nó nhanh.

Ngưỡng 6 là một con số tuyệt đối, chọn cho activation của những mô hình đó. Trong mô hình nhỏ của bài, không có ngoại lai nào thật sự, vẫn có 12–16 % số chiều đầu vào của `down_proj` vượt 6 trong một batch, vì tích hai nhánh của SwiGLU tự nhiên lớn. Chúng được nhân bằng FP16 mà loss chẳng tốt hơn (0,0003 so với 0,0004). Trước khi dùng ngưỡng cho một mô hình mới, hãy đếm bao nhiêu chiều vượt nó. Ngưỡng cũng dễ bị quên: `BitsAndBytesConfig` của `transformers` 5.27.1 đặt `llm_int8_threshold=6.0`, nhưng lớp `Linear8bitLt` của `bitsandbytes` 0.51.0 dùng trực tiếp thì mặc định `threshold=0.0`, tức **không** tách.

**Dời đi (SmoothQuant).** Phép dựng nhân tạo ở trên chạy ngược lại chính là một cách chữa. Chọn một hệ số $c_j$ cho mỗi chiều đầu vào:

$$XW^\top = (X\,\text{diag}(c)^{-1})\,(W\,\text{diag}(c))^\top, \qquad c_j = \frac{(\max_i |x_{ij}|)^{p}}{(\max_k |w_{kj}|)^{1-p}}.$$

Với số mũ $p = 1$ (tham số `strength` trong bài tập), mọi chiều của activation có cùng độ lớn, và mọi khác biệt dồn sang trọng số; với $p = 0$ thì ngược lại. Ở $p = 0{,}5$, sau khi đổi, $\max|x_j|$ và $\max|w_j|$ cùng bằng $\sqrt{\max|x_j| \cdot \max|w_j|}$: hai bên chia nhau độ khó. Ví dụ một chiều có $\max|x_j| = 16$ và $\max|w_j| = 0{,}25$: $c_j = 4/0{,}5 = 8$, và cả hai trở thành 2.

$\max|x_j|$ được đo trước trên một ít văn bản mẫu (**dữ liệu hiệu chỉnh**, calibration data). Phép chia cho $c$ được gộp vào trọng số của lớp chuẩn hóa đứng trước, nên lúc phục vụ không tốn thêm phép tính nào. Bài báo dùng số mũ 0,5 cho OPT và BLOOM, cao hơn cho mô hình có nhiều ngoại lai hơn. Trên mô hình của bài, số mũ 0,5 giữ loss tăng ở khoảng 0,008 với mọi $c$, kể cả khi chỉ có một bước cho cả batch: phép dời xóa sạch phần nhân tạo.

Phần 0,008 còn lại đã có sẵn ở $c = 1$, và nó đến từ `down_proj`. Chỉ quantize đầu vào của riêng lớp này, một bước cho cả batch, đã làm loss tăng 0,0078 (0,0067–0,0087); năm lớp đứng sau RMSNorm cộng lại chỉ 0,0002. Phép dời trong bảng bỏ qua `down_proj`, vì đầu vào của nó là tích hai nhánh của SwiGLU chứ không phải đầu ra của một lớp chuẩn hóa. Nhưng chia một nhánh cho $c$ là chia cả tích, nên có thể gộp phép chia vào các hàng của `up_proj`; khi đó 0,0084 còn 0,0042 (0,0039–0,0044).

Hai cột cuối của bảng cũng khác nhau ở cách chia bước, nên đừng so thẳng 0,0002 với 0,0084. Khi cùng dùng bước theo token, phép dời cho 0,0007, gần bằng phép tách.

Cả hai cách dựa vào cùng một sự thật: ngoại lai nằm ở **chiều cố định**. Nếu giá trị lớn xuất hiện ngẫu nhiên ở mọi chiều thì không có gì để tách hay để dời.

**Khi chọn giữa INT8 và FP8.** Mục 2.6, bài 1 đo rằng FP8 gần như không nhạy với một giá trị ngoại lai gấp 50 lần, vì sai số của nó tỉ lệ với từng giá trị chứ không với giá trị lớn nhất. Trên phần cứng có Tensor Core FP8, W8A8 bằng FP8 tránh được phần lớn vấn đề của hai phần vừa rồi; INT8 vẫn cần các cách chữa này.

## Bài tập

Phần cần viết trong `intquant.py`, bằng NumPy:

- `fit_grid`, `quantize`, `dequantize`: lưới đối xứng và bất đối xứng, với `axis` chọn những giá trị nào dùng chung bước.
- `round_groups`, `bits_per_weight`: trọng số theo nhóm và số bit thật.
- `code_matmul`, `int8_matmul`: phép nhân số nguyên có điểm không, và một lớp W8A8.
- `outlier_columns`, `split_matmul`, `smoothing_factors`: hai cách chữa chiều ngoại lai.

Test kiểm tra số 0 đổi ngược đúng bằng 0, sai số không quá nửa bước, lát toàn số 0 và lát hằng, nhóm so với một vòng lặp, và số bit đếm tay. Phép nhân số nguyên được so với phép cộng bằng số nguyên Python, kể cả khi mã vào là `uint8` và `int8`, và phải báo lỗi thay vì tràn. Trên một lớp có một chiều ngoại lai dựng sẵn, INT8 thường phải sai trên 20 %, còn phép tách và phép dời đưa sai số về dưới 3 %.

:::exercise integer-quantizers

## Tóm tắt

- Lưới đều có sai số tối đa $\Delta/2$ và phương sai $\Delta^2/12$; $\Delta$ do giá trị lớn nhất trong nhóm dùng chung bước quyết định.
- Nhóm nhỏ hơn thì sai số nhỏ hơn nhưng tốn bit cho bước; so sánh phải theo số bit thật, không theo $b$.
- Phép nhân số nguyên cho phép bước theo token và theo hàng trọng số, không cho phép bước theo chiều đầu vào.
- Weight-only giảm byte, có ích nhất ở batch nhỏ; W8A8 giảm cả thời gian tính. Khi batch lớn và ngữ cảnh dài, KV cache là phần tiếp theo cần quantize (bài 3; công thức ở mục 8.3–8.6, bài 5).
- Chiều ngoại lai cố định làm hỏng INT8 theo token; LLM.int8() tách chúng, SmoothQuant dời chúng sang trọng số. Bài 2 dùng lại ý tưởng dời cho trọng số 4 bit.
