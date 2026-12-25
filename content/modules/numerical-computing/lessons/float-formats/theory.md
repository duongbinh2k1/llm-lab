# Định dạng số thực dấu phẩy động

Một model 8 tỉ tham số lưu bằng FP32 chiếm 32 GB; cùng model đó bằng BF16 chỉ còn 16 GB và chạy nhanh hơn trên tensor core. Đổi định dạng số là đổi bộ nhớ, tốc độ và độ chính xác cùng lúc. Để chọn đúng, cần biết một số float thật sự được lưu bằng những bit nào.

## Ba trường của một số float

Theo chuẩn IEEE 754, một số float gồm ba trường bit:

- **Dấu** $s$ (1 bit): 0 là dương, 1 là âm.
- **Mũ** $E$ ($e$ bit): lưu dưới dạng số không dấu, trừ đi một **bias** $= 2^{e-1} - 1$ để có mũ thật.
- **Định trị** $F$ ($f$ bit): phần lẻ sau dấu chấm nhị phân.

Với số **normal** (mũ không toàn 0, không toàn 1), giá trị là:

$$v = (-1)^s \times 2^{E - \text{bias}} \times \left(1 + \frac{F}{2^f}\right)$$

Số 1 đứng trước là **bit ẩn**: mọi số nhị phân khác 0 đều bắt đầu bằng 1 khi viết dạng khoa học, nên không cần tốn bit lưu nó.

FP16 có $e = 5$, $f = 10$, nên bias $= 15$. Giải mã tay bit pattern `0 10000 1000000000`:

| Trường | Bit | Giá trị |
|---|---|---|
| Dấu | `0` | dương |
| Mũ | `10000` = 16 | $2^{16 - 15} = 2$ |
| Định trị | `1000000000` = 512 | $1 + 512/1024 = 1{,}5$ |

Kết quả: $2 \times 1{,}5 = 3$.

:::question fp16-bias

:::question decode-pattern

Đa số số thập phân không biểu diễn chính xác được. $0{,}1$ trong hệ nhị phân là $0{,}000110011\ldots$ lặp vô hạn, nên phải làm tròn về số gần nhất mà định dạng giữ được. Gõ một số vào ô bên dưới để xem giá trị thật được lưu, hoặc bấm từng bit để xem giá trị thay đổi thế nào.

:::widget float-explorer {"format": "fp16", "value": 0.1}

## Giá trị đặc biệt

Hai giá trị của trường mũ được dành riêng:

| Mũ | Định trị | Ý nghĩa |
|---|---|---|
| toàn 0 | 0 | $\pm 0$ (có cả $-0$) |
| toàn 0 | khác 0 | **subnormal**: $(-1)^s \times 2^{1 - \text{bias}} \times \frac{F}{2^f}$, không có bit ẩn |
| toàn 1 | 0 | $\pm\infty$ |
| toàn 1 | khác 0 | NaN |

Subnormal lấp khoảng trống giữa 0 và số normal nhỏ nhất, đổi lại chúng mất dần độ chính xác. Với FP16, số normal nhỏ nhất là $2^{-14} \approx 6{,}1 \times 10^{-5}$, còn subnormal nhỏ nhất là $2^{-24} \approx 6 \times 10^{-8}$. Gradient nhỏ hơn mức đó làm tròn về 0, đây là lý do training FP16 cần **loss scaling**: nhân loss với một hệ số lớn trước khi lan truyền ngược, để gradient không chìm mất.

:::question nan-patterns

## Phạm vi và độ chính xác

Hai đại lượng mô tả một định dạng:

- **Phạm vi** do số bit mũ quyết định. Số lớn nhất là $(2 - 2^{-f}) \times 2^{\text{bias}}$: với FP16 là $(2 - 2^{-10}) \times 2^{15} = 65504$.
- **Độ chính xác** do số bit định trị quyết định. **Epsilon** $= 2^{-f}$ là khoảng cách từ 1 tới số kế tiếp lớn hơn; mọi phép làm tròn có sai số tương đối tối đa $\varepsilon / 2$, miễn là kết quả không tràn và không rơi vào vùng subnormal.

:::question fp16-max

Khoảng cách giữa hai số liên tiếp không cố định: nó tỉ lệ với độ lớn. Trong đoạn $[2^k, 2^{k+1})$ có đúng $2^f$ số cách đều nhau, khoảng cách là $2^{k - f}$. Với FP16, đoạn $[2048, 4096)$ có khoảng cách 2, nên 2049 không tồn tại: nó làm tròn về 2048 (hòa thì làm tròn về số có định trị chẵn). Một bộ đếm FP16 cộng dần từng 1 sẽ đứng yên mãi ở 2048.

:::question gap-2048

## FP32, FP16 và BF16

| | FP32 | FP16 | BF16 |
|---|---|---|---|
| Bit (dấu, mũ, định trị) | 1, 8, 23 | 1, 5, 10 | 1, 8, 7 |
| Số lớn nhất | $3{,}4 \times 10^{38}$ | 65504 | $3{,}39 \times 10^{38}$ |
| Epsilon | $1{,}19 \times 10^{-7}$ | $9{,}77 \times 10^{-4}$ | $7{,}81 \times 10^{-3}$ |
| Chữ số thập phân tin được | khoảng 7,2 | khoảng 3,3 | khoảng 2,4 |

Số chữ số thập phân là $(f + 1) \log_{10} 2$: bit ẩn cũng là một bit chính xác.

BF16 ("brain float") được thiết kế cho deep learning: giữ nguyên 8 bit mũ của FP32, hy sinh định trị. Hệ quả:

- Phạm vi gần bằng FP32, nên gradient và activation hiếm khi tràn hay chìm: **không cần loss scaling**.
- Đổi FP32 sang BF16 chỉ là giữ 16 bit cao (kèm làm tròn), phần cứng làm gần như miễn phí.
- Độ chính xác thấp, nhưng mạng neural chịu nhiễu tốt; phép cộng dồn quan trọng (tích vô hướng trong matmul) vẫn chạy trên bộ cộng FP32 bên trong tensor core.

Đổi định dạng trong widget ở trên sang BF16 rồi gõ lại 0,1: sai số lớn hơn FP16 khoảng 4 lần. Epsilon gấp 8 lần, nhưng sai số của một số cụ thể còn tùy nó nằm gần số biểu diễn được tới đâu.

:::question format-traits

:::question precision-order

:::question bf16-training

Bây giờ hãy tự viết bộ giải mã: từ 16 bit, tính giá trị của một số FP16, đúng với mọi trường hợp ở trên.

:::exercise decode-float16

## FP8: E4M3 và E5M2

Từ thế hệ Hopper (H100), tensor core nhân ma trận trực tiếp ở 8 bit, nhanh gấp đôi BF16, và weight hay KV cache lưu bằng FP8 chỉ tốn một nửa bộ nhớ. Với 8 bit, không thể vừa có phạm vi rộng vừa có độ chính xác, nên NVIDIA, Arm và Intel đề xuất (2022), rồi chuẩn OCP OFP8 (2023) chuẩn hóa, hai biến thể:

| | E4M3 | E5M2 |
|---|---|---|
| Bit (dấu, mũ, định trị) | 1, 4, 3 | 1, 5, 2 |
| Bias | 7 | 15 |
| Số lớn nhất | 448 | 57344 |
| Normal nhỏ nhất | $2^{-6} \approx 0{,}0156$ | $2^{-14} \approx 6{,}1 \times 10^{-5}$ |
| Subnormal nhỏ nhất | $2^{-9} \approx 0{,}00195$ | $2^{-16} \approx 1{,}5 \times 10^{-5}$ |
| Epsilon | $2^{-3} = 0{,}125$ | $2^{-2} = 0{,}25$ |
| Vô cực | không có | có (như IEEE) |
| NaN | chỉ S.1111.111 | mũ toàn 1, định trị khác 0 |

E5M2 chính là FP16 cắt bớt 8 bit định trị, nên các quy tắc của mục trước áp dụng nguyên vẹn. E4M3 thì phá lệ: nếu giữ mũ toàn 1 cho vô cực và NaN, số lớn nhất chỉ là $1{,}875 \times 2^{7} = 240$. Thay vào đó E4M3 dùng mũ toàn 1 cho số thường, chỉ dành đúng một pattern (định trị cũng toàn 1) cho NaN. Pattern lớn nhất còn lại là S.1111.110, tức $2^{15 - 7} \times (1 + 6/8) = 448$. Không có vô cực, nên khi lượng tử hóa, thư viện thường **bão hòa**: kẹp mọi giá trị vượt 448 về 448, vì một NaN lọt vào sẽ lan khắp phép nhân ma trận.

:::widget float-explorer {"format": "e4m3", "value": 0.1}

Widget này đặt sẵn FP8 E4M3 với 0,1: bạn nhận 0,1015625, sai 1,6%. Gõ 300: bạn nhận 288, vì trong bậc $[256, 448]$ các số cách nhau 32. Gõ 1000: E5M2 cho 1024, còn E4M3 cho NaN. Widget làm theo phép chuyển đổi "không bão hòa" của chuẩn OCP, trong đó giá trị tràn của E4M3 thành NaN vì không có vô cực để thay; code lượng tử hóa thường kẹp về $\pm 448$ trước khi làm tròn, như bài tập cuối bài. Một phép ép kiểu trần như `tensor.to(torch.float8_e4m3fn)` thì không kẹp, nên giá trị tràn vẫn có thể thành NaN.

:::question e4m3-max

:::question fp8-roles

### Scale: đưa dữ liệu vào đúng vùng

Phạm vi động của E4M3 (từ normal nhỏ nhất tới số lớn nhất) chỉ là $448 / 2^{-6} \approx 2{,}9 \times 10^{4}$, so với khoảng $10^{76}$ của BF16. Weight thường cỡ 0,02, nằm sát vùng subnormal của E4M3 nơi độ chính xác tương đối kém dần; activation có thể vượt 448. Vì thế FP8 **luôn đi kèm một scale** lưu bằng FP32:

$$q = \mathrm{round}_{\text{E4M3}}(w / s), \qquad w \approx q \cdot s, \qquad s = \frac{\max |w|}{448}$$

Chọn $s$ như vậy đưa phần tử lớn nhất về đúng 448, tận dụng cả phạm vi. Câu hỏi là một scale cho bao nhiêu phần tử:

- **Per-tensor**: một scale cho cả tensor. Rẻ nhất, là cách của Transformer Engine trên H100.
- **Per-channel** (per-row): một scale cho mỗi hàng (kênh đầu ra) của weight, hay mỗi token của activation.
- **Per-block**: một scale cho mỗi khối nhỏ. DeepSeek-V3 huấn luyện bằng FP8 với khối $1 \times 128$ cho activation và $128 \times 128$ cho weight. Chuẩn MX (MXFP8, hỗ trợ trên Blackwell) dùng khối 32 phần tử với scale là một lũy thừa của 2 lưu trong 8 bit (E8M0).

Điều đáng chú ý là FP8 nhạy với outlier (giá trị ngoại lai) **ít hơn** INT8 rất nhiều. Một thí nghiệm với ma trận weight $64 \times 256$, phần tử cỡ 0,02, trong đó hàng 3 bị nhân lên làm outlier. Sai số tương đối trên 63 hàng còn lại:

| Outlier gấp | FP8 per-tensor | FP8 per-channel | INT8 per-tensor | INT8 per-channel |
|---|---|---|---|---|
| 1 | 2,6% | 2,6% | 0,9% | 0,7% |
| 50 | 2,6% | 2,6% | 33% | 0,7% |
| 10 000 | 3,9% | 2,6% | 100% | 0,7% |

INT8 chia đều khoảng $[-\max, \max]$ thành 255 nấc: outlier gấp 50 lần làm nấc rộng tới mức gần một nửa weight bình thường làm tròn về 0 (gấp 100 lần thì khoảng ba phần tư). FP8 thì có sai số **tương đối** gần như không đổi trên cả phạm vi normal, nên outlier chỉ gây hại khi nó đẩy các giá trị khác xuống tận vùng subnormal (ở đây outlier gấp 1000 lần vẫn chưa thấy khác biệt, phải tới hàng chục nghìn lần). Ngược lại, khi dữ liệu không có outlier, INT8 per-channel chính xác hơn FP8: 8 bit chia đều cho 255 nấc tốt hơn 3 bit định trị. Đây là lý do FP8 hợp với activation (nhiều outlier, phân bố đuôi dài). Với weight thì cả hai đều phổ biến: lượng tử hóa chỉ weight xuống 4-8 bit thường dùng số nguyên (GPTQ, AWQ), còn khi cả weight lẫn activation đều 8 bit (W8A8) để nhân trên tensor core FP8, weight cũng ở E4M3.

Hai cách chọn scale theo thời gian:

- **Delayed scaling**: dùng max của các bước trước (amax history, mặc định của Transformer Engine là 1024 bước), không cần đọc tensor hai lần. Bản đầu của Transformer Engine dùng cách này. Vì max lấy từ quá khứ, tensor hiện tại có thể vượt 448, nên ở đây việc kẹp mới thật sự cần.
- **Current scaling**: tính max của chính tensor hiện tại. Chính xác hơn, tốn thêm một lượt reduction.

:::question fp8-scale

:::question fp8-outlier

Bài tập dưới đây làm phép làm tròn E4M3 bằng NumPy, rồi so sánh per-tensor với per-channel trên một ma trận có outlier.

:::exercise quantize-fp8

## Bộ nhớ của model

Số byte của một tham số bằng số bit chia 8 (FP8 là 1 byte, cộng phần rất nhỏ cho các scale), nên trọng số của model chiếm $N \times \text{byte/tham số}$. Đây là phép tính đầu tiên của mọi ước lượng inference: trọng số phải nằm vừa trong bộ nhớ GPU, và ở mỗi bước decode, GPU phải đọc lại toàn bộ chúng.

:::question model-memory

## Tóm tắt

- Giá trị normal là $(-1)^s \times 2^{E - \text{bias}} \times (1 + F/2^f)$, với bias $= 2^{e-1} - 1$.
- Mũ toàn 0 là số 0 hoặc subnormal (không bit ẩn), mũ toàn 1 là vô cực hoặc NaN.
- Bit mũ quyết định phạm vi, bit định trị quyết định độ chính xác; khoảng cách giữa hai số liên tiếp tỉ lệ với độ lớn.
- BF16 có phạm vi của FP32 với độ chính xác thấp hơn FP16, nên thay FP16 trong training.
- FP8 E4M3 (max 448, không vô cực, bão hòa) dùng cho weight và activation, E5M2 (max 57344) thường dùng cho gradient; với scale theo khối nhỏ, DeepSeek-V3 dùng E4M3 cho mọi tensor. FP8 luôn đi kèm một scale FP32: per-tensor, per-channel hoặc per-block.
- Định dạng float có sai số tương đối gần như đều, nên chịu outlier tốt hơn số nguyên cùng số bit; số nguyên chính xác hơn khi dữ liệu không có outlier.

Bài tiếp theo xem điều gì xảy ra khi **cộng** các số đã bị làm tròn: thứ tự cộng bắt đầu quan trọng.
