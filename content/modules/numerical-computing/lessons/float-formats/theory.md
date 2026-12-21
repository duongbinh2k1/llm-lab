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

:::note
Các định dạng 8 bit (FP8) dùng cùng công thức cho số normal và subnormal, với vài ngoại lệ. E4M3 (4 bit mũ, 3 bit định trị) bỏ vô cực để mở rộng phạm vi: chỉ pattern toàn 1 là NaN, và số lớn nhất là 448. E4M3 dùng cho weight và activation (forward pass, cả khi training lẫn inference), E5M2 (5 bit mũ, 2 bit định trị) cho gradient vì cần phạm vi rộng hơn. Các module về quantization quay lại chủ đề này.
:::

## Bộ nhớ của model

Số byte của một tham số bằng số bit chia 8, nên trọng số của model chiếm $N \times \text{byte/tham số}$. Đây là phép tính đầu tiên của mọi ước lượng inference: trọng số phải nằm vừa trong bộ nhớ GPU, và ở mỗi bước decode, GPU phải đọc lại toàn bộ chúng.

:::question model-memory

Bây giờ hãy tự viết bộ giải mã: từ 16 bit, tính giá trị của một số FP16, đúng với mọi trường hợp ở trên.

:::exercise decode-float16

## Tóm tắt

- Giá trị normal là $(-1)^s \times 2^{E - \text{bias}} \times (1 + F/2^f)$, với bias $= 2^{e-1} - 1$.
- Mũ toàn 0 là số 0 hoặc subnormal (không bit ẩn), mũ toàn 1 là vô cực hoặc NaN.
- Bit mũ quyết định phạm vi, bit định trị quyết định độ chính xác; khoảng cách giữa hai số liên tiếp tỉ lệ với độ lớn.
- BF16 có phạm vi của FP32 với độ chính xác thấp hơn FP16, nên thay FP16 trong training.

Bài tiếp theo xem điều gì xảy ra khi **cộng** các số đã bị làm tròn: thứ tự cộng bắt đầu quan trọng.
