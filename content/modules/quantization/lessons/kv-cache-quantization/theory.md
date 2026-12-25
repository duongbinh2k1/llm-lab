# Quantize KV cache

Bài 1 cho thấy ở batch 32 với 8 192 token mỗi chuỗi, trọng số INT4 chỉ làm cận dưới của một bước decode giảm 21 %: phần lớn byte phải đọc là KV cache. Cache cũng là thứ quyết định bao nhiêu chuỗi vừa bộ nhớ. Vậy hãy quantize chính nó.

Các công cụ của hai bài trước không chuyển sang được nguyên vẹn. Cache **được ghi trong lúc phục vụ**, mỗi bước thêm một token, nên không có thời gian cho Cholesky hay tìm thang. Nội dung của nó phụ thuộc từng request, nên không có gì để hiệu chỉnh trước cho chính xác. Nó lại được đọc **toàn bộ** ở mỗi bước. Lưới phải tính được ngay, từ vài token vừa tới, và ghi xong thì thôi. Câu hỏi còn lại đúng là câu hỏi của bài 1: những số nào dùng chung một bước?

**Ký hiệu.** $K$ và $V$ là ma trận key và value của một head, mỗi hàng một token, mỗi cột một **kênh**, tức một chiều của head. Lưới trong bài lấy **điểm gốc là giá trị nhỏ nhất** của nhóm, một số thực FP16, thay cho điểm không nguyên của bài 1:

$$\Delta = \frac{\max - \min}{2^b - 1}, \qquad q = \text{round}\Big(\frac{x - \min}{\Delta}\Big), \qquad \hat x = q\,\Delta + \min.$$

KV cache không cần số 0 chính xác, nhưng cần khoảng giá trị sát dữ liệu: có những kênh của $K$ mà mọi giá trị đều dương. Trên mô hình nhỏ, chỉ riêng việc nới khoảng cho chứa 0 đã làm loss tăng từ 0,13 lên 0,20 khi quantize $K$ xuống 2 bit.

## Sai số đi qua attention thế nào

Đầu ra của attention cho một query $\mathbf q$ là $o = \sum_j A_j v_j$, với $A = \text{softmax}(z)$ và điểm $z_j = \mathbf q \cdot k_j / \sqrt{d_{head}}$ (ở đây $z$ là điểm attention, không phải điểm không của bài 1). Sai số ở key và ở value đi hai đường khác hẳn nhau.

**Key đi qua softmax.** Giả sử quantize làm mỗi điểm $z_j$ đổi tối đa $\epsilon$. Trọng số mới là $e^{z_j + \epsilon_j} / \sum_i e^{z_i + \epsilon_i}$. Tử số đổi theo hệ số trong $[e^{-\epsilon}, e^{\epsilon}]$, mẫu số cũng vậy, nên

$$e^{-2\epsilon} \le \frac{\hat A_j}{A_j} \le e^{2\epsilon}.$$

Ví dụ $z = (2;\ 0)$ cho $A = (0{,}88;\ 0{,}12)$. Đổi thành $(2{,}5;\ -0{,}5)$, tức $\epsilon = 0{,}5$, được $(0{,}95;\ 0{,}05)$: token thứ hai mất 60 % trọng số, sát với giới hạn $1 - e^{-1} = 63\,\%$. Sai số ở key vì vậy bị **khuếch đại theo hàm mũ**, và nó đổi **token nào** được đọc. Có một trường hợp vô hại: nếu mọi điểm cùng tăng một lượng thì softmax không đổi.

$\epsilon$ đến từ bước lưới. Điểm của token $j$ đổi $\mathbf q \cdot \delta k_j / \sqrt{d_{head}}$. Nếu sai số làm tròn của các kênh độc lập, phương sai của nó là $\frac{1}{12\, d_{head}}\sum_c q_c^2 \Delta_c^2$, với $\Delta_c$ là bước ở kênh $c$. Một kênh lớn riêng lẻ chỉ làm lớn $\Delta_c$ của chính nó nếu mỗi kênh có bước riêng, và làm lớn **mọi** $\Delta_c$ nếu cả token dùng chung một bước.

**Value được lấy trung bình.** Sai số của value là $\sum_j A_j \delta v_j$. Nếu sai số của các token độc lập, trung bình 0, phương sai $\sigma_j^2$, thì phương sai của tổng là $\sum_j A_j^2 \sigma_j^2$. Không có hàm mũ nào. Chú ý ký hiệu $\sigma_j$ theo token: sai số của một token chỉ gây hại theo mức token đó được chú ý. Câu này sẽ quyết định cách chia nhóm cho value.

:::question softmax-bound

## Theo kênh hay theo token

Lấy một head có $n$ token và $d_{head}$ kênh. Có hai cách gom $G$ số vào một nhóm:

- **Theo kênh** (per-channel): $G$ token liền nhau của **cùng một kênh** dùng chung bước. Một kênh lớn chỉ làm thô chính nó.
- **Theo token** (per-token): $G$ kênh của **cùng một token** dùng chung bước. Một token lớn chỉ làm thô chính nó.

KIVI (Liu và cộng sự, 2024) thử mọi tổ hợp ở 2 bit, nhóm 32, với Llama-2-13B. Điểm CoQA (FP16: 66,37; cao hơn là tốt hơn):

| | $V$ theo token | $V$ theo kênh |
|---|---|---|
| $K$ theo token | 52,93 | 2,80 |
| $K$ theo kênh | **63,53** | 2,88 |

Kết luận của họ: key theo kênh, value theo token. Phần key dễ hiểu: $K$ có vài kênh cố định rất lớn, như các chiều ngoại lai ở bài 1. Phần value thì lạ, vì sai số tái tạo của $V$ theo kênh còn **nhỏ hơn** theo token (3,73 so với 4,57 trong bảng của họ), vậy mà sai số của đầu ra attention lại gấp 14 lần. Họ giải thích bằng tính thưa của attention: đầu ra chỉ là trung bình của vài token quan trọng, và theo token thì sai số của các token khác không lan sang chúng.

**Đo trên mô hình nhỏ.** Vẫn ba mô hình byte của bài 1, toàn bộ tập kiểm tra, loss tăng thêm so với FP32. Mỗi head có 32 kênh nên nhóm 32 theo token là cả head. Ở bảng này **mọi** token đều bị quantize, kể cả nhóm chưa đủ 32; bước của nhóm đó thấy cả token đến sau, điều một cache thật không làm được. Bảng chỉ để so các cách chia.

| 2 bit, nhóm 32 | loss tăng |
|---|---|
| Chỉ $K$, theo token | +0,348 (+0,278…+0,403) |
| Chỉ $K$, theo kênh | +0,132 (+0,123…+0,147) |
| Chỉ $V$, theo token | +0,116 (+0,116…+0,117) |
| Chỉ $V$, theo kênh | +0,086 (+0,078…+0,091) |
| $K$ theo token, $V$ theo token | +0,534 (+0,459…+0,598) |
| $K$ theo kênh, $V$ theo token | +0,287 (+0,277…+0,303) |
| $K$ theo kênh, $V$ theo kênh | +0,246 (+0,227…+0,268) |
| $K$ theo kênh, $V$ theo token, **4 bit** | +0,008 (+0,007…+0,008) |
| $K$ theo kênh, $V$ theo token, **8 bit** | +0,000 (+0,000…+0,000) |

Key thì khớp với KIVI: chia theo kênh làm loss tăng ít hơn 2,6 lần về trung bình (2,3–3,2 lần tùy seed). Có thể thấy lý do trong dữ liệu. Lấy khoảng giá trị (max trừ min) của từng kênh trong một nhóm 32 token, rồi tính độ lệch chuẩn của log khoảng đó giữa các kênh: 0,41 với $K$, 0,22 với $V$. Các kênh của $K$ khác nhau nhiều hơn, nên cho mỗi kênh một bước riêng có lợi hơn.

Value thì **ngược lại**: theo kênh tốt hơn theo token, cũng ở cả ba seed. Mô hình nhỏ sai hay lời giải thích thiếu một điều kiện? Phần sau kiểm tra.

## Khi nào value theo kênh hỏng

Lấy lại công thức $\sum_j A_j^2\sigma_j^2$. Theo token, $\sigma_j$ tỉ lệ với độ lớn của chính $v_j$. Theo kênh, $\sigma_j$ do token **lớn nhất nhóm** quyết định, giống nhau cho cả nhóm. Vậy theo kênh chỉ tệ khi (a) độ lớn của value chênh nhiều giữa các token, và nhất là khi (b) token được chú ý lại là token **nhỏ**: nó nhận sai số của token lớn, nhân với trọng số lớn.

Thử trên dữ liệu tổng hợp: 8 head, 256 token, 32 kênh; độ lớn của mỗi token là $e^{s_v g}$, với $g$ lấy từ phân phối chuẩn. Attention hoặc chia đều cho mọi token (không liên quan tới độ lớn), hoặc nghịch với độ lớn ($A_j \propto 1/\text{độ lớn}$). Trung bình 20 lần, 2 bit, nhóm 32:

| Độ trải $s_v$ | Sai số của $V$, theo token / kênh | Sai số đầu ra, theo token | Theo kênh, attention không liên quan | Theo kênh, attention vào token nhỏ |
|---|---|---|---|---|
| 0 | 0,39 / 0,39 | 0,39 | 0,39 | 0,39 |
| 0,2 | 0,39 / 0,41 | 0,40 | 0,43 | 0,46 |
| 0,5 | 0,39 / 0,47 | 0,40 | 0,59 | 1,09 |
| 1,0 | 0,39 / 0,57 | 0,40 | 1,56 | 10,8 |

(Sai số tương đối; ở cột cuối trên 1 nghĩa là sai số lớn hơn cả đầu ra.) Hai điều đọc được. Sai số tái tạo của $V$ hầu như không báo trước gì: 0,57 so với 0,39 trong khi đầu ra hỏng hẳn, đúng kiểu nghịch lý trong bảng của KIVI. Và chỉ riêng việc attention tập trung vào ít token thì không gây hại: làm nó nhọn hơn với độ lớn như nhau, hai cách vẫn bằng nhau. Cần **độ lớn khác nhau giữa các token**.

Mô hình nhỏ có gì? Trong một nhóm 32 token, $\log$ độ lớn value có độ trải 0,19. Dữ liệu Gauss, không có token nào lớn riêng, cũng đã cho 0,13, nên mô hình nằm giữa hai dòng đầu của bảng: điều kiện (a) gần như vắng mặt. Phần lợi của lưới theo kênh đến từ những chênh lệch cố định giữa các **kênh**. Sai số tái tạo của $V$ là 0,40 theo token và 0,38 theo kênh; đưa mọi kênh về cùng trung bình và độ trải thì hai cách bằng nhau (0,39). Kết quả ngược với KIVI vì vậy nhất quán với cùng một cơ chế, ở điều kiện khác.

Ở mô hình lớn, KVQuant (Hooper và cộng sự, 2024) thấy value có cả kênh ngoại lai lẫn **token** ngoại lai, và đo trên LLaMA-7B ở 3 bit được perplexity 7,05 với key theo kênh và value theo token, 10,87 khi cả hai theo token, và 223 khi cả hai theo kênh (FP16: 5,68).

Khi phục vụ mô hình lớn, hãy theo số đo của hai bài báo đó: **key theo kênh, value theo token**. Điều này quan trọng ở 2–3 bit. Ở 4 bit, KIVI đo được 66,48 điểm CoQA khi cả hai đều chia theo token, ngang FP16, và cách đó không phải chờ đủ nhóm nào. Số đo của mô hình nhỏ chỉ dạy cách kiểm tra điều kiện, không phải lý do để làm khác.

:::question which-axis

## RoPE làm nhòe kênh

Key trong cache thường đã xoay bằng RoPE (mục 8.1, bài 2). Phép xoay trộn hai kênh theo một góc phụ thuộc vị trí, và điều đó phá đúng thứ mà lưới theo kênh cần: một kênh giữ giá trị ổn định qua các token.

**Tính tay.** Một cặp kênh có giá trị gần như không đổi: kênh thứ nhất quanh 4, dao động ±0,5, kênh thứ hai quanh 0, dao động ±0,5. Trước RoPE, khoảng giá trị của kênh thứ nhất trong nhóm là 1, bước 2 bit là $1/3 \approx 0{,}33$. Sau RoPE với góc đủ nhanh, kênh đó là $4\cos(t\theta)$ cộng nhiễu, chạy từ khoảng −4 tới 4: khoảng giá trị khoảng 8–9, bước gần 3, lớn hơn cả nhiễu. Các cặp quay chậm thì hầu như không đổi trong 32 token, nên thiệt hại tập trung ở các cặp quay nhanh.

Quantize key **trước** khi xoay rồi xoay lúc đọc sẽ tránh được: trên mô hình nhỏ, loss tăng 0,083 thay vì 0,132. KVQuant đo cùng điều đó trên LLaMA-7B ở 3 bit: perplexity thấp hơn 0,82. Cái giá là ở mỗi bước decode phải xoay lại **toàn bộ** key đã đổi ngược, thay vì chỉ key mới, nên kernel attention phải được viết lại cho việc đó.

## Nhóm đóng và cửa sổ nguyên vẹn

Lưới theo kênh cần $G$ token mới tính được bước, mà token đến từng cái một. Cách giải quyết của KIVI là chia cache làm hai phần:

- **Nhóm đóng**: các token cũ, theo từng nhóm $G$, đã quantize và **không bao giờ sửa lại**.
- **Cửa sổ nguyên vẹn**: các token mới nhất, giữ BF16. Khi phần này đủ $n_r + G$ token, $G$ token cũ nhất của nó được đóng thành một nhóm.

Vậy số token đã đóng trong chuỗi $n$ token là $\lfloor \max(n - n_r, 0)/G \rfloor \cdot G$, và khi $n \ge n_r$, cửa sổ có từ $n_r$ tới $n_r + G - 1$ token. Kết quả chỉ phụ thuộc $n$, không phụ thuộc các token được thêm lẻ từng cái hay cả prompt một lúc.

Cửa sổ còn có lợi cho chất lượng, vì attention thường chú ý nhiều vào token gần. Trên mô hình nhỏ, 2 bit, $K$ theo kênh và $V$ theo token, lần này đúng thứ tự thời gian:

| Cửa sổ nguyên vẹn $n_r$ | loss tăng |
|---|---|
| 0 | +0,0381 (+0,0357…+0,0420) |
| 32 | +0,0038 (+0,0028…+0,0049) |
| 128 | +0,0010 (+0,0007…+0,0015) |

Dòng $n_r = 0$ là cùng một cách chia với dòng 0,287 ở bảng trước mà chỉ bằng khoảng một phần bảy. Khác biệt nằm ở nhóm chưa đủ 32 token: bảng trước quantize luôn cả nhóm đó, còn ở đây nó được để nguyên, nên mỗi query vẫn thấy chính xác từ 0 tới 31 token gần nhất. Thêm 32 token nguyên vẹn thì loss tăng bớt mười lần nữa.

**Đừng suy rộng bảng này**: ngữ cảnh ở đây chỉ có 256 byte, cửa sổ 128 đã phủ nửa ngữ cảnh, và attention của mô hình này dồn vào khoảng 4–5 token. Nó không kiểm tra được việc nhớ một chi tiết cách đó 6 000 token. KIVI dùng $n_r = 128$, và trên GSM8K họ thấy độ chính xác không đi theo $n_r$ một cách đều đặn (19,86–20,77 % với $n_r$ từ 32 tới 128), nhưng giảm rõ khi nhóm lớn: 20,77 % ở $G = 32$, 17,29 % ở $G = 128$.

:::question closed-groups

**Vì sao không bao giờ sửa nhóm đã đóng.** Cách ngây thơ là giữ một bước cho cả kênh, và khi có token mới thì đổi ngược toàn bộ, nối thêm, tính lại bước, quantize lại. Mỗi lần khoảng giá trị rộng ra, mọi token cũ bị làm tròn **thêm một lần nữa** trên một lưới khác. Thử với 2 048 token ngẫu nhiên, 4 bit, thêm 32 token mỗi lần, đo sai số tương đối của 32 token đầu tiên:

| Cách làm | Sau 1 lần thêm | 4 lần | 16 lần | 64 lần |
|---|---|---|---|---|
| Nhóm đóng | 0,077 | 0,077 | 0,077 | 0,077 |
| Một bước chung, quantize lại mỗi lần | 0,077 | 0,148 | 0,228 | 0,302 |

Quantize cả 2 048 token một lần bằng một bước chung chỉ sai 0,139; hơn nửa sai số ở dòng dưới là do làm tròn chồng lên nhau. Ngược lại, quantize lại với **đúng ranh giới nhóm cũ** thì không đổi gì: giá trị nhỏ nhất và lớn nhất của nhóm nằm sẵn trên lưới nên lưới mới trùng lưới cũ.

`QuantizedCache` của `transformers` 5.27.1 minh họa cả hai điểm. Mỗi lần cửa sổ đầy, nó đổi ngược và quantize lại **cả cache**. Với backend `quanto` và cài đặt mặc định, sai số không chồng lên vì ranh giới nhóm cố định, nhưng công việc mỗi lần tăng theo độ dài. Docstring của nó ghi là chia theo kênh cho cả $K$ lẫn $V$; đọc mã của `optimum-quanto` 0.2.7 và thử với một token lớn thì mỗi nhóm lại là 64 kênh liền nhau của **một token** (head 128 kênh). Với những chi tiết như vậy, hãy thử chứ đừng tin tên gọi.

:::question streaming-steps

## Đếm byte

Mỗi nhóm $G$ số có một $\Delta$ và một điểm gốc FP16, nên mỗi số tốn

$$b + \frac{32}{G} \text{ bit}: \quad 2 + 1 = 3 \text{ bit ở } b = 2,\ G = 32; \qquad 4 + 1 = 5 \text{ bit ở } b = 4.$$

"Cache 2 bit" vì vậy bằng $3/16$ chứ không phải $1/8$ của BF16. Cộng thêm cửa sổ. Llama 3 8B, 8 192 token, $n_r = 128$: 8 064 token đóng, mỗi token 65 536 số, là 189 MiB; 128 token nguyên vẹn là 16 MiB. Tổng 205 MiB thay vì 1 GiB, nhỏ hơn 5,0 lần, không phải 8. Với chuỗi ngắn, cửa sổ chiếm phần lớn: ở 256 token, cache chỉ nhỏ đi 1,7 lần.

:::question kv-effective-bits

Bảng dưới lấy cận dưới của mục 14, bài 3 với số đếm chính xác: Llama 3 8B, H100, batch 32, mỗi chuỗi 8 192 token. Cột cuối là số chuỗi vừa 60 GiB, gần bằng phần VRAM còn lại bên cạnh trọng số BF16 (mục 14, bài 3).

| Cache | Mỗi chuỗi | Đọc cache | Cả bước, trọng số BF16 | Cả bước, trọng số INT4 | Số chuỗi |
|---|---|---|---|---|---|
| BF16 | 1 024 MiB | 10,26 ms | 14,74 ms | 11,64 ms | 60 |
| FP8 | 512 MiB | 5,13 ms | 9,61 ms | 6,52 ms | 120 |
| 4 bit, $G = 32$ | 331 MiB | 3,32 ms | 7,80 ms | 4,70 ms | 185 |
| 2 bit, $G = 32$ | 205 MiB | 2,05 ms | 6,53 ms | 3,44 ms | 299 |

Ở batch lớn, cache FP8 lợi hơn trọng số INT4 (9,61 so với 11,64 ms); ở batch 1 thì ngược lại (bài 1). Hai việc **bù cho nhau**: làm cả hai được 6,52 ms. Các hằng số giả định của mục 17.1, không đo trên H100, giữ nguyên thứ tự này: 20,4 ms khi không quantize gì, 16,6 với trọng số INT4, 14,0 với cache FP8, 10,1 với cả hai, và thứ tự không đổi khi $\eta_W$ (tỉ lệ băng thông thật sự đạt được) chạy từ 0,6 tới 0,9.

Bảng bỏ qua một thứ: **việc đổi ngược**. Nó phải làm cho toàn bộ cache ở mỗi bước, và như bảng đo của bài 1, nếu đổi thành một ma trận trung gian ghi ra bộ nhớ thì mất hết phần lợi. KIVI viết kernel riêng gộp phép đổi ngược vào phép nhân.

:::question what-to-quantize

## Trong một engine thật

**FP8 là bước đầu tiên.** vLLM 0.35.0 nhận `kv_cache_dtype="fp8"`. FP8 không có nhóm $G$ token nào phải chờ, mỗi token ghi xong là đóng; thang là một số cho cả tensor, hay một số cho mỗi head nếu có hiệu chỉnh. Tài liệu nói không hiệu chỉnh thì thang bằng 1,0, và khuyên hiệu chỉnh bằng `llm-compressor`. Mã nguồn bản này còn có `int4_per_token_head`, 4 bit với một bước cho mỗi token ở mỗi head, nhưng trang tài liệu đó chưa nhắc tới. Vì sao FP8 chịu được cách chia thô như vậy đã có ở mục 2.6, bài 1: sai số của nó tỉ lệ với từng giá trị.

**Khối và chia sẻ tiền tố.** Engine lưu cache theo khối $s$ token, và chia sẻ các khối có tiền tố (prefix) giống nhau (mục 18.1, bài 1 và 2). Một khối chia sẻ được chỉ khi đọc được nó mà không cần khối bên cạnh, nên **$s$ phải là bội của $G$ bên key** (value gom theo kênh của một token nên không vướng). Mặc định $s = 64$ của vLLM chứa đúng hai nhóm 32. Với $s = 16$, một nhóm 32 vắt qua hai khối. Lúc đó hoặc chia sẻ theo từng cặp khối, hoặc hạ $G$ của key xuống 16 và trả $2 + 32/16 = 4$ bit thay vì 3 cho phần key.

Phép quantize cũng phải **tất định**: cùng token phải cho cùng mã, dù prompt được xử lý một lần hay theo từng khúc. Nhóm đóng có tính chất đó.

**Cắt bớt token.** Khi vài token cuối bị bỏ (speculative decoding, mục 20.1), cửa sổ giúp được: chừng nào số token bị bỏ không quá $n_r$, không nhóm đóng nào phải mở ra.

**Đo cái gì trước khi bật.** Loss trung bình trên văn bản ngắn gần như không thấy được cache hỏng, vì phần lớn token chỉ cần ngữ cảnh gần, đúng phần nằm trong cửa sổ. Cần thêm bài kiểm tra có câu trả lời nằm xa: tìm lại một chi tiết trong ngữ cảnh dài, hỏi đáp trên tài liệu, suy luận nhiều bước. Và như bài 2, đó là một cấu hình phục vụ mới, phải qua cổng phát hành của mục 12.1, bài 2.

:::question small-model-limits

## Bài tập

Phần cần viết trong `kvquant.py`, bằng NumPy:

- `quantize_groups`, `dequantize`: nhóm dọc theo token hay theo kênh, điểm gốc là giá trị nhỏ nhất.
- `attention`, `output_errors`: tách sai số do key và do value.
- `closed_tokens`, `sequence_bytes`, `max_sequences`: đếm token đã đóng, byte và số chuỗi.
- `QuantizedKVCache.append`, `materialize`: cache ghi dần với nhóm đóng và cửa sổ nguyên vẹn.

Test kiểm tra rằng một kênh lớn chỉ làm hỏng cách chia theo token, một token lớn chỉ làm hỏng cách chia theo kênh, và dịch cả nhóm đi một hằng số không đổi sai số. Cache phải cho cùng kết quả dù token được thêm lẻ hay thêm một lần, mã của nhóm đóng không bao giờ đổi, và một lần thêm bị từ chối không để lại dấu vết. Số byte được so với phép đếm tay, trong đó có 205 MiB ở trên.

:::exercise kv-cache-quant

## Tóm tắt

- Sai số của key đi qua softmax nên bị khuếch đại theo hàm mũ; sai số của value được lấy trung bình theo trọng số attention.
- Trên mô hình lớn, chia key theo kênh và value theo token. Value theo kênh hỏng khi độ lớn chênh nhiều giữa các token; mô hình nhỏ của bài không có điều đó nên cho kết quả ngược.
- Nhóm đóng không bao giờ sửa lại, token mới giữ nguyên vẹn trong cửa sổ; quantize lại với ranh giới khác làm sai số chồng lên.
- 2 bit với $G = 32$ thật ra là 3 bit cộng cửa sổ: 205 MiB thay vì 1 GiB. Ở batch lớn và ngữ cảnh dài, quantize cache lợi hơn quantize trọng số.
- Văn bản ngắn không đo được cache hỏng; phải thử với chi tiết nằm xa trong ngữ cảnh.
