# Tái lập kết quả: bao nhiêu lần chạy thì được kết luận

Bài 1 kết thúc bằng một bảng đặc tả cho kết quả GLU của Shazeer (arXiv 2002.05202v1): cùng số tham số, lớp FFN có cổng với Swish (SwiGLU) cho loss held-out thấp hơn lớp FFN ReLU. Bài này kiểm tra phát biểu đó ở quy mô của khóa học và trả lời ba câu hỏi: kết quả gốc mạnh tới đâu, cần bao nhiêu lần chạy trước khi được kết luận, và kết luận viết thế nào.

Ký hiệu của bài: $\Delta$ là mức cải thiện, tức loss của baseline trừ loss của phương pháp, nên dương là tốt; $\delta$ là **biên** (margin), mức cải thiện nhỏ nhất còn ủng hộ phát biểu (như ngưỡng ở mục 3.3, bài 3; ở mục 12.1, bài 2, $\delta$ là mức **kém** còn chịu được); $s$ là độ lệch chuẩn giữa các lần chạy; $n$ là số seed mỗi nhánh.

## Ba mức, gọi theo thứ được giữ nguyên

Các cộng đồng khác nhau dùng hai từ reproduce và replicate theo nghĩa ngược nhau. Bài này gọi chung cả ba mức là **tái lập**, và phân biệt chúng bằng thứ được giữ nguyên cùng điều mà một lần thất bại cho biết:

| Mức | Giữ nguyên | Thay đổi | Thất bại cho biết |
|---|---|---|---|
| Chạy lại | code, cấu hình, dữ liệu, môi trường, seed (mục 12.1, bài 1) và máy | không gì cả | pipeline hỏng hay không tất định |
| Dựng lại | quy trình như bài báo mô tả | code của ta, seed mới | kết quả phụ thuộc vào chi tiết chưa được viết ra, hay vào một seed may mắn |
| Mở rộng | phát biểu | mô hình, dữ liệu, quy mô | phát biểu không mang sang điều kiện mới |

Mỗi mức chỉ bác được điều mà nó thay đổi. Thí nghiệm của bài này ở mức thứ ba: một GPT theo byte với 136 nghìn tham số không phải T5 base, nên một kết quả trái ngược sẽ chỉ nói rằng phát biểu không mang xuống quy mô này.

:::question levels

## Bằng chứng của bản gốc

Ở 65 536 bước, ta đọc Bảng 1 là trung bình và độ lệch chuẩn của bốn lần chạy (giả định đã ghi ở bài 1). Từ ba con số đó của hai nhánh tính được khoảng tin cậy ứng với Welch t-test, kiểm định mà mục 3.3, bài 2 chọn cho hai nhóm độc lập, không cần dữ liệu thô. Với $v = s^2/n$ là phương sai của trung bình mỗi nhánh, sai số chuẩn của hiệu và số bậc tự do $\nu$ là

$$\text{SE} = \sqrt{v_1 + v_2}, \qquad \nu = \frac{(v_1 + v_2)^2}{v_1^2/(n_1 - 1) + v_2^2/(n_2 - 1)},$$

và khoảng 95 % là $\Delta \pm t_{\nu,\,0{,}975}\,\text{SE}$, với $t_{\nu,\,0{,}975}$ là phân vị 97,5 % của phân phối t (mục 3.3, bài 1). FFN ReLU (chỉ số 1) là $1{,}997$ ($s = 0{,}005$), SwiGLU (chỉ số 2) là $1{,}944$ ($s = 0{,}010$): $v_1 = 6{,}25 \times 10^{-6}$, $v_2 = 2{,}5 \times 10^{-5}$, SE $= 0{,}0056$, $\nu = 4{,}4$, và khoảng là $0{,}053$ [$0{,}038$; $0{,}068$]. Bậc tự do nhỏ vì nhánh SwiGLU ồn gấp đôi và chỉ có bốn lần chạy; dùng $\nu = 6$ của t-test cổ điển sẽ cho khoảng hẹp hơn mức dữ liệu cho phép. Nếu số trong ngoặc là sai số chuẩn, độ lệch chuẩn gấp đôi và khoảng là [$0{,}023$; $0{,}083$], vẫn không chứa 0.

Cùng phép tính cho hai so sánh mà bài 1 đã cô lập: ReGLU với SwiGLU (cùng có cổng, chỉ đổi hàm kích hoạt) cho $0{,}009$ [$-0{,}006$; $0{,}024$]; FFN ReLU với FFN Swish (cùng không cổng) cho $0{,}003$ [$-0{,}005$; $0{,}011$]. Dữ liệu của chính bài báo ủng hộ "SwiGLU tốt hơn FFN ReLU", nhưng chưa đủ để ủng hộ "Swish tốt hơn ReLU" (bài báo cũng không nói vậy): cả hai khoảng đều chứa 0. Với GELU thì khác: đổi ReLU sang GELU cho $0{,}014$ [$0{,}005$; $0{,}023$] khi không có cổng và $0{,}011$ [$0{,}005$; $0{,}017$] khi có.

## Kế hoạch, viết trước các lần chạy để kết luận

Thiết lập theo các dòng "quyết" của bài 1: GPT theo byte, 2 lớp, $d_\text{model} = 64$, 4 head, ngữ cảnh 64, batch 16, 1 000 bước AdamW với warmup 100 bước rồi cosine. FFN ReLU có lớp ẩn 256, SwiGLU có 171, tức 135 808 và 135 936 tham số. Dữ liệu là các tệp lý thuyết của chính khóa học ở một commit cố định, chia theo hash của tên tệp: 117 tệp huấn luyện (2,2 triệu byte), 11 tệp validation, 16 tệp test. Loss là nat mỗi byte (mục 8.7 dùng bit; 1 nat là 1,44 bit) trên 1 024 cửa sổ cố định.

Biên lấy từ mức cải thiện mà bài báo công bố, không từ mức cải thiện ta đo được. Mức tương đối ở đó là $0{,}053/1{,}997 = 2{,}65$ %. Nhân nó với loss của FFN ReLU ở quy mô này (khoảng 1,66, từ các lần chạy chỉnh ở phần sau) để đổi sang đơn vị của ta: mức mong đợi là $\Delta = 0{,}044$. Biên được chọn là một nửa: $\delta = 0{,}022$.

Một hiệu dưới một nửa mức đã công bố nghĩa là phát biểu không mang xuống quy mô này theo cách dùng được; chọn một nửa là một phán đoán. Biên và kế hoạch được ghi vào một tệp **sau** các lần chạy chỉnh ở phần sau, vì cần loss 1,66 và độ lệch chuẩn của chúng, và trước mọi lần chạy với seed từ 300 trở lên. Lúc đó ta đã thấy hiệu 0,076 trên ba seed chỉnh, nên biên có thể đã bị chọn theo nó; phần phán quyết vì thế phải cho thấy kết luận không đổi khi biên đổi.

Cùng tệp đó ghi: kết luận dựa trên loss test của các seed từ 300, ghép theo seed, khoảng t 95 % (kết quả trên seed chỉnh thì lạc quan, mục 12.1, bài 1); và hai phân tích phụ, mỗi phân tích 15 seed: cùng phép so với learning rate chung 0,001, và hai nhánh ReGLU, FFN Swish để tách cổng khỏi hàm kích hoạt.

## Chỉnh learning rate cho từng nhánh

Bài báo mô tả một lịch learning rate cho mọi biến thể và không nói có chỉnh riêng. Ở quy mô mới, một learning rate chung có thể tốt cho nhánh này và tệ cho nhánh kia; khi đó phép so đo learning rate chứ không đo kiến trúc. Ta chỉnh mỗi nhánh với cùng ngân sách: năm giá trị, ba seed (100–102), chọn theo loss validation trung bình.

| Learning rate | 0,001 | 0,002 | 0,004 | 0,008 | 0,016 |
|---|---|---|---|---|---|
| FFN ReLU | 1,918 | 1,747 | 1,679 | **1,662** | 1,697 |
| SwiGLU | 1,894 | 1,681 | 1,596 | **1,585** | 1,630 |
| Hiệu | 0,024 | 0,067 | 0,083 | 0,076 | 0,067 |

Cả hai nhánh chọn 0,008. Hàng cuối đáng để ý: hiệu ở learning rate nhỏ nhất bằng một phần ba hiệu ở learning rate tốt nhất. Mức cải thiện không phải một hằng số của kiến trúc; nó phụ thuộc vào việc cả hai nhánh được huấn luyện tốt tới đâu.

Hai nhánh phụ, ReGLU và FFN Swish, được chỉnh trên lưới nhỏ hơn, từ 0,004 tới 0,016. ReGLU tốt nhất ở 0,008, FFN Swish ở 0,016 (lưới được mở rộng tới 0,032 vì giá trị tốt nhất nằm ở mép, và hai giá trị mới đều kém hơn).

## Nhiễu đến từ đâu

Mỗi lần chạy có hai seed: **seed khởi tạo** sinh trọng số ban đầu, **seed thứ tự** rút batch. Để biết mỗi seed đóng góp bao nhiêu, ta chạy một lưới $5 \times 5$ cho mỗi nhánh ở learning rate 0,008: mọi cặp của năm seed khởi tạo $i$ và năm seed thứ tự $j$ (200–204, không dùng ở đâu khác). Mô hình hiệu ứng ngẫu nhiên viết loss của ô $(i, j)$ là

$$y_{ij} = \mu + a_i + b_j + e_{ij},$$

với $a_i$, $b_j$, $e_{ij}$ độc lập, trung bình 0 và phương sai $\sigma_a^2$, $\sigma_b^2$, $\sigma_e^2$. Gọi $\bar y_{i\cdot}$ là trung bình của hàng $i$, $\bar y_{\cdot j}$ của cột $j$, $\bar y$ của cả lưới có $I$ hàng và $J$ cột.

Lấy trung bình một hàng thì các $b_j$ gộp thành cùng một số ở mọi hàng, còn $e_{ij}$ được chia cho $J$ ô. Vì vậy các trung bình hàng khác nhau với phương sai $\sigma_a^2 + \sigma_e^2/J$, và $\text{MS}_a = J \cdot \text{var}(\bar y_{i\cdot})$ có kỳ vọng $\sigma_e^2 + J\sigma_a^2$. Tương tự, $\text{MS}_b = I \cdot \text{var}(\bar y_{\cdot j})$ có kỳ vọng $\sigma_e^2 + I\sigma_b^2$. Phần dư $y_{ij} - \bar y_{i\cdot} - \bar y_{\cdot j} + \bar y$ không còn $a_i$ hay $b_j$; tổng bình phương của nó chia cho $(I-1)(J-1)$ là $\text{MS}_e$, có kỳ vọng $\sigma_e^2$. Giải ngược lại:

$$\sigma_e^2 = \text{MS}_e, \qquad \sigma_a^2 = \frac{\text{MS}_a - \text{MS}_e}{J}, \qquad \sigma_b^2 = \frac{\text{MS}_b - \text{MS}_e}{I},$$

và một ước lượng âm được thay bằng 0. Kết quả trên loss test, nat mỗi byte; mọi cột trừ cột đầu là độ lệch chuẩn, và cột "25 ô" tính thẳng từ cả lưới:

| | Trung bình | 25 ô | Khởi tạo | Thứ tự | Phần dư |
|---|---|---|---|---|---|
| FFN ReLU | 1,738 | 0,0069 | 0,0046 | 0,0016 | 0,0053 |
| SwiGLU | 1,673 | 0,0082 | 0,0047 | 0,0025 | 0,0066 |
| Hiệu từng ô | 0,066 | 0,0111 | 0,0079 | 0,0022 | 0,0082 |

Một lần chạy với một cặp seed mới có phương sai bằng tổng ba thành phần: độ lệch chuẩn 0,0072 với FFN ReLU. Cột "25 ô" nhỏ hơn một chút vì 25 ô chỉ dùng năm seed mỗi loại.

Trong cả hai lưới, seed khởi tạo đóng góp nhiều hơn seed thứ tự, và phần dư, tức tương tác giữa hai seed, lớn ngang seed khởi tạo. Trên CPU với một luồng, các lần chạy là tất định (chạy lại một cặp seed cho đúng từng bit), nên phần dư không phải nhiễu phần cứng.

Bouthillier và cộng sự (2021, arXiv 2103.03098) thấy trên nhiều tác vụ rằng lấy mẫu dữ liệu là nguồn lớn nhất, còn khởi tạo nói chung ngang thứ tự dữ liệu, và khuyên ngẫu nhiên hóa càng nhiều nguồn càng tốt. Lưới của ta không đổi tập dữ liệu nên không đo nguồn đó; phần khởi tạo và phần thứ tự cũng chỉ có bốn bậc tự do mỗi phần, nên thứ hạng giữa chúng chưa chắc.

Hệ quả của bảng này nằm ở chỗ một seed bị **cố định**. Trong trung bình của nhiều lần chạy, một seed dùng bởi một phần $w$ của các lần chạy có hệ số $w$, nên góp $w^2$ lần phương sai của nó: năm seed khác nhau góp $5 \cdot (1/5)^2 = 1/5$, một seed dùng chung ($w = 1$) góp trọn. Năm lần chạy với năm cặp seed mới: độ lệch chuẩn của trung bình là $\sqrt{(0{,}0046^2 + 0{,}0016^2 + 0{,}0053^2)/5} = 0{,}0032$ với FFN ReLU. Năm lần chạy cùng seed khởi tạo, chỉ đổi seed thứ tự, giữ trọn phần khởi tạo: $\sqrt{0{,}0046^2 + (0{,}0016^2 + 0{,}0053^2)/5} = 0{,}0052$.

Tệ hơn, năm lần chạy đó chỉ để lộ nhiễu của thứ tự và phần dư, nên khoảng tin cậy tính từ chúng hẹp hơn sự thật. Chạy thêm thì khoảng đó cứ hẹp lại, còn sai số thật không bao giờ xuống dưới phần khởi tạo, 0,0046.

Ghép theo seed giúp được khi seed cố định một phần nhiễu mà cả hai nhánh cùng chịu, như câu hỏi chung trong mục 3.3, bài 1. Ở đây thì không: cùng một seed khởi tạo cho trọng số khác nhau ở hai nhánh vì hai lớp FFN khác hình dạng, và thứ tự batch chung giải thích rất ít. Độ lệch chuẩn của hiệu từng ô (0,0111) gần bằng $\sqrt{0{,}0069^2 + 0{,}0082^2} = 0{,}0107$, tức hai nhánh gần như độc lập.

:::question one-seed-fixed

## Bao nhiêu seed

Ba seed chỉnh, ở learning rate đã chọn, cho ba hiệu 0,061; 0,082; 0,085 trên validation, $s = 0{,}0130$. Nhưng một độ lệch chuẩn tính từ ba lần chạy tự nó rất bất định. Với dữ liệu chuẩn, $(n-1)s^2/\sigma^2$ có phân phối chi bình phương $n - 1$ bậc tự do, nên với xác suất 80 % độ lệch chuẩn thật $\sigma$ không vượt

$$s\,\sqrt{\frac{n-1}{\chi^2_{0{,}2;\,n-1}}},$$

với $\chi^2_{0{,}2;\,n-1}$ là phân vị 20 % của phân phối đó. Hệ số này là 2,12 với ba lần chạy, 1,73 với bốn như bài báo, 1,29 với mười. Chặn trên ở đây là $0{,}0276$.

Bây giờ tới số seed. Ta muốn đầu dưới của khoảng 95 % nằm trên $\delta$ với xác suất 80 % (power) khi hiệu thật là $\Delta$. Đầu dưới là hiệu đo được trừ $t_{n-1,\,0{,}975}\,s/\sqrt n$. Hiệu đo được lại dao động quanh $\Delta$ với sai số chuẩn $s/\sqrt n$, nên trong khoảng 80 % số lần nó không thấp hơn $\Delta - t_{n-1,\,0{,}8}\,s/\sqrt n$. Ngay ở mép đó đầu dưới vẫn phải đạt $\delta$, nên $n$ là số nhỏ nhất thỏa

$$\left(t_{n-1,\,0{,}975} + t_{n-1,\,0{,}8}\right)\frac{s}{\sqrt n} \le \Delta - \delta.$$

Mục 3.3, bài 2 viết công thức cỡ mẫu với phân vị chuẩn; với vài seed, phân vị t lớn hơn rõ rệt và phải dùng nó. Chỉ phần $\Delta - \delta$ đếm, không phải $\Delta$: hiệu mong đợi càng gần biên thì càng tốn seed. Với $\Delta - \delta = 0{,}022$, tin $s = 0{,}0130$ cho 5 seed; dùng chặn trên 0,0276 cho 15. Kế hoạch chọn 15, và các seed 300–314 chưa từng được dùng.

Kế hoạch có một chỗ yếu: độ lệch chuẩn lấy từ loss validation, còn phán quyết dùng loss test. Trên test, chính ba lần chạy đó cho $s = 0{,}0163$, chặn trên 0,0345, và công thức đòi 22 seed. Hãy lấy độ lệch chuẩn của đúng số đo dùng để kết luận, nhưng chỉ nó: chọn theo hiệu trên test thì test thành validation (mục 4.2, bài 1).

Chi phí tính bằng FLOP thay vì giờ, vì giờ phụ thuộc vào máy. Theo mục 9.1, bài 2, một lần huấn luyện tốn $C = 6ND$, với $N$ là số tham số và $D$ là số token đã huấn luyện: $N = 135\,808$, $D = 1\,000 \times 16 \times 64 = 1\,024\,000$, $C = 8{,}3 \times 10^{11}$ FLOP. Cả thí nghiệm dùng 194 lần chạy: 54 để chỉnh, 50 cho lưới nhiễu, 30 cho phần kết luận và 60 cho hai phân tích phụ. Phần chỉnh, đo nhiễu và phân tích phụ tốn hơn năm lần phần kết luận, nên phải tính chi phí trước.

:::question pilot-runs

## Phán quyết

So khoảng tin cậy của $\Delta$, cả khoảng chứ không phải điểm giữa, với 0 và với $\delta$. Có bốn khả năng, xét theo thứ tự:

| Phán quyết | Điều kiện | Nghĩa |
|---|---|---|
| Được ủng hộ | đầu dưới $\ge \delta$ | hiệu ít nhất bằng mức đáng kể |
| Bị bác | đầu trên $\le 0$ | phương pháp không tốt hơn |
| Quá nhỏ | còn lại, và đầu trên $< \delta$ | có thể có hiệu, nhưng nhỏ hơn mức đáng kể |
| Chưa kết luận | mọi trường hợp khác | khoảng chứa $\delta$ |

Kết quả trên 15 seed mới, loss test: FFN ReLU 1,7389, SwiGLU 1,6729 (2,41 bit), hiệu ghép theo seed $0{,}066$ [$0{,}059$; $0{,}073$]. Đầu dưới vượt xa $\delta = 0{,}022$: **được ủng hộ**. Phán quyết không phụ thuộc vào chữ "một nửa": nó giữ nguyên với mọi biên tới 0,059, kể cả khi lấy trọn mức mong đợi 0,044. Mức tương đối là 3,8 %, lớn hơn 2,65 % của bài báo. Độ lệch chuẩn của các hiệu là 0,0124, dưới chặn trên đã dùng để lên kế hoạch. Khoảng Welch không ghép là [$0{,}060$; $0{,}072$], gần như trùng, như lưới nhiễu đã báo. Trên validation, hiệu là $0{,}077$ [$0{,}069$; $0{,}085$].

Phân tích phụ thứ nhất cho thấy kết luận phụ thuộc vào bước chỉnh. Cùng 15 seed, nhưng cả hai nhánh dùng chung learning rate 0,001, giá trị nhỏ nhất của lưới: hiệu là $0{,}029$ [$0{,}017$; $0{,}041$], một khoảng chứa $\delta$, tức **chưa kết luận**. Người đọc dễ hiểu câu đó thành "phát biểu không đúng ở quy mô nhỏ", nhưng khoảng này không bác điều gì, và trên cùng các seed, thứ làm hiệu nhỏ đi là learning rate.

Phân tích phụ thứ hai là hai nhánh ReGLU và FFN Swish, cũng trên seed 300–314. Kế hoạch có chúng, nhưng chúng chỉ được chạy **sau** khi đã biết kết quả chính. Hiệu là loss trước trừ loss sau khi đổi, trên test, ghép theo seed:

| Thay đổi | Hiệu | Khoảng 95 % |
|---|---|---|
| FFN ReLU → ReGLU (thêm cổng) | $0{,}053$ | [$0{,}048$; $0{,}058$] |
| FFN Swish → SwiGLU (thêm cổng) | $0{,}110$ | [$0{,}100$; $0{,}119$] |
| FFN ReLU → FFN Swish (đổi hàm, không cổng) | $-0{,}044$ | [$-0{,}051$; $-0{,}037$] |
| ReGLU → SwiGLU (đổi hàm, có cổng) | $0{,}013$ | [$0{,}008$; $0{,}019$] |

Swish kém hơn ReLU khi không có cổng và tốt hơn khi có. Tương tác, $0{,}053 - 0{,}110 = -0{,}057$ [$-0{,}067$; $-0{,}047$], gần bằng cả hiệu chính 0,066, nên không chia được 0,066 thành phần của cổng và phần của hàm kích hoạt: cổng chiếm 80 % hay 166 %, tùy thêm cổng trước hay đổi hàm trước. Điều nói được: ở quy mô này, cổng có ích với cả hai hàm, còn Swish chỉ có ích khi có cổng; trong Bảng 1 của bài báo, tương tác là $-0{,}006$ ở 65 536 bước và $-0{,}015$ ở 524 288 bước (một lần chạy mỗi ô).

Hai quy tắc đi kèm phán quyết. Thêm seed sau khi đã nhìn kết quả là nhìn trộm (mục 3.3, bài 2). Và một lần chạy hỏng (loss NaN hay vô hạn) không được bỏ âm thầm: nếu SwiGLU phân kỳ ở một phần ba số seed, trung bình của các seed còn sống trông tốt hơn một nhánh ổn định (mục 12.1, bài 1). Có lần chạy hỏng thì phán quyết là "chưa kết luận" cho tới khi giải thích được, và các seed hỏng được liệt kê; thí nghiệm này không có lần nào.

:::question verdict

## Báo cáo

Một báo cáo tái lập theo đúng thứ tự mà các quyết định đã được đưa ra: phát biểu và biên; bảng cho, thiếu, quyết; kế hoạch (số seed, các seed, số đo, phép phân tích) cùng ngày viết; mọi lần chạy, kể cả lần hỏng; khoảng và phán quyết; mọi chỗ làm khác kế hoạch; cuối cùng là các phân tích phụ, gọi rõ là phụ. Thứ tự này cho người đọc thấy quyết định nào được đưa ra sau khi thấy kết quả. Ở đây có ba chỗ khác: biên ghi sau các lần chạy chỉnh, lưới của FFN Swish được mở rộng, và hai nhánh ReGLU, FFN Swish chạy sau kết quả chính.

Câu kết luận của thí nghiệm này: "Ở 136 nghìn tham số trên văn bản tiếng Việt theo byte, với learning rate chỉnh riêng cho mỗi nhánh, SwiGLU giảm loss test 0,066 nat mỗi byte (khoảng 95 % từ 0,059 tới 0,073, 15 seed), vượt biên 0,022 (phán quyết giữ nguyên với mọi biên tới 0,059); với một learning rate chung chưa chỉnh, kết quả chưa kết luận."

:::question report-order

## Chọn một câu hỏi nghiên cứu

Mục 29 của lộ trình là các hướng nghiên cứu tùy chọn. Một câu hỏi đáng chạy khi trả lời được năm điều trước khi bắt đầu: kết quả sẽ đổi quyết định nào; hiệu nhỏ nhất $\delta$ đáng quan tâm; chặn trên của độ lệch chuẩn từ vài lần chạy thử; số seed $n$; và chi phí $2n$ lần chạy nhân số GPU-giờ của một lần, $C/(F \cdot \text{MFU} \cdot 3\,600)$ như mục 9.1, bài 2, với $F$ là đỉnh FLOP mỗi giây của GPU và MFU là phần đỉnh đó thực sự dùng được.

Kèm theo là một **luật bỏ**: dừng sau lần chạy thử nếu, kể cả với hiệu mong đợi lạc quan nhất, số seed cần vượt ngân sách.

| Hướng | Bắt đầu từ | Thí nghiệm đầu tiên | Đại lượng so |
|---|---|---|---|
| Kiến trúc | mục 8.2, 8.7 | một thay đổi trong block ở cùng số tham số, chỉnh LR cho mỗi nhánh | loss mỗi byte |
| Huấn luyện | mục 5.2, 9.1 | một optimizer hay lịch LR ở cùng $C$ | loss ở cùng ngân sách |
| Quantization | mục 21.1 | một cách làm tròn ở cùng số bit thật | perplexity tăng thêm |
| Phục vụ | mục 19.1, 22.1 | một luật của bộ lập lịch trên mô phỏng tất định | độ trễ p99 ở cùng tải |
| Đánh giá | mục 3.3, 4.2 | số câu cần để thấy một hiệu $\delta$ trên một benchmark | khoảng của hiệu ghép |

Ví dụ: một biến thể kiến trúc ở 125 triệu tham số, 2,5 tỉ token mỗi lần chạy, 15 seed mỗi nhánh: $C = 6 \times 1{,}25 \times 10^8 \times 2{,}5 \times 10^9 = 1{,}9 \times 10^{18}$ FLOP. Trên H100 với $F = 989{,}5$ TFLOP/s (BF16) và MFU 40 % (giả định), một lần chạy mất 1,32 GPU-giờ, và 30 lần mất 39,5 GPU-giờ. Giá thuê (mục 27.1, bài 2) nhân thêm vào sau. Nếu lần chạy thử cho chặn trên của độ lệch chuẩn gấp đôi, số seed gần như gấp bốn: luật bỏ phải được viết trước khi biết điều đó.

:::question question-cost

:::question track

## Bài tập

Viết `reproduction.py` bằng NumPy và SciPy: mọi phép tính của bài, từ khoảng Welch tới phán quyết, và đánh giá một kế hoạch đã chạy xong.

Test kiểm tra khoảng của bài báo GLU và so khoảng Welch với SciPy trên dữ liệu thô; ghép theo khóa chứ không theo vị trí; thành phần phương sai so với tính tay và với mô phỏng, kể cả việc chúng không chệch; phương sai của trung bình khi một seed cố định so với mô phỏng; độ phủ của chặn trên; số seed so với công thức và power đạt được khi mô phỏng; bốn phán quyết ở đúng các mép; lần chạy hỏng ở một hay hai nhánh; số seed khác kế hoạch; và không hàm nào sửa đối số.

:::exercise reproduction-verdict

## Tóm tắt

- Gọi mỗi mức tái lập bằng thứ được giữ nguyên; mỗi mức chỉ bác được điều nó thay đổi.
- Dựng khoảng Welch từ trung bình, độ lệch chuẩn và số lần chạy đã in: dữ liệu GLU ủng hộ "SwiGLU tốt hơn FFN ReLU" nhưng chưa đủ để ủng hộ "Swish tốt hơn ReLU".
- Viết biên, số đo và số seed trước các lần chạy để kết luận; biên ghi sau khi đã thấy dữ liệu thì phải cho thấy phán quyết đứng vững tới biên nào (ở đây 0,059). Ghi mọi chỗ làm khác kế hoạch.
- Cố định một seed thì chạy thêm không làm phần nhiễu của nó nhỏ đi. Số seed tính từ chặn trên của độ lệch chuẩn thử, trên đúng số đo của phán quyết.
- Phán quyết so cả khoảng với 0 và với biên. Chi phí của một câu hỏi là $2n$ lần chạy nhân $6ND$.
