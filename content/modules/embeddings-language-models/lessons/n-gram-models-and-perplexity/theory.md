# Mô hình n-gram và perplexity

Mục 2.3, bài 2 đã dựng mô hình bigram bằng MLE, thấy nó gán xác suất 0 cho cặp chưa từng gặp, và sửa bằng làm trơn add-k chọn trên tập validation; bài 3 của mục đó định nghĩa cross-entropy, perplexity và bits per byte.

Bài này đi tiếp từ chỗ đó: tăng ngữ cảnh lên $n - 1$ token thì dữ liệu thưa đi nhanh tới đâu, vì sao add-k hỏng ở bậc cao, nội suy và backoff giải quyết việc đó ra sao, và **Kneser–Ney**, phương pháp làm trơn tốt nhất trong so sánh của Chen và Goodman (1998), suy ra từ đầu. Sau đó là kỷ luật đo perplexity trên dữ liệu giữ lại sao cho con số so sánh được, kích thước của bảng n-gram, và những chỗ n-gram vẫn đang chạy trong một hệ LLM.

Mọi số đo dùng cùng một kho văn bản: một bản chụp cố định của 74 bài lý thuyết trong 22 module đã có lúc viết bài (mục 0.1–5.3 và mục 8.3–8.6), cũng là các bài mà mục 7.1, bài 1 đo nhưng ở đây giữ nguyên code và công thức. Mọi con số của module đo trên bản chụp đó, không phải trên kho hiện tại. Văn bản ở dạng byte UTF-8, trung bình 1,21 byte mỗi ký tự, thấp hơn 1,28 của mục 7.1, bài 1 vì mục đó đo lời văn đã bỏ code, còn kho này giữ cả code và công thức.

Kho được chia theo **file** để không có đoạn văn nào nằm ở hai phía: 698 614 byte huấn luyện, 240 951 byte validation, 242 136 byte kiểm tra.

## Mô hình n-gram và cái giá của ngữ cảnh dài

Theo quy tắc chuỗi, $p(x_1, \dots, x_T) = \prod_t p(x_t \mid x_{<t})$ đúng với mọi phân phối. Mô hình **n-gram** thêm một giả định Markov: token tiếp theo chỉ phụ thuộc $n - 1$ token ngay trước nó,

$$p(x_t \mid x_{<t}) \approx p(x_t \mid x_{t-n+1}, \dots, x_{t-1}),$$

và ước lượng mỗi phân phối có điều kiện bằng cách đếm. Ký hiệu $h$ là ngữ cảnh $n - 1$ token, $c(h\,w)$ là số lần chuỗi $h$ rồi $w$ xuất hiện. MLE cho $p(w \mid h) = c(h\,w) / c(h)$, đúng như bigram của mục 2.3, bài 2 nhưng với $h$ dài hơn.

Ngữ cảnh dài hơn cho dự đoán tốt hơn, nhưng số ngữ cảnh có thể có tăng theo $V^{n-1}$. Với từ vựng là 256 byte, có $256^4 \approx 4{,}3$ tỉ 4-gram có thể có, trong khi tập huấn luyện chỉ có chưa tới 700 000 vị trí. Đếm trên kho của Lab:

| bậc $n$ | n-gram khác nhau trong tập huấn luyện | n-gram của tập kiểm tra chưa từng gặp | ngữ cảnh của tập kiểm tra chưa từng gặp |
|---|---|---|---|
| 1 | 159 | 0 % | 0 % |
| 2 | 4 617 | 0,20 % | 0 % |
| 3 | 26 293 | 2,1 % | 0,20 % |
| 4 | 72 254 | 7,2 % | 2,1 % |
| 5 | 132 645 | 14,6 % | 7,2 % |
| 6 | 197 546 | 23,0 % | 14,6 % |
| 8 | 327 421 | 40,4 % | 31,6 % |

Ở bậc 8, 40 % số vị trí của văn bản mới có 8-gram chưa từng xuất hiện, và gần một phần ba có cả ngữ cảnh 7 byte chưa từng xuất hiện: MLE không có số đếm nào để dựa vào. Đó là **dữ liệu thưa** (data sparsity), và phần khó của mô hình n-gram là gán xác suất cho những trường hợp này.

## Vì sao add-k hỏng ở bậc cao

Add-k cộng $k$ vào mọi ô: $p(w \mid h) = (c(h\,w) + k)/(c(h) + kV)$. Nó có hai khuyết điểm, và cả hai lớn dần theo $n$. Thứ nhất, ngữ cảnh ở bậc cao thường chỉ gặp vài lần, nên $kV$ lấn át $c(h)$: với $c(h) = 10$, $V = 256$, $k = 0{,}1$, mỗi token chưa gặp nhận $0{,}1/35{,}6$ và 250 token chưa gặp cùng nhận 70 % khối xác suất, dù trong 10 lần gặp $h$ chỉ có vài token khác nhau theo sau.

Thứ hai, khối xác suất dành cho token chưa gặp được chia **đều**: sau ngữ cảnh "ng" trong tiếng Việt, add-k coi chữ "x" và byte `0x07` là như nhau, trong khi chỉ cần nhìn bậc thấp hơn (tần suất byte) đã biết chữ cái phổ biến hơn ký tự điều khiển rất nhiều.

Cột add-k của bảng kết quả ở cuối bài đo bits per byte trên tập kiểm tra, với $k$ của mỗi bậc chọn trên tập validation từ lưới $10^{-4}$ tới 1. Add-k tốt nhất ở bậc 4 (2,47 bit) rồi tệ dần: bậc 6 đã kém hơn bậc 3. Thêm ngữ cảnh mà mô hình tệ đi nghĩa là phương pháp ước lượng, không phải dữ liệu, là thứ đang giới hạn nó.

:::question addk-mass

## Nội suy và backoff

Ý tưởng sửa: khi ngữ cảnh dài không đủ tin cậy, dùng thông tin của ngữ cảnh ngắn hơn. Hai cách ghép:

- **Nội suy** (interpolation, Jelinek–Mercer): trộn mọi bậc, $p_n(w \mid h) = \lambda\, p_\text{ML}(w \mid h) + (1 - \lambda)\, p_{n-1}(w \mid h')$, với $h'$ là $h$ bỏ token xa nhất, đệ quy xuống tới phân phối đều. $\lambda$ chọn trên validation (có thể cho mỗi bậc, mỗi nhóm tần suất ngữ cảnh một $\lambda$ riêng).
- **Backoff** (lùi về bậc thấp): nếu $c(h\,w) > 0$ thì dùng ước lượng của bậc cao (đã trừ bớt một lượng chiết khấu, discount, xem phần Kneser–Ney), nếu không thì "lùi" sang $p_{n-1}(w \mid h')$ nhân một hệ số chuẩn hóa. Khác nội suy ở chỗ bậc thấp chỉ được hỏi khi bậc cao không có số đếm.

Cả hai đều phải ra một phân phối có tổng bằng 1 trên $V$ token; một mô hình không chuẩn hóa không có perplexity. Ngoại lệ có chủ đích là **stupid backoff** (Brants và cộng sự, 2007): dùng tần suất tương đối của bậc cao nếu khác 0, nếu không thì lấy điểm của bậc thấp nhân 0,4, không chuẩn hóa. Nó được thiết kế cho dịch máy trên tới 2 nghìn tỉ token, nơi chỉ cần một điểm số để xếp hạng câu dịch; nhóm tác giả báo rằng chất lượng dịch tiến gần Kneser–Ney khi dữ liệu tăng.

Với một $\lambda$ chung cho mọi bậc, nội suy Jelinek–Mercer đã không còn tệ đi khi tăng bậc (cột Jelinek–Mercer của bảng ở cuối bài): 2,28 bit ở bậc 4, 2,02 ở bậc 8 (bậc 7, không có trong bảng, cho 2,01). $\lambda$ tốt nhất giảm từ 0,95 ở bậc 2 xuống 0,5 ở bậc 7: càng lên cao, số đếm càng ít đáng tin.

:::question interpolation-vs-backoff

## Kneser–Ney: discount tuyệt đối và số đếm tiếp nối

Kneser–Ney thay đổi hai chỗ của nội suy.

**Discount tuyệt đối.** Thay vì nhân ước lượng bậc cao với $\lambda$, trừ một hằng số $D \in (0, 1]$ khỏi **mỗi** số đếm dương, và đưa đúng phần đã trừ cho bậc thấp:

$$p(w \mid h) = \frac{\max(c(h\,w) - D,\ 0)}{c(h)} + \frac{D \cdot N_{1+}(h\,\bullet)}{c(h)}\; p_\text{thấp}(w \mid h'),$$

với $N_{1+}(h\,\bullet)$ là số token khác nhau từng theo sau $h$. Tổng phần bị trừ là $D \cdot N_{1+}(h\,\bullet)$, nên tổng xác suất vẫn bằng 1. Một ngữ cảnh gặp 1 000 lần chỉ mất một phần nhỏ khối xác suất; ngữ cảnh gặp 3 lần với 3 token khác nhau mất rất nhiều: lượng tin cậy tự điều chỉnh theo số đếm, không cần $\lambda$ cho từng nhóm tần suất.

Ney, Essen và Kneser (1994) đưa ra ước lượng $D = n_1 / (n_1 + 2 n_2)$, với $n_1$, $n_2$ là số n-gram xuất hiện đúng một và đúng hai lần (chỉ số dưới là số đếm, không liên quan tới bậc $n$). Trên kho của Lab, mô hình bậc 8 nhận $D$ tăng dần từ 0,36 ở bậc 1 tới 0,88 ở bậc 7 (các bậc này dùng số đếm tiếp nối, phần sau): n-gram càng dài càng hay chỉ xuất hiện một lần, nên phải trừ nhiều hơn. Bậc 8 nhận 0,76, nhưng bậc cao nhất dùng số đếm thô nên không cùng thang với các bậc dưới.

**Số đếm tiếp nối** (continuation count). Đây là ý chính của Kneser và Ney (1995). Bậc thấp chỉ quyết định xác suất khi bậc cao thiếu bằng chứng, tức là trong một ngữ cảnh mới hay hiếm. Vậy câu hỏi bậc thấp phải trả lời không phải "$w$ phổ biến đến đâu" mà là "$w$ hay xuất hiện sau **nhiều** ngữ cảnh khác nhau đến đâu".

Trong tập huấn luyện của Lab (tách theo từ), "luyện" xuất hiện 175 lần, nhiều gấp đôi "nhanh" (79 lần); nhưng cả 175 lần đều sau "huấn", còn "nhanh" đứng sau 59 từ khác nhau. Sau một từ chưa từng gặp, "nhanh" là dự đoán hợp lý hơn nhiều. Vì vậy Kneser–Ney thay số đếm ở mọi bậc **trừ bậc cao nhất** bằng

$$N_{1+}(\bullet\, g) = \big|\{x : c(x\, g) > 0\}\big|,$$

số token khác nhau từng đứng ngay trước n-gram $g$. Với unigram, $p_\text{KN}(w) \propto N_{1+}(\bullet\, w)$: "luyện" nhận $1/56\,551$ (56 551 là số cặp từ khác nhau), "nhanh" nhận $59/56\,551$, đảo ngược thứ tự của tần suất thô (0,00153 so với 0,00069).

Ghép lại, **Kneser–Ney nội suy** bậc $n$ là đệ quy: bậc cao nhất dùng $c(h\,w)$, mọi bậc dưới dùng $N_{1+}(\bullet\, h'\,w)$ thay cho số đếm, cùng công thức discount ở trên với $D$ riêng cho từng bậc, và đáy là phân phối đều $1/V$ để mọi token đều có xác suất dương. Nếu ngữ cảnh $h$ chưa từng gặp ở một bậc, bậc đó chuyển nguyên phân phối của bậc dưới lên. Ở đầu văn bản, ngữ cảnh ngắn hơn $n - 1$ token, nên bậc cao nhất dùng được ở đó là một bậc số đếm tiếp nối; KenLM thì đệm đầu câu bằng `<s>` và dùng số đếm thô cho mọi n-gram bắt đầu bằng `<s>` (Heafield và cộng sự, 2013).

**Ví dụ tính tay.** Chuỗi huấn luyện `a b a b c b a c c b a b`, bigram, $D = 0{,}5$ ở cả hai bậc, $V = 3$. Số đếm tiếp nối: `a` chỉ đứng sau `b` (1), `b` sau `a` và `c` (2), `c` sau `a`, `b`, `c` (3); tổng 6. Bậc 1: $p(a) = (1 - 0{,}5)/6 + 0{,}5 \cdot 3/6 \cdot \tfrac13 = \tfrac16$, tương tự $p(b) = \tfrac13$, $p(c) = \tfrac12$, dù theo tần suất thô `c` là token **hiếm nhất** (3 trên 12). Sau `b` có `a` 3 lần và `c` 1 lần: $p(a \mid b) = 2{,}5/4 + 0{,}5 \cdot 2/4 \cdot \tfrac16 = 0{,}667$, $p(c \mid b) = 0{,}5/4 + 0{,}25 \cdot \tfrac12 = 0{,}25$, $p(b \mid b) = 0{,}25 \cdot \tfrac13 = 0{,}083$; tổng đúng bằng 1.

:::question continuation-counts

:::question kn-by-hand

**Modified Kneser–Ney.** Chen và Goodman (1998) dùng ba discount $D_1$, $D_2$, $D_{3+}$ cho n-gram có số đếm 1, 2 và từ 3 trở lên, ước lượng bằng $Y = n_1/(n_1 + 2n_2)$: $D_1 = 1 - 2Y n_2/n_1$, $D_2 = 2 - 3Y n_3/n_2$, $D_{3+} = 3 - 4Y n_4/n_3$. Nghiên cứu thực nghiệm của họ trên nhiều kho văn bản cho thấy bản nội suy của modified Kneser–Ney luôn tốt hơn mọi phương pháp khác được thử, kể cả bản backoff của chính nó. Công cụ `lmplz` của KenLM (Heafield và cộng sự, 2013) ước lượng đúng loại mô hình này. Bài tập dùng bản một discount mỗi bậc, đủ để thấy cả hai ý chính.

:::question kn-discount

## Kết quả trên cùng một tập kiểm tra

Bits per byte trên 242 136 byte kiểm tra, mọi siêu tham số ($k$, $\lambda$) chọn trên tập validation, discount của Kneser–Ney ước lượng bằng $n_1/(n_1 + 2n_2)$ từ chính tập huấn luyện:

| bậc | add-k | Jelinek–Mercer | Kneser–Ney |
|---|---|---|---|
| 1 | 5,56 | 5,60 | 5,56 |
| 2 | 3,44 | 3,47 | 3,44 |
| 3 | 2,71 | 2,69 | 2,64 |
| 4 | 2,47 | 2,28 | 2,20 |
| 5 | 2,65 | 2,12 | 1,99 |
| 6 | 3,08 | 2,05 | 1,91 |
| 8 | không đo | 2,02 | 1,84 |

Kneser–Ney tốt nhất ở mọi bậc từ 3 trở lên và tiếp tục cải thiện tới bậc 16 (1,82 ở bậc 10, 1,815 ở bậc 16), vì một ngữ cảnh dài chưa từng gặp không làm hại nó: xác suất tự rơi xuống bậc thấp hơn.

Để so sánh, nén riêng tập kiểm tra bằng các bộ nén đa dụng cho 2,77 (gzip), 2,41 (lzma), 2,14 (bz2) bit mỗi byte; cho chúng "xem" trước tập huấn luyện (nén huấn luyện + kiểm tra rồi trừ kích thước khi nén riêng tập huấn luyện) cho 2,73, 2,08 và 1,93. Con số "đã xem" chỉ trọn nghĩa với lzma, có cửa sổ lớn hơn cả hai tập: gzip chỉ nhìn lại 32 KiB nên gần như không dùng được tập huấn luyện, còn bz2 nén theo khối 900 kB nên chỉ khoảng 200 000 byte đầu của tập kiểm tra nằm cùng khối với tập huấn luyện. Kneser–Ney bậc 8 vượt cả ba.

Quá khớp vẫn ở đó: Kneser–Ney bậc 8 đạt 0,90 bit mỗi byte trên 100 000 byte đầu của chính tập huấn luyện nhưng 1,84 trên tập kiểm tra. Chọn bậc phải dựa trên validation, như mọi siêu tham số khác.

## Đo perplexity cho đúng

Mục 2.3, bài 3 đã định nghĩa perplexity và lý do bits per byte so sánh được giữa các tokenizer. Thêm vài quy tắc khi tự đo:

- **Dữ liệu giữ lại, chia theo tài liệu.** Chia ngẫu nhiên từng câu của cùng một file vào hai phía làm các n-gram dài của tập kiểm tra đã nằm sẵn trong tập huấn luyện. Ở đây mọi phép chia là theo file.
- **Mô hình phải là một phân phối.** Kiểm tra $\sum_w p(w \mid h) = 1$ trên các ngữ cảnh ngẫu nhiên, kể cả ngữ cảnh chưa gặp. Một lỗi chuẩn hóa nhỏ (quên phần khối xác suất của bậc thấp) cho perplexity thấp một cách giả tạo.
- **Tính mọi token, kể cả đầu văn bản và token kết thúc.** Vị trí đầu tiên có ngữ cảnh rỗng; bỏ nó, hay bỏ token kết thúc câu, làm con số khác đi và không còn so được với nghiên cứu khác.
- **Từ vựng đóng và `<unk>`.** Mô hình theo từ phải gộp các từ ngoài từ vựng (out-of-vocabulary, OOV) vào một ký hiệu `<unk>`. Perplexity khi đó phụ thuộc mạnh vào kích thước từ vựng, vì đoán `<unk>` dễ hơn đoán đúng từ hiếm.

Đo trên cùng kho (tách thành từ và dấu câu, Kneser–Ney bậc 3, 61 644 từ kiểm tra):

| từ vựng | tỉ lệ `<unk>` trên tập kiểm tra | perplexity mỗi từ |
|---|---|---|
| 500 từ phổ biến nhất + `<unk>` | 16,9 % | 30,0 |
| 2 000 từ + `<unk>` | 5,0 % | 55,8 |
| toàn bộ 4 987 từ của tập huấn luyện + `<unk>` | 2,5 % | 90,2 |

Mô hình với 500 từ "tốt gấp ba", nhưng chỉ vì nó không còn phải nói một phần sáu số từ là từ gì. Đổi ra bit trên số byte của văn bản, bản 500 từ cho 1,25 bit mỗi byte, "thắng" Kneser–Ney bậc 8 theo byte (1,84): con số đó bỏ qua chính tả của mọi từ `<unk>` và mọi khoảng trắng, nên không phải một mô hình của văn bản. Với toàn bộ từ vựng, `<unk>` không bao giờ xuất hiện trong tập huấn luyện, nên xác suất của nó chỉ đến từ đáy đều $1/V$ của Kneser–Ney.

Bengio và cộng sự (2003) gộp các từ xuất hiện không quá 3 lần của Brown corpus thành một ký hiệu, giảm từ vựng từ 47 578 xuống 16 383: thông lệ thời đó, và là lý do perplexity theo từ của các bài báo khác nhau hiếm khi so sánh được. Mô hình trên byte (hay token mức byte, mục 7.1, bài 1) không có OOV, nên tránh được toàn bộ vấn đề này.

:::question unk-perplexity

## Bảng n-gram tốn bao nhiêu bộ nhớ

Một mô hình n-gram lưu mọi n-gram đã gặp ở mọi bậc từ 1 tới $n$. Với tập huấn luyện 698 614 byte, số mục khác nhau từ bậc 1 tới bậc 8 là 1 024 271, **nhiều hơn số byte của chính văn bản**. Bảng tăng gần tuyến tính theo dữ liệu, vì phần lớn n-gram bậc cao chỉ xuất hiện một lần.

Mỗi mục cần khóa, số đếm và hệ số backoff; đo bằng `tracemalloc`, một `dict` Python chứa 327 421 khóa 8-gram dạng tuple tốn 44,5 triệu byte, tức 136 byte mỗi mục, gấp 17 lần 8 byte của chính n-gram, nên các bộ công cụ thật dùng cấu trúc chuyên biệt: KenLM (Heafield, 2011) lưu bằng bảng băm địa chỉ mở dò tuyến tính (mục 1.1, bài 3) hay trie đã sắp xếp (mục 1.1, bài 5), lượng tử hóa xác suất và nén khóa.

Cái giá đó là lý do n-gram dừng ở bậc 4–5 trên tập lớn, và là lý do Brants và cộng sự cần một cụm máy cho mô hình 300 tỉ n-gram. Mô hình nơ-ron (bài 3) đi theo hướng ngược lại: số tham số cố định, không phụ thuộc lượng dữ liệu.

**Infini-gram** (Liu và cộng sự, 2024) bỏ hẳn bảng đếm: nó xây một **suffix array** (mảng các vị trí bắt đầu của mọi hậu tố, sắp theo thứ tự từ điển) trên toàn bộ kho, và đếm bất kỳ n-gram nào khi được hỏi bằng tìm kiếm nhị phân trên mảng đó (mục 1.2, bài 1). Không cần chọn $n$ trước: với mỗi vị trí, nó dùng ngữ cảnh dài nhất từng xuất hiện trong kho (một "∞-gram" có backoff).

Phiên bản mới nhất của bài báo chạy trên 5 nghìn tỉ token; nhóm tác giả báo rằng nó đoán đúng token kế tiếp 47 % số lần, trả lời trong cỡ mili giây, và trộn với một LLM thì giảm perplexity của LLM đáng kể.

## N-gram trong một hệ LLM hôm nay

N-gram không còn là mô hình ngôn ngữ chính, nhưng vẫn chạy ở nhiều chỗ, vì chúng rẻ, tất định và giải thích được:

- **Kiểm tra nhiễm bẩn benchmark.** Như mục 4.2, bài 1: đánh dấu câu hỏi của benchmark có n-gram dài (bài báo GPT-3 dùng 13-gram) trùng với dữ liệu huấn luyện, và báo điểm riêng trên phần sạch. Với kho hàng nghìn tỉ token, chính các chỉ mục kiểu infini-gram làm việc này khả thi.
- **Khử trùng lặp gần đúng.** Biểu diễn mỗi tài liệu bằng tập n-gram của nó (shingle) và ước lượng độ trùng giữa các tập bằng MinHash; mục 9.1, bài 1 nói về pipeline dữ liệu tiền huấn luyện.
- **Lọc chất lượng dữ liệu.** CCNet (Wenzek và cộng sự, 2020) huấn luyện một mô hình Kneser–Ney 5-gram bằng KenLM trên Wikipedia (văn bản đã tách bằng SentencePiece) và dùng perplexity của nó trên mỗi đoạn văn bản web làm điểm chất lượng. Bước trước đó, nhận dạng ngôn ngữ, dùng fastText: một bộ phân loại tuyến tính trên đặc trưng n-gram ký tự (mục 4.1, bài 2).
- **Đoán nháp cho speculative decoding.** Prompt lookup decoding (Saxena, 2023) tìm n-gram cuối của văn bản đang sinh trong chính prompt và đề xuất các token theo sau nó làm bản nháp; mô hình lớn kiểm tra cả bản nháp trong một lượt forward theo quy tắc chấp nhận của mục 2.3, bài 4. Nó hiệu quả khi đầu ra chép nhiều từ đầu vào (tóm tắt, hỏi đáp trên tài liệu, sửa code); thư viện transformers bật nó bằng tham số `prompt_lookup_num_tokens` của `generate`. Mục 20.1, bài 1 đi sâu vào speculative decoding.

:::question ngram-uses

## Bài tập

Bài tập cài Kneser–Ney nội suy chỉ bằng NumPy và Python thuần: đếm n-gram và số đếm tiếp nối, ước lượng discount, dựng mô hình theo đúng đệ quy ở trên, tính một xác suất và cả phân phối token kế tiếp, đo cross-entropy (bit mỗi token) trên dữ liệu giữ lại kể cả vị trí đầu tiên, và chọn bậc trên tập validation. Test sinh dữ liệu từ một chuỗi Markov bậc hai đã biết, nên biết chính xác entropy rate của nguồn (entropy của token kế tiếp khi biết đủ ngữ cảnh, tính trung bình theo phân phối dừng): mô hình bậc 3 phải tiến sát con số đó, và bậc được chọn phải là bậc của nguồn.

Test kiểm tra số đếm và xác suất với các ví dụ tính tay và một bản cài đệ quy độc lập, rằng mọi phân phối có tổng bằng 1 và dương ở mọi token kể cả ngoài dữ liệu huấn luyện, rằng số đếm tiếp nối (không phải tần suất) quyết định bậc thấp, và rằng việc chọn bậc dùng đúng dữ liệu validation.

:::exercise kneser-ney

## Tóm tắt

- Tăng bậc $n$ thì dữ liệu thưa đi rất nhanh: trên kho của Lab, 40 % số 8-gram của tập kiểm tra chưa từng xuất hiện khi huấn luyện.
- Add-k chia đều cho token chưa gặp nên tệ đi ở bậc cao. Kneser–Ney trừ một discount khỏi mỗi số đếm dương, đưa phần đó cho bậc thấp, và bậc thấp đếm số ngữ cảnh khác nhau thay cho tần suất.
- Perplexity chỉ so được khi cùng dữ liệu giữ lại, cùng đơn vị, mọi token đều được tính và phân phối có tổng bằng 1. `<unk>` làm con số đẹp lên giả tạo; mô hình trên byte không gặp vấn đề này.
- Bài 3 và mục 8.7, bài 2 đo mô hình nơ-ron trên đúng tập kiểm tra này.
