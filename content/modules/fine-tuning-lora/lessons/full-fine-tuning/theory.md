# Fine-tune toàn bộ mô hình

Mục 8.7, bài 2 huấn luyện một GPT nhỏ từ trọng số ngẫu nhiên. Trong thực tế hiếm khi ai bắt đầu từ đó: người ta lấy một mô hình đã được **tiền huấn luyện** (pre-training) và huấn luyện tiếp trên dữ liệu của mình, tức **tinh chỉnh (fine-tuning)**. Bài này fine-tune **toàn bộ** trọng số, cách làm trực tiếp nhất, và đo hai thứ cùng lúc: mô hình học miền mới tốt tới đâu, và **quên** miền cũ bao nhiêu.

Con số thứ hai hay bị bỏ qua. Loss trên dữ liệu mới giảm đều không nói gì về những khả năng mà mô hình đang mất, và người dùng thường phát hiện ra chúng trước kỹ sư. Phần lớn các kỹ thuật của bài (learning rate nhỏ, đóng băng, neo về trọng số gốc, trộn lại dữ liệu cũ, nội suy trọng số) là các cách khác nhau để trả ít hơn cho cùng một lượng học. Bài 2 thay cách trực tiếp này bằng LoRA.

## Mô hình và hai miền dữ liệu

Mọi phép đo dùng GPT của mục 8.7 với $d = 128$, $L = 4$, 4 head, 2 head key/value, $d_\text{ff} = 344$, ngữ cảnh 128 byte, nhưng `lm_head` là ma trận **riêng**, không dùng chung với embedding: $N = 791\,936$ tham số.

- **Miền nguồn**: văn bản tiếng Việt, đúng kho byte và cách chia của mục 8.7, bài 2 (698 614 byte huấn luyện).
- **Miền đích**: mã Python, các file `solution/` và `tests/` của 72 bài tập ở cùng commit `946494a`, chia **theo bài tập** (lời giải và test của một bài dùng chung nhiều tên, nên chia theo file sẽ rò rỉ; mục 4.2, bài 1), theo cùng quy tắc $i \bmod 5$ trên danh sách bài tập xếp theo đường dẫn: 573 299 byte huấn luyện, 144 690 byte validation.

Ba mô hình gốc (ba seed) được huấn luyện 3 000 bước, batch 16, learning rate đỉnh $2 \times 10^{-3}$, chỉ trên miền nguồn. Mọi loss là bit mỗi byte trên 60 000 byte đầu của tập validation mỗi miền, cửa sổ trượt với bước 64. Mô hình gốc đạt 1,771 (1,764–1,779) ở miền nguồn và 3,497 (3,476–3,514) ở miền đích. Mọi bảng trong bài dùng đơn vị đó và ghi trung bình ba seed; số trong ngoặc là thấp nhất và cao nhất.

Một lần fine-tune mặc định, nếu không nói khác: 400 bước, batch 16, AdamW với weight decay 0,1, warmup 5 % số bước rồi cosine về một phần mười đỉnh, trên 200 000 byte đầu của tập huấn luyện đích. Các con số quá nhỏ để đại diện cho một LLM; điều chuyển được sang mô hình lớn là hình dạng của các đánh đổi, không phải giá trị.

## Tiền huấn luyện tiết kiệm được gì

So hai điểm bắt đầu trên cùng dữ liệu đích: từ mô hình gốc (learning rate đỉnh $5 \times 10^{-4}$, tối đa 400 bước) và từ ngẫu nhiên ($2 \times 10^{-3}$, tối đa 1 500 bước). Mỗi lần chạy lấy checkpoint tốt nhất trên validation đích, vì cả hai đều quá khớp khi dữ liệu ít:

| Dữ liệu đích | Từ mô hình gốc | Bước tốt nhất | Từ ngẫu nhiên | Bước tốt nhất | Chênh |
|---|---|---|---|---|---|
| 20 000 byte đầu | 3,158 (3,137–3,190) | 20 | 4,141 (4,096–4,171) | 100–120 | 0,98 |
| 50 000 byte đầu | 2,772 (2,751–2,786) | 60–80 | 3,311 (3,290–3,346) | 220–240 | 0,54 |
| 200 000 byte đầu | 2,238 (2,221–2,250) | 400 | 2,379 (2,354–2,397) | 800–900 | 0,14 |
| 573 299 byte (tất cả) | 2,158 (2,138–2,171) | 400 | **2,050** (2,016–2,070) | 1 400–1 500 | −0,11 |
| tất cả, mô hình gốc cũng 1 500 bước, đỉnh $10^{-3}$ | **1,984** (1,965–2,002) | 1 400–1 500 | 2,050 (2,016–2,070) | 1 400–1 500 | 0,07 |

Hai dòng đầu đo mỗi 20 bước và dừng ở bước 300 (cả hai đã qua điểm tốt nhất), các dòng sau đo mỗi 100 bước. Tiền huấn luyện tiết kiệm hai thứ. **Dữ liệu**: với 20 000 byte nó đáng giá gần 1 bit, với 573 299 byte chỉ còn 0,07 bit khi hai bên có cùng số bước. **Số bước**: với 200 000 byte, mô hình gốc chỉ cần 400 bước để đạt loss thấp hơn, so với 800–900 bước khi đi từ ngẫu nhiên.

Dòng thứ tư cho thấy tiền huấn luyện không thắng vô điều kiện: đủ dữ liệu đích và gần bốn lần số bước thì huấn luyện từ đầu vượt qua một lần fine-tune ngắn. LLM thực tế hầu như luôn ở các dòng trên, vì dữ liệu đích nhỏ hơn dữ liệu tiền huấn luyện hàng nghìn lần trở lên.

:::warning
Bảng chọn checkpoint trên chính tập dùng để báo cáo, nên các con số hơi lạc quan ở cả hai cột; một so sánh dùng để công bố phải đo lại trên tập kiểm tra (mục 4.2, bài 1). "$n$ byte đầu" cũng là $n$ byte của vài bài tập đầu tiên, nên dòng ít dữ liệu vừa ít hơn vừa kém đa dạng hơn.
:::

Mô hình gốc gần như chưa thấy Python (tập nguồn chỉ có 6 lần `def `), nhưng văn bản đó có nhiều tên hàm, công thức và từ tiếng Anh, và những quy luật chung của văn bản (lặp lại một tên vừa xuất hiện, đóng ngoặc đã mở) nhiều khả năng đã nằm trong trọng số. Dữ liệu đích càng ít, phần đã có sẵn này càng đáng giá.

**Hai kiểu huấn luyện tiếp.** Thí nghiệm này là **continued pre-training**: cùng mục tiêu dự đoán token kế tiếp, trên văn bản thô của một miền mới. Gururangan và cộng sự (2020) làm như vậy với RoBERTa trên 2 tới 8 tỉ token cho mỗi trong bốn miền và cải thiện các tác vụ của miền đó. **Fine-tune theo tác vụ** dùng ít ví dụ hơn nhiều, mỗi ví dụ là một cặp yêu cầu và câu trả lời. Vòng huấn luyện giống nhau; khác nhau ở định dạng dữ liệu và ở chỗ token nào được tính loss, là chuyện của mục 9.3, bài 1.

## Nạp checkpoint

Mọi lần fine-tune bắt đầu bằng một `load_state_dict`, và đây là chỗ hỏng mà không báo lỗi. Mục 5.3, bài 1 đã nói `strict=False` chỉ trả về danh sách khóa thiếu và thừa. Hậu quả ở đây nặng hơn ở chỗ khác: nếu checkpoint có tiền tố `model.` mà mô hình không có, **không tensor nào** được nạp, và quá trình huấn luyện vẫn chạy, loss vẫn giảm, chỉ là từ trọng số ngẫu nhiên. Hai phép kiểm tra rẻ:

- nạp với `strict=True`, và khi phải thiếu khóa (một đầu phân loại mới) thì liệt kê đúng những khóa được phép thiếu;
- đo loss trên miền nguồn **trước** bước đầu tiên và so với con số của mô hình gốc. Ở đây phải là 1,77, không phải $\log_2 257 \approx 8{,}01$.

Shape khác chỉ có một trường hợp hợp lệ thường gặp: từ vựng lớn lên vì thêm token đặc biệt (mục 7.1, bài 3). Embedding và `lm_head` thêm hàng, các hàng cũ giữ nguyên vị trí. Hàng mới nên đặt ở **trung bình** các hàng cũ: `resize_token_embeddings` của transformers 5.27.1 mặc định lấy mẫu quanh trung bình đó (`mean_resizing=True`). Với `lm_head`, một hàng trung bình cho logit bằng trung bình các logit cũ. Gọi $z_i$ là logit của $V$ token cũ và $\bar z$ là trung bình của chúng. Hàm mũ lồi nên $e^{\bar z} \le \frac{1}{V}\sum_i e^{z_i}$: mỗi token mới nhận xác suất nhỏ hơn $1/V$, và phân phối trên token cũ gần như không đổi trước khi huấn luyện.

:::question load-strict

## Learning rate: học nhiều hơn thì quên nhiều hơn

Quét learning rate đỉnh, mọi thứ khác giữ nguyên:

| Learning rate đỉnh | Miền đích | Miền nguồn | Quên so với gốc |
|---|---|---|---|
| (mô hình gốc) | 3,497 (3,476–3,514) | 1,771 (1,764–1,779) | |
| $3 \times 10^{-5}$ | 2,660 (2,637–2,679) | 1,833 (1,824–1,845) | +0,06 |
| $10^{-4}$ | 2,431 (2,409–2,456) | 2,061 (2,027–2,103) | +0,29 |
| $3 \times 10^{-4}$ | 2,279 (2,262–2,296) | 2,629 (2,564–2,680) | +0,86 |
| $5 \times 10^{-4}$ | 2,238 (2,221–2,250) | 3,071 (2,993–3,130) | +1,30 |
| $10^{-3}$ | **2,213** (2,196–2,224) | 3,987 (3,896–4,075) | +2,22 |
| $3 \times 10^{-3}$ | 2,260 (2,252–2,266) | 7,648 (7,614–7,682) | +5,88 |

Đọc từ trên xuống: learning rate nhỏ nhất đã lấy được 0,84 bit trong tổng 1,28 bit có thể học, và chỉ trả 0,06 bit ở miền nguồn. Từ $3 \times 10^{-4}$ lên $10^{-3}$, miền đích được thêm 0,07 bit còn miền nguồn mất thêm 1,36 bit. Ở $3 \times 10^{-3}$, mức đỉnh gần với lúc tiền huấn luyện, miền đích **kém đi** và miền nguồn ở mức 7,65 bit, gần bằng đoán đều trên 256 byte: gần như không còn gì của mô hình gốc.

Đây là **catastrophic forgetting** (quên thảm họa): gradient chỉ đến từ miền đích, nên không có gì giữ những trọng số mà miền nguồn cần. Với cùng một cách huấn luyện, trọng số đi càng xa thì quên càng nhiều, và learning rate quyết định quãng đường đó: với Adam mỗi bước dài cỡ $\eta$ ở từng tham số, bất kể gradient lớn hay nhỏ (mục 5.2, bài 3). Đó là lý do learning rate của fine-tune thường thấp hơn đỉnh của tiền huấn luyện nhiều lần. Biderman và cộng sự (2024) quét learning rate khi fine-tune toàn bộ Llama 2 7B trên dữ liệu chỉ dẫn và thấy giá trị tốt nhất là $5 \times 10^{-5}$ cho code và $10^{-5}$ cho toán.

Hệ quả thực hành: bảng chỉ có cột miền đích sẽ chọn $10^{-3}$; bảng có cả hai cột cho thấy $10^{-4}$ rẻ hơn gần tám lần về phần quên mà chỉ kém 0,22 bit. Chọn dòng nào là quyết định của sản phẩm, nhưng phải nhìn thấy cả hai cột mới quyết định được.

**Warmup** vẫn cần dù mô hình đã huấn luyện: optimizer thì mới, $m$ và $v$ bắt đầu từ 0, nên bước đầu có độ dài gần $\eta$ ở mọi tham số (mục 2.2, bài 3) và hướng của nó dựa trên một batch duy nhất. Thông lệ là một warmup ngắn, vài phần trăm số bước.

:::question lr-choice

## Huấn luyện những tham số nào

**Đóng băng.** Đặt `requires_grad=False` cho một phần mô hình giữ nguyên phần đó, bỏ gradient và trạng thái Adam của nó, và khi các lớp **đầu** bị đóng băng thì backward dừng ở lớp thấp nhất còn huấn luyện (mục 5.1, bài 1). Learning rate đỉnh $10^{-3}$:

| Phần được huấn luyện | Tham số | Miền đích | Miền nguồn |
|---|---|---|---|
| chuẩn hóa cuối và `lm_head` | 33 024 | 2,862 (2,844–2,872) | 2,867 (2,837–2,906) |
| thêm khối cuối | 214 528 | 2,356 (2,329–2,384) | 3,311 (3,247–3,345) |
| thêm hai khối cuối | 396 032 | 2,258 (2,237–2,271) | 3,505 (3,453–3,600) |
| tất cả | 791 936 | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) |
| tất cả trừ embedding | 759 040 | 2,213 (2,195–2,224) | 3,935 (3,866–3,998) |
| tất cả trừ `lm_head` | 759 040 | 2,218 (2,204–2,228) | 3,104 (2,939–3,260) |
| chỉ các ma trận trong khối (embedding, chuẩn hóa, `lm_head` đóng băng) | 724 992 | 2,213 (2,198–2,223) | 3,006 (2,872–3,145) |

Đóng băng **phần nào** quan trọng hơn đóng băng bao nhiêu. Bốn dòng đầu mở dần từ đầu ra: đóng băng càng nhiều thì học càng ít và quên càng ít, nhưng không rẻ. Chỉ mở lớp đầu ra vẫn mất 1,10 bit ở miền nguồn mà lấy được ít hơn cả learning rate $3 \times 10^{-5}$ trên toàn mô hình (2,660 và 1,833, bảng trước).

Ba dòng cuối làm ngược lại. Đóng băng riêng `lm_head`, 4 % số tham số, giữ nguyên miền đích trong phạm vi dao động giữa các seed mà bớt 0,88 bit quên; đóng băng riêng embedding gần như không đổi gì. Trên mô hình này các khối tự thích nghi được với miền mới qua một lớp đầu ra cũ, còn để lớp đầu ra thay đổi thì mọi dự đoán của miền nguồn, vốn đều đi qua nó, bị ảnh hưởng. Đây là kết quả của một mô hình nhỏ; điều nên mang theo là phép thử, vì nó rẻ.

Một cái bẫy với weight tying: khi `lm_head` dùng chung ma trận với embedding, không thể huấn luyện "chỉ đầu ra". Tham số đó tên là `embed.weight`, tìm theo tên `lm_head` thì không thấy gì, và mở nó ra là mở cả embedding đầu vào, nên gradient lại phải đi qua mọi lớp. Hàm `freeze_except` của bài tập báo lỗi thay vì lặng lẽ đóng băng hết.

:::question freeze-tied

**Learning rate giảm dần theo lớp.** Giữa "đóng băng" và "huấn luyện hết" là layer-wise learning-rate decay (LLRD): lớp càng gần đầu vào, learning rate càng nhỏ. Với hệ số $\gamma \in (0, 1]$ và độ sâu $\ell$ (0 cho embedding, $i + 1$ cho khối $i$, $L + 1$ cho chuẩn hóa cuối và đầu ra):

$$\eta_\ell = \eta \cdot \gamma^{\,L + 1 - \ell}$$

Đây là công thức trong code của BEiT (`run_class_finetuning.py`, `--layer_decay` mặc định 0,9). Code của ELECTRA dùng số mũ $L + 2 - \ell$ với đầu tác vụ ở độ sâu $L + 2$, nên khối trên cùng đã bị nhân $\gamma^2$. Khi đọc một hệ số trong bài báo, phải biết nó đi với quy ước nào. Ví dụ tính tay: $L = 32$, $\gamma = 0{,}9$, $\eta = 2 \times 10^{-5}$: khối trên cùng nhận $1{,}8 \times 10^{-5}$, khối dưới cùng $2 \times 10^{-5} \cdot 0{,}9^{32} = 6{,}9 \times 10^{-7}$.

Đo ở learning rate đỉnh $10^{-3}$:

| $\gamma$ | Learning rate của embedding | Miền đích | Miền nguồn |
|---|---|---|---|
| 1 | $10^{-3}$ | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) |
| 0,8 | $3{,}3 \times 10^{-4}$ | 2,224 (2,204–2,236) | 3,518 (3,450–3,595) |
| 0,6 | $7{,}8 \times 10^{-5}$ | 2,257 (2,239–2,272) | 3,261 (3,171–3,354) |
| 0,4 | $1{,}0 \times 10^{-5}$ | 2,333 (2,303–2,363) | 3,094 (2,985–3,160) |

$\gamma = 0{,}8$ bớt 0,47 bit quên với giá 0,01 bit ở miền đích, nhỏ hơn dao động giữa các seed: các lớp gần đầu vào không cần đi xa để học Python. Nhưng ở $\gamma$ nhỏ, lợi ích cạn dần vì các lớp trên vẫn chạy ở learning rate đầy đủ; hạ learning rate chung xuống $3 \times 10^{-4}$ (2,279 và 2,629) tốt hơn $\gamma = 0{,}4$ ở cả hai cột.

:::question llrd-rate

## Neo về trọng số ban đầu

Weight decay kéo trọng số về **0**. Với một mô hình khởi tạo ngẫu nhiên, 0 là một điểm tham chiếu hợp lý; với một mô hình đã huấn luyện thì không: kéo về 0 là kéo ra khỏi những gì đã học. **L2-SP** (starting point; Li, Grandvalet và Davoine, 2018) đổi điểm tham chiếu thành trọng số ban đầu $w^0$, và chỉ kéo các tham số **mới**, không có bản gốc, về 0:

$$\Omega(w) = \frac{\alpha}{2}\, \lVert w_S - w^0_S \rVert^2 + \frac{\beta}{2}\, \lVert w_{\bar S} \rVert^2$$

$S$ là tập tham số có trong checkpoint, $\bar S$ là các tham số mới; $\alpha$ và $\beta$ là độ mạnh của hai hình phạt. Thí nghiệm ở đây không có tham số mới nên chỉ còn số hạng đầu. Gradient của số hạng đầu là $\alpha (w - w^0)$: bằng 0 ở điểm xuất phát, mạnh dần khi đi xa. Learning rate đỉnh $10^{-3}$; cột cuối là quãng đường $\lVert w - w^0 \rVert$ trên mọi tham số (trung bình ba seed, thấp nhất và cao nhất trong ngoặc):

| Hình phạt | Miền đích | Miền nguồn | $\lVert w - w^0 \rVert$ |
|---|---|---|---|
| không | 2,218 (2,201–2,228) | 3,988 (3,897–4,077) | 14,9 (14,5–15,4) |
| weight decay 0,1 | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) | 14,8 (14,4–15,3) |
| weight decay 1 | 2,179 (2,161–2,193) | 4,056 (3,965–4,133) | 17,9 (17,5–18,3) |
| L2-SP $\alpha = 10^{-3}$ | 2,214 (2,198–2,224) | 3,150 (3,061–3,281) | 10,6 (10,5–10,8) |
| L2-SP $\alpha = 10^{-2}$ | 2,248 (2,230–2,264) | 2,396 (2,350–2,470) | 5,9 (5,8–6,0) |
| L2-SP $\alpha = 10^{-1}$ | 2,519 (2,494–2,535) | 1,876 (1,866–1,886) | 2,0 (2,0–2,0) |

Weight decay không chống quên: ở mức 0,1 nó không đổi gì đo được, ở mức 1 nó giúp miền đích một chút và đẩy trọng số **xa** bản gốc hơn. L2-SP làm đúng điều cần làm: với $\alpha = 10^{-2}$, mức quên giảm từ 2,22 xuống 0,62 bit với giá 0,03 bit ở miền đích, tốt hơn learning rate $3 \times 10^{-4}$ ở cả hai cột.

Lưu ý khi cài đặt: hình phạt này nằm trong loss, nên gradient của nó đi qua $m$ và $v$ của Adam và bị chia cho $\sqrt{\hat v}$, đúng khác biệt giữa L2 và weight decay tách rời (mục 2.2, bài 3); nó cũng bị clip cùng gradient. Và nó cần một bản sao của mọi trọng số ban đầu: thêm 2 byte mỗi tham số ở BF16.

## Trộn lại dữ liệu nguồn

Mọi cách ở trên hạn chế quãng đường. **Rehearsal** (ôn lại) sửa đúng nguyên nhân: đưa dữ liệu nguồn vào lại để gradient biết miền nguồn cần gì. Trong mỗi batch 16 cửa sổ, một phần rút từ tập huấn luyện nguồn, learning rate đỉnh $10^{-3}$:

| Cửa sổ nguồn trong 16 | Miền đích | Miền nguồn | Quên so với gốc |
|---|---|---|---|
| 0 | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) | +2,22 |
| 1 | 2,191 (2,174–2,203) | 1,896 (1,890–1,900) | +0,12 |
| 2 | 2,185 (2,167–2,195) | 1,824 (1,813–1,832) | +0,05 |
| 4 | 2,183 (2,169–2,193) | 1,769 (1,756–1,777) | 0,00 |
| 8 | 2,216 (2,201–2,232) | 1,730 (1,721–1,736) | −0,04 |

Một cửa sổ nguồn trong mười sáu xóa 94 % mức quên, và miền đích không kém đi: ở cả ba seed nó còn tốt hơn một chút, dù số token đích ít hơn 6 %. Một phần tư batch giữ nguyên miền nguồn. Không kỹ thuật nào khác trong bài tới gần kết quả này, vì chúng chỉ biết trọng số đang ở đâu, không biết miền nguồn cần gì.

Điều kiện là phải có dữ liệu nguồn. Với một mô hình mở mà tập huấn luyện không công bố, người ta thay bằng một kho văn bản chung cùng loại, hay bằng văn bản do chính mô hình gốc sinh ra.

## Nội suy trọng số

**WiSE-FT** (Wortsman và cộng sự, 2022) không đổi gì khi huấn luyện. Sau khi fine-tune xong, nó lấy trung bình hai bộ trọng số:

$$w(\alpha) = (1 - \alpha)\, w^0 + \alpha\, w^1, \qquad \alpha \in [0, 1]$$

$\alpha = 0$ là mô hình gốc, $\alpha = 1$ là mô hình đã fine-tune; không tốn thêm gì khi suy luận, và quét $\alpha$ chỉ tốn vài lần đánh giá. Trên mô hình fine-tune ở $10^{-3}$, tức dòng quên 2,22 bit của bảng learning rate:

| $\alpha$ | Miền đích | Miền nguồn |
|---|---|---|
| 0 | 3,497 (3,476–3,514) | 1,771 (1,764–1,779) |
| 0,2 | 2,959 (2,944–2,971) | 1,813 (1,808–1,816) |
| 0,4 | 2,569 (2,544–2,590) | 2,031 (2,024–2,038) |
| 0,5 | 2,426 (2,400–2,449) | 2,214 (2,204–2,223) |
| 0,6 | 2,316 (2,291–2,338) | 2,451 (2,442–2,465) |
| 0,7 | 2,240 (2,218–2,258) | 2,745 (2,729–2,767) |
| 0,8 | 2,198 (2,179–2,211) | 3,099 (3,063–3,135) |
| 0,9 | 2,190 (2,173–2,201) | 3,514 (3,453–3,572) |
| 1 | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) |

Loss đổi mượt dọc theo đoạn thẳng, không có đỉnh nào ở giữa, và $\alpha = 0{,}8$ tốt hơn $\alpha = 1$ ở **cả hai** miền trong cả ba seed: lùi lại một chút thì bớt quên mà không mất gì ở miền đích.

Điều đó chỉ đúng vì hai bộ trọng số có chung điểm xuất phát. Nội suy mô hình gốc với một mô hình huấn luyện **từ ngẫu nhiên** trên cùng dữ liệu đích (1 500 bước, lấy checkpoint cuối nên đã quá khớp so với bảng đầu bài) cho 6,56 (5,94–7,38) bit ở miền đích tại $\alpha = 0{,}5$, trong khi hai đầu là 3,50 và 2,56: hai mạng học các đặc trưng ở những unit khác nhau, và trung bình của chúng không phải mạng nào cả. Bài báo dùng $\alpha = 0{,}5$ khi không có thông tin gì để chọn. $\alpha$ ở đây là hệ số nội suy, không phải $\alpha$ của L2-SP hay của LoRA.

## Đánh giá và chọn checkpoint

Các bảng trên có chung một cấu trúc: một đường đánh đổi giữa hai loss. Muốn so phương pháp với phương pháp phải nhìn cả hai cột: một cách chỉ chắc chắn tốt hơn cách khác khi nó không thua ở cột nào. Các dòng xếp theo miền nguồn, từ quên nhiều nhất tới ít nhất:

| Cách | Miền đích | Miền nguồn |
|---|---|---|
| learning rate $10^{-3}$, không làm gì thêm | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) |
| WiSE-FT $\alpha = 0{,}8$ | 2,198 (2,179–2,211) | 3,099 (3,063–3,135) |
| learning rate $5 \times 10^{-4}$ | 2,238 (2,221–2,250) | 3,071 (2,993–3,130) |
| chỉ các ma trận trong khối, learning rate $10^{-3}$ | 2,213 (2,198–2,223) | 3,006 (2,872–3,145) |
| WiSE-FT $\alpha = 0{,}7$ | 2,240 (2,218–2,258) | 2,745 (2,729–2,767) |
| learning rate $3 \times 10^{-4}$ | 2,279 (2,262–2,296) | 2,629 (2,564–2,680) |
| WiSE-FT $\alpha = 0{,}6$ | 2,316 (2,291–2,338) | 2,451 (2,442–2,465) |
| L2-SP $\alpha = 10^{-2}$ | 2,248 (2,230–2,264) | 2,396 (2,350–2,470) |
| chỉ các ma trận trong khối, learning rate $3 \times 10^{-4}$ | 2,296 (2,278–2,312) | 2,234 (2,179–2,304) |
| learning rate $10^{-4}$ | 2,431 (2,409–2,456) | 2,061 (2,027–2,103) |
| rehearsal 1/16 | 2,191 (2,174–2,203) | 1,896 (1,890–1,900) |

Một phương pháp chỉ đáng gọi là tốt hơn khi nó thắng **learning rate thấp hơn**, vì đó là cách không tốn gì. Trong thí nghiệm này L2-SP và cách chỉ huấn luyện các ma trận trong khối thắng, rehearsal thắng xa. WiSE-FT thắng khi lùi ít: $\alpha = 0{,}8$ tốt hơn learning rate $10^{-3}$ ở cả hai cột, và $\alpha = 0{,}7$ đạt cùng miền đích với learning rate $5 \times 10^{-4}$ mà quên ít hơn 0,33 bit. Khi lùi nhiều ($\alpha \le 0{,}6$) nó chỉ nằm gần đường của learning rate. Nó còn dùng được khi việc huấn luyện đã xong. Trên mô hình và dữ liệu khác thứ hạng có thể khác, nhưng cách so sánh thì giữ nguyên.

Trong một lần chạy, cả hai loss cũng là một đường theo số bước, nên phải ghi **cả hai** ở mọi mốc đánh giá, kể cả mốc 0. **Early stopping** có ràng buộc là cách chọn đơn giản: đặt trước một mức quên cho phép $\epsilon$, rồi lấy checkpoint có loss đích thấp nhất trong những checkpoint có loss nguồn không quá $\mathcal{L}_\text{nguồn}(0) + \epsilon$. Mốc 0 luôn thỏa, nên luôn có câu trả lời; nếu nó thắng thì không bước fine-tune nào đáng giá với ngân sách đó.

Với một LLM, "miền nguồn" là một bộ đánh giá: vài benchmark chung, các câu hỏi thường gặp của sản phẩm, các trường hợp an toàn. Loss trên văn bản nguồn là tín hiệu rẻ và liên tục; nó không thay được việc chạy các tác vụ đó trước khi phát hành.

:::question regularisers

:::question forgetting-budget

## Bộ nhớ

Mục 2.1, bài 4 đã đếm: mỗi tham số được huấn luyện tốn 2 byte trọng số BF16, 2 byte gradient, 4 byte bản chính FP32 và 8 byte hai moment của Adam, tổng 16 byte. Llama 3 8B có 8 030 261 248 tham số: 14,96 GiB để suy luận ở BF16, 119,66 GiB để fine-tune toàn bộ, chưa tính activation. Một GPU 80 GB không đủ, dù mô hình chỉ chiếm một phần năm của nó.

Ba cách giảm: đóng băng (chỉ trả 2 byte cho phần đóng băng), chia trạng thái cho nhiều GPU (mục 23.1, bài 2), và giảm số tham số được huấn luyện xuống dưới 1 % mà vẫn tác động lên mọi lớp. Cách cuối là LoRA, bài 2.

:::question ft-memory

## Bài tập

`model.py` (chỉ đọc) là GPT của mục 8.7 với tùy chọn `tie_embeddings`. Phần cần viết trong `finetune.py`:

- `load_pretrained`: nạp chặt, được hết hoặc không gì cả, cho phép từ vựng lớn lên.
- `freeze_except`, `layer_index`, `llrd_param_groups`: chọn tham số và learning rate theo độ sâu.
- `snapshot`, `l2_sp_penalty`: điểm neo và hình phạt.
- `mixed_batch`: batch có một phần dữ liệu nguồn, một bộ sinh ngẫu nhiên riêng.
- `finetune`: vòng lặp ghi loss của cả hai miền từ bước 0.
- `select_checkpoint`, `interpolate_weights`: chọn mốc theo mức quên cho phép, và WiSE-FT.

Test kiểm tra từng hàm theo đặc tả: nạp checkpoint thiếu khóa, thừa khóa hay sai shape phải để mô hình nguyên vẹn, prefix dừng đúng ở dấu chấm, learning rate từng lớp, gradient của hình phạt, thứ tự rút của batch trộn, và vòng lặp so với một vòng viết độc lập trong test với bốn cấu hình. Cuối cùng, trên hai nguồn Markov có luật chuyển khác nhau, fine-tune thường phải học nguồn mới và quên nguồn cũ, còn learning rate nhỏ, L2-SP, rehearsal và nội suy trọng số phải quên ít hơn hẳn.

:::exercise finetune-forgetting

## Tóm tắt

- Fine-tune là đánh đổi giữa học miền mới và quên miền cũ: đo cả hai loss từ bước 0. Phép đo ở bước 0 cũng lộ ra checkpoint nạp hỏng.
- Learning rate càng cao, trọng số đi càng xa và quên càng nhiều. Một phương pháp chỉ đáng dùng khi thắng việc hạ learning rate, cách không tốn gì.
- Weight decay kéo về 0 nên không chống quên; L2-SP kéo về trọng số ban đầu. Khi có dữ liệu nguồn, rehearsal hiệu quả nhất trong các phép đo của bài.
- WiSE-FT chỉ dùng được khi hai bộ trọng số có chung điểm xuất phát.
- Các con số là của một mô hình nhỏ; hãy mang theo cách đo. Bài 2 giảm bộ nhớ bằng LoRA.
