# Embedding cho tìm kiếm

**Truy hồi** (retrieval) là chọn, trong một kho $M$ tài liệu, vài tài liệu đáng đọc nhất cho một query. Mục 8.9, bài 1 đã dựng hai kiến trúc cho việc đó, bi-encoder và cross-encoder, và đếm chi phí của chúng. Bài này trả lời ba câu còn lại: một điểm số đo cái gì, làm sao **huấn luyện** một bi-encoder để điểm số đó đúng, và làm sao biết nó có hơn một phương pháp đếm từ của thập niên 1990 hay không. Câu cuối quan trọng nhất: với một mô hình nhỏ hay một miền lạ, đáp án có thể là "chưa".

Mọi số đo dùng chung một kho: ảnh chụp 100 bài học của Lab lúc viết bài, cắt thành $M = 2\,648$ đoạn văn (trung bình 89 từ, không cắt ngang mục). Query là câu hỏi quiz và tiêu đề mục; tài liệu liên quan là mọi đoạn của mục chứa câu hỏi đó (trung bình gần 4 đoạn). BM25 tách từ theo chuỗi chữ và số, viết thường, tức theo âm tiết với tiếng Việt.

Chia theo **bài học**: 60 bài để huấn luyện, 20 bài validation, 20 bài kiểm tra. Tập kiểm tra có 288 query, gồm 135 câu quiz và 153 tiêu đề mục. Các bảng so hệ thống dùng cả 288 query; các phép đo về cách huấn luyện chỉ dùng 135 câu quiz và ghi rõ "câu quiz". Hai nhóm khó khác nhau, nên chỉ so các số đo trên cùng một nhóm. Mỗi query luôn phải tìm trong cả 2 648 đoạn.

Chỉ số chính là **nDCG@10**: từ 0 tới 1, càng cao càng tốt, thưởng việc xếp tài liệu liên quan lên đầu trong 10 kết quả; phần "Đánh giá một ranking" định nghĩa nó. Vài câu quiz không thể trả lời được nếu đứng một mình ("Đoạn sau in ra gì?"), nên không hệ thống nào đạt được 1.

## BM25: mốc phải vượt qua

BM25 cho mỗi từ của query một điểm nếu từ đó có trong tài liệu, rồi cộng lại. Với $\text{tf}$ là số lần từ $t$ xuất hiện trong $c$, $\text{df}$ là số tài liệu chứa $t$ (cả hai phụ thuộc $t$; công thức bỏ chỉ số cho gọn), $|c|$ là số từ của $c$ và $\bar\ell$ là độ dài trung bình:

$$s(q, c) = \sum_{t \in q} \underbrace{\ln\!\Big(1 + \frac{M - \text{df} + 0{,}5}{\text{df} + 0{,}5}\Big)}_{\text{idf: từ hiếm đáng giá hơn}} \cdot \frac{\text{tf}}{\text{tf} + k_1\big(1 - b + b\,|c|/\bar\ell\big)}.$$

Đây là biến thể của Lucene, với $k_1 = 1{,}2$ và $b = 0{,}75$. Hai ý nằm trong phân số:

- **Bão hòa.** Với tài liệu dài bằng trung bình, tf = 1, 2, 10 cho 0,455; 0,625; 0,893. Lặp một từ mười lần không làm tài liệu liên quan gấp mười.
- **Chuẩn hóa độ dài.** Tài liệu dài chứa nhiều từ hơn một cách tình cờ, nên mẫu số lớn lên theo $|c|$. $b = 0$ tắt chuẩn hóa, $b = 1$ chuẩn hóa hoàn toàn.

Ví dụ: $M = 2$, hai tài liệu dài 2 và 4 từ, nên $\bar\ell = 3$. Từ $t$ xuất hiện một lần trong tài liệu ngắn: idf $= \ln(1 + 1{,}5/1{,}5) = 0{,}693$, mẫu số $1 + 1{,}2(0{,}25 + 0{,}75 \cdot 2/3) = 1{,}9$, điểm $0{,}365$.

Có nhiều biến thể mang cùng tên. Bản gốc của Robertson dùng $\ln\frac{M - \text{df} + 0{,}5}{\text{df} + 0{,}5}$, âm khi từ có mặt ở hơn nửa kho; số 1 trong công thức của Lucene chữa điều đó. Nhiều bản nhân thêm $(k_1 + 1)$ ở tử, không đổi thứ hạng. Lucene còn lưu độ dài tài liệu trong một byte, có mất mát. Kamphuis và cộng sự (2020) so các biến thể và không thấy khác biệt có ý nghĩa thống kê. Dù vậy, khi báo cáo "BM25" hãy ghi rõ công thức, $k_1$, $b$ và cách tách từ.

:::question bm25-term

BM25 không cần huấn luyện, chỉ đọc danh sách tài liệu của các từ trong query (**inverted index**), và khớp chính xác mã lỗi, tên hàm, số hiệu. Điểm yếu của nó cũng là điều đó: "chi phí suy luận" và "inference cost" không có từ nào chung.

## InfoNCE: softmax trên các ứng viên

Bi-encoder cho $s(q, c) = f(q) \cdot f(c)$ với hai vector đơn vị. Truy hồi bằng vector như vậy gọi là **dense retrieval** (gọi tắt: dense), đối lại với truy hồi theo từ như BM25. Muốn điểm của tài liệu đúng cao hơn các tài liệu khác, coi việc chọn tài liệu là một bài toán phân loại: trong các ứng viên $c_1, \dots, c_C$, lớp đúng là $c_i$. Cross-entropy (mục 2.3, bài 3) của phân loại đó là **InfoNCE** (van den Oord và cộng sự, 2018):

$$L_i = -\ln \frac{e^{s(q_i, c_i)/\tau}}{\sum_{j=1}^{C} e^{s(q_i, c_j)/\tau}}, \qquad \frac{\partial L_i}{\partial s(q_i, c_j)} = \frac{p_{ij} - \mathbf{1}[j = i]}{\tau},$$

với $p_{ij}$ là xác suất softmax. Gradient kéo tài liệu đúng lại gần với lực $(1 - p_{ii})/\tau$ và đẩy mỗi **mẫu âm** ra xa với lực $p_{ij}/\tau$: tổng lực đẩy đúng bằng lực kéo, chia theo xác suất, nên mẫu âm nào đang bị nhầm nhiều nhất thì bị đẩy mạnh nhất. Khi mọi điểm bằng nhau, $L_i = \ln C$. Loss vì thế phụ thuộc số ứng viên, và loss ở hai batch size khác nhau không so được với nhau.

**Mẫu âm trong batch.** Mẫu âm lấy ở đâu? Với một batch gồm $B$ cặp $(q_i, c_i)$, tài liệu của các cặp khác đã được mã hóa sẵn. Dùng chúng: $B$ lượt mã hóa mỗi phía cho ma trận điểm $B \times B$, và mỗi query có $B - 1$ mẫu âm gần như miễn phí. Bản **đối xứng** lấy trung bình với chiều ngược lại, mỗi tài liệu chọn query của nó.

**Nhiệt độ.** Cosine nằm trong $[-1, 1]$, nên không có $\tau$ thì softmax gần như phẳng: tài liệu đúng có cosine 1 và 63 mẫu âm có cosine 0 vẫn chỉ cho $p = e/(e + 63) = 0{,}04$. Chia cho $\tau = 0{,}05$ đổi khoảng logit thành $[-20, 20]$. $\tau$ nhỏ dồn gradient vào vài mẫu âm khó nhất, kể cả những mẫu bị gán nhãn sai. E5 dùng 0,01; `MultipleNegativesRankingLoss` của sentence-transformers mặc định nhân cosine với 20, tức $\tau = 0{,}05$.

:::question nce-temperature

### Tài liệu liên quan bị coi là mẫu âm

Hai query trong batch có thể cùng trỏ tới một tài liệu, hay tới hai đoạn của cùng một mục. Coi đoạn kia là mẫu âm là dạy mô hình điều sai (**false negative**). Khi biết nhãn, hãy loại các tài liệu đó khỏi softmax của query, như `info_nce` trong bài tập. Trên kho này, với $B = 256$ mỗi query gặp trung bình 0,56 tài liệu như vậy, và loại chúng không đổi kết quả đo được (nDCG@10 trên câu quiz 0,261 khi loại, 0,259 khi không loại, trung bình năm seed): 0,56 trong 255 là ít. Vấn đề lớn hơn là những tài liệu liên quan mà **không ai gán nhãn**, xem phần mẫu âm khó.

## Batch size là một phần của loss

Các số dưới đây đo trên một encoder nhỏ huấn luyện từ đầu: trung bình embedding của các từ rồi một lớp tuyến tính, 530 688 tham số, $d = 128$ (kiến trúc của bài tập, thêm một embedding vị trí; từ xuất hiện dưới hai lần trong tập huấn luyện dùng chung 64 id). Dữ liệu huấn luyện là 846 query và 1 635 đoạn cắt ngẫu nhiên từ chính các tài liệu huấn luyện. Learning rate chọn riêng cho **từng** cấu hình trên validation; mỗi ô là trung bình năm seed (thấp nhất–cao nhất), nDCG@10 trên 135 câu quiz kiểm tra:

| $B$ | Cùng 600 bước | Cùng 38 400 ví dụ |
|---|---|---|
| 8 | 0,200 (0,186–0,223) | 0,228 (0,204–0,243) |
| 16 | 0,222 (0,193–0,235) | 0,240 (0,225–0,251) |
| 32 | 0,232 (0,216–0,243) | 0,244 (0,231–0,256) |
| 64 | 0,249 (0,224–0,268) | 0,249 (0,224–0,268) |
| 128 | 0,259 (0,241–0,273) | 0,255 (0,240–0,273) |
| 256 | 0,264 (0,252–0,276) | 0,261 (0,249–0,272) |

Cột trái trộn hai tác động: batch lớn thấy nhiều dữ liệu hơn. Cột phải giữ số ví dụ bằng nhau, và batch lớn vẫn tốt hơn dù chỉ được cập nhật ít bước hơn. Khác biệt giữa hai dòng liền nhau nhỏ hơn dao động giữa các seed; điều đáng tin là xu hướng của cả cột.

Nhiệt độ, ở $B = 64$, 600 bước, năm seed: $\tau = 0{,}01$ cho 0,251 (0,238–0,267); 0,05 cho 0,249 (0,224–0,268); **0,1 cho 0,262** (0,246–0,278); 0,2 cho 0,249 (0,242–0,257); 1 cho 0,209 (0,193–0,222). Có một vùng tốt rộng, và bỏ hẳn nhiệt độ thì kém rõ.

DPR (Karpukhin và cộng sự, 2020) thấy cùng hướng ở quy mô thật: top-20 accuracy (tỉ lệ câu hỏi có đoạn chứa đáp án trong 20 đoạn đầu) trên tập phát triển của Natural Questions tăng từ 69,1 lên 70,8 rồi 73,0 khi số mẫu âm trong batch tăng từ 7 lên 31 rồi 127.

### Vì sao gradient accumulation không giúp, và GradCache

Mục 5.3, bài 2 đã cảnh báo: accumulation chỉ tương đương batch lớn khi loss là tổng của các số hạng độc lập từng ví dụ. Ở InfoNCE, $L_i$ chứa **mọi** tài liệu trong batch. Tám micro-batch 16 cho mỗi query 15 mẫu âm, không phải 127. Đo: 600 bước, mỗi bước $8 \times 16$ cặp, được 0,244; $B = 128$ thật với cùng số bước và cùng số ví dụ được 0,259, và hơn ở cả năm seed. Với encoder của bài tập ở lúc khởi tạo, 256 cặp chia thành 16 micro-batch cho gradient có cosine 0,86–0,90 với gradient của cả batch: một hướng khác, không phải nhiễu làm tròn.

Vậy làm sao có $B$ lớn khi GPU chỉ giữ nổi đồ thị của vài chục cặp? **GradCache** (Gao và cộng sự, 2021) dựa vào quy tắc chuỗi: loss phụ thuộc tham số chỉ qua các vector $v$, nên

$$\frac{\partial L}{\partial \theta} = \sum_{k} \frac{\partial L}{\partial v_k}\,\frac{\partial v_k}{\partial \theta}.$$

Thừa số đầu chỉ cần các vector, thừa số sau tính được theo từng khối. Vì vậy GradCache làm ba bước:

1. Mã hóa cả batch theo từng khối nhỏ, **không** giữ đồ thị. Chỉ các vector ở lại: 512 vector FP32 1 024 chiều là 2 MiB.
2. Tính loss trên mọi vector và gradient theo từng vector, $g_k = \partial L/\partial v_k$. Encoder không tham gia.
3. Mã hóa lại từng khối, lần này có đồ thị, và gọi `v.backward(g)` với phần gradient của khối. Đồ thị của khối được giải phóng trước khối sau.

Kết quả là **đúng** gradient của batch lớn: trên 256 cặp chia khối 16, sai số tương đối dưới $10^{-15}$ ở FP64 và $3 \times 10^{-7}$ ở FP32. Giá là một lượt forward thêm; bài báo đo thời gian chạy tăng khoảng 20 %. Họ tái lập DPR, vốn dùng tám GPU, trên một GPU RTX 2080 Ti: top-20 trên tập kiểm tra là 79,3, so với 77,2 của gradient accumulation và 78,4 của DPR. Điều kiện: hai lượt forward phải giống nhau, nên với dropout phải khôi phục trạng thái bộ sinh số ngẫu nhiên. sentence-transformers có sẵn nó dưới tên `CachedMultipleNegativesRankingLoss`.

:::question large-batch

## Mẫu âm khó

Mẫu âm rút ngẫu nhiên phần lớn quá dễ: một đoạn về HNSW và một câu hỏi về git không có gì để nhầm. **Mẫu âm khó** (hard negative) là tài liệu có vẻ đúng nhưng không đúng, tìm bằng cách chạy một hệ truy hồi rồi lấy các tài liệu đứng đầu mà không liên quan. Nguồn có thể là BM25, hay chính mô hình đang huấn luyện (phải tìm lại khi mô hình thay đổi); bước này gọi là **đào** mẫu âm (hard negative mining).

Trong batch, mẫu âm khó của mỗi query được nối vào danh sách ứng viên, nên mọi query khác cũng dùng nó: $C = 2B$. Với DPR, thêm một mẫu âm BM25 nâng top-20 (tập phát triển) từ 70,8 lên 77,3 ở batch 32; thêm cái thứ hai không giúp (76,4).

Trên kho của ta, một mẫu âm BM25 mỗi query cho 0,250 so với 0,249 ở $B = 64$ (600 bước), và 0,266 so với 0,261 ở $B = 256$ (150 bước): không phân biệt được với dao động của seed. Encoder này chỉ lấy trung bình các từ, và tập huấn luyện nhỏ; thí nghiệm không nói gì về mô hình lớn. Đừng chép một kỹ thuật vì nó thắng ở bài báo; hãy đo nó trên dữ liệu của mình.

Mẫu âm khó có một rủi ro riêng: tài liệu đứng đầu mà không có nhãn có thể **là** đáp án. RocketQA (Qu và cộng sự, 2021) xem tay các đoạn không nhãn mà mô hình dense của họ xếp đầu cho 100 câu hỏi của MS MARCO, nơi mỗi câu hỏi trung bình chỉ có 1,1 đoạn được gán nhãn trong 8,8 triệu, và thấy khoảng 70 % là đúng hoặc rất liên quan. Họ dùng cross-encoder để lọc bỏ chúng trước khi huấn luyện.

:::question hard-negative-risk

### Hai chi tiết khi dùng mô hình có sẵn

Nhiều mô hình được huấn luyện với tiền tố riêng cho hai phía, như `query: ` và `passage: ` của E5; quên tiền tố thì query nằm ngoài phân phối huấn luyện và chất lượng có thể giảm mà không có thông báo lỗi nào. Và một số mô hình được huấn luyện theo kiểu **Matryoshka** (Kusupati và cộng sự, 2022): loss được cộng trên vài tiền tố của vector (64, 128, 256… chiều đầu), nên có thể cắt vector cho ngắn, **chuẩn hóa lại**, rồi dùng. Với mô hình không được huấn luyện như vậy, hãy giảm chiều bằng PCA (mục 4.4, bài 2).

## Đánh giá một ranking

Với tập tài liệu liên quan $R$ của một query và ranking $r_1, r_2, \dots$:

- **recall@k** $= |\{r_1..r_k\} \cap R| / |R|$: phần tài liệu liên quan tìm thấy. Là chỉ số của tầng truy hồi, vì tầng sau không cứu được thứ đã mất. **precision@k** chia cho $k$.
- **MRR@k**: trung bình của $1/\text{hạng}$ của tài liệu liên quan **đầu tiên**, 0 nếu không có trong $k$. Hợp khi chỉ cần một đáp án.
- **nDCG@k**: thưởng mọi tài liệu liên quan, giảm dần theo hạng, và chia cho điểm của ranking tốt nhất có thể:

$$\text{DCG@}k = \sum_{i=1}^{k} \frac{g(r_i)}{\log_2(i + 1)}, \qquad \text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}.$$

IDCG@k là DCG@k của ranking lý tưởng, xếp mọi tài liệu liên quan theo $g$ giảm dần. $g$ là mức liên quan (0/1 hay nhiều mức). Một số tài liệu dùng $2^g - 1$ thay cho $g$; hai bản trùng nhau khi $g \in \{0, 1\}$.

Ví dụ: $R = \{a, b\}$, ranking $x, a, y, b$. recall@3 = 1/2. Reciprocal rank = 1/2. DCG@4 $= 1/\log_2 3 + 1/\log_2 5 = 0{,}631 + 0{,}431 = 1{,}062$; lý tưởng là $1 + 0{,}631 = 1{,}631$; nDCG@4 = 0,651.

:::question metric-trace

**Nhãn thiếu.** Tài liệu không có nhãn được tính là không liên quan. Nếu nhãn được gom từ kết quả của BM25, một hệ dense tìm ra đáp án tốt mà BM25 bỏ sót sẽ bị trừ điểm oan. Khi hai hệ gần nhau, hãy đọc tay các query mà chúng khác nhau.

**So hai hệ.** Query khó thì khó với cả hai, nên lấy hiệu trên từng query rồi tính khoảng tin cậy của trung bình hiệu (**khoảng cặp**, mục 3.3, bài 1). Các query của cùng một bài học không độc lập; khi có cụm như vậy, bootstrap theo cụm. Mọi khoảng dưới đây lấy mẫu lại 20 bài học kiểm tra; 20 cụm là ít (mục 3.3, bài 1), nên hãy đọc các khoảng sát 0 một cách dè dặt.

## Kết quả: BM25 thắng trên kho này

Mọi hệ thống, trên 288 query kiểm tra. Mô hình MiniLM là `paraphrase-multilingual-MiniLM-L12-v2` (384 chiều), dùng thẳng hoặc fine-tune 6 lớp cuối bằng InfoNCE trên 846 query huấn luyện (ba seed).

| Hệ thống | recall@10 | recall@50 | MRR@10 | nDCG@10 | Hiệu nDCG@10 với BM25 (khoảng 95 %) |
|---|---|---|---|---|---|
| BM25 | 0,468 | 0,633 | 0,573 | 0,427 | |
| MiniLM, dùng thẳng | 0,258 | 0,424 | 0,316 | 0,217 | −0,211 (−0,253 tới −0,168) |
| MiniLM, fine-tune | 0,299 | 0,513 | 0,352 | 0,255 (0,253–0,257) | −0,173 (−0,213 tới −0,132) |
| Encoder nhỏ từ đầu ($B = 256$, $\tau = 0{,}1$, năm seed) | 0,303 | 0,541 | 0,344 | 0,246 (0,230–0,256) | −0,181 (−0,215 tới −0,149) |

Trên kho này, BM25 hơn cả ba mô hình dense đã thử, với khoảng cách lớn hơn nhiều so với sai số. **Không mô hình nào trong bảng được huấn luyện cho truy hồi ở quy mô lớn**, nên bảng không nói gì về những mô hình như vậy.

So sánh có công bằng không? BM25 dùng tham số mặc định, còn cấu hình của các mô hình dense được chọn trên validation. Các mô hình dense chịu vài bất lợi về đầu vào, nên hãy bắt BM25 chịu đúng những bất lợi đó:

| BM25 với bất lợi của mô hình dense | nDCG@10 |
|---|---|
| Không bất lợi | 0,427 |
| Tài liệu cắt còn 128 token, như MiniLM | 0,382 |
| Mảnh từ (subword) của MiniLM thay cho từ | 0,376 |
| Từ vựng của encoder nhỏ, từ hiếm dùng chung 64 id | 0,406 |

Mỗi bất lợi, tính riêng, giải thích chưa tới một phần ba khoảng cách tới 0,255 của mô hình dense tốt nhất. Phần còn lại có thể đến từ mô hình và dữ liệu:

- Người viết câu quiz vừa viết xong bài, nên dùng lại đúng thuật ngữ của nó. DPR ghi nhận cùng hiện tượng: trên SQuAD, nơi người viết câu hỏi đã đọc đoạn văn, BM25 hơn mô hình của họ (top-20 là 68,8 so với 63,2); trên Natural Questions, câu hỏi thật của người dùng, DPR hơn hẳn (78,4 so với 59,1).
- Tập huấn luyện có 846 query, và các bài kiểm tra nói về chủ đề mới: 4,6 % số từ trong query kiểm tra không có embedding riêng ở encoder nhỏ.
- Chia query làm ba nhóm theo phần từ (tính theo idf) có mặt trong tài liệu liên quan: MiniLM fine-tune kém BM25 0,072 ở nhóm trùng ít nhất (0,130 so với 0,202), và 0,245 ở nhóm trùng nhiều nhất. Trùng từ giải thích một phần khoảng cách, không phải tất cả: ngay ở nhóm đầu dense vẫn chưa thắng.
- MiniLM được huấn luyện cho các câu diễn đạt lại nhau (paraphrase), không phải cho câu hỏi và đoạn văn có công thức, code. Đây là một giả thuyết hợp lý, chưa được kiểm tra riêng.

BEIR (Thakur và cộng sự, 2021) đo mười hệ truy hồi trên 18 bộ dữ liệu và thấy BM25 là một mốc vững, còn mô hình dense dùng ngoài miền huấn luyện thường kém các cách khác. Từ đó mô hình đã tiến: E5 (Wang và cộng sự, 2022) báo cáo là mô hình đầu tiên vượt BM25 trên BEIR mà không dùng dữ liệu có nhãn, trung bình 1,2 điểm nDCG@10 với bản base. Chính bài đó vẫn trả lời "chưa" cho câu hỏi đã bỏ được BM25 hay chưa, và kể ra các miền hiếm, tài liệu dài và truy vấn cần khớp đúng từ. Vì vậy mọi báo cáo truy hồi cần một dòng BM25.

## Gộp hai hệ

BM25 và dense sai ở những chỗ khác nhau, nên các hệ thống thật hay gộp cả hai (**hybrid search**). Gộp top-50 của BM25 với top-50 của MiniLM fine-tune thì được 69,6 % tài liệu liên quan (tối đa 100 ứng viên), so với 63,3 % của riêng BM25. Điểm của chúng không cùng thang, nên cách gộp phổ biến nhất bỏ điểm và chỉ dùng hạng. **Reciprocal rank fusion** (Cormack và cộng sự, 2009):

$$\text{RRF}(c) = \sum_{\text{hệ } h} \frac{1}{60 + \text{hạng}_h(c)}.$$

Hằng số 60 được chọn trong một thử nghiệm nhỏ rồi giữ nguyên; tác giả ghi rằng nó gần tối ưu nhưng không then chốt. Vì $1/61$ và $1/70$ chỉ chênh 15 %, RRF ưu tiên tài liệu mà **cả hai** hệ cùng thấy.

:::question rrf-trace

Điểm yếu của RRF là coi hai hệ đáng tin như nhau. Cách khác giữ lại điểm: chuẩn hóa điểm của mỗi hệ theo từng query (trừ trung bình, chia độ lệch chuẩn), rồi cộng với trọng số $w$ cho dense, chọn $w$ trên validation. nDCG@10 trên tập kiểm tra và hiệu với BM25 (0,427):

| Dense dùng để gộp | RRF | Cộng điểm, $w$ chọn trên validation |
|---|---|---|
| MiniLM, dùng thẳng | 0,360; −0,068 (−0,097 tới −0,040) | $w = 0{,}4$: 0,437; +0,010 (−0,001 tới 0,020) |
| MiniLM, fine-tune | 0,392; −0,036 (−0,065 tới −0,008) | $w = 0{,}4$: 0,442; +0,014 (0,001 tới 0,026) |
| Encoder nhỏ từ đầu | 0,356; −0,072 (−0,091 tới −0,053) | $w = 0{,}05$: 0,430; +0,003 (0,001 tới 0,005) |

RRF với một hệ yếu làm kết quả **tệ đi** rõ rệt ở cả ba dòng. Cộng điểm có trọng số thì không hại, và lợi nhỏ. "Hybrid search luôn tốt hơn" là một giả thuyết phải đo trên kho của mình. RRF vẫn là lựa chọn hợp lý khi hai hệ ngang nhau hay khi không có nhãn để chỉnh $w$.

## Truy hồi rồi xếp hạng lại

Tầng sau chỉ sắp lại $k$ ứng viên của tầng trước (mục 8.9, bài 1). Trước khi làm reranker, hãy tính **trần** của nó: nếu một reranker hoàn hảo xếp mọi tài liệu liên quan lên đầu, nDCG@10 là bao nhiêu? Với ứng viên của BM25 trên tập kiểm tra:

| Cách xếp lại | $k = 10$ | $k = 20$ | $k = 50$ |
|---|---|---|---|
| Hoàn hảo (trần) | 0,538 | 0,607 | 0,698 |
| Giữ nguyên thứ tự BM25 | 0,427 | 0,427 | 0,427 |
| Cosine của MiniLM fine-tune (trung bình ba seed) | 0,395 | 0,371 | 0,339 |
| Tổ hợp tuyến tính BM25 và cosine (bộ tín hiệu chọn trên validation) | không đo | không đo | 0,437 |

Trần tăng theo $k$, nhưng một reranker **kém hơn tầng trước** thì càng nhiều ứng viên càng hại. Dòng cuối là một mô hình tuyến tính trên điểm BM25 và cosine của MiniLM dùng thẳng, trọng số học bằng softmax trên 283 query validation: +0,010 (−0,004 tới 0,024) so với BM25. Bốn bộ tín hiệu đã thử cho từ +0,007 tới +0,019 trên tập kiểm tra; lấy bộ cao nhất ở đó là chọn bằng tập kiểm tra. Lợi ích, nếu có, nhỏ.

Tổ hợp đó rẻ nhưng không phải thứ người ta thường gọi là reranker. Một cross-encoder fine-tune từ MiniLM trên 846 query huấn luyện (một lần chạy, 150 bước) chỉ đạt nDCG@10 0,195 trên câu quiz khi xếp lại top-20, gần mức xếp ngẫu nhiên (0,166) và xa BM25 (0,419): nó chưa học được gì đáng kể, nên không nói gì về cross-encoder nói chung. Reranker dùng trong thực tế được huấn luyện trước trên những tập lớn như MS MARCO, và vẫn phải qua phép so với BM25.

:::warning
Khi cả hệ thống cho kết quả kém, hãy xem recall@k của tầng đầu trước. Reranker không đưa lại được tài liệu mà tầng đầu đã bỏ mất, nên huấn luyện nó thêm không chữa được lỗi đó.
:::

:::question evaluation-pitfalls

## Những lỗi thường gặp

- **Sai tokenizer mà không báo lỗi.** Trong transformers 5.27.1, `AutoTokenizer` nạp cho MiniLM ở trên một `BertTokenizer` bỏ dấu tiếng Việt và đổi một phần tư số token của kho thành `<unk>`; nDCG@10 trên câu quiz tụt từ 0,234 xuống 0,059. Luôn in thử vài chuỗi token, và luôn so với BM25: kém BM25 bảy lần là dấu hiệu của lỗi, không chỉ của mô hình yếu. Cấu hình của mô hình không ghi lớp tokenizer và khai `model_type` là `bert`; `PreTrainedTokenizerFast.from_pretrained` trên cùng thư mục cho token đúng.
- **Quên mask padding** khi pooling (mục 8.9, bài 1), hay quên chuẩn hóa ở một phía.
- **Cắt cụt âm thầm.** Mô hình chỉ đọc số token tối đa của nó; phần sau của tài liệu dài không ảnh hưởng gì tới vector. MiniLM ở trên đọc 128 token, và 66 % đoạn văn dài hơn thế. Ở đây đó không phải lý do nó thua: đọc 256 token chỉ đưa nDCG@10 trên câu quiz từ 0,234 lên 0,237.
- **Rò rỉ qua cách chia.** Các query của cùng một mục phải ở cùng một phía, vì chúng trỏ tới cùng các đoạn. Kiến trúc nhỏ ở trên ($B = 256$, $\tau = 0{,}1$) đạt nDCG@10 0,917 trên câu quiz đã huấn luyện và 0,282 trên câu quiz kiểm tra: query kiểm tra nào lọt vào tập huấn luyện sẽ kéo điểm về phía con số đầu.
- **So embedding của hai phiên bản mô hình.** Hai không gian không liên quan với nhau; đổi mô hình là phải mã hóa lại cả kho.

## Bài tập

Phần cần viết trong `retriever.py`:

- `build_bm25`, `bm25_scores`, `rank_documents`: BM25 của Lucene trên inverted index.
- `recall_at_k`, `reciprocal_rank`, `ndcg_at_k`, `reciprocal_rank_fusion`.
- `info_nce`, `symmetric_info_nce`: có mask cho tài liệu liên quan khác và có mẫu âm khó.
- `mine_hard_negatives`, `sample_batch`, `grad_cache_backward`, `train_retriever`.

Dữ liệu huấn luyện là một kho đồng nghĩa tổng hợp: query viết phần lớn khái niệm bằng từ khác với tài liệu, tình huống ngược với kho ở trên. Ở đó một mô hình 48 chiều hơn hẳn BM25.

Test kiểm tra BM25 so với công thức viết lại độc lập ở nhiều $k_1$, $b$, các chỉ số trên ví dụ tính tay và mức liên quan nhiều bậc, cách xử lý hòa, loss so với một bản viết bằng vòng lặp, gradient theo xác suất softmax, tài liệu bị loại không nhận gradient, thứ tự rút số của `sample_batch`, GradCache bằng batch đầy đủ ở nhiều cỡ khối và giải phóng đồ thị của mỗi khối trước khi dựng khối sau, vòng huấn luyện so với bản tham chiếu, các trường hợp `ValueError`, và mô hình huấn luyện xong có recall@10 trên query mới hơn BM25 ít nhất 0,15.

:::exercise contrastive-retriever

## Tóm tắt

- Mọi báo cáo truy hồi cần một dòng BM25. Trên kho này nó hơn cả ba mô hình dense đã thử, vốn không được huấn luyện cho truy hồi ở quy mô lớn.
- Với InfoNCE, batch là một phần của loss: gradient accumulation không thêm mẫu âm, GradCache thì cho đúng gradient của batch lớn.
- Tài liệu không có nhãn có thể vẫn đúng. Điều đó ảnh hưởng cả mẫu âm khó lẫn điểm đánh giá. So hai hệ bằng khoảng của hiệu trên từng query.
- Gộp với một hệ yếu bằng RRF có thể làm kết quả tệ đi, và reranker không cứu được tài liệu tầng đầu đã bỏ mất: xem recall@k trước.
- Bài 2 tìm nhanh trên các vector này; mục 10.2 đưa kết quả vào prompt.
