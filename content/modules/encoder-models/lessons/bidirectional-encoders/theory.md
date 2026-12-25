# Encoder hai chiều

Mục 8.3–8.6, bài 2 mở đầu bằng một nhận xét: attention mà mọi token nhìn được mọi token là attention của **encoder**, còn mô hình sinh văn bản cần mask nhân quả. Mục 8.7 đi theo nhánh thứ hai. Bài này đi theo nhánh thứ nhất: **encoder-only Transformer**, với BERT (Devlin và cộng sự, 2019) là đại diện.

Encoder không sinh văn bản. Nó biến một chuỗi thành một vector cho mỗi token, mỗi vector đã nhìn cả hai phía. Đó là thứ cần cho phân loại, gán nhãn từng token, và nhất là cho tìm kiếm: mô hình embedding và reranker trong một hệ RAG thường là encoder. Bài này dựng encoder, mục tiêu huấn luyện MLM và lý do của từng chi tiết trong đó, cách lấy một vector cho cả chuỗi, và hai cách dùng encoder để so một query với tài liệu, nền cho mục 10.1.

## Encoder-only Transformer

Khối của encoder giống khối decoder của mục 8.2: attention, MLP, residual, chuẩn hóa. Khác biệt cốt lõi là mask: attention hai chiều, không có thành phần nhân quả, chỉ che các key là **padding**. Trạng thái ở vị trí $t$ vì vậy phụ thuộc cả các token sau $t$, nên encoder không sinh được văn bản từ trái sang phải, và đổi một token cuối chuỗi làm đổi trạng thái của mọi token.

BERT đi kèm ba quy ước về đầu vào:

- **[CLS]** ở đầu mọi chuỗi và **[SEP]** sau mỗi đoạn. Một cặp câu là `[CLS] A [SEP] B [SEP]`.
- **Embedding đoạn** (segment, `token_type_ids`): một bảng 2 hàng, hàng 0 cộng vào các token của đoạn A (kể cả [CLS] và [SEP] đầu tiên), hàng 1 cho đoạn B. Cặp đoạn và [CLS] có mặt vì BERT gốc huấn luyện thêm một mục tiêu thứ hai, **next sentence prediction** (NSP): một đầu phân loại trên [CLS] đoán đoạn B có thật sự đi sau A hay không (50 % là thật).
- **Vị trí học được**: bảng 512 hàng như `wpe` của GPT-2 (mục 8.1, bài 1). Đệm bên phải, nên token thật luôn ở vị trí $0, 1, 2, \dots$

Theo `BertEmbeddings` của transformers 5.27.1, ba embedding được cộng lại rồi qua một LayerNorm. Các lớp của BERT là **post-LN**: `LayerNorm(x + attn(x))` rồi `LayerNorm(x + mlp(x))`, kiểu mà mục 5.2, bài 2 so với pre-LN. Bài tập dùng đúng bố cục này.

Đếm trên `BertModel` dựng từ `BertConfig` mặc định ($V = 30\,522$, $d = 768$, $L = 12$, 12 head, $d_\text{ff} = 3\,072$, 512 vị trí, 2 loại đoạn), không tải trọng số:

| Phần | Tham số |
|---|---|
| Embedding token, vị trí, đoạn và LayerNorm | 23 837 184 |
| Một lớp (có bias, hai LayerNorm) | 7 087 872 |
| 12 lớp | 85 054 464 |
| Pooler (Linear $d \to d$ và tanh) | 590 592 |
| Tổng | 109 482 240 |

Một lớp BERT-base có đúng số tham số của một lớp GPT-2 bản nhỏ (mục 8.7, bài 1): cùng $d$, cùng MLP $4d$, cùng bias. Hai mô hình khác nhau ở mask và mục tiêu huấn luyện, không ở khối.

:::question encoder-vs-decoder

:::question bert-params

## Masked language modeling

Mục tiêu token kế tiếp không dùng được cho encoder: nếu mọi token nhìn mọi token, dự đoán $x_{t+1}$ từ trạng thái ở $t$ chỉ là chép lại token đã thấy. BERT thay bằng **masked language modeling** (MLM): làm hỏng một phần đầu vào, rồi bắt mô hình đoán lại token gốc ở những chỗ bị làm hỏng, nhìn cả hai phía.

Quy trình của bài báo, cũng là mặc định của `DataCollatorForLanguageModeling` trong transformers 5.27.1 (`mlm_probability=0.15`, `mask_replace_prob=0.8`, `random_replace_prob=0.1`):

1. Chọn 15 % vị trí, trừ token đặc biệt ([CLS], [SEP], padding).
2. Trong các vị trí được chọn: 80 % thay bằng **[MASK]**, 10 % thay bằng một token ngẫu nhiên, 10 % giữ nguyên.
3. Loss là cross-entropy giữa dự đoán và token **gốc**, chỉ ở các vị trí được chọn. Mọi vị trí khác có nhãn $-100$, giá trị mà `F.cross_entropy` bỏ qua (mục 8.7, bài 1).

$$\mathcal{L}_\text{MLM} = -\frac{1}{|\mathcal{S}|}\sum_{t \in \mathcal{S}} \log p_\theta\big(x_t \mid \tilde{x}\big),$$

với $\mathcal{S}$ là tập vị trí được chọn và $\tilde{x}$ là đầu vào đã làm hỏng.

Hai cài đặt khác nhau ở bước 1. `torch_mask_tokens` của transformers rút một phép Bernoulli cho **từng** vị trí, nên số vị trí được chọn của một chuỗi là ngẫu nhiên; `create_pretraining_data.py` của BERT gốc chọn đúng $\min(\text{max\_predictions\_per\_seq},\ \max(1, \text{round}(0{,}15\,n)))$ vị trí trong danh sách đã xáo. Ở bước 2, transformers rút thêm hai phép Bernoulli: $0{,}8$ cho [MASK], rồi $0{,}1/(1 - 0{,}8) = 0{,}5$ cho nhánh ngẫu nhiên trong phần còn lại; token ngẫu nhiên lấy đều trong cả từ vựng, nên có thể trùng chính token gốc hay một token đặc biệt. Bài tập theo đúng thứ tự rút đó với một `torch.Generator` riêng, nên kết quả tái lập được và so được với transformers.

:::question mlm-procedure

**Vì sao không thay hết bằng [MASK].** Token [MASK] chỉ có lúc huấn luyện. Khi fine-tune hay khi dùng làm embedding, đầu vào là văn bản sạch, và mô hình chưa từng được dạy phải xuất gì ở một vị trí có token thật. Bài báo BERT gọi đó là khoảng cách (mismatch) giữa pre-training và fine-tuning; 10 % giữ nguyên buộc mô hình dự đoán đúng cả ở token không bị sửa, 10 % ngẫu nhiên khiến nó không thể tin đầu vào ở bất kỳ vị trí nào.

Đo được hiện tượng này trên một mô hình nhỏ. Bài này huấn luyện ba biến thể của cùng một mô hình trên kho byte của mục 7.2 (cùng ảnh chụp và cách chia file như mục 8.7, bài 2): $d = 128$, 4 lớp, 4 head, $d_\text{ff} = 512$, khối của bài tập, cửa sổ 128 byte, batch 32, 2 000 bước AdamW (learning rate $10^{-3}$, warmup 100 bước), ba seed.

Ba biến thể là MLM với 80/10/10, MLM chỉ thay bằng [MASK], và cùng mô hình với mask nhân quả huấn luyện bằng token kế tiếp (dùng ở phần sau). Hai bản MLM được đánh giá trên 200 cửa sổ cố định của tập validation (25 600 byte), che bằng 80/10/10 với một seed cố định.

Trong 25 600 byte đó có 3 854 vị trí được chọn (15,05 %): 3 077 thành [MASK], 374 thành một byte khác, 403 giữ nguyên (gồm cả các lần token ngẫu nhiên trùng token gốc). Mỗi ô là khoảng từ seed thấp nhất tới cao nhất:

| Đo trên validation | 80/10/10 | chỉ [MASK] (100 %) |
|---|---|---|
| Văn bản sạch, không che: argmax trùng chính byte đầu vào | 95,8–96,2 % | 11,9–36,5 % |
| Vị trí giữ nguyên: đoán đúng byte | 94,3–95,3 % | 11,4–29,0 % |
| Vị trí [MASK]: đoán đúng byte gốc | 50,5–57,4 % | 16,7–50,0 % |
| Vị trí bị thay ngẫu nhiên: đoán đúng byte gốc | 39,8–46,8 % | 18,4–36,6 % |
| Vị trí bị thay ngẫu nhiên: chép lại byte sai | 6,1–10,2 % | 0–0,8 % |

Hai hàng đầu là khoảng cách mà bài báo nói tới, và nó ổn định qua cả ba seed: mô hình chỉ thấy [MASK] khi huấn luyện học rất ít về những vị trí có token thật, nên khi nhận văn bản sạch, đúng điều kiện của fine-tune và của embedding, đầu ra ở phần lớn vị trí không mang thông tin về chính token ở đó.

Hai hàng cuối cho thấy vai trò của nhánh ngẫu nhiên: mô hình 80/10/10 sửa byte sai về byte gốc nhiều gấp 4–8 lần số lần chép lại nó. Hàng [MASK] chênh nhiều giữa các seed (một seed của bản chỉ [MASK] gần như không học được), nên không nên đọc nó như một kết luận.

:::question why-801010

## MLM nhận ít tín hiệu hơn mỗi bước

Với mục tiêu token kế tiếp, mọi vị trí trừ vị trí cuối là một mục tiêu. Với MLM chỉ 15 %. Trong thí nghiệm trên, một bước của mô hình nhân quả có $32 \cdot 127 = 4\,064$ mục tiêu, một bước MLM trung bình 613–615 (kỳ vọng $0{,}15 \cdot 4\,096 = 614{,}4$): chỉ bằng khoảng 1/6,6, với cùng compute cho forward và backward, vì forward vẫn chạy trên đủ 128 vị trí. Đây là lý do ELECTRA (Clark và cộng sự, 2020) thay MLM bằng một mục tiêu có loss ở mọi vị trí: một mô hình nhỏ sinh token thay thế, encoder chính phân loại từng token là gốc hay bị thay.

Hai con số loss không so được với nhau. Sau cùng 2 000 bước, mô hình nhân quả đạt 2,00–2,02 bit mỗi byte trên validation, mô hình MLM 2,07–2,54 bit mỗi byte được chọn, chênh nhiều giữa các seed. Không thể đọc đó là "nhân quả tốt hơn": hai mô hình giải hai bài toán khác nhau. MLM đoán một byte khi thấy cả hai phía nhưng khoảng 13,5 % đầu vào đã bị làm hỏng (15 % được chọn, một phần mười trong đó giữ nguyên), mô hình nhân quả đoán byte kế tiếp chỉ từ quá khứ nhưng nhận gấp 6,6 lần số mục tiêu mỗi bước.

Loss MLM vì vậy không phải perplexity của một mô hình ngôn ngữ, và một encoder có loss MLM thấp vẫn không sinh được văn bản. Muốn so hai mô hình MLM với nhau thì phải dùng cùng quy trình che và cùng mask đánh giá.

RoBERTa (Liu và cộng sự, 2019) giữ MLM nhưng sửa cách huấn luyện: che lại mỗi lần đưa một chuỗi vào (dynamic masking) thay vì che một lần khi chuẩn bị dữ liệu, bỏ mục tiêu dự đoán câu kế tiếp của BERT, huấn luyện lâu hơn trên nhiều dữ liệu hơn. Bài tập che động mà không cần làm gì thêm: `mask_tokens` được gọi trên mỗi batch với cùng một Generator, nên mỗi lần một chuỗi quay lại nó bị che ở chỗ khác.

:::question signals

## Một vector cho cả chuỗi: pooling

Encoder trả $n$ vector; phân loại hay tìm kiếm cần một. Ba cách phổ biến:

- **[CLS] pooling**: lấy trạng thái ở vị trí 0. `BertPooler` của transformers cho nó qua một Linear $d \to d$ rồi tanh. [CLS] không mang nghĩa của câu tự thân: ở BERT gốc nó chỉ được huấn luyện cho NSP, và Sentence-BERT báo cáo rằng vector [CLS] của BERT chưa fine-tune cho kết quả kém trên các bộ đo độ tương đồng ngữ nghĩa; nó hữu ích sau khi được huấn luyện cho một nhiệm vụ (phân loại, cross-encoder).
- **Mean pooling**: trung bình các vector ở **token thật**, $\bar h = \sum_t m_t h_t / \sum_t m_t$ với $m_t \in \{0, 1\}$ là attention mask. Mặc định của Sentence-BERT (Reimers và Gurevych, 2019).
- **Last-token pooling**: trạng thái ở token thật cuối cùng. Dùng cho các mô hình embedding dựng từ decoder nhân quả, vì chỉ vị trí cuối có attention tới cả chuỗi. Với batch đệm bên trái thì đó là cột cuối, với đệm bên phải thì phải tìm chỉ số của token thật cuối ở từng hàng.

Lỗi hay gặp nhất là lấy trung bình cả padding (`hidden.mean(1)`). Kết quả khi đó phụ thuộc vào việc câu được ghép batch với câu nào. Đo trên encoder của bài tập ($d = 128$, 4 lớp, khởi tạo BERT, chưa huấn luyện), 50 đoạn 32 byte của tập validation, ba seed: vector của cùng một đoạn khi chạy một mình và khi chạy trong batch có thêm $p$ ô đệm bên phải:

| Ô đệm $p$ | Có mask: chênh lớn nhất (FP32) | Không mask: cosine trung bình (thấp nhất) |
|---|---|---|
| 8 | 0 | 0,980 (0,976) |
| 32 | 0 | 0,894 (0,867) |
| 96 | 0 | 0,798 (0,759) |

Có mask thì kết quả trùng từng bit trên máy đo, vì key bị che nhận trọng số đúng 0 sau softmax; trên máy khác có thể chênh ở mức sai số làm tròn. Không mask thì một query sẽ gần một tài liệu hay không còn tùy độ dài của tài liệu khác trong cùng batch, và không test nào chạy từng câu một bắt được lỗi này.

:::question pooling

## Bi-encoder và cross-encoder

Có hai cách dùng encoder để chấm độ liên quan giữa một query $q$ và một tài liệu $c$:

- **Bi-encoder**: nhúng riêng, $s(q, c) = \cos(f(q), f(c))$, hay tích vô hướng $f(q) \cdot f(c)$; với vector đã chuẩn hóa về độ dài 1 thì hai thứ là một. Vector của tài liệu không phụ thuộc query, nên nhúng **một lần** cả kho, lưu lại, và mỗi query chỉ tốn một forward cộng $M$ tích vô hướng ($M$ là số tài liệu trong kho), hay ít hơn nhiều với chỉ mục ANN (mục 10.1, bài 2).
- **Cross-encoder**: đưa cả cặp vào một forward, `[CLS] q [SEP] c [SEP]` với embedding đoạn 0 rồi 1, điểm là một đầu tuyến tính trên vector [CLS] (ở `BertForSequenceClassification` là sau `BertPooler`; bài tập dùng thẳng trạng thái [CLS]). Attention đi qua lại giữa hai văn bản ở mọi lớp nên thường chính xác hơn, nhưng không gì tính trước được: mỗi cặp một forward.

Sentence-BERT nêu con số: tìm cặp câu giống nhau nhất trong 10 000 câu bằng cross-encoder cần $10\,000 \cdot 9\,999 / 2 = 49\,995\,000$ lượt forward; bi-encoder cần 10 000 lượt forward và một phép nhân ma trận.

Thực tế dùng cả hai, theo hai tầng: bi-encoder lấy $k$ ứng viên (vài chục tới vài trăm) từ cả kho, cross-encoder (**reranker**) chấm lại $k$ cặp đó. Với $M$ tài liệu, $Q$ query và $k$ ứng viên mỗi query: $M$ lượt nhúng làm một lần, $Q$ lượt nhúng query, $Qk$ lượt cross-encoder; so với $QM$ lượt nếu chấm cả kho bằng cross-encoder. Một chi tiết của cross-encoder: điểm không đối xứng, `[CLS] q [SEP] c [SEP]` và `[CLS] c [SEP] q [SEP]` cho hai số khác nhau, nên thứ tự cặp phải giống lúc huấn luyện.

Cả hai cần được huấn luyện cho nhiệm vụ này: một encoder MLM dùng thẳng, không fine-tune, cho vector kém cho tìm kiếm. Bi-encoder thường được huấn luyện **contrastive**: kéo cặp query–tài liệu đúng lại gần, đẩy các tài liệu khác trong batch ra xa. Mục 10.1, bài 1 dạy mục tiêu đó (InfoNCE, mẫu âm trong batch và mẫu âm khó) và cách đánh giá truy hồi; bài này chỉ cần kiến trúc và chi phí.

:::question rerank-cost

## Encoder còn thắng ở đâu

Decoder-only thay encoder ở mọi việc cần **sinh** văn bản, và một LLM đủ lớn làm được phân loại bằng cách sinh nhãn. Encoder vẫn là lựa chọn mặc định ở những việc chỉ cần **đọc**:

- **Embedding cho tìm kiếm và reranker**: một forward hai chiều mỗi văn bản, không giải mã, vector cố định kích thước.
- **Phân loại và gán nhãn từng token** (nhận dạng thực thể, kiểm duyệt nội dung, phát hiện PII trước khi gửi dữ liệu đi): mỗi token nhìn cả hai phía, mô hình vài trăm triệu tham số đủ dùng, độ trễ thấp.

Khi phục vụ, encoder đơn giản hơn decoder nhiều: không có vòng sinh, không có KV cache. vLLM 0.35.0 dùng lớp `EncoderOnlyAttention` cho BERT, với chú thích trong code "doesn't need a KV Cache", và một pooler thay cho bước lấy mẫu token. Chi phí của một request là đúng một forward trên cả chuỗi, giống prefill của một LLM.

Kiến trúc encoder vẫn được cập nhật. ModernBERT (`ModernBertConfig` mặc định của transformers 5.27.1, bản base): 22 lớp, $d = 768$, ngữ cảnh 8 192 token với RoPE thay cho bảng vị trí, không có embedding đoạn, chuẩn hóa không bias; cứ 3 lớp có một lớp attention toàn cục, các lớp còn lại chỉ nhìn một cửa sổ 128 token (64 mỗi phía). Đó là các thành phần của mục 8.1–8.2 ghép vào một encoder.

## Bài tập

`encoder.py` có sẵn `EncoderConfig`, các dataclass kết quả, `EncoderLayer` (post-LN như BERT, đúng), `init_bert_weights`, và `Encoder.__init__` với tên các tham số. Phần cần viết:

- `key_padding_mask`, `Encoder.forward` (ba embedding, LayerNorm, các lớp) và `Encoder.mlm_logits` (đầu MLM dùng chung ma trận với embedding token).
- `mask_tokens` đúng thứ tự rút số của transformers, `mlm_loss`.
- `cls_pool`, `mean_pool`, `last_token_pool`.
- `build_inputs`, `right_pad`, `embed` (bi-encoder), `cross_encoder_scores`, `retrieve_then_rerank`.

Test kiểm tra encoder so với một bản cài đặt độc lập viết trong test từ `state_dict`, việc padding không ảnh hưởng token thật, tính hai chiều, embedding đoạn và vị trí, đầu MLM, `mask_tokens` so với cùng chuỗi phép rút viết lại trong test (kể cả trường hợp dừng sau hai phép rút), tỉ lệ 15 % và 80/10/10 trên batch lớn, token đặc biệt không bao giờ bị chọn, không sửa dữ liệu vào, loss chỉ trên vị trí được chọn và loss ban đầu gần $\ln V$, ba cách pooling với đệm trái và phải, định dạng cặp câu, số lượt forward của bi-encoder, cross-encoder và truy hồi rồi xếp hạng lại, và cách xử lý điểm bằng nhau.

:::exercise bert-encoder

## Tóm tắt

- Ở encoder mỗi token nhìn cả hai phía, nên nó hợp với việc đọc (embedding, phân loại, gán nhãn), không sinh được văn bản từ trái sang phải.
- MLM giữ lại một phần token gốc và thay một phần bằng token ngẫu nhiên vì lúc dùng thật không có [MASK]. Nó chỉ có mục tiêu ở 15 % vị trí, và loss của nó không so được với loss token kế tiếp.
- Khi pooling, chỉ lấy trung bình trên token thật; tính cả padding thì vector của một câu đổi theo batch.
- Bi-encoder nhúng trước được cả kho, cross-encoder thường chính xác hơn nhưng mỗi cặp một forward: lấy ứng viên bằng cái trước, xếp hạng lại bằng cái sau.
- Mục 10.1, bài 1 huấn luyện encoder cho tìm kiếm.
