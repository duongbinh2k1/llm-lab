# Encoder-decoder và cross-attention

Bài 1 dựng một encoder: đọc cả chuỗi theo hai chiều, trả về một vector cho mỗi token, không sinh được văn bản. Mục 8.7 dựng một decoder: đọc từ trái sang phải, sinh từng token. Transformer gốc ghép cả hai: một **encoder** đọc chuỗi nguồn (câu tiếng Anh, khung âm thanh), một **decoder** sinh chuỗi đích và ở mỗi lớp nhìn vào kết quả của encoder qua **cross-attention**.

Kiến trúc này vẫn chạy trong các hệ thật, rõ nhất là nhận dạng giọng nói với Whisper. Với một kỹ sư phục vụ mô hình, điểm đáng học là nó có **hai** loại cache với vòng đời khác nhau: cache của cross-attention tính một lần cho mỗi request rồi đứng yên, cache của self-attention lớn dần theo từng token như ở mục 8.3–8.6, bài 4. Bài này dựng kiến trúc, mục tiêu huấn luyện span corruption của T5, rồi tính hai cache đó và chi phí của chúng trên một config thật.

## Ba khối con của một lớp decoder

Transformer gốc (Vaswani và cộng sự, 2017) có 6 lớp encoder và 6 lớp decoder ở bản base, $d = 512$, 8 head, $d_\text{ff} = 2\,048$. Lớp encoder là khối của bài 1: attention hai chiều và MLP. Lớp decoder có **ba** khối con, mỗi khối có residual và chuẩn hóa:

1. **Self-attention nhân quả** trên các token đích đã có, như một decoder-only (mục 8.3–8.6, bài 2).
2. **Cross-attention**: query từ decoder, key và value từ đầu ra của encoder.
3. **MLP**.

Gọi $H \in \mathbb{R}^{n_\text{enc} \times d}$ là đầu ra lớp cuối của encoder và $Y \in \mathbb{R}^{n_\text{dec} \times d}$ là trạng thái của decoder sau chuẩn hóa. Cross-attention của một head là phép SDPA của mục 8.3–8.6, bài 1 với số query khác số key:

$$\text{CrossAttn}(Y, H) = \text{softmax}\!\Big(\frac{(Y W_Q)(H W_K)^\top}{\sqrt{d_{head}}} + M\Big)\, H W_V.$$

Ma trận điểm có kích thước $n_\text{dec} \times n_\text{enc}$: mỗi vị trí đích nhìn **mọi** vị trí nguồn. Mask $M$ chỉ che padding của chuỗi nguồn, không có thành phần nhân quả, vì chuỗi nguồn đã biết trọn từ đầu. Mọi lớp decoder đọc **cùng** một $H$ (đầu ra lớp cuối của encoder), nhưng mỗi lớp có $W_K, W_V$ riêng, nên mỗi lớp có cặp $K = H W_K$, $V = H W_V$ riêng.

:::question cross-shapes

## T5: một encoder-decoder cụ thể

T5 (Raffel và cộng sự, 2020) giữ khung này và đổi vài chi tiết. Theo `configuration_t5.py` của transformers 5.27.1, giá trị mặc định của `T5Config` là của t5-small: $d = 512$, 8 head với `d_kv` = 64, $d_\text{ff} = 2\,048$ với ReLU, 6 lớp encoder và 6 lớp decoder, `vocab_size` = 32 128. Đếm trên mô hình khởi tạo từ config đó (không tải trọng số):

| Phần | Tham số |
|---|---|
| Embedding dùng chung cho encoder, decoder và lớp đầu ra | 16 449 536 |
| Một lớp encoder | 3 146 752 |
| Một lớp decoder | 4 195 840 |
| Toàn mô hình | 60 506 624 |

Một lớp decoder hơn một lớp encoder đúng $1\,049\,088 = 4 \cdot 512^2 + 512$: bốn ma trận của cross-attention và một chuẩn hóa. Decoder vì vậy nặng hơn encoder khoảng một phần ba ở cùng số lớp. Lớp đầu của mỗi stack có thêm bảng bias vị trí 32 bucket × 8 head = 256 tham số, tính một lần ở lớp đó rồi dùng chung cho mọi lớp của stack; cộng thêm hai chuẩn hóa cuối ($2 \cdot 512$) là đủ 60 506 624.

Các chi tiết khác, đọc trong `modeling_t5.py`: chuẩn hóa chỉ chia cho căn trung bình bình phương, không trừ trung bình và không bias (đúng RMSNorm của mục 8.2, bài 1), đặt trước mỗi khối con (pre-norm); vị trí là bias tương đối theo bucket chỉ cộng vào điểm của **self-attention**, tính ở lớp đầu và dùng lại ở mọi lớp (mục 8.1, bài 1), cross-attention không có thông tin vị trí nào; `self.scaling = 1.0`, tức điểm không chia cho $\sqrt{d_{head}}$, vì thang đo đó đã gộp vào khởi tạo của $W_Q$.

Chuyển một checkpoint T5 sang một cài đặt attention chuẩn mà quên điều cuối thì mọi logit attention bị chia thêm cho $\sqrt{64} = 8$, softmax phẳng hơn hẳn, và không có lỗi kích thước nào báo hiệu.

:::question t5-layers

## Span corruption: mục tiêu huấn luyện của T5

BERT che từng token và dự đoán lại từng token tại chỗ (bài 1). T5 che cả **đoạn** liền nhau (span) và cho decoder viết lại các đoạn đã mất. Mỗi đoạn bị che trong đầu vào thay bằng **một** token sentinel; đích là các sentinel, mỗi cái theo sau bởi đoạn mà nó thay. Ví dụ trong bài báo:

- Văn bản: `Thank you for inviting me to your party last week.`
- Đầu vào: `Thank you <X> me to your party <Y> week.`
- Đích: `<X> for inviting <Y> last <Z>`

Quy tắc chính xác nằm trong `noise_span_to_unique_sentinel` của thư viện t5 (bản 0.9.4, `t5/data/preprocessors.py`): mỗi đoạn token liền nhau bị đánh dấu thay bằng một sentinel; hàm này áp cho đầu vào với mask nhiễu, và cho đích với **phần bù** của mask. Sentinel thứ $j$ có id `vocab_size - 1 - j`: thư viện lấy các id cuối của từ vựng.

Trong tokenizer của transformers, 100 token `<extra_id_0>`…`<extra_id_99>` nằm ở cuối từ vựng theo thứ tự ngược, nên `<extra_id_0>` có id lớn nhất, 32 099 với từ vựng 32 100 token của tokenizer T5 (ma trận embedding của mô hình được đệm lên 32 128 hàng; 28 hàng cuối không ứng với token nào). Cuối cả hai chuỗi có thêm EOS.

Mask nhiễu do `random_spans_noise_mask` tạo, với mật độ 0,15 và độ dài đoạn trung bình 3. Số lượng là tất định, chỉ vị trí là ngẫu nhiên: số token nhiễu $= \text{round}(0{,}15\,n)$, số đoạn $= \text{round}(\text{số token nhiễu}/3)$; độ dài các đoạn nhiễu và các đoạn giữ lại là hai phép chia ngẫu nhiên; các đoạn xen kẽ, **bắt đầu bằng đoạn giữ lại**. Vì cùng số đoạn mỗi loại, chuỗi luôn kết thúc bằng một đoạn nhiễu, nên đích không có sentinel cuối như `<Z>` của ví dụ trên: vẫn cùng quy tắc, chỉ khác mask.

`random_spans_helper` chọn độ dài văn bản gốc sao cho đầu vào sau khi che vừa đúng 512 token. Tính lại hàm đó: văn bản gốc 568 token, 85 token nhiễu trong 28 đoạn, đầu vào $568 - 85 + 28 + 1 = 512$ token, đích $85 + 28 + 1 = 114$ token. Decoder chỉ chạy trên 114 vị trí: đích ngắn là một lý do T5 chọn mục tiêu này thay cho việc viết lại cả câu.

:::question span-format

## Teacher forcing

Khi huấn luyện, decoder nhận chuỗi đích **đúng** dịch phải một vị trí, như mục 8.7, bài 1, chỉ khác chỗ phép dịch nằm ở đâu: `_shift_right` của T5 dựng đầu vào decoder từ `labels` bằng cách đặt token bắt đầu (`decoder_start_token_id`, ở T5 là id của pad, 0) vào cột đầu, dịch phần còn lại sang phải và thay mọi $-100$ bằng pad. Logit ở vị trí $t$ khi đó dự đoán **đúng** `labels[:, t]`, nên loss là cross-entropy thẳng trên `labels`, không dịch thêm lần nữa.

Nhờ mask nhân quả, một lần forward cho logit của mọi vị trí đích cùng lúc: encoder chạy một lần, decoder chạy một lần trên cả chuỗi đích. Mô hình luôn được cho xem tiền tố đúng, nên lúc suy luận, khi tiền tố là token chính nó sinh ra, nó gặp những trạng thái chưa từng thấy khi huấn luyện; người ta gọi đó là **exposure bias**. Decoder-only gặp đúng vấn đề này.

## Suy luận: hai cache với hai vòng đời

Sinh văn bản với encoder-decoder đi theo ba pha:

1. **Encode** chuỗi nguồn một lần: $H$.
2. Với mỗi lớp decoder $\ell$, tính $K^{(\ell)}_\text{cross} = H W_K^{(\ell)}$ và $V^{(\ell)}_\text{cross} = H W_V^{(\ell)}$ **một lần**. Chúng không phụ thuộc vào token đích nào, nên đúng cho mọi bước sau.
3. **Decode** từng token: self-attention nối $k, v$ của token mới vào cache của nó (lớn thêm một vị trí mỗi bước), cross-attention chỉ tính $q$ của token mới rồi đọc $K_\text{cross}, V_\text{cross}$ có sẵn.

Trong transformers, `T5Attention.forward` làm đúng như vậy: nó nhận một `EncoderDecoderCache` gồm `self_attention_cache` và `cross_attention_cache`; ở lần gọi đầu của mỗi lớp nó chiếu $H$ rồi đặt cờ `is_updated[layer_idx] = True`, các lần sau đọc thẳng `keys`, `values` từ cache.

Với MHA (số KV head nhân $d_{head}$ bằng $d$, mục 8.3–8.6, bài 5), cache của $L$ lớp decoder, mỗi số $b$ byte:

$$\text{cross} = 2 \cdot L \cdot n_\text{enc} \cdot d \cdot b, \qquad \text{self} = 2 \cdot L \cdot n_\text{dec} \cdot d \cdot b.$$

Cross-attention cache cố định từ bước đầu; self-attention cache lớn dần tới $n_\text{dec}$. Với GQA hay MLA, $d$ trong công thức thay bằng kích thước K/V thật (mục 8.3–8.6, bài 5).

:::question cache-size

## Ví dụ: Whisper tiny

Whisper (Radford và cộng sự, 2022) là một encoder-decoder cho giọng nói: encoder là phần âm thanh của mục 6.1, bài 2 (hai `Conv1d` trên phổ mel rồi các lớp Transformer), decoder là một mô hình văn bản. Theo `WhisperConfig` mặc định của transformers 5.27.1 (cấu hình whisper-tiny): $d = 384$, 6 head, 4 lớp encoder và 4 lớp decoder, $d_\text{ff} = 1\,536$, từ vựng 51 865, `max_source_positions` = 1 500, `max_target_positions` = 448.

$n_\text{enc}$ của Whisper **luôn** là 1 500. `WhisperFeatureExtractor` mặc định cắt hoặc đệm âm thanh thành 30 giây (`chunk_length=30`, 16 000 mẫu mỗi giây, bước 160 mẫu), tức 3 000 khung mel; `WhisperEncoder.forward` báo lỗi nếu đầu vào khác $1\,500 \cdot 1 \cdot 2 = 3\,000$ khung (tích stride của hai lớp conv). Một câu nói 2 giây vẫn tốn 1 500 vị trí trong encoder và trong cross-attention cache.

Cache cho một request ở FP16, theo công thức trên:

| Cache | Công thức | Byte | MiB |
|---|---|---|---|
| Cross-attention, cố định | $2 \cdot 4 \cdot 1\,500 \cdot 384 \cdot 2$ | 9 216 000 | 8,79 |
| Self-attention, sau 100 token | $2 \cdot 4 \cdot 100 \cdot 384 \cdot 2$ | 614 400 | 0,59 |
| Self-attention, tối đa 448 token | $2 \cdot 4 \cdot 448 \cdot 384 \cdot 2$ | 2 752 512 | 2,63 |

Khác hẳn một LLM decoder-only, phần lớn cache ở đây là phần cố định: kể cả khi sinh đủ 448 token, cross-attention cache vẫn gấp 3,3 lần self-attention cache.

Về compute, đếm 2 FLOP mỗi phép nhân-cộng và bỏ qua bias, chuẩn hóa:

| Việc | FLOP |
|---|---|
| Encoder, một lần mỗi request (2 conv, 4 lớp, attention $1\,500 \times 1\,500$) | $36{,}9 \cdot 10^9$ |
| Một bước decode: các phép chiếu, MLP và `lm_head` | $56{,}3 \cdot 10^6$, trong đó `lm_head` $39{,}8 \cdot 10^6$ |
| Một bước decode: cross-attention trên 1 500 key | $9{,}2 \cdot 10^6$ |
| Chiếu lại $K_\text{cross}, V_\text{cross}$ của 4 lớp nếu không cache | $3{,}54 \cdot 10^9$ |

Encoder tốn bằng khoảng 563 bước decode. Nếu cài sai và chiếu lại $H W_K, H W_V$ ở mỗi bước, mỗi bước tốn thêm khoảng 54 lần chi phí vốn có, tức đắt gấp khoảng 55 lần. Lỗi đó không làm sai kết quả, chỉ làm chậm, nên test về độ chính xác không bắt được; phải đếm số lần gọi phép chiếu, như test của bài tập.

Đo trên mô hình của bài tập dựng đúng kích thước Whisper tiny, khởi tạo $\mathcal{N}(0,\ 0{,}02^2)$, 1 500 token nguồn ngẫu nhiên thay cho khung âm thanh, 32 bước greedy, ba seed: logit của giải mã từng bước có cache chênh logit của một lần decode cả chuỗi không cache tối đa $2{,}3 \cdot 10^{-6}$ ở FP32 (logit lớn nhất cỡ 1,9) và $4{,}2 \cdot 10^{-15}$ ở FP64; chuỗi greedy trùng nhau ở cả ba seed; phép chiếu key của cross-attention được gọi đúng 4 lần mỗi request, một lần mỗi lớp.

:::question kv-once

## Whisper: token điều khiển của decoder

Decoder của Whisper không bắt đầu bằng pad như T5. Token đầu tiên của decoder là `<|startoftranscript|>`. Trong mã của openai/whisper (`whisper/tokenizer.py`), các token đặc biệt nối tiếp sau từ vựng gốc theo thứ tự `<|endoftext|>`, `<|startoftranscript|>`, 99 token ngôn ngữ, 6 token điều khiển, 1 501 mốc thời gian, tổng 1 608; với từ vựng 51 865 của bản đa ngôn ngữ như whisper-tiny, từ vựng gốc có $51\,865 - 1\,608 = 50\,257$ token, nên `<|endoftext|>` là 50 257 và `<|startoftranscript|>` là 50 258.

Giá trị mặc định `decoder_start_token_id = 50257` của `WhisperConfig` là id của token đó ở các bản chỉ tiếng Anh (`.en`, từ vựng gốc ít hơn một token); tokenizer của transformers lấy id thật bằng `convert_tokens_to_ids("<|startoftranscript|>")`.

Tokenizer đó dựng tiền tố dạng `<|startoftranscript|> <|lang_id|> <|task|> <|notimestamps|>`, với task là `<|transcribe|>` hay `<|translate|>`. Ngôn ngữ, nhiệm vụ và việc có in mốc thời gian hay không đều là token trong chuỗi đích: một mô hình, nhiều nhiệm vụ, chọn bằng tiền tố, cùng ý tưởng với tiền tố văn bản "translate English to German:" của T5.

Chia tham số của whisper-tiny (37 760 640, kể cả 576 000 số của bảng vị trí cố định của encoder): encoder 8 208 384, decoder 29 552 256, trong đó 19 916 160 là embedding token dùng chung với lớp đầu ra. Bảng vị trí của encoder là sinusoidal cố định (`requires_grad_(False)`, mục 8.1, bài 1), của decoder là bảng học được 448 hàng. Mô hình nhỏ nên phần lớn compute mỗi bước decode nằm ở `lm_head` (39,8 trên 65,6 triệu FLOP ở bảng trên), cùng lý do mà ma trận embedding chiếm 31 % tham số của GPT-2 bản nhỏ (mục 5.3, bài 1): $d$ nhỏ, $V$ lớn.

## Vì sao decoder-only thắng ở LLM

Các LLM chung (GPT, Llama, Qwen) đều là decoder-only. Những lý do có thể kiểm chứng bằng cơ chế:

- **Một chuỗi, một cache.** Prompt và câu trả lời nằm trong cùng một chuỗi, cùng một loại KV cache. Ở encoder-decoder, prompt đi vào encoder hai chiều: thêm một lượt hội thoại làm đổi trạng thái encoder của **mọi** token cũ, nên phải encode lại toàn bộ và chiếu lại cross-attention cache của mọi lớp. Decoder-only giữ nguyên cache của tiền tố và chỉ thêm phần mới, nền của prefix caching (mục 18.1, bài 2).
- **Tín hiệu huấn luyện dày.** Với mục tiêu token kế tiếp, mọi vị trí đều là mục tiêu; ở T5, phía encoder không có loss trực tiếp và đích chỉ dài 114 trên 512 token đầu vào.
- **Một kiến trúc cho mọi nhiệm vụ.** Phân tách nguồn và đích là một giả định về nhiệm vụ; decoder-only không cần nó, nên cùng một mô hình làm được hội thoại, code, suy luận nhiều bước.

Encoder-decoder vẫn đáng chọn khi đầu vào dài, cố định, khác loại với đầu ra và đầu ra ngắn: nhận dạng giọng nói (Whisper: 1 500 vị trí âm thanh, câu trả lời vài chục token), dịch máy. Encoder tính một lần bằng attention hai chiều, decoder nhỏ và rẻ ở mỗi bước.

## Phục vụ encoder-decoder

vLLM 0.35.0 có đường riêng cho cả hai họ; phần encoder-only (không KV cache) đã gặp ở bài 1.

Với encoder-decoder, `CrossAttentionManager` trong `vllm/v1/core/single_type_kv_cache_manager.py` cấp cho mỗi request, một lần khi encoder của nó được lập lịch, đủ block cho số token đầu vào encoder của request đó (`kv_cache_coordinator.py`: "a single static allocation"; trần mỗi request là `max_num_encoder_input_tokens`, chú thích trong code: "e.g., 1500 for Whisper"), và không chia sẻ các block đó giữa request (không prefix caching cho cross-attention); `WhisperCrossAttention.forward` chỉ chiếu K, V khi nhận `encoder_hidden_states` ở lượt đầu, các lượt sau truyền `None` và đọc từ cache. Đó đúng là hai vòng đời của bài này: một phần cache cấp đủ ngay từ đầu và giữ tới khi request xong, một phần lớn dần theo token như PagedAttention của mục 18.1, bài 1.

:::question decode-order

## Bài tập

`seq2seq.py` có sẵn `Seq2SeqConfig`, `RMSNorm` kiểu T5, `Attention` (các phép chiếu không bias, `split` tách head, `attend` gọi SDPA rồi `o_proj`), `MLP` ReLU, `EncoderLayer` pre-norm, `source_mask`, và phần khởi tạo của `DecoderLayer` và `Seq2Seq`. Phần cần viết:

- `DecoderLayer.project_memory` và `DecoderLayer.forward`: ba khối con, self-attention với cache, cross-attention với K/V đã chiếu.
- `Seq2Seq.encode`, `cross_cache`, `decode` (vị trí và mask nhân quả dịch đi theo độ dài cache), `forward` cho teacher forcing.
- `shift_right` như T5, `seq2seq_loss`.
- `random_spans_noise_mask` và `span_corruption` đúng quy trình của thư viện t5.
- `greedy_decode` với cross-attention cache tính một lần, `cache_bytes`.

Test kiểm tra encoder và decoder so với một bản cài đặt độc lập viết trong test từ `state_dict`, mask nhân quả và mask padding của nguồn, giải mã từng bước có cache so với một lần decode cả chuỗi, `shift_right` và loss, mask nhiễu so với quy trình của t5 rút từ cùng Generator cùng số token nhiễu và số đoạn (568 token cho 85 và 28, đầu vào 512 và đích 114), ví dụ của bài báo và việc ghép lại văn bản gốc từ đầu vào và đích, giải mã greedy so với một vòng tính lại không cache, số lần chiếu K/V của cross-attention, số token mỗi lượt decode, EOS, dừng ngay khi mọi hàng xong, hàng đã xong nhận `pad_id`, và kích thước cache.

:::exercise encoder-decoder

## Tóm tắt

- Cross-attention lấy query từ decoder, key và value từ đầu ra của encoder; mask chỉ che padding của nguồn, và mỗi lớp decoder có K, V riêng.
- Hai cache, hai vòng đời: cross-attention tính một lần cho mỗi request rồi đứng yên, self-attention lớn dần theo từng token. Chiếu lại K, V của encoder ở mỗi bước vẫn đúng, chỉ chậm, nên phải đếm số lần chiếu mới thấy lỗi.
- T5 không chia điểm cho $\sqrt{d_{head}}$; quên điều đó khi chuyển checkpoint thì softmax phẳng đi mà không có lỗi nào báo.
- Encoder-decoder hợp khi đầu vào dài, cố định và đầu ra ngắn, như nhận dạng giọng nói. Hội thoại hợp với decoder-only, vì thêm một lượt không làm hỏng cache của tiền tố (mục 18.1, bài 2).
