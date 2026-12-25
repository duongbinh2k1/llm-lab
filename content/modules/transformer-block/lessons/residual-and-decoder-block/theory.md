# Residual và khối decoder hoàn chỉnh

Hai bài trước xem từng thành phần: chuẩn hóa (bài 1) và MLP SwiGLU (bài 2). Attention đã có ở mục 8.3–8.6: điểm $q \cdot k/\sqrt{d_{head}}$, softmax, mask nhân quả, GQA và KV cache (mục 8.3–8.6, bài 1–4). RoPE xoay $q$ và $k$ theo vị trí (mục 8.1, bài 2); bài này dùng nó như một hàm có sẵn.

Kết nối residual và lý do của pre-LN đã được phân tích ở mục 5.2, bài 2. Bài này ghép tất cả thành một khối decoder kiểu Llama và trả lời những câu mà một kỹ sư cần trả lời về khối đó: forward viết thế nào, mô hình có đúng bao nhiêu tham số, mỗi token tốn bao nhiêu FLOP, huấn luyện tốn bao nhiêu bộ nhớ activation, và forward phải có dạng nào để dùng được với KV cache.

Bài tập là một bài sửa lỗi: một decoder kiểu Llama có năm lỗi nằm ở năm chỗ mà bài này nói tới, từ cách attention ghép head query với head key/value tới phép đếm tham số. Code vẫn chạy, kích thước vẫn đúng.

## Khối decoder

Với $x$ là luồng residual dạng (batch, $n$, $d$), một khối pre-norm là hai dòng:

$$x \leftarrow x + \text{Attn}(\text{RMSNorm}_1(x)), \qquad x \leftarrow x + \text{MLP}(\text{RMSNorm}_2(x))$$

Cả mô hình: tra embedding, $L$ khối, chuẩn hóa cuối, `lm_head`. Trong PyTorch:

```python
def forward(self, x, positions, past=None):
    attn_out, present = self.attn(self.attn_norm(x), positions, past)
    x = x + attn_out
    x = x + self.mlp(self.mlp_norm(x))
    return x, present
```

Phép cộng dùng $x$ **chưa chuẩn hóa**. Một lỗi thường gặp là gán kết quả chuẩn hóa đè lên biến: `x = self.attn_norm(x)` rồi `x = x + attn(x)`. Code vẫn chạy, nhưng luồng residual bị chuẩn hóa ở mỗi khối và mô hình trở thành một biến thể của post-LN mà checkpoint không được huấn luyện cho nó. Test đơn giản nhất bắt lỗi này: đặt `o_proj` và `down_proj` bằng 0 thì cả khối phải là hàm đồng nhất, `block(x) == x` từng bit.

**Luồng residual như một tổng.** Mở các phép cộng ra, trạng thái sau khối $L$ là

$$x_L = x_0 + \sum_{l=1}^{L} \big(a_l + m_l\big)$$

với $x_0$ là embedding, $a_l$ và $m_l$ là phần attention và MLP của khối $l$ cộng vào. Mỗi sublayer đọc một bản đã chuẩn hóa của tổng hiện có và **ghi thêm** một vector; không sublayer nào ghi đè được thứ đã có, chỉ có thể cộng thêm một vector ngược lại để triệt tiêu nó. Lớp đầu ra chỉ thấy $\text{RMSNorm}(x_L)$. Cách nhìn này có hai hệ quả kỹ thuật. Các phép chiếu ghi vào luồng (`o_proj`, `down_proj`) quyết định thang đo của mọi phần cộng vào, nên chúng là chỗ khởi tạo nhỏ hơn (phần sau). Trong decode, luồng residual của token mới là thứ duy nhất đi từ khối này sang khối sau; mọi thông tin về các token cũ đi qua KV cache.

:::question residual-bug

## Khối song song

GPT-J (Wang và Komatsuzaki, 2021) tính attention và MLP từ **cùng** một đầu vào thay vì nối tiếp. PaLM (Chowdhery và cộng sự, 2022) dùng lại cách này và viết hai dạng:

$$\text{nối tiếp: } y = x + \text{MLP}(\text{LN}(x + \text{Attn}(\text{LN}(x)))), \qquad \text{song song: } y = x + \text{MLP}(\text{LN}(x)) + \text{Attn}(\text{LN}(x))$$

Bài báo PaLM báo cáo dạng song song huấn luyện nhanh hơn khoảng 15 % ở quy mô lớn, vì phép nhân ma trận ở đầu vào của MLP và của attention gộp được làm một, và thí nghiệm loại bỏ (ablation) thấy chất lượng giảm nhẹ ở 8B nhưng không giảm ở 62B. Trong `transformers`, khối của GPT-J dùng chung một LayerNorm `ln_1` cho cả hai nhánh, còn GPT-NeoX có cờ `use_parallel_residual` với hai LayerNorm riêng. Llama, Mistral, Qwen giữ dạng nối tiếp.

Phép gộp cụ thể: với các kích thước của Llama 3 8B, $W_Q$, $W_K$, $W_V$, $W_\text{gate}$ và $W_\text{up}$ đều nhận cùng một đầu vào trong khối song song, nên ghép được thành một ma trận $d \times (4\,096 + 2 \cdot 1\,024 + 2 \cdot 14\,336) = 4\,096 \times 34\,816$ và một phép nhân. Số tham số và số FLOP không đổi; thứ thay đổi là hàm mà khối tính, nên checkpoint của dạng này không chạy được với code của dạng kia.

:::question parallel-block

## Khởi tạo các phép chiếu ghi vào residual

Mục 5.2, bài 2 đã suy ra và đo trên một khối MLP đơn giản vì sao GPT-2 chia trọng số của các lớp ghi vào luồng residual cho $\sqrt{2L}$ (mục đó gọi $2L$ là $N$; ở bài này $N$ là số tham số). Trong `transformers`, GPT-2 khởi tạo mọi ma trận với độ lệch chuẩn `initializer_range = 0.02` và riêng `c_proj` (đầu ra của attention và của MLP) với `0.02 / sqrt(2 * n_layer)`. Hàm `init_weights` của bài tập làm như vậy cho khối Llama: `o_proj` và `down_proj` có độ lệch chuẩn $0{,}02/\sqrt{2L}$, mọi ma trận khác và embedding $0{,}02$, mọi RMSNorm bằng 1.

Đo trên chính khối decoder của bài tập ($d = 256$, $d_\text{ff} = 688$, 8 head, 2 KV head, $4 \times 128$ token): RMS của luồng residual sau khối cuối chia cho RMS của embedding (0,02) là

| Số khối $L$ | Không chia | Chia cho $\sqrt{2L}$ |
|---|---|---|
| 6 | 9,66 | 2,45 |
| 24 | 23,1 | 2,82 |
| 96 | 49,3 | 3,03 |

Không chia thì luồng phình theo khoảng $\sqrt{L}$, đúng như phân tích phương sai cộng dồn của mục 5.2, bài 2; chia thì độ lớn gần như không đổi theo độ sâu. Vì mỗi sublayer đọc qua RMSNorm, độ lớn tuyệt đối của luồng không đổi đầu vào của chúng; thứ nó đổi là **tỉ lệ** giữa phần một khối cộng vào và phần đã có: luồng càng lớn thì các khối sau càng khó đổi được biểu diễn (mục 5.2, bài 2).

:::question init-scale

## Đếm tham số từ config

Từ `config.json`, một mô hình kiểu Llama có

$$N = L\big(\underbrace{2 d H d_{head} + 2 d H_{kv} d_{head}}_\text{attention} + \underbrace{3 d\, d_\text{ff}}_\text{MLP} + \underbrace{2d}_\text{chuẩn hóa}\big) + \underbrace{V d}_\text{embedding} + \underbrace{V d}_\text{lm\_head, nếu không dùng weight tying} + \underbrace{d}_\text{chuẩn hóa cuối}$$

với $V$ là kích thước từ vựng.

Llama 3 8B (kích thước từ vựng $V = 128\,256$, $d = 4\,096$, $L = 32$, $H = 32$, $H_{kv} = 8$, $d_{head} = 128$, $d_\text{ff} = 14\,336$, `tie_word_embeddings: false`), từng bước:

- Mỗi lớp: $41\,943\,040 + 176\,160\,768 + 8\,192 = 218\,112\,000$ (bài 2); 32 lớp: $6\,979\,584\,000$.
- Embedding: $128\,256 \cdot 4\,096 = 525\,336\,576$; `lm_head` cùng kích thước.
- Chuẩn hóa cuối: $4\,096$.
- Tổng: $6\,979\,584\,000 + 2 \cdot 525\,336\,576 + 4\,096 = 8\,030\,261\,248$.

Đúng con số mà Hugging Face hiển thị cho checkpoint `Meta-Llama-3-8B` (8 030 261 248 tham số BF16).

Nếu embedding và `lm_head` dùng chung ma trận (weight tying, mục 5.3, bài 1; mục 7.2, bài 3 đo khi nào nó có lợi), tổng còn $7\,504\,924\,672$. Llama 3.2 1B dùng weight tying thật: $d = 2\,048$, 16 lớp, `head_dim` 64, $d_\text{ff} = 8\,192$ cho $1\,235\,814\,400$, đúng con số công bố, và sẽ là $1\,498\,482\,688$ nếu không dùng weight tying: ma trận embedding chiếm 21 % mô hình.

Cùng công thức, cộng bias Q, K, V cho Qwen2.5 và QK-norm cho Qwen3 và OLMo 2 (bài 1), cho đúng tổng công bố của Llama 2 7B (6 738 415 616), Mistral 7B v0.1 (7 241 732 096), Qwen2.5 7B (7 615 616 512), Qwen3 8B (8 190 735 360) và OLMo 2 7B (7 298 617 344).

**Tensor trong checkpoint không phải tham số.** Trang của `Llama-2-7b-hf` ghi 6 738 415 616 tham số FP16 cộng 2 048 giá trị FP32: checkpoint lưu cả 32 buffer `rotary_emb.inv_freq`, mỗi buffer 64 số, là các tần số của RoPE chứ không phải trọng số học được. Checkpoint này được lưu khi code Llama của `transformers` còn đăng ký `inv_freq` là buffer persistent; từ tháng 7/2023 code dùng `persistent=False` (mục 8.1, bài 2), nên tệp tải về vẫn chứa những tensor mà mô hình bây giờ không còn lưu.

Tệp chỉ mục của checkpoint (bản sao công khai `NousResearch/Llama-2-7b-hf`) ghi `total_size` 13 476 839 424 byte, đúng $2 \cdot 6\,738\,415\,616 + 4 \cdot 2\,048$. Đếm tham số bằng cách cộng mọi tensor trong tệp sẽ thừa ra các buffer persistent (mục 5.3, bài 1) như vậy, và với mô hình dùng weight tying, tùy định dạng, có thể đếm ma trận embedding hai lần.

:::question count-tied

## FLOP mỗi token

Ở forward, mỗi trọng số của một phép nhân ma trận tốn 2 FLOP mỗi token, và lõi attention tốn $4 n H d_{head}$ mỗi lớp cho một token nhìn $n$ key (bài 2). Tra embedding là một phép đọc, không phải phép nhân. Với Llama 3 8B và một token đầu tiên ($n = 1$):

$$2\big(32 \cdot 218\,103\,808 + 525\,336\,576\big) + 32 \cdot 4 \cdot 4\,096 = 15\,009\,841\,152$$

(218 103 808 là phần nhân ma trận của mỗi lớp, tức 218 112 000 trừ 8 192 tham số chuẩn hóa; 525 336 576 là `lm_head`). Con số quen thuộc $2N = 16\,060\,522\,496$ lớn hơn khoảng 7 %, vì nó tính cả ma trận embedding như một phép nhân. Ở $n = 8\,192$ lõi attention thêm $32 \cdot 4 \cdot 8\,192 \cdot 4\,096$ và tổng là $19\,304\,284\,160$. Bài tập kiểm tra công thức này bằng `FlopCounterMode` trên một bước decode thật của mô hình nhỏ: 304 256 FLOP theo công thức, 304 256 theo bộ đếm.

Kaplan và cộng sự (2020) viết $C_\text{forward} \approx 2N + 2 n_\text{layer} n_\text{ctx} d_\text{attn}$ mỗi token, với $N$ không tính embedding. Số hạng thứ hai là hàng "Attention: Mask" trong bảng của họ, chỉ ứng với $q k^\top$ trên toàn bộ $n_\text{ctx}$ key. Nó trùng với mức trung bình của công thức $4 n H d_{head}$ của ta khi huấn luyện với mask nhân quả (token ở vị trí $i$ nhìn $i$ key, trung bình $n_\text{ctx}/2$), và các tác giả bỏ hẳn nó khỏi ước lượng $6N$ vì $d_\text{model} \gg n_\text{ctx}/12$ ở các mô hình của họ.

Backward tốn khoảng gấp đôi forward (gradient theo đầu vào và theo trọng số, mục 2.2, bài 1), nên một token huấn luyện tốn khoảng $6N$ FLOP; mục 9.1, bài 2 dùng con số này để tính ngân sách huấn luyện.

:::question flops-per-token

## Bộ nhớ activation khi huấn luyện

Khi huấn luyện, autograd giữ lại các tensor mà backward cần (mục 5.1, bài 1). Đo bằng `saved_tensors_hooks` trên khối của bài tập ở BF16 ($d = 256$, $d_\text{ff} = 688$, $H = 8$, $H_{kv} = 2$, 64 token, attention qua `F.scaled_dot_product_attention` trên CPU, loại kernel không giữ ma trận $n \times n$ xác suất): 12 072 byte mỗi token. Liệt kê từng tensor được giữ cho ra công thức theo byte mỗi token:

| Phần | Tensor được giữ | Byte mỗi token |
|---|---|---|
| Hai RMSNorm | đầu vào FP32, nghịch đảo RMS FP32, kết quả BF16 trước khi nhân hệ số | $2(4d + 4 + 2d)$ |
| Attention | đầu vào của Q, K, V; $q$, $k$, $v$ đã lặp ra $H$ head; đầu ra (dùng chung với đầu vào `o_proj`); log-sum-exp FP32 | $2d + 3 \cdot 2 H d_{head} + 2 H d_{head} + 4H$ |
| MLP | đầu vào; gate, SiLU(gate), up; đầu vào `down_proj` | $2d + 4 \cdot 2 d_\text{ff}$ |

Với $H d_{head} = d$, tổng là $24d + 8 d_\text{ff} + 4H + 8$ byte, ở đây $11\,688$; phần còn lại (384 byte) là bảng cos, sin của RoPE (theo vị trí) và mask $n \times n$ chuyển sang BF16, chia cho 64 token.

Với Llama 3 8B: $24 \cdot 4\,096 + 8 \cdot 14\,336 + 4 \cdot 32 + 8 = 213\,128$ byte, khoảng 208 KiB mỗi token mỗi lớp; nhân 32 lớp là 6,5 MiB mỗi token, và một chuỗi 8 192 token cần khoảng **52 GiB** activation, hơn ba lần 15 GiB trọng số BF16. Con số cụ thể phụ thuộc vào kernel (một kernel attention nhận thẳng K, V có $H_{kv}$ head thì không giữ bản lặp; một kernel RMSNorm gộp chỉ giữ đầu vào và nghịch đảo RMS), nhưng bậc độ lớn thì không.

Con số chỉ tính các khối decoder. Lớp đầu ra giữ thêm cho mỗi token: chuẩn hóa cuối ($4d + 4 + 2d$ byte), đầu vào của `lm_head` ($2d$), nhãn int64 (8 byte), và đầu ra log-softmax trên $V = 128\,256$ từ mà cross-entropy cần cho backward. Đo cùng cách trên một mô hình nhỏ, đó là $2V$ byte nếu loss tính ở BF16 và $4V$ nếu logit được đưa lên FP32 trước khi tính loss như thường làm. Với Llama 3 8B là 282,5 KiB hay 533,0 KiB mỗi token, thêm 4 % hay 8 % vào 6,5 MiB của 32 lớp.

Korthikanti và cộng sự (2022) đếm theo cùng cách cho khối GPT có dropout và MLP rộng $4h$ (FP16, kernel attention giữ ma trận xác suất): $sbh(34 + 5as/h)$ byte mỗi lớp, với $s$ là độ dài chuỗi, $b$ là batch, $h$ là $d$ và $a$ là số head.

Phép đếm đó có những thứ phép đếm của ta không có: các mask dropout (1 byte mỗi phần tử, sau attention, sau MLP và trên ma trận xác suất), và số hạng $5as/h$ là ma trận xác suất $n \times n$ cùng đầu ra dropout của nó; kernel kiểu FlashAttention bỏ được số hạng này. Ngược lại, họ chỉ giữ đầu vào FP16 của mỗi LayerNorm, không có bản FP32 hay thống kê chuẩn hóa, không lặp K, V và không có log-sum-exp. Lớp đầu ra được họ tính riêng, với logit FP32 $4sbv$ byte như đoạn trên.

Activation checkpointing theo khối (mục 5.1, bài 2 và mục 5.3, bài 3) chỉ giữ đầu vào BF16 của mỗi khối, $2d = 8$ KiB mỗi token mỗi lớp: 2 GiB cho cùng chuỗi 8 192 token, cộng activation đầy đủ của một khối (208 KiB mỗi token, khoảng 1,6 GiB) trong lúc tính lại khối đó, đổi lại một lượt forward tính lại mỗi bước. So với KV cache khi suy luận (128 KiB mỗi token cho cả 32 lớp, mục 8.3–8.6, bài 5), activation khi huấn luyện lớn hơn khoảng 50 lần mỗi token.

:::question activation-memory

## Khối dùng được với KV cache

Mục 8.3–8.6, bài 4 đã cài KV cache cho attention. Để cả mô hình dùng được nó, forward của khối nhận K, V đã lưu của lớp mình và trả về bản mới; mô hình nhận một danh sách $L$ cặp như vậy:

```python
def forward(self, ids, past=None):
    start = 0 if past is None else past[0][0].shape[2]       # tokens already cached
    positions = torch.arange(start, start + ids.shape[1])
    x, presents = self.embed(ids), []
    for i, block in enumerate(self.blocks):
        x, present = block(x, positions, None if past is None else past[i])
        presents.append(present)
    return self.lm_head(self.norm(x)), presents
```

Hai chi tiết quyết định tính đúng, cả hai đã gặp ở mục 8.3–8.6. Vị trí của token mới bắt đầu từ số token trong cache, không phải từ 0 (mục 8.3–8.6, bài 4), và RoPE xoay $k$ **trước** khi lưu vào cache. Mask nhân quả cho $n_q$ query và $n_k$ key phải là `tril(diagonal=n_k - n_q)` (mục 8.3–8.6, bài 2): với `tril()` không truyền đường chéo, một bước decode ($n_q = 1$) chỉ nhìn thấy key đầu tiên, còn prefill cả chuỗi từ đầu ($n_q = n_k$) vẫn đúng, nên lỗi chỉ lộ ra khi có cache.

Với GQA, cache chỉ giữ $H_{kv}$ head key/value, và trước khi nhân với query mỗi head đó được dùng cho $H/H_{kv}$ head query **liên tiếp**: head query $h$ dùng head key/value $\lfloor h / (H/H_{kv}) \rfloor$ (mục 8.3–8.6, bài 3). Phép mở rộng ghép theo thứ tự khác vẫn đúng kích thước, và vẫn cho decode có cache khớp forward cả chuỗi, vì cả hai đường đi qua cùng một phép ghép sai. Chỉ so với một bản cài đặt độc lập mới lộ ra lỗi.

Cách kiểm tra chắc chắn nhất là so sánh: chạy forward cả chuỗi, rồi chạy prefill một đoạn đầu và decode từng token còn lại, nối logit lại. Trên mô hình nhỏ của bài tập, hai cách chênh nhau tối đa $1{,}8 \times 10^{-7}$ ở FP32 (logit cỡ 0,57) và $3{,}3 \times 10^{-16}$ ở FP64: cùng một hàm, chỉ khác thứ tự cộng dồn. Prefill theo khúc (vài token một lần, mục 19.1, bài 3) phải cho cùng kết quả, và đó là trường hợp duy nhất dùng tới mask có đường chéo dịch với $n_q > 1$.

:::question block-order

Mục 8.7 dùng khối này để dựng và huấn luyện một mô hình GPT nhỏ.

## Bài tập

`decoder.py` là một decoder kiểu Llama hoàn chỉnh: RMSNorm, RoPE (có sẵn, đúng), attention GQA với KV cache, MLP SwiGLU, khối pre-norm, mô hình với chuẩn hóa cuối và weight tying tùy chọn, `init_weights` kiểu GPT-2, `count_parameters` và `forward_flops_per_token` từ config. Mọi thứ chạy được, nhưng có năm lỗi nằm ở năm chỗ: forward của attention, khối decoder, forward của mô hình, khởi tạo và đếm tham số. Chạy `python decoder.py` để thấy ba dòng kiểm tra.

Test kiểm tra từng hàm so với một bản cài đặt độc lập viết trong test từ `state_dict`, head key/value mà mỗi head query dùng, decode có cache và prefill theo khúc so với forward cả chuỗi, khối thành hàm đồng nhất khi các phép chiếu đầu ra bằng 0, độ lệch chuẩn sau khởi tạo, số tham số của Llama 3 8B, Llama 3.2 1B, Llama 2 7B và Mistral 7B v0.1, và FLOP so với `FlopCounterMode`.

:::exercise debug-decoder-block

## Tóm tắt

- Khối pre-norm cộng vào $x$ **chưa** chuẩn hóa. Đặt `o_proj` và `down_proj` bằng 0 thì khối phải là hàm đồng nhất.
- Chia khởi tạo của hai phép chiếu ghi vào residual cho $\sqrt{2L}$ giữ độ lớn của luồng gần như không đổi theo độ sâu.
- Đếm tham số từ config phải khớp đúng tổng công bố; cộng mọi tensor trong tệp có thể thừa buffer.
- Một token tốn khoảng $2N$ FLOP ở forward và $6N$ khi huấn luyện, chưa kể lõi attention ở ngữ cảnh dài. Activation có thể lớn hơn cả trọng số.
- So decode có cache với forward cả chuỗi bắt được lỗi vị trí và mask, nhưng không bắt được lỗi ghép head của GQA. Mục 8.7 dùng khối này để dựng GPT.
