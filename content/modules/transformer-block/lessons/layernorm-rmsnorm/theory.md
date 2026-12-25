# Chuẩn hóa trong khối decoder

Mục 5.2, bài 2 đã dạy LayerNorm và RMSNorm (công thức, backward, bất biến theo thang đo) và so sánh hai cách đặt chuẩn hóa: post-LN $x \leftarrow \text{LN}(x + f(x))$ của Transformer gốc và pre-LN $x \leftarrow x + f(\text{LN}(x))$ của GPT-2 và gần như mọi LLM sau đó.

Bài này không lặp lại phần đó. Nó hỏi những câu mà một kỹ sư gặp khi đọc, chuyển đổi hay viết lại code của một mô hình thật: chuẩn hóa nằm chính xác ở đâu trong khối, được tính ở dtype nào và ép kiểu ở bước nào, $\epsilon$ lấy từ đâu, các biến thể của Gemma, Qwen3 và OLMo 2 khác gì, và chuẩn hóa tốn bao nhiêu tham số và bao nhiêu byte.

Phần QK-norm cần một điều về attention: điểm (score) giữa query $q$ và key $k$ của một head là $q \cdot k / \sqrt{d_{head}}$, với $d_{head}$ là số chiều của một head (`head_dim` trong config, $d_k$ ở mục 8.3–8.6), rồi softmax theo các key biến điểm thành trọng số (mục 8.3–8.6, bài 1). Điểm càng lớn thì softmax càng gần one-hot. Thông tin vị trí được đưa vào bằng RoPE, một phép xoay $q$ và $k$ theo vị trí (mục 8.1, bài 2); ở đây chỉ cần biết phép xoay giữ nguyên độ dài vector.

Bài tập cài RMSNorm của Llama và Gemma khớp từng bit với Hugging Face ở BF16, LayerNorm, add + norm gộp kiểu vLLM, phép cộng dồn bình phương theo một dtype cho trước, và hai hàm đếm tham số và byte của chuẩn hóa.

## Chuẩn hóa nằm ở đâu

Khối decoder của Llama có hai lớp chuẩn hóa, mỗi lớp đứng trước một sublayer (lớp con: attention hay MLP), và cả mô hình có thêm một lớp chuẩn hóa cuối ngay trước lớp đầu ra `lm_head`:

$$x \leftarrow x + \text{Attn}(\text{RMSNorm}_1(x)), \qquad x \leftarrow x + \text{MLP}(\text{RMSNorm}_2(x)), \qquad \text{logits} = \text{RMSNorm}_\text{cuối}(x)\, W_\text{head}^\top$$

Lớp chuẩn hóa cuối là bắt buộc với pre-norm. Luồng residual (residual stream) không bao giờ bị chuẩn hóa, và phương sai của nó tăng theo số khối (mục 5.2, bài 2 đo được 6,6; 25 và 105 với 6, 24 và 96 khối). Không có chuẩn hóa cuối, thang đo của logit đi theo thang đo của luồng residual, và độ nhọn của phân phối softmax trên từ vựng phụ thuộc vào độ sâu và vào từng token.

Tên trong checkpoint Hugging Face của Llama là `input_layernorm` (trước attention), `post_attention_layernorm` và `model.norm`. Tên thứ hai dễ đọc nhầm: nó **không** đứng sau attention theo kiểu post-LN mà là lớp chuẩn hóa đứng trước MLP, ngay sau phép cộng residual của attention. GPT-2 dùng LayerNorm có bias với tên `ln_1`, `ln_2` và `ln_f`.

Các mô hình gần đây không còn giống nhau ở chỗ này. Số liệu lấy từ `config.json` và mã nguồn `transformers`:

| Mô hình | Phép chuẩn hóa | Vị trí trong khối | `rms_norm_eps` | QK-norm |
|---|---|---|---|---|
| GPT-2 | LayerNorm có bias | trước sublayer | `layer_norm_epsilon` 1e-5 | không |
| Llama 2 7B, Llama 3 8B, Mistral 7B | RMSNorm | trước sublayer | 1e-5 | không |
| Qwen2.5 7B | RMSNorm | trước sublayer | 1e-6 | không |
| Qwen3 8B | RMSNorm | trước sublayer | 1e-6 | có, theo từng head |
| Gemma 7B | RMSNorm, hệ số $1 + w$ | trước sublayer | 1e-6 | không |
| Gemma 2 9B | RMSNorm, hệ số $1 + w$ | trước **và** sau sublayer | 1e-6 | không |
| OLMo 2 7B | RMSNorm | chỉ **sau** sublayer | 1e-6 | có, trên cả phép chiếu |

OLMo 2 (Team OLMo, 2024) viết khối thành $h = x + \text{RMSNorm}(\text{Attn}(x))$, $h_\text{out} = h + \text{RMSNorm}(\text{MLP}(h))$: chuẩn hóa đầu ra của sublayer thay vì đầu vào, ý tưởng mà nhóm tác giả ghi nhận là của Liu và cộng sự (2021).

Đây không phải post-LN của mục 5.2: luồng residual vẫn không bị chuẩn hóa, chỉ phần cộng vào bị chuẩn hóa. Gemma 2 có bốn lớp chuẩn hóa mỗi khối (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm`), và ở Gemma 2 tên `post_attention_layernorm` lại đúng nghĩa đen: nó chuẩn hóa đầu ra của attention. Cùng một tên module, hai mô hình, hai vai trò; khi chuyển trọng số giữa hai bản cài đặt, đọc code forward chứ không đoán theo tên.

:::question norm-placement

## RMSNorm của Llama: FP32 bên trong, ép kiểu ở đâu

Hàm forward của `LlamaRMSNorm` trong `transformers` (bỏ phần khai báo):

```python
input_dtype = hidden_states.dtype
hidden_states = hidden_states.to(torch.float32)
variance = hidden_states.pow(2).mean(-1, keepdim=True)
hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
return self.weight * hidden_states.to(input_dtype)
```

Đầu vào BF16 được đưa lên FP32, trung bình bình phương và phép chia tính ở FP32, rồi kết quả được **ép về BF16 trước** khi nhân với hệ số khuếch đại `weight` (cũng BF16). Phép nhân cuối là một phép BF16 nữa, nên mỗi phần tử bị làm tròn hai lần. Code gốc của Meta làm cùng thứ tự: `self._norm(x.float()).type_as(x)` rồi nhân `self.weight`. `GemmaRMSNorm` nhân ở FP32 rồi mới ép kiểu một lần, và trong mã nguồn có một dòng chú thích nói rõ sự khác biệt này: Llama làm `x.to(float16) * w`, còn Gemma làm `(x * w).to(float16)`. `Olmo2RMSNorm` cũng nhân ở FP32 rồi mới ép kiểu như Gemma, nhưng không có hệ số $1 + w$.

Thí nghiệm: 2 048 token, $d = 4\,096$, đầu vào BF16 chuẩn tắc, hệ số khuếch đại BF16 quanh 1 (độ lệch chuẩn 0,1). So mỗi phần tử đầu ra với kết quả tính ở FP64 và đo sai số theo ULP của BF16 (khoảng cách giữa hai số BF16 liên tiếp tại giá trị đó, mục 2.6, bài 2):

| Cách tính | Sai số lớn nhất (ULP) | Sai số trung bình (ULP) | Phần tử làm tròn đúng (≤ 0,5 ULP) |
|---|---|---|---|
| Thứ tự của Gemma: nhân ở FP32, ép kiểu một lần | 0,500 | 0,250 | 100 % |
| Thứ tự của Llama: ép kiểu rồi nhân ở BF16 | 1,44 | 0,338 | 75,0 % |
| Mọi phép tính ở BF16 | 2,81 | 0,426 | 65,1 % |

Thứ tự của Gemma cho đúng kết quả làm tròn của giá trị thật ở mọi phần tử; thứ tự của Llama chênh một ULP ở một phần tư số phần tử: đầu ra của hai thứ tự khác nhau ở 25,0 % phần tử. Cả hai đều dùng được để huấn luyện và suy luận, vì sai số cỡ một ULP của BF16 nhỏ hơn nhiều mức nhiễu mà mạng chịu được (mục 5.3, bài 3).

Điều quan trọng là **khớp**: một checkpoint được huấn luyện và đánh giá với một thứ tự, và một bản cài đặt khác (một kernel tự viết, một engine suy luận) chỉ cho đầu ra trùng từng bit nếu dùng đúng thứ tự đó. Khi so hai bản cài đặt và thấy chênh một ULP ở khoảng một phần tư phần tử, đây là nguyên nhân cần kiểm tra trước tiên.

:::question cast-order

## Vì sao cộng dồn ở FP32

Trung bình bình phương là một phép tổng $d$ số hạng. Mục 2.6, bài 2 đã chỉ ra rằng tổng dài trong dtype hẹp mất chữ số; với chuẩn hóa, hệ quả cụ thể hơn. Thí nghiệm: một vector $d = 4\,096$ phần tử BF16 chuẩn tắc, trung bình bình phương thật là 0,992876. Cộng dồn tuần tự từ trái sang phải, mỗi tích và mỗi tổng làm tròn về dtype cộng dồn:

| Dtype cộng dồn | Kết quả | Sai số tương đối |
|---|---|---|
| FP32 | 0,992872 | $4{,}5 \times 10^{-6}$ |
| FP16 | 0,9155 | 7,8 % |
| BF16 | 0,5 | 49,6 % |

BF16 có 8 bit định trị (kể cả bit ẩn), nên trong khoảng $[2^k;\, 2^{k+1})$ hai số liên tiếp cách nhau $2^{k-7}$. Khi tổng vượt 256, khoảng cách là 2, và mọi số hạng $x_k^2$ nhỏ hơn 1 (nửa khoảng cách) bị làm tròn mất: đó là 68 % bình phương của một biến chuẩn tắc. Trong $[1\,024;\, 2\,048)$ khoảng cách là 8, và mất mọi bình phương nhỏ hơn 4, tức 95 % số hạng.

Trong khoảng đó, tổng chỉ còn tăng nhờ vài số hạng lớn được làm tròn lên 8 hay 16, trung bình khoảng 0,37 mỗi bước thay vì 1. Trong thí nghiệm, tổng chạm 1 024 ở bước 1 327 và 2 048 ở bước 4 091, nên trung bình ra 0,5 thay vì 0,99. Với chín seed khác, kết quả nằm giữa 0,47 và 0,5: sai số luôn cỡ một nửa. Phép chia cho $\sqrt{0{,}5}$ thay vì $\sqrt{0{,}99}$ làm đầu ra lớn hơn $\sqrt 2$ lần. FP16 hỏng nhẹ hơn vì có 11 bit định trị, nhưng sai số 7,8 % vẫn quá lớn.

`x.pow(2).mean()` của PyTorch trên một tensor BF16 cho 0,99219, sai số $6{,}9 \times 10^{-4}$: phép tổng bên trong cộng dồn ở FP32; chỉ từng bình phương và kết quả cuối được làm tròn về BF16. Vì vậy một kernel chuẩn hóa tự viết (Triton, CUDA; mục 16.1) phải giữ biến cộng dồn ở FP32 dù đầu vào và đầu ra là BF16. Bản BF16 trong bảng ở phần trước không bị hỏng như thế chính vì phép `mean` của PyTorch đã cộng dồn ở FP32.

**$\epsilon$ là một phần của checkpoint.** RMSNorm nhân $x$ với $1/\sqrt{r^2 + \epsilon}$, với $r$ là RMS (căn của trung bình bình phương) của $x$. Với $r = 1$, đổi $\epsilon$ từ $10^{-6}$ sang $10^{-5}$ đổi hệ số này chưa tới $5 \times 10^{-6}$ tương đối. Với một hàng có $r = 10^{-3}$, hệ số $r/\sqrt{r^2 + \epsilon}$ là 0,7071 khi $\epsilon = 10^{-6}$ và 0,3015 khi $\epsilon = 10^{-5}$: đầu ra nhỏ đi hơn hai lần. Luôn đọc `rms_norm_eps` từ config. `torch.nn.RMSNorm` có `eps=None` mặc định, nghĩa là dùng epsilon máy của FP32 ($1{,}19 \times 10^{-7}$) cho đầu vào BF16, FP16 và FP32: thay `LlamaRMSNorm` bằng `nn.RMSNorm(d)` mà không truyền `eps` là đổi mô hình.

:::question bf16-spacing

:::question eps-default

## Gemma, QK-norm và chuẩn hóa đầu ra của sublayer

**Hệ số $1 + w$ của Gemma.** `GemmaRMSNorm` khởi tạo `weight` bằng **0** và nhân với $1 + w$ thay vì $w$. Checkpoint Gemma vì vậy lưu phần chênh so với 1. Nạp checkpoint đó vào một RMSNorm kiểu Llama (nhân với $w$) thì mọi hệ số khuếch đại sai đúng 1, và mô hình sinh ra văn bản vô nghĩa mà không có lỗi nào được báo. Engine suy luận phải cộng 1 khi nạp hoặc khi tính: RMSNorm của Gemma trong vLLM truyền `self.weight.float() + 1.0` cho kernel. Gemma còn khác Llama ngay ở embedding: đầu ra của embedding được nhân với $\sqrt{d}$ (`embed_scale = hidden_size**0.5` trong `transformers`).

**QK-norm.** Nếu chuẩn của $q$ và $k$ lớn dần trong lúc huấn luyện, điểm $q \cdot k/\sqrt{d_{head}}$ lớn dần, softmax bão hòa thành gần one-hot, và gradient qua nó gần bằng 0 ở mọi chỗ (mục 8.3–8.6, bài 1). Báo cáo của OLMo 2 viết rằng logit attention quá lớn có thể làm loss phân kỳ. QK-norm (Dehghani và cộng sự, 2023, dùng LayerNorm) chuẩn hóa $q$ và $k$ ngay sau phép chiếu; Qwen3 và OLMo 2 dùng RMSNorm. Với hệ số khuếch đại 1, mỗi vector sau RMSNorm có chuẩn $\sqrt{d_{head}}$, và bất đẳng thức Cauchy–Schwarz cho

$$\left|\frac{q \cdot k}{\sqrt{d_{head}}}\right| \le \frac{\|q\|\,\|k\|}{\sqrt{d_{head}}} = \frac{d_{head}}{\sqrt{d_{head}}} = \sqrt{d_{head}}$$

Với $d_{head} = 128$, mọi điểm nằm trong $[-11{,}3;\, 11{,}3]$ (bỏ qua $\epsilon$). Với hệ số khuếch đại học được $g_q$ của `q_norm` và $g_k$ của `k_norm`, chặn thành $\max|g_q| \cdot \max|g_k| \cdot \sqrt{d_{head}}$, nhưng vẫn không phụ thuộc vào thang đo của luồng residual. RoPE xoay $q$ và $k$ sau bước này và giữ nguyên chuẩn, nên chặn vẫn đúng.

Hai mô hình đặt QK-norm khác nhau. Qwen3 (Yang và cộng sự, 2025) bỏ bias của Q, K, V có ở Qwen2 và dùng `q_norm`, `k_norm` có kích thước `head_dim`, áp lên từng head sau khi tách head (mọi head dùng chung một vector hệ số): $2 \cdot 128 = 256$ tham số mỗi lớp.

OLMo 2 chuẩn hóa cả phép chiếu trước khi tách head: `q_norm` có kích thước $H \cdot d_{head}$ ($H$ head query) và `k_norm` có kích thước $H_{kv} \cdot d_{head}$ ($H_{kv}$ head key/value), nên RMS được lấy trên mọi head cùng lúc: $4\,096 + 4\,096$ tham số mỗi lớp với OLMo 2 7B ($H = H_{kv} = 32$). Hai cách cho hàm khác nhau; checkpoint của cách này không nạp được vào code của cách kia, dù cùng mang tên `q_norm`.

Báo cáo của OLMo 2 đo hiệu ứng trên chuẩn của gradient: riêng chuẩn hóa đầu ra của sublayer hay riêng QK-norm đều không cho kết quả tốt, còn khi dùng cả hai thì độ "gai" (spike score) của chuẩn gradient giảm từ 0,108 xuống 0,069.

:::question qk-norm-bound

:::question gemma-offset

## Chuẩn hóa tốn bao nhiêu

**Tham số.** Mỗi RMSNorm có $d$ tham số. Llama 3 8B có hai lớp mỗi khối và một lớp cuối: $(2 \cdot 32 + 1) \cdot 4\,096 = 266\,240$ tham số, 0,0033 % của 8 030 261 248.

Qwen3 8B thêm QK-norm: $36 \cdot (2 \cdot 4\,096 + 2 \cdot 128) + 4\,096 = 308\,224$. OLMo 2 7B: $32 \cdot (2 \cdot 4\,096 + 4\,096 + 4\,096) + 4\,096 = 528\,384$. Gemma 2 9B với bốn lớp mỗi khối: $(4 \cdot 42 + 1) \cdot 3\,584 = 605\,696$. Các con số này không phải ước lượng: cộng chúng với phần attention, MLP và embedding tính từ config cho đúng tổng mà Hugging Face công bố cho mỗi checkpoint (8 190 735 360 với Qwen3 8B, 7 298 617 344 với OLMo 2 7B; bài 3 làm phép đếm đầy đủ). Hệ số của chuẩn hóa thường không bị weight decay (mục 5.3, bài 1).

**Tính toán.** Mỗi token tốn khoảng $4d$ phép tính cho một lớp chuẩn hóa (bình phương, cộng, nhân với nghịch đảo căn, nhân hệ số), không đáng kể so với khoảng $2N$ FLOP mỗi token của cả mô hình (bài 3).

**Byte.** Thứ chuẩn hóa tốn là băng thông bộ nhớ. Với mỗi token, một lớp chuẩn hóa đọc $d$ phần tử và ghi $d$ phần tử: ở BF16 với $d = 4\,096$ là 8 KiB đọc và 8 KiB ghi cho khoảng $4 \cdot 4\,096$ phép tính, cỡ 1 FLOP mỗi byte. Tensor core của một GPU hiện đại làm được nhiều FLOP hơn thế rất nhiều lần trong thời gian đọc một byte từ bộ nhớ chính (mục 14, bài 2 tính tỉ lệ này cho từng GPU), nên thời gian của chuẩn hóa là thời gian chuyển dữ liệu: phép toán bị giới hạn bởi băng thông bộ nhớ (memory-bound).

Cách giảm nó là bớt số lần đọc ghi, không phải bớt phép tính.

**Add + norm gộp.** Trong khối pre-norm, mỗi phép cộng residual được theo ngay bởi một lớp chuẩn hóa. Viết riêng thành hai kernel, kernel cộng đọc $x$ và residual rồi ghi residual mới, kernel chuẩn hóa đọc lại residual mới rồi ghi đầu ra: 5 tensor $n \times d$ đi qua bộ nhớ. Gộp thành một kernel thì residual mới không phải đọc lại: 4 tensor. Với $d = 4\,096$, BF16 và một token, cộng cả một lần đọc hệ số khuếch đại, là 49 152 byte so với 40 960 byte: bớt một tensor $d$ phần tử mỗi token, 1/6 tổng số byte.

vLLM viết khối decoder quanh kernel này: mỗi lớp chuẩn hóa nhận `(hidden_states, residual)` và trả về cặp mới. Bản cài đặt tham chiếu bằng PyTorch của `fused_add_rms_norm` cộng hai đầu vào ở FP32, ghi residual mới bằng cách làm tròn tổng đó về dtype của đầu vào, và chuẩn hóa **tổng FP32** chứ không phải residual đã làm tròn.

Residual mới vì vậy giống hệt từng bit với hai bước riêng của Hugging Face, vì phép cộng BF16 của PyTorch cũng tính tổng ở FP32 rồi làm tròn một lần. Đầu vào của phép chuẩn hóa thì khác nhau trung bình 0,23 ULP mỗi phần tử, đủ để đẩy kết quả sang số BF16 kế bên ở 22,3 % phần tử. Số liệu đo trên 2 048 token, $d = 4\,096$, residual có độ lệch chuẩn 4 và phần cộng vào có độ lệch chuẩn 0,5.

Kernel CUDA mà vLLM thật sự chạy lại làm khác bản tham chiếu: nó cộng ở BF16 và chuẩn hóa residual đã làm tròn, nhưng nhân hệ số ở FP32 rồi làm tròn một lần như Gemma. Trên cùng dữ liệu, đầu ra của nó vẫn khác Hugging Face ở 25,6 % phần tử, lần này vì thứ tự ép kiểu. Kết quả của engine suy luận và của bản tham chiếu Hugging Face vì vậy chỉ so được với dung sai, không so được từng bit.

Megatron-LM (Shoeybi và cộng sự, 2019), thư viện huấn luyện của NVIDIA, có tùy chọn `fp32_residual_connection` để giữ hẳn luồng residual ở FP32 khi huấn luyện BF16 hay FP16.

:::question norm-cost

## Bài tập

Bài tập dùng PyTorch trên CPU:

- `rms_norm` và `gemma_rms_norm`: khớp từng bit với `LlamaRMSNorm` và `GemmaRMSNorm` ở BF16, khác nhau ở thứ tự ép kiểu và hệ số $1 + w$.
- `layer_norm`: tính ở FP32 với phương sai hai lượt, ép kiểu một lần.
- `fused_add_rms_norm`: residual mới và đầu ra chuẩn hóa theo cách của vLLM.
- `sequential_mean_square`: trung bình bình phương cộng dồn tuần tự trong một dtype cho trước.
- `norm_param_count` và `norm_traffic_bytes`: tham số chuẩn hóa của một config (kể cả QK-norm và LayerNorm có bias) và số byte của add + norm gộp và không gộp.

Test kiểm tra từng bit so với mã của Hugging Face chép vào test, so với `F.layer_norm`, rằng cộng dồn BF16 của bài ra đúng 0,5, và các con số 266 240; 528 384; 605 696 của bài.

:::exercise norms-in-the-block

## Tóm tắt

- Pre-norm không chuẩn hóa luồng residual, nên cần một lớp chuẩn hóa cuối trước `lm_head`. Vai trò của mỗi lớp nằm ở code forward, không ở tên.
- Muốn trùng từng bit với một bản cài đặt khác thì phải trùng cả thứ tự ép kiểu. Biến cộng dồn phải ở FP32: cộng dồn tuần tự ở BF16 làm trung bình bình phương chỉ còn khoảng một nửa.
- $\epsilon$ và quy ước $1 + w$ của Gemma là một phần của checkpoint; sai thì không có lỗi nào được báo.
- QK-norm chặn điểm attention, không để nó theo thang đo của luồng residual.
- Chuẩn hóa ít tham số và ít phép tính, nhưng tốn băng thông bộ nhớ; gộp nó với phép cộng residual bớt được một lần đọc.
