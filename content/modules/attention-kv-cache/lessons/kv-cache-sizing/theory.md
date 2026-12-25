# Tính kích thước KV cache

Bài trước cho thấy KV cache biến việc sinh token từ bậc hai thành tuyến tính. Cái giá của nó là bộ nhớ, và với ngữ cảnh dài thì cái giá đó lớn tới mức nó trở thành tài nguyên chính mà mọi hệ thống phục vụ LLM phải quản lý: nó quyết định chạy được bao nhiêu request cùng lúc, ngữ cảnh dài tối đa bao nhiêu, và mỗi bước decode chậm tới đâu. Bài này tính chính xác con số đó.

## Công thức

Mỗi token, ở mỗi layer, cache giữ một vector key và một vector value cho mỗi **KV head**:

$$\text{byte mỗi token} = 2 \times L \times H_{kv} \times d_{head} \times b$$

- $2$: một cho K, một cho V.
- $L$: số layer (`num_hidden_layers`).
- $H_{kv}$: số KV head (`num_key_value_heads`): bằng số query head với MHA, ít hơn với GQA, 1 với MQA.
- $d_{head}$: kích thước mỗi head (`head_dim`, thường là `hidden_size / num_attention_heads`).
- $b$: số byte mỗi phần tử: 2 cho BF16/FP16, 1 cho FP8.

Bộ nhớ của cả batch:

$$\text{byte KV cache} = \text{byte mỗi token} \times \text{số token mỗi chuỗi} \times \text{batch}$$

Lưu ý những gì **không** có trong công thức: số query head, `hidden_size` (ngoài việc suy ra $d_{head}$), kích thước MLP, kích thước vocabulary. Hai model cùng số tham số có thể có KV cache chênh nhau nhiều lần.

### Llama 3 8B, từng bước

`config.json` của Llama 3 8B ghi: `num_hidden_layers: 32`, `num_attention_heads: 32`, `num_key_value_heads: 8`, `hidden_size: 4096`. Vậy $d_{head} = 4096 / 32 = 128$, và ở BF16:

$$2 \times 32 \times 8 \times 128 \times 2 = 131\,072 \text{ byte} = 128 \text{ KiB mỗi token}$$

| Ngữ cảnh | Một chuỗi |
|---|---|
| 2K | 256 MiB |
| 8K | 1 GiB |
| 32K | 4 GiB |
| 128K | 16 GiB |

Ngữ cảnh 128K tốn 16 GiB cho **một** chuỗi, ngang toàn bộ trọng số của model (8 tỉ tham số × 2 byte ≈ 16 GB). Với ngữ cảnh dài, KV cache không còn là chi tiết phụ.

:::question bytes-per-token

### Các model thật

| Model | $L$ | Query head | KV head | $d_{head}$ | Mỗi token (BF16) | 128K, 1 chuỗi |
|---|---|---|---|---|---|---|
| Llama 2 7B (MHA) | 32 | 32 | 32 | 128 | 512 KiB | 64 GiB |
| Llama 3 8B (GQA) | 32 | 32 | 8 | 128 | 128 KiB | 16 GiB |
| Llama 3 70B (GQA) | 80 | 64 | 8 | 128 | 320 KiB | 40 GiB |
| Qwen2.5 7B (GQA) | 28 | 28 | 4 | 128 | 56 KiB | 7 GiB |
| Mistral NeMo 12B (GQA) | 40 | 32 | 8 | 128 | 160 KiB | 20 GiB |
| Falcon 7B (MQA) | 32 | 71 | 1 | 64 | 8 KiB | 1 GiB |
| DeepSeek-V3 (MLA) | 61 | 128 | (latent) | 512 + 64 | 68,6 KiB | 8,6 GiB |

Vài điều đáng chú ý:

- **Llama 2 7B và Llama 3 8B** gần như cùng kích thước, nhưng chuyển từ MHA sang GQA-8 giảm cache 4 lần. Llama 2 7B gốc chỉ hỗ trợ ngữ cảnh 4K; cache 128K của nó (64 GiB) không vừa một GPU 80 GB cùng với trọng số.
- **Llama 3 70B** lớn gấp 9 lần 8B về tham số nhưng cache mỗi token chỉ gấp 2,5 lần: số KV head vẫn là 8, chỉ có số layer tăng.
- **Mistral NeMo** có `hidden_size: 5120` và 32 head, nhưng $d_{head} = 128$, **không phải** $5120 / 32 = 160$: config ghi rõ `head_dim: 128`. Luôn đọc `head_dim` trước khi tự chia.
- **DeepSeek-V3** có `num_key_value_heads: 128`, nhưng vì dùng MLA nên con số đó không liên quan tới cache: mỗi token mỗi layer chỉ lưu một latent 512 chiều và một key RoPE 64 chiều, $61 \times 576 \times 2 = 70\,272$ byte. Áp công thức GQA máy móc (128 KV head, và vì config không có `head_dim` nên $d_{head} = 7168 / 128 = 56$) sẽ ra $2 \times 61 \times 128 \times 56 \times 2 \approx 1{,}75$ MB mỗi token, sai khoảng 25 lần.

Widget bên dưới tính các con số này cho một số preset có sẵn (hoặc cấu hình tự nhập), cho phép sửa từng tham số, đổi kiểu phần tử, và so sánh với các biến thể attention khác của cùng kiến trúc:

:::widget kv-cache-calculator {"preset": "llama-3-8b", "context": 8192, "budget": 60}

### Đọc config.json cho đúng

Hàm tính KV cache trong một hệ thống thật đọc thẳng `config.json`, và các config không đồng nhất:

- `num_key_value_heads` có thể **thiếu** hoặc `null` (các model MHA cũ): nghĩa là bằng `num_attention_heads`.
- `head_dim` có thể có, có thể thiếu, có thể `null`: thiếu thì mới chia `hidden_size / num_attention_heads`.
- `sliding_window` có thể có giá trị nhưng bị tắt: Qwen2.5 ghi `sliding_window: 131072` cùng `use_sliding_window: false`. Mistral 7B v0.1 dùng cửa sổ 4096; v0.2 trở đi đặt `sliding_window: null`.
- MLA nhận ra qua `kv_lora_rank` và `qk_rope_head_dim`, và phải được kiểm tra **trước** công thức GQA.
- Nhiều model mới xen kẽ layer cửa sổ và layer toàn cục (Gemma 2, Gemma 3), có trường riêng mô tả layer nào là loại nào. Khi đó phải tính riêng từng loại layer rồi cộng lại.

:::question config-reading

Bài tập đầu tiên của bài này là viết hàm đó.

:::exercise implement-kv-size

## Bao nhiêu chuỗi vừa bộ nhớ?

Bộ nhớ GPU được chia cho trọng số, activation tạm thời, và phần còn lại cho KV cache. Ví dụ Llama 3 8B trên một H100 80 GB với vLLM:

- `nvidia-smi` báo khoảng 81 559 MiB, tức gần 79,6 GiB. Đặt `gpu_memory_utilization=0.9` thì vLLM được dùng khoảng 71,7 GiB. Giá trị mặc định đổi theo phiên bản: ở vLLM 0.35.0 là 1,0 khi bật extensible KV cache, ngược lại là 0,92.
- Trọng số BF16: khoảng $16 \times 10^9$ byte $\approx 15$ GiB.
- Activation, workspace, CUDA graph: vài GiB tới hơn chục GiB, tùy batch tối đa và cấu hình.

Còn lại cỡ **50 GiB** cho cache (con số chính xác phụ thuộc phiên bản và cấu hình). Đây là con số vLLM in ra lúc khởi động dưới dạng "số block KV cache" hay "maximum concurrency". Với 1 GiB mỗi chuỗi 8K, ta có tối đa 50 chuỗi 8K chạy đồng thời; ở 128K thì chỉ còn 3.

Tổng quát, với ngân sách $M$ byte:

$$B_{max} = \left\lfloor \frac{M}{\text{byte mỗi token} \times \text{số token mỗi chuỗi}} \right\rfloor$$

Số chuỗi tỉ lệ nghịch với độ dài ngữ cảnh. Nhân đôi ngữ cảnh chia đôi batch, và batch nhỏ thì GPU kém hiệu quả, như phần sau sẽ chỉ ra. Đây là lý do mọi kỹ thuật ở bài 3 (GQA, MLA, cửa sổ) đều được đánh giá bằng "bao nhiêu chuỗi vừa bộ nhớ" chứ không chỉ "bao nhiêu byte".

:::question budget-sequences

### Phân mảnh: vì sao con số thật còn tệ hơn

Công thức trên giả định mỗi chuỗi chỉ chiếm đúng số token nó có. Các hệ thống đời đầu cấp phát trước cho mỗi request một vùng liên tục đủ cho **độ dài tối đa** có thể đạt, vì không biết trước câu trả lời dài bao nhiêu. Một request cho phép 32K token nhưng chỉ dùng 2K vẫn giữ chỗ cho 32K. Bài báo vLLM (Kwon và cộng sự, 2023) đo được rằng trong các hệ thống như vậy, chỉ khoảng 20-38% bộ nhớ KV cache thực sự chứa trạng thái của token; phần còn lại bị giữ chỗ trước hoặc phân mảnh.

PagedAttention giải quyết việc này như bộ nhớ ảo: chia cache thành các block nhỏ cố định (ví dụ 16 token), cấp phát block khi chuỗi dài thêm, và một bảng ánh xạ từ vị trí logic sang block vật lý. Lãng phí chỉ còn ở block cuối cùng chưa đầy của mỗi chuỗi. Mục 18.1, bài 1 sẽ cài nó.

## Cache và thời gian decode

Bài trước đưa ra cận dưới cho một bước decode: mọi byte cần đọc chia cho băng thông. Với batch $B$ chuỗi, mỗi chuỗi có $n$ token trong cache:

$$t_{\text{step}} \ge \frac{\text{byte trọng số} + B \times n \times \text{byte mỗi token}}{\text{băng thông}}$$

Trọng số được chia sẻ giữa mọi chuỗi trong batch; KV cache thì không. Llama 3 8B (16 GB trọng số), ngữ cảnh 8K (1 GiB cache mỗi chuỗi), H100 3,35 TB/s:

| Batch | Byte đọc mỗi bước | $t_{\text{step}}$ tối thiểu | Token/s tối đa (cả batch) |
|---|---|---|---|
| 1 | 16 GB + 1,07 GB | 5,1 ms | 196 |
| 8 | 16 GB + 8,6 GB | 7,3 ms | 1 090 |
| 32 | 16 GB + 34,4 GB | 15,0 ms | 2 129 |

Từ batch 1 lên 32, thông lượng tăng gần 11 lần trong khi mỗi bước chỉ chậm đi 3 lần, vì trọng số đọc một lần được dùng cho 32 token. Nhưng ở batch 32 với ngữ cảnh 8K, KV cache đã chiếm hơn hai phần ba số byte phải đọc. Ngữ cảnh càng dài, phần KV càng lấn át, và lợi ích của batching càng giảm. Đó là lý do giảm KV cache (GQA, MLA, FP8) không chỉ tiết kiệm bộ nhớ mà còn trực tiếp làm decode nhanh hơn.

:::question batch-step-time

Cùng cấu hình đó nếu Llama 3 8B dùng MHA (32 KV head, cache gấp 4): mỗi bước ở batch 32 phải đọc $16 + 137{,}4$ GB, cận dưới khoảng 46 ms, chậm gấp ba GQA-8, và đó là nếu nó còn vừa bộ nhớ.

## Thu nhỏ cache

Mỗi số hạng của công thức là một cách thu nhỏ cache, và mỗi cách có một cái giá:

| Cách | Số hạng giảm | Cái giá |
|---|---|---|
| GQA / MQA | $H_{kv}$ | Chất lượng giảm nhẹ (GQA) tới rõ rệt (MQA); phải huấn luyện hoặc uptrain |
| MLA | thay $2 H_{kv} d_{head}$ bằng latent + RoPE key | Kiến trúc phức tạp hơn, kernel riêng; phải huấn luyện từ đầu hoặc chuyển đổi |
| Sliding window | số token mỗi chuỗi, chặn trên bởi $W$ | Layer cửa sổ không nhìn xa trực tiếp; thường xen kẽ với layer toàn cục |
| Lượng tử hóa KV | $b$ | Sai số trong attention, nhất là với key có các kênh giá trị lớn |
| Chia sẻ prefix | số chuỗi giữ bản sao riêng | Chỉ có lợi khi nhiều request chung prompt (system prompt, few-shot) |

Lượng tử hóa KV cache là cách duy nhất trong bảng giảm **byte mỗi token** mà không cần huấn luyện lại (chia sẻ prefix cũng không cần, nhưng nó giảm số bản sao chứ không giảm byte mỗi token). FP8 (E4M3 hoặc E5M2, như ở mục 2.6, bài 1) chia đôi cache và được vLLM, TensorRT-LLM hỗ trợ sẵn, thường với một scale cho mỗi tensor. Các phương pháp 4 bit hay 2 bit cần cẩn thận hơn: KIVI (Liu và cộng sự, 2024) chỉ ra rằng key có vài **kênh** (chiều) mang giá trị lớn ổn định, nên lượng tử hóa key theo kênh còn value theo token.

Các cách kết hợp với nhau: GQA-8 với cache FP8 cho Llama 3 8B tốn 64 KiB mỗi token, nhỏ hơn MHA BF16 tám lần.

:::question shrink-facts

## Dự đoán rồi đo

Bài trước đếm số lượt token đi qua model. Prompt $P$ token, sinh $T$ token:

- không cache: $\sum_{s=0}^{T-1}(P + s) = TP + \frac{T(T-1)}{2}$;
- có cache: $P + (T - 1)$.

Nếu thời gian tỉ lệ với số lượt token, tỉ lệ giữa hai con số là tốc độ tăng. Trước khi đo, hãy dự đoán:

:::question predict-speedup

Rồi đo. Bài tập dưới đây chạy cả hai bản trên cùng một model nhỏ trong cùng một lần chạy. Kết quả đo được sẽ **thấp hơn nhiều** con số dự đoán, thường chỉ vài lần. Không phải vì cache kém hiệu quả, mà vì mô hình "thời gian tỉ lệ với số token" bỏ qua một số hạng:

$$t \approx \underbrace{a \times \text{số lần gọi model}}_{\text{chi phí cố định mỗi bước}} + \underbrace{c \times \text{số lượt token}}_{\text{chi phí theo token}}$$

Cả hai bản đều gọi model $T$ lần. Bản có cache gần như chỉ còn chi phí cố định: gọi hàm Python, tạo mảng nhỏ, khởi động mỗi phép nhân ma trận cỡ $1 \times d$. Bản không cache thì có thêm $c \times (TP + T^2/2)$, nhưng với model nhỏ $c$ rất nhỏ so với $a$. Một lần đo trên model của bài tập cho $a \approx 0{,}35$ ms và $c \approx 0{,}018$ ms: một lượt 160 token tốn khoảng 3,2 ms, chưa tới 10 lần một lượt 1 token, chứ không phải 160 lần. Tỉ lệ đo được vì vậy nằm xa dưới tỉ lệ đếm token.

Trên GPU với model thật, hiện tượng tương tự xảy ra theo cách khác: decode một token bị giới hạn bởi băng thông (đọc trọng số), còn chạy lại $n$ token thì dùng cùng lượng đọc trọng số đó cho $n$ token. Cho tới khi phép tính trở thành nút cổ chai, chạy lại cả chuỗi tốn **gần như cùng thời gian** với chạy một token. Đó là lý do speculative decoding hoạt động: kiểm tra vài token đoán trước chỉ đắt hơn sinh một token một ít (mục 17.1, bài 1 đo được thêm gần một phần tư ở batch 8).

Bài học: đếm FLOP hay đếm token cho cận trên của lợi ích, không cho con số thật. Muốn dự đoán đúng phải biết nút cổ chai nằm ở đâu. Mục 14, bài 2 xây chính công cụ đó: roofline.

:::exercise benchmark-kv-cache

:::question measured-gap

## Tóm tắt

- Byte KV cache mỗi token $= 2 \times L \times H_{kv} \times d_{head} \times b$; nhân với số token mỗi chuỗi và batch.
- Llama 3 8B: 128 KiB mỗi token, 1 GiB ở 8K, 16 GiB ở 128K, ngang trọng số.
- Đọc `config.json` cẩn thận: `num_key_value_heads` thiếu nghĩa là MHA, `head_dim` có thể khác `hidden_size / heads`, `sliding_window` có thể bị tắt, MLA có công thức riêng.
- Số chuỗi chạy đồng thời = ngân sách / cache mỗi chuỗi, tỉ lệ nghịch với ngữ cảnh. Cấp phát theo độ dài tối đa lãng phí phần lớn bộ nhớ; PagedAttention sửa điều đó.
- Mỗi bước decode đọc trọng số một lần cho cả batch, nhưng KV cache của từng chuỗi; ngữ cảnh dài thì KV cache lấn át thời gian decode.
- GQA, MLA, cửa sổ, lượng tử hóa, chia sẻ prefix: mỗi cách giảm một số hạng của công thức, mỗi cách một cái giá.
- Đếm token cho tốc độ tăng tối đa; số đo thật thấp hơn vì chi phí cố định mỗi bước. Biết nút cổ chai mới dự đoán đúng.
