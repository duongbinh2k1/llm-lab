# Các biến thể attention: MQA, GQA, MLA, sliding window

Multi-head attention của bài trước (từ đây gọi là **MHA**) là cấu hình của Transformer gốc, GPT-2, GPT-3 và Llama 1. Phần lớn các model lớn ra đời từ 2023 trở đi không dùng nguyên bản nữa (vẫn có ngoại lệ: Llama 2 7B và 13B, Qwen thế hệ đầu, Gemma 7B vẫn là MHA). Llama 2 70B, Llama 3, Mistral và Qwen2/Qwen2.5 dùng GQA; DeepSeek-V2 và V3 dùng MLA; Mistral 7B, Gemma 2 và Gemma 3 thêm sliding window. Lý do không nằm ở chất lượng hay tốc độ training. Nó nằm ở **inference**, cụ thể là ở **KV cache**: thứ mà bài 4 sẽ cài và bài 5 sẽ đo. Bài này giải thích động cơ trước, rồi đi qua từng biến thể.

## Động cơ: decode đọc K và V nhiều hơn là tính

Bài 4 sẽ chỉ ra chi tiết, nhưng ý chính rất đơn giản. Khi sinh từng token, model không tính lại K và V của các token cũ mà giữ chúng trong bộ nhớ GPU, gọi là KV cache. Mỗi token mới cần:

- một query mới cho mỗi head,
- **đọc toàn bộ** K và V đã lưu của mọi token trước, ở mọi layer,
- và với mỗi phần tử K đọc được, chỉ làm vài phép tính: một tích với query rồi cộng dồn.

Đọc nhiều, tính ít: đó là một phép toán **memory-bound**, tốc độ do băng thông bộ nhớ quyết định chứ không do FLOP. Với Llama 3 8B ở ngữ cảnh 8192 token, KV cache của **một** chuỗi là 1 GiB (bài 5 sẽ tính). Mỗi token sinh ra phải đọc hết 1 GiB đó, cộng với toàn bộ trọng số. Nếu model đó dùng MHA thì con số là 4 GiB.

Lượng phải đọc tỉ lệ với **số KV head**. MHA có một KV head cho mỗi query head. Các biến thể dưới đây giảm tỉ lệ đó theo nhiều cách.

## MQA: một KV head cho tất cả

**Multi-Query Attention** (Shazeer, 2019, "Fast Transformer Decoding: One Write-Head is All You Need"): giữ $H$ query head, nhưng chỉ **một** key head và **một** value head dùng chung cho mọi query head.

$$\mathrm{head}_h = \mathrm{Attention}(Q_h, K, V), \qquad h = 1..H$$

KV cache nhỏ đi $H$ lần (32 lần với 32 head). Mỗi phần tử K đọc vào được dùng cho $H$ query, nên số FLOP trên mỗi byte đọc tăng $H$ lần, và decode nhanh hơn hẳn.

Cái giá là chất lượng: mọi head buộc phải nhìn qua cùng một không gian key và value, nên khả năng chuyên môn hóa của các head giảm. Bài báo GQA báo cáo MQA kém MHA thấy rõ và training kém ổn định hơn. PaLM và Falcon 7B dùng MQA; về sau phần lớn chuyển sang GQA.

## GQA: chia query head thành nhóm

**Grouped-Query Attention** (Ainslie và cộng sự, 2023) là điểm giữa: chia $H$ query head thành $G$ nhóm, mỗi nhóm $H/G$ head dùng chung một KV head. $G = H$ là MHA, $G = 1$ là MQA.

```text
H = 8 query head, G = 2 KV head (mỗi nhóm 4 head):

query head:  0  1  2  3 | 4  5  6  7
KV head:        0       |     1
```

Query head $h$ dùng KV head $\lfloor h / (H/G) \rfloor$. Các head **liên tiếp** thuộc cùng nhóm, theo đúng cách ma trận $W_Q$ được cắt cột. Đây là quy ước của mọi cài đặt lớn (Hugging Face `repeat_kv`, vLLM, llama.cpp), và trọng số của model đã được train theo nó. Ghép nhầm kiểu xen kẽ (head 0 với KV 0, head 1 với KV 1, head 2 với KV 0...) vẫn chạy, vẫn ra đúng kích thước, nhưng cho văn bản vô nghĩa.

Với Llama 3 8B ($H = 32$, $G = 8$), KV cache nhỏ hơn MHA 4 lần, và chất lượng gần như bằng MHA. Bài báo GQA còn chỉ ra rằng có thể chuyển một checkpoint MHA đã train thành GQA: gộp các KV head trong mỗi nhóm bằng **trung bình** trọng số của chúng, rồi train tiếp với khoảng 5% lượng tính toán ban đầu (uptraining).

:::question variant-kv-heads

:::question query-to-kv

### Cài GQA

Cách dễ hiểu nhất: lặp mỗi KV head $H/G$ lần cho khớp số query head, rồi chạy attention thường.

```python
def repeat_kv(x, n_rep):                    # (..., G, n, d) -> (..., G*n_rep, n, d)
    return np.repeat(x, n_rep, axis=-3)     # KV 0, KV 0, ..., KV 1, KV 1, ...
```

`np.repeat` lặp **từng phần tử** liền nhau (`[a, a, b, b]`), đúng thứ ta cần. `np.tile` lặp **cả dãy** (`[a, b, a, b]`), tức là kiểu xen kẽ sai ở trên.

Lặp như vậy tạo một bản sao $H/G$ lần lớn hơn của K và V, chính thứ GQA muốn tránh. Kernel thật không sao chép: chúng gom các query của một nhóm lại và cho cả nhóm nhân với cùng một K. Trong NumPy có thể làm điều đó bằng `reshape` query thành `(..., G, H/G, n, d)` rồi để broadcasting lo phần còn lại: K dạng `(..., G, 1, n, d)` được dùng chung cho trục $H/G$ mà không chép.

### Vì sao GQA nhanh: số phép tính trên mỗi byte

Trong decode, với mỗi phần tử K hay V đọc từ bộ nhớ, MHA làm khoảng 2 FLOP (một nhân, một cộng) cho **một** query head. GQA với nhóm $H/G$ head làm việc đó cho $H/G$ query, nên được $2 \cdot H/G$ FLOP trên mỗi phần tử đọc vào. Ở BF16 mỗi phần tử là 2 byte, nên MHA chỉ được khoảng 1 FLOP trên mỗi byte, GQA được $H/G$.

Tỉ lệ FLOP trên byte này gọi là **cường độ tính toán** (arithmetic intensity). Mục 14, bài 2 dùng nó để dự đoán khi nào một phép toán bị giới hạn bởi bộ nhớ và khi nào bởi tính toán. Ở đây chỉ cần nhớ: decode attention có cường độ rất thấp, và GQA nâng nó lên đúng bằng kích thước nhóm.

:::question why-gqa-faster

## MLA: nén K và V vào một vector latent

**Multi-head Latent Attention** (DeepSeek-V2, 2024; cũng dùng trong DeepSeek-V3 và R1) đi theo hướng khác: giữ đủ $H$ head với K, V riêng cho từng head, nhưng **không lưu chúng**. Thay vào đó, mỗi token lưu một vector **latent** nhỏ $c_t$, đủ để dựng lại K và V của mọi head.

1. **Nén**: $c_t = W_{DKV}\, h_t$, với $c_t \in \mathbb{R}^{d_c}$ và $d_c = 512$ (DeepSeek-V3). Chỉ $c_t$ được lưu vào cache.
2. **Giải nén** khi cần: $k_{t,h} = W_{UK}^{(h)} c_t$ và $v_{t,h} = W_{UV}^{(h)} c_t$ cho mỗi head $h$.

Nếu làm đúng như vậy thì mỗi bước decode phải giải nén K, V của mọi token cũ, tốn kém. Mẹo then chốt là **hấp thụ ma trận** (matrix absorption). Vì tích vô hướng là tuyến tính:

$$q_{h}^\top k_{t,h} = q_{h}^\top W_{UK}^{(h)} c_t = \big(W_{UK}^{(h)\top} q_{h}\big)^\top c_t$$

Ta biến đổi **query** một lần (đưa nó vào không gian latent) rồi tính điểm trực tiếp với các $c_t$ đã lưu, không bao giờ dựng lại K. Tương tự, $W_{UV}^{(h)}$ được gộp vào $W_O$, nên V cũng không cần dựng lại. Mọi head vẫn khác nhau (mỗi head có $W_{UK}^{(h)}$ riêng), nhưng chúng cùng đọc **một** cache latent, giống MQA về lượng đọc.

### Vấn đề với RoPE và cách tách riêng

RoPE (mục 8.1, bài 2) xoay $q$ và $k$ theo vị trí: query ở vị trí $m$ thành $R_m q$, key ở vị trí $n$ thành $R_n k_n = R_n W_{UK} c_n$. Điểm trở thành $q^\top R_m^\top R_n W_{UK} c_n = q^\top R_{n-m} W_{UK} c_n$: ma trận xoay nằm **giữa** query và $W_{UK}$. Ta không còn gộp được $W_{UK}$ vào phía query bằng **một** ma trận cố định, vì $R_{n-m}$ khác nhau với từng cặp query và key.

DeepSeek giải quyết bằng **decoupled RoPE**: mỗi query và key có thêm một phần nhỏ riêng $d_R = 64$ chiều mang thông tin vị trí. Phần key này **dùng chung cho mọi head** và được lưu thẳng vào cache bên cạnh $c_t$. Phần còn lại (không xoay) đi qua đường latent và được hấp thụ như trên.

### Bao nhiêu phần tử mỗi token

Với DeepSeek-V3 (128 head; key mỗi head gồm 128 chiều thường cộng 64 chiều RoPE; value mỗi head 128 chiều):

- **MLA** lưu $d_c + d_R = 512 + 64 = 576$ phần tử mỗi token mỗi layer.
- **MHA** cùng số head sẽ lưu $128 \times (128 + 64 + 128) = 40\,960$ phần tử.

Tức là nhỏ hơn khoảng **71 lần**. So với GQA 8 nhóm và head dim 128 ($2 \times 8 \times 128 = 2048$ phần tử), MLA vẫn nhỏ hơn khoảng 3,6 lần, trong khi DeepSeek báo cáo chất lượng ngang hoặc hơn MHA.

:::question mla-ratio

## Sliding window attention

Một hướng khác hẳn: thay vì cắt số head, cắt **số token** được nhìn. Với **sliding window attention** (SWA), query ở vị trí $i$ chỉ nhìn các key ở vị trí $i - W + 1$ tới $i$: một cửa sổ $W$ token gần nhất, kể cả chính nó.

```python
pos_q = np.arange(n_q)[:, None] + (n_k - n_q)   # vị trí tuyệt đối của các query
pos_k = np.arange(n_k)[None, :]
mask = (pos_k <= pos_q) & (pos_k > pos_q - W)   # nhân quả và trong cửa sổ
```

Hai hệ quả:

- **Cache bị chặn trên.** Mỗi layer chỉ cần giữ $W$ token gần nhất, dù chuỗi dài bao nhiêu. Cache trở thành một **bộ đệm vòng** (rolling buffer) kích thước $W$: token ở vị trí $i$ ghi đè lên ô $i \bmod W$. Mistral 7B (v0.1) dùng $W = 4096$.
- **Chi phí mỗi token là $O(W)$** thay vì $O(N)$, và prefill tốn $O(NW)$ thay vì $O(N^2)$.

Nghe như mất hết thông tin ở xa, nhưng không hẳn. Ở layer 1, token $i$ nhìn tới $i - W + 1$. Token $i - W + 1$ đó, ở layer 1, đã nhìn tới $i - 2W + 2$. Nên ở layer 2, thông tin từ $i - 2W + 2$ đã tới được $i$ một cách gián tiếp. Sau $L$ layer, **vùng nhìn** (receptive field) là khoảng $L \times W$ token: Mistral 7B với 32 layer có vùng nhìn lý thuyết khoảng $32 \times 4096 = 131\,072$ token. Thông tin đi qua nhiều bước như vậy bị pha loãng, nên trong thực tế model kém hơn ở những tác vụ cần trích nguyên văn một chi tiết ở rất xa.

Vì thế các model mới thường **xen kẽ** layer cục bộ (sliding window) với layer toàn cục (full attention): Gemma 2 xen kẽ 1:1 với cửa sổ 4096; Gemma 3 dùng 5 layer cục bộ cửa sổ 1024 cho mỗi layer toàn cục. Cache của các layer cục bộ nhỏ và cố định; chỉ các layer toàn cục có cache lớn dần theo ngữ cảnh.

:::question sliding-facts

## Tóm tắt các biến thể

| Biến thể | Phần tử cache mỗi token mỗi layer | Ví dụ model |
|---|---|---|
| MHA | $2 \cdot H \cdot d_{\text{head}}$ | GPT-3, Llama 1, Llama 2 7B/13B |
| GQA ($G$ nhóm) | $2 \cdot G \cdot d_{\text{head}}$ | Llama 2 70B, Llama 3, Mistral, Qwen2.5 |
| MQA | $2 \cdot d_{\text{head}}$ | PaLM, Falcon 7B |
| MLA | $d_c + d_R$ | DeepSeek-V2, V3, R1 |
| Sliding window | như trên, nhưng chỉ $\min(N, W)$ token | Mistral 7B v0.1; Gemma 2, 3 (xen kẽ) |

Hai hướng (ít KV head hơn, ít token hơn) độc lập và có thể kết hợp: Mistral 7B là GQA 8 nhóm **và** sliding window. Widget dưới đây tính dung lượng KV cache cho các model trên. Chọn "DeepSeek-V3 (MLA)" rồi "Llama 2 7B (MHA)" để thấy chênh lệch, và chọn Mistral với ngữ cảnh 32768 để thấy cửa sổ chặn cache lại ở 4096 token.

:::widget kv-cache-calculator {"preset": "deepseek-v3", "context": 32768}

## Bài tập

Cài GQA (tổng quát cho cả MHA và MQA) và mask sliding window, khớp với tham chiếu MHA có lặp KV head.

:::exercise implement-gqa

## Tóm tắt

- Decode đọc toàn bộ KV cache mỗi token, rất ít phép tính trên mỗi byte; lượng đọc tỉ lệ với số KV head.
- MQA: một KV head, cache nhỏ $H$ lần, chất lượng giảm. GQA: $G$ nhóm, head $h$ dùng KV head $\lfloor h/(H/G) \rfloor$ (các head **liên tiếp** chung một nhóm).
- MLA: lưu một latent $d_c$ cộng một key RoPE $d_R$ dùng chung; hấp thụ $W_{UK}$ vào query và $W_{UV}$ vào $W_O$ để không phải dựng lại K, V.
- Sliding window: mỗi query nhìn $W$ token gần nhất; cache bị chặn ở $W$, vùng nhìn khoảng $L \times W$ qua $L$ layer.
