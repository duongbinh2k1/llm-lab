# KV cache hoạt động thế nào

Ba bài trước dựng attention như một phép tính trên cả chuỗi. Nhưng một LLM khi phục vụ người dùng không xử lý một chuỗi cố định: nó **sinh** từng token, và mỗi token mới lại là đầu vào của bước sau. Bài này chỉ ra rằng làm điều đó một cách ngây thơ lãng phí gần như toàn bộ công sức, rằng phần lãng phí có thể lưu lại, đó là **KV cache**, và cài nó sao cho kết quả trùng khớp với việc tính lại từ đầu.

## Vòng lặp sinh ngây thơ

Sinh văn bản theo kiểu greedy (luôn chọn token có logit lớn nhất):

```python
tokens = list(prompt)
for _ in range(n_new):
    logits = model.forward(tokens)          # (len(tokens), vocab)
    tokens.append(int(np.argmax(logits[-1])))
```

Mỗi bước chạy model trên **toàn bộ** chuỗi, rồi chỉ dùng **hàng cuối** của logits. Với prompt $P$ token và $T$ token cần sinh, bước thứ $s$ (đếm từ 0) xử lý $P + s$ token. Tổng số lượt token đi qua model:

$$\sum_{s=0}^{T-1} (P + s) = TP + \frac{T(T-1)}{2}$$

bậc hai theo $T$. Phần attention bên trong mỗi bước còn tệ hơn, vì nó lại là bậc hai theo độ dài: tổng chi phí attention là bậc ba. Và gần như tất cả là tính lại những thứ đã tính ở bước trước.

## Quan sát then chốt: quá khứ không đổi

Xét một decoder có mask nhân quả. Ta khẳng định: **trạng thái ẩn của vị trí $i$ ở mọi layer chỉ phụ thuộc vào các token $1..i$**. Chứng minh bằng quy nạp theo layer:

- **Layer 0** (embedding): $x_i^{(0)}$ là embedding của token $t_i$ cộng embedding vị trí $i$. Chỉ phụ thuộc $t_i$.
- **Từ layer $\ell$ lên $\ell + 1$**: giả sử mọi $x_j^{(\ell)}$ chỉ phụ thuộc $t_1..t_j$. Query của vị trí $i$ tính từ $x_i^{(\ell)}$; nhờ mask, nó chỉ nhìn các key, value của vị trí $j \le i$, mà các key, value đó tính từ $x_j^{(\ell)}$, chỉ phụ thuộc $t_1..t_j \subseteq t_1..t_i$. Các phần còn lại của block (residual, norm, MLP) chạy trên từng vị trí riêng rẽ. Vậy $x_i^{(\ell+1)}$ chỉ phụ thuộc $t_1..t_i$.

Hệ quả: khi nối thêm token $t_{n+1}$, mọi $x_i^{(\ell)}$ với $i \le n$ **giữ nguyên**, và do đó mọi key $k_i^{(\ell)} = \mathrm{norm}(x_i^{(\ell)}) W_K$ và value $v_i^{(\ell)}$ cũng giữ nguyên. Tính chúng một lần, lưu lại, dùng mãi.

:::question why-cache-valid

### Cache gì, không cache gì

- **K và V của mọi token cũ, ở mọi layer, mọi KV head:** cần, vì query của mọi token sau còn nhìn vào chúng.
- **Q của token cũ:** không cần. Query của vị trí $i$ chỉ dùng để tính đầu ra ở vị trí $i$, mà đầu ra đó đã tính xong ở bước trước và không bao giờ cần lại: ta chỉ cần logits của token **mới nhất**.
- **Đầu ra attention, MLP của token cũ:** cũng không cần, vì cùng lý do.

Mỗi bước decode vì thế chỉ đưa **một** token qua model: một hàng $x$, một query, một key và một value mới mỗi layer. Key và value mới được ghi thêm vào cache, và query mới nhìn vào **toàn bộ** cache, kể cả chính nó.

Widget dưới đây chạy từng bước một prompt 4 token qua 2 layer. Kéo thanh "Bước" hoặc bấm "Chạy" và theo dõi: prefill ghi 4 ô cùng lúc; mỗi bước decode chỉ ghi đúng một ô mới ở mỗi layer; và token vừa sinh (viền xanh) chỉ vào cache ở bước **sau**, khi nó được đưa vào model. Bảng cuối đếm số vector K, V phải tính, có và không có cache.

:::widget cache-growth {"prompt": 4, "generate": 8, "layers": 2}

:::question projection-count

## Thuật toán: prefill rồi decode

```python
cache = KVCache(n_layers, n_heads, max_len, head_dim)

# Prefill: cả prompt một lần, ghi K, V của mọi token prompt vào cache.
logits = forward_with_cache(model, prompt, cache)
tokens = list(prompt)

for step in range(n_new):
    tokens.append(int(np.argmax(logits[-1])))
    if step < n_new - 1:
        # Decode: chỉ token vừa sinh, ở vị trí len(cache).
        logits = forward_with_cache(model, tokens[-1:], cache)
```

Bên trong `forward_with_cache`, với $n$ token mới đứng sau $c$ token đã cache:

1. **Nhúng** các token mới ở vị trí $c, c+1, \ldots, c+n-1$, không phải $0..n-1$.
2. Với mỗi layer: tính $q, k, v$ của token mới; **ghi** $k, v$ vào cache của layer đó; tính attention của $q$ với **mọi** key, value trong cache (cũ và mới); phần còn lại của block như thường.
3. Sau layer cuối: tăng độ dài cache thêm $n$, tính logits.

Mask: $n$ query, $c + n$ key, và query là các vị trí **cuối**, đúng trường hợp `np.tril(..., k=n_k - n_q)` của bài 2. Khi $n = 1$ mask toàn `True` và có thể bỏ, nhưng khi prefill theo khúc ($n > 1$, $c > 0$) thì bắt buộc.

:::question decode-step-order

### Vị trí: lỗi im lặng thứ nhất

Với positional embedding học được, token ở vị trí $p$ nhận `pos_emb[p]`. Với RoPE, $q$ và $k$ được xoay theo góc tỉ lệ với $p$. Trong cả hai trường hợp, token mới phải dùng **vị trí tuyệt đối** $c$, bằng số token đã có trong cache. Gọi `embed(tokens)` mặc định từ vị trí 0 thì mọi token decode đều "ở vị trí 0": code chạy, kích thước đúng, logits sai, và văn bản sinh ra lặp lại hoặc vô nghĩa.

Với RoPE còn một điểm tinh tế: key được lưu **sau khi đã xoay** theo vị trí của chính nó. Không bao giờ phải xoay lại key cũ, vì góc xoay của nó không phụ thuộc vào token mới.

## Prefill và decode: hai chế độ rất khác nhau

| | Prefill | Decode |
|---|---|---|
| Token mỗi lượt | cả prompt, hàng trăm tới hàng chục nghìn | 1 mỗi chuỗi |
| Phép nhân chính | ma trận × ma trận ($P \times d$ nhân $d \times d$) | vector × ma trận ($1 \times d$ nhân $d \times d$) |
| Giới hạn bởi | tính toán (compute-bound) | băng thông bộ nhớ (memory-bound) |
| Song song theo token | có | không, tuần tự theo bản chất |
| Chỉ số người dùng thấy | **TTFT** (time to first token) | **TPOT / ITL** (thời gian mỗi token tiếp theo) |

Vì sao decode bị giới hạn bởi bộ nhớ: mỗi bước, mọi trọng số của model phải được đọc từ HBM vào chip để nhân với **một** vector. Mỗi trọng số được dùng cho đúng một phép nhân cộng (2 FLOP cho 2 byte ở BF16). GPU hiện đại làm được hàng trăm FLOP trong thời gian đọc một byte, nên phần lớn thời gian là chờ dữ liệu. Ngoài trọng số, bước decode còn đọc **toàn bộ KV cache** của chuỗi.

Từ đó có một cận dưới rất hữu ích: thời gian một bước decode ở batch 1 không thể nhỏ hơn

$$t_{\text{step}} \ge \frac{\text{byte trọng số} + \text{byte KV cache}}{\text{băng thông bộ nhớ}}$$

Prefill thì ngược lại: trọng số được đọc một lần và dùng cho cả $P$ token, nên có đủ phép tính để GPU bận rộn.

:::question decode-lower-bound

Đây cũng là lý do **batching** quan trọng với decode: gom $B$ chuỗi vào cùng một bước thì trọng số chỉ đọc một lần cho $B$ token. Nhưng KV cache thì **không** chia sẻ được giữa các chuỗi: mỗi chuỗi có cache riêng, phải đọc riêng. Khi batch lớn và ngữ cảnh dài, đọc KV cache trở thành phần lớn thời gian, và bộ nhớ dành cho cache trở thành giới hạn số chuỗi chạy đồng thời. Bài sau sẽ tính chính xác con số đó; mục 18 (KV Cache Management) và 19 (Scheduling & Batching) của roadmap xây trên nó.

## Bố trí bộ nhớ

Cách đơn giản nhất để "thêm vào cache" là nối mảng:

```python
self.k[layer] = np.concatenate([self.k[layer], k_new], axis=1)   # đừng làm thế
```

Mỗi lần nối, NumPy (hay `torch.cat`) cấp phát một mảng mới và **chép toàn bộ** cache cũ sang. Bước thứ $t$ chép $t$ vector, nên sinh $T$ token tốn tổng cộng khoảng $T^2/2$ lần chép mỗi layer: biến một thao tác $O(1)$ thành $O(T)$, thêm vào đúng lượng dữ liệu mà attention vốn đã phải đọc. Trên GPU còn kèm theo cấp phát bộ nhớ liên tục và phân mảnh.

Cách đúng: **cấp phát trước** một mảng cho độ dài tối đa, giữ một biến đếm độ dài, và ghi vào chỗ trống:

```python
self.keys = np.zeros((n_layers, n_heads, max_len, head_dim))
...
self.keys[layer, :, length : length + n] = k_new          # ghi tại chỗ
return self.keys[layer, :, : length + n]                  # view, không chép
```

Hugging Face Transformers có cả hai: `DynamicCache` nối tensor mỗi bước (tiện, linh hoạt), `StaticCache` cấp phát trước (cần cho `torch.compile` và CUDA graph, vì hình dạng tensor không đổi). Cấp phát trước cho **mỗi request** một vùng `max_len` thì lãng phí khi phần lớn request ngắn hơn nhiều: đó là vấn đề mà PagedAttention (vLLM) giải quyết bằng cách chia cache thành các trang nhỏ, cấp phát theo nhu cầu, như bộ nhớ ảo của hệ điều hành.

:::question cache-facts

## Có trùng khớp thật không?

Về mặt toán học, decode có cache và decode tính lại từ đầu cho **đúng cùng** một kết quả: phần chứng minh ở trên là chặt chẽ. Về mặt số học thì không hẳn. Bản có cache tính $q \cdot k$ bằng một phép nhân $1 \times d$ với $d \times n$; bản không cache tính cùng tích đó bên trong một phép nhân $n \times d$ với $d \times n$. Thư viện BLAS hay kernel GPU chia khối và cộng dồn theo thứ tự khác nhau tùy hình dạng ma trận, và như module Numerical Computing đã chỉ ra, phép cộng float không có tính kết hợp. Hai kết quả lệch nhau ở vài bit cuối.

Ở FP64 trong bài tập này, độ lệch cỡ $10^{-15}$, vô hại. Ở BF16 trên GPU, độ lệch lớn hơn nhiều, và thỉnh thoảng đủ để đổi argmax khi hai token có logit gần bằng nhau. Một khi một token khác đi, phần còn lại của câu trả lời rẽ sang hướng khác. Đó chính là việc **thiếu** batch invariance mà module trước đã bàn: cùng prompt, cùng seed, nhưng chạy riêng hay chạy chung batch, có cache hay không, có thể cho văn bản khác nhau. Test kiểm tra cache vì thế so logits với **dung sai**, và so chuỗi token trên một model mà khoảng cách giữa các logit hàng đầu lớn hơn hẳn sai số.

## Bài tập

Cài `KVCache` cấp phát trước, `forward_with_cache` cho prefill, khúc và decode, và `generate` có cache, trên một decoder nhỏ có sẵn. Test ẩn so logits với bản tính lại từ đầu ở mọi bước, đếm số token được chiếu qua mỗi layer, và kiểm tra cache không bị cấp phát lại.

:::exercise implement-kv-cache

## Tóm tắt

- Với mask nhân quả, trạng thái ẩn ở vị trí $i$ chỉ phụ thuộc token $1..i$, nên K, V của token cũ không bao giờ đổi: lưu chúng lại.
- Cache K và V mọi layer, mọi KV head; không cần Q hay đầu ra của token cũ.
- Prefill đưa cả prompt qua một lần; mỗi bước decode đưa đúng một token mới, ở vị trí bằng độ dài cache, với mask lệch cho khúc nhiều token.
- Prefill compute-bound (TTFT); decode memory-bound, cận dưới mỗi bước là (byte trọng số + byte KV cache) / băng thông.
- Cấp phát cache trước và ghi tại chỗ; nối mảng mỗi bước biến chi phí thành bậc hai.
- Kết quả trùng khớp về toán học, nhưng chỉ tới sai số làm tròn về số học.
