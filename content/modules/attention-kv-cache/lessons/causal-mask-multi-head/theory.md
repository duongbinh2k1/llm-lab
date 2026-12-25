# Mask nhân quả và multi-head attention

Bài trước dựng attention cho một chuỗi mà mọi token nhìn được mọi token. Đó là attention của **encoder** (BERT) hay của một bộ phân loại. Một **language model** sinh văn bản như GPT, Llama hay Qwen thì khác: nó đọc từ trái sang phải, và ở vị trí $i$ chỉ được biết các token $1..i$. Bài này cài ràng buộc đó (mask nhân quả), rồi chuyển sang thứ hai mà mọi Transformer thật đều có: nhiều head chạy song song.

## Language model tự hồi quy

Một decoder-only LM mô hình hóa xác suất của chuỗi bằng quy tắc chuỗi:

$$p(t_1, \ldots, t_N) = \prod_{i=1}^{N} p(t_i \mid t_1, \ldots, t_{i-1})$$

Khi **sinh**, ta làm đúng như công thức: đưa prompt vào, lấy phân phối của token kế tiếp, chọn một token, nối vào, lặp lại. Mỗi bước tự nhiên chỉ thấy quá khứ.

Khi **training**, làm lần lượt như vậy thì quá chậm. Thay vào đó ta đưa cả chuỗi $N$ token vào một lần, và ở **mọi** vị trí $i$ cùng lúc bắt model dự đoán $t_{i+1}$ (gọi là teacher forcing). Một lượt forward cho $N$ dự đoán và $N$ số hạng của loss. Cái giá: vì attention cho mọi token nhìn mọi token, vị trí $i$ có thể **nhìn thấy chính đáp án** $t_{i+1}$ ngay trong đầu vào. Model sẽ học cách chép đáp án thay vì học ngôn ngữ.

## Triệu chứng của rò rỉ tương lai

Rò rỉ là một lỗi im lặng, rất đáng biết mặt:

- Training loss giảm rất nhanh, xuống gần 0, nhanh hơn mọi model "thật" ở cùng kích thước.
- Validation loss (đo cùng cách, cùng rò rỉ) cũng đẹp như vậy.
- Nhưng khi **sinh** từng token, model cho ra rác: lúc sinh không có tương lai để chép, và model chưa bao giờ học cách dự đoán thật.

Cách kiểm tra chắc chắn nhất là một **perturbation test**: đổi token ở vị trí $j$, chạy lại, và khẳng định rằng đầu ra ở mọi vị trí $i < j$ **không đổi một bit**. Test ẩn của bài tập dưới đây làm đúng như vậy.

:::question leak-symptom

## Mask nhân quả

Ràng buộc là: query ở vị trí $i$ chỉ được nhìn key ở vị trí $j \le i$. Viết dưới dạng ma trận boolean $M$ kích thước $N \times N$ với $M_{ij} = (j \le i)$: đó là một ma trận **tam giác dưới**, kể cả đường chéo (token được nhìn chính nó).

```python
mask = np.tril(np.ones((n, n), dtype=bool))   # True = được nhìn
scores = np.where(mask, scores, -np.inf)       # trước softmax
```

:::question tril-output

Một cách viết tương đương hay gặp trong code PyTorch là **mask cộng**: ma trận $A$ với $0$ ở chỗ được nhìn và $-\infty$ ở chỗ bị cấm, rồi $\mathrm{softmax}(S + A)$. Hai cách cho cùng kết quả.

Ba lỗi kinh điển, cả ba đều không báo lỗi gì:

1. **Sai tam giác.** `np.triu` thay cho `np.tril` cho mỗi token nhìn chính nó và **tương lai**, không nhìn quá khứ. Token cuối chỉ nhìn được chính nó, token đầu nhìn được cả câu.
2. **Mask bằng 0 thay vì $-\infty$.** Điểm 0 cho trọng số $e^{0 - m}$, vẫn dương. Token tương lai vẫn được trộn vào, chỉ với trọng số khác đi.
3. **Mask sau softmax.** Đặt trọng số bị cấm về 0 sau softmax thì các trọng số còn lại không còn tổng 1. Muốn làm sau thì phải chuẩn hóa lại, mà như vậy là làm lại softmax.

Với ma trận điểm $N \times N$, mask nhân quả làm khoảng một nửa số điểm trở thành vô ích. Kernel nhanh (FlashAttention) bỏ qua hẳn các khối nằm trọn trên đường chéo, nên attention nhân quả tốn khoảng một nửa FLOP so với attention đầy đủ.

## Khi số query khác số key

Trong bài trước, số query $n_q$ có thể khác số key $n_k$. Với mask nhân quả, điều này xảy ra thường xuyên:

- **Decode có KV cache** (bài 4): 1 query mới, $n_k$ key gồm mọi token cũ cộng chính nó.
- **Prefill theo khúc** (chunked prefill): prompt dài được đưa vào từng khúc, mỗi khúc có $n_q$ query nhìn các key của mọi khúc trước cộng khúc hiện tại.

Trong cả hai trường hợp, các query là $n_q$ vị trí **cuối cùng** của chuỗi $n_k$ vị trí. Query thứ $i$ (đếm từ 0 trong khúc) nằm ở vị trí tuyệt đối $i + (n_k - n_q)$, nên được nhìn key $j$ khi $j \le i + (n_k - n_q)$. NumPy viết điều đó bằng tham số đường chéo của `np.tril`:

```python
mask = np.tril(np.ones((n_q, n_k), dtype=bool), k=n_k - n_q)
```

Ví dụ $n_q = 2$, $n_k = 5$: hai query ở vị trí 3 và 4, mask là

```text
[[1 1 1 1 0]
 [1 1 1 1 1]]
```

Quên độ lệch `k=n_k - n_q` là lỗi rất hay gặp khi lần đầu cài KV cache: `np.tril(np.ones((1, n_k)))` chỉ để token mới nhìn key đầu tiên. Với $n_q = 1$ thì mask đúng là toàn `True`, nên nhiều cài đặt decode bỏ hẳn mask.

:::question offset-mask

## $-\infty$, số âm lớn, và hàng bị mask toàn bộ

Nhiều code dùng một số âm lớn thay cho $-\infty$, ví dụ `-1e9` hay `torch.finfo(dtype).min`. Lý do là một hàng bị mask **toàn bộ** bằng $-\infty$ cho max $= -\infty$, rồi $-\infty - (-\infty) = \text{NaN}$, và NaN lan ra mọi thứ phía sau, kể cả gradient.

Hàng bị mask toàn bộ xuất hiện thật khi kết hợp mask nhân quả với **mask padding**. Các chuỗi trong một batch có độ dài khác nhau nên được đệm thêm token `<pad>` cho bằng nhau; không token nào được nhìn vào ô đệm:

```python
key_valid = lengths[:, None] > np.arange(n)        # (B, n): False ở ô đệm
mask = causal[None, :, :] & key_valid[:, None, :]  # (B, n, n), thêm trục head nếu cần
```

Với right padding như trên, mọi query vẫn nhìn được ít nhất key 0. Với **left padding** (ô đệm ở đầu chuỗi, kiểu hay dùng khi sinh theo batch để token cuối của mọi chuỗi thẳng hàng) thì khác:

```python
key_valid = np.arange(n) >= (n - lengths)[:, None]  # (B, n): False ở các ô đệm đầu chuỗi
mask = causal[None, :, :] & key_valid[:, None, :]
```

Query ở một ô đệm chỉ được nhìn các key ở vị trí không sau nó, mà các key đó đều là ô đệm: cả hàng bị cấm. Ví dụ `n = 4`, chuỗi dài 2: hàng 0 và hàng 1 của mask toàn `False`. Đầu ra ở ô đệm không được dùng, nhưng nó không được là NaN, vì NaN lan sang mọi phép tính dùng chung tensor đó (và cả gradient khi huấn luyện). Quy ước thường dùng, cũng là yêu cầu trong bài tập attention của bài trước: hàng bị cấm toàn bộ cho trọng số và đầu ra bằng 0.

Cái giá của số âm lớn: ở FP16, `-1e9` tràn thành $-\infty$ (FP16 chỉ tới 65504), nên nó không giúp được gì. `finfo.min` cộng với một điểm âm cũng có thể tràn. Cách chắc chắn là dùng $-\infty$ và xử lý riêng trường hợp max của hàng là $-\infty$: đó chính là việc bài Online softmax đã làm.

:::question mask-facts

## Multi-head attention

Mỗi query của một attention chỉ tạo ra **một** phân phối trên các key. Nhưng một token thường cần nhiều loại thông tin cùng lúc: "nó" cần biết danh từ nào nó thay thế, động từ đi sau là gì, và token ngay trước là gì. Gộp tất cả vào một phân phối duy nhất thì các nhu cầu đó phải chia nhau một tổng trọng số bằng 1.

Multi-head attention chạy $H$ attention độc lập song song, mỗi cái trên một không gian con nhỏ hơn với $d_{\text{head}} = d_{\text{model}} / H$:

$$\mathrm{head}_h = \mathrm{Attention}(XW_Q^{(h)}, XW_K^{(h)}, XW_V^{(h)}), \qquad \mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1, \ldots, \mathrm{head}_H)\,W_O$$

Mỗi head tự học một kiểu quan hệ. Các nghiên cứu về interpretability đã tìm thấy những head chuyên trách rất rõ: head "token trước" (mỗi token nhìn token ngay trước nó), và **induction head** (Olsson và cộng sự, 2022). Induction head làm việc cùng một head "token trước" ở layer dưới, thành một mạch hai head cho phép model chép tiếp một mẫu đã xuất hiện trong ngữ cảnh: thấy "A B ... A" thì dự đoán "B". Head "token trước" ghi vào vị trí của B rằng "token trước tôi là A"; induction head ở token A thứ hai tìm vị trí mang dấu "token trước là A", và chép B.

Cấu hình thực tế:

| Model | $d_{\text{model}}$ | $H$ | $d_{\text{head}}$ |
|---|---|---|---|
| GPT-2 small | 768 | 12 | 64 |
| Llama 3 8B | 4096 | 32 | 128 |
| Llama 3 70B | 8192 | 64 | 128 |

$d_{\text{head}}$ 64 hoặc 128 gần như là quy ước chung: đủ lớn để biểu diễn mà vẫn chia được $d_{\text{model}}$ thành nhiều head. Lời giải thích "vừa khít với tensor core" chỉ đúng một phần: tốc độ còn tùy kernel được chọn (mục 13.2, bài 3).

:::question heads-why

## Tách và ghép head

Trong code không ai giữ $H$ ma trận $W_Q^{(h)}$ riêng. Người ta ghép chúng thành một ma trận $d_{\text{model}} \times d_{\text{model}}$, chiếu một lần, rồi **cắt** kết quả theo chiều cuối: cột $h \cdot d_{\text{head}}$ tới $(h+1) \cdot d_{\text{head}}$ thuộc head $h$. Việc cắt được làm bằng `reshape` và `transpose`:

```python
B, N, D = x.shape                    # D = d_model = H * d_head
q = x @ w_q                          # (B, N, D)
q = q.reshape(B, N, H, D // H)       # tách trục cuối: (B, N, H, d_head)
q = q.transpose(0, 2, 1, 3)          # đưa head lên trước token: (B, H, N, d_head)
```

Sau attention, đi ngược lại:

```python
o = o.transpose(0, 2, 1, 3)          # (B, N, H, d_head)
o = o.reshape(B, N, D)               # ghép các head cạnh nhau: (B, N, D)
out = o @ w_o
```

Thứ tự là bắt buộc. `reshape` chỉ đọc lại dãy số trong bộ nhớ theo hình dạng mới, nó không di chuyển gì. Trục cuối của `x` là $D$ số của một token; tách nó thành `(H, d_head)` là đúng. Viết thẳng `q.reshape(B, H, N, d_head)` thì NumPy đọc cùng dãy số đó như thể $N \cdot d_{\text{head}}$ số liên tiếp thuộc về một head, tức là **trộn các token** vào nhau. Ví dụ một chuỗi 2 token, $H = 2$, $d_{\text{head}} = 2$, token 0 là `[0 1 2 3]` và token 1 là `[4 5 6 7]`:

```text
đúng  (reshape rồi transpose): head 0 = [[0 1], [4 5]]   head 1 = [[2 3], [6 7]]
sai   (reshape thẳng):         head 0 = [[0 1], [2 3]]   head 1 = [[4 5], [6 7]]
```

Bản sai cho head 0 hai "token" thực ra là hai nửa của token 0. Kích thước vẫn đúng, code vẫn chạy, và với mask nhân quả nó còn gây rò rỉ: "vị trí 1" của head 0 là một phần của token 0, còn "vị trí 0" của head 1 lại là một phần của token 1.

:::question split-shapes

## $W_O$ và chi phí

Phép chiếu đầu ra $W_O \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$ trộn thông tin giữa các head. Tách $W_O$ thành $H$ khối hàng, mỗi khối $d_{\text{head}} \times d_{\text{model}}$, thì $\mathrm{Concat}(\mathrm{head}_h) W_O = \sum_h \mathrm{head}_h W_O^{(h)}$: mỗi head ghi phần đóng góp của nó vào cùng một không gian $d_{\text{model}}$, rồi cộng lại.

Tham số của một layer attention (bỏ qua bias): bốn ma trận $d_{\text{model}} \times d_{\text{model}}$, tổng $4 d_{\text{model}}^2$. Con số này **không phụ thuộc** $H$: chia thành nhiều head chỉ là cách cắt cùng một ma trận. FLOP cũng vậy: các phép chiếu vẫn là $8 N d_{\text{model}}^2$, phần lõi vẫn là $H \cdot 4 N^2 d_{\text{head}} = 4 N^2 d_{\text{model}}$. Nhiều head **không đắt hơn** một head to; cái thay đổi duy nhất là có $H$ ma trận điểm $N \times N$ thay vì một.

:::question mha-params

Toàn bộ một layer multi-head attention nhân quả, dùng hàm attention của bài trước:

```python
def multi_head_attention(x, w_q, w_k, w_v, w_o, n_heads):
    n = x.shape[-2]
    q, k, v = (split_heads(x @ w, n_heads) for w in (w_q, w_k, w_v))
    mask = np.tril(np.ones((n, n), dtype=bool))
    o, _ = scaled_dot_product_attention(q, k, v, mask)
    return merge_heads(o) @ w_o
```

## Bài tập

Bài thứ nhất là một hàm attention nhân quả có lỗi: nó chạy, ra đúng kích thước, nhưng để lộ tương lai. Tìm và sửa mọi lỗi; test ẩn kiểm tra bằng perturbation test, và với cả trường hợp số query khác số key.

:::exercise debug-causal-mask

Bài thứ hai cài tách, ghép head và cả layer multi-head attention. Test ẩn so từng head với lát cắt cột tương ứng, nên lỗi reshape thẳng sẽ bị bắt ngay.

:::exercise implement-multi-head

## Tóm tắt

- Training song song mọi vị trí cần mask nhân quả; thiếu nó, model chép đáp án và loss đẹp một cách đáng ngờ.
- Mask là tam giác dưới (`np.tril`), áp bằng $-\infty$ **trước** softmax.
- Khi $n_q < n_k$ (decode, prefill theo khúc), query là các vị trí cuối: `np.tril(..., k=n_k - n_q)`.
- Mask padding cộng mask nhân quả có thể tạo hàng bị cấm toàn bộ; xử lý max $= -\infty$ để không sinh NaN.
- Multi-head: $H$ attention trên không gian con $d_{\text{head}} = d_{\text{model}}/H$; tách bằng `reshape(B, N, H, d)` **rồi** `transpose(0, 2, 1, 3)`.
- Tham số $4d_{\text{model}}^2$ và FLOP không phụ thuộc số head.
