# Scaled dot-product attention

Một câu như "Con mèo ngồi trên tấm thảm vì **nó** mệt" chỉ hiểu được khi "nó" lấy được thông tin từ "con mèo". Một mạng xử lý từng token riêng rẽ (như MLP áp lên từng vị trí) không làm được việc đó. Attention là phép toán cho phép **mỗi token đọc thông tin từ mọi token khác**, với mức độ quan tâm do chính dữ liệu quyết định. Nó là trái tim của Transformer, và mọi thứ còn lại của module này (mask, multi-head, GQA, KV cache) đều xoay quanh nó.

Bài này dựng attention từ đầu: ý tưởng, công thức, từng kích thước ma trận, vì sao phải chia $\sqrt{d_k}$, và chi phí tính toán.

## Ý tưởng: tra cứu mềm

Một `dict` của Python tra cứu **cứng**: đưa vào một khóa, nhận đúng một giá trị, hoặc lỗi nếu khóa không có.

```python
table = {"mèo": v1, "thảm": v2, "ngồi": v3}
table["mèo"]  # trả về đúng v1
```

Attention tra cứu **mềm**: đưa vào một **query** $q$, so nó với **mọi key** $k_j$ trong bảng, mỗi cặp cho một điểm tương đồng, đổi điểm thành trọng số dương có tổng bằng 1, rồi trả về **trung bình có trọng số** của mọi **value** $v_j$:

$$\text{out} = \sum_j w_j \, v_j, \qquad w = \mathrm{softmax}(s), \qquad s_j = \mathrm{sim}(q, k_j)$$

Nếu một key khớp hẳn với query, trọng số của nó gần 1 và ta gần như lấy đúng value đó, giống `dict`. Nếu nhiều key khớp vừa phải, ta nhận một hỗn hợp. Vì mọi bước đều khả vi, mạng học được **cái gì nên khớp với cái gì** bằng gradient descent.

Trong self-attention, cả ba thứ đều sinh ra từ cùng chuỗi token. Với token ở vị trí $i$ có vector ẩn $x_i \in \mathbb{R}^{d_{\text{model}}}$:

- **Query** $q_i = x_i W_Q$: "tôi đang tìm thông tin gì?"
- **Key** $k_i = x_i W_K$: "tôi có thể cung cấp thông tin về điều gì?" (cái để người khác so khớp với mình)
- **Value** $v_i = x_i W_V$: "nếu được chọn, tôi đóng góp nội dung gì?"

Tách key và value là có chủ đích: cái dùng để **được tìm thấy** không nhất thiết là cái **được lấy ra**. Ba ma trận $W_Q, W_K \in \mathbb{R}^{d_{\text{model}} \times d_k}$ và $W_V \in \mathbb{R}^{d_{\text{model}} \times d_v}$ là tham số học được.

## Công thức và kích thước

Độ tương đồng là **tích vô hướng** $q \cdot k$: rẻ, và chỉ là một phép nhân ma trận khi gom mọi query và key lại. Xếp $N$ token thành các hàng:

| Ma trận | Kích thước | Ý nghĩa |
|---|---|---|
| $X$ | $N \times d_{\text{model}}$ | vector ẩn của $N$ token |
| $Q = XW_Q$ | $N \times d_k$ | một query mỗi hàng |
| $K = XW_K$ | $N \times d_k$ | một key mỗi hàng |
| $V = XW_V$ | $N \times d_v$ | một value mỗi hàng |
| $S = QK^\top / \sqrt{d_k}$ | $N \times N$ | $S_{ij}$ = điểm của query $i$ với key $j$ |
| $P = \mathrm{softmax}(S)$ theo hàng | $N \times N$ | mỗi hàng là một phân phối trên các key |
| $O = PV$ | $N \times d_v$ | đầu ra, một hàng mỗi token |

Gộp lại, đây là công thức của bài báo "Attention Is All You Need" (Vaswani và cộng sự, 2017):

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Ba điều cần nhớ về kích thước:

1. $Q$ và $K$ phải cùng $d_k$ (để nhân được), còn $V$ có thể có $d_v$ khác. Trong thực tế hầu hết model dùng $d_k = d_v$.
2. Số query không nhất thiết bằng số key. Trong cross-attention, hay khi decode với KV cache (bài 4), $Q$ có $N_q$ hàng còn $K, V$ có $N_k$ hàng; $S$ là $N_q \times N_k$ và $O$ là $N_q \times d_v$.
3. Softmax chạy **theo hàng**, tức trục của key (trục cuối, `axis=-1`). Mỗi query phân phối sự chú ý của nó lên các key. Softmax theo cột là một lỗi kinh điển: code vẫn chạy, kích thước vẫn đúng, nhưng kết quả sai.

:::question score-shape

## Một ví dụ tính tay

Một query $q = (1, 1)$, ba key và ba value với $d_k = d_v = 2$:

$$k_1 = (1, 0),\; k_2 = (0, 2),\; k_3 = (1, 1); \qquad v_1 = (1, 0),\; v_2 = (0, 1),\; v_3 = (2, 2)$$

1. Tích vô hướng: $q \cdot k_1 = 1$, $q \cdot k_2 = 2$, $q \cdot k_3 = 2$.
2. Chia $\sqrt{2} \approx 1{,}4142$: $s = (0{,}7071;\ 1{,}4142;\ 1{,}4142)$.
3. Softmax (trừ max $1{,}4142$ trước, như mục 2.6, bài 3): $e^{-0,7071} = 0{,}4931$, $e^0 = 1$, $e^0 = 1$, tổng $2{,}4931$, nên $w = (0{,}1978;\ 0{,}4011;\ 0{,}4011)$.
4. Đầu ra: $0{,}1978 \cdot (1, 0) + 0{,}4011 \cdot (0, 1) + 0{,}4011 \cdot (2, 2) = (1{,}0000;\ 1{,}2033)$.

Hai key giống query nhất ($k_2$, $k_3$) nhận phần lớn trọng số, nhưng $k_1$ vẫn góp gần 20%. Đầu ra luôn nằm trong **bao lồi** của các value: nó là trung bình có trọng số với trọng số dương, tổng 1.

:::question worked-output

## Vì sao chia cho $\sqrt{d_k}$

Giả sử các thành phần của $q$ và $k$ độc lập, trung bình 0, phương sai 1 (gần đúng với trạng thái lúc khởi tạo và sau các lớp chuẩn hóa). Khi đó mỗi tích $q_i k_i$ có trung bình 0 và phương sai $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$. Tổng của $d_k$ số hạng độc lập như vậy có:

$$\mathbb{E}[q \cdot k] = 0, \qquad \mathrm{Var}(q \cdot k) = \sum_{i=1}^{d_k} \mathrm{Var}(q_i k_i) = d_k$$

Độ lệch chuẩn của điểm là $\sqrt{d_k}$. Với $d_k = 128$ (Llama, Mistral, Qwen), điểm thô dao động cỡ $\pm 11$, và chênh lệch giữa hai key dễ lên tới 20 hay 30.

Softmax rất nhạy với **khoảng cách** giữa các điểm: chênh lệch 10 nghĩa là tỉ lệ $e^{10} \approx 22026$ lần. Điểm càng tản rộng, softmax càng gần one-hot: gần như toàn bộ trọng số dồn vào một key. Điều đó có hai hậu quả:

1. **Gradient biến mất.** Đạo hàm của softmax là $\partial p_i / \partial s_j = p_i(\delta_{ij} - p_j)$. Khi $p$ gần one-hot thì mọi số hạng gần 0: thay đổi điểm một chút không làm thay đổi đầu ra, nên $W_Q$ và $W_K$ gần như không học được gì, nhất là lúc đầu training.
2. **Mất khả năng trộn.** Attention thoái hóa thành tra cứu cứng ngay từ đầu, trước khi model kịp học nên chú ý vào đâu.

Chia cho $\sqrt{d_k}$ đưa độ lệch chuẩn của điểm về 1, **bất kể** $d_k$ bao nhiêu. Đây là toàn bộ lý do của chữ "scaled" trong tên gọi. Một mô phỏng nhỏ: với 6 key và điểm ngẫu nhiên có độ lệch chuẩn 1, trọng số lớn nhất trung bình khoảng 0,42; với độ lệch chuẩn 11,3 (tức $d_k = 128$ mà không chia), con số đó là 0,92.

Widget dưới đây dùng $Q$, $K$ ngẫu nhiên phân phối $\mathcal{N}(0, 1)$ cho 6 token. Hãy chọn $d_k = 256$, bỏ dấu "Chia cho √d_k", và xem độ lệch chuẩn của điểm tăng lên khoảng 16 trong khi phần lớn các hàng trọng số chỉ còn một ô đậm. Bật lại phép chia: các hàng trải đều hơn hẳn. Đổi sang "Điểm" để xem chính các giá trị $q \cdot k$.

:::widget attention-matrix {"dk": 256, "scaled": false, "view": "weights"}

:::question scaling-std

:::question why-scale

:::note
Con số $\sqrt{d_k}$ không phải định luật. Nó là một lựa chọn để giữ phương sai bằng 1 với giả định ở trên. Một số model đặt hệ số khác: muP dùng $1/d_k$; Gemma 2 tách hệ số thành tham số riêng `query_pre_attn_scalar` (bản 27B chia cho $\sqrt{144}$ dù head dim là 128); nhiều model mới chuẩn hóa thẳng $q$ và $k$ (QK-norm) để giữ điểm trong phạm vi an toàn. Ý tưởng chung không đổi: kiểm soát độ lớn của điểm trước softmax.
:::

## Softmax ổn định và giá trị bị chặn

Mọi điều của mục 2.6 áp dụng nguyên vẹn ở đây. Điểm attention có thể lớn (nhất là khi training với FP16/BF16), nên softmax **phải** trừ max theo từng hàng:

```python
s = s - s.max(axis=-1, keepdims=True)
w = np.exp(s)
w = w / w.sum(axis=-1, keepdims=True)
```

`keepdims=True` giữ trục đã rút gọn với độ dài 1, để phép trừ và phép chia broadcast đúng theo hàng. Quên nó với ma trận vuông là một lỗi khó thấy: `s.max(axis=-1)` cho vector $m$ độ dài $N$ (max của từng hàng), nhưng `s - m` lại trừ $m_j$ khỏi **cột** $j$ thay vì trừ $m_i$ khỏi hàng $i$, và code không báo lỗi gì.

Mask (bài sau) được cài bằng cách đặt điểm bị cấm thành $-\infty$ trước softmax: $e^{-\infty - m} = 0$, nên vị trí đó nhận trọng số **đúng bằng 0**, còn các vị trí khác vẫn chuẩn hóa thành tổng 1. Ngoại lệ là một hàng bị cấm **toàn bộ**: max của hàng là $-\infty$ và $-\infty - (-\infty)$ là NaN. Bài sau chỉ ra khi nào điều đó xảy ra; bài tập của bài này yêu cầu hàng như vậy cho trọng số và đầu ra bằng 0.

## Batch và nhiều head: làm việc với tensor 4 chiều

Trong model thật, attention chạy đồng thời cho $B$ chuỗi và $H$ head, nên $Q$ có dạng `(B, H, N, d_k)`. `np.matmul` (toán tử `@`) coi mọi trục trừ hai trục cuối là trục batch và broadcast chúng, nên cùng một dòng code chạy cho mọi số chiều, miễn là bạn chỉ chuyển vị **hai trục cuối**:

```python
scores = q @ k.swapaxes(-1, -2) / np.sqrt(d_k)   # (B, H, N, N)
```

`k.T` thì **đảo ngược mọi trục**: với `k` dạng `(B, H, N, d)`, `k.T` có dạng `(d, N, H, B)`. Thường thì `q @ k.T` báo lỗi kích thước ngay. Nhưng khi $B = H = N = d$ (ví dụ một test nhỏ dạng `(4, 4, 4, 4)`) thì phép nhân chạy êm và cho số sai: lỗi im lặng, chỉ test so với tham chiếu mới bắt được.

:::question transpose-shapes

## Attention không biết thứ tự

Nếu hoán vị các token đầu vào, $Q$, $K$, $V$ hoán vị theo, $S$ hoán vị cả hàng lẫn cột, và đầu ra hoán vị đúng như đầu vào: attention **đẳng biến với hoán vị** (permutation equivariant). Nó coi đầu vào như một **tập hợp**, không phải một chuỗi. "Chó cắn người" và "người cắn chó" cho cùng một tập vector đầu ra.

Vì vậy Transformer phải đưa thông tin vị trí vào riêng: cộng positional embedding vào $x$ (GPT-2), hay xoay $q$ và $k$ theo vị trí (RoPE, dùng trong Llama, Mistral, Qwen, DeepSeek). Mục 8.1 đi sâu vào việc này (bài 1: các cách mã hóa vị trí tuyệt đối và tương đối; bài 2: RoPE); ở đây chỉ cần nhớ rằng bản thân phép attention không phân biệt thứ tự.

:::question attention-properties

## Chi phí: FLOP và bộ nhớ

Đếm một phép nhân cộng (multiply-add) là 2 FLOP. Với một head, $N$ token, $d_k = d_v = d$:

| Bước | FLOP | Bộ nhớ trung gian |
|---|---|---|
| $S = QK^\top$ | $2N^2 d$ | $N^2$ phần tử |
| softmax | cỡ $5N^2$ (max, trừ, exp, tổng, chia) | $N^2$ |
| $O = PV$ | $2N^2 d$ | $N \times d$ |

Cả hai phép nhân đều **bậc hai theo $N$**. Đó là lý do ngữ cảnh dài đắt: gấp đôi độ dài thì gấp bốn chi phí phần attention. Với $N = 4096$ và $d = 128$, riêng $QK^\top$ của một head là $2 \cdot 4096^2 \cdot 128 \approx 4{,}3$ GFLOP, và ma trận $S$ ở FP32 chiếm $4096^2 \cdot 4$ byte $= 64$ MiB. Một layer (lớp) 32 head là 2 GiB chỉ cho ma trận điểm, cho một chuỗi. Mục 2.6, bài 4 đã chỉ ra cách FlashAttention tránh không bao giờ lưu ma trận đó.

So sánh với các phép chiếu: tính $Q, K, V$ và phép chiếu đầu ra $W_O$ (bài sau) là bốn phép nhân $N \times d_{\text{model}}$ với $d_{\text{model}} \times d_{\text{model}}$, tổng $8 N d_{\text{model}}^2$ FLOP. Phần lõi attention trên mọi head là $4 N^2 d_{\text{model}}$ FLOP (vì $H \cdot d = d_{\text{model}}$). Hai phần bằng nhau khi

$$4N^2 d_{\text{model}} = 8 N d_{\text{model}}^2 \iff N = 2\,d_{\text{model}}$$

Với ngữ cảnh ngắn hơn $2\,d_{\text{model}}$ token, các phép chiếu (và MLP, còn lớn hơn) chiếm phần lớn FLOP; vượt quá đó thì phần $N^2$ bắt đầu thống trị.

:::question crossover-length

:::question compute-order

## Cài đặt

Bài tập dưới đây yêu cầu đúng hàm mà mọi phần sau của module dùng lại: attention có mask tùy chọn, chạy trên tensor bất kỳ số chiều, không vòng lặp Python, trả về cả đầu ra lẫn ma trận trọng số (để kiểm tra và để vẽ).

:::exercise implement-attention

## Tóm tắt

- Attention là tra cứu mềm: so query với mọi key, softmax thành trọng số, lấy trung bình có trọng số của value.
- $\mathrm{Attention}(Q, K, V) = \mathrm{softmax}(QK^\top / \sqrt{d_k})\,V$; $S$ và $P$ là $N_q \times N_k$, softmax theo trục key (trục cuối).
- $\mathrm{Var}(q \cdot k) = d_k$; chia $\sqrt{d_k}$ đưa điểm về phương sai 1, tránh softmax bão hòa và gradient biến mất.
- Chỉ chuyển vị hai trục cuối (`swapaxes(-1, -2)`), dùng `keepdims=True` khi rút gọn, trừ max trước `exp`.
- Attention không biết thứ tự token; thông tin vị trí phải được đưa vào riêng.
- Chi phí lõi attention là $O(N^2 d)$ FLOP và $O(N^2)$ bộ nhớ trung gian; nó vượt các phép chiếu khi $N > 2\,d_{\text{model}}$.
