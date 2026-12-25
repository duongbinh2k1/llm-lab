# Rotary position embedding (RoPE)

Bài 1 kết thúc với hai quan sát. Bảng sinusoidal có một tính chất mạnh: dịch vị trí $k$ là một phép xoay $M_k$ trên từng cặp chiều, nên tích vô hướng giữa hai vector vị trí chỉ phụ thuộc khoảng cách. Nhưng vì vị trí được cộng vào embedding trước $W_Q$ và $W_K$, điểm attention chỉ nhận tính chất đó một cách gián tiếp. **Rotary position embedding** (RoPE; Su và cộng sự, 2021) đặt phép xoay vào đúng chỗ cần: xoay thẳng query và key theo vị trí của chúng, ngay trước tích vô hướng. Llama, Mistral, Qwen và DeepSeek đều dùng RoPE.

Bài này suy ra RoPE và tính chất tương đối của nó, chọn tần số (base 10 000 so với 500 000), đo suy giảm theo khoảng cách, rồi đi vào các chi tiết mà một kỹ sư gặp khi đọc code hay chuyển checkpoint: hai cách xếp cặp chiều và phép hoán vị trọng số giữa chúng, RoPE một phần, độ chính xác của góc, vị trí khi có KV cache, padding và packing, và các cách kéo dài ngữ cảnh mà `rope_scaling` trong `config.json` mô tả.

## Xoay q và k theo vị trí

Ký hiệu số chiều của một head là $d_{head}$: đó là $d_k$ của mục 8.3–8.6 và `head_dim` trong `config.json`. Bắt đầu với $d_{head} = 2$. Coi $q = (q_0, q_1)$ là số phức $q_0 + \mathrm{i}\, q_1$ (ở đây $\mathrm{i}$ là đơn vị ảo, khác chỉ số cặp $i$ dùng ở phần sau). RoPE nhân query ở vị trí $m$ với $e^{\mathrm{i} m \theta}$ và key ở vị trí $n$ với $e^{\mathrm{i} n \theta}$, tức xoay chúng một góc $m\theta$ và $n\theta$. Tích vô hướng của hai vector thực bằng phần thực của $q \bar{k}$, nên

$$\langle R_m q,\ R_n k \rangle = \text{Re}\big(q e^{\mathrm{i} m\theta}\, \overline{k e^{\mathrm{i} n\theta}}\big) = \text{Re}\big(q \bar{k}\, e^{\mathrm{i} (m - n)\theta}\big),$$

chỉ phụ thuộc $m - n$. Viết bằng ma trận: $R_m^\top R_n = R_{n-m}$, vì các phép xoay cùng tâm giao hoán và xoay ngược $m\theta$ rồi xoay xuôi $n\theta$ là xoay $(n - m)\theta$. Su và cộng sự suy ra dạng này từ yêu cầu "điểm chỉ phụ thuộc nội dung và khoảng cách" và chứng minh nó là nghiệm (phần 3.4.1 của bài báo).

Với $d_{head}$ chiều, chia $q$ thành $d_{head}/2$ cặp, mỗi cặp xoay với tần số riêng $\theta_i$; ma trận $R_m$ là đường chéo khối với các khối xoay góc $m\theta_i$, đúng cấu trúc của $M_k$ ở bài 1. Từ đây bài này viết vector cột theo quy ước của `nn.Linear` và của checkpoint: $q = W_Q x$ với $W_Q$ dạng $(d_\text{out}, d_\text{in})$, tức chuyển vị của $W_Q$ trong $q = x W_Q$ ở bài 1 và mục 8.3–8.6. Điểm attention giữa query ở $m$ và key ở $n$ là

$$q_m \cdot k_n = (R_m W_Q x_m)^\top (R_n W_K x_n) = x_m^\top W_Q^\top R_{n-m} W_K x_n.$$

Ma trận xoay nằm **giữa** hai phép chiếu, nên mọi cặp $(m, n)$ có cùng khoảng cách cho cùng điểm với cùng nội dung. Kiểm tra với $d_{head} = 128$, base 10 000 và hai vector ngẫu nhiên: điểm ở các cặp vị trí $(5, 2)$, $(105, 102)$ và $(10\,005, 10\,002)$ là 9,8912747768 ở cả ba, chênh nhau dưới $1{,}1 \times 10^{-12}$. Mục 8.3–8.6, bài 3 đã dùng chính đẳng thức $R_m^\top R_n = R_{n-m}$ để giải thích vì sao MLA phải tách riêng phần RoPE.

Ba khác biệt so với bảng sinusoidal của bài 1. RoPE không cộng gì vào $x$ và không đụng tới value, nên đầu ra của attention không mang vị trí tường minh. Nó áp ở **mọi lớp**, không chỉ ở đầu vào. Nó không có tham số, và vì phép xoay trực giao nên giữ nguyên chuẩn của $q$ và $k$.

:::question rope-relative

Thêm RoPE vào hai bài toán chép token của bài 1 (cùng mô hình và cùng script, xoay $q$ và $k$ với base 10 000, head 16 chiều; trung vị của 3 seed, trong ngoặc là thấp nhất và cao nhất):

| RoPE, độ chính xác (%) | dài 32 (huấn luyện) | dài 64 | dài 128 | dài 512 |
|---|---|---|---|---|
| $\ell = 1$ | 100 (100–100) | 86,3 (86,2–92,7) | 56,7 (55,9–70,0) | 19,5 (19,2–24,9) |
| $\ell = 4$ | 100 (100–100) | 83,3 (82,3–86,5) | 51,2 (50,5–55,0) | 18,1 (17,8–19,2) |

Với $\ell = 4$, RoPE giải được bài toán mà ALiBi và NoPE một lớp không giải được, vì nó cho phép attention chọn đúng một khoảng cách. Nhưng nó cũng không ngoại suy tốt: với $\ell = 1$ nó còn 19,5 % ở độ dài 512, trong khi ALiBi còn 78,0 %. Key ở khoảng cách chưa từng gặp có những góc mới ở các cặp tần số thấp và lấy bớt trọng số softmax của key đúng. Bài báo ALiBi đo cùng hiện tượng trên mô hình ngôn ngữ (rotary cải thiện tới khoảng 200 token sau $L$). Phần cuối bài là cách các LLM vượt qua giới hạn này.

## Tần số và base

RoPE dùng cùng dãy tần số như bài 1, $\theta_i = \text{base}^{-2i/d_{head}}$ với $i = 0, \dots, d_{head}/2 - 1$; khác ở chỗ số chiều là của một head (thường 64 hay 128), không phải của mô hình. Bước sóng $\lambda_i = 2\pi / \theta_i$ cho biết sau bao nhiêu token cặp $i$ xoay đủ một vòng.

| $d_{head} = 128$ | $\lambda_0$ | $\lambda_{16}$ | $\lambda_{32}$ | $\lambda_{48}$ | $\lambda_{63}$ | cặp có $\lambda > 8\,192$ |
|---|---|---|---|---|---|---|
| base 10 000 (Llama 2, Mistral 7B v0.1) | 6,3 | 62,8 | 628 | 6 283 | 54 410 | 14 / 64 |
| base 500 000 (Llama 3) | 6,3 | 167 | 4 443 | 118 143 | 2 559 196 | 29 / 64 |

(`config.json` của Llama 2 không ghi `rope_theta`, nên dùng mặc định 10 000.) Cặp có bước sóng dài hơn ngữ cảnh chưa bao giờ xoay hết một vòng trong lúc huấn luyện. Góc tương đối $(m - n)\theta_i$ của nó tăng đơn điệu theo khoảng cách, nên nó phân biệt được mọi khoảng cách trong ngữ cảnh mà không bị lặp; đổi lại, ở khoảng cách lớn hơn ngữ cảnh lúc huấn luyện, nó cho những góc mô hình chưa từng gặp.

Llama 3 tăng base lên 500 000 (`rope_theta: float = 500000` trong code tham chiếu của Meta; `config.json` của Llama 3 8B, đọc từ bản sao công khai `NousResearch/Meta-Llama-3-8B`, có cùng giá trị). Bài báo Llama 3 (2024) ghi lý do là để hỗ trợ ngữ cảnh dài hơn, dựa trên kết quả của Xiong và cộng sự (2023) rằng giá trị này hiệu quả tới ngữ cảnh 32 768 token.

Base lớn hơn làm nhiều cặp xoay chậm hơn, nên mô hình phân biệt được khoảng cách xa hơn. Code Llama đi trước với base 1 000 000; Qwen2.5-7B và Mistral 7B v0.3 cũng dùng `rope_theta: 1000000.0`. Base là một siêu tham số đọc thẳng từ config: nạp trọng số với base sai cho mô hình chạy được nhưng logit sai ở mọi vị trí khác 0.

:::question rope-wavelength

## Suy giảm theo khoảng cách

Su và cộng sự chứng minh một **suy giảm dài hạn** (long-term decay; phần 3.4.3 của bài báo). Họ nhóm $q$ và $k$ thành các số phức $h_i = q_{[2i:2i+1]} \bar{k}_{[2i:2i+1]}$, dùng phép biến đổi Abel (tổng từng phần) để chặn trên $|q_m \cdot k_n|$ bởi $\max_i |h_{i+1} - h_i| \sum_j |S_j|$ với $S_j = \sum_{l<j} e^{\mathrm{i}(m-n)\theta_l}$, và lưu ý rằng $\frac{1}{d_{head}/2}\sum_j |S_j|$ giảm khi khoảng cách tăng. Tính con số đó với $d_{head} = 128$:

| khoảng cách $r$ | 0 | 1 | 4 | 16 | 64 | 256 | 1 024 | 4 096 | 16 384 |
|---|---|---|---|---|---|---|---|---|---|
| base 10 000 | 32,5 | 31,5 | 22,6 | 15,8 | 10,1 | 6,5 | 4,0 | 4,9 | 5,1 |
| base 500 000 | 32,5 | 31,7 | 24,4 | 19,1 | 14,3 | 12,2 | 9,9 | 7,2 | 4,8 |
| $q \cdot R_r q / d_{head}$, base 10 000 | 1,00 | 0,97 | 0,76 | 0,62 | 0,48 | 0,32 | 0,20 | −0,05 | |

Hàng cuối đo trực tiếp: với 4 000 vector $q$ ngẫu nhiên có phần tử chuẩn tắc, query và key **cùng nội dung** cách nhau $r$ token cho điểm trung bình (chia cho $d_{head}$) bằng $\frac{2}{d_{head}}\sum_i \cos(r\theta_i)$, vì mỗi cặp đóng góp $\|q_{\text{cặp}}\|^2 \cos(r\theta_i)$; đây là cùng dạng đường cong $\text{PE}(p)\cdot\text{PE}(p+r)$ của bài 1. Hai token giống nhau ở gần được điểm cao hơn hai token giống nhau ở xa.

Đây là một thiên lệch, không phải một ràng buộc như ALiBi: chặn trên không đơn điệu (với base 10 000 nó tăng lại sau 1 024), và mô hình hoàn toàn có thể học những head nhìn xa. Base lớn hơn làm suy giảm chậm hơn, phù hợp với ngữ cảnh dài hơn.

## Hai cách xếp cặp, và phép hoán vị trọng số

"Cặp chiều" có hai cách chọn, và cả hai đều có trong các codebase lớn:

- **Cặp xen kẽ** (interleaved): cặp $i$ là chiều $(2i, 2i+1)$. Đây là cách của bài báo, của GPT-J (`rotate_every_two`) và của code tham chiếu Llama của Meta, nơi `apply_rotary_emb` coi hai chiều liền nhau là một số phức (`torch.view_as_complex(x.float().reshape(..., -1, 2))`) rồi nhân với `freqs_cis = torch.polar(1, angles)`.
- **Hai nửa** (split halves, `rotate_half`): cặp $i$ là chiều $(i, i + d_{head}/2)$. Đây là cách của Hugging Face cho Llama và GPT-NeoX: `rotate_half(x) = cat(-x2, x1)` với `x1`, `x2` là nửa đầu và nửa sau, và `x * cos + rotate_half(x) * sin` với `cos = cat(cos(angles), cos(angles))`.

Hai cách là cùng một phép toán sau khi đổi thứ tự các chiều của head. Vì $q = W_Q x$, đổi thứ tự chiều của $q$ là đổi thứ tự **hàng** của $W_Q$. Script `convert_llama_weights_to_hf.py` của transformers làm việc đó với `w_q` và `w_k` khi chuyển checkpoint của Meta:

```python
def permute(w, n_heads, dim1=dim, dim2=dim):
    return w.view(n_heads, dim1 // n_heads // 2, 2, dim2).transpose(1, 2).reshape(dim1, dim2)
```

Trong mỗi head, hàng $0, 2, 4, \dots$ lên trước rồi tới $1, 3, 5, \dots$; với head 16 chiều, thứ tự mới là $0, 2, \dots, 14, 1, 3, \dots, 15$, nên cặp xen kẽ $(2j, 2j+1)$ nằm ở $(j, j + 8)$. $W_V$ và $W_O$ không đổi, và điểm cũng không đổi vì tích vô hướng không phụ thuộc thứ tự chiều, miễn là $q$ và $k$ hoán vị giống nhau.

Trên 4 head, $d_\text{model} = 64$, 10 token ở vị trí 0 tới 9: điểm của bản Meta (cặp xen kẽ, $W$ gốc) và bản Hugging Face (hai nửa, $W$ đã hoán vị) chênh $2{,}3 \times 10^{-13}$. Quên hoán vị thì sai số tương đối của ma trận điểm là 33 %, nhưng điểm ở **vị trí 0** vẫn khớp tuyệt đối, vì ở đó góc bằng 0 và cả hai cách đều là phép đồng nhất. Một test chỉ chạy prompt một token, hay chỉ so hidden state của token đầu, sẽ không bắt được lỗi này; phải so logit ở nhiều vị trí.

:::question rope-layouts

## RoPE một phần

Không phải mô hình nào cũng xoay cả head. GPT-NeoX-20B có `rotary_pct: 0.25` với head 96 chiều ($6\,144 / 64$), nên chỉ 24 chiều đầu được xoay; Phi-2 có `partial_rotary_factor: 0.4` với head 80 chiều, xoay 32 chiều; GPT-J xoay `rotary_dim: 64` trong head 256 chiều, theo cách cặp xen kẽ. Trong code Hugging Face, `q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]`, chỉ `q_rot` đi qua `rotate_half`, rồi nối lại; tần số tính với `rotary_dim` thay cho $d_{head}$. Phần không xoay so khớp thuần theo nội dung. MLA của DeepSeek (mục 8.3–8.6, bài 3) là một biến thể có lý do khác: phần RoPE 64 chiều được tách riêng để phần còn lại hấp thụ được $W_{UK}$.

## Bảng cos/sin và độ chính xác của góc

Góc $m\theta_i$ không phụ thuộc dữ liệu, nên được tính trước hay tính một lần mỗi forward. `LlamaRotaryEmbedding` của transformers giữ `inv_freq` (64 số với $d_{head} = 128$) là buffer không persistent (mục 5.3, bài 1), và mỗi forward tính `freqs = position_ids[..., None].float() * inv_freq.float()`, rồi `cos`, `sin` ở FP32, và chỉ ép `cos`, `sin` về dtype của mô hình ở bước cuối. Một bảng đầy đủ cho 131 072 vị trí cả cos lẫn sin ở FP32 ($d_{head} = 128$, cos và sin mỗi cái 128 cột như Hugging Face) chiếm 128 MiB, nên tính lại theo vị trí cần dùng rẻ hơn giữ cả bảng.

Lý do tính góc ở FP32 nằm ở định dạng: BF16 có 7 bit định trị cộng một bit ẩn (mục 2.6, bài 1), nên chỉ biểu diễn đúng mọi số nguyên tới $2^8 = 256$. Vị trí 257 làm tròn thành 256, vị trí 5 000 thành 4 992; trong khoảng 4 096 tới 8 191 sai số lên tới 16 vị trí.

Cặp nhanh nhất ($\theta_0 = 1$ rad mỗi token) chịu nặng nhất: sai 16 vị trí là sai 16 radian, tức góc vô nghĩa.

Đo ở mức điểm attention: base 500 000, $d_{head} = 128$, 8 cặp $q$, $k$ ngẫu nhiên có phần tử chuẩn tắc, key cách query 3 token, so với cùng phép tính ở FP64; điểm có độ lớn trung bình 11 và lớn nhất 28. Với query ở vị trí 4 096 tới 8 191, tính góc ở BF16 làm điểm sai tới 26,5; tính góc ở FP32 làm điểm sai tối đa 0,0024. Ép `cos` và `sin` (giá trị trong $[-1, 1]$) về BF16 sau khi tính, như mô hình BF16 làm ở bước cuối, làm chúng sai tối đa 0,002 và làm điểm sai tới khoảng 0,11 ở mọi vị trí.

FP32 cũng có giới hạn, vì khoảng cách giữa hai số FP32 liền nhau tăng theo độ lớn: góc tính ở FP32 làm cos sai tới 0,0039 quanh vị trí 131 072 và 0,031 quanh vị trí một triệu. Đo như trên, sai số của điểm do góc FP32 là 0,0024 quanh vị trí 4 096, 0,038 quanh 131 072 và 0,35 quanh một triệu. Ở 131 072 vị trí nó vẫn nhỏ hơn gần 3 lần so với 0,11 do ép cos và sin về BF16; ở một triệu vị trí nó đã lớn hơn khoảng 3 lần. FP32 đủ cho ngữ cảnh 128 nghìn token nhưng không còn dư ở ngữ cảnh một triệu token.

BF16 thì không dùng được cho góc ở bất kỳ độ dài thực tế nào. Vì vậy code của transformers ép cả `position_ids` lẫn `inv_freq` về FP32 trước phép nhân, dù mô hình chạy ở BF16 hay dưới autocast (mục 5.3, bài 3).

:::question bf16-positions

## RoPE và KV cache

Mục 8.3–8.6, bài 4 đã nêu điểm chính: key được lưu vào cache **sau khi xoay** theo vị trí của chính nó, và token mới được xoay theo vị trí tuyệt đối bằng độ dài cache. Góc của một key cũ không phụ thuộc token mới, nên không bao giờ phải xoay lại.

Hai hệ quả cho hệ thống phục vụ. Thứ nhất, cache chứa key đã xoay nên gắn với vị trí: tái dùng KV của một đoạn văn bản ở vị trí khác (ví dụ một tài liệu dùng chung ở giữa prompt) không đúng nếu không xoay lại key. Prefix caching (mục 18.1, bài 2) vì vậy chỉ tái dùng KV của một tiền tố chung, ở đúng các vị trí cũ. Thứ hai, mọi phép co giãn RoPE phụ thuộc độ dài hiện tại (như "dynamic NTK" ở phần sau) làm key đã lưu sai khi hệ số co giãn đổi; bài báo YaRN lưu ý rằng cách đúng là cache key **trước** khi xoay.

**Prefill theo khúc.** Khúc $n_q$ token đến sau $c$ token đã có trong cache dùng các vị trí $c, \dots, c + n_q - 1$ cho cả $q$ lẫn $k$, và cos, sin được tính cho đúng các vị trí đó; mask nhân quả cho các query cuối là cái của mục 8.3–8.6, bài 2.

**Sliding window.** Với sliding window attention (mục 8.3–8.6, bài 3), key vẫn được xoay theo vị trí tuyệt đối của nó trước khi ghi vào ô $i \bmod W$ của bộ đệm vòng (rolling buffer). Ô trong bộ nhớ không còn trùng với vị trí, nhưng điểm vẫn đúng vì nó chỉ phụ thuộc khoảng cách giữa hai vị trí tuyệt đối.

**position_ids khi có padding và packing.** Góc RoPE lấy từ `position_ids`, không phải từ chỉ số cột của tensor. Với batch đệm bên trái khi sinh văn bản, `generate` của transformers tính `position_ids = attention_mask.long().cumsum(-1) - 1` (rồi đặt 0 cho các ô đệm), để token thật đầu tiên của mỗi chuỗi ở vị trí 0. Dùng `arange` thì mọi chuỗi ngắn bị dịch về sau. Với RoPE, phép dịch đều này không đổi điểm giữa các token thật (điểm chỉ phụ thuộc khoảng cách), miễn là các ô đệm bị mask; với embedding vị trí tuyệt đối thì sai ngay.

Khi ghép nhiều tài liệu vào một chuỗi huấn luyện (packing, mục 5.3, bài 2), muốn mỗi tài liệu như một chuỗi riêng thì phải chặn attention giữa các tài liệu bằng mask (Llama 3 làm vậy), và có thể đặt `position_ids` về 0 ở đầu mỗi tài liệu. Với RoPE, mask là phần bắt buộc: chỉ đặt lại vị trí mà không có mask thì token vẫn nhìn được tài liệu trước, với những khoảng cách âm vô nghĩa.

:::question decode-with-rope

## Kéo dài ngữ cảnh

Mô hình huấn luyện với ngữ cảnh $L$ gặp vấn đề ở vị trí $> L$: các cặp tần số thấp ra khỏi miền góc đã thấy. Các phương pháp dưới đây đều sửa $\theta_i$ hay vị trí; phần lớn đi kèm một đợt fine-tune ngắn ở ngữ cảnh dài, riêng NTK-aware và dynamic NTK được đề xuất để dùng cả khi không fine-tune. Tất cả được mô tả bằng $s = L'/L$, tỉ lệ giữa ngữ cảnh mới và cũ.

**Position interpolation** (PI; Chen và cộng sự, 2023) co mọi vị trí lại: vị trí $m$ dùng góc của $m / s$, tương đương chia mọi $\theta_i$ cho $s$ (`rope_type: "linear"` trong transformers). Mọi góc vẫn nằm trong miền đã thấy. Các tác giả chứng minh chặn trên của điểm attention khi nội suy nhỏ hơn khoảng 600 lần so với khi ngoại suy, và kéo dài LLaMA từ 7B tới 65B lên 32 768 token với không quá 1 000 bước fine-tune. Cái giá: cặp nhanh nhất giờ chỉ xoay $1/s$ rad mỗi token, nên hai token liền nhau khó phân biệt hơn.

**NTK-aware** (NTK là neural tangent kernel, lý thuyết mà lập luận ban đầu dựa vào) do bloc97 (2023) đăng trên Reddit với tiêu đề nói rằng nó kéo dài ngữ cảnh của LLaMA mà không cần fine-tune; bài báo YaRN trình bày lại. Nó không co đều mà đổi base: $b' = b \cdot s^{d_{head}/(d_{head}-2)}$. Cặp nhanh nhất giữ nguyên, cặp chậm nhất bị chia đúng $s$, và các cặp giữa bị chia ít hơn: với $d_{head} = 128$, $s = 4$, base 10 000 thành 40 890, cặp $i = 32$ bị chia 2,02. Biến thể **dynamic** (emozilla, 2023, cũng là một bài đăng Reddit) tính lại $b'$ theo độ dài chuỗi hiện tại.

**NTK-by-parts** (bloc97, 2023, trong một pull request trên GitHub) và **YaRN** (Peng và cộng sự, 2023, cũng trình bày lại NTK-by-parts) làm việc theo bước sóng: với $\rho_i = L / \lambda_i$ là số vòng cặp $i$ xoay trong ngữ cảnh cũ, cặp có $\rho_i > \beta$ giữ nguyên, cặp có $\rho_i < \alpha$ bị chia $s$ như PI, ở giữa nội suy tuyến tính (họ dùng $\alpha = 1$, $\beta = 32$ cho Llama).

YaRN thêm một nhiệt độ cho softmax, $\sqrt{1/t} = 0{,}1 \ln s + 1$, cài bằng cách nhân cả cos lẫn sin với hệ số đó (`attention_factor` trong transformers), nên logit nhân với $1/t$: với $s = 8$ là 1,208 và logit tăng 1,459 lần. Họ kéo dài Llama 2 7B và 13B tới 128 nghìn token, dùng ít token hơn 10 lần và ít bước hơn 2,5 lần so với các phương pháp trước.

**Llama 3.1** dùng một quy tắc cùng tinh thần với NTK-by-parts. `config.json` của Llama 3.1 8B (đọc từ bản sao công khai `NousResearch/Meta-Llama-3.1-8B`) có `rope_theta: 500000.0`, `max_position_embeddings: 131072` và đoạn dưới; trong transformers 5, các trường này nằm trong `config.rope_parameters`, còn `config.json` trên Hub vẫn ghi `rope_scaling`.

```json
"rope_scaling": {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                 "original_max_position_embeddings": 8192, "rope_type": "llama3"}
```

Với $L = 8\,192$: cặp có bước sóng dưới $L / 4 = 2\,048$ giữ nguyên tần số; cặp có bước sóng trên $L / 1 = 8\,192$ bị chia 8; ở giữa, với $\sigma = (L / \lambda - 1) / (4 - 1)$, tần số mới là $(1 - \sigma)\,\theta / 8 + \sigma\,\theta$. Hàm `apply_scaling` của Meta và `_compute_llama3_parameters` của transformers cài đúng công thức này. Với $d_{head} = 128$ và base 500 000: 29 cặp đầu giữ nguyên, 29 cặp cuối bị chia 8, và 6 cặp $i = 29$ tới 34 (bước sóng 2 402 tới 6 695) bị chia 1,21; 1,55; 2,03; 2,69; 3,68 và 5,26.

:::question llama3-band

:::question context-extension

Các phương pháp này chỉ đổi `inv_freq` hay hệ số nhân của cos và sin, nên kernel attention (FlashAttention và các kernel của hệ thống phục vụ) không phải sửa. Thứ thay đổi là dung lượng KV cache phải cấp phát cho ngữ cảnh dài hơn: 131 072 token nhân với số byte mỗi token mà mục 8.3–8.6, bài 5 đã tính.

Perplexity trên tài liệu dài chưa đủ để đánh giá: cả bài báo PI lẫn YaRN đo thêm passkey retrieval (giấu một dãy số ở vị trí ngẫu nhiên trong văn bản dài và hỏi lại), vì một mô hình có thể có perplexity tốt nhờ ngữ cảnh gần mà vẫn không lấy được thông tin ở xa.

## Bài tập

Bài tập cài đặt bằng NumPy:

- `rope_inv_freq`, `rope_angles`: tần số và góc.
- `apply_rope_interleaved` và `apply_rope_half`: RoPE theo hai cách xếp cặp (`apply_rope` chọn theo tên có sẵn).
- `interleaved_to_half` và `half_to_interleaved`: hoán vị hàng của $W_Q$, $W_K$ như script chuyển đổi của transformers, và phép ngược của nó.
- `rope_score` và `rope_score_by_offset`: điểm giữa query ở $m$ và key ở $n$, và cùng điểm đó tính bằng một phép xoay $R_{n-m}$.
- `linear_scaled_inv_freq`, `ntk_aware_base`, `yarn_attention_factor` và `llama3_inv_freq`: các quy tắc kéo dài ngữ cảnh.

Test kiểm tra RoPE so với một bản dùng số phức và một bản dùng ma trận xoay tường minh, điểm chỉ phụ thuộc khoảng cách, điểm của hai cách khớp nhau sau khi hoán vị trọng số, và tần số của Llama 3.1 so với giá trị tính sẵn từ công thức của transformers.

:::exercise rope-tools

## Tóm tắt

- RoPE xoay $q$ và $k$ theo vị trí ngay trước tích vô hướng, nên với cùng nội dung điểm chỉ phụ thuộc khoảng cách.
- Base và cách xếp cặp là một phần của checkpoint. Quên hoán vị $W_Q$, $W_K$ khi đổi cách xếp vẫn cho điểm đúng ở vị trí 0, nên phải so logit ở nhiều vị trí.
- Tính góc ở FP32: BF16 chỉ biểu diễn đúng mọi số nguyên tới 256.
- Key vào cache sau khi xoay, nên cache gắn với vị trí: prefix caching chỉ dùng lại một tiền tố ở đúng chỗ cũ (mục 18.1, bài 2).
- Quá độ dài huấn luyện, các cặp chậm gặp góc lạ. PI co mọi cặp; NTK-aware, YaRN và quy tắc llama3 giữ cặp nhanh nhất, co cặp chậm.
