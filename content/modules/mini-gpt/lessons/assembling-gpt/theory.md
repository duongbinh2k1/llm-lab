# Ghép một GPT

Mục 8.2, bài 3 dựng khối decoder kiểu Llama: RMSNorm, attention GQA có RoPE, MLP SwiGLU, hai phép cộng residual. Mục 7.2, bài 3 dựng hai đầu của một mô hình ngôn ngữ: embedding, lớp đầu ra, weight tying, loss của token kế tiếp. Bài này ghép hai phần đó thành một **GPT** hoàn chỉnh và trả lời những câu mà một kỹ sư phải trả lời trước khi huấn luyện hay phục vụ nó.

Các câu đó là: mô hình có những tensor nào và bao nhiêu tham số, khởi tạo thế nào để loss ban đầu đúng như dự kiến, loss tính trên những vị trí nào khi có padding, và vòng sinh văn bản chạy ra sao khi nhiều prompt dài ngắn khác nhau đi chung một batch. Bài 2 huấn luyện chính mô hình này trên văn bản thật.

## Từ khối tới mô hình

Một GPT kiểu Llama là bốn phần nối tiếp:

$$\text{ids} \xrightarrow{\ E\ } x_0 \xrightarrow{\text{khối } 1..L} x_L \xrightarrow{\text{RMSNorm cuối}} h \xrightarrow{\ \texttt{lm\_head}\ } \text{logit} \in \mathbb{R}^{n \times V}$$

Embedding $E$ cỡ $V \times d$ là một phép gather (mục 7.2, bài 3). Không có embedding vị trí: thông tin vị trí đi vào qua phép xoay RoPE của $q$ và $k$ bên trong mỗi khối (mục 8.1, bài 2). Chuẩn hóa cuối đứng giữa luồng residual và `lm_head` vì mọi khối chỉ cộng thêm vào luồng, nên độ lớn của $x_L$ tùy độ sâu (mục 8.2, bài 3); `lm_head` cần đầu vào có thang đo cố định.

Với **weight tying**, `lm_head.weight` **là** `embed.weight`: một `Parameter` duy nhất xuất hiện ở hai chỗ (mục 5.3, bài 1). Trong PyTorch đó là một phép gán, `self.lm_head.weight = self.embed.weight`; `named_parameters()` liệt kê nó một lần, `state_dict()` vẫn ghi cả hai tên.

Tổng tham số là công thức của mục 8.2, bài 3. Mô hình mà bài 2 huấn luyện có $V = 257$ (256 byte và một token BOS), $d = 192$, $L = 6$, 6 head, 2 head key/value ($d_{head} = 32$), $d_\text{ff} = 512$:

$$N = 6\big(\underbrace{2 \cdot 192 \cdot 192 + 2 \cdot 192 \cdot 64}_{98\,304} + \underbrace{3 \cdot 192 \cdot 512}_{294\,912} + 384\big) + \underbrace{257 \cdot 192}_{49\,344} + 192 = 2\,411\,136.$$

Không dùng weight tying thì thêm $49\,344$, thành $2\,460\,480$. Ở mô hình byte, ma trận embedding chỉ chiếm 2 %; khác hẳn GPT-2 bản nhỏ, nơi nó chiếm 31 % (mục 5.3, bài 1).

:::question count-small

## GPT-2 và Llama: cùng một khung

GPT-2 (Radford và cộng sự, 2019) có cùng bốn phần, khác ở các thành phần mà mục 8.1 và 8.2 đã so sánh. Theo `modeling_gpt2.py` của transformers 5.27.1:

| Thành phần | GPT-2 | Kiểu Llama (bài này) |
|---|---|---|
| Vị trí | `wpe`: bảng học được $1\,024 \times d$, cộng vào embedding | RoPE trong attention, không có tham số |
| Chuẩn hóa | LayerNorm có bias, `layer_norm_epsilon` = $10^{-5}$ | RMSNorm, không bias |
| MLP | $4d$, GELU xấp xỉ tanh (`gelu_new`) | SwiGLU, $d_\text{ff} \approx \tfrac{8}{3}d$ |
| Bias | mọi phép chiếu và mọi LayerNorm | không có |
| Attention | MHA, Q, K, V gộp trong `c_attn` | GQA |
| `lm_head` | `nn.Linear(bias=False)`, `tie_word_embeddings` mặc định `True` | tùy mô hình: Llama 3 8B tách rời, Llama 3.2 1B dùng chung |

Các phép chiếu của GPT-2 dùng lớp `Conv1D` riêng của transformers, lưu trọng số dạng (vào, ra), chuyển vị so với `nn.Linear`: chuyển checkpoint GPT-2 sang một mô hình viết bằng `nn.Linear` mà quên chuyển vị thì kích thước vẫn khớp với mọi ma trận vuông $d \times d$, nhưng kết quả sai.

Với cùng $d = 768$, $L = 12$, $V = 50\,257$, MHA và $d_\text{ff} = 2\,048$, bản kiểu Llama có $123\,551\,232$ tham số, so với $124\,439\,808$ của GPT-2. Mỗi lớp gần như bằng nhau (7 079 424 so với 7 087 872), vì $3 \cdot d \cdot \tfrac{8}{3}d = 8d^2$ đúng bằng MLP $4d$ của GPT-2 (mục 8.2, bài 2); phần chênh chủ yếu là `wpe`, $1\,024 \cdot 768 = 786\,432$.

`wpe` còn quyết định một giới hạn cứng: GPT-2 không có vector cho vị trí 1 024, nên không thể nhận chuỗi dài hơn. RoPE không có bảng, nhưng mô hình chỉ được huấn luyện tới một độ dài nào đó (mục 8.1, bài 2); `max_seq_len` của bài tập là giới hạn đó.

:::question gpt2-vs-llama

## Khởi tạo và loss ban đầu

Ngay sau khởi tạo, mô hình chưa biết gì, nên loss hợp lý nhất là của phân phối đều: $\ln V$ nat mỗi token, $\log_2 V$ bit. Với $V = 257$ là $5{,}549$ nat, $8{,}006$ bit. Nếu logit ban đầu có độ lệch chuẩn $\sigma$ nhỏ và không phụ thuộc nhãn, khai triển log-sum-exp tới bậc hai cho

$$\mathbb{E}[\text{loss}] \approx \ln V + \tfrac{1}{2}\sigma^2.$$

Hàm `init_weights` của bài tập theo GPT-2 (mục 8.2, bài 3): mọi ma trận và cả embedding theo $\mathcal{N}(0,\ 0{,}02^2)$, `o_proj` và `down_proj` theo $\mathcal{N}\big(0,\ (0{,}02/\sqrt{2L})^2\big)$, mọi RMSNorm bằng 1. Với weight tying, ma trận dùng chung chỉ được khởi tạo **một lần**, theo thứ tự của `named_parameters()`.

Đo trên mô hình 2 411 136 tham số ở trên, 16 đoạn 256 byte của tập validation (bài 2), trung bình của ba seed, trong ngoặc là thấp nhất và cao nhất:

| Khởi tạo | Loss ban đầu (nat) | Độ lệch chuẩn của logit |
|---|---|---|
| `init_weights`, $\mathcal{N}(0,\ 0{,}02^2)$ cho embedding | 5,59 (5,55–5,62) | 0,30 |
| như trên, riêng embedding $\mathcal{N}(0, 1)$ | 186 (181–191) | 18,4 |
| mặc định của PyTorch, không gọi `init_weights` | 177 (176–178) | 17,9 |

Hàng đầu khớp công thức: $5{,}549 + 0{,}30^2/2 = 5{,}594$. Hai hàng sau lặp lại hiện tượng mục 7.2, bài 3 đã đo trên mô hình MLP, nhưng nặng hơn nhiều: `nn.Embedding` mặc định khởi tạo $\mathcal{N}(0, 1)$, và khi ma trận đó cũng là lớp đầu ra thì logit lớn cỡ $\sqrt{d}$. Loss 186 nat ở bước 0 nghĩa là gradient đầu tiên rất lớn; gradient clipping (bài 2) giới hạn gradient đưa vào optimizer, nhưng không sửa được khởi tạo: logit vẫn lớn cỡ $\sqrt{d}$ cho tới khi optimizer kéo được embedding về.

Một hệ quả nữa của weight tying, đo được trên cùng mô hình: khi chưa huấn luyện, trạng thái ẩn ở vị trí $t$ gần như song song với embedding của chính token ở vị trí đó, nên logit của token đó trung bình 1,94 trong khi các logit khác quanh 0,03. Argmax trùng token đầu vào ở **100 %** vị trí: mô hình chưa huấn luyện, giải mã greedy, lặp lại byte cuối của prompt mãi. Bản không dùng weight tying không có hiện tượng này (0 %). Thấy văn bản sinh ra lặp một ký tự thì đó là dấu hiệu chưa huấn luyện hoặc nạp sai checkpoint, không phải lỗi giải mã.

**Kiểm tra đầu tiên của mọi lần huấn luyện**: in loss ở bước 0 và so với $\ln V$. Cao hơn nhiều là khởi tạo sai thang đo; thấp hơn nhiều là nhãn bị rò vào đầu vào, thường do quên dịch nhãn (phần sau).

:::question init-loss

## Loss của token kế tiếp

Logit ở vị trí $t$ dự đoán token ở vị trí $t + 1$. Với một chuỗi $n$ token có $n - 1$ mục tiêu:

$$\mathcal{L} = -\frac{1}{|\mathcal{T}|} \sum_{(b, t) \in \mathcal{T}} \log p_\theta\big(x_{b, t+1} \mid x_{b, \le t}\big)$$

với $\mathcal{T}$ là tập các cặp (hàng, vị trí) được tính. Trung bình lấy trên **token**, không phải trên chuỗi rồi trên batch (mục 5.3, bài 2): hai cách chỉ trùng nhau khi mọi chuỗi có cùng số mục tiêu.

Bài tập tách việc dịch khỏi loss. `shift_labels` dựng một tensor nhãn cùng kích thước với `ids`, `labels[:, t] = ids[:, t+1]`, cột cuối là `IGNORE_INDEX = -100`, giá trị mà `F.cross_entropy` bỏ qua theo mặc định. `lm_loss` chỉ là cross-entropy trung bình trên các nhãn khác $-100$, tính ở FP32 trở lên (mục 5.3, bài 3).

Quên dịch là lỗi im lặng: mô hình học dự đoán chính token đầu vào, việc mà mask nhân quả cho phép nhìn thấy, và loss tụt về gần 0 chỉ sau vài chục bước (bài 2 đo được 0,18 nat sau 25 bước). Một loss huấn luyện thấp bất thường là thứ cần kiểm tra trước tiên, không phải một kết quả tốt.

**Với padding, vị trí nào được tính.** Một mục tiêu $x_{t+1}$ chỉ có nghĩa khi cả $x_{t+1}$ lẫn vị trí $t$ dự đoán nó là token thật. Ở batch đệm bên trái, ô đệm cuối cùng đứng ngay trước token thật đầu tiên. `ForCausalLMLoss` của transformers (file `loss/loss_utils.py`) nhận `labels` chưa dịch, tự dịch bằng cách thêm $-100$ vào cuối, và chỉ nhìn `labels`, không nhìn `attention_mask`.

Nếu người dùng đặt nhãn của các ô đệm bằng $-100$, token thật đầu tiên vẫn là một mục tiêu, được dự đoán từ trạng thái của một ô đệm. `shift_labels` của bài tập đòi cả hai ô là token thật, nên token đầu của mỗi chuỗi không bao giờ là mục tiêu, giống chuỗi không đệm. Khi huấn luyện, người ta thường đệm bên phải, nơi hai quy tắc cho cùng kết quả.

:::question shift-labels

## Sinh văn bản: prefill rồi decode

Sinh văn bản là lặp: tính logit của vị trí cuối, chọn một token, nối vào, lặp lại. Mục 8.3–8.6, bài 4 đã cho thấy KV cache biến mỗi bước thành một forward của **một** token:

1. **Prefill**: một forward trên cả prompt $P$ token, nhận logit của vị trí cuối và cache của $L$ lớp.
2. **Decode**: mỗi bước chọn token, đưa đúng token đó cùng cache vào forward, nhận logit kế tiếp.

Sinh $G$ token cần $G$ lượt forward (một prefill, $G - 1$ decode); token cuối không cần đưa lại vào mô hình vì không ai dùng logit sau nó. Tổng số vị trí đi qua mô hình là $P + G - 1$. Không có cache, bước thứ $i$ tính lại cả $P + i$ vị trí: tổng $GP + G(G-1)/2$. Với $P = G = 100$ là 14 950 so với 199.

Vòng lặp dừng khi đủ `max_new_tokens`, khi một token kết thúc (EOS) xuất hiện, hoặc khi chạm cửa sổ ngữ cảnh. Bài tập kiểm tra giới hạn cuối **trước** khi chạy: độ dài prompt sau khi đệm cộng `max_new_tokens` không được vượt `max_seq_len`. Một hệ phục vụ thật có thể cắt prompt hoặc dừng sớm; điều không được làm là âm thầm chạy quá độ dài mà mô hình được huấn luyện.

Cache của mô hình bài 2 tốn $2 \cdot L \cdot H_{kv} \cdot d_{head} = 2 \cdot 6 \cdot 2 \cdot 32 = 768$ số mỗi vị trí, $3\,072$ byte ở FP32 (cách tính của mục 8.3–8.6, bài 5).

:::question cache-cost

## Một batch prompt dài ngắn khác nhau

Phục vụ nhiều prompt cùng lúc cần ghép chúng thành một tensor. Prompt được **đệm bên trái**: căn phải để token cuối của mọi hàng nằm ở cùng cột cuối, nơi lấy logit để chọn token kế tiếp, và token mới của mọi hàng được nối vào cùng một cột. Đệm bên phải thì mỗi hàng có vị trí cuối riêng, token mới phải chen vào giữa các ô đệm. `generate` của transformers cảnh báo "right-padding was detected" khi cột cuối của `attention_mask` có số 0.

Ba thứ phải đi cùng các ô đệm:

- **`attention_mask`** dạng (batch, $n_\text{cache} + n$), bằng 1 ở token thật và 0 ở ô đệm. Mask 4 chiều của attention là mask nhân quả **và** key là token thật, nên không token thật nào nhìn thấy ô đệm.
- **Vị trí** lấy từ mask: `position_ids = mask.cumsum(-1) - 1`, ô đệm đặt 0, đúng công thức mà `_prepare_position_ids_for_generation` của transformers dùng (mục 8.1, bài 2). Token thật đầu tiên của mọi hàng ở vị trí 0, như khi chạy một mình. Ở bước decode, mask nối thêm một cột 1 cho mọi hàng, kể cả hàng đã xong, như `generate` làm.
- **Hàng toàn mask.** Query ở một ô đệm bên trái không có key thật nào để nhìn. Softmax viết tay trên một hàng toàn $-\infty$ cho NaN; `F.scaled_dot_product_attention` của PyTorch 2.16 trả về 0 cho hàng đó (đo trên CPU). Bài tập không phụ thuộc vào hành vi đó: cho mỗi query nhìn thấy chính ô của nó, nên không hàng nào rỗng, còn kết quả ở token thật không đổi. Transformers từng xử lý các hàng như vậy bằng `AttentionMaskConverter._unmask_unattended` (mở hết key cho hàng đó), nay đã deprecated.

Với RoPE riêng nó, cộng cùng một hằng số vào mọi vị trí của một hàng không đổi $q \cdot k$, vì điểm số chỉ phụ thuộc hiệu hai vị trí (mục 8.1, bài 2), nên ở batch chỉ đệm bên trái, đánh số theo ô cũng cho cùng logit ở token thật, chỉ chênh sai số làm tròn. `position_ids` cần cho vị trí tuyệt đối học được kiểu GPT-2 (`wpe`), và cho mask có lỗ ở giữa, nơi hiệu vị trí giữa hai token thật khác hiệu số ô.

Vì ô đệm chỉ là ô bị che, logit ở các token thật của một hàng đệm phải bằng logit của prompt đó khi chạy một mình. Đo trên mô hình 2,4 triệu tham số vừa khởi tạo (độ lệch chuẩn 0,1 để logit đủ lớn) với hai prompt 40 và 7 byte: chênh lớn nhất $8{,}9 \times 10^{-6}$ ở FP32 (logit cỡ 4,6) và $1{,}9 \times 10^{-14}$ ở FP64. Không bằng từng bit vì hai tensor có hình dạng khác nhau nên phép cộng dồn đi theo thứ tự khác (mục 2.6, bài 2).

Ở FP32, sai số đó đủ để đổi argmax khi hai logit gần bằng nhau, nên sinh greedy theo batch và từng prompt riêng có thể tách nhau sau nhiều bước; test của bài tập so ở FP64.

Ô đệm không miễn phí. Prompt 40 và 7 byte trong một batch nghĩa là 33 vị trí của hàng thứ hai là ô đệm, tốn compute ở prefill và tốn chỗ trong cache cho tới hết lượt sinh. Đó là lý do các engine phục vụ như vLLM không đệm: token của các chuỗi được xếp liền nhau (mục 19.1) và cache được cấp theo từng chuỗi (mục 18.1).

:::question left-padding

## Chọn token là một hàm cắm vào

Vòng sinh không cần biết token được chọn thế nào: nó nhận một hàm từ logit (batch, $V$) ra id (batch,). Bài tập có hai hàm:

- **Greedy**: `argmax`, hòa thì lấy id nhỏ nhất (đúng quy ước của `torch.argmax`). Tất định.
- **Lấy mẫu** từ $\text{softmax}(z/\text{temperature})$ bằng `torch.multinomial` với một `torch.Generator` riêng, để hai lần chạy cùng seed cho cùng văn bản mà không phụ thuộc trạng thái ngẫu nhiên toàn cục (mục 2.3, bài 4 về lấy mẫu và seed; mục 2.6, bài 3 về công thức temperature).

Top-k, top-p và min-p chỉ cần logit, nên là những hàm khác cắm vào đúng chỗ này; repetition, frequency và presence penalty cần thêm các token đã có của mỗi hàng, nên hàm chọn token phải nhận cả chúng (mục 8.8, bài 1). Beam search giữ nhiều giả thuyết cho mỗi prompt và giải mã có ràng buộc giữ trạng thái riêng cho từng hàng, nên chúng thay đổi cả vòng lặp (mục 8.8, bài 2). Hàng đã gặp EOS vẫn nằm trong batch: nó nhận token đệm ở các bước sau và đầu ra của nó không ghi thêm gì, như `generate` của transformers làm với `pad_token_id`.

:::question generate-loop

## Bài tập

`gpt.py` có sẵn khối decoder của mục 8.2 (đúng): `GPTConfig`, `RMSNorm`, `rope_cos_sin` nhận vị trí theo từng hàng, `apply_rope`, `Attention` nhận mask 4 chiều và KV cache, `MLP`, `Block`. Phần cần viết:

- `position_ids` và `make_attention_mask`: vị trí từ mask, mask nhân quả và padding với query luôn thấy chính nó.
- `GPT`: `__init__` với weight tying, và `forward` nhận `attention_mask` cùng cache.
- `init_weights` và `count_parameters` như mục 8.2, bài 3 (ở đây với embedding dùng chung), `shift_labels`, `lm_loss`.
- `left_pad`, `greedy`, `sample`, và `generate`: một lần prefill, mỗi bước một token với cache.

Test kiểm tra logit so với một bản cài đặt độc lập viết trong test từ `state_dict`, từng hàng của batch đệm so với prompt chạy một mình, vị trí khi mask có lỗ, quy trình khởi tạo chính xác và loss ban đầu gần $\ln V$, nhãn khi có padding, sinh greedy so với một vòng tính lại từ đầu không cache, sinh theo batch so với từng prompt, số lượt forward, EOS, và tính tái lập khi lấy mẫu; phần decode có cache và đếm tham số đã kiểm ở mục 8.2, bài 3 chỉ được kiểm lại ngắn gọn.

:::exercise assemble-gpt

## Tóm tắt

- In loss ở bước 0 và so với $\ln V$: cao hơn nhiều là khởi tạo sai thang đo, thấp hơn nhiều là nhãn bị rò vào đầu vào.
- Logit ở vị trí $t$ dự đoán token $t + 1$; trung bình loss lấy trên token, và mục tiêu chỉ tính khi cả hai vị trí là token thật.
- Sinh $G$ token từ prompt $P$ token với KV cache cần $G$ lượt forward và $P + G - 1$ vị trí.
- Batch prompt dài ngắn khác nhau thì đệm bên trái, vị trí lấy từ `attention_mask`. Logit khớp với bản chạy riêng tới sai số làm tròn, nhưng ô đệm vẫn tốn compute và cache; mục 18.1 và 19.1 bỏ phần đệm đó.
- Bài 2 huấn luyện chính mô hình này.
