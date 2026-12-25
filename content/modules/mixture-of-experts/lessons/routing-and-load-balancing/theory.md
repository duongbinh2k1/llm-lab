# Định tuyến và cân bằng tải

Mục 8.2, bài 2 đã cho thấy MLP chiếm phần lớn tham số của một lớp (80,8 % với Llama 3 8B) và, ở ngữ cảnh ngắn, phần lớn FLOP. Mục 5.2, bài 1 đã nêu vì sao chỗ để mở rộng mô hình là MLP chứ không phải attention: MLP áp riêng cho từng token.

**Mixture-of-experts** (MoE) thay một MLP bằng $E$ MLP gọi là **chuyên gia** (expert), cộng một **bộ định tuyến** (router) chọn cho mỗi token $k$ chuyên gia trong số đó. Tham số của phần MLP tăng $E$ lần (tổng tham số của mô hình tăng ít hơn, vì attention và embedding dùng chung), còn FLOP mỗi token chỉ tăng theo $k$. Attention, chuẩn hóa và luồng residual của khối decoder (mục 8.2, bài 3) giữ nguyên.

Bài này đi qua những gì nằm giữa router và chuyên gia: cách tính giá trị cổng của Mixtral, Qwen, Switch và DeepSeek-V3 (đọc từ mã nguồn `transformers` 5.27.1), cách gom token cho từng chuyên gia và cộng kết quả lại, vì sao tải giữa các chuyên gia không đều và tự dồn thêm, ba cách kéo nó về (loss phụ của Switch, z-loss, bias của DeepSeek-V3), capacity và thứ tự bỏ token, và shared expert. Bài 2 tính chi phí: tham số, FLOP và byte trọng số khi decode.

Bài tập cài đặt một lớp MoE bằng PyTorch với ba kiểu cổng, capacity với thứ tự bỏ token chính xác, loss cân bằng tải, z-loss và bước cập nhật bias, kiểm tra bằng một vòng lặp tính từng token.

## Lớp MoE

Ký hiệu như mục 8.2, bài 2: $x \in \mathbb{R}^d$ là một vector hàng của luồng residual sau chuẩn hóa. Router là một ma trận $W_r \in \mathbb{R}^{d \times E}$ không bias, cho **logit của router** $z = x W_r \in \mathbb{R}^E$. Từ $z$, một quy tắc **gating** chọn tập $\mathcal{K}(x)$ gồm $k$ chuyên gia và **giá trị cổng** $g_i$ của chúng, và đầu ra là

$$y = \sum_{i \in \mathcal{K}(x)} g_i \, \mathrm{FFN}_i(x)$$

với mỗi $\mathrm{FFN}_i$ là một MLP SwiGLU của mục 8.2, bài 2, có trọng số riêng. Router chỉ có $E \cdot d$ tham số: với Mixtral 8x7B ($d = 4\,096$, $E = 8$) là 32 768 mỗi lớp, so với 176 160 768 của một chuyên gia.

Ba mô hình dùng xuyên suốt bài, với số liệu đọc từ giá trị mặc định của lớp config trong `transformers` (Mixtral 8x7B, Qwen1.5-MoE-A2.7B, DeepSeek-V3): Mixtral có $E = 8$, $k = 2$ ở mọi lớp. Qwen1.5-MoE có $E = 60$ chuyên gia hẹp ($d_\text{ff} = 1\,408$), $k = 4$, cộng một **shared expert** ($d_\text{ff} = 5\,632$) mà mọi token đi qua. DeepSeek-V3 có $E = 256$ ($d_\text{ff} = 2\,048$), $k = 8$, một shared expert cùng độ rộng, và 3 lớp đầu dùng MLP thường (`first_k_dense_replace = 3`).

## Gating: softmax rồi top-k, top-k rồi softmax, sigmoid

Lấy $E = 4$, $k = 2$ và $z = (2;\ 1;\ 0{,}5;\ -1)$.

**Softmax rồi top-k** (Mixtral, Qwen, OLMoE trong `transformers`): $p = \mathrm{softmax}(z) = (0{,}6095;\ 0{,}2242;\ 0{,}1360;\ 0{,}0303)$, chọn hai chuyên gia có $p$ lớn nhất (0 và 1). Mixtral chia cho tổng của chúng, $0{,}8337$, được $g = (0{,}7311;\ 0{,}2689)$. Qwen2-MoE và Qwen3-MoE có cờ `norm_topk_prob`, mặc định `False` trong lớp config, và khi đó $g = (0{,}6095;\ 0{,}2242)$: tổng các cổng nhỏ hơn 1 và đầu ra MoE bị thu nhỏ theo độ chắc chắn của router. Cờ này là một phần của checkpoint; đọc nó trong `config.json` của mô hình, đừng đoán theo họ mô hình.

**Top-k rồi softmax** (Shazeer và cộng sự, 2017): giữ hai logit lớn nhất rồi softmax trên chúng. Kết quả **bằng đúng** cách của Mixtral: softmax đơn điệu nên chọn cùng hai chuyên gia, và $p_i / (p_0 + p_1) = e^{z_i} / (e^{z_0} + e^{z_1})$ vì mẫu số chung của softmax triệt tiêu. Với $k = 2$, $g_0 = \sigma(z_0 - z_1) = \sigma(1) = 0{,}7311$. Bài tập kiểm tra hai cách cho cùng chỉ số và cùng trọng số tới sai số làm tròn; chúng chỉ khác nhau khi không chuẩn hóa lại.

:::question gating-weights

**Top-1 của Switch** (Fedus và cộng sự, 2022): $k = 1$, cổng là $g = p_i$ **không** chuẩn hóa lại. Chuẩn hóa lại một chuyên gia duy nhất cho $g = p_i / p_i = 1$ bất kể logit, và đạo hàm của loss theo $W_r$ qua cổng bằng 0: router không học được gì từ loss chính, chỉ đứng yên ở giá trị khởi tạo hoặc trôi theo loss phụ. Bảng ở phần sau đo đúng trường hợp này. Với $k \ge 2$ chuẩn hóa lại vẫn để lại gradient qua tỉ lệ giữa các cổng.

:::question top1-renorm

**Sigmoid** (DeepSeek-V3): $s_i = \sigma(z_i)$, mỗi chuyên gia một điểm độc lập, không cạnh tranh qua mẫu số. Ví dụ trên: $s = (0{,}8808;\ 0{,}7311;\ 0{,}6225;\ 0{,}2689)$. Chọn top-k theo $s_i + b_i$ với $b$ là **bias cân bằng tải** (phần sau), nhưng cổng lấy từ $s_i$ không có bias, chuẩn hóa trên các chuyên gia được chọn và nhân với `routed_scaling_factor` (2,5 trong config của DeepSeek-V3). Với $b = (-0{,}3;\ 0;\ 0{,}2;\ 0)$, điểm chọn là $(0{,}5808;\ 0{,}7311;\ 0{,}8225;\ 0{,}2689)$: chuyên gia 2 và 1 được chọn thay cho 0 và 1, với cổng $2{,}5 \cdot (0{,}4599;\ 0{,}5401)$.

`DeepseekV3TopkRouter` còn giới hạn theo nhóm: 256 chuyên gia chia thành `n_group = 8` nhóm, điểm của một nhóm là tổng hai điểm cao nhất trong nhóm, chỉ `topk_group = 4` nhóm tốt nhất được xét. Bài báo DeepSeek-V3 dùng giới hạn này để mỗi token đi tới tối đa 4 node khi chuyên gia nằm trên nhiều máy (mục 23.1, bài 3). Bài tập bỏ phần nhóm. Với cùng trọng số, `MixtralSparseMoeBlock`, `Qwen2MoeSparseMoeBlock` (phần chuyên gia định tuyến), `DeepseekV3MoE` (với `n_group = 1`) và lời giải của bài tập cho cùng đầu ra tới sai số tương đối cỡ $10^{-7}$: softmax hay sigmoid của router trong `transformers` tính ở FP32, lời giải ở FP64.

Mixtral, Qwen2-MoE và DeepSeek-V3 đều đưa router lên FP32 dù mô hình chạy BF16, nhưng ở hai mức khác nhau. Mixtral và Qwen2-MoE chỉ tính softmax ở FP32 (`softmax(router_logits.float())`); phép nhân $x W_r$ vẫn chạy ở dtype của mô hình, nên logit là BF16. DeepSeek-V3 và Switch tính cả phép nhân của router ở FP32 (trọng số router FP32, `router_dtype`); Switch gọi đó là "selective precision". Logit router chênh ở bit cuối có thể đổi chuyên gia được chọn khi hai điểm gần hòa, và một lựa chọn khác là một hàm khác hẳn, không phải một sai số nhỏ.

## Dispatch và combine

Viết thẳng công thức trên thành vòng lặp theo token thì mỗi token gọi $k$ MLP nhỏ trên một vector: rất nhiều kernel, mỗi kernel một phép nhân ma trận–vector. Cách làm thật đảo vòng lặp: với mỗi chuyên gia, **dispatch** (gom) mọi token chọn nó thành một ma trận, chạy chuyên gia một lần trên ma trận đó, nhân từng hàng với cổng của nó, rồi **combine** (cộng dồn) về đúng hàng của token:

```python
for e in range(E):
    tok, slot = torch.where(indices == e)          # tokens that chose expert e, and in which slot
    if tok.numel():
        out.index_add_(0, tok, experts[e](x[tok]) * weights[tok, slot, None])
```

`MixtralExperts.forward` trong `transformers` viết gần đúng như vậy, chỉ lặp qua các chuyên gia có ít nhất một token (`expert_hit`). vLLM 0.35.0 làm cùng việc mà không lặp trong Python: `moe_align_block_size` sắp các cặp (token, chuyên gia) theo chuyên gia và đệm số token của mỗi chuyên gia lên bội của kích thước khối của phép nhân, rồi một kernel Triton chạy tất cả chuyên gia. Thứ tự cộng trong phép cộng dồn phụ thuộc vào cách gom, nên kết quả chỉ khớp vòng lặp từng token tới sai số làm tròn (mục 2.6, bài 2).

:::question dispatch-order

## Mất cân bằng tải

Một batch có $T$ token (mọi chuỗi gộp lại), tức $Tk$ **lượt chọn** (cặp token, vị trí trong top-k). Đặt $f_i$ là tỉ lệ lượt chọn rơi vào chuyên gia $i$, nên $\sum_i f_i = 1$, và gọi **tải** của chuyên gia là $E f_i$: bằng 1 khi chia đều. Vì mỗi token chọn $k$ chuyên gia khác nhau, một chuyên gia nhận tối đa $T$ lượt, nên tải không vượt quá $E/k$.

Tải không đều gây hai vấn đề. Về tính toán, các chuyên gia chạy song song (trên nhiều GPU ở mục 23.1, bài 3), và bước chậm nhất quyết định thời gian, nên chuyên gia có tải 3 làm cả lớp chậm như thể mọi chuyên gia có tải 3. Về chất lượng, chuyên gia ít được chọn ít nhận gradient, học chậm hơn, nên router càng ít chọn nó: vòng lặp tự củng cố này dẫn tới **expert collapse**, vài chuyên gia gánh hết, phần còn lại là tham số chết.

Đo trên một bài toán đồ chơi: $x \in \mathbb{R}^{16}$ lấy từ 32 cụm Gauss có tần suất không đều (softmax của 32 số lấy từ phân phối chuẩn), nhãn $y = x A_c \in \mathbb{R}^8$ với ma trận $A_c$ riêng cho từng cụm. Mô hình $h = x W_\text{in}$ ($d = 32$), $\hat y = (h + \mathrm{MoE}(h)) W_\text{out}$, $E = 8$ chuyên gia SwiGLU với $d_\text{ff} = 32$, Adam với learning rate $3 \cdot 10^{-3}$, 1 500 bước, batch 512, loss MSE.

Kết quả tính trên 8 192 điểm kiểm tra, 5 seed (0–4), mỗi seed đổi cả bài toán (tâm cụm, ma trận, tần suất) lẫn khởi tạo; mọi cột là trung bình của 5 seed, trong ngoặc là thấp nhất và cao nhất của MSE. Cột "bỏ" là tỉ lệ lượt chọn bị bỏ nếu áp capacity (phần sau) trên cả 8 192 token. Top-1:

| Cấu hình top-1 | MSE kiểm tra | Tải lớn nhất | Tải nhỏ nhất | Bỏ, $c = 1$ | Bỏ, $c = 1{,}25$ |
|---|---|---|---|---|---|
| cổng $p_i$, không loss phụ | 0,0368 (0,0287–0,0425) | 2,95 | 0,008 | 45,0 % | 35,6 % |
| cổng $p_i$, $\alpha = 0{,}01$ | 0,0357 (0,0313–0,0415) | 2,65 | 0,12 | 30,6 % | 22,3 % |
| cổng $p_i$, $\alpha = 0{,}1$ | 0,0293 (0,0250–0,0376) | 1,14 | 0,83 | 4,2 % | 0 % |
| chuẩn hóa lại ($g = 1$), không loss phụ | 0,0416 (0,0399–0,0427) | 2,23 | 0,29 | 26,4 % | 17,7 % |
| chuẩn hóa lại ($g = 1$), $\alpha = 0{,}01$ | 0,157 (0,137–0,178) | 1,20 | 0,81 | 5,7 % | 0 % |

Không có loss phụ, ở 4 trong 5 seed có một chuyên gia không nhận token kiểm tra nào: collapse thật, dù mô hình bé. Với $\alpha = 0{,}1$ tải lớn nhất còn 1,14 và MSE thấp hơn cấu hình không loss phụ ở 4 trong 5 seed. Hai dòng cuối là cái bẫy của top-1 chuẩn hóa lại: router không nhận gradient từ MSE, nên không loss phụ thì $W_r$ giữ giá trị khởi tạo (cách chia chỉ đổi theo $h$, thứ vẫn được huấn luyện), và có loss phụ thì nó chỉ học chia đều, không học chia đúng, MSE gấp khoảng 4 lần.

## Loss cân bằng tải của Switch

$f_i$ đếm lượt chọn nên không có đạo hàm. Switch thêm một đại lượng khả vi, $P_i$ = trung bình của $\mathrm{softmax}(z)_i$ trên các token trong batch, và loss phụ

$$\mathcal{L}_\text{aux} = \alpha \cdot E \sum_{i=1}^{E} f_i P_i$$

Gradient chỉ đi qua $P_i$, và nó đẩy xác suất xuống ở các chuyên gia đang nhận nhiều lượt ($f_i$ lớn). Khi chia đều, $f_i = P_i = 1/E$ và $E \sum_i f_i P_i = 1$; khi mọi token dồn vào một chuyên gia với xác suất gần 1, nó tiến tới $E$. Giá trị 1 không phải cận dưới: khi $f$ và $P$ ngược chiều nhau tổng có thể nhỏ hơn 1 một chút. Switch dùng $\alpha = 0{,}01$.

`load_balancing_loss_func` của Mixtral (dùng chung cho Qwen-MoE, OLMoE) đếm $f_i$ là số lượt chọn chia cho số **token**, không chia cho số lượt chọn, nên $\sum_i f_i = k$ và giá trị khi chia đều là $k$, không phải 1: với 64 token top-2 chia đều 16 lượt cho mỗi chuyên gia và logit gần bằng nhau, hàm trả về 2,0. Hàm cũng nối logit router của mọi lớp lại rồi mới tính $f$ và $P$, và `router_aux_loss_coef` mặc định là 0,001 trong config của Mixtral và Qwen-MoE, 0,01 trong config của OLMoE. Chép $\alpha$ từ một bài báo sang một codebase khác mà không xem định nghĩa của $f$ thì hệ số thực tế sai đi $k$ lần.

Một điểm mù của cả hai định nghĩa: khi mọi $P_i = 1/E$ (router chưa học gì, logit bằng nhau), $E \sum_i f_i P_i = \sum_i f_i$ bất kể $f$. Chạy hàm của `transformers` với logit toàn 0, mọi token chọn cùng hai chuyên gia 0 và 1 (hòa, chỉ số nhỏ trước) và hàm vẫn trả về 2,0, đúng bằng giá trị khi chia đều: loss không phân biệt được cân bằng với collapse khi $P$ đều, và gradient qua $P$ mới là thứ đẩy router ra khỏi đó.

Top-2, cùng bài toán, cùng 5 seed. Các dòng softmax dùng softmax rồi top-k có chuẩn hóa lại (cách của Mixtral) với loss phụ hệ số $\alpha$; các dòng sigmoid dùng cổng của DeepSeek-V3 và bias cân bằng tải với bước $\gamma$ (phần "Cân bằng không cần loss phụ" ở dưới), không loss phụ:

| Cấu hình top-2 | MSE kiểm tra | Tải lớn nhất | Tải nhỏ nhất | Bỏ, $c = 1$ | Bỏ, $c = 1{,}25$ |
|---|---|---|---|---|---|
| softmax, không loss phụ | 0,0172 (0,0141–0,0195) | 1,73 | 0,47 | 17,2 % | 8,6 % |
| softmax, $\alpha = 0{,}01$ | 0,0177 (0,0151–0,0199) | 1,64 | 0,62 | 14,4 % | 6,6 % |
| softmax, $\alpha = 0{,}1$ | 0,0217 (0,0181–0,0245) | 1,16 | 0,84 | 4,4 % | 0,01 % |
| softmax, $\alpha = 1$ | 0,0252 (0,0241–0,0274) | 1,07 | 0,93 | 1,6 % | 0 % |
| sigmoid, không bias | 0,0222 (0,0196–0,0247) | 1,72 | 0,53 | 17,0 % | 9,0 % |
| sigmoid, bias $\gamma = 0{,}001$ | 0,0259 (0,0240–0,0283) | 1,05 | 0,97 | 1,1 % | 0 % |
| sigmoid, bias $\gamma = 0{,}01$ | 0,0258 (0,0223–0,0303) | 1,21 | 0,85 | 4,2 % | 0,8 % |

Với top-2 không có collapse, và ép cân bằng làm MSE tăng: các cụm của bài toán có tần suất không đều, nên cách chia tốt nhất cho MSE cũng không đều. Đây là đánh đổi thật mà DeepSeek-V3 nêu: gradient của loss phụ cạnh tranh với gradient của loss chính. Lợi ích của cân bằng ở quy mô LLM nằm chủ yếu ở phần cứng (capacity, chuyên gia trên nhiều GPU), thứ bài toán đồ chơi này không đo. Một bài toán, 5 seed, nên chỉ đọc hướng của các khác biệt, không đọc độ lớn.

:::question aux-loss-value

## Router z-loss

Softmax không đổi khi cộng cùng một hằng số vào mọi logit, nên loss chính không giữ mức tuyệt đối của $z$ lại: logit router có thể trôi tới giá trị rất lớn. Logit lớn làm phép mũ trong BF16 hay FP16 mất chính xác (mục 2.6, bài 3) và làm router nhảy chuyên gia khi logit chỉ đổi chút ít. Với $T$ token trong batch, ST-MoE (Zoph và cộng sự, 2022) thêm

$$\mathcal{L}_z = \frac{1}{T} \sum_{t=1}^{T} \Big(\log \sum_{i=1}^{E} e^{z_{t,i}}\Big)^2$$

phạt log-sum-exp của từng token; `router_z_loss_coef` mặc định 0,001 trong config Switch Transformers của `transformers`. Với $z = (2;\ 1;\ 0{,}5;\ -1)$, log-sum-exp là 2,4952 và z-loss là 6,2259; cộng 10 vào mọi logit, softmax không đổi nhưng z-loss thành 156,13. Đó đúng là thứ nó phạt: mức tuyệt đối của logit, thứ softmax không thấy.

## Cân bằng không cần loss phụ

DeepSeek-V3 (DeepSeek-AI, 2024) không dùng loss phụ làm công cụ cân bằng chính nữa. Mỗi chuyên gia có một bias $b_i$ chỉ dùng để **chọn** (phần sigmoid ở trên). Sau mỗi bước huấn luyện, đếm số lượt chọn $T_i$ của từng chuyên gia trên batch, so với trung bình $\bar T = Tk/E$:

$$b_i \leftarrow b_i + \gamma \cdot \mathrm{sign}(\bar T - T_i)$$

Chuyên gia quá tải bị trừ $\gamma$, chuyên gia thiếu tải được cộng $\gamma$. Bias không nằm trong đồ thị tính gradient và không chạm vào giá trị cổng, nên nó không thêm một gradient nào cạnh tranh với loss chính, dù việc đổi chuyên gia được chọn vẫn ảnh hưởng tới loss đó; trong `transformers` nó là buffer `e_score_correction_bias`, nạp từ checkpoint và không có bước cập nhật. Bài báo dùng $\gamma = 0{,}001$ cho 14,3 nghìn tỉ token đầu và 0 cho 500 tỉ token cuối, cùng một loss phụ theo từng chuỗi với hệ số rất nhỏ ($10^{-4}$) để tránh một chuỗi dồn hết vào vài chuyên gia.

Trong bảng top-2, $\gamma = 0{,}001$ cho tải lớn nhất 1,05, chặt hơn cả $\alpha = 1$, với MSE tăng 0,0037 so với sigmoid không bias; $\alpha = 1$ làm MSE tăng 0,0080 so với softmax không loss phụ. Hai so sánh có hai mốc khác nhau (sigmoid tự nó kém hơn softmax trên bài toán này), nên con số chỉ gợi ý, không chứng minh. $\gamma = 0{,}01$ cân bằng kém hơn (tải lớn nhất 1,21), có lẽ vì bước cố định quá lớn so với khoảng cách giữa các điểm sigmoid.

:::question bias-balancing

## Capacity và token bị bỏ

Khi chuyên gia nằm trên nhiều thiết bị, mỗi chuyên gia cần một vùng nhớ kích thước cố định, để chương trình biên dịch (XLA ở GShard và Switch) và phép giao tiếp giữa các thiết bị có hình dạng tĩnh. GShard (Lepikhin và cộng sự, 2021) và Switch đặt **capacity** của mỗi chuyên gia

$$C = \Big\lceil c \cdot \frac{T k}{E} \Big\rceil$$

với $c$ là **capacity factor**. Lượt chọn vượt $C$ bị **bỏ** (dropped): token đó không qua chuyên gia ấy, và nếu mọi lượt của nó bị bỏ thì đầu ra MoE của nó bằng 0, chỉ còn luồng residual đi tiếp. Với $T = 64$, $E = 8$, $k = 2$: $C = 16$ ở $c = 1$ và 20 ở $c = 1{,}25$.

Thứ tự xét quyết định ai bị bỏ. Bài tập dùng thứ tự của GShard: mọi lựa chọn thứ nhất trước, rồi mọi lựa chọn thứ hai, nên một token không mất chuyên gia chính vì lựa chọn phụ của token khác. Trong mỗi lượt, bài tập có hai chế độ: `position` xét theo vị trí token, `score` theo cổng **của lượt đó** giảm dần. Batch prioritized routing của V-MoE (Riquelme và cộng sự, 2021) gần với `score` nhưng không giống: nó sắp token **một lần** theo cổng lớn nhất của token và giữ thứ tự đó cho mọi lượt, nên ở lượt hai có thể bỏ những lượt khác.

`SwitchTransformersTop1Router` dùng `cumsum` theo trục chuỗi, tức là thứ tự vị trí trong từng chuỗi, dù docstring của nó nói sắp theo xác suất router. Với thứ tự vị trí, token cuối chuỗi bị bỏ nhiều hơn token đầu.

Ví dụ của bài tập: 4 token, 2 chuyên gia, $C = 2$, lựa chọn thứ nhất là $(0, 0, 0, 1)$ với cổng $(0{,}6;\ 0{,}9;\ 0{,}7;\ 0{,}8)$, lựa chọn thứ hai là $(1, 1, 1, 0)$ với cổng $(0{,}4;\ 0{,}1;\ 0{,}3;\ 0{,}2)$. Theo vị trí: token 0 và 1 lấy hai chỗ của chuyên gia 0, token 2 bị bỏ, token 3 vào chuyên gia 1; lượt hai chỉ còn chỗ cho token 0 ở chuyên gia 1.

Theo cổng: chuyên gia 0 nhận token 1 và 2 (cổng 0,9 và 0,7), token 0 mất lựa chọn chính nhưng giữ được chỗ cuối của chuyên gia 1 ở lượt hai, vì cổng thứ hai của nó (0,4) lớn hơn 0,3 và 0,1 của token 2 và 1. Batch prioritized routing xét lượt hai theo thứ tự cổng lớn nhất của từng token (token 1, 3, 2, 0), nên chỗ cuối của chuyên gia 1 về tay token 1 và token 0 mất cả hai lựa chọn.

Bảng ở trên cho thấy cần $c$ bao nhiêu: không cân bằng, top-1 mất 45 % lượt chọn ở $c = 1$; cân bằng tốt, $c = 1{,}25$ không mất gì. Capacity tính theo từng nhóm token nhỏ trên mỗi thiết bị thì dao động thống kê lớn hơn và bỏ nhiều hơn. Khi phục vụ, token bị bỏ hay không còn phụ thuộc vào các request khác cùng batch: cùng một prompt cho đầu ra khác nhau theo tải của server (cùng loại vấn đề với seed ở mục 8.8, bài 1).

**Dropless MoE.** MegaBlocks (Gale và cộng sự, 2023) viết phép tính của các chuyên gia thành phép nhân ma trận thưa theo khối, mỗi chuyên gia nhận đúng số token của nó, không có capacity và không bỏ token. vLLM cũng không bỏ token: `moe_align_block_size` chỉ đệm, không cắt. DeepSeek-V3 báo cáo không bỏ token nào cả khi huấn luyện lẫn khi suy luận, nhờ cân bằng tải đủ tốt.

:::question capacity-drop

## Shared expert và chuyên gia nhỏ

DeepSeekMoE (Dai và cộng sự, 2024) đổi hai thứ. **Chia nhỏ chuyên gia** (fine-grained): tách mỗi chuyên gia thành $m$ chuyên gia hẹp hơn $m$ lần và chọn $mk$ chuyên gia, nên FLOP và tổng tham số giữ nguyên mà số tổ hợp tăng vọt: 16 chuyên gia chọn 2 có $\binom{16}{2} = 120$ tổ hợp, 64 chuyên gia chọn 8 có $\binom{64}{8} = 4\,426\,165\,368$. **Shared expert**: vài chuyên gia luôn được dùng cho mọi token, gánh phần kiến thức chung để các chuyên gia định tuyến không phải học lại cùng một thứ.

Hai mô hình dùng shared expert khác nhau ở một chi tiết. `DeepseekV3MoE` cộng thẳng đầu ra của shared expert. `Qwen2MoeSparseMoeBlock` nhân nó với một cổng sigmoid riêng, $\sigma(x\, w_\text{shared})$ với $w_\text{shared} \in \mathbb{R}^{d}$, nên mỗi token tự chỉnh mức dùng phần chung. Mixtral không có shared expert. Bài tập cài theo cách của DeepSeek (cộng không trọng số).

:::question moe-variants

## Bài tập

Bài tập dùng PyTorch trên CPU. `moe.py` có sẵn `Routing`, `MoEOutput`, lớp `Expert` (SwiGLU với tên của Hugging Face), hàm `_top_k` (hòa thì chỉ số nhỏ hơn) và `MoELayer.__init__`. Cần viết:

- `route`: ba kiểu cổng `softmax_topk`, `topk_softmax`, `sigmoid`, có hoặc không chuẩn hóa lại, bias chỉ để chọn, hệ số nhân.
- `expert_capacity` và `capacity_mask`: capacity và các lượt chọn được giữ, theo lượt rồi theo vị trí hoặc theo cổng.
- `MoELayer.forward`: router, chọn, capacity, mỗi chuyên gia được gọi đúng một lần trên các token của nó, cộng có trọng số, shared expert.
- `load_balancing_loss`, `router_z_loss` và `update_expert_bias`.

Test kiểm tra từng kiểu cổng so với bản tham chiếu viết từng token, rằng hai cách softmax cho cùng kết quả và top-1 chuẩn hóa lại cho cổng 1, lớp MoE khớp một vòng lặp từng token kể cả với capacity và shared expert, mỗi chuyên gia chỉ được gọi một lần, các ví dụ capacity của bài, giá trị của loss phụ khi cân bằng (1) và khi collapse ($E$), z-loss khi dịch logit, chiều cập nhật của bias và việc nó cân bằng một router thiên về một chuyên gia, và rằng không hàm nào sửa dữ liệu vào.

:::exercise moe-layer

## Tóm tắt

- Mỗi token đi qua $k$ trong $E$ chuyên gia. Tham số của phần MLP tăng $E$ lần, FLOP mỗi token chỉ tăng theo $k$.
- Đọc cách tính cổng trong config của checkpoint, đừng đoán theo họ mô hình. Với top-1, giữ nguyên xác suất làm cổng để router còn nhận gradient từ loss chính.
- Tải không đều tự dồn thêm và có thể dẫn tới expert collapse. Loss phụ kéo tải về đều nhưng cạnh tranh với loss chính; bias của DeepSeek-V3 chỉ tác động lên việc chọn. Hệ số $\alpha$ chỉ có nghĩa cùng định nghĩa của $f_i$.
- Capacity cho hình dạng tĩnh, đổi lại có token bị bỏ.
- Bài 2 tính chi phí; mục 23.1, bài 3 đặt chuyên gia lên nhiều GPU.
