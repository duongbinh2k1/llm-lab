# Chi phí của MoE

Bài 1 đã dựng lớp MoE: router chọn $k$ trong $E$ chuyên gia cho mỗi token. Bài này đếm cái giá của nó bằng ba đơn vị mà mục 8.2, bài 2 và bài 3 đã dùng cho mô hình dense: **tham số**, **FLOP mỗi token** và **byte trọng số đọc ở mỗi bước decode**. Với mô hình dense ba con số này đi cùng nhau. Với MoE chúng tách ra: bộ nhớ theo **tham số tổng** $N_\text{tot}$, FLOP theo **tham số hoạt động** $N_\text{act}$ (các tham số một token thật sự đi qua), còn byte đọc khi decode nằm ở giữa và phụ thuộc vào kích thước batch $B$.

Mọi con số về mô hình thật trong bài tính từ giá trị mặc định của lớp config trong `transformers` 5.27.1 (`MixtralConfig` cho Mixtral 8x7B, `Qwen2MoeConfig` cho Qwen1.5-MoE-A2.7B, `DeepseekV3Config` cho DeepSeek-V3). Tổng tham số được kiểm tra bằng cách dựng chính các mô hình đó trên thiết bị `meta` của PyTorch (chỉ có hình dạng, không cấp bộ nhớ) và đếm `numel()` của mọi tham số: khớp từng tham số với công thức của bài. Mọi con số byte giả sử trọng số ở BF16, 2 byte mỗi tham số, và không tính KV cache (mục 8.3–8.6, bài 5).

Bài tập viết một bộ tính chi phí từ một dataclass config: tham số theo từng thành phần, FLOP mỗi token, số chuyên gia trung bình được đọc, byte mỗi bước decode và cường độ tính toán, cộng một mô phỏng Monte Carlo cho router không đều.

## Tham số tổng và tham số hoạt động

Một lớp MoE có $E$ chuyên gia SwiGLU độ rộng $d_\text{ff}$, mỗi chuyên gia $3 d\, d_\text{ff}$ tham số, cộng router $E d$. Một token đi qua $k$ chuyên gia. Gọi $L_\text{moe}$ là số lớp MoE; phần còn lại (embedding, attention, chuẩn hóa, router, shared expert, các lớp MLP dense) là $N_\text{rest}$:

$$N_\text{tot} = N_\text{rest} + L_\text{moe} \cdot E \cdot 3 d\, d_\text{ff}, \qquad N_\text{act} = N_\text{rest} + L_\text{moe} \cdot k \cdot 3 d\, d_\text{ff}$$

Mixtral 8x7B, tính tay: mỗi chuyên gia $3 \cdot 4\,096 \cdot 14\,336 = 176\,160\,768$; 32 lớp × 8 chuyên gia là $45\,097\,156\,608$. Phần khác gồm embedding và `lm_head` không dùng chung ($2 \cdot 32\,000 \cdot 4\,096 = 262\,144\,000$), attention GQA ($32 \cdot 41\,943\,040$, như Llama 3 8B ở mục 8.2, bài 2), chuẩn hóa ($65 \cdot 4\,096$) và router ($32 \cdot 8 \cdot 4\,096$): tổng $1\,605\,636\,096$. Vậy $N_\text{tot} = 46\,702\,792\,704$ và $N_\text{act} = 1\,605\,636\,096 + 32 \cdot 2 \cdot 176\,160\,768 = 12\,879\,925\,248$: đúng hai con số 46,7 tỉ và 12,9 tỉ mà Mistral công bố. Tên "8x7B" không có nghĩa là 56 tỉ: tám chuyên gia dùng chung attention và embedding.

:::question active-params

| Mô hình | $E$, $k$, shared | $N_\text{tot}$ | $N_\text{act}$ | $N_\text{tot}/N_\text{act}$ | Chuyên gia định tuyến / tổng | BF16, mọi trọng số |
|---|---|---|---|---|---|---|
| Mixtral 8x7B | 8, 2, 0 | 46 702 792 704 | 12 879 925 248 | 3,63 | 96,6 % | 87,0 GiB |
| Qwen1.5-MoE-A2.7B | 60, 4, 1 | 14 315 784 192 | 2 689 173 504 | 5,32 | 87,0 % | 26,7 GiB |
| DeepSeek-V3 | 256, 8, 1 | 671 026 404 352 | 37 552 282 624 | 17,87 | 97,5 % | 1 249,9 GiB |

Qwen1.5-MoE cần thêm ba chi tiết: bias của Q, K, V (như Qwen2.5 ở mục 8.2, bài 2), một shared expert độ rộng 5 632 với cổng sigmoid $d$ tham số mỗi lớp, và attention MHA 16 head.

DeepSeek-V3 có 3 lớp đầu dense ($d_\text{ff} = 18\,432$) và attention MLA (mục 8.3–8.6, bài 3) với $187\,107\,328$ tham số mỗi lớp, đếm từ năm ma trận và hai lớp chuẩn hóa của `DeepseekV3Attention`. Hai dòng này cho đúng 14,3 tỉ tổng và 2,7 tỉ hoạt động mà Qwen công bố (A2.7B trong tên là số hoạt động), và 671 tỉ tổng, 37 tỉ hoạt động mà bài báo DeepSeek-V3 công bố (con số đếm ở đây là 37,55 tỉ, gồm cả embedding và `lm_head`).

Cột "chuyên gia định tuyến / tổng" cho thấy gần hết tham số của một MoE nằm trong các chuyên gia mà mỗi token chỉ chạm một phần nhỏ. Tỉ số $N_\text{tot}/N_\text{act}$ tăng từ 3,6 lên gần 18 qua ba thế hệ: các mô hình mới dùng nhiều chuyên gia nhỏ hơn (bài 1, DeepSeekMoE) và chọn tỉ lệ $k/E$ nhỏ hơn ($1/4$, $1/15$, $1/32$).

## FLOP mỗi token và bộ nhớ

Forward của một token tốn 2 FLOP cho mỗi trọng số mà nó nhân (mục 8.2, bài 3), và nó chỉ nhân trọng số của $k$ chuyên gia: FLOP mỗi token là $2 N_\text{act}$ trừ embedding đầu vào (một phép tra bảng) và chuẩn hóa. Với Mixtral là $25\,497\,174\,016$, khoảng 25,5 GFLOP, so với khoảng 93 GFLOP của một mô hình dense 46,7 tỉ tham số. Huấn luyện theo quy tắc $6N$ của mục 8.7, bài 2 cũng dùng $N_\text{act}$. Router thêm $2Ed$ FLOP mỗi lớp, không đáng kể.

Bộ nhớ thì theo $N_\text{tot}$: router chọn chuyên gia cho từng token ở từng lớp, nên mọi chuyên gia phải sẵn sàng. Mixtral ở BF16 cần 87,0 GiB chỉ cho trọng số, hơn bộ nhớ của một GPU 80 GB (H100 báo 79,6 GiB), dù FLOP mỗi token của nó chỉ bằng một mô hình 13 tỉ tham số. DeepSeek-V3 cần 1 249,9 GiB ở BF16 (checkpoint gốc ở FP8, khoảng 625 GiB, gần hết 637 GiB của 8 GPU 80 GB nên không còn đủ chỗ để chạy), phải chia cho nhiều GPU dù FLOP mỗi token chỉ như một mô hình dense khoảng 37 tỉ.

Đây là đánh đổi gốc của MoE: mua chất lượng của nhiều tham số bằng bộ nhớ thay vì bằng tính toán. Lượng tử hóa trọng số (mục 21.1) giảm phần bộ nhớ này trước tiên.

:::question memory-vs-flops

## Decode theo batch: bao nhiêu chuyên gia được đọc

Mục 8.2, bài 2 đã nói rằng ở batch 1 mỗi bước decode đọc mọi trọng số một lần và mỗi byte chỉ dùng cho khoảng 1 FLOP, nên decode bị giới hạn bởi băng thông bộ nhớ. Với MoE ở batch 1, mỗi lớp chỉ đọc $k$ chuyên gia: số byte bằng của mô hình dense có $N_\text{act}$ tham số. Với batch $B$, mỗi token chọn tập chuyên gia riêng, và một chuyên gia phải được đọc nếu **ít nhất một** token trong batch chọn nó.

Giả sử mỗi token chọn một tập $k$ chuyên gia đều ngẫu nhiên, độc lập giữa các token. Một chuyên gia cụ thể nằm trong tập của một token với xác suất $k/E$, nên không token nào chọn nó với xác suất $(1 - k/E)^B$, và theo tính tuyến tính của kỳ vọng, số chuyên gia khác nhau được đọc ở một lớp là

$$D(B) = E\Big(1 - \big(1 - \tfrac{k}{E}\big)^B\Big)$$

$D(1) = k$ và $D(B) \to E$. Mixtral ($E = 8$, $k = 2$) với $B = 4$: $8 (1 - 0{,}75^4) = 5{,}47$. Bài tập kiểm tra công thức bằng cách liệt kê mọi tổ hợp với $E = 5$, $k = 2$, $B = 3$.

| $B$ | Mixtral $D$ | Mixtral GiB/bước | Qwen1.5-MoE $D$ | Qwen1.5-MoE GiB/bước | DeepSeek-V3 $D$ | DeepSeek-V3 GiB/bước |
|---|---|---|---|---|---|---|
| 1 | 2,00 | 23,75 | 4,00 | 4,43 | 8,00 | 68,22 |
| 4 | 5,47 | 60,17 | 14,47 | 8,48 | 30,53 | 175,42 |
| 16 | 7,92 | 85,90 | 40,11 | 18,39 | 101,96 | 515,27 |
| 64 | 8,00 | 86,75 | 59,27 | 25,81 | 222,44 | 1 088,50 |
| 256 | 8,00 | 86,75 | 60,00 | 26,09 | 255,92 | 1 247,80 |

Số byte mỗi bước gồm mọi trọng số không phải chuyên gia định tuyến (kể cả `lm_head`, trừ bảng embedding đầu vào vì chỉ $B$ hàng được tra) cộng $L_\text{moe} \cdot D(B)$ chuyên gia. Mixtral đọc 99 % số chuyên gia từ $B = 16$; DeepSeek-V3 với $k/E = 1/32$ cần khoảng $B = 128$ để chạm 98 % chuyên gia. Tỉ lệ $k/E$ càng nhỏ, MoE càng giữ được lợi thế byte ở batch vừa.

:::question distinct-experts

**Router không đều.** Công thức giả sử mọi chuyên gia được chọn như nhau. Mô phỏng một router có xác suất chọn tỉ lệ với $1/i^s$ theo thứ hạng $i$ (luật Zipf), mỗi token lấy $k$ chuyên gia không lặp lại theo các xác suất đó (mẹo Gumbel-top-k, mở rộng của Gumbel-max ở mục 2.3, bài 4), 2 000 lần thử với `np.random.default_rng(B)`; các cột $B$ là số chuyên gia khác nhau trung bình của một lớp, cột $E f_{\max}$ đo trên 200 000 token:

| $E$, $k$ | Router | Trọng số lớn nhất $E\,p_{\max}$ | Tải lớn nhất $E f_{\max}$ | $B = 4$ | $B = 16$ | $B = 64$ |
|---|---|---|---|---|---|---|
| 64, 8 | đều (công thức) | 1,00 | 1,00 | 26,48 | 56,44 | 63,99 |
| 64, 8 | Zipf $s = 0{,}5$ | 4,38 | 3,66 | 25,21 | 53,08 | 63,86 |
| 64, 8 | Zipf $s = 1$ | 13,49 | 7,11 | 21,45 | 44,58 | 62,12 |
| 256, 8 | đều (công thức) | 1,00 | 1,00 | 30,53 | 101,96 | 222,44 |
| 256, 8 | Zipf $s = 1$ | 41,80 | 25,14 | 25,00 | 68,29 | 152,60 |

$E\,p_{\max}$ là trọng số của chuyên gia nóng nhất so với mức đều; vì mỗi token lấy $k$ chuyên gia không lặp, tải thật $E f_{\max}$ (bài 1) bị chặn bởi $E/k$, nên chỉ còn 3,66; 7,11 và 25,14. Router không đều chạm ít chuyên gia hơn, nên đọc ít byte hơn: công thức đều là **cận trên** của số chuyên gia trung bình với mọi router khi các token độc lập (bất đẳng thức Jensen, vì $1 - (1 - q)^B$ lõm theo xác suất $q$ một chuyên gia nằm trong tập của một token).

Nhưng đó không phải tin tốt: chuyên gia nóng nhận nhiều token hơn hẳn, và khi các chuyên gia nằm trên nhiều GPU, GPU giữ nó thành nút cổ chai (bài 1). Một mô hình được huấn luyện có cân bằng tải gần với dòng "đều" hơn trên toàn tập, nhưng trong một batch các token của cùng một chủ đề vẫn có thể dồn vào vài chuyên gia.

:::question skewed-routing

## Cường độ tính toán: MoE so với hai mô hình dense

**Cường độ tính toán** (arithmetic intensity) là FLOP chia cho byte đọc. Một bước decode bị giới hạn bởi băng thông khi cường độ thấp hơn tỉ số $R$ giữa FLOP/s và byte/s của GPU, cỡ vài trăm với GPU trung tâm dữ liệu ở BF16 (roofline, mục 14, bài 2). Với một mô hình dense ở BF16, bước decode batch $B$ làm $B \cdot 2N$ FLOP trên khoảng $2N$ byte: cường độ xấp xỉ $B$.

Với MoE, FLOP là $B \cdot 2 N_\text{act}$ còn byte tăng theo $D(B)$; khi $B$ đủ lớn để chạm mọi chuyên gia, cường độ tiến tới $B \cdot N_\text{act}/N_\text{tot}$, chính xác hơn là $0{,}274 B$ với Mixtral và $0{,}055 B$ với DeepSeek-V3.

So sánh Mixtral với hai mô hình dense có cấu trúc tương tự: một mô hình có $N_\text{act}$ tham số (cùng FLOP mỗi token) và một mô hình có $N_\text{tot}$ tham số (cùng bộ nhớ). Tỉ số byte mỗi bước:

| $B$ | Cường độ MoE (FLOP/byte) | Byte MoE / dense cùng $N_\text{act}$ | Byte MoE / dense cùng $N_\text{tot}$ |
|---|---|---|---|
| 1 | 1,00 | 1,00 | 0,27 |
| 4 | 1,58 | 2,53 | 0,69 |
| 16 | 4,42 | 3,62 | 0,99 |
| 64 | 17,52 | 3,65 | 1,00 |
| 1 024 | 280,31 | 3,65 | 1,00 |

Ba chế độ hiện ra. Ở batch 1, MoE đọc đúng như dense cùng $N_\text{act}$: độ trễ mỗi token của một luồng đơn như một mô hình 12,9 tỉ, không nhanh hơn.

Khi batch tăng tới vài chục, MoE và dense cùng $N_\text{act}$ đều còn bị giới hạn bởi băng thông và MoE đọc gần như mọi chuyên gia: thời gian mỗi bước như dense 46,7 tỉ, gấp 3,65 lần dense cùng FLOP, và lợi thế batch 1 biến mất.

Khi batch vượt $R$, dense cùng bộ nhớ bị giới hạn bởi tính toán trong khi MoE vẫn chỉ tốn thời gian đọc byte (cùng số byte với dense đó), nên MoE bắt đầu thắng; lợi thế tăng dần tới khoảng 3,65 lần khi MoE cũng chạm $R$ ở $B \approx 3{,}65 R$, vì từ đó mỗi token chỉ tốn FLOP của 12,9 tỉ tham số. Prefill (nhiều token mỗi chuỗi) và phục vụ batch rất lớn rơi vào chế độ này.

Với DeepSeek-V3, ngưỡng MoE chạm $R$ là $B \approx 18{,}3 R$, hàng nghìn token mỗi bước trên toàn hệ thống: một lý do để phục vụ nó bằng batch rất lớn trải trên nhiều GPU, mỗi GPU giữ một phần chuyên gia. Bảng không tính KV cache, thứ cũng tăng theo batch và ngữ cảnh (mục 8.3–8.6, bài 5); với MLA nó nhỏ, nhưng không bằng 0.

:::question decode-regimes

## Chuyên gia trên nhiều GPU

Với 1 249,9 GiB trọng số ở BF16 (khoảng 625 GiB ở FP8), DeepSeek-V3 không chạy được trên một máy 8 GPU 80 GB. **Expert parallelism** đặt các chuyên gia khác nhau lên các GPU khác nhau: mỗi lớp MoE gửi mỗi token tới GPU giữ chuyên gia của nó và gửi kết quả về, hai phép giao tiếp all-to-all mỗi lớp. Mục 23.1, bài 3 dạy chi phí giao tiếp đó, cách chồng nó lên tính toán, giới hạn số node mỗi token (4 với DeepSeek-V3, bài 1), và cách cân bằng tải quyết định GPU nào chậm nhất; công thức $D(B)$ của bài này áp dụng cho từng GPU với phần chuyên gia của nó.

Một cận trên cho lượng dữ liệu đó, tính tay với Mixtral: trạng thái ẩn của một token là $4\,096 \cdot 2 = 8\,192$ byte ở BF16. Nếu cả hai chuyên gia của nó nằm trên GPU khác, mỗi lớp gửi đi 2 bản (dispatch) và nhận về 2 kết quả (combine): $4 \cdot 8\,192 = 32\,768$ byte, tức 32 KiB mỗi token mỗi lớp, và 1 MiB mỗi token qua 32 lớp. Con số này không phụ thuộc vào $E$, chỉ vào $k$ và $d$; đó là lý do DeepSeek-V3 giới hạn số node mà một token được gửi tới.

## Chi phí ẩn của capacity

Bài 1 đặt capacity $C = \lceil c\, Tk/E \rceil$ cho mỗi chuyên gia. Một hệ thống dùng hình dạng tĩnh cấp chỗ và tính toán cho đủ $C$ token ở mọi chuyên gia, dù chuyên gia đó nhận ít hơn. Với $T = 4\,096$ token, Mixtral ($E = 8$, $k = 2$) và $c = 1{,}25$: $C = \lceil 1{,}25 \cdot 4\,096 \cdot 2 / 8 \rceil = 1\,280$ chỗ mỗi chuyên gia so với trung bình 1 024 token thật, nên FLOP của phần chuyên gia bằng $1{,}25$ lần mức cần, phần thừa là phép nhân trên các hàng 0. Giảm $c$ thì bớt phép tính thừa nhưng bỏ nhiều token hơn (bảng của bài 1).

Các bản cài đặt không bỏ token như MegaBlocks hay vLLM chỉ đệm số token của mỗi chuyên gia lên bội của kích thước khối, nên phần thừa nhỏ hơn nhiều khi mỗi chuyên gia nhận nhiều token. Ngược lại, khi decode với batch nhỏ mỗi chuyên gia chỉ nhận vài token, và phép nhân ma trận gần như là phép nhân ma trận–vector: đúng chế độ bị giới hạn bởi băng thông của bảng trên.

:::question intensity-claims

## Bài tập

Bài tập dùng NumPy và Python thuần. `cost.py` có sẵn dataclass `MoEConfig` (kèm kiểm tra miền giá trị và `n_moe_layers`), `ParamCounts` và `swiglu_params`. Cần viết:

- `attention_params_per_layer` (GQA, bias Q/K/V, hoặc giá trị cho sẵn như MLA) và `param_counts`: tham số theo từng thành phần, tổng và hoạt động.
- `flops_per_token`: FLOP của các phép nhân với trọng số mỗi token.
- `expected_distinct_experts`, `decode_step_bytes` và `arithmetic_intensity` cho decode theo batch dưới router đều.
- `simulate_distinct_experts`: Monte Carlo với Gumbel-top-k cho một vector xác suất bất kỳ.

Test kiểm tra số tham số của Mixtral 8x7B, Qwen1.5-MoE-A2.7B và DeepSeek-V3 so với con số đếm được từ `transformers` và so với một bản đếm từng ma trận, FLOP và byte so với công thức độc lập, $D(B)$ so với phép liệt kê mọi tổ hợp, giới hạn của byte và cường độ khi $B$ lớn, thủ tục mô phỏng chính xác với seed cố định, sự khớp với công thức khi router đều, và rằng hàm mô phỏng không sửa mảng xác suất.

:::exercise moe-cost-model

## Tóm tắt

- Bộ nhớ theo tham số tổng, FLOP theo tham số hoạt động: MoE mua chất lượng của nhiều tham số bằng bộ nhớ.
- Khi decode, một chuyên gia phải được đọc nếu ít nhất một token trong batch chọn nó. Với router đều và token độc lập, trung bình là $D(B) = E\big(1 - (1 - k/E)^B\big)$; router không đều chạm ít chuyên gia hơn, nhưng chuyên gia nóng thành nút cổ chai.
- Ở batch 1, MoE đọc số byte như mô hình dense cùng $N_\text{act}$. Ở batch vừa, nó đọc gần như mô hình dense cùng $N_\text{tot}$. Lợi thế FLOP chỉ hiện ra khi mô hình dense đã bị giới hạn bởi tính toán.
- Các so sánh này chưa tính KV cache. Mục 23.1, bài 3 thêm chi phí giao tiếp.
