# Ngân sách compute

Trước khi đặt máy, một lần tiền huấn luyện cần ba con số: bao nhiêu FLOP, bao nhiêu GPU-giờ, và bao nhiêu byte bộ nhớ mỗi tham số. Bài này suy ra cả ba từ config của mô hình, đối chiếu chúng với những lần chạy đã công bố (GPT-3, PaLM, Llama 3), rồi xử lý phần mà bảng tính thường quên: máy hỏng. Một cụm 16 384 GPU hỏng vài lần mỗi ngày, và chu kỳ checkpoint quyết định bao nhiêu phần trăm thời gian máy làm việc có ích.

Ký hiệu: $N$ là số tham số, $D$ số token huấn luyện, $C$ số FLOP huấn luyện, $n$ độ dài chuỗi, $L$ số lớp, $H$ số head, $d_{head}$ chiều mỗi head.

## Vì sao là 6ND

Một lớp tuyến tính $y = x W$ với $W$ dạng $d_\text{in} \times d_\text{out}$ tốn $2\,d_\text{in} d_\text{out}$ FLOP mỗi token ở forward: mỗi trọng số một phép nhân và một phép cộng. Cộng trên mọi ma trận của mô hình, forward tốn khoảng $2N$ FLOP mỗi token. Backward tính hai gradient cho mỗi lớp, theo đầu vào $\partial \mathcal{L}/\partial x = (\partial \mathcal{L}/\partial y) W^\top$ và theo trọng số $\partial \mathcal{L}/\partial W = x^\top (\partial \mathcal{L}/\partial y)$, mỗi cái cũng $2N$ (mục 2.2, bài 1). Vậy

$$
C \approx 6\,N\,D.
$$

Ví dụ: Chinchilla, 70 tỉ tham số trên 1,4 nghìn tỉ token, tốn $6 \cdot 7 \times 10^{10} \cdot 1{,}4 \times 10^{12} = 5{,}88 \times 10^{23}$ FLOP. Mục 8.2, bài 3 đã nêu con số $6N$ này; mục 8.7, bài 2 dùng nó cho GPT nhỏ: $5{,}93 \times 10^{13}$ FLOP.

Quy ước đếm: bài này đếm **mọi** tham số; với Llama 3 cách đếm này khớp con số FLOP công bố (bên dưới). Kaplan và cộng sự bỏ tham số embedding; embedding đầu vào thực ra là một phép tra bảng gần như không tốn FLOP, nên $6N$ đếm dư $6Vd$ mỗi token, khoảng 6,5 % với Llama 3 8B. Khi so hai con số, kiểm tra trước chúng đếm cùng một thứ.

:::question six-nd

## Số hạng attention

$6N$ chỉ đếm phép nhân với **trọng số**. Lõi attention, $q k^\top$ và nhân xác suất với $v$, nhân hai activation với nhau và không có trong $N$. Ở forward, một token nhìn $j$ key tốn $2 d_{head} j$ cho $q k^\top$ và $2 d_{head} j$ cho phần $v$ ở mỗi head, tức $4 H d_{head} j$ mỗi lớp. Với mask nhân quả, token ở vị trí $j = 1, \dots, n$ nhìn $j$ key, trung bình $(n+1)/2$. Nhân ba cho forward cộng backward:

$$
C_\text{attn} = 6\,L\,H\,d_{head}\,(n+1) \text{ FLOP mỗi token}.
$$

Llama 3 8B ($L = 32$, $H = 32$, $d_{head} = 128$, $N = 8\,030\,261\,248$) ở $n = 8\,192$: $C_\text{attn} = 6{,}44 \times 10^9$, so với $6N = 4{,}82 \times 10^{10}$, thêm **13,4 %**. Llama 3 405B ($L = 126$, $H = 128$) ở cùng $n$ chỉ thêm 4,2 %: $6N$ tăng như $L d^2$, attention như $L d n$, nên tỉ lệ xấp xỉ tỉ lệ thuận với $n/d$ ($n/d = 2$ với 8B, $0{,}5$ với 405B). Ước lượng $6ND$ đúng cho mô hình rộng với ngữ cảnh vừa phải, và sai dần khi ngữ cảnh dài so với chiều rộng.

PaLM viết số hạng này là $6 L H (2 Q T)$, gấp đôi của ta, vì đếm cả nửa ma trận bị mask; công thức của ta chỉ đếm nửa thật sự cần tính. Chênh lệch này nhỏ với PaLM 540B (khoảng 0,25 điểm phần trăm MFU) nhưng tới gần 5 điểm với Llama 3 8B ở $n = 8\,192$ và MFU 40 %, nên một con số MFU cần kèm quy ước của nó.

:::question attention-share

## Khi nào số 6 sai

- **Ngữ cảnh dài**: thêm $C_\text{attn}$ ở trên, tăng tuyến tính theo $n$.
- **MoE**: mỗi token chỉ đi qua $k$ chuyên gia, nên $N$ trong $6ND$ là **tham số hoạt động**, không phải tổng (mục 8.10, bài 2): 12,9 tỉ chứ không phải 46,7 tỉ với Mixtral 8x7B.
- **Activation checkpointing**: forward chạy lại trong backward, $8N$ thay vì $6N$, tức $4/3$ (mục 5.3, bài 3). Phần chạy lại là công việc của phần cứng, không phải của mô hình.
- **Lớp bị đóng băng**: lớp không có gradient trọng số tiết kiệm $2N$ của nó; nếu không có lớp nào cần học nằm dưới nó, backward bỏ qua hẳn và nó chỉ tốn $2N$. Fine-tune thêm adapter vào mọi lớp (mục 9.2) vẫn phải chạy backward qua mọi lớp: khoảng $4N$ mỗi token.

:::question six-nd-errors

## Từ FLOP tới GPU-giờ

$$
\text{GPU-giờ} = \frac{C}{\text{đỉnh FLOP/s} \cdot \text{MFU} \cdot 3\,600}.
$$

**Đỉnh FLOP/s** đọc từ datasheet, đúng kiểu dữ liệu và đúng dạng ma trận. Datasheet H100 SXM ghi BF16 Tensor Core 1 979 TFLOPS kèm chú thích "with sparsity": đó là cho ma trận thưa 2:4. Ma trận dày đặc của tiền huấn luyện là một nửa, **989,5** TFLOP/s; A100 SXM tương ứng là 312. Dùng nhầm con số thưa làm mọi ước lượng lạc quan gấp đôi.

**MFU** (model FLOPs utilization, định nghĩa của PaLM) là thông lượng token quan sát được nhân với FLOP **của mô hình** mỗi token, chia cho đỉnh của toàn cụm:

$$
\text{MFU} = \frac{\text{token/s} \cdot (6N + C_\text{attn})}{n_\text{GPU} \cdot \text{đỉnh}}.
$$

Phần chạy lại của activation checkpointing không được tính: đó là **HFU** (hardware FLOPs utilization). PaLM 540B trên 6 144 chip TPU v4 (đỉnh 275 TFLOP/s) đạt 238,3 nghìn token/s: $238\,300 \cdot 6 \cdot 540 \times 10^9 / (6\,144 \cdot 275 \times 10^{12}) = 45{,}7\,\%$ không tính attention, 46,2 % có attention theo quy ước của PaLM (45,9 % theo $C_\text{attn}$ nhân quả ở trên), HFU 57,8 %. Llama 3 405B báo MFU BF16 38–43 % trên 8 192–16 384 H100. Vì sao MFU không gần 100 % là chuyện của roofline (mục 14, bài 2).

:::question palm-mfu

## Tính lại hai lần chạy thật

**GPT-3 175B** (phụ lục D của bài báo): $N = 174{,}6$ tỉ, $D = 300$ tỉ, bỏ qua attention: $6ND = 3{,}14 \times 10^{23}$ FLOP, đúng con số họ công bố. Patterson và cộng sự ghi thông lượng đo được 24,6 TFLOP/s mỗi V100 (do OpenAI cung cấp) trên đỉnh 125, tức 19,7 %. Từ đó $3{,}14 \times 10^{23} / (24{,}6 \times 10^{12} \cdot 3\,600) = 3{,}55$ triệu GPU-giờ. Con số 14,8 ngày trong bài của họ được suy ra từ chính phép chia này với giả định 10 000 GPU, nên nó không phải một phép kiểm độc lập.

**Llama 3** (config từ Hugging Face): 8B có $N = 8\,030\,261\,248$; với 15 nghìn tỉ token, $6ND = 7{,}23 \times 10^{23}$, cộng attention ở $n = 8\,192$ là $8{,}19 \times 10^{23}$. 405B có $N = 405\,853\,388\,800$; với 15,6 nghìn tỉ token, $6ND = 3{,}80 \times 10^{25}$, khớp $3{,}8 \times 10^{25}$ của báo cáo. Ở MFU 40 % trên 16 384 H100, con số đó là 26,7 triệu GPU-giờ, 67,8 ngày.

Model card của Llama 3.1 ghi 30,84 triệu GPU-giờ H100 cho 405B. Chia ngược: $3{,}8 \times 10^{25} / (30{,}84 \times 10^6 \cdot 3\,600 \cdot 989{,}5 \times 10^{12}) = 34{,}6\,\%$ của đỉnh trên toàn bộ thời gian. Khớp với MFU 38–43 % lúc chạy nhân với hơn 90 % thời gian huấn luyện hiệu quả mà báo cáo nêu.

Với 8B, model card của **Llama 3** (bản tháng 4/2024) ghi 1,3 triệu GPU-giờ, tức chỉ 15,6 % (17,7 % có attention); model card của Llama 3.1 ghi 1,46 triệu cho bản 8B của nó. Không rõ các con số này gồm những gì ngoài lần chạy chính, nên đừng coi tỉ lệ đó là MFU của mô hình nhỏ.

## Bộ nhớ: 16 byte mỗi tham số

Huấn luyện với AdamW và mixed precision giữ cho mỗi tham số: trọng số BF16 (2 byte), gradient BF16 (2), bản chính (master weights) FP32 (4) và hai moment của Adam FP32 (8): **16 byte** (mục 2.1, bài 4; mục 5.2, bài 3), chưa tính activation. Autocast của PyTorch ở mục 5.3, bài 3 chia khác, $4 + 4 + 8$, nhưng cùng tổng. Llama 3 8B: $16 \cdot 8{,}03 \times 10^9$ byte = 119,7 GiB, hơn một GPU 80 GB. 405B: 6 047,7 GiB, ít nhất 76 H100 chỉ để chứa trạng thái (một H100 80 GB có 81 559 MiB, mục 8.3–8.6, bài 5). Chia trạng thái qua nhiều GPU (ZeRO, FSDP) là chủ đề của mục 23.1, bài 2.

**Checkpoint** để chạy tiếp chính xác cần bản chính FP32 và hai moment: 12 byte mỗi tham số; trọng số BF16 là bản làm tròn của bản chính nên không cần lưu. Cộng thêm bước hiện tại, trạng thái của lịch learning rate và của bộ sinh số ngẫu nhiên, và vị trí dữ liệu (với thứ tự mẫu của bài 1, chỉ cần số bước). Llama 3 8B: 89,7 GiB; 405B: 4,43 TiB mỗi lần lưu.

:::question checkpoint-contents

## Chu kỳ checkpoint

Gọi $\delta$ là thời gian ghi một checkpoint, $M$ là thời gian trung bình giữa hai sự cố (MTBF) của **toàn cụm**, $R$ là thời gian khởi động lại, $\tau$ là thời gian tính giữa hai checkpoint. Mỗi đoạn $\tau$ tốn thêm $\delta$ để lưu: tỉ lệ lãng phí $\delta/\tau$. Một sự cố rơi đều ngẫu nhiên trong đoạn đang tính, nên mất trung bình $\tau/2$ công việc, với tần suất $1/M$: lãng phí $\tau/(2M)$. Cực tiểu hóa tổng

$$
\frac{\delta}{\tau} + \frac{\tau}{2M} \;\Rightarrow\; -\frac{\delta}{\tau^2} + \frac{1}{2M} = 0 \;\Rightarrow\; \tau^* = \sqrt{2\,\delta\,M}.
$$

Đó là xấp xỉ bậc một của Young (1974); mục 5.3, bài 3 đã dùng nó với ký hiệu $C$ cho $\delta$. Daly (2006) thêm các số hạng bậc cao khi $\tau$ không nhỏ so với $M$. Ở tối ưu hai số hạng lãng phí bằng nhau, mỗi cái $\sqrt{\delta/(2M)}$.

MTBF lấy từ Llama 3: trong 54 ngày có 419 sự cố ngoài kế hoạch (khoảng 78 % do phần cứng) trên 16 384 GPU, tức $M = 54 \cdot 86\,400 / 419 = 11\,135$ s, khoảng 3,1 giờ. Với $\delta = 60$ s: $\tau^* = \sqrt{2 \cdot 60 \cdot 11\,135} = 1\,156$ s. Nếu ghi checkpoint mất 5 phút: 2 585 s.

:::question young-interval

## Mô phỏng và goodput

Công thức bậc một bỏ qua sự cố trong lúc lưu hay lúc khởi động lại. Mô phỏng chính xác thì tính cả hai. Đồng hồ chạy qua từng đoạn; một sự cố ở thời điểm $f$ làm mất phần chưa lưu của đoạn và mở đầu $R$ giây khởi động lại; sự cố trong lúc khởi động lại thì khởi động lại từ đầu. **Goodput** là công việc có ích chia cho thời gian thật.

Mô phỏng 10 ngày công việc, $\delta = 60$ s, $R = 600$ s, sự cố Poisson với $M = 11\,135$ s, 200 seed mỗi $\tau$; cột cuối là $1 - \delta/\tau - \tau/(2M) - R/M$:

| $\tau$ (s) | goodput trung bình | khoảng trên 200 seed | công thức bậc một |
|---|---|---|---|
| 289 | 0,772 | 0,759–0,786 | 0,726 |
| 578 | 0,834 | 0,815–0,852 | 0,816 |
| 1 156 (Young) | 0,852 | 0,825–0,877 | 0,842 |
| 2 312 | 0,828 | 0,794–0,861 | 0,816 |
| 4 624 | 0,754 | 0,693–0,810 | 0,726 |

Trên lưới mịn, tối ưu mô phỏng ở 1 100 s (goodput 0,852): Young gần như đúng, và đường cong phẳng quanh tối ưu, nên sai số trong ước lượng $M$ ít quan trọng. Thứ quan trọng là $R/M$: 600 s khởi động lại mỗi 3 giờ đã lấy đi 5,4 %, và nó không phụ thuộc $\tau$. Vì thế các cụm lớn đầu tư vào checkpoint bất đồng bộ (giảm $\delta$) và khởi động lại nhanh (giảm $R$), không chỉ chỉnh $\tau$.

:::question reliability-terms

## Những lỗi thường gặp

- **Gọi HFU là MFU.** Có activation checkpointing thì HFU cao hơn MFU, tới $4/3$ lần khi tính lại toàn bộ forward (PaLM: 57,8 % so với 46,2 %), mà mô hình không học nhanh hơn.
- **Checkpoint thiếu trạng thái.** Chỉ lưu trọng số BF16 thì không chạy tiếp được: moment của Adam, bản chính FP32 và vị trí dữ liệu đều phải có.
- **MTBF của một GPU thay cho cả cụm.** Nhiều GPU hơn thì sự cố dày hơn theo tỉ lệ thuận; chu kỳ phải ngắn lại theo căn bậc hai.

## Bài tập

`budget.py` có sẵn `ModelConfig` (có kiểm tra) và các dataclass `MemoryBreakdown`, `RunResult`. Cần viết:

- `param_count`, `attention_flops_per_token` và `training_flops` (có hoặc không recompute).
- `gpu_hours` và `model_flops_utilization`.
- `training_memory` và `checkpoint_bytes`.
- `young_interval` và `simulate_run`, mô phỏng chính xác một lần chạy với các thời điểm sự cố cho trước.

Test kiểm tra số tham số của Llama 3 8B, Llama 3.2 1B (embedding dùng chung) và Llama 3 405B, số đếm từng ma trận, số hạng attention so với tổng từng vị trí, hệ số $4/3$, GPU-giờ của GPT-3 và MFU của PaLM, bộ nhớ và checkpoint, rằng chu kỳ Young cực tiểu hóa lãng phí bậc một và gần tối ưu của mô phỏng, các ví dụ mô phỏng tính tay (sự cố khi tính, khi lưu, khi khởi động lại, đúng ở ranh giới), một bộ mô phỏng tham chiếu độc lập trên 200 lần chạy ngẫu nhiên, các trường hợp `ValueError`, và rằng danh sách sự cố không bị sửa.

:::exercise compute-budget

## Tóm tắt

- $C \approx 6ND$: 2 phần cho forward, 4 phần cho backward. Ước lượng này thiếu số hạng attention, thứ tăng theo $n/d$; với MoE, $N$ là tham số hoạt động.
- GPU-giờ tính từ đỉnh FLOP/s của ma trận **dày đặc** và MFU. MFU không tính phần chạy lại của activation checkpointing, và cần kèm quy ước đếm attention.
- AdamW với mixed precision giữ 16 byte mỗi tham số, chưa kể activation; checkpoint để chạy tiếp cần 12 byte, cộng vài trạng thái nhỏ.
- Chu kỳ checkpoint $\tau^* = \sqrt{2\delta M}$, với $M$ là MTBF của toàn cụm. Chỉnh $\tau$ không giảm được phần mất do khởi động lại.
- Vì sao MFU xa 100 %: mục 14, bài 2; chia trạng thái cho nhiều GPU: mục 23.1, bài 2.
