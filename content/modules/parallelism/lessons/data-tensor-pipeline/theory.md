# Chia dữ liệu, chia từng lớp, chia dãy lớp

Fine-tune toàn bộ Llama 3 8B cần 119,66 GiB trạng thái trước khi tính activation (mục 9.2, bài 1). Chạy inference Llama 3 70B cần 141 GB chỉ cho trọng số BF16. Một H100 có 81 559 MiB, khoảng 85,5 GB. Cả hai việc không vừa một GPU, và ngay cả khi vừa thì một GPU cũng quá chậm.

Có ba thứ để chia: **dữ liệu** (mỗi GPU một phần batch), **từng lớp** (mỗi GPU một phần ma trận) và **dãy các lớp** (mỗi GPU một đoạn mô hình). Với mỗi cách, bài này hỏi cùng ba câu: mỗi GPU phải giữ gì, phải gửi bao nhiêu byte theo mẫu nào, và lúc nào thì có GPU ngồi chờ. Bài 1 đã cho công cụ: một all-reduce trên vector $m$ byte bắt mỗi GPU gửi $2(p-1)m/p$ byte, reduce-scatter hay all-gather gửi một nửa số đó.

$N$ trong bài là số tham số, $p$ là số rank (mục 8.2, bài 2 viết là $t$), $\Psi = 2N$ là số byte của mô hình ở BF16. $M$ ở phần pipeline là số micro-batch, không phải MTBF như ở mục 9.1.

## Data parallel

Trong **data parallelism**, mỗi rank giữ cả mô hình, tính forward và backward trên phần batch của mình, rồi all-reduce gradient. Vì mọi rank nhận cùng từng bit (bài 1), mọi bản trọng số cập nhật giống nhau và không cần gửi trọng số.

Điều dễ sai là mẫu số. Loss của một bước là trung bình trên **mọi token**, $\frac{1}{N_\text{tok}} \sum_r \sum_{i \in r} \ell_i$, với $N_\text{tok}$ là tổng số token của mọi rank. Gọi $g_r$ là gradient của **tổng** loss trên rank $r$ và $n_r$ là số token của nó, thì gradient đúng là

$$
g = \frac{\sum_r g_r}{\sum_r n_r}.
$$

Ví dụ: rank 0 có 10 token với gradient trung bình 4, rank 1 có 990 token với gradient trung bình 2. Gradient đúng là $(40 + 1\,980)/1\,000 = 2{,}02$. Lấy trung bình của hai trung bình thì được 3: mười token của rank 0 được tính nặng bằng 990 token kia.

`DistributedDataParallel` (DDP) làm đúng phép sau: nó cộng gradient rồi **chia cho $p$**. Nếu mỗi rank backward loss trung bình của riêng nó, kết quả là 3. Muốn có 2,02, all-reduce $n_r$ trước, rồi backward $\text{tổng loss của rank} \cdot p / N_\text{tok}$: phép chia cho $p$ của DDP triệt tiêu thừa số $p$. FSDP mặc định cũng chia cho $p$. Trong SFT, nơi mask bỏ phần lớn token của một số mẫu, hai số này khác nhau rõ rệt.

Ba chi tiết khác của DDP hay gặp: gradient được gửi theo bucket 25 MiB ngay khi đủ, chồng lên phần backward còn lại; `no_sync()` tắt việc gửi ở các micro-batch đầu khi tích lũy gradient (mục 5.3, bài 2); và mọi khóa của `state_dict` có thêm tiền tố `module.`, nên nạp checkpoint đó vào mô hình thường với `strict=False` không báo lỗi mà cũng **không nạp gì**. Lưu `model.module.state_dict()`.

:::question ddp-token-mean

## ZeRO: chia trạng thái

Data parallel nhân bản cả 16 byte mỗi tham số (mục 9.1, bài 2): trọng số BF16 (2), gradient BF16 (2), bản chính FP32 (4), hai moment của Adam FP32 (8). Nhưng forward và backward chỉ cần trọng số. Moment chỉ cần lúc cập nhật, và cập nhật của AdamW áp dụng cho từng phần tử, nên rank nào cập nhật phần tử nào cũng được. **ZeRO** (Rajbhandari và cộng sự, 2020) giao cho rank $r$ khúc $r$ của mọi tham số, và chia dần từng loại trạng thái:

| Mức | Nhân bản | Chia | Byte mỗi tham số | $p = 8$ | $p = 64$ |
|---|---|---|---|---|---|
| 0 (data parallel) | tất cả | – | $16$ | 119,66 GiB | 119,66 GiB |
| 1 | trọng số, gradient | bản chính, moment | $4 + 12/p$ | 41,13 GiB | 31,32 GiB |
| 2 | trọng số | thêm gradient | $2 + 14/p$ | 28,05 GiB | 16,59 GiB |
| 3 | – | tất cả | $16/p$ | 14,96 GiB | 1,87 GiB |

*(Llama 3 8B, mỗi rank, chưa tính activation. ZeRO không chia activation: mỗi rank vẫn giữ activation của phần batch của nó.)*

Autocast của PyTorch giữ trọng số và gradient ở FP32 (mục 5.3, bài 3), nên 16 byte chia thành $4 + 4 + 8$. Tổng không đổi nhưng phần nhân bản lớn hơn: mức 1 thành $8 + 8/p$, mức 2 thành $4 + 12/p$, tức 9 và 5,5 byte ở $p = 8$ thay vì 5,5 và 3,75. Gradient hay trọng số gửi ở FP32 cũng tốn gấp đôi byte.

Một bước của ZeRO-2 đi theo thứ tự sau, và bài tập cài đúng thứ tự này:

1. **Reduce-scatter** gradient: rank $r$ nhận khúc $r$ của tổng. Bài tập làm một lần sau backward; thư viện thật gửi từng bucket ngay trong backward rồi bỏ bản đầy đủ, nếu không thì mỗi rank vẫn có lúc giữ cả gradient và $14/p$ không đạt được.
2. **Cắt gradient theo norm.** Norm là của cả vector gradient, mà mỗi rank chỉ có một khúc. Mỗi rank tính tổng bình phương khúc của mình, all-reduce **một số**, rồi lấy căn. Mỗi rank cắt theo norm của riêng khúc mình là sai: các khúc bị co theo các hệ số khác nhau, và hướng của gradient đổi.
3. Rank $r$ cập nhật khúc $r$ bằng moment của nó.
4. **All-gather** các khúc trọng số mới.

Chia trạng thái có làm tốn băng thông hơn không? Data parallel all-reduce gradient, mỗi rank gửi $2\frac{p-1}{p}\Psi$. ZeRO-2 gửi một reduce-scatter và một all-gather, mỗi phép $\frac{p-1}{p}\Psi$: **cùng một tổng**, vì all-reduce vốn là hai phép đó nối tiếp. ZeRO chỉ chèn phép cập nhật vào giữa. ZeRO-3 không giữ trọng số đầy đủ, nên cần all-gather trọng số trước forward, một lần nữa trước backward, và reduce-scatter gradient: $3\frac{p-1}{p}\Psi$, gấp rưỡi. Với Llama 3 8B và $p = 8$, mỗi rank gửi 28,1 GB hay 42,2 GB mỗi bước; qua InfiniBand 50 GB/s là 0,56 s và 0,84 s nếu không chồng lên phép tính (mô hình, bỏ $\alpha$).

Phép tính ở mỗi rank vẫn khớp với một GPU: trong thử nghiệm của bài tập, bốn bước ZeRO có cắt norm cho cùng tham số với `clip_grad_norm_` rồi `torch.optim.AdamW` trên một rank, sai số dưới $10^{-11}$ ở FP64, kể cả khi số tham số không chia hết cho $p$.

:::question zero-stage-bytes

:::question clip-sharded

## FSDP: đỉnh bộ nhớ của ZeRO-3

Con số $16/p$ là bộ nhớ **giữa** các bước. Trong lúc tính, một ma trận phải có mặt đầy đủ. **FSDP** của PyTorch là ZeRO-3 theo từng **đơn vị**, thường là một khối decoder: ngay trước khi một khối chạy, all-gather trọng số của khối đó; xong thì bỏ. Vì vậy

$$
\text{đỉnh} \approx \text{phần đã chia} + \text{đơn vị lớn nhất, dạng đầy đủ} + \text{activation}.
$$

Một khối của Llama 3 8B ở BF16 nặng 0,41 GiB, còn embedding nặng 0,98 GiB. Với $p = 64$, phần đã chia chỉ 1,87 GiB, nên cách chọn đơn vị đã đáng kể. Trong backward, đơn vị đó còn có gradient đầy đủ trước khi reduce-scatter. Nếu coi cả mô hình là một đơn vị, đỉnh trọng số trở về 14,96 GiB và ZeRO-3 mất gần hết ý nghĩa.

Tham số `reshard_after_forward` quyết định có bỏ trọng số sau forward hay không. Giữ lại thì bớt được lần all-gather trước backward, từ $3\frac{p-1}{p}\Psi$ xuống $2\frac{p-1}{p}\Psi$, đổi lấy bộ nhớ của trọng số đầy đủ. Llama 3 (Grattafiori và cộng sự, 2024) chọn cách giữ lại.

## Tensor parallel: chia một lớp

Chia dữ liệu không giúp một request đơn lẻ chạy nhanh hơn, và batch phải đủ lớn để chia. **Tensor parallelism** (Shoeybi và cộng sự, 2019) chia chính phép nhân ma trận. Mục 8.2, bài 2 đã nêu cách chia MLP; giờ ta suy ra cả backward.

Theo quy ước vector hàng, SwiGLU là $y = \big(\operatorname{SiLU}(xG) \odot xU\big) D$, với $G, U$ cỡ $d \times d_\text{ff}$ và $D$ cỡ $d_\text{ff} \times d$ (viết gọn cho $W_\text{gate}, W_\text{up}, W_\text{down}$ của mục 8.2, bài 2). Cắt $G$ và $U$ theo **cột**, $D$ theo **hàng**, tại cùng các vị trí: rank $r$ giữ $d_\text{ff}/p$ unit. Hàm kích hoạt và phép nhân $\odot$ áp từng unit, nên rank $r$ tính trọn $h_r = \operatorname{SiLU}(xG_r) \odot xU_r$ mà không cần ai. Phép nhân cuối tách thành tổng:

$$
y = hD = \sum_{r=0}^{p-1} h_r D_r .
$$

Vậy forward cần đúng **một all-reduce**, trên tensor cỡ của $y$, không phải cỡ $d_\text{ff}$. $G$ và $U$ phải cắt riêng: nếu chúng nằm chung một ma trận $d \times 2d_\text{ff}$ và ta cắt đôi ma trận đó, một rank nhận toàn bộ gate, rank kia nhận toàn bộ up, và $\odot$ không tính được tại chỗ.

Backward: gọi $\ell$ là loss và $\bar y = \partial \ell / \partial y$ (bản trên một GPU ở mục 5.2, bài 1). Sau all-reduce, mọi rank có cùng $y$ nên tính ra cùng $\bar y$, và $\bar h_r = \partial \ell/\partial h_r = \bar y D_r^\top$ tính được tại chỗ, **không cần giao tiếp**. Ở đầu kia, cùng một $x$ được dùng ở $p$ nơi, nên theo quy tắc chuỗi gradient là tổng trên các nơi dùng:

$$
\bar x = \sum_{r=0}^{p-1} \bar x_r .
$$

Đó là một all-reduce nữa. Hai điểm này là một cặp đối ngẫu:

| Nơi | Forward | Backward |
|---|---|---|
| Vào phần đã chia ($x$ được chép) | không làm gì | all-reduce |
| Ra khỏi phần đã chia (tổng riêng) | all-reduce | không làm gì |

Dòng đầu là quy tắc của bài 1: forward chép thì backward cộng, vì mỗi rank chỉ tính được **phần** gradient đi qua các unit của nó. Dòng hai là trường hợp "một loss, $p$ bản" cũng ở bài 1: mọi rank tính cùng một $\ell$ từ cùng $y$, nên $\bar y$ trên mỗi rank đã đầy đủ.

Kiểm tra bằng tay với $p = 2$, mỗi rank một unit, bỏ hàm kích hoạt và gate cho gọn: $x = [1, 2]$, $h = xU$ với hai cột của $U$ là $(1, 1)$ và $(2, 1)$, hai hàng của $D$ là $[1, 0]$ và $[2, 1]$.

- Forward: rank 0 có $h_0 = 3$ và tổng riêng $[3, 0]$; rank 1 có $h_1 = 4$ và $[8, 4]$. All-reduce cho $y = [11, 4]$.
- Backward với $\bar y = [1, 1]$: rank 0 tính $\bar h_0 = 1$ và $\bar x_0 = 1 \cdot (1, 1) = [1, 1]$; rank 1 tính $\bar h_1 = 3$ và $\bar x_1 = 3 \cdot (2, 1) = [6, 3]$. Tổng là $[7, 4]$.

Một GPU cho cùng kết quả: $y_0 + y_1 = h_0 + 3h_1 = 7x_0 + 4x_1$. Nếu bỏ all-reduce của backward, rank 0 gửi xuống lớp dưới gradient $[1, 1]$, rank 1 gửi $[6, 3]$: không có lỗi nào được báo, output của bước này vẫn đúng, và các phần nhân bản như RMSNorm bắt đầu khác nhau giữa các rank.

Lỗi ngược lại là all-reduce cả $\bar y$: ở ví dụ trên mỗi rank nhận $[2, 2]$, gradient của $2\ell$ chứ không phải của $\ell$. Lỗi này xảy ra khi dùng một all-reduce mà autograd cho backward cũng là all-reduce, và nó nhân lên thêm $p$ lần ở mỗi all-reduce mà gradient đi qua.

**Attention** chia theo head. $W_Q, W_K, W_V$ cắt theo cột thành từng nhóm head, $W_O$ cắt theo hàng, và mỗi head tính trọn softmax của nó; KV cache cũng chia theo head. Với GQA, $p$ phải chia hết số head KV. Llama 3 có 8 head KV; khi $p > 8$, nhiều rank phải giữ **bản chép** của cùng một head KV. Khi huấn luyện, gradient của các bản chép này phải được cộng lại. RMSNorm được nhân bản, không chia.

Một khối decoder nhỏ ($d = 256$, 16 head, 8 head KV, $d_\text{ff} = 512$, 32 token) cắt theo cách trên và chạy trên các rank giả lập, FP32, so với một rank:

| $p$ | Sai số tương đối của output | của gradient | Byte gửi mỗi rank, mỗi chiều | Phần tham số |
|---|---|---|---|---|
| 2 | $6 \times 10^{-7}$ | $6 \times 10^{-7}$ | $2{,}00\,m$ | 50,0 % |
| 4 | $5 \times 10^{-7}$ | $6 \times 10^{-7}$ | $3{,}00\,m$ | 25,1 % |
| 8 | $5 \times 10^{-7}$ | $6 \times 10^{-7}$ | $3{,}50\,m$ | 12,6 % |
| 16 | $5 \times 10^{-7}$ | $8 \times 10^{-7}$ | $3{,}75\,m$ | 7,0 % |

$m$ là số byte của một activation, và $2 \times 2(p-1)/p$ khớp: hai all-reduce mỗi khối mỗi chiều, một cho attention, một cho MLP. Sai số cỡ $10^{-7}$ là độ mịn của FP32; ở FP64 nó xuống $10^{-15}$. Dòng $p = 16$ có hai rank cùng giữ mỗi head KV. Quên cộng gradient của hai bản chép thì gradient của $W_K, W_V$ sai 89 %, dù output vẫn đúng.

:::question tp-conjugates

## Tensor parallel khi phục vụ

Khi decode, mỗi all-reduce mang $m = 2Bd$ byte (BF16, $B$ chuỗi, mỗi chuỗi một token). Mô hình của một bước ở mục 17.1, bài 1 gồm ba phần: chi phí cố định $t_0$; phần lớp tuyến tính, là thời gian lớn hơn giữa tính $2NB$ FLOP và đọc $S$ byte trọng số; và phần đọc cache, $\kappa$ byte mỗi token với $n_i$ token của chuỗi $i$. $F$ và $W$ là FLOP/s và băng thông bộ nhớ của GPU, $\eta_F$ và $\eta_W$ là tỉ lệ đạt được. Chia hai phần sau cho $p$, rồi cộng $2L$ all-reduce cho $L$ lớp:

$$
t_\text{step} = t_0 + \frac{1}{p}\left[\max\!\left(\frac{2NB}{\eta_F F}, \frac{S}{\eta_W W}\right) + \frac{\kappa \sum_i n_i}{\eta_W W}\right] + 2L\,T_\text{all-reduce}(2Bd).
$$

Bảng dưới là **mô hình** cho Llama 3 70B ($L = 80$, $d = 8\,192$, $S = 139{,}0$ GB vì bảng embedding đầu vào chỉ được tra vài hàng, $\kappa = 320$ KiB), mỗi chuỗi 2 000 token trong cache, trên H100 với $t_0 = 2$ ms, $\eta_F = 0{,}7$, $\eta_W = 0{,}8$ (giả định, không đo trên H100).

All-reduce chạy bằng **vòng**, $2(p-1)$ lượt với $\alpha = 2$ µs: đây là thuật toán NCCL có, và cây của nó cũng đi qua từng ấy chặng trong một máy (bài 1). Với $p = 16$ thì là hai máy, dùng bản phân cấp, và mỗi head KV nằm trên hai rank nên phần đọc cache chỉ chia được cho 8. Dòng $p = 1$ không vừa bộ nhớ, chỉ để làm mốc.

| $p$ | $B = 1$: phần chia được | all-reduce | bước | nhanh hơn | $B = 32$: bước | nhanh hơn |
|---|---|---|---|---|---|---|
| 1 | 52,1 ms | 0 | 54,1 ms | 1,0× | 61,7 ms | 1,0× |
| 2 | 26,1 ms | 0,65 ms | 28,7 ms | 1,9× | 32,7 ms | 1,9× |
| 4 | 13,0 ms | 1,93 ms | 17,0 ms | 3,2× | 19,1 ms | 3,2× |
| 8 | 6,5 ms | 4,49 ms | 13,0 ms | 4,2× | 14,3 ms | 4,3× |
| 16 | 3,3 ms | 7,70 ms | 13,0 ms | 4,2× | 14,4 ms | 4,3× |

Tám GPU cho 4,2 lần, không phải 8. Hai khoản không chia được: $t_0$ mất 2 ms, và 160 all-reduce mất 4,5 ms. Mỗi all-reduce ở $B = 1$ chỉ mang 16 KiB, tốn 28,1 µs mà 28 µs trong đó là độ trễ. Vì vậy kết quả phụ thuộc $\alpha$ và số lượt, gần như không phụ thuộc băng thông của link:

| Giả định khác về all-reduce, $p = 8$, $B = 1$ | Một all-reduce | Nhanh hơn |
|---|---|---|
| Vòng, độ trễ và băng thông theo ước lượng của NCCL 2.32.3 | 15,2 µs | 4,9× |
| Nếu có nhân đôi đệ quy, $\alpha = 2$ µs | 6,1 µs | 5,7× |
| Vòng, $\alpha = 10$ µs | 140 µs | 1,7× |

Ra khỏi máy thì không còn lợi: mười sáu GPU ngang tám. Thay $\eta_F$ bằng 0,5 hay 0,9 và $\eta_W$ bằng 0,6 hay 0,9, với $B$ từ 1 tới 256, tám GPU cho từ 3,9 tới 5,5 lần, và mười sáu GPU nhanh hơn tám nhiều nhất 8 %.

Prefill thì ngược lại. 2 000 token cho tin 32,8 MB, trên điểm hòa vốn, nên thời gian all-reduce do băng thông quyết định: 24,9 ms cộng thêm vào 50 ms tính toán ở $p = 8$ (cùng mô hình). Vì vậy "tensor parallel tốn bao nhiêu" không có một câu trả lời: decode trả độ trễ, prefill trả băng thông.

:::question decode-tp-speedup

## Pipeline parallel: chia dãy lớp

**Pipeline parallelism** giao mỗi rank một đoạn lớp liên tiếp, một **stage**. Rank $s$ chỉ gửi activation cho rank $s+1$: mỗi ranh giới $2d$ byte cho mỗi token (BF16), một lần, thay vì hai all-reduce mỗi lớp. Đó là cách chia chịu được mạng chậm nhất.

Cái giá là thời gian chờ. Nếu cả batch đi qua cùng một lần thì mỗi lúc chỉ một stage làm việc. Vì vậy batch được chia thành $M$ **micro-batch** nối đuôi nhau. Gọi $C_{s,j}$ là lúc stage $s$ làm xong micro-batch $j$. Stage phải rảnh và micro-batch phải tới nơi:

$$
C_{s,j} = \max(C_{s-1,j},\ C_{s,j-1}) + t_s .
$$

Khi mọi stage tốn cùng $t$, $C_{s,j} = (s + j + 1)t$ với chỉ số từ 0, nên tất cả xong ở $(M + p - 1)t$. Mỗi stage chỉ làm việc $Mt$; phần còn lại là **bubble**, bằng $(p-1)/M$ thời gian làm việc. Với $p = 8$:

| $M$ | Thời gian (đơn vị $t$) | Bubble / làm việc | Hiệu suất |
|---|---|---|---|
| 1 | 8 | 7,00 | 12,5 % |
| 4 | 11 | 1,75 | 36,4 % |
| 16 | 23 | 0,44 | 69,6 % |
| 64 | 71 | 0,11 | 90,1 % |

Khi các stage không đều, sau khi đường ống đầy, cứ $\max_s t_s$ mới có một micro-batch ra: thời gian là $\sum_s t_s + (M-1)\max_s t_s$. Chia 80 lớp thành 8 đoạn 10 lớp, và giả sử `lm_head` cùng loss làm stage cuối tốn như 12 lớp: 64 micro-batch mất $82 + 63 \cdot 12 = 838$ đơn vị lớp, so với 728 nếu cùng tổng công việc chia đều. Một stage chậm hơn 20 % làm cả hệ thống chậm 15 %. Chọn chỗ cắt để stage lớn nhất nhỏ nhất chính là bài toán chia dãy thành đoạn ở mục 1.2, bài 4.

Trong huấn luyện, backward đi ngược đường ống, và mỗi micro-batch đang dở giữ activation của nó. Chạy hết forward rồi mới backward thì stage đầu giữ $M$ bộ activation. Lịch **1F1B** (một forward, một backward xen kẽ; Narayanan và cộng sự, 2021) giới hạn số đó ở $p$. Nó giảm **bộ nhớ**, không giảm bubble.

Khi phục vụ, mỗi token phải đi qua cả $p$ stage lần lượt, nên pipeline **không** làm một chuỗi decode nhanh hơn; nó chỉ cho $p$ batch chạy cùng lúc trên $p$ stage. Muốn giảm độ trễ thì dùng tensor parallel; muốn mô hình vừa bộ nhớ và giữ thông lượng thì pipeline đủ.

:::question pipeline-bubble

## Ghép các cách chia

Ba cách chia độc lập nhau, nên ghép được: $p = p_\text{TP} \cdot p_\text{PP} \cdot p_\text{DP}$. Thứ tự đặt lên phần cứng đi theo số byte mỗi giây mà mỗi cách cần:

- **Tensor parallel** có tin ở mọi lớp và chờ từng tin: đặt trong một máy, trên NVLink.
- **Pipeline** gửi một activation mỗi ranh giới: đặt giữa các máy.
- **Data parallel** gửi một lần mỗi bước, tin rất lớn, chồng được lên backward: đặt ở tầng ngoài cùng, dùng all-reduce phân cấp của bài 1.

Llama 3 405B được huấn luyện trên 16 nghìn GPU với ba cách chia này cộng một cách thứ tư, chia theo độ dài context: mỗi GPU giữ một khúc token của cùng một chuỗi, và attention phải gom key, value từ các GPU kia. Cách này dành cho chuỗi rất dài; khóa học không cài đặt nó. Tài liệu vLLM 0.35.0 khuyên tương tự khi phục vụ: số rank tensor bằng số GPU mỗi máy, số stage bằng số máy. Không có thứ tự nào đúng cho mọi mô hình: DeepSeek-V3 được **huấn luyện** không có tensor parallel, chỉ với pipeline 16 stage, chuyên gia chia cho 64 GPU (bài 3) và ZeRO-1. Khi **phục vụ**, báo cáo của chính họ lại chia attention theo tensor trên 4 GPU.

Khi chọn, hãy bắt đầu từ chỗ đang vướng. Nếu trạng thái không vừa mà activation vừa thì dùng ZeRO. Nếu activation không vừa, hoặc một request chạy quá chậm, thì dùng tensor parallel, cho tới khi độ trễ của các all-reduce lấy hết thời gian tiết kiệm được. Nếu mô hình vẫn không vừa một máy thì thêm pipeline.

:::question split-claims

## Bài tập

Phần cần viết trong `parallel.py`, dùng mạng giả lập và các phép gộp chung của bài 1 (cho sẵn):

- `token_mean_gradient`: gradient của loss trung bình trên mọi token.
- `shard_swiglu`, `tp_swiglu_forward`, `tp_swiglu_backward`: MLP chia theo tensor, cả hai chiều.
- `zero_adamw_step`: một bước ZeRO-2 có cắt norm.
- `state_bytes_per_rank`, `pipeline_makespan`: hai mô hình của bài.

Test kiểm tra rank không có token nào, output và gradient khớp autograd của PyTorch trên một rank, đúng một all-reduce mỗi chiều, bốn bước ZeRO khớp `torch.optim.AdamW` với `clip_grad_norm_` kể cả khi số tham số không chia hết cho $p$, mỗi rank chỉ giữ một khúc moment, số byte gửi đi, kết quả khi mạng làm mất mọi tin, bảng byte theo mức, stage không đều, và các trường hợp `ValueError`.

:::exercise tensor-parallel-and-zero

## Tóm tắt

- Data parallel gửi gradient; gradient đúng chia cho tổng số token, còn DDP chia cho $p$. Các mức ZeRO tốn $16$, $4 + 12/p$, $2 + 14/p$, $16/p$ byte mỗi tham số và gửi $2\Psi$, $2\Psi$, $2\Psi$, $3\Psi$ (nhân $(p-1)/p$).
- Tensor parallel: hai all-reduce mỗi khối mỗi chiều; nơi forward chép thì backward cộng; nơi forward cộng thành một $y$ chung thì backward không cần giao tiếp.
- Decode mang tin $2Bd$ byte nên trả độ trễ; $t_0$ và $2L$ all-reduce không chia được cho $p$, và vòng còn thêm lượt khi $p$ tăng.
- Pipeline: $(M + p - 1)t$, bubble $(p-1)/M$, stage chậm nhất quyết định nhịp; không giảm độ trễ của một token.
- 16 byte mỗi tham số ở mục 9.1, bài 2; mô hình của một bước ở mục 17.1, bài 1; chuyên gia được chia ở bài 3.
