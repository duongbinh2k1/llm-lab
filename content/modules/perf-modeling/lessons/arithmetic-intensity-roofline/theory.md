# Cường độ tính toán và mô hình roofline

Mục 13.2, bài 3 kết thúc bằng một tỉ số: $R = F/W$, số phép tính GPU làm được trong thời gian đọc một byte. Bài 1 của mục này cho thấy hai bản nhân ma trận cùng số FLOP mà tốc độ chênh hơn bốn lần, vì một bản phải chờ bộ nhớ. Bài này ghép hai điều đó thành một công cụ dùng được cho **mọi** phép toán: **roofline**, một công thức cho biết phép này nhanh nhất là bao nhiêu, thứ gì chặn nó, và bản cài đặt hiện tại còn cách mức đó bao xa.

Đây là câu hỏi đứng trước mọi việc tối ưu. Nếu một kernel đã chạy ở 95 % mức cao nhất có thể, viết lại nó là phí công; phải đổi **phép toán**. Nếu nó mới đạt 20 %, vấn đề nằm ở cài đặt. Không có cận thì không phân biệt được hai trường hợp, và một con số như "38 TFLOP/s" không nói lên điều gì.

Các số đo trong bài lấy trên RTX 5060 Ti (torch 2.16.0+cu132, driver 616.92, WSL2). Mỗi phép được chạy nóng 0,5 giây rồi đo 40 lần có đồng bộ hai đầu; số trong bảng là trung vị của ba lần chạy chương trình, và ba lần đó khác nhau không quá 3 % (riêng phép nhân $256 \times 256$ là 14 %).

## Hai cận của một phép toán

Một phép toán làm một số FLOP và chuyển một số byte giữa bộ nhớ GPU và chip. GPU không tính nhanh hơn $F$ FLOP/s, và không chuyển nhanh hơn $W$ byte/s. ($W$ ở mục 8.3–8.6 là cửa sổ attention; ở đây nó là băng thông.) Hai việc có thể chạy **chồng lên nhau** trong cùng một kernel, nên ta không được cộng chúng, chỉ được nói rằng thời gian không ngắn hơn việc dài hơn:

$$t \;\ge\; \max\!\left(\frac{\text{FLOP}}{F},\ \frac{\text{byte}}{W}\right).$$

Chia FLOP cho hai vế, và gọi $I = \text{FLOP}/\text{byte}$ là **cường độ tính toán** (arithmetic intensity; mục 1.1, bài 2), ta được dạng tốc độ:

$$\text{FLOP/s} \;\le\; \min(F,\ I \cdot W).$$

Vẽ tốc độ theo $I$ trên hai trục logarit, vế phải là một đường dốc rồi nằm ngang: hình một mái nhà. **Điểm gãy** (knee) là nơi hai vế bằng nhau, $I = F/W = R$. Bên trái điểm gãy, phép toán **bị giới hạn bởi băng thông** (memory-bound): tốc độ tỉ lệ với $I$, và tensor core nhanh hơn không giúp gì. Bên phải, nó **bị giới hạn bởi tính toán** (compute-bound).

Ví dụ với RTX 5060 Ti ở BF16, $F = 47{,}4$ TFLOP/s, $W = 448$ GB/s, $R = 106$. Một phép có $I = 16$ đạt nhiều nhất $16 \cdot 0{,}448 = 7{,}2$ TFLOP/s, tức 15 % đỉnh. Dù viết khéo tới đâu, 85 % tensor core vẫn ngồi chờ.

:::question attainable-rate

Hai điều cần giữ chặt khi dùng công thức. Thứ nhất, $F$ là của **đúng kiểu dữ liệu đó**: cùng card, FP32 chỉ có 23,7 TFLOP/s nên $R$ còn 53.

Thứ hai, byte là byte **thật sự đi qua tầng bộ nhớ đang xét**. Williams, Waterman và Patterson, tác giả của roofline, gọi tỉ số của họ là "operational intensity" chính vì lý do này: họ đếm lưu lượng giữa cache và DRAM, sau khi cache đã lọc. Bài 1 là ví dụ: thuật toán đóng gói và i-p-j có cùng FLOP và cùng kích thước ma trận, nhưng i-p-j kéo $B$ từ L3 nhiều lần nên cường độ của nó ở tầng đó chỉ là 0,5 FLOP/byte, còn bản đóng gói khoảng 64. Cường độ là tính chất của phép toán **cùng với cách cài đặt**, không chỉ của công thức toán.

:::question machine-balance

## Cường độ của các phép trong LLM

Đếm tối thiểu: mỗi đầu vào đọc một lần, đầu ra ghi một lần.

**Nhân ma trận** $(m, k) \times (k, n)$, mỗi phần tử $b$ byte:

$$I = \frac{2mkn}{b\,(mk + kn + mn)}.$$

Hai trường hợp đáng nhớ. Ma trận vuông ở BF16: $2n^3/(2 \cdot 3n^2) = n/3$, tức 1 365 với $n = 4\,096$, sâu trong vùng tính toán. Nhân $B$ hàng với trọng số lớn: khi $B$ nhỏ hơn nhiều so với $k$ và $n$, chỉ $kn$ đáng kể, nên $I \approx 2B/b$, đúng bằng $B$ ở BF16. Một lớp tuyến tính trong bước decode là trường hợp này, và $B$ là số chuỗi trong batch. Mục 13.2 đã nhìn thấy nó với 64 và 512 token.

**Cộng hai tensor**: một FLOP cho hai lần đọc và một lần ghi, 6 byte ở BF16: $I = 1/6$. **RMSNorm** (mục 8.2, bài 1): bình phương, cộng dồn, nhân với nghịch đảo căn và nhân với hệ số học được, khoảng 4 FLOP cho một lần đọc và một lần ghi: $I = 1$. **Chép**: 0 FLOP, $I = 0$; dạng tốc độ vô nghĩa ở đây, nhưng dạng thời gian thì vẫn đúng, và đó là lý do nên giữ thói quen tính bằng giây.

**Attention khi decode**: mỗi token trong cache được đọc K và V một lần. Với Llama 3 8B, mỗi token cached tốn 131 072 byte và $4 \cdot 32 \cdot 32 \cdot 128 = 524\,288$ FLOP: $I = 4$, bằng số query head dùng chung một KV head. Đây là "decode attention có cường độ rất thấp, GQA nâng nó lên" của mục 8.3–8.6, bài 3, giờ có số để so với $R$. **Tích chập depthwise** (mục 6.1, bài 2): 4,4 phép nhân-cộng cho mỗi phần tử, ở BF16 cũng là 4,4 FLOP/byte.

So các con số này với $R$: mọi phép từng phần tử, attention khi decode và depthwise đều thấp hơn $R$ của H100 ($F$ = 989,5 TFLOP/s, $W$ = 3,35 TB/s, $R = 295$) từ khoảng 70 tới 1 800 lần. Chỉ phép nhân ma trận với nhiều hàng mới dùng hết tensor core. "Ít FLOP" vì thế không đồng nghĩa với "nhanh": depthwise giảm FLOP rất nhiều nhưng rơi sang phía dốc của mái, nơi thời gian do byte quyết định.

:::question matvec-intensity

:::question classify-ops

## Đo mái của một card

Mái là lý thuyết cho tới khi có điểm đo nằm trên nó. Thí nghiệm: nhân $B$ hàng với một trọng số $16\,384 \times 16\,384$ ở BF16 (537 MB, lớn hơn L2 32 MiB 16 lần nên không thể nằm trong cache), và quét $B$.

| $B$ | $I$ (FLOP/byte) | Thời gian (ms) | TFLOP/s | Cận / đo |
|---|---|---|---|---|
| 1 | 1,0 | 1,30 | 0,41 | 0,93 |
| 4 | 4,0 | 1,31 | 1,6 | 0,91 |
| 16 | 16,0 | 1,32 | 6,5 | 0,91 |
| 64 | 63,5 | 1,34 | 25,7 | 0,90 |
| 96 | 94,9 | 1,50 | 34,4 | 0,81 |
| 128 | 126 | 1,55 | 44,3 | 0,93 |
| 192 | 188 | 2,27 | 45,5 | 0,96 |
| 256 | 248 | 3,03 | 45,3 | 0,96 |
| 1 024 | 910 | 11,71 | 47,0 | 0,99 |
| 2 048 | 1 638 | 23,13 | 47,5 | 1,00 |

Từ $B = 1$ tới 64, số phép tính tăng 64 lần còn thời gian tăng 3 %. Từ 128 trở đi, gấp đôi $B$ là gấp đôi thời gian. Điểm gãy nằm giữa 64 và 128, đúng nơi $R = 106$ dự đoán, dù $R$ được tính từ số SM, xung nhịp và số chân bộ nhớ mà không cần chạy phép nào. Dòng cuối vượt $F$ một chút: $F$ tính ở xung boost ghi trên giấy, còn card mát chạy cao hơn vài phần trăm. Vì vậy cận phía tính toán chỉ chặt tới khoảng 2 %.

:::question raise-the-rate

**Một điểm, tính trọn vẹn.** Lấy $B = 8$. FLOP: $2 \cdot 8 \cdot 16\,384^2 = 4{,}29$ GFLOP, ở 47,4 TFLOP/s mất 0,09 ms. Byte: trọng số 536,9 MB, cộng đầu vào và đầu ra mỗi bên 0,26 MB, tổng 537,4 MB, ở 448 GB/s mất 1,20 ms. Cận là số lớn hơn, 1,20 ms, và giới hạn là băng thông. Đo được 1,33 ms, nên kernel ở 90 % mái và 3,2 TFLOP/s, 7 % của $F$.

Từ ba con số đó đã trả lời được ba câu hỏi. Viết lại kernel được bao nhiêu? Nhiều nhất 10 %. Tensor core nhanh gấp đôi thì sao? Phần tính còn 0,045 ms, cận không đổi. Gom 64 hàng thay vì 8? Byte gần như giữ nguyên, thời gian đo là 1,34 ms, và mỗi hàng rẻ đi 8 lần. Chỉ một trong ba hướng đáng làm, và ta biết điều đó trước khi viết code.

Điểm kém nhất là $B = 96$, chỉ đạt 81 % mái. Thời gian của phép nhân tăng theo **bậc**: 96 hàng mất 1,50 ms, gần bằng 128 hàng (1,55 ms), rồi 192 hàng mới nhảy lên 2,27. Mục 17.1, bài 1 đo dày hơn trên cả một mô hình và thấy mỗi bậc rộng đúng 64 hàng; phép đo không cho biết vì sao là 64. Roofline coi thời gian là đường thẳng gãy khúc, nên nó kém chính xác nhất quanh điểm gãy, nơi một bậc còn lớn so với cả phép tính.

Các phép ít tính toán trên tensor 1 GiB cho phần dốc của mái:

| Phép | $I$ | Băng thông đạt được | So với $W$ |
|---|---|---|---|
| `x.sum()` | 0,5 | 418 GB/s | 0,93 |
| `torch.add(x, y)` | 0,17 | 395 GB/s | 0,88 |
| `y.copy_(x)` | 0 | 382 GB/s | 0,85 |
| `torch.rms_norm` | 1 | 378 GB/s | 0,84 |

Chỉ đọc thì đạt 93 %; vừa đọc vừa ghi thì khoảng 85 %. Một lý do thường được nêu là bus phải đổi chiều giữa đọc và ghi; ta không kiểm chứng được điều đó từ bên ngoài. Vậy cận của ta lạc quan từ 7 tới 16 % ở phía bộ nhớ, và hầu như không lạc quan ở phía tính toán khi ma trận lớn. Có thể dùng các tỉ số đo được này thay cho 1: mục 17.1 làm đúng như thế với hai hằng số $\eta_F$ và $\eta_W$. Ở mục này ta giữ cận thuần túy, để kết quả là "không thể nhanh hơn", không phải "chắc là bằng".

## Dưới mái

Nhiều kernel nằm dưới mái rất xa. Mỗi lý do hạ mái xuống một nấc, và mỗi nấc có cách gỡ riêng.

- **Kiểu dữ liệu.** Cùng phép $4\,096 \times 4\,096$, FP32 đạt 15,1 TFLOP/s, 32 % mái của BF16. Phần lớn là do $F$ của FP32 chỉ bằng một nửa. So với mái của chính FP32, nó cũng chỉ đạt 64 %: card chạm giới hạn 180 W nên hạ xung nhịp, và phần còn lại chưa có lời giải thích chắc chắn (mục 13.2, bài 3).
- **Ma trận nhỏ.** $n = 1\,024$ đạt 38,1 TFLOP/s, $n = 256$ chỉ 2,7, tức 7 % mái, dù $I = 85$ gần điểm gãy. Ở đỉnh, phép $n = 256$ chỉ mất 0,7 µs, còn ta đo được 12,6 µs cho mỗi lần gọi. Cỡ đó ngang thời gian CPU cần để gửi một kernel (bài 4), nên phép đo này không tách được kernel chậm với GPU ngồi chờ lệnh.
- **Phần chờ giữa các kernel.** Nếu mỗi kernel quá ngắn, GPU còn chờ CPU gửi lệnh. Roofline của từng kernel không thấy khoảng trống này; bài 4 đo nó từ trace, mục 20.1, bài 2 cắt nó.
- **Byte thừa.** Đọc một tensor nhiều lần hơn mức tối thiểu, đi theo bước nhảy lớn, hay ghi kết quả trung gian ra bộ nhớ đều làm $I$ thật nhỏ hơn $I$ tính trên giấy. FlashAttention (mục 2.6, bài 4) không giảm FLOP nào; nó chỉ bỏ ma trận điểm khỏi HBM.

Williams và cộng sự vẽ các nấc này thành những **trần** (ceiling) nằm dưới mái: một đường ngang cho mỗi khả năng tính chưa dùng tới, một đường dốc cho mỗi cách truy cập bộ nhớ chưa tốt. Một điểm đo nằm giữa hai trần cho biết trần nào phải phá tiếp. Bản i-p-j ở bài 1 là ví dụ trên CPU: chia khối phá trần băng thông, tile trong thanh ghi phá trần tính toán, và phá một trong hai thì chỉ được một phần nhỏ.

Cũng từ đây suy ra ba đường tăng tốc trên cùng một GPU: giảm FLOP (nếu đang ở phần ngang), giảm byte (nếu đang ở phần dốc), hoặc đưa cài đặt lên gần mái. Gom batch là một cách giảm byte **trên mỗi token**: $B$ token chia nhau một lần đọc trọng số.

## Nhiều phép nối tiếp: cộng các cận

Một bước của mô hình gồm hàng trăm phép. Có hai cách lập cận cho cả bước. Cách thứ nhất gộp trước: cộng mọi FLOP, cộng mọi byte, rồi lấy max. Cách thứ hai lấy max cho **từng phép** rồi cộng. Khi các phép chạy lần lượt, cả hai đều là cận dưới đúng, nhưng cách thứ hai không bao giờ yếu hơn:

$$\sum_i \max\!\left(\frac{\text{FLOP}_i}{F}, \frac{\text{byte}_i}{W}\right) \;\ge\; \max\!\left(\frac{\sum_i \text{FLOP}_i}{F},\ \frac{\sum_i \text{byte}_i}{W}\right).$$

Chứng minh chỉ một dòng: mỗi số hạng bên trái không nhỏ hơn $\text{FLOP}_i/F$, nên tổng không nhỏ hơn $\sum_i \text{FLOP}_i / F$; tương tự với byte; vậy tổng không nhỏ hơn số lớn hơn trong hai số đó. Hai vế bằng nhau khi mọi phép bị chặn bởi cùng một thứ.

Trực giác: gộp trước là giả sử trong lúc phép cộng đang chờ bộ nhớ, tensor core tranh thủ tính phép nhân ma trận kế tiếp. Các kernel nối tiếp trên một stream không làm được vậy.

Thử bằng phép đo. Một phép nhân $2\,048$ hàng với trọng số ở trên, rồi hai lần chép tensor 1 GiB:

| | Tính (ms) | Bộ nhớ (ms) |
|---|---|---|
| Nhân ma trận | 23,2 | 1,5 |
| Hai lần chép | 0 | 9,6 |

Gộp trước cho $\max(23{,}2;\ 11{,}1) = 23{,}2$ ms. Cộng từng cận cho $23{,}2 + 9{,}6 = 32{,}8$ ms. Đo được 33,8 ms. Cách gộp bỏ sót 31 % thời gian; cách cộng chỉ thiếu 3 %. Với một bước decode, sự khác biệt này quyết định cả hình dạng của công thức: bài 3 cộng phần nhân trọng số với phần đọc cache thay vì lấy max của tổng.

Cách cộng có một giả định, và cần kiểm tra trước khi dùng: các phép chạy lần lượt. Nếu hai stream chạy hai kernel cùng lúc, chúng có thể thật sự chồng lên nhau, và chỉ cận gộp còn đúng. Mặc định PyTorch dùng một stream cho tính toán, nên với một bước mô hình thông thường giả định này đứng. Giả định thứ hai nằm trong cách đếm byte: tensor nhỏ mà phép trước vừa ghi có thể còn trong L2, và phép sau đọc nó không tốn băng thông bộ nhớ. Cận chỉ chắc khi ta đếm những thứ không thể nằm lại trong L2, như trọng số và cache của cả mô hình.

:::question sum-of-max

## Vì sao MFU không gần 100 %

Mục 9.1, bài 2 định nghĩa **MFU**: FLOP mà mô hình cần, chia cho FLOP mà phần cứng làm được trong cùng thời gian. Llama 3 405B báo 38–43 %. Với một bước dài $t_\text{step}$:

$$\text{MFU} = \frac{\text{FLOP của mô hình} / (n_\text{GPU} F)}{t_\text{step}}.$$

Tử số chính là thời gian bước đó sẽ mất nếu mọi FLOP chạy ở đỉnh và không có việc gì khác. Vậy $1 - \text{MFU}$ là phần thời gian **không** tiêu vào FLOP ở tốc độ đỉnh, và roofline cho biết phần đó đi đâu.

Ta tách một bước huấn luyện thật trên một card: mô hình decoder 542 triệu tham số ($d = 2\,048$, 8 lớp, $d_\text{ff} = 5\,632$, $V = 32\,000$, 16 head), $n = 1\,024$ token, autocast BF16, AdamW `fused`. FLOP của mô hình là $6$ lần số tham số được nhân (bỏ bảng embedding) nhân số token, cộng ba lần FLOP của attention nhân quả ở forward. Với $B = 4$: 11,71 TFLOP cho ma trận và 0,41 cho attention, tổng 12,13 TFLOP, tức 255,8 ms ở đỉnh. Bước đo được dài 370,5 ms, nên MFU = 69 %.

Thời gian GPU theo nhóm kernel, ms mỗi bước (lấy từ trace của profiler, bài 4 nói cách làm). Dòng "Cả bước" đo ở lần chạy khác, không bật profiler, nên tổng các nhóm có thể vượt nó hơn 1 %, như ở $B = 2$:

| | $B = 1$ | $B = 2$ | $B = 4$ |
|---|---|---|---|
| Nhân ma trận | 61,8 | 124,6 | 243,1 |
| Attention (flash) | 4,0 | 7,8 | 15,0 |
| AdamW | 39,2 | 40,0 | 39,2 |
| Từng phần tử: đổi kiểu, SiLU, norm, loss | 24,5 | 39,6 | 69,9 |
| Chép, đặt 0 | 0,9 | 1,2 | 1,8 |
| **Cả bước** | 131,9 | 210,4 | 370,5 |
| **MFU** | 48 % | 61 % | 69 % |

Đọc bảng này bằng roofline:

- **Nhân ma trận chạy ở đỉnh.** 11,71 TFLOP ở 47,4 TFLOP/s là 247 ms; đo được 243, vì card chạy trên xung nhịp danh định. Tối ưu kernel này không còn gì để lấy.
- **AdamW thuần túy là bộ nhớ.** Với mỗi tham số FP32, nó đọc tham số, gradient, hai moment và ghi lại tham số, hai moment: 7 lần 4 byte. Tổng $28 \cdot 542$ triệu = 15,2 GB, cận 33,9 ms, đo được 39,2, tức 86 % của $W$, bằng tỉ lệ của phép chép. Chi phí này **không phụ thuộc $B$**: ở $B = 1$ nó là 30 % bước, ở $B = 4$ còn 11 %. Đó là lý do MFU tăng theo batch, và vì sao tích lũy gradient (mục 5.3, bài 2) làm nó rẻ đi.
- **Các phép từng phần tử** tăng theo $B$ nhưng có một phần cố định: đổi trọng số từ FP32 sang BF16 trước khi nhân và đổi gradient ngược lại. Mỗi chiều chuyển $6 \cdot 477$ triệu byte, cận 6,4 ms; hai chiều cỡ 13 ms, và trace ghi 15 ms ở $B = 1$. Gộp các kernel từng phần tử liền nhau (mục 20.1, bài 2) bớt được byte trung gian.
- **Khoảng trống giữa các kernel** chỉ khoảng 1 %.

Trên một cụm lớn còn thêm ba khoản mà một card không cho thấy: tính lại activation để tiết kiệm bộ nhớ (mục 5.3, bài 3), FLOP có thật nhưng MFU không đếm vì chúng không phải FLOP của mô hình; thời gian chờ giao tiếp giữa các GPU (mục 23.1); và thời gian chờ GPU chậm nhất. Vì vậy 69 % của một card và 40 % của một cụm 16 384 card không phải hai con số để so hơn kém.

MFU cũng dễ bị đọc sai theo chiều ngược lại. MFU thấp **không** luôn là lãng phí: một bước decode batch 1 có MFU dưới 1 % mà không ai cải thiện được bằng cách viết kernel tốt hơn, vì mái của nó ở đó. Con số nên theo dõi là tỉ lệ giữa **cận** và thời gian đo.

:::question mfu-losses

## Bài tập

`roofline.py` có sẵn các dataclass `GpuSpec`, `Op`, `OpTime` và `StepBudget`. Phần cần viết:

- `matmul_op`, `elementwise_op`, `intensity`: đếm FLOP và byte của một phép.
- `machine_balance`, `attainable_flops`, `op_bound`: hai cận và thứ đang chặn.
- `step_bound`, `pooled_bound`: cộng các cận, và cận gộp yếu hơn.
- `mfu`, `step_budget`: tách một bước đã đo thành thời gian tính ở đỉnh, phần thêm vì băng thông, phần dưới mái và phần GPU không chạy phép nào.

Test kiểm tra số đếm tính tay, các đầu vào không hợp lệ, điểm gãy (hai vế bằng nhau thì giới hạn là tính toán), sự khớp giữa dạng thời gian và dạng tốc độ, bất đẳng thức giữa hai cận trên các bước ngẫu nhiên, trường hợp chúng bằng nhau, và việc bốn phần của `step_budget` cộng lại đúng bằng thời gian bước.

:::exercise roofline

## Tóm tắt

- Thời gian của một phép không ngắn hơn $\max(\text{FLOP}/F,\ \text{byte}/W)$; tốc độ không vượt $\min(F, I W)$. Điểm gãy ở $I = R$: 295 với H100, 106 với RTX 5060 Ti ở BF16.
- Nhân $B$ hàng với trọng số BF16 có $I \approx B$. Đo trên card, thời gian gần như phẳng tới $B = 64$ rồi tỉ lệ với $B$ từ 128.
- Với các phép nối tiếp, hãy cộng cận của từng phép; gộp FLOP và byte trước cho một cận yếu hơn.
- MFU mất vào các phép bị giới hạn bởi băng thông (optimizer, từng phần tử), tính lại, giao tiếp và chờ. Trên một card, tăng batch từ 1 lên 4 đưa MFU từ 48 % lên 69 %, chủ yếu vì AdamW là chi phí cố định.
- Bài 3 dùng đúng các cận này cho prefill và decode; bài 4 đi tìm phần thời gian nằm ngoài chúng.
