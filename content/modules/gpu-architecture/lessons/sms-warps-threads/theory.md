# SM, warp và luồng

Một GPU chạy chậm hơn đỉnh của nó thường không phải vì nó tính chậm, mà vì phần lớn các đơn vị tính đang chờ. Bài này trả lời hai câu hỏi: vì sao GPU cần hàng chục nghìn luồng để bận rộn, và điều gì khiến các luồng đó đứng yên. Bài 2 nói về bộ nhớ, bài 3 về các đơn vị nhân ma trận, bài 4 về bộ cấp phát của PyTorch.

Trong mục này, **kernel** là một hàm chạy trên GPU, do CPU gọi qua driver; nó không liên quan tới kernel của hệ điều hành ở mục 13.1. Mỗi phép toán PyTorch trên GPU là một hay vài lần gọi kernel. Bài này không dạy viết kernel (mục 15 làm việc đó); nó cho bạn các con số để hiểu vì sao một kernel nhanh hay chậm.

Hai GPU đi suốt mục này. **H100 SXM 80 GB** là GPU trung tâm dữ liệu dùng ở mục 9.1 và 8.3–8.6. **RTX 5060 Ti 16 GB** là GPU của máy Lab, và mọi phép đo trong mục này chạy trên nó. Các giới hạn phần cứng lấy từ phụ lục "Compute Capabilities" của CUDA Programming Guide (compute capability là số hiệu cho biết phần cứng hỗ trợ gì; H100 là 9.0, RTX 5060 Ti là 12.0; mục 0.3, bài 3) và từ những gì driver báo.

"SXM" là dạng mô-đun gắn thẳng lên bo mạch máy chủ, khác với bản cắm khe PCIe. NVIDIA đặt tên cho mỗi thế hệ GPU; các tên gặp trong mục này, từ cũ tới mới, là Volta, Ampere (A100), Hopper (H100) và Blackwell (RTX 5060 Ti).

## Từ chip tới SM

Một GPU là nhiều bản sao của cùng một khối, gọi là **SM** (streaming multiprocessor), cộng cache L2 dùng chung và bộ nhớ. H100 SXM có 132 SM, RTX 5060 Ti có 36. Phần còn lại của bài chỉ nói về một SM, vì các SM làm việc độc lập: nhân kết quả với số SM là được cả chip.

Quảng cáo nói RTX 5060 Ti có 4 608 "CUDA core". Chữ "core" này không giống lõi (core) của CPU ở mục 13.1. Một lõi CPU tự lấy lệnh, giải mã, đoán nhánh và có luồng lệnh riêng. Một CUDA core chỉ là một bộ cộng và nhân FP32: nó làm phép tính mà SM bảo nó làm. Mỗi SM có $4\,608 / 36 = 128$ bộ như vậy, chia thành bốn nhóm 32. Gọi mỗi bộ trong nhóm là một **lane**, giống một lane của lệnh SIMD trên CPU (mục 1.1, bài 2). Nếu buộc phải so với CPU thì **SM** mới là thứ gần với một lõi, và RTX 5060 Ti có 36 lõi rất rộng.

Vì sao thiết kế như vậy? Lấy lệnh, giải mã và xếp lịch tốn diện tích và năng lượng nhưng không tính ra gì. Một lõi CPU trả chi phí đó cho mỗi lệnh; một nhóm lane của GPU trả một lần rồi dùng cho 32 phép tính. Phần diện tích tiết kiệm được dành cho nhiều bộ tính hơn. Cái giá là 32 phép tính đó phải **giống nhau**, và phần lớn bài này là hệ quả của câu đó.

## Warp là đơn vị thật sự chạy

Khi viết kernel, bạn viết code cho **một luồng**, rồi yêu cầu chạy một **grid** gồm nhiều **block**, mỗi block gồm tối đa 1 024 luồng. Phần cứng làm ba việc với nó:

1. Mỗi block được giao trọn cho một SM và ở đó tới khi xong. Nhờ vậy các luồng cùng block chờ nhau được, và dùng chung được **shared memory**: một vùng nhớ nhỏ, nhanh, nằm ngay trong SM, mà block xin một phần khi bắt đầu (bài 2).
2. SM cắt block thành các nhóm 32 luồng có số thứ tự liền nhau, gọi là **warp**. Luồng 0–31 là warp 0, luồng 32–63 là warp 1. Block 40 luồng cần hai warp, và warp thứ hai có 24 lane bỏ trống.
3. Mỗi nhóm lane có một **bộ lập lịch** (warp scheduler), tức bốn bộ mỗi SM. Ở mỗi chu kỳ, nó chọn một warp **sẵn sàng** và phát (issue) lệnh tiếp theo của warp đó cho cả 32 lane. Số chu kỳ mỗi giây là **xung nhịp** (clock): RTX 5060 Ti chạy khoảng 2,7 GHz, nên một chu kỳ dài khoảng 0,37 ns.

Kiểu chạy này gọi là **SIMT** (single instruction, multiple threads). Khác với SIMD của CPU, code của bạn không nhắc tới số 32, và mỗi luồng được phép có địa chỉ và nhánh riêng. Code vì thế luôn **đúng** dù bạn không biết warp là gì. Nhưng nó chỉ **nhanh** khi 32 luồng cùng warp làm cùng một việc, cũng như chương trình CPU đúng mà không biết cache line nhưng không nhanh nếu bỏ qua nó.

Thứ tự các block, và SM nào nhận block nào, không được bảo đảm. Vì vậy hai block không được chờ nhau, và kết quả cộng dồn FP32 qua nhiều block có thể khác nhau ở bit cuối giữa các lần chạy (mục 2.6, bài 2).

## Giấu độ trễ bằng luồng

Một phép nhân-cộng (**FMA**, $x \leftarrow xa + b$) không xong trong một chu kỳ: kết quả chỉ dùng được sau vài chu kỳ. Một lần đọc bộ nhớ mất hàng trăm. Nếu lệnh tiếp theo cần kết quả đó thì warp phải chờ.

Lõi CPU chống lại sự chờ này bằng cách chạy lệnh khác thứ tự, đoán nhánh và giữ dữ liệu trong cache lớn (mục 13.1, bài 1). GPU làm cách khác: nó **đổi sang warp khác**. Đổi warp không tốn gì, vì thanh ghi của mọi warp đang ở trên SM đều nằm sẵn trong **register file**, khối thanh ghi 256 KB của SM. Không có gì phải cất đi hay nạp lại, khác với CPU: khi hệ điều hành đổi từ luồng này sang luồng khác, nó phải cất thanh ghi của luồng cũ ra bộ nhớ rồi nạp thanh ghi của luồng mới.

Cần bao nhiêu warp thì không còn chu kỳ nào trống? Xét một bộ lập lịch phát tối đa một lệnh mỗi chu kỳ, và mọi lệnh có độ trễ 4 chu kỳ. Một warp phát lệnh ở chu kỳ 0, rồi phải chờ tới chu kỳ 4. Ba chu kỳ ở giữa trống, và ba warp khác lấp vừa đủ. Tổng quát, đây là **định luật Little** (mục 17.1, bài 2 chứng minh): số việc đang dở bằng tốc độ nhận việc nhân thời gian mỗi việc nằm trong hệ,

$$\text{số warp cần} = \text{độ trễ (chu kỳ)} \times \text{số lệnh phát mỗi chu kỳ}.$$

Lý do chỉ cần một dòng: muốn mỗi chu kỳ phát được một lệnh trong khi mỗi warp chỉ phát được một lệnh mỗi 4 chu kỳ, phải có ít nhất 4 warp. Với bốn nhóm lane, cả SM phát 4 lệnh mỗi chu kỳ và cần $4 \times 4 = 16$ warp, tức 512 luồng. Ít hơn thì tốc độ tỉ lệ với số warp; nhiều hơn thì các warp thừa chỉ xếp hàng.

:::question warp-count

**Đo thử.** Mỗi luồng chạy một chuỗi 1,6 triệu FMA, mỗi phép cần kết quả của phép trước (một chuỗi phụ thuộc như ở mục 13.1, bài 1), không đọc bộ nhớ. Số lệnh của **mỗi luồng** không đổi giữa các dòng; chỉ số luồng trên mỗi SM thay đổi. Đo trên RTX 5060 Ti: thời gian GPU lấy bằng CUDA event (mục 3.3, bài 3), trung vị trong 0,6 giây sau khi khởi động 0,25 giây, rồi trung vị của ba lần chạy tiến trình (chênh nhau dưới 1,1 %). Đỉnh FP32 là $36 \cdot 128$ lane, mỗi lane 2 FLOP mỗi chu kỳ, nhân xung nhịp đọc lúc đo (2 700–2 760 MHz): khoảng 25 TFLOP/s.

| Luồng mỗi SM | Warp mỗi SM | Thời gian (ms) | TFLOP/s | Phần của đỉnh FP32 |
|---|---|---|---|---|
| 32 | 1 | 2,456 | 1,50 | 5,9 % |
| 64 | 2 | 2,456 | 3,00 | 11,8 % |
| 128 | 4 | 2,450 | 6,02 | 23,7 % |
| 256 | 8 | 2,482 | 11,88 | 46,7 % |
| 512 | 16 | 2,714 | 21,74 | 87,1 % |
| 768 | 24 | 3,958 | 22,35 | 89,8 % |
| 1 024 | 32 | 5,231 | 22,55 | 90,6 % |
| 1 536 | 48 | 7,840 | 22,57 | 90,7 % |

Bốn dòng đầu là điều khó tin nhất về GPU: làm **gấp 8 lần** số việc mà thời gian gần như không đổi. Phần việc thêm chạy trong các chu kỳ vốn bỏ trống. Từ thời gian của một warp suy ra độ trễ: $2{,}456 \text{ ms} \times 2{,}76 \text{ GHz} / 1{,}6 \text{ triệu} = 4{,}24$ chu kỳ mỗi FMA, tính cả phần nhỏ của lệnh lặp. Công thức dự đoán điểm bão hòa ở 16 warp, và bảng cho đúng như vậy: từ 16 lên 48 warp, số việc gấp ba, thời gian gấp 2,9 và FLOP/s chỉ tăng 4 %.

Cột cuối dừng ở 91 % chứ không phải 100 %, vì các lệnh đếm và nhảy của vòng lặp cũng chiếm chỗ phát: phần thiếu ứng với khoảng một lệnh phụ cho mỗi 10 FMA.

**Khi phải chờ bộ nhớ.** Bài 2 đo được một lần đọc từ L2 mất khoảng 340 chu kỳ. Theo công thức, giấu được nó cần 340 warp cho mỗi bộ lập lịch, trong khi SM của RTX 5060 Ti chỉ chứa 48 warp, tức 12 warp mỗi bộ. Thứ cứu kernel là phép tính nằm giữa hai lần đọc. Dùng mô phỏng của bài tập, một chuỗi gồm một lần đọc (340 chu kỳ) rồi $k$ FMA (4 chu kỳ), lặp 20 lần, cho phần chu kỳ có phát lệnh:

| Số warp của một bộ lập lịch | $k = 4$ | $k = 20$ | $k = 80$ |
|---|---|---|---|
| 1 | 1,4 % | 5,0 % | 12,3 % |
| 4 | 5,6 % | 20,0 % | 49,1 % |
| 12 | 15,5 % | 43,4 % | 74,8 % |
| 16 | 19,8 % | 50,9 % | 80,0 % |

Cùng 12 warp, tăng số phép tính trên mỗi lần đọc từ 4 lên 80 đưa SM từ gần như đứng yên tới bận ba phần tư thời gian. Mục 14, bài 2 gọi đại lượng này là cường độ tính toán và dựng cả một mô hình trên nó. Mô phỏng đơn giản hơn phần cứng thật: một warp ở đây chờ đúng một lần đọc, còn kernel tốt phát vài lần đọc rồi mới chờ, và băng thông ở đây là vô hạn.

:::question why-many-warps

## Rẽ nhánh

Một warp phát một lệnh cho cả 32 lane. Vậy khi gặp `if` mà một nửa số luồng đi đường này, nửa kia đi đường khác thì sao? Warp chạy **lần lượt** từng đường: ở mỗi đường, các lane không thuộc nó bị tắt và ngồi không. Hiện tượng này gọi là **rẽ nhánh trong warp** (divergence). Từ kiến trúc Volta mỗi luồng có vị trí lệnh riêng, nên phần cứng được phép đan xen các đường, nhưng hai đường khác nhau vẫn không chạy cùng lúc trên cùng nhóm lane.

Đặt $c_j$ là số chu kỳ của đường $j$. Một warp trả

$$C_\text{warp} = \sum_{j\ \text{có ít nhất một luồng đi}} c_j,$$

dù đường đó có 31 luồng hay chỉ một. **Hiệu suất** là phần lane-chu kỳ làm việc có ích: tổng $c_j$ của từng luồng, chia cho $32\, C_\text{warp}$.

Ví dụ: 31 luồng đi đường ngắn 10 chu kỳ, một luồng đi đường dài 90 chu kỳ. Warp mất $10 + 90 = 100$ chu kỳ. Phần có ích là $31 \cdot 10 + 90 = 400$ trên $32 \cdot 100 = 3\,200$ lane-chu kỳ, tức 12,5 %. Một luồng đã làm 31 luồng khác chậm đi mười lần.

**Vòng lặp** là một nhánh ở mỗi lượt: còn lặp hay thoát. Luồng đã thoát chờ các luồng còn lại, nên một warp chạy số lượt bằng **giá trị lớn nhất** trong 32 luồng, không phải trung bình.

:::question divergence-cost

**Đo thử.** Mỗi luồng đi một trong $p$ đường, mỗi đường là cùng số FMA nhưng với hằng số khác nhau. Mỗi SM nhận 4 block 256 luồng. Ở cột giữa, luồng $i$ đi đường $i \bmod p$, nên mọi warp đều có đủ $p$ đường. Ở cột cuối, cả warp đi chung một đường và các đường chia theo warp. Số luồng của mỗi đường **như nhau** ở hai cột, và cách đo như bảng trước.

| Số đường $p$ | Đường trộn trong warp (ms) | So với $p = 1$ | Mỗi warp một đường (ms) |
|---|---|---|---|
| 1 | 0,793 | 1,00 | 0,791 |
| 2 | 1,564 | 1,97 | 0,794 |
| 4 | 3,109 | 3,92 | 0,794 |
| 8 | 6,139 | 7,74 | 0,803 |
| 16 | 12,257 | 15,46 | không đo |

Cột giữa tăng gần đúng $p$ lần như công thức nói. Cột cuối gần như phẳng: khi các warp khác nhau đi các đường khác nhau thì không mất gì. Vậy "GPU ghét `if`" là câu nói sai. Cái đắt là các đường khác nhau **trong cùng một warp**, và cách sửa thường là **xếp lại dữ liệu** để luồng cạnh nhau làm việc giống nhau, không phải xóa `if`.

Với vòng lặp cũng vậy. Mỗi SM vẫn nhận 4 block 256 luồng, tức 32 warp. Mỗi luồng lặp 20 000 lượt, trừ một số luồng lặp 200 000 lượt:

| Luồng lặp lâu | Số lượt trung bình mỗi luồng | Thời gian (ms) |
|---|---|---|
| không có | 20 000 | 0,090 |
| 1 trong 256 (một warp trong 8) | 20 703 | 0,377 |
| 1 trong 32 (mỗi warp một luồng) | 25 625 | 0,775 |
| 1 trong 2 | 110 000 | 0,787 |
| mọi luồng | 200 000 | 0,789 |

Một luồng chậm trong mỗi warp làm kernel chậm gần bằng khi **mọi** luồng đều chậm, dù tổng số việc chỉ bằng một phần tám. Dòng 1 trong 256 cho thấy một điều khác: chỉ một phần tám số warp phải chạy lâu, nhưng thời gian là 0,377 ms chứ không gần 0,09. Khi các warp nhanh đã xong, mỗi SM chỉ còn $32 / 8 = 4$ warp dài, quá ít để giấu độ trễ của FMA. Kernel chỉ xong khi warp cuối cùng xong.

:::question loop-divergence

## Occupancy: bao nhiêu warp ở được trên một SM

Phần trước nói cần nhiều warp. Số warp **có thể** cùng nằm trên một SM gọi là **occupancy**, và nó bị chặn bởi tài nguyên mà mỗi block giữ từ lúc vào tới lúc xong. SM chỉ nhận trọn block, nên tính theo block:

$$
\text{số block} = \min\left(
\left\lfloor \tfrac{\text{chỗ cho warp}}{\text{warp mỗi block}} \right\rfloor,\
\text{chỗ cho block},\
\left\lfloor \tfrac{\text{warp đủ thanh ghi}}{\text{warp mỗi block}} \right\rfloor,\
\left\lfloor \tfrac{\text{shared memory}}{\text{phần của mỗi block}} \right\rfloor
\right).
$$

| Giới hạn của một SM | H100 (9.0) | RTX 5060 Ti (12.0) |
|---|---|---|
| Warp cùng lúc | 64 (2 048 luồng) | 48 (1 536 luồng) |
| Block cùng lúc | 32 | 24 |
| Thanh ghi 32 bit | 65 536 | 65 536 |
| Shared memory tối đa | 228 KB | 100 KB |

Thanh ghi được cấp theo warp, làm tròn lên bội của 256, tức 8 thanh ghi cho mỗi luồng. Kernel dùng 33 thanh ghi mỗi luồng vì vậy tốn như 40. Register file chia đều cho bốn nhóm lane, mỗi nhóm 16 384 thanh ghi, và một warp lấy trọn phần của nó trong một nhóm. Vậy số warp đủ thanh ghi là $4 \times \lfloor 16\,384 / \text{thanh ghi mỗi warp} \rfloor$.

**Tính tay.** Kernel có block 256 luồng (8 warp), 40 thanh ghi mỗi luồng, 16 KB shared memory mỗi block.

- Trên H100: warp cho $64/8 = 8$ block; thanh ghi mỗi warp là $32 \cdot 40 = 1\,280$, mỗi nhóm lane chứa $\lfloor 16\,384 / 1\,280 \rfloor = 12$ warp, cả SM 48, cho $48/8 = 6$ block; shared memory cho $\lfloor 228/16 \rfloor = 14$; chỗ cho block là 32. Kết quả là 6 block, 48 warp, và **thanh ghi** là giới hạn.
- Trên RTX 5060 Ti: warp cho $48/8 = 6$, thanh ghi cho 6, shared memory cho $\lfloor 100/16 \rfloor = 6$. Vẫn 6 block, nhưng **ba** giới hạn chạm cùng lúc: bớt thanh ghi một mình không thêm được block nào.

Vì vậy bài tập yêu cầu trả về mọi giới hạn, không chỉ một. Ngoài ra trình biên dịch có thể giảm số thanh ghi bằng cách cất bớt ra bộ nhớ (spill), đổi occupancy lấy thêm lần đọc.

:::question occupancy-limiter

**Occupancy cao không phải mục tiêu.** Bảng FMA cho thấy từ 16 warp trở đi, thêm warp gần như không thêm FLOP/s. Kernel chỉ tính toán cần 16 warp mỗi SM; 48 là thừa. Kernel chờ bộ nhớ thì cần nhiều hơn, nhưng khi băng thông đã cạn, thêm warp chỉ làm hàng chờ dài ra. Một kernel nhân ma trận tốt cố ý dùng nhiều thanh ghi và nhiều shared memory cho mỗi block để giữ dữ liệu trên chip, và chấp nhận occupancy thấp. Occupancy trả lời câu "có đủ warp để giấu độ trễ không"; đủ rồi thì tìm nút cổ chai ở chỗ khác.

Cũng đừng nhầm occupancy với `GPU-Util` của `nvidia-smi`. Con số đó là phần thời gian có **ít nhất một** kernel đang chạy. Dòng đầu của bảng FMA, 1 warp mỗi SM và 5,9 % đỉnh, vẫn được tính là GPU bận 100 %.

## Trong một hệ thống LLM

**Batch có độ dài khác nhau hoạt động như một warp.** Ghép 4 request cần 10, 20, 100 và 30 token đầu ra vào một batch cố định, rồi chạy tới khi request cuối xong. Đây đúng là công thức của vòng lặp với "warp" rộng 4: 100 bước, 400 chỗ, 160 chỗ có ích, hiệu suất 40 %. Xếp request có độ dài gần nhau vào cùng batch là cách sửa thứ nhất, giống xếp lại luồng. Cho request mới vào chỗ vừa trống ngay ở bước sau là cách thứ hai, và mục 19.1, bài 1 xây bộ lập lịch trên ý đó.

**Mask chứ không phải `if`.** Attention nhân quả tính điểm cho cả các vị trí bị che rồi cộng $-\infty$ (mục 8.3–8.6, bài 2). Với một warp, tính rồi bỏ thường rẻ như ngồi chờ: nếu trong 32 luồng có một luồng cần kết quả thì cả warp vẫn mất ngần ấy chu kỳ. Bỏ được việc chỉ có lợi khi bỏ **cả khối**, như kernel attention bỏ trọn các khối nằm trên đường chéo.

**Phép toán nhỏ để GPU trống.** Một warp mỗi nhóm lane là chưa đủ; để giấu độ trễ FMA, RTX 5060 Ti cần $36 \cdot 512 = 18\,432$ luồng, và H100 cần $132 \cdot 512 = 67\,584$ nếu độ trễ của nó cũng khoảng 4 chu kỳ. Khi decode ở batch 1, vector ẩn của Llama 3 8B có 4 096 phần tử. Một phép theo từng phần tử trên nó, như RMSNorm hay cộng residual, có nhiều nhất 4 096 luồng làm việc: khoảng một phần năm số luồng RTX 5060 Ti cần, và 6 % của H100.

Làm nhanh hơn từng phép như vậy gần như vô ích; có ích là gộp chúng vào kernel bên cạnh hoặc tăng batch. Mỗi lần gọi kernel còn có chi phí khởi động riêng, và với kernel nhỏ nó có thể lớn hơn cả phần tính: mục 20.1, bài 2 đo và xử lý phần đó.

**Lấy mẫu trên GPU.** Top-p cần tìm điểm cắt trong một danh sách đã sắp, và mỗi chuỗi dừng ở một chỗ khác nhau. Viết nó thành vòng lặp "dừng khi đủ" cho từng chuỗi là tạo ra rẽ nhánh; các thư viện vì thế tính tổng dồn cho **cả** $V$ phần tử rồi tạo mask (mục 8.8, bài 1). Nhiều phép tính hơn, nhưng mọi lane làm cùng một việc.

:::question simt-claims

## Bài tập

Bạn sẽ viết mô hình chi phí của một SM trong `warp_model.py`:

- `branch_cost` và `loop_cost`: chu kỳ, lane-chu kỳ và phần có ích của một nhánh và một vòng lặp.
- `occupancy`: số block, số warp và mọi giới hạn đang chặn.
- `warps_to_saturate` và `simulate_scheduler`: công thức giấu độ trễ và một bộ lập lịch chạy từng chu kỳ để kiểm tra nó.

Test kiểm tra warp cuối không đủ luồng, đường không ai đi, cùng một tập luồng xếp theo hai thứ tự, một batch được đệm như một warp rộng 4, occupancy so với cách cộng từng block một cho 300 kernel ngẫu nhiên, vài giới hạn chạm cùng lúc, block không vừa SM, và bộ lập lịch so với công thức ở hai phía của điểm bão hòa cùng một vòng lặp sự kiện viết độc lập.

:::exercise warp-model

## Tóm tắt

- SM là khối lặp lại của GPU; warp 32 luồng là đơn vị nhận lệnh, còn "CUDA core" chỉ là một lane.
- GPU giấu độ trễ bằng cách đổi warp: số warp cần bằng độ trễ nhân tốc độ phát lệnh, 16 warp mỗi SM cho FMA trên RTX 5060 Ti. Dưới mức đó, thêm việc gần như miễn phí.
- Một warp trả tiền cho mọi đường mà luồng của nó đi và cho vòng lặp dài nhất. Xếp luồng giống nhau vào cùng warp thì nhánh không tốn thêm.
- Occupancy là số nhỏ nhất của bốn giới hạn; nó cần đủ, không cần cao. Bài 2 cho biết mỗi lần đọc mất bao lâu và chuyển bao nhiêu byte.
- Batch cố định, phép toán nhỏ và vòng lặp có điểm dừng riêng là ba dạng của cùng vấn đề trong LLM; mục 19.1 và 20.1 xử lý chúng ở tầng engine.
