# Phép gộp chung giữa các GPU

Một bước huấn luyện trên 8 GPU kết thúc bằng một việc mà không GPU nào làm một mình được: cộng tám bản gradient lại để cả tám cùng có tổng. Với Llama 3 8B ở BF16, mỗi bản là 16 GB. Mục 5.3, bài 2 đã gọi tên phép đó, **all-reduce**, và cả gradient lẫn tổng số token của một bước đều cần tới nó. Khi một lớp bị chia cho nhiều GPU (bài 2), hay khi token phải tìm tới GPU giữ chuyên gia của nó (bài 3), các GPU lại trao đổi theo những mẫu tương tự.

Mục 22.1, bài 1 đã trả lời câu hỏi cho hai đầu: gửi một tin (message) $m$ byte qua một link (liên kết) giữa hai GPU mất $\alpha + m/W_\text{link}$. Bài này trả lời câu hỏi tiếp theo: để $p$ GPU **cùng** có một kết quả thì mất bao lâu, và nên gửi theo thứ tự nào?

Mỗi GPU tham gia là một **rank**, đánh số từ 0 tới $p - 1$ (mục 9.1, bài 1 viết số rank là $R$; ở đây $R$ dành cho tỉ số $F/W$ của GPU như ở mục 8.10, bài 2, nên số rank là $p$). Không cần cụm máy để học phần này. Bài tập cho sẵn `Fabric`, một mạng giả lập trong đó mỗi rank là một phần tử của danh sách Python, dữ liệu chỉ đi giữa các rank qua một hàm gửi, và mọi tin cùng số byte đều được đếm. Các bảng đếm trong bài lấy từ đó; các bảng thời gian là **mô hình**, tính từ công thức, không phải số đo trên nhiều GPU.

## Bốn phép gộp chung

Một **phép gộp chung** (collective) là một phép giao tiếp mà mọi rank của nhóm cùng gọi. Bốn phép sau là đủ cho cả module. Gọi $x_r$ là dữ liệu của rank $r$, và chia một vector thành $p$ khúc đánh số $0, \dots, p-1$:

| Phép | Rank $r$ có trước | Rank $r$ có sau | $m$ đếm cái gì |
|---|---|---|---|
| all-reduce | cả vector $x_r$ | cả tổng $\sum_q x_q$ | vector đầy đủ của một rank |
| reduce-scatter | cả vector $x_r$ | khúc $r$ của $\sum_q x_q$ | **đầu vào** của một rank |
| all-gather | khúc $r$ | mọi khúc, nối theo thứ tự rank | **đầu ra** của một rank |
| all-to-all | $p$ khúc, khúc $q$ dành cho rank $q$ | khúc $r$ của mọi rank | tổng $p$ khúc gửi của một rank |

Cột cuối quan trọng khi đọc công thức hay tài liệu: cùng một all-gather, có nơi gọi $m$ là phần mỗi rank góp vào, có nơi gọi là kết quả đã ghép, và hai cách chênh nhau $p$ lần. Trong module này $m$ luôn là **vector đầy đủ**.

Ví dụ với $p = 2$: rank 0 có $[1, 2]$, rank 1 có $[10, 20]$. All-reduce cho cả hai $[11, 22]$. Reduce-scatter cho rank 0 $[11]$ và rank 1 $[22]$. All-gather từ hai khúc đó cho cả hai $[11, 22]$: **all-reduce bằng reduce-scatter rồi all-gather**. All-to-all thì không cộng gì: rank 0 nhận $[1, 10]$, rank 1 nhận $[2, 20]$. Xếp dữ liệu thành bảng, hàng là rank gửi, cột là rank nhận, thì all-to-all là phép chuyển vị bảng đó.

## Backward của một phép gộp chung

Cả bốn phép đều tuyến tính, nên backward của một phép là **chuyển vị** của nó. All-gather chép mỗi khúc cho mọi rank; chuyển vị của "chép" là "cộng", nên backward của all-gather là reduce-scatter và ngược lại. All-reduce và all-to-all là chuyển vị của chính chúng.

Quy tắc này coi output của mỗi rank là một biến riêng, và loss là **tổng** của $p$ loss, mỗi rank một cái. Với all-reduce trong tensor parallelism (bài 2) thì khác: mọi rank tính lại **cùng một** loss từ cùng một $y$. Lấy $p = 2$, $x_0 = 3$, $x_1 = 4$, $y = x_0 + x_1 = 7$ và loss $y^2$:

- **Một loss, hai bản.** Đạo hàm theo $x_0$ là $2y = 14$. Mỗi rank tự tính $\bar y = 14$ từ bản $y$ của nó, và đó đã là câu trả lời: backward **không cần giao tiếp**.
- **Tổng của hai loss.** Nếu hai rank thật sự có hai loss riêng, mỗi cái bằng $y^2$, thì loss chung là $2y^2$ và đạo hàm là $28$. All-reduce hai gradient $14 + 14$ cho đúng số đó.

Cả hai đều đúng, cho hai loss khác nhau. Vì vậy trước khi viết backward phải hỏi: các output là $p$ biến khác nhau, hay $p$ bản của một biến? Dùng all-reduce cho trường hợp sau là đếm một loss $p$ lần. Dispatch và combine ở bài 3 gửi cho mỗi rank dữ liệu khác nhau, nên theo thẳng quy tắc chuyển vị.

:::question collective-match

## Đếm lượt và đếm byte

Một phép gộp chung là một dãy **lượt** (round). Trong một lượt, mỗi rank gửi nhiều nhất một tin và nhận nhiều nhất một tin, tất cả cùng lúc. Giả định "gửi và nhận cùng lúc" khớp với link hai chiều độc lập như NVLink và InfiniBand (mục 22.1, bài 1). Một lượt kéo dài bằng tin lớn nhất của nó, nên

$$
t = \sum_{\text{lượt } i} \left(\alpha + \frac{m_i}{W_\text{link}}\right) = (\text{số lượt}) \cdot \alpha + \frac{\text{số byte nối tiếp nhau}}{W_\text{link}}.
$$

Mọi thuật toán dưới đây là một cách đổi chác giữa hai số hạng. Tích $\alpha W_\text{link}$ cho biết số hạng nào thắng: một tin nhỏ hơn hẳn nó chủ yếu trả độ trễ, lớn hơn hẳn thì chủ yếu trả băng thông. Các con số ví dụ lấy từ mục 22.1, bài 1, với $\alpha$ là **giá trị giả định**, không phải số đo:

| Link, một chiều | $W_\text{link}$ | $\alpha$ | $\alpha W_\text{link}$ |
|---|---|---|---|
| NVLink của H100 | 450 GB/s mỗi GPU | 2 µs | 0,9 MB |
| InfiniBand NDR | 50 GB/s | 10 µs | 0,5 MB |

Mô hình bỏ qua thời gian cộng trên GPU và việc nhiều tin chung một đường. Phép cộng đọc và ghi bộ nhớ GPU ở mức TB/s, nhanh hơn link nhiều lần, nên bỏ nó làm sai ít. Tranh chấp đường truyền thì phụ thuộc topology; phần "Hai tầng mạng" trở lại chuyện này.

## Cây và nhân đôi đệ quy

Cách đầu tiên ai cũng nghĩ tới: mọi rank gửi về rank 0, rank 0 cộng rồi gửi lại. Vì rank 0 chỉ nhận được một tin mỗi lượt, việc đó mất $2(p-1)$ lượt, mỗi lượt cả $m$ byte: $2(p-1)(\alpha + m/W_\text{link})$. Trong lúc đó phần lớn các link ngồi không.

**Cây** (tree) cho nhiều cặp làm việc cùng lúc. Lượt đầu, các rank lẻ gửi cho rank chẵn ngay trước nó; lượt sau, các rank chẵn còn lại lại ghép đôi. Số rank còn giữ tổng riêng giảm một nửa mỗi lượt, nên sau $\lceil \log_2 p \rceil$ lượt rank 0 có tổng. Phát tổng đó đi theo chiều ngược lại mất từng ấy lượt nữa:

$$
t_\text{cây} = 2 \lceil \log_2 p \rceil \left(\alpha + \frac{m}{W_\text{link}}\right).
$$

Nửa sau là lãng phí: ở lượt gộp, link chiều ngược lại đang rỗi. **Nhân đôi đệ quy** (recursive doubling) dùng cả hai chiều: ở lượt $j$, rank $r$ và rank $r \oplus 2^j$ (đảo bit thứ $j$ của $r$) **đổi** tổng riêng cho nhau rồi cùng cộng. Với $p = 4$ và dữ liệu $a, b, c, d$:

| Lượt | rank 0 | rank 1 | rank 2 | rank 3 |
|---|---|---|---|---|
| đầu | $a$ | $b$ | $c$ | $d$ |
| $j = 0$: đổi 0↔1, 2↔3 | $a+b$ | $a+b$ | $c+d$ | $c+d$ |
| $j = 1$: đổi 0↔2, 1↔3 | $a+b+c+d$ | $a+b+c+d$ | $a+b+c+d$ | $a+b+c+d$ |

Sau lượt $j$ mỗi tổng riêng gồm $2^{j+1}$ rank, nên khi $p$ là lũy thừa của 2, $\log_2 p$ lượt là đủ:

$$
t_\text{đôi} = \log_2 p \left(\alpha + \frac{m}{W_\text{link}}\right).
$$

Không thuật toán nào cần ít lượt hơn. Sau mỗi lượt, một rank chỉ có thể biết thêm những gì một rank khác biết, tức số dữ liệu gốc nó biết nhiều nhất tăng gấp đôi, mà cuối cùng nó phải biết cả $p$. Với tin nhỏ, không cách nào ở đây nhanh hơn. Với tin lớn thì không: mỗi rank gửi **cả vector** $\log_2 p$ lần.

## Vòng

Muốn bớt byte, mỗi lượt chỉ gửi một khúc, và mọi link đều bận ở mọi lượt. Trong thuật toán **vòng** (ring), rank $r$ chỉ gửi cho rank $r+1$ và chỉ nhận từ rank $r-1$ (chỉ số lấy theo modulo $p$).

**Pha một là reduce-scatter.** Chia vector thành $p$ khúc. Mỗi khúc đi một vòng quanh các rank và nhặt thêm phần của từng rank nó ghé qua. Ở lượt $s = 0, \dots, p-2$, rank $r$ gửi tổng riêng của khúc $r - s - 1$. Theo dõi khúc 0 với $p = 4$: lượt 0, rank 1 gửi $x_1$ cho rank 2; lượt 1, rank 2 gửi $x_1 + x_2$ cho rank 3; lượt 2, rank 3 gửi $x_1 + x_2 + x_3$ cho rank 0, và rank 0 cộng $x_0$: đủ bốn số hạng. Cùng lúc đó ba khúc còn lại đi các quãng khác của vòng:

| Lượt | rank 0 gửi | rank 1 gửi | rank 2 gửi | rank 3 gửi |
|---|---|---|---|---|
| 0 | khúc 3 | khúc 0 | khúc 1 | khúc 2 |
| 1 | khúc 2 | khúc 3 | khúc 0 | khúc 1 |
| 2 | khúc 1 | khúc 2 | khúc 3 | khúc 0 |

Sau $p - 1$ lượt, rank $r$ giữ tổng hoàn chỉnh của khúc $r$. **Pha hai là all-gather**: các khúc hoàn chỉnh đi thêm một vòng nữa, lần này chỉ chép, không cộng. Mỗi pha có $p - 1$ lượt, mỗi lượt $m/p$ byte:

$$
t_\text{vòng} = 2(p-1)\left(\alpha + \frac{m}{p\,W_\text{link}}\right) = 2(p-1)\,\alpha + 2\,\frac{p-1}{p}\,\frac{m}{W_\text{link}}.
$$

Số hạng băng thông tiến tới $2m/W_\text{link}$ và **không tăng thêm theo $p$**: thêm GPU gần như không làm mỗi GPU phải gửi nhiều hơn. Reduce-scatter hay all-gather đứng riêng tốn đúng một nửa, $(p-1)m/p$ byte mỗi rank. All-to-all theo cách đơn giản nhất cũng vậy: ở lượt $s = 1, \dots, p-1$, rank $r$ gửi thẳng khúc của rank $r + s$, tổng cộng $(p-1)m/p$ byte vì khúc của chính nó không ra khỏi GPU.

Có thể gửi ít hơn vòng không? Xét một phần tử của vector. Patarasuk và Yuan (2009) chứng minh rằng để mọi rank có tổng của nó, các rank phải gửi cho nhau tổng cộng ít nhất $2(p-1)$ kết quả trung gian. Trực giác: gộp $p$ giá trị về một nơi cần $p-1$ lần gửi, báo kết quả cho $p-1$ rank còn lại cần $p-1$ lần nữa. Vậy cả vector cần ít nhất $2(p-1)m$ byte, và có một rank phải gửi ít nhất mức trung bình $2(p-1)m/p$. Vòng gửi đúng bằng đó: nó **tối ưu về byte**, dù rất tốn lượt.

Bảng sau đếm trên mạng giả lập, vector 6 720 số FP64; "byte nối tiếp" là tổng tin lớn nhất của từng lượt, chia cho $m$:

| $p$ | Cây: lượt, byte nối tiếp | Nhân đôi: lượt, byte nối tiếp | Vòng: lượt, byte nối tiếp |
|---|---|---|---|
| 2 | 2; 2,00 | 1; 1,00 | 2; 1,00 |
| 3 | 4; 4,00 | không áp dụng | 4; 1,33 |
| 5 | 6; 6,00 | không áp dụng | 8; 1,60 |
| 8 | 6; 6,00 | 3; 3,00 | 14; 1,75 |
| 16 | 8; 8,00 | 4; 4,00 | 30; 1,875 |

Mọi ô khớp công thức. Ở $p = 16$, vòng gửi chưa tới một nửa số byte của nhân đôi nhưng cần 7,5 lần số lượt.

:::question ring-bytes

:::question ring-trace

## Điểm hòa vốn giữa hai thuật toán

Nhân đôi thắng ở tin nhỏ, vòng thắng ở tin lớn. Cho hai thời gian bằng nhau và giải theo $m$:

$$
m^* = \alpha\, W_\text{link} \cdot \frac{2(p-1) - \log_2 p}{\log_2 p - 2(p-1)/p}.
$$

Tử số là số lượt vòng phải trả thêm, mẫu số là số lần $m$ mà nhân đôi phải gửi thêm. Với $p = 8$: $(14 - 3)/(3 - 1{,}75) = 8{,}8$, nên $m^* = 8{,}8\,\alpha W_\text{link}$, tức 7,9 MB trên NVLink và 4,4 MB trên InfiniBand với các giá trị giả định ở trên. Với $p = 2$, mẫu số bằng 0: nhân đôi chỉ có một lượt gửi $m$ byte, vòng cũng gửi $m$ byte nhưng trong hai lượt, nên không có điểm hòa vốn.

| $m$, $p = 8$, NVLink | Cây (µs) | Nhân đôi (µs) | Vòng (µs) |
|---|---|---|---|
| 16 KiB | 12,2 | **6,1** | 28,1 |
| 1 MiB | 26,0 | **13,0** | 32,1 |
| 25 MiB | 361,5 | 180,8 | **129,9** |
| 1 GB | 13 345 | 6 673 | **3 917** |

*(Mô hình, $\alpha = 2$ µs, $W_\text{link} = 450$ GB/s.)*

Dòng đầu và dòng cuối là hai trường hợp có thật. Khi decode, mỗi all-reduce của tensor parallelism chỉ mang $2Bd$ byte ($d$ là độ rộng của mô hình; bài 2), tức 16 KiB cho một chuỗi của Llama 3 70B: từng ấy đi qua link trong 0,04 µs, phần còn lại là độ trễ. Link nhanh gấp đôi gần như không giúp gì. Khi huấn luyện, gradient là hàng GB, và chỉ băng thông mới đáng kể.

Hệ quả thực dụng cho phía tin lớn: **gom nhỏ thành lớn**. Một mô hình có hàng trăm tensor tham số; all-reduce từng cái một trả $2(p-1)\alpha$ cho mỗi tensor. Vì vậy `DistributedDataParallel` (DDP) của PyTorch 2.16.0 gom gradient thành các **bucket** mặc định 25 MiB, còn FSDP (bài 2) gộp mọi tham số của một khối decoder. Bài báo FSDP (Zhao và cộng sự, 2023) đo chính hiệu ứng này: cùng $2^{30}$ phần tử, chia cho càng nhiều lần all-gather thì mỗi lần càng nhỏ, và khi mỗi lần còn dưới 33 triệu phần tử, tổng thời gian bắt đầu tăng nhanh.

Bucket cũng không nên quá lớn, vì phải chờ đủ gradient mới gửi được, và gửi sớm thì phần giao tiếp chồng được lên phần backward còn lại.

Thư viện chọn thuật toán hộ. NCCL, thư viện phép gộp chung của NVIDIA mà PyTorch gọi, ở bản 2.32.3 ước lượng cho từng thuật toán (vòng, cây, và các cách dùng phần cứng cộng ngay trong switch) một thời gian gồm độ trễ cộng số byte chia băng thông, đúng dạng công thức của bài, rồi lấy cái nhỏ nhất; biến môi trường `NCCL_ALGO` giới hạn các lựa chọn.

Hai điểm khác với bài. NCCL **không có** nhân đôi đệ quy; ở đây nó là mốc cho số lượt ít nhất. "Cây" của NCCL cũng không phải cây ở trên: trong một máy nó là một chuỗi GPU, giữa các máy mới là cây, và tin được cắt nhỏ rồi chảy liên tục nên số byte không bị nhân với số tầng.

Vì thế với 8 GPU, vòng và cây của NCCL đều đi qua $2 \cdot 7 = 14$ chặng. Với hằng số độ trễ trong mã nguồn (6,6 µs cố định cho vòng, 0,6 µs mỗi chặng NVLink), một tin nhỏ mất khoảng 15 µs theo ước lượng của chính NCCL: gấp 2,5 lần con số 6,1 µs của nhân đôi trong bảng.

Vì tự chọn như vậy, một all-reduce có thể đổi thuật toán khi kích thước tin đổi.

:::question ring-or-tree

## Hai tầng mạng

Bên trong một máy (node) 8 GPU, NVLink cho 450 GB/s mỗi GPU. Ra khỏi máy, mỗi GPU chỉ còn khoảng 50 GB/s của card InfiniBand. Một vòng đi thẳng qua 32 GPU của 4 máy chạy theo tốc độ của đoạn chậm nhất: mỗi lượt có tin đi giữa các máy, và cả vòng chờ nó.

**All-reduce phân cấp** (hierarchical) để mỗi tầng làm phần nó giỏi, với $g$ GPU mỗi máy và $h = p/g$ máy:

1. Reduce-scatter trong từng máy: mỗi GPU giữ $1/g$ vector, đã cộng trong máy.
2. All-reduce giữa các máy, mỗi GPU chỉ nói chuyện với các GPU **cùng vị trí** ở máy khác, trên khúc $m/g$ của nó. $g$ nhóm này chạy song song, mỗi nhóm qua card mạng riêng.
3. All-gather trong từng máy.

$$
t = 2(g-1)\left(\alpha_\text{trong} + \frac{m}{g\,W_\text{trong}}\right) + 2(h-1)\left(\alpha_\text{ngoài} + \frac{m}{g\,h\,W_\text{ngoài}}\right)
$$

Với $m = 1$ GB, $g = 8$, $h = 4$ và các giá trị ở trên: trong máy $3{,}92$ ms, giữa các máy $3{,}81$ ms, tổng $7{,}7$ ms. Một vòng phẳng qua 32 GPU, mọi lượt tính theo InfiniBand, mất $39{,}4$ ms. Trên mạng giả lập, tổng số byte ra khỏi các máy là $6m$ thay vì $7{,}75m$, còn số lượt là 20 thay vì 62.

Phải đọc con số 39,4 ms cho công bằng. Vòng phẳng thua nhiều chủ yếu vì ở mỗi máy nó chỉ dùng **một** trong tám card mạng: tám GPU nằm liền nhau trên vòng, nên chỉ có một chỗ ra khỏi máy. Nếu chia vector thành 8 phần và chạy 8 vòng cùng lúc, mỗi vòng ra khỏi máy ở một GPU khác, thì phần mạng ngoài xuống còn 5,5 ms, chưa kể tranh chấp trong máy. Bài học chung không phải là "phân cấp luôn thắng 5 lần" mà là hai câu hỏi cần đặt ra cho mọi cách sắp xếp: có link nào ngồi không, và bao nhiêu byte phải qua tầng chậm.

:::question hierarchy-order

## Thứ tự cộng và từng bit

Phép cộng số thực dấu phẩy động không có tính kết hợp (mục 2.6, bài 2), nên $(x_0 + x_1) + x_2$ và $x_0 + (x_1 + x_2)$ có thể khác nhau ở bit cuối. Với một all-reduce, điều này thành một câu hỏi về tính đúng: **mọi rank có nhận cùng một dãy bit không?**

Trong data parallelism, mỗi rank tự cập nhật bản trọng số của mình bằng gradient đã gộp, và không ai so lại các bản đó. Nếu gradient khác nhau dù chỉ một bit, các bản trọng số bắt đầu tách ra, và sai khác tích lũy qua hàng trăm nghìn bước.

Giả sử thay all-reduce bằng cách ngây thơ: mỗi rank gom dữ liệu của mọi rank rồi tự cộng, bắt đầu từ phần của mình. Với $p = 8$, 100 000 số FP32 phân phối chuẩn, 5 seed, tỉ lệ phần tử mà một rank nhận **khác** rank 0:

| Cách cộng | Tỉ lệ phần tử khác rank 0 |
|---|---|
| Mỗi rank cộng theo thứ tự của mình | 59 % (57–61 %, 7 rank × 5 seed) |
| Vòng | 0 % |
| Nhân đôi đệ quy | 0 % |

Sai khác rất nhỏ (tối đa $2{,}5 \times 10^{-7}$ so với tổng trị tuyệt đối), nhưng có ở hơn một nửa số phần tử. Vòng tránh được nhờ cấu trúc: mỗi khúc chỉ được cộng **một lần**, dọc theo một đường, rồi pha all-gather chép nguyên kết quả đó cho mọi người. Nhân đôi cộng nhiều lần ở nhiều nơi, nhưng hai rank đổi cho nhau tính $u + v$ và $v + u$, và phép cộng dấu phẩy động có tính giao hoán, nên hai bên vẫn bằng nhau từng bit.

Điều **không** được bảo đảm là cùng bit giữa hai lần chạy khác cấu hình. Cùng dữ liệu đó, kết quả của vòng khác kết quả của nhân đôi ở 56 % số phần tử (55–56 %). Đổi số GPU, đổi thuật toán, hay để thư viện tự đổi khi kích thước tin đổi đều đổi thứ tự cộng. Muốn tái tạo chính xác một lần huấn luyện thì số rank và thuật toán cũng là một phần của cấu hình, cạnh seed (mục 5.3, bài 2).

:::question bitwise-ranks

## Những lỗi thường gặp

- **Một rank không gọi.** Phép gộp chung chỉ xong khi mọi rank của nhóm gọi nó, và các lần gọi được ghép theo **thứ tự**, không theo tên. Đặt một all-reduce trong `if rank == 0:` để ghi log thì nó ghép với all-reduce kế tiếp của các rank khác. Cùng cỡ thì số liệu log bị cộng vào gradient mà không ai báo; khác cỡ, hoặc hết lời gọi để ghép, thì có thể treo ở một chỗ xa chỗ sai. Trong PyTorch, lần treo chỉ thành lỗi khi hết hạn chờ, mặc định 10 phút với NCCL. Muốn ghi log tổng số token, mọi rank phải gọi all-reduce, rồi chỉ rank 0 in.
- **Trung bình của các trung bình.** Mục 5.3, bài 2 đã cho thấy loss trung bình của từng micro-batch không được lấy trung bình lần nữa khi số token khác nhau. Giữa các GPU cũng vậy: all-reduce **tổng** gradient và **tổng** số token $N_\text{tok}$, rồi mới chia. Cả hai có thể đi chung một vector, nên tốn thêm đúng một phần tử. Bài 2 cho thấy cách làm với DDP, vốn tự chia cho $p$.
- **Quên $\alpha$ khi tin nhỏ.** "16 KB trên link 450 GB/s chỉ mất 36 ns" sai hơn trăm lần khi phép đó là một all-reduce trên 8 GPU.
- **So hai con số "băng thông all-reduce".** Có công cụ lấy $m/t$, có công cụ lấy số byte thật sự đi qua link, $2(p-1)m/p$, chia cho $t$. Với $p = 8$ hai cách chênh 1,75 lần trên cùng một lần đo.

## Bài tập

Phần cần viết trong `collectives.py`, trên mạng giả lập của `comm.py`:

- `chunk_slices`, `ring_reduce_scatter`, `ring_all_gather`, `ring_all_reduce`: thuật toán vòng, chạy được trên nhiều nhóm rank cùng lúc.
- `doubling_all_reduce`: nhân đôi đệ quy cho $p$ là lũy thừa của 2.
- `hierarchical_all_reduce`: ghép ba phép trên hai tầng mạng.
- `all_to_all`: nền của bài 3.
- `ring_time`, `doubling_time`, `crossover_bytes`: mô hình thời gian và điểm hòa vốn.

Lời giải của file này được cho sẵn trong bài tập của bài 2 và bài 3, nên phần bạn viết ở đây là phần thật sự chạy bên dưới chúng.

Test kiểm tra kết quả so với tổng cộng thẳng, kể cả khi độ dài không chia hết cho $p$ hay nhỏ hơn $p$; đúng số lượt, số tin, số byte và cặp rank của từng lượt; hai nhóm chạy chung lượt thay vì nối tiếp; số byte ra khỏi máy của bản phân cấp; mọi rank nhận cùng từng bit ở FP32; công thức thời gian khớp với thời gian mạng giả lập đếm được; các trường hợp `ValueError`, rằng dữ liệu vào không bị sửa, và rằng khi mạng làm mất mọi tin thì mỗi rank chỉ còn dữ liệu của chính nó.

:::exercise collective-algorithms

## Tóm tắt

- Bốn phép gộp chung là đủ: all-reduce bằng reduce-scatter rồi all-gather, hai phép này là backward của nhau, và all-to-all là phép chuyển vị. Khi mọi rank giữ cùng một $y$ của một loss duy nhất, backward của all-reduce không cần giao tiếp. $m$ luôn là vector đầy đủ.
- Nhân đôi đệ quy ít lượt nhất, $\log_2 p\,(\alpha + m/W_\text{link})$; vòng ít byte nhất, $2(p-1)m/p$ mỗi rank. Dưới $m^* \approx 8{,}8\,\alpha W_\text{link}$ ($p = 8$) nhân đôi thắng, trên đó vòng thắng.
- Giữa các máy, mỗi GPU chỉ nên gửi khúc của mình, và mọi card mạng đều phải bận.
- Vòng và nhân đôi cho mọi rank cùng từng bit; đổi $p$ hay thuật toán thì bit đổi.
- Bài 2 dùng all-reduce để chia dữ liệu, trạng thái và từng lớp; bài 3 dùng all-to-all. Mô hình $\alpha + m/W_\text{link}$ và topology ở mục 22.1, bài 1.
