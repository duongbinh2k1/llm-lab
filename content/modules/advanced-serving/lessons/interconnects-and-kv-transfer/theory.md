# Kết nối giữa các GPU và thời gian chuyển KV cache

Tới giờ mọi phép tính của một request nằm trên một GPU. Từ module này, dữ liệu phải đi giữa các GPU: KV cache đi từ máy làm prefill sang máy làm decode (bài 2), trọng số mới đi từ bộ huấn luyện sang engine, và ở mục 23.1 là activation và gradient. Chuyển một KV cache mất bao lâu, và khi nào có thể giấu khoảng thời gian đó sau một việc khác đang chạy?

Bài dựng một mô hình đủ đơn giản để tính tay, rồi đối chiếu nó với số đo đã công bố. Máy của khóa học chỉ có một GPU, nên không số nào ở đây đo trên NVLink hay InfiniBand của mình: mỗi bảng ghi rõ nó là số của nhà sản xuất, số đo trong một bài báo, hay kết quả của mô hình.

## Đường đi của một byte

Trong một server H100 tám GPU có ba loại đường.

**PCIe** nối GPU với CPU, với card mạng, và với GPU khác nếu không có gì tốt hơn (mục 13.1, bài 2).

**NVLink** là liên kết (link) riêng giữa các GPU của NVIDIA. Một GPU có nhiều liên kết NVLink, mỗi cái truyền được cả hai chiều cùng lúc. Có hai cách dùng chúng. Bo bốn GPU H100 nối thẳng từng cặp: 18 liên kết của mỗi GPU chia cho 3 láng giềng, 6 liên kết mỗi cặp. Bo tám GPU cắm mọi liên kết vào bốn chip chuyển mạch **NVSwitch**: hai GPU bất kỳ nói chuyện được với nhau bằng **toàn bộ** băng thông NVLink của chúng, và một cặp đang nói không lấy băng thông của cặp khác. NVIDIA gọi tính chất đó là **không chặn** (non-blocking).

**InfiniBand** là mạng giữa các server. Mỗi server cắm vào mạng qua card mạng (NIC); DGX H100 có tám card ConnectX-7 cho phần này, và tài liệu của nó ghép mỗi card với một GPU. Mạng Ethernet cũng chở được cùng kiểu truyền, gọi là RoCE.

Kiểu truyền đó là **RDMA** (remote direct memory access): card mạng đọc và ghi thẳng vào bộ nhớ đã **đăng ký** với nó, không qua hệ điều hành và không cần CPU chép dữ liệu. Có hai kiểu thao tác:

- **hai phía** (send/receive): bên nhận phải đặt sẵn một chỗ nhận cho mỗi message;
- **một phía** (read, write): bên gọi nêu địa chỉ ở máy kia, và chương trình ở máy kia không phải làm gì. Bên decode có thể tự **đọc** cache từ GPU của bên prefill, hoặc bên prefill **ghi** vào chỗ bên decode đã dành sẵn.

Đăng ký bộ nhớ thì chậm, như pin bộ nhớ ở mục 13.1, bài 2, nên engine đăng ký cả vùng KV cache một lần lúc khởi động.

**GPUDirect RDMA** cho card mạng đọc và ghi thẳng vào bộ nhớ GPU qua PCIe. Không có nó, mỗi byte phải ghé RAM của máy chủ ở cả hai đầu. Hướng dẫn của NVIDIA đòi GPU và card mạng nằm dưới cùng một gốc PCIe (root complex), và xếp ba kiểu đường: chỉ qua chip chuyển mạch PCIe là tốt nhất; qua một CPU thì chạy được nhưng kém hơn; qua liên kết giữa hai CPU thì có thể rất chậm hoặc không ổn định. Vì vậy câu hỏi đầu tiên khi mạng chậm hơn mong đợi là GPU này đang dùng **card mạng nào**. Lệnh `nvidia-smi topo -m` in ra bảng đó.

## Đọc con số băng thông

Ba cách viết làm cùng một liên kết trông nhanh chậm khác nhau.

**Một chiều hay hai chiều.** Kiến trúc Hopper của NVIDIA ghi: một liên kết NVLink thế hệ 4 truyền 25 GB/s **mỗi chiều**, H100 có 18 liên kết, tổng 900 GB/s. Phép nhân cho $18 \cdot 25 = 450$ GB/s; con số 900 là hai chiều cộng lại. KV cache chỉ đi một chiều, nên con số dùng được là 450.

**Bit hay byte.** Mạng đo bằng bit: InfiniBand NDR là 400 Gb/s mỗi cổng, tức $400 / 8 = 50$ GB/s, và đó đã là một chiều.

**Tốc độ đường truyền hay tốc độ của dữ liệu.** Một phần số bit là mã hóa và header. Tám làn PCIe thế hệ 4 có 15,75 GB/s trên đường truyền, còn máy của khóa học chép được 13,5 GB/s (mục 13.1).

| Liên kết | Cách ghi thường gặp | $W_\text{link}$, một chiều | Nguồn |
|---|---|---|---|
| NVLink 4, một GPU H100, qua NVSwitch | 900 GB/s | 450 GB/s | NVIDIA, kiến trúc Hopper |
| NVLink 4, một cặp trên bo bốn H100 | 300 GB/s | 150 GB/s | NVIDIA, HGX H100 |
| PCIe 5.0 x16 | 128 GB/s | 63 GB/s trên đường truyền; giả định 54 cho dữ liệu | mục 13.1 |
| InfiniBand NDR, một cổng | 400 Gb/s | 50 GB/s | NVIDIA, ConnectX-7 và DGX H100 |
| PCIe 4.0 x8 của RTX 5060 Ti | không ghi số làn | 15,75 GB/s; đo được 13,5 | mục 13.1 |

Ký hiệu $W_\text{link}$ luôn là byte/s **một chiều**, ở cả module này và mục 23.1. Bảng cho thấy hai bậc rõ ràng: bộ nhớ của chính H100 là 3 350 GB/s, NVLink kém nó hơn 7 lần, và ra khỏi server thì kém thêm 9 lần nữa. Card mạng, không phải PCIe, là chỗ hẹp của đường ra ngoài.

:::question link-direction

:::question path-match

## Thời gian của một message

Gửi $m$ byte trong một message (một tin):

$$t = \alpha + \frac{m}{W_\text{link}}$$

$\alpha$ là phần không phụ thuộc kích thước: chuẩn bị thao tác, đánh thức card mạng, đi hết đường, báo xong. Với $k$ message gửi **lần lượt**, message sau chờ message trước tới nơi, mỗi cái trả $\alpha$ một lần: $t = k\alpha + m / W_\text{link}$ với $m$ là tổng số byte.

Khi nào $\alpha$ đáng kể? Đặt hai hạng bằng nhau: $m = \alpha W_\text{link}$. Ở cỡ đó tốc độ thực chỉ bằng nửa $W_\text{link}$. Với $\alpha$ = 10 µs và 50 GB/s, đó là 500 KB. Message nhỏ hơn nhiều thì thời gian là của $\alpha$, message lớn hơn nhiều thì là của băng thông.

**Con số 10 µs lấy ở đâu.** Bài báo fabric-lib (arXiv 2510.27656v2, Bảng 2) đo thao tác ghi RDMA giữa hai máy H100 qua ConnectX-7. Coi mỗi lúc chỉ có một message trên đường, kích thước chia cho tốc độ họ báo là thời gian; trừ $m / W_\text{link}$ thì còn $\alpha$:

| Kích thước message | Tốc độ đo | Thời gian (suy ra) | $\alpha$ suy ra | Mô hình với $\alpha$ = 11 µs |
|---|---|---|---|---|
| 64 KiB | 44 Gb/s | 11,9 µs | 10,5 µs | 42 Gb/s |
| 256 KiB | 116 Gb/s | 18,1 µs | 12,5 µs | 127 Gb/s |
| 1 MiB | 245 Gb/s | 34,2 µs | 12,0 µs | 253 Gb/s |
| 32 MiB | 378 Gb/s | 710 µs | dùng để lấy $W_\text{link}$ | 372 Gb/s |

Dòng cuối cho $W_\text{link}$ = 378 Gb/s = 47,25 GB/s, 94 % của 400. Một $\alpha$ duy nhất tái tạo ba dòng đầu với sai số dưới 10 %, nên dạng hai hạng đủ dùng. Nhưng $\alpha$ này là của **cả thư viện**, từ lúc gọi tới lúc được báo xong. Cùng bài báo nói độ trễ của riêng card mạng dưới 1 µs. Khi thấy một con số độ trễ, hãy hỏi nó đo từ đâu tới đâu: bản chép PCIe chặn của PyTorch ở mục 13.1 có $\alpha$ = 40 µs, cũng vì đo ở tầng cao hơn.

Các ví dụ sau dùng ba giá trị **giả định**: 2 µs cho NVLink, 10 µs cho InfiniBand, 40 µs cho PCIe qua PyTorch.

**Tính tay.** Prompt 2 000 token của Llama 3 8B có $m = 2\,000 \cdot 131\,072$ = 262 MB cache. Qua NDR: $262 / 50$ = 5,24 ms, cộng 10 µs. Qua NVLink: 0,58 ms. Ở cỡ này $\alpha$ không đáng kể, **nếu** đó là một message.

**Nhưng nó không phải một message.** Cache nằm trong các khối (mục 18.1, bài 1). Với khối 64 token, mỗi khối của mỗi lớp là $64 \cdot 131\,072 / 32$ = 256 KiB, và 2 000 token là khoảng 1 000 mảnh rải khắp bộ nhớ. Gửi lần lượt thì tốn $1\,000 \cdot 10$ µs = 10 ms cho riêng $\alpha$, gấp đôi phần của các byte: tổng 15,2 ms thay vì 5,25.

Cách chữa là không chờ: đưa cho card mạng cả danh sách mảnh, để chúng cùng ở trên đường. Khi đó $\alpha$ được trả khoảng một lần, và chỉ còn chi phí nhỏ của mỗi thao tác. Cùng bảng của fabric-lib có hàng đo kiểu này: các trang 64 KiB gửi theo lô đạt 370 Gb/s, còn từng message 64 KiB gửi lẻ chỉ đạt 44. Vậy $k\alpha$ đúng khi mỗi message **phải** chờ message trước, như giữa các lượt của một phép gộp chung ở mục 23.1; khi các message cùng ở trên đường, nó chỉ là cận trên.

:::question transfer-time

## Đường đi, chỗ hẹp và tranh chấp

Một luồng dữ liệu đi qua nhiều liên kết nối tiếp: PCIe, card mạng, dây, card mạng, PCIe. Các byte chảy như nước qua ống, nên tốc độ của cả đường là của liên kết **hẹp nhất**, không phải tổng thời gian qua từng cái. Ngoại lệ là khi một chặng giữ lại toàn bộ rồi mới gửi tiếp, như chép xong vào RAM rồi mới đưa ra mạng: lúc đó thời gian cộng lại, $262/54 + 262/50$ = 10,1 ms thay vì 5,2. Với $\alpha$ của một đường, bài dùng một con số cho cả đường.

Khi **nhiều** luồng chung một liên kết, mỗi luồng được bao nhiêu? Chia đều trên từng liên kết thì phí: một luồng bị chặn ở chỗ khác không dùng hết phần của nó. Mô hình chuẩn là **max-min**: không thể tăng tốc độ của một luồng mà không giảm một luồng có tốc độ bằng hoặc thấp hơn nó. Nó được tính bằng cách rót dần:

1. Cho mọi luồng cùng một tốc độ, tăng dần tới khi một liên kết đầy.
2. Cố định các luồng đi qua liên kết đó.
3. Tiếp tục tăng các luồng còn lại, lặp lại tới khi mọi luồng cố định.

**Tính tay.** Hai máy prefill P1, P2 và hai máy decode D1, D2, mỗi cổng 50 GB/s mỗi chiều. Bốn luồng: P1→D1, P1→D2, và hai luồng P2→D1.

- Tăng đều. Cổng ra của P1 có 2 luồng, đầy ở 25. Cổng vào của D1 có 3 luồng, đầy ở $50/3$ = 16,7: đầy trước.
- Cố định ba luồng vào D1 ở 16,7.
- Còn P1→D2. Cổng ra của P1 còn $50 - 16{,}7$ = 33,3: nó được 33,3.

Chia đều cổng của P1 thành 25 và 25 sẽ bỏ phí 8,3 GB/s, vì luồng tới D1 không dùng nổi 25. Cổng ra của P2 cũng chỉ dùng 33,3 trong 50, và không ai làm gì hơn được: chỗ hẹp nằm ở D1.

:::question max-min-rates

Hai điều rút ra. Thứ nhất, NVSwitch không chặn không có nghĩa là không bao giờ chờ: **cổng của bên nhận** vẫn là một liên kết. Tám máy prefill cùng gửi 262 MB tới một máy decode qua NDR thì mọi luồng xong ở 42 ms thay vì 5,25 (mô hình). Bên decode cần điều phối ai gửi khi nào, hoặc cần nhiều cổng hơn. Thứ hai, max-min là một **lý tưởng**: mạng thật tiến gần tới nó bằng điều khiển tắc nghẽn, chậm hơn và có dao động. Dùng nó để tìm chỗ hẹp, không để hứa một con số.

Khi một luồng bắt đầu hay kết thúc, các tốc độ được tính lại. Đó là hàm `finish_times` của bài tập: giữa hai sự kiện mọi luồng chảy đều, tại sự kiện thì rót lại từ đầu.

## Gửi theo từng lớp

Cách đơn giản là chờ prefill xong rồi gửi cả cache: người dùng chờ thêm trọn $\alpha + m/W_\text{link}$. Nhưng cache của lớp 1 đã xong từ lâu trước khi lớp 32 bắt đầu. Prefill đi qua các lớp theo thứ tự và không sửa lại cache của lớp trước, nên lớp nào xong thì gửi ngay lớp đó.

Gọi $t_c$ là thời gian tính một lớp, $t_x$ là thời gian gửi cache của một lớp (kể cả $\alpha$). Có $L$ lớp bằng nhau và một liên kết gửi lần lượt. Message $l$ chỉ bắt đầu khi lớp $l$ tính xong **và** message $l - 1$ đã đi. Hai trường hợp:

- $t_x \le t_c$: mỗi message đi xong trước khi lớp kế tiếp xong, không có hàng đợi. Message cuối bắt đầu ở $L t_c$ và xong ở $L t_c + t_x$. So với lúc prefill xong, phần trễ còn lại là $t_x$.
- $t_x > t_c$: từ message đầu tiên, bắt đầu ở $t_c$, liên kết không bao giờ rảnh. Tất cả xong ở $t_c + L t_x$, muộn hơn $L t_c$ một khoảng $L t_x - (L - 1) t_c$.

Ở trường hợp đầu, phần trễ giảm $L$ lần so với gửi sau: chỉ lớp cuối là phải chờ. Khi các lớp không bằng nhau, gọi $t_{c,i}$ và $t_{x,i}$ là hai thời gian của lớp $i$. Liên kết bận liên tục từ một lớp $l$ nào đó tới hết, và message $l$ bắt đầu đúng lúc lớp $l$ tính xong. Ta không biết trước $l$, nhưng không $l$ nào cho kết quả muộn hơn thực tế, nên lấy số lớn nhất:

$$t_\text{xong} = \max_{l}\left(\sum_{i \le l} t_{c,i} + \sum_{i \ge l} t_{x,i}\right)$$

**Tính tay** với ba lớp, $t_c$ = 1, 2, 1 và $t_x$ = 1, 3, 1 ms: ba số là $1 + 5$, $3 + 4$ và $4 + 1$, nên cache tới ở 7 ms, trễ 3 ms so với lúc prefill xong ở 4 ms. Lớp 2 là chỗ hẹp. Muốn trễ không quá một mức cho trước thì **mỗi** số trong $\max$ phải không vượt lúc prefill xong cộng mức đó; mỗi $l$ vì thế cho một điều kiện lên băng thông, và bài tập lấy điều kiện chặt nhất.

:::question layerwise-visible

**Băng thông cần để giấu việc chuyển.** Điều kiện là $t_x \le t_c$. Bỏ qua $\alpha$, $P$ token sinh $\kappa P / L$ byte ở mỗi lớp, trong khi mỗi lớp tính trong $2NP / (L \eta_F F)$ giây. Ở đây $\kappa$ là số byte cache mỗi token, $N$ là số tham số, $F$ là FLOP/s lý thuyết của GPU và $\eta_F$ là phần đạt được. $P$ và $L$ triệt tiêu:

$$W_\text{link} \ge \frac{\kappa\, \eta_F F}{2N} = W^*$$

Đây đúng là $W^*$ của mục 18.1, bài 3, nơi nó là băng thông mà từ đó nạp lại rẻ hơn tính lại. Hai câu hỏi là một: tốc độ mà prefill **sinh ra** byte cache. Với Llama 3 8B trên H100, $\eta_F$ = 0,7: 5,7 GB/s; với $\eta_F$ từ 0,5 tới 0,9: 4,1 tới 7,3 GB/s. Đây là dạng làm tròn $2N$; đếm chính xác FLOP của prefill thì các số cao hơn khoảng 15 %, như 6,5 thay cho 5,7.

NDR có 50 GB/s, vẫn thừa khoảng 6 lần trở lên. Prompt dài còn cần ít hơn: FLOP của attention tăng theo $P^2$ (mục 14, bài 3) nên prefill sinh byte chậm lại, và ở 32 000 token chỉ cần 3,7 GB/s.

Bảng dưới là **mô hình**, không phải số đo: H100 giả định $\eta_F$ = 0,7, FLOP của prefill gồm $2NP$ và phần attention, $\alpha$ như trên. Mỗi ô là phần trễ thêm sau prefill, tính bằng ms: gửi sau / gửi theo lớp.

| Prompt | Cache | Prefill | NVLink 450 GB/s | NDR 50 GB/s | Ethernet 25 Gb/s |
|---|---|---|---|---|---|
| 500 | 66 MB | 11,6 ms | 0,15 / 0,01 | 1,32 / 0,05 | 21,0 / 10,0 |
| 2 000 | 262 MB | 47,7 ms | 0,58 / 0,02 | 5,25 / 0,17 | 83,9 / 38,0 |
| 8 000 | 1 049 MB | 209 ms | 2,33 / 0,07 | 21,0 / 0,67 | 336 / 133 |
| 32 000 | 4 194 MB | 1 127 ms | 9,32 / 0,29 | 83,9 / 2,63 | 1 342 / 251 |

Qua NDR, gửi sau tốn 7 tới 11 % thời gian prefill, gửi theo lớp tốn dưới 0,5 %. Với $\eta_F$ = 0,5 hay 0,9 tỉ lệ thứ hai vẫn dưới 0,7 %. Ethernet 25 Gb/s (3,1 GB/s, giả định $\alpha$ = 10 µs) nằm dưới $W^*$ ở mọi dòng, nên gửi theo lớp chỉ giấu được một phần. Phần trăm giấu được không phải tính chất của kỹ thuật; nó là tỉ số giữa $W_\text{link}$ và $W^*$.

:::question when-hidden

**Số đo đã công bố nói gì.** fabric-lib (Bảng 3) đo Qwen3-235B trên H200 với mạng 400 Gb/s mỗi GPU (EFA của AWS, không phải InfiniBand): prompt 4 000 token tính mỗi lớp 2,27 ms và chuyển mỗi lớp 0,66 ms; ở 16 000 token là 9,86 và 1,61. $t_x < t_c$ ở mọi độ dài họ thử, và họ kết luận việc chuyển được phép tính che hết. Splitwise (arXiv 2311.18677) thấy phần không che được gần như không đổi theo độ dài prompt, và với prompt dưới 512 token trên H100 thì họ gửi một lần sau prefill: đồng bộ từng lớp cũng có giá, trong khi cache ngắn thì chẳng có gì nhiều để giấu.

Mô hình của bài bỏ qua hai thứ. Gửi theo lớp đòi biết lúc GPU xong một lớp, khó hơn khi cả forward nằm trong một CUDA graph (mục 20.1). Và card mạng đọc bộ nhớ GPU trong lúc GPU tính; 50 trong 3 350 GB/s là 1,5 %, nhỏ nhưng không phải 0. Ngoài ra, không phải thư viện nào cũng gửi theo lớp: connector NIXL của vLLM 0.35.0 chuyển cache **sau khi** prefill xong, theo cả hai chiều kéo và đẩy.

## Gửi trọng số mới từ bộ huấn luyện RL

Mục 9.3, bài 2 để lại một việc: trong RLHF, engine sinh phản hồi bằng trọng số của bộ huấn luyện, nên sau mỗi vòng trọng số mới phải tới được mọi engine. Cùng mô hình, nhưng $m$ lớn hơn và có nhiều người nhận. Llama 3 8B là 16 GB: 0,32 s qua một cổng NDR.

Với $k$ engine, cổng nào hẹp? Mô hình max-min trả lời, mỗi engine và mỗi GPU huấn luyện có một cổng NDR:

| Số engine | Một GPU huấn luyện gửi cho tất cả | Tám GPU, mỗi cái gửi một phần tám trọng số |
|---|---|---|
| 1 | 0,32 s | 0,32 s |
| 4 | 1,28 s | 0,32 s |
| 16 | 5,12 s | 0,64 s |

Ở cột trái, chỗ hẹp là cổng ra của nguồn. Ở cột phải, chừng nào còn không quá 8 engine thì chỗ hẹp là cổng vào của mỗi engine; quá 8 thì mới là các cổng ra của nguồn: $16 \cdot 16 / (8 \cdot 50)$ = 0,64 s. Bài học không phải "RDMA nhanh hơn", mà là gom mọi trọng số về **một** GPU rồi mới phát thì tạo ra chỗ hẹp. fabric-lib cho mỗi GPU huấn luyện ghi thẳng phần của nó vào các GPU suy luận, và báo 1,3 s cho một mô hình nghìn tỉ tham số với 256 GPU huấn luyện và 128 GPU suy luận. 

Một cách khác là để các bên nhận chuyển tiếp cho nhau, như các phép gộp chung ở mục 23.1.

**Chuyển byte xong chưa phải là xong.** Ba điều có thể hỏng trong im lặng:

- **Đổi giữa một bước.** Một forward đọc lớp đầu ở bản mới và lớp cuối ở bản cũ. Phải dừng giữa hai bước.
- **Cache của trọng số cũ.** KV cache là hàm của token **và** trọng số. Prefix cache tính bằng bản cũ mà còn dùng được thì mỗi lần trúng cache là một phản hồi trộn hai mô hình, không báo lỗi. Phải đưa phiên bản trọng số vào khóa, hoặc xóa cache ở **mọi tầng**: lệnh xóa của vLLM có thể để sót bản nằm trên đĩa (mục 18.1, bài 2).
- **Hỏng giữa chừng.** Tài liệu vLLM 0.35.0 cảnh báo: nếu lần gửi hỏng, mô hình ở trạng thái nạp dở trong khi kiểm tra sức khỏe vẫn trả 200. Phải gửi lại từ đầu trước khi sinh tiếp, và không coi "server còn sống" là "trọng số đúng".

vLLM 0.35.0 làm việc này bằng một chuỗi lời gọi: `pause`, `start_weight_update`, `update_weights`, `finish_weight_update`, `resume`. `pause` có ba chế độ cho các request đang chạy: hủy (mặc định), chờ chạy xong, hoặc giữ lại; và mặc định nó xóa cả KV cache lẫn prefix cache. Nếu giữ lại request rồi chạy tiếp, một phản hồi có phần đầu do bản cũ sinh và phần sau do bản mới; log-prob lưu cho PPO hay GRPO phải là của đúng bản đã sinh từng token (mục 9.3, bài 2).

:::question weight-sync-order

## Bài tập

Bài tập chỉ dùng thư viện chuẩn, và tính mọi thời gian thay vì đo. Phần cần viết trong `interconnect.py`:

- `transfer_time`: $k\alpha + m/W_\text{link}$.
- `max_min_rates`: rót dần, với đường đi là danh sách liên kết.
- `finish_times`: nhiều luồng bắt đầu ở các thời điểm khác nhau, tốc độ tính lại ở mỗi sự kiện.
- `layerwise_finish` và `bandwidth_for_delay`: gửi theo từng lớp với các lớp không bằng nhau, và băng thông nhỏ nhất cho một mức trễ.

Test kiểm tra các ví dụ tính tay của bài, so tốc độ và thời điểm xong với một bản tham chiếu dùng phân số chính xác trên mạng ngẫu nhiên, kiểm tra rằng không liên kết nào quá tải và mỗi luồng có một liên kết đầy mà ở đó không ai nhanh hơn nó, và rằng băng thông tìm được là nhỏ nhất: bớt 0,1 % là trễ quá mức cho phép.

:::exercise kv-transfer

## Tóm tắt

- Quy mọi con số về byte/s một chiều: NVLink của H100 là 450 GB/s, không phải 900; NDR 400 Gb/s là 50 GB/s.
- $t = \alpha + m/W_\text{link}$; dưới $\alpha W_\text{link}$ byte thì số message mới đắt. Đừng gửi lần lượt nghìn mảnh nhỏ.
- Chỗ hẹp nhất quyết định tốc độ, và bên nhận cũng có một cổng. Max-min cho biết ai bị chặn ở đâu.
- Gửi theo từng lớp giấu được việc chuyển khi $W_\text{link} \ge W^*$, tốc độ mà prefill sinh ra cache (mục 18.1, bài 3).
- Trọng số mới: dừng giữa hai bước, xóa hoặc đổi khóa prefix cache, coi lần gửi hỏng là chưa có mô hình. Bài 2 dùng chính mô hình chuyển này để hỏi khi nào nên tách prefill khỏi decode.
