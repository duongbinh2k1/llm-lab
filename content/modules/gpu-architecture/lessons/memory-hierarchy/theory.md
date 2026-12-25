# Phân cấp bộ nhớ GPU và gộp truy cập

Khi decode, mỗi token của một mô hình 8 tỉ tham số phải đọc toàn bộ trọng số, khoảng 16 GB ở BF16. Phép tính trên chừng đó dữ liệu lại rất ít. Tốc độ của nhiều kernel LLM vì vậy không do số bộ nhân quyết định mà do câu hỏi: dữ liệu đang ở đâu, và lấy nó về mất bao lâu? Bài này trả lời hai phần. Phần đầu là các tầng bộ nhớ và băng thông của chúng. Phần sau là một điều ít người biết: một lần đọc 4 byte có thể bắt GPU chuyển 32 byte, và cách bố trí dữ liệu quyết định 28 byte kia có ích hay bỏ đi.

## Bốn tầng

Bài 1 đã nói tới hai tầng nằm trong SM. Đủ bốn tầng, từ gần tới xa:

| Tầng | H100 SXM | RTX 5060 Ti | Ai thấy | Ai quản lý |
|---|---|---|---|---|
| Thanh ghi | 256 KB mỗi SM | 256 KB mỗi SM | một luồng | trình biên dịch |
| L1 và shared memory (chung một mảng) | 256 KB mỗi SM, tối đa 228 KB là shared | 128 KB mỗi SM, tối đa 100 KB là shared | L1: SM; shared: một block | L1: phần cứng; shared: bạn |
| L2 | 50 MiB | 32 MiB | mọi SM | phần cứng |
| Bộ nhớ chính | 80 GB HBM3 | 16 GB GDDR7 | mọi SM, và CPU qua driver | bạn và bộ cấp phát (bài 4) |

Tài liệu của NVIDIA viết KB cho các bộ nhớ trên chip nhưng tính 1 KB = 1 024 byte; mục này giữ cách viết đó. Có hai điều khác với CPU. Thứ nhất, GPU có **nhiều thanh ghi hơn cache L1**: 256 KB so với 128 KB trên RTX 5060 Ti. Chúng chứa trạng thái của mọi warp đang chờ, cái giá của việc giấu độ trễ bằng luồng. Thứ hai, **shared memory** là phần bộ nhớ nhanh mà chương trình tự nạp và tự xóa, trong khi cache của CPU do phần cứng quyết định hoàn toàn.

Cộng cả chip, RTX 5060 Ti có $36 \cdot 256 \text{ KB} = 9$ MiB thanh ghi, 4,5 MiB L1 và 32 MiB L2. H100 có 33 MiB, 33 MiB và 50 MiB. Trọng số 16 GB không vừa ở đâu ngoài bộ nhớ chính, và đó là lý do băng thông của bộ nhớ chính quan trọng tới vậy.

**Độ trễ, đo.** Một luồng duy nhất đi theo một vòng con trỏ ngẫu nhiên: mỗi ô, cách nhau 128 byte, chứa vị trí của ô kế tiếp, nên không đọc trước và không gộp được. Đi hết vòng một lần để nạp cache rồi mới đo. Số chu kỳ mỗi lần đọc trên RTX 5060 Ti, ba lần chạy với ba vòng khác nhau (chênh nhau dưới 1 %):

| Vòng nằm trong | Tầng | Chu kỳ mỗi lần đọc |
|---|---|---|
| shared memory | shared memory | 34 |
| 16–80 KiB | L1 | 44 |
| 160 KiB – 24 MiB | L2 | 341 |
| 48–256 MiB | bộ nhớ chính | 871 |

Ngoài shared memory, độ trễ có đúng ba bậc, và chỗ chuyển bậc cho biết dung lượng. L2 hết ở khoảng 32 MiB, đúng như bảng đầu. L1 bắt đầu hết ở giữa 80 và 96 KiB, sớm hơn 128 KB của mảng chung dù kernel này không dùng shared memory; bài chưa tìm ra phần còn lại dùng vào việc gì.

Liệu một phần độ trễ có đến từ việc dịch địa chỉ (page table và TLB, mục 13.1, bài 1)? Thử giữ nguyên 4 000 ô và chỉ trải chúng ra xa hơn: trong 500 KiB, mỗi lần đọc mất 342 chu kỳ; trên gần 4 GiB, 351. Gần như không đổi, vì 4 000 cache line vẫn vừa trong L2. Thứ quyết định độ trễ ở đây là **số byte khác nhau được chạm tới**, không phải khoảng cách giữa chúng.

So với CPU ở mục 1.1, bài 2, các con số này rất tệ. GPU chấp nhận chúng: L1 của nó chậm hơn L1 của CPU nhiều lần, nhưng bài 1 cho thấy một SM có hàng chục warp để làm việc khác trong lúc chờ.

**Băng thông, đo.** Mọi SM đọc đi đọc lại một vùng, mỗi luồng 16 byte một lần, trung vị của ba lần chạy (chênh nhau dưới 1 %):

| Kích thước vùng | Băng thông đọc |
|---|---|
| 4 MiB | 1,96 TB/s |
| 32 MiB | 2,04 TB/s |
| 48 MiB | 1,82 TB/s |
| 64 MiB | 1,33 TB/s |
| 96 MiB | 0,47 TB/s |
| 256 MiB – 4 GiB | 0,43 TB/s |

L2 nhanh gấp gần 5 lần bộ nhớ chính. Với cache đuổi theo LRU, quét vòng một vùng lớn hơn cache dù chỉ một cache line cũng làm **mọi** lần đọc trượt: line sắp cần luôn là line vừa bị đuổi. Bạn sẽ thấy điều đó trong `lru_misses` của bài tập. Bảng độ trễ có đúng dấu hiệu ấy: vòng 48 MiB, chỉ gấp rưỡi L2, đã chậm như vòng 256 MiB.

Bảng băng thông thì gãy thoải hơn, vùng 48 MiB vẫn đạt 1,82 TB/s. Phép đo này không quét vòng: mỗi lúc chỉ 216 trong 576 block nằm trên GPU, và mỗi lượt chúng đọc một phần khác của vùng. Vì vậy đừng suy ra dung lượng hay cách đuổi của L2 từ bảng này. NVIDIA không công bố cách đuổi, và bài chưa giải thích được vì sao con số ở 48 MiB cao tới vậy.

**L2 giúp LLM ở đâu.** Trọng số thì không: chúng được đọc một lần mỗi bước, theo thứ tự lớp, và khi quay lại lớp đầu thì mọi thứ đã bị đuổi. Dữ liệu trung gian thì có. Vector ẩn của Llama 3 8B cho một prompt 512 token là $512 \cdot 4\,096 \cdot 2$ byte = 4 MiB. Nó được ghi bởi một kernel rồi đọc ngay bởi kernel sau, nên phần lớn những lần đọc đó tới từ L2 với giá của L2. Trong khi đó trọng số của riêng MLP mỗi lớp là 336 MiB, gấp 10 lần L2 của RTX 5060 Ti.

**Bẫy khi đo.** Nếu dùng một vòng 256 MiB nhưng chỉ đi vài nghìn bước, phép đo cho 342 chu kỳ và bạn sẽ kết luận bộ nhớ chính nhanh như L2. Lý do: lượt khởi động đi đúng vài nghìn ô đó và để chúng lại trong L2, nên lượt đo không bao giờ ra tới bộ nhớ chính. Phải đi **hết** vòng, và vòng phải lớn hơn cache. Kiểm tra nhanh nhất là vẽ độ trễ theo kích thước: không thấy bậc thang ở dung lượng đã biết của L2 thì phép đo sai. Bẫy cùng loại xuất hiện khi benchmark KV cache hay prefix caching với một prompt lặp lại.

:::question memory-levels

## Băng thông đến từ đâu

Băng thông của bộ nhớ chính là một phép nhân đơn giản. **Bus** bộ nhớ, đường nối GPU với các chip nhớ, có một số chân dữ liệu, mỗi chân chuyển một số bit mỗi giây:

$$W = \frac{\text{số chân} \times \text{bit/s mỗi chân}}{8}.$$

- **H100**: 5 120 chân, mỗi chân 5,24 Gbit/s: $5\,120 \cdot 5{,}238 \cdot 10^9 / 8 = 3{,}35$ TB/s.
- **RTX 5060 Ti**: 128 chân, mỗi chân 28 Gbit/s: $128 \cdot 28 \cdot 10^9 / 8 = 448$ GB/s.

Hai GPU đi hai đường ngược nhau. **GDDR**, loại DRAM của card đồ họa, đẩy tốc độ mỗi chân lên rất cao, qua dây dẫn trên bo mạch. **HBM** (high bandwidth memory) xếp chồng các chip nhớ ngay cạnh GPU, trên cùng một đế silicon, nên nối được hàng nghìn chân; mỗi chân chậm hơn hơn 5 lần nhưng số chân gấp 40. HBM còn tốn ít năng lượng hơn cho mỗi bit vì dây ngắn. Cái giá là đóng gói phức tạp và đắt, nên nó chỉ có trên GPU trung tâm dữ liệu.

:::question bandwidth-from-pins

:::question hbm-vs-gddr

**Đạt được bao nhiêu.** Con số trên là trần. Trên RTX 5060 Ti, khi có tải tính toán, driver hạ xung nhịp bộ nhớ từ 14 001 xuống 13 801 MHz, tức trần thật sự là 441,6 GB/s. Đo trên 4 GiB, trung vị của ba tiến trình:

| Phép toán | GB/s | So với $W$ = 448 |
|---|---|---|
| Đọc (cộng dồn) | 426 | 95 % |
| Ghi (điền hằng số) | 424 | 95 % |
| Sao chép, tính cả đọc lẫn ghi | 386 | 86 % |

Sao chép chậm hơn, và một lý do là bus dùng chung cho đọc và ghi: mỗi lần đổi chiều là một quãng không chuyển gì.

Lấy một ví dụ: đọc 16 GB trọng số một lần mất $16 / 448 = 35{,}7$ ms theo $W$, nhưng $16 / 426 = 37{,}6$ ms ở tốc độ đọc đo được; trên H100, $W$ cho 4,8 ms. (16 GB không vừa hẳn RTX 5060 Ti cùng KV cache; đây chỉ là phép tính so sánh.) Vậy khi ước lượng thời gian của một kernel giới hạn bởi băng thông (memory-bound), hãy kỳ vọng khoảng 85–95 % của $W$, không phải $W$. Mục 14, bài 2 và mục 17.1, bài 1 dùng con số này.

## Gộp truy cập

Khi một warp chạy lệnh đọc, 32 luồng đưa ra 32 địa chỉ. Phần cứng không gửi 32 yêu cầu. Nó nhìn cả 32 địa chỉ, xem chúng rơi vào những đoạn 32 byte (thẳng hàng theo bội của 32) nào, và gửi **một giao dịch cho mỗi đoạn khác nhau**. Đây là **gộp truy cập** (coalescing), điều mục 1.3, bài 1 đã hứa khi nói về căn lề.

Đọc 32 số FP32 liền nhau là $32 \cdot 4 = 128$ byte. Nếu bắt đầu ở một địa chỉ thẳng hàng, chúng nằm trong 4 đoạn: 4 giao dịch, 128 byte chuyển, 128 byte có ích. Gọi **hiệu suất** là

$$\frac{\text{số byte khác nhau mà warp xin}}{\text{số giao dịch} \times 32}.$$

Bây giờ mỗi luồng đọc cách nhau $s$ số FP32. Với $s = 2$, 32 địa chỉ trải trên 256 byte, chạm 8 đoạn: vẫn 128 byte có ích, nhưng 256 byte được chuyển, hiệu suất 1/2. Mỗi lần gấp đôi $s$ thì hiệu suất giảm nửa, tới $s = 8$: các địa chỉ cách nhau đúng 32 byte, mỗi luồng một đoạn riêng, hiệu suất $4/32 = 1/8$. Từ đó trở đi không thể tệ hơn, vì mỗi luồng chạm nhiều nhất một đoạn. Viết gọn, với bước nhảy $s \ge 1$ số FP32 và bắt đầu thẳng hàng:

$$\text{hiệu suất} = \max\!\left(\frac{1}{s}, \frac{1}{8}\right) \quad \text{với } s \text{ là lũy thừa của 2.}$$

**Đo thử.** Đọc một mảng 4 GiB với bước nhảy $s$, băng thông **có ích** (chỉ tính 4 byte mỗi luồng xin), trung vị của ba lần chạy:

| Bước nhảy (số FP32) | Băng thông có ích (GB/s) | So với $s = 1$ | Công thức |
|---|---|---|---|
| 1 | 413 | 1 | 1 |
| 2 | 213 | 0,52 | 1/2 |
| 4 | 107 | 0,26 | 1/4 |
| 8 | 53,4 | 0,13 | 1/8 |
| 16 | 53,4 | 0,13 | 1/8 |
| 32 | 52,9 | 0,13 | 1/8 |
| 64 | 37,1 | 0,09 | 1/8 |

Công thức đúng tới $s = 32$. Trong lúc đó bus luôn bận: ở $s = 8$ nó vẫn chuyển hơn 400 GB/s, chỉ là 7 trên 8 byte bị bỏ. Dòng cuối thấp hơn dự đoán: ngoài gộp truy cập, việc nhảy xa còn gây chi phí bên trong chip nhớ mà mô hình này không có. Đọc ở vị trí **ngẫu nhiên** còn tệ hơn, 15,6 GB/s có ích, chưa tới 4 % của đọc tuần tự.

:::question stride-efficiency

Ba chi tiết hay bị quên:

- **Căn lề.** 32 số FP32 bắt đầu ở byte 16 trải từ byte 16 tới 143, chạm 5 đoạn thay vì 4: hiệu suất 80 %. `cudaMalloc` trả địa chỉ là bội của 256, nhưng một lát cắt `x[:, 3:]` thì không.
- **Chỉ gộp trong một warp.** Hai warp cùng đọc một địa chỉ là hai giao dịch. Chúng có thể trúng cache, nhưng việc gộp không nhìn qua ranh giới warp. Vì vậy phần tử liền nhau nên thuộc về luồng **cùng warp**: luồng $i$ đọc phần tử $i$, chứ không chia mảng thành các khúc dài cho từng luồng như trên CPU.
- **Luồng đọc trùng.** Cả 32 luồng đọc cùng một địa chỉ thì chỉ một giao dịch và chỉ 4 byte được tính là có ích.

Điểm thứ hai đáng dừng lại, vì nó ngược với trực giác từ CPU. Chia một mảng cho 8 luồng CPU, ta cho mỗi luồng một khúc liền nhau để mỗi lõi có cache line riêng (mục 1.1, bài 2). Trên GPU, 32 luồng của một warp đọc **cùng lúc**; nếu mỗi luồng ở đầu khúc của mình, chúng chạm 32 đoạn khác nhau. Cách đúng là xen kẽ: warp đọc 32 phần tử đầu, rồi 32 phần tử tiếp theo.

:::question transaction-count

## Byte đang bay

Một giao dịch tới bộ nhớ chính mất 871 chu kỳ. Ở khoảng 2,75 GHz, đó là 317 ns. Muốn giữ 448 GB/s trong khi mỗi yêu cầu mất 317 ns, phải có bao nhiêu byte đã được xin nhưng chưa về? Lại là định luật Little của bài 1:

$$\text{byte đang bay} = W \times \text{độ trễ} = 448 \cdot 10^9 \cdot 317 \cdot 10^{-9} \approx 142 \text{ KB},$$

tức khoảng 4 440 giao dịch 32 byte. Chia cho 36 SM là 123 giao dịch mỗi SM. Một warp đọc liền mạch 128 byte tạo ra 4 giao dịch, nên mỗi SM cần khoảng 31 warp cùng đang chờ, hoặc ít warp hơn mà mỗi warp phát vài lần đọc liên tiếp. Đây là lý do thứ hai GPU cần nhiều luồng: không chỉ để giấu độ trễ của phép tính, mà để **lấp đầy bộ nhớ**. Con số này còn là mức tối thiểu, vì độ trễ khi bus đã đầy dài hơn độ trễ của một lần đọc đơn độc.

Hệ quả thực tế: một vòng lặp chỉ có một chuỗi phụ thuộc, như đi theo danh sách liên kết hay duyệt cây, dùng được đúng 32 byte mỗi 317 ns, tức 0,1 GB/s, dù GPU có băng thông 448 GB/s. Cấu trúc dữ liệu cho GPU vì vậy là mảng phẳng và bảng tra, không phải con trỏ.

:::question bytes-in-flight

## Shared memory và tile

Nhân ma trận $n \times n$ cần $n^3$ phép nhân-cộng trên chỉ $3n^2$ số. Mỗi số được dùng $n$ lần, nên nếu giữ được dữ liệu trên chip thì có rất nhiều phép tính cho mỗi byte đọc từ bộ nhớ chính. Nhưng ma trận $4\,096 \times 4\,096$ ở BF16 là 32 MiB, không vừa SM nào.

Lời giải là **tile**, ý của mục 2.1, bài 2: chia ma trận thành khối nhỏ, nạp một khối của mỗi đầu vào vào shared memory, tính xong rồi mới bỏ. Với khối $t \times t$, nạp hai khối tốn $2t^2$ số và cho ra $t^3$ phép nhân-cộng, tức $t/2$ phép cho mỗi số nạp vào. Khối càng lớn càng tốt, và giới hạn là shared memory: hai khối $128 \times 128$ ở BF16 là 64 KiB, vừa trong 100 KB của RTX 5060 Ti; hai khối $256 \times 256$ là 256 KiB thì không vừa cả H100.

FlashAttention (mục 2.6, bài 4) dùng đúng ý này; "SRAM" trong bài đó là shared memory và L1 ở đây. Ma trận điểm $QK^\top$ có $n^2$ phần tử và không bao giờ cần ra khỏi chip: kernel giữ một khối $Q$, đọc từng khối $K, V$, cập nhật softmax dồn rồi bỏ khối điểm đi. Số phép tính không đổi. Số byte qua bộ nhớ chính giảm từ cỡ $n^2$ xuống phần cần để đọc $Q, K, V$. Từ góc nhìn của bài này, đó là tối ưu một tầng bộ nhớ, không phải tối ưu phép tính.

## Bố trí dữ liệu trong LLM

Giả sử mỗi bản ghi có 8 trường FP32 và một kernel chỉ cần một trường. Có hai cách xếp:

- **AoS** (array of structures): 8 trường của bản ghi 0, rồi 8 trường của bản ghi 1. Đọc một trường là bước nhảy 8, hiệu suất 1/8.
- **SoA** (structure of arrays): trường 0 của mọi bản ghi, rồi trường 1 của mọi bản ghi. Đọc một trường là đọc liền mạch, hiệu suất 1.

Nếu kernel cần cả 8 trường thì AoS cũng không bỏ phí byte nào. Quy tắc chung là: **chiều được đọc cùng nhau phải nằm trong cùng**, tức là chiều cuối của tensor. PyTorch lưu theo hàng (mục 3.1, bài 1), nên ý này áp dụng thẳng cho KV cache.

Attention của một head cần, với mỗi vị trí cũ, trọn vector key dài $d_{head}$. Cache dạng $(B, H_{kv}, n, d_{head})$, với $n$ là số token đã có, đặt $d_{head}$ ở trong cùng: 128 số BF16 là 256 byte, đúng 8 giao dịch, không phí. Nếu ai đó đặt chiều $n$ trong cùng, mỗi vị trí mới sẽ phải **ghi** $d_{head}$ số nằm rải rác, mỗi số 2 byte vào một đoạn 32 byte riêng: hiệu suất 1/16. Ngược lại, thêm token mới vào dạng đầu là ghi 256 byte liền nhau cho mỗi head.

Một ví dụ khác là quantization. Trọng số 4 bit gói 64 số vào một đoạn 32 byte, và mỗi nhóm số cần một hệ số scale. Để scale xa trọng số thì mỗi nhóm nhỏ thêm một giao dịch; các định dạng thực tế hoặc dùng nhóm đủ lớn, hoặc đặt scale ngay cạnh nhóm của nó (mục 21.1).

Cũng đừng áp dụng quá tay. Phép `transpose` của PyTorch không chép dữ liệu mà chỉ đổi bước nhảy, và kernel nhân ma trận của NVIDIA (thư viện cuBLAS) xử lý được nhiều bước nhảy vì nó nạp cả tile. Chép tensor để "liền mạch" cũng tốn một lần đọc và một lần ghi. Chỉ chép khi dữ liệu được đọc nhiều lần sau đó, hoặc khi đo thấy có lợi.

:::question coalescing-claims

## Bài tập

Bạn sẽ viết các công cụ đếm byte trong `gpu_memory.py`:

- `warp_transactions` và `coalescing`: số giao dịch 32 byte của một warp và của cả một kernel, kèm hiệu suất.
- `field_addresses`: địa chỉ của một trường trong AoS và SoA, để so hai cách bố trí.
- `lru_misses`: số lần trượt của một cache LRU, để thấy mọi lần đọc đều trượt khi vùng quét dài hơn cache đúng một line.
- `memory_bandwidth` và `transactions_in_flight`: băng thông từ số chân, và số giao dịch phải đang bay.

Test kiểm tra bảng bước nhảy của bài, địa chỉ bắt đầu giữa đoạn, luồng tắt, luồng đọc trùng trong một warp và giữa hai warp, warp cuối thiếu luồng, hai cách bố trí phủ cùng một vùng byte, quét vòng vừa khít và dư một cache line, và so mọi phép đếm với cách đếm từng byte.

:::exercise coalescing-counter

## Tóm tắt

- Bốn tầng cách nhau từng bậc: 34–44 chu kỳ trong SM, 341 ở L2, 871 ở bộ nhớ chính; L2 cho 2 TB/s, bộ nhớ chính 0,43 TB/s trên RTX 5060 Ti.
- Băng thông là số chân nhân tốc độ mỗi chân: 3,35 TB/s cho H100, 448 GB/s cho RTX 5060 Ti. Đọc đạt khoảng 95 %; mục 14, bài 2 biến con số này thành trần của kernel.
- Mỗi warp gửi một giao dịch cho mỗi đoạn 32 byte nó chạm tới. Bước nhảy từ 8 số FP32 trở lên bỏ phí ít nhất 7/8 băng thông.
- Lấp đầy băng thông cần khoảng 4 400 giao dịch đang bay: bộ nhớ cũng cần nhiều luồng, như phép tính ở bài 1.
- Kernel tốt giữ tile trong shared memory và đặt chiều đọc cùng nhau ở trong cùng. Bài 3 xem điều gì xảy ra khi dữ liệu đã nằm trên chip.
