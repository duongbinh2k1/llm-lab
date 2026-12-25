# Nhiều adapter LoRA trong một batch

Một công ty có 200 khách hàng, mỗi khách một bản tinh chỉnh LoRA của cùng mô hình gốc. Phần lớn khách gửi vài request mỗi phút. Cho mỗi khách một GPU là lãng phí 200 lần. Vậy làm sao để các request của nhiều adapter chạy chung một batch, và cái gì giới hạn số adapter?

Nhắc lại từ mục 9.2, bài 2: LoRA thay một ma trận trọng số $W$ bằng $W + sBA$, với $A$ cỡ $r \times d_\text{in}$, $B$ cỡ $d_\text{out} \times r$ và $s$ là hệ số thang. Adapter của request $i$ là $j(i)$, nên bài viết $s_j$, $A_j$, $B_j$. Trong bài này $W$ và $B$ là các ma trận đó, không phải băng thông và cỡ batch. Chữ $\alpha$ của mục 9.2 không dùng ở đây, vì module này đã dùng nó cho độ trễ của liên kết.

## Gộp hay giữ riêng

Có ba cách phục vụ một adapter.

**Gộp.** Tính $W + s_j B_j A_j$ một lần rồi phục vụ như mô hình thường. Không có chi phí nào lúc chạy. Nhưng mỗi adapter thành một mô hình 16 GB riêng, và request của hai adapter không bao giờ chung batch.

**Đổi.** Một bản gốc trên GPU, gộp adapter này vào, chạy, tách ra, gộp adapter khác. Mỗi lúc chỉ một adapter được chạy, và mỗi lần đổi phải ghi lại toàn bộ trọng số. Ở BF16, gộp rồi tách nhiều lần còn tích lũy sai số làm tròn (mục 9.2, bài 2).

**Giữ riêng.** Một bản gốc dùng chung, mọi $A_j$, $B_j$ nằm cạnh nó, mỗi hàng của batch cộng phần của adapter mình. Đây là **multi-LoRA serving**, và là chủ đề của bài.

Cách ba hợp lý vì adapter rất nhỏ. **Tính tay** cho Llama 3 8B, $r$ = 16, trên mọi lớp tuyến tính của các khối. Một lớp cỡ $d_\text{out} \times d_\text{in}$ có $r(d_\text{in} + d_\text{out})$ tham số.

| Lớp | $d_\text{in} + d_\text{out}$ | Số lớp mỗi khối | Cộng |
|---|---|---|---|
| Q và O | 8 192 | 2 | 16 384 |
| K và V | 5 120 | 2 | 10 240 |
| Ba lớp của MLP | 18 432 | 3 | 55 296 |

Tổng 81 920 mỗi khối. Nhân 16 và 32 khối: 41,9 triệu tham số, **83,9 MB** ở BF16. Đó là 0,52 % của 16 GB. Hai trăm adapter chiếm 16,8 GB, vừa trong RAM của một server; hai trăm mô hình đã gộp chiếm 3,2 TB.

Khi chỉ có một adapter, hoặc một adapter nhận gần hết lưu lượng, thì gộp vẫn đúng: nó đơn giản hơn và không tốn gì mỗi bước.

:::question adapter-bytes

:::question merge-or-not

## Một batch, mỗi hàng một adapter

Hàng $i$ của batch cần

$$y_i = x_i W^\top + s_{j(i)}\, \big(x_i A_{j(i)}^\top\big) B_{j(i)}^\top$$

Hạng đầu là một phép nhân ma trận chung cho cả batch, như mọi khi. Hạng sau khác nhau theo hàng. Thứ tự nhân trong ngoặc quan trọng: $x A^\top$ trước cho một vector dài $r$, rồi mới nhân $B^\top$ (mục 2.1, bài 4). Tính $BA$ trước là dựng lại một ma trận to bằng $W$ cho mỗi adapter.

**Cách 1: lặp theo adapter.** Với mỗi adapter có mặt, lấy các hàng của nó, làm hai phép nhân nhỏ, cộng vào chỗ cũ. Đúng và dễ hiểu. Nhưng số lệnh gọi lên GPU tăng theo số adapter: Llama 3 8B có 224 lớp tuyến tính, nên 32 adapter là hơn 7 000 lượt lặp mỗi bước.

**Cách 2: xếp chồng.** Cấp sẵn hai tensor cho mỗi lớp: $A$ cỡ (số slot, $r_\text{max}$, $d_\text{in}$) và $B$ cỡ (số slot, $d_\text{out}$, $r_\text{max}$). Mỗi adapter đang dùng chiếm một **slot**. Từ `slot_ids` của batch, gom ra $A$ và $B$ của từng hàng, rồi làm hai phép nhân theo batch. Số lệnh gọi không đổi dù có bao nhiêu adapter.

**Tính tay.** Lấy một lớp $d_\text{in} = d_\text{out} = 2$ với $W$ là ma trận đơn vị, và slot rank 2:

- slot 0 giữ adapter rank 1: $A = [1\ \ 1]$, $B = [1\ \ 0]^\top$, $s = 0{,}5$;
- slot 1 giữ adapter rank 2: $A$ là ma trận đơn vị, $B = \begin{bmatrix}0&1\\1&0\end{bmatrix}$, $s = 1$.

Batch có ba hàng, cùng $x = [2\ \ 4]$, với `slot_ids` là 0, 1 và −1 (không dùng adapter).

- Hàng một: $xA^\top$ là $2 + 4 = 6$, và ô rank thứ hai đã độn nên là 0. Nhân $B^\top$ rồi $s$: $0{,}5 \cdot [6\ \ 0] = [3\ \ 0]$. Cộng $xW^\top$: $[5\ \ 4]$.
- Hàng hai: $xA^\top = [2\ \ 4]$, nhân $B^\top$ thành $[4\ \ 2]$. Cộng: $[6\ \ 6]$.
- Hàng ba: chỉ $xW^\top = [2\ \ 4]$.

Ba câu trả lời khác nhau từ cùng một đầu vào và cùng một $W$, trong một lượt tính. Đáp án đúng của mỗi hàng luôn kiểm tra được bằng cách gộp: $x(W + s_jB_jA_j)^\top$. Test của bài tập kiểm tra bạn theo cách đó.

Ba chi tiết làm cách này đúng:

- **Rank khác nhau.** Adapter rank 8 trong slot rank 16 chiếm 8 hàng đầu, phần còn lại là 0. Hàng 0 của $A$ nhân với gì cũng ra 0, nên kết quả không đổi.
- **Dùng lại slot.** Nạp adapter rank 4 vào slot vừa chứa rank 16 mà không xóa thì 12 hàng cũ của **cả** $A$ và $B$ còn đó, và request mới nhận thêm một phần adapter của khách khác. vLLM 0.35.0 đặt slot về 0 trước mỗi lần nạp.
- **Hàng không dùng adapter.** Trong batch có cả request cho mô hình gốc. Quy ước chỉ số −1 rất nguy hiểm: trong Python và PyTorch, `a[-1]` là slot **cuối cùng**, không phải lỗi. Phải che các hàng đó.

Hệ số $s_j$ nhân sẵn vào $B$ lúc nạp, để lúc chạy không phải mang nó theo.

:::note
Hai tensor lớn được cấp một lần và ghi đè tại chỗ, nên địa chỉ không đổi. Điều đó cần cho CUDA graph (mục 20.1, bài 2), vốn ghi lại địa chỉ của mọi tensor.
:::

## Chi phí: FLOP theo hàng, byte theo adapter

**FLOP.** Mỗi token đi qua adapter của mình thêm $2r(d_\text{in} + d_\text{out})$ FLOP mỗi lớp, tổng $2 \cdot 41{,}9$ triệu = 84 triệu, so với 16 tỉ của mô hình gốc: **0,5 %**. Con số này không phụ thuộc vào việc batch có 1 hay 32 adapter.

**Byte.** Một bước decode đọc trọng số một lần cho cả batch; đó là lý do batch rẻ (mục 14, bài 3). Trọng số của adapter thì chỉ chia được cho các request **cùng** adapter. Với $k$ adapter **khác nhau** trong batch, một kernel tốt đọc thêm $k \cdot 83{,}9$ MB. Với $k$ = 32 là 2,68 GB, **16,8 %** của 16 GB.

Decode bị giới hạn bởi băng thông, nên con số thứ hai mới là chi phí thật. H100 giả định của bài 2 đọc được 80 % của 3,35 TB/s, tức 2,68 TB/s, nên 2,68 GB thêm 1,0 ms vào mỗi bước. Prefill thì ngược lại: một prompt 2 000 token đi qua một adapter, FLOP tăng 0,5 % và byte không đáng kể.

:::question distinct-bytes

**Độn rank tốn cả hai.** Nếu `max_lora_rank` là 64 mà adapter thật là 16 thì mỗi slot to gấp bốn, phần lớn là số 0, và kernel vẫn đọc và nhân chúng. Bộ nhớ cũng vậy: 32 slot rank 64 của Llama 3 8B là 10,7 GB, bằng chỗ của **81 920 token KV cache**. Đặt tham số này bằng rank lớn nhất bạn thật sự có.

**Đo.** RTX 5060 Ti, PyTorch 2.16.0, BF16, driver 616.92, WSL2. Phép đo gồm mọi lớp tuyến tính của một mô hình cỡ Llama 3.2 3B (không có attention, trọng số ngẫu nhiên), 32 hàng, mỗi hàng một token như một bước decode. Adapter rank 16, 48,6 MB. Bốn lần làm nóng, rồi trung vị của 25 lần có `synchronize`; mỗi ô ghi hai lượt chạy. Mô hình gốc không adapter: 15,3 ms.

| Số adapter khác nhau | Lặp | Xếp chồng, slot rank 16 | Xếp chồng, slot rank 64 |
|---|---|---|---|
| 1 | 20,1 / 20,2 ms | 27,4 / 26,5 ms | 34,8 / 35,7 ms |
| 2 | 30,5 / 34,6 | 26,2 / 26,9 | 35,4 / 35,3 |
| 4 | 57,3 / 52,1 | 25,9 / 27,1 | 35,9 / 36,0 |
| 8 | 96,7 / 102 | 25,0 / 26,1 | 37,2 / 37,2 |
| 16 | 202 / 207 | 25,9 / 25,6 | 39,8 / 39,9 |
| 32 | 387 / 454 | 26,6 / 26,7 | 48,5 / 48,6 |

Bảng cho thấy ba điều.

*Vòng lặp* thắng khi chỉ có một adapter, rồi tăng khoảng 12 tới 14 ms cho mỗi adapter thêm vào. Tổng số hàng luôn là 32, nên số phép tính gần như không đổi, và 48,6 MB chỉ cần khoảng 0,1 ms để đọc. Với adapter rank 64, nặng gấp bốn, vòng lặp cũng chỉ chậm tương đương (403 / 440 ms ở 32 adapter). Vậy phần tăng là chi phí của các **lệnh gọi**, không phải của phép tính hay của byte.

*Xếp chồng* gần như phẳng, nhưng đắt hơn dự đoán. Một kernel đọc tại chỗ 32 adapter cần thêm $32 \cdot 48{,}6$ MB = 1,56 GB, so với 5,64 GB của các lớp gốc: 28 %, khoảng 4 ms. Ta đo được 11 ms, kể cả khi chỉ có một adapter. Đường này có hai phần thừa có thể kể ra: `a[ids]` **chép** $A$ và $B$ cho từng hàng, dù cả 32 hàng dùng chung một adapter, và mỗi lớp trong 196 lớp phải gửi thêm vài kernel.

Phép đo không tách được hai phần đó. Đếm byte một mình thì không khớp: nếu mọi bản chép được ghi ra rồi đọc lại từ bộ nhớ GPU, ở tốc độ 368 GB/s mà mô hình gốc đạt được, slot rank 64 phải chậm hơn mô hình gốc khoảng 50 ms, còn ta đo được 20 tới 33.

*Slot rank 64* làm mọi ô chậm thêm 7 tới 22 ms mà kết quả giống hệt. Từ 1 lên 32 adapter, cột này tăng khoảng 13 ms, cỡ thời gian đọc thêm 6 GB (13 tới 16 ms). Nhưng phép tính ấy cũng dự đoán 3 tới 4 ms cho cột rank 16, mà cột đó không tăng. Vậy chi phí của cách xếp chồng nằm ở đâu là câu hỏi còn mở; muốn trả lời thì phải profile (mục 14, bài 4).

Phép đo này cũng có giới hạn. Nó bỏ qua attention và việc đọc KV cache, là phần không đổi khi có adapter, nên tỉ lệ tăng trên cả bước nhỏ hơn trong bảng. Và nó dùng PyTorch chạy eager; một CUDA graph sẽ làm mỗi lệnh gọi rẻ hơn, nhưng danh sách adapter đổi ở mỗi bước nên không ghi sẵn vòng lặp được.

Vì vậy các engine viết kernel riêng. Punica (arXiv 2310.18547) đưa ra kernel gom $A$ và $B$ theo từng đoạn hàng cùng adapter, không chép, và báo chỉ thêm khoảng 2 ms cho mỗi token. vLLM 0.35.0 dùng cùng ý tưởng. Bài tập làm cách xếp chồng; phần chép là thứ một kernel viết bằng Triton (mục 16) bỏ được.

## Cache adapter

Slot có hạn, adapter thì nhiều. Vậy bộ nhớ GPU là một **cache** của RAM, và RAM là cache của đĩa. Nạp một adapter 83,9 MB từ RAM lên GPU mất 1,6 ms qua PCIe 5.0 x16 (54 GB/s, bài 1), hay 6,2 ms ở 13,5 GB/s của máy khóa học. Đó là khi chép **một** lần. Adapter có 448 tensor, và 448 lần chép có chờ thì riêng $\alpha$ = 40 µs đã là 18 ms (bài 1): hãy xếp chúng liền nhau trong RAM, hoặc chép không chờ. Từ đĩa hay mạng thì lâu hơn nhiều.

Vì vậy có ba tầng, và mỗi tầng trả lời một câu hỏi khác. Slot trên GPU: adapter nào **chạy** được ở bước này. RAM: adapter nào vào slot được mà gần như không ai thấy. Đĩa: adapter nào tồn tại. vLLM đặt tầng một bằng `max_loras` và tầng hai bằng `max_cpu_loras`.

Nạp không cần chặn GPU. Bản chép chạy trên copy engine, song song với việc tính (mục 13.1, bài 2), nên bộ lập lịch có thể bắt đầu nạp khi request còn trong hàng đợi, và cho request vào batch ở bước mà bản chép đã xong. Với bước decode khoảng 10 ms, 1,6 ms là vô hình. Điều phải tránh là đọc từ **đĩa** trên luồng của bộ lập lịch: 83,9 MB ở 2 GB/s là 42 ms, và cả batch đứng lại chờ một khách.

Đuổi cái nào khi hết slot? LRU, như prefix cache ở mục 18.1, bài 2, với một luật thêm: adapter của một request **đang chạy** bị **ghim**. Request đó sẽ cần adapter ở mọi bước còn lại; đuổi nó là nạp lại ngay bước sau. Một adapter hết ghim khi request cuối cùng dùng nó kết thúc, và lúc đó nó là ứng viên bị đuổi sau cùng.

**Tính tay** với hai slot. Request của a và b tới, chiếm slot 0 và 1. Request của b xong: b hết ghim nhưng vẫn nằm đó. Request của c tới: slot nào? Slot 1, dù a đã vào trước b, vì a đang bị ghim. Giờ một request của b quay lại. Không còn slot nào không ghim, nên nó phải chờ, cho tới khi a hoặc c xong. Ở đây không luật đuổi nào giúp được: ba adapter đang có việc mà chỉ có hai slot.

:::question pinned-evict

**Bộ lập lịch phải biết về slot.** Batch không được dùng nhiều adapter khác nhau hơn số slot. Khi request đầu hàng đợi cần một adapter mới mà không còn slot trống nào, có hai lựa chọn:

- **chặn**: dừng ở đó, giữ đúng thứ tự tới;
- **bỏ qua**: để nó chờ, xét request sau, có thể adapter của nó đã ở trên GPU.

vLLM bỏ qua. Mô phỏng cho thấy vì sao. 200 adapter có độ phổ biến theo luật Zipf (adapter thứ $m$ nhận phần tỉ lệ với $1/m$), 16 request/s, mỗi request chạy trung bình 3 s, tối đa 64 chỗ, trung vị của ba seed, 20 phút mô phỏng:

| Slot | Trúng cache, bỏ qua | Chờ p50 / p99, bỏ qua | Chờ p50, chặn |
|---|---|---|---|
| 8 | 91 % | 59 / 134 s | 2 364 s |
| 16 | 79 % | 9,7 / 30 s | 692 s |
| 24 | 65 % | 0,8 / 8,0 s | 169 s |
| 32 | 58 % | 0 / 1,2 s | 0 s |
| 48 | 66 % | 0 / 0,03 s | 0 s |
| 64 | 73 % | 0 / 0,03 s | 0 s |

Hai điều đáng chú ý.

**Một hàng đợi dài không phải vì hết chỗ.** Trung bình cần 48 trong 64 chỗ, nên GPU đủ sức. Nhưng 48 request theo phân phối này dùng khoảng 29 adapter khác nhau cùng lúc. Dưới 29 slot, hệ thống bị nghẽn ở **slot**; với luật chặn, một request hiếm đứng đầu hàng giữ cả hàng lại trong khi chỗ trống nằm không, và hàng đợi dài mãi.

**Tỉ lệ trúng cao nhất ở cấu hình tệ nhất.** Với 8 slot, tỉ lệ trúng là 91 %, vì bộ lập lịch gần như chỉ nhận request của adapter đã có sẵn, và những request khác chờ một phút. Tỉ lệ trúng ở đây đo sự **thiên vị**, không đo chất lượng phục vụ. Hãy theo dõi thời gian chờ theo từng adapter.

Đó cũng là mặt trái của "bỏ qua": adapter hiếm có thể chờ mãi khi adapter phổ biến luôn có request mới. S-LoRA (arXiv 2311.03285v3) thử đi xa hơn, cố ý gom request cùng adapter, và ghi nhận nó có thể làm hại độ trễ trung bình và sự công bằng. Cách chữa là **hạn kiên nhẫn** của mục 19.1, bài 4: trong hạn thì người sau được vượt, quá hạn thì request đó được giữ slot trống kế tiếp.

:::question skip-or-block

**Slot lấy từ đâu ra?** Từ cùng vùng nhớ với KV cache. 32 slot rank 16 là 2,68 GB, tức 20 480 token cache không còn chỗ. S-LoRA để adapter và KV cache dùng chung một kho trang, nên tỉ lệ tự đổi theo tải; vLLM tách hai vùng, và bạn chọn `max_loras` lúc khởi động. Mặc định của nó là 1 adapter mỗi batch, rank tối đa 16, nên hãy kiểm tra cả hai trước khi kết luận multi-LoRA chậm.

**Bản gốc nào?** Mọi adapter trên một engine dùng chung một bản gốc, kể cả dtype của nó. Mục 9.2, bài 2 đo được loss tăng 0,025–0,03 bit khi đổi bản gốc, theo cả hai chiều; số đo đó hợp với cách hiểu rằng adapter học luôn phần bù cho sai số của đúng bản gốc nó thấy. Vậy nếu nửa số khách huấn luyện bằng QLoRA trên NF4 và nửa kia trên BF16, thì chọn bản gốc nào cũng làm một nửa kém đi. Hãy quy định bản gốc **trước khi** huấn luyện adapter, và đánh giá lại adapter trên bản sẽ phục vụ.

## Danh tính của adapter

Adapter sửa cả $K$ và $V$, nên KV cache của cùng một prompt **khác nhau** theo adapter. Mục 18.1, bài 2 đã đưa tên adapter vào gốc của chuỗi hash; đây là lý do. Nếu khóa chỉ có token, request của khách B sẽ trúng cache mà adapter của khách A sinh ra. Không có lỗi nào được báo. Câu trả lời chỉ hơi lạ, và theo một cách không ai lặp lại được, vì nó phụ thuộc vào ai tới trước.

Vậy khóa phải gồm danh tính của adapter. vLLM 0.35.0 đưa **tên và đường dẫn** của adapter vào hash của mỗi khối. Request không dùng adapter không thêm gì, nên chúng vẫn chia sẻ cache với nhau.

Tên và đường dẫn có đủ không? Chỉ khi trọng số đứng sau chúng không đổi. Trong huấn luyện RL, adapter được cập nhật sau mỗi vòng, và người ta hay nạp bản mới đè lên cùng một tên. Khóa không đổi, trọng số thì đổi, và cache cũ vẫn trúng. Đây là lỗi "cache của trọng số cũ" ở bài 1, thu nhỏ. Hai cách chữa: đặt **phiên bản** vào tên (`khach-a@17`), hoặc xóa prefix cache ở mọi tầng mỗi lần nạp đè. Cách đầu tốt hơn: nó đúng cả khi vẫn còn request đang chạy bằng bản cũ.

Danh tính cũng cần ở mọi chỗ khác nhận cache: khi tách prefill và decode (bài 2), P và D phải nạp **cùng phiên bản** adapter.

:::question cache-key

## Bài tập

Bài tập dùng PyTorch trên CPU, ở FP64 để so với kết quả tham chiếu. Phần cần viết trong `multi_lora.py`:

- `adapter_bytes`: kích thước một adapter.
- `AdapterSlots.load`: nạp vào slot có độn, từ chối adapter không vừa mà không làm hỏng slot.
- `loop_forward` và `batched_forward`: hai cách tính, bản sau không có vòng lặp.
- `AdapterCache`: `acquire` và `release` với LRU và ghim.
- `admit`: chọn request vào batch, bỏ qua thay vì chặn.

Test kiểm tra rằng mỗi hàng của batch bằng kết quả khi gộp adapter của nó vào trọng số rồi chạy một mình, với rank lẫn lộn, slot dùng lại và hàng không có adapter; rằng số phép toán của `batched_forward` không tăng theo số adapter; rằng cache khớp với một mô hình đơn giản trên 3 000 thao tác ngẫu nhiên; và rằng một request quá giới hạn không chặn những request sau nó.

:::exercise multi-lora

## Tóm tắt

- Adapter rank 16 của Llama 3 8B là 83,9 MB, nên giữ riêng nhiều adapter trên một bản gốc rẻ hơn gộp (mục 9.2, bài 2), trừ khi chỉ có một.
- FLOP thêm 0,5 % dù trộn thế nào; byte tăng theo số adapter **khác nhau** trong batch, và decode trả bằng byte.
- Lặp theo adapter chậm vì số lệnh gọi; xếp chồng thì phẳng nhưng bản đơn giản chép dữ liệu. Đặt `max_lora_rank` vừa đủ.
- Ghim adapter đang chạy, đuổi LRU phần còn lại, bỏ qua thay vì chặn, và theo dõi thời gian chờ thay vì tỉ lệ trúng.
- Khóa prefix cache phải có danh tính và phiên bản của adapter (mục 18.1, bài 2).
