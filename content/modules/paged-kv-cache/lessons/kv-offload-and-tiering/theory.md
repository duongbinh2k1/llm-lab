# Nạp lại hay tính lại: KV cache nhiều tầng

Bài trước cho thấy tỉ lệ trúng phụ thuộc trước hết vào dung lượng, mà bộ nhớ GPU thì ít. RAM của máy chủ và SSD lớn hơn hàng chục lần. Vậy thay vì vứt một khối bị đuổi, ta chép nó ra ngoài, rồi nạp lại khi cần. Nhưng cache luôn có thể **tính lại** từ token, và GPU tính rất nhanh. Bài này tìm ranh giới giữa hai cách: đường truyền nhanh cỡ nào thì nạp lại thắng, nạp bao nhiêu là vừa, và phải giữ những gì khi có nhiều tầng.

Cùng một câu hỏi quay lại ở hai chỗ khác: bộ lập lịch phải thu hồi một chuỗi đang chạy (mục 19.1), và prefill với decode nằm ở hai máy (mục 22.1).

## Hai con đường tới cùng một cache

Một prompt có $n$ token đầu mà KV của chúng đang nằm ngoài GPU.

**Nạp lại** đọc $\kappa n$ byte qua một đường truyền có băng thông $W_\text{link}$ và độ trễ $\alpha$ mỗi lần chép:

$$t_\text{nạp} = \alpha + \frac{\kappa n}{W_\text{link}} .$$

$\kappa$ là số byte cache của một token (mục 8.3–8.6, bài 5): 131 072 byte với Llama 3 8B ở BF16. Trên máy của bạn, mục 13.1, bài 2 đo được 13,5 GB/s từ bộ nhớ pinned lên RTX 5060 Ti, $\alpha = 40$ µs với một lần chép PyTorch chờ xong. Bộ nhớ pageable chậm hơn và dao động, khoảng 5–10 GB/s tùy buổi đo.

:::question reload-time

**Tính lại** là một bước prefill. Mỗi token cần khoảng $2N$ FLOP cho các lớp tuyến tính, với $N$ là số tham số. GPU có tốc độ tính đỉnh $F$ và đạt được một phần $\eta_F$ của nó. Khi $n$ đủ lớn để bước này bị giới hạn bởi tính toán:

$$t_\text{tính} \approx \frac{2N n}{\eta_F F} .$$

Mục 17.1, bài 1 cho dạng đầy đủ: thêm thời gian cố định $t_0$, thời gian đọc cache, và một mức sàn là thời gian đọc $S$ byte trọng số, $S / (\eta_W W)$, với $W$ là băng thông bộ nhớ của GPU và $\eta_W$ là phần đạt được. Ta sẽ cần chúng ở phần sau. Mọi con số H100 trong bài này là **ước lượng** từ mô hình đó với bộ hằng số giả định $t_0 = 2$ ms, $\eta_F = 0{,}7$, $\eta_W = 0{,}8$; không con số nào đo trên H100.

## Băng thông hòa vốn

Bỏ qua $\alpha$ và các phần cố định, cả hai thời gian đều **tỉ lệ với $n$**. Đặt chúng bằng nhau, $n$ biến mất:

$$\frac{\kappa n}{W^*} = \frac{2N n}{\eta_F F} \quad\Longrightarrow\quad W^* = \frac{\kappa\, \eta_F F}{2N} .$$

Đường truyền nhanh hơn $W^*$ thì nạp lại thắng, chậm hơn thì tính lại thắng, dù tiền tố dài hay ngắn. Cách nhớ: $\eta_F F / 2N$ là số token GPU prefill được mỗi giây, nhân $\kappa$ là số byte cache nó **sản xuất** mỗi giây. Đường truyền chỉ đáng dùng nếu giao cache nhanh hơn GPU sản xuất.

Llama 3 8B trên H100 ($F = 989{,}5$ TFLOP/s ở BF16): $W^* = 131\,072 \cdot 0{,}7 \cdot 989{,}5 \cdot 10^{12} / (16 \cdot 10^9) = 5{,}7$ GB/s. Đây là ước lượng với $N$ làm tròn; đếm chính xác như mục 14, bài 3 (bỏ embedding và lớp ra, $N_\text{body} = 6{,}98$ tỉ) thì ngưỡng là 6,5 GB/s. PCIe 5.0 x16, ngoại suy khoảng 54 GB/s, nhanh gấp chín lần. Một SSD đọc 7 GB/s chỉ vừa qua ngưỡng. Mạng 10 Gbit/s, tức 1,25 GB/s, thì không.

Ba điều công thức nói về **loại** mô hình và phần cứng:

- **Mô hình lớn dễ nạp lại hơn.** 70B có $\kappa = 320$ KiB, gấp 2,5 lần 8B, nhưng $N$ gấp gần chín lần. $W^*$ của nó trên cùng một GPU (chỉ để so, vì 70B ở BF16 không vừa một H100) khoảng 1,6 GB/s.
- **Cache gọn dễ nạp lại hơn.** GQA, MLA hay quantization của cache đều giảm $\kappa$, nên giảm $W^*$ đúng bấy nhiêu lần. CacheGen (Liu và cộng sự, 2024) nén cache khi gửi, nhỏ hơn 3,5–4,3 lần so với quantization thông thường, và rơi về gửi văn bản cho máy kia tính lại khi mạng quá chậm. Nó chọn cho từng khúc, sao cho độ trễ dự kiến còn trong SLO.
- **GPU nhanh hơn làm nạp lại khó hơn.** $F$ tăng mà đường truyền đứng yên thì $W^*$ tăng.

:::question break-even-bandwidth

**Attention kéo ngưỡng xuống khi prompt dài.** $2N$ chưa tính các phép nhân query với key. Theo mục 14, bài 3, một prefill $P$ token thêm $2 L H d_{head} P(P+1)$ FLOP, với $L$ lớp và $H$ head. Phần này tăng theo $P^2$ trong khi số byte phải nạp chỉ tăng theo $P$. Cùng mô hình và hằng số, $W^*$ tính cả phần này:

| $n$ (token) | $\eta_F = 0{,}5$ | $\eta_F = 0{,}7$ | $\eta_F = 0{,}9$ |
|---|---|---|---|
| 1 024 | 4,0 GB/s | 5,6 GB/s | 7,2 GB/s |
| 8 192 | 3,6 | 5,0 | 6,4 |
| 32 768 | 2,6 | 3,7 | 4,8 |
| 131 072 | 1,3 | 1,8 | 2,3 |

Đọc theo hàng để thấy độ nhạy với $\eta_F$: SSD 7 GB/s thắng ở gần mọi ô nhưng thua sát ở 1 024 token khi $\eta_F = 0{,}9$. Bảng dùng $N$ làm tròn; đếm chính xác thì các ô cao hơn 4–14 %, và SSD đó thua sát cả ở 8 192 token khi $\eta_F = 0{,}9$. Khi kết luận phụ thuộc vào một hiệu suất bạn chưa đo, hãy đo nó. RAM qua PCIe thì thắng ở mọi ô với biên rộng.

Ngưỡng này là **một chiều**: cache đã nằm sẵn bên ngoài. Nếu phải chép ra rồi mới chép vào, như khi thu hồi một chuỗi, đường truyền phải nhanh gấp đôi; mục 19.1, bài 2 tính trường hợp đó. Và $\alpha$ phá vỡ sự độc lập với $n$ khi tiền tố ngắn: nếu $t_\text{tính} \le \alpha$ thì không băng thông nào đủ.

## Đo trên một GPU thật

Lấy một mô hình có hình dạng của Llama 3.2 3B (28 lớp, $\kappa = 114\,688$ byte mỗi token ở BF16), trọng số ngẫu nhiên, trên RTX 5060 Ti. So hai đường tới cùng trạng thái "có cache của $n$ token và logits của token kế tiếp":

- **Tính hết**: một bước prefill $n + 1$ token.
- **Nạp**: chép $n$ token cache từ bộ nhớ pinned trong **một** lần chép, xếp về đúng chỗ trên GPU, rồi chạy **bước cuối** cho một token.

Cột "nạp từng mảnh" chép riêng K và V của từng khối 64 token ở từng lớp. Trung vị 12 lần đo xen kẽ sau 3 lần làm nóng, đơn vị ms, trong ngoặc là nhỏ nhất–lớn nhất; torch 2.16.0, WSL2:

| $n$ | Tính hết | Nạp một lần | Bước cuối | Nạp từng mảnh |
|---|---|---|---|---|
| 64 | 25,7 (23,9–30,1) | 0,70 (0,68–0,83) | 20,4 (20,0–25,5) | 5,7 (4,7–7,3) |
| 256 | 47,9 (47,2–48,6) | 2,7 (2,6–2,9) | 21,8 (20,7–32,1) | 23,2 (19,3–26,5) |
| 1 024 | 149 (148–149) | 10,1 (10,0–10,3) | 22,3 (21,3–26,5) | 97 (85–109) |
| 4 096 | 631 (629–638) | 39,4 (39,2–40,0) | 27,7 (27,0–30,9) | 549 (432–680) |
| 8 192 | 1 412 (1 410–1 417) | 78,4 (78,3–79,0) | 35,9 (35,5–37,0) | không đo |

**Nạp lại thắng ở mọi độ dài**, nhưng mức thắng thay đổi nhiều. Ở 8 192 token là 114 ms so với 1 412 ms, gấp 12 lần. Ở 64 token chỉ là 21,1 so với 25,7 ms, vì bước cuối chiếm gần hết thời gian ở cả hai đường.

**$W^*$ dự đoán đúng cỡ.** Mục 17.1, bài 1 khớp được $\eta_F = 0{,}81$ cho mô hình này với số tham số đếm chính xác như mục 14, bài 3: bỏ bảng embedding, còn $N_\text{body} = 2{,}82$ tỉ chứ không phải 3,2. Phải dùng đúng số đó cùng với $\eta_F$ của nó. Với $F = 47{,}4$ TFLOP/s, công thức cho 0,78 GB/s, và 0,62 GB/s ở 8 192 token nếu tính cả attention.

Đo trực tiếp, số byte cache chia thời gian tính hết là 0,79 GB/s ở 1 024 token và 0,67 GB/s ở 8 192 token. GPU này yếu hơn H100 nhiều, nên ngưỡng của nó thấp đến mức một SSD 2 GB/s cũng vượt qua. Tiền tố ngắn cho số đo thấp hơn, 0,61 GB/s ở 256 token, vì phần cố định của bước cũng nằm trong thời gian tính.

**Cách chép quyết định gần như tất cả.** Nạp từng mảnh ở 4 096 token gồm 3 584 lần chép, lâu gấp 14 lần một lần chép lớn, và gần bằng tính lại. Mỗi lần chép có giá cố định, và ở đây đích của mỗi mảnh cũng không liền nhau. Vì vậy khối nằm ngoài GPU nên được xếp sao cho mọi lớp của một khối liền nhau, và nhiều khối đi chung một lần chép.

## Nạp bao nhiêu là vừa

Đến đây ta so "nạp hết" với "tính hết". Nhưng có thể nạp $k$ khối đầu rồi tính phần còn lại. Luôn phải tính ít nhất token cuối, tức luôn có **một bước chạy qua mô hình**, và bước đó có giá cố định: nó đọc toàn bộ trọng số dù chỉ xử lý một token.

Trong mô hình của mục 17.1, phần tuyến tính của bước với $x$ token mới tốn $\max(2Nx/(\eta_F F),\ S/(\eta_W W))$. Hai vế bằng nhau ở **điểm gãy**

$$x^* = \frac{\eta_F}{\eta_W} \cdot \frac{S F}{2 N W} = \frac{\eta_F}{\eta_W}\, R,$$

vì $S = 2N$ byte ở BF16, và $R = F / W$ là tỉ số giữa tốc độ tính và băng thông của GPU (mục 14, bài 2), bằng 295 FLOP/byte với H100. Với H100 và hằng số giả định, $x^* = 0{,}7 / 0{,}8 \cdot 295 \approx 258$ token. Đây là batch tới hạn $B^*$ của mục 14, bài 3 (296, tính từ số trên giấy), nay tính với tốc độ đạt được. Dưới $x^*$, thêm token vào bước bắt buộc **không làm phần tuyến tính lâu hơn**. Vậy nạp những khối cuối cùng là phí công: để vài khối ở đuôi cho bước đó tính.

Điểm cắt tốt nhất vì thế không nhất thiết là tất cả hoặc không. Cách tìm đơn giản và chắc chắn: thử mọi $k$, vì một prompt 32K chỉ có 512 khối.

$$t(k) = t_\text{nạp}(k) + t_\text{bước}\big(\text{có sẵn } ks,\ \text{tính } P - ks\big) .$$

Kết quả với Llama 3 8B, $s = 64$, H100 giả định, $\alpha$ = 40 µs cho RAM và 100 µs cho hai tầng còn lại, mỗi ô là số token nạp lại và tổng thời gian:

| Prompt | Tính hết | RAM 54 GB/s | SSD 7 GB/s | Tầng 2 GB/s |
|---|---|---|---|---|
| 256 | 8,0 ms | 0; 8,0 ms | 0; 8,0 ms | 0; 8,0 ms |
| 1 024 | 26,1 ms | 768; 10,1 ms | 768; 22,7 ms | 0; 26,1 ms |
| 8 192 | 217 ms | 8 128; 28,5 ms | 7 936; 159 ms | 0; 217 ms |
| 32 768 | 1 165 ms | 32 704; 90,6 ms | 32 704; 624 ms | 0; 1 165 ms |

Prompt 1 024 token để lại 256 token ở đuôi, đúng cỡ $x^*$. Prompt dài thì khác: mỗi token ở đuôi còn phải nhân với cả $P$ key, nên phần đuôi "miễn phí" ngắn lại.

Kết quả này dựa vào chỗ yếu nhất của mô hình. Mục 17.1, bài 1 đo trên RTX 5060 Ti và thấy một khúc nhỏ thêm vào bước decode **không** miễn phí: khúc 32 token đã thêm khoảng 3 ms, và thời gian của các phép nhân với trọng số tăng theo bậc 64 token chứ không phẳng cho tới $x^*$. Bảng đo ở trên cũng vậy: tính 65 token lâu hơn bước cuối một token khoảng 5 ms, còn nạp 64 token chỉ mất 0,7 ms. Trên card đó nên nạp tới khối cuối cùng.

Chỗ yếu thứ hai: mô hình đoán thấp những bước có cache dài phía trước. Mục 17.1, bài 1 thấy thấp 26 và 34 % ở hai khúc như vậy, nên các ô có nạp lại ở bảng này là **lạc quan**. Ta tính lại với mọi bước sau tiền tố nạp lại lâu gấp rưỡi. RAM vẫn thắng rõ ở 1 024 token trở lên: 14,2 ms ở 1 024 token và 32,9 ms ở 8 192. SSD 7 GB/s vẫn thắng ở 8 192 token (164 so với 217 ms), nhưng **thua** ở 1 024 token, và phép chọn đổi sang tính hết.

Trong mô hình, với các prompt từ 1 024 token ở bảng trên, để đuôi lại hay nạp tới khối cuối cùng chỉ hơn kém nhau vài mili giây. Cái phải giữ là phương pháp: hàm chi phí đo trên máy của bạn, rồi thử mọi điểm cắt. Vì vậy `plan_restore` trong bài tập nhận hàm chi phí làm tham số.

:::question restore-cut

**Lỗ hổng.** Nếu khối 3 mất mà khối 4 trở đi còn, có dùng được khối 4 không? Về toán thì được: tên của khối 4 bao gồm mọi token trước nó, nên nội dung vẫn đúng, chỉ cần tính riêng khối 3 rồi lắp vào. Nhưng khi đó bước prefill gồm nhiều khúc rời, trong khi engine theo dõi mỗi request bằng **một** con số: bao nhiêu token đầu đã có. vLLM, SGLang và bài tập này đều chỉ dùng phần liên tục từ đầu.

:::question why-prefix-only

## Nhanh cho ai

Mọi phép so ở trên hỏi: request **này** xong sớm hơn bằng cách nào? Engine đang đông còn một câu hỏi khác: GPU làm được bao nhiêu việc mỗi giây?

Hai câu có thể có hai đáp án, vì nạp lại và tính lại dùng hai tài nguyên khác nhau. Trong lúc cache đi qua PCIe, GPU vẫn chạy được các bước của request khác. Tính lại thì chiếm chính GPU. Lấy tiền tố 8 192 token và tầng 2 GB/s ở bảng trên: nạp mất 537 ms, chậm hơn 217 ms tính lại, nên bảng chọn tính hết. Nhưng nếu nạp ngầm, request chờ thêm khoảng 0,3 giây còn GPU được trả lại gần như toàn bộ 217 ms tính toán cho người khác. Với một tải theo lô không ai ngồi đợi, đó là lựa chọn đúng dù đường truyền chậm hơn $W^*$.

Điều kiện là việc nạp thật sự chạy nền: engine không dừng bước nào để chờ nó, request chỉ vào batch khi khối cuối cùng đã đến, và khối đích trên GPU đã được giữ chỗ. Chỗ giữ đó là cái giá ẩn: trong 537 ms, 1 GiB bộ nhớ GPU bị chiếm mà chưa giúp ai. $W^*$ trả lời câu hỏi về **độ trễ của một request khi máy rảnh**; đừng dùng nó một mình để cấu hình một hệ thống tối ưu thông lượng.

## Nhiều tầng

Đặt các tầng từ nhanh tới chậm: GPU, RAM, SSD. Mỗi tầng dưới lớn hơn và chậm hơn. Cách tổ chức quen thuộc:

- **Lưu ra sớm.** Chép khối vào RAM ngay khi nó được tính xong, không đợi tới lúc bị đuổi. Decode sinh ít cache: 1 000 token/s của Llama 3 8B là 131 MB/s, không đáng gì với PCIe. Nhờ vậy lúc cần chỗ gấp trên GPU, khối có thể bị lấy ngay vì đã có bản sao.
- **Chuyển xuống tầng dưới** (demotion). RAM đầy thì khối lâu không dùng nhất xuống SSD; SSD đầy thì khối lâu không dùng nhất ở đó bị bỏ. Thứ tự các việc: tìm chỗ ở tầng dưới, chép xong, **rồi** mới ghi tên ở tầng dưới và xóa ở tầng trên. Làm ngược lại thì có một khoảng thời gian mà bảng chỉ tới một khối chưa có nội dung. Khối vừa xuống được coi là khối **mới dùng nhất** của tầng dưới. Đó là một quy ước đơn giản, không phải LRU theo giờ thật: khối ấy có thể được dùng lần cuối trước một khối đã ở sẵn dưới đó.
- **Ghim** (pin). Khối đang được đọc để nạp lên GPU không được đuổi, vì ổ đĩa và DMA không biết gì về bảng của bạn. Bộ đếm ghim giống bộ đếm tham chiếu ở bài 1.
- **Đuôi đi trước đầu**, như bài 2, và cùng lý do.

:::question demotion-order

Tầng SSD có đáng không? Mô phỏng 40 phiên agent của mục 10.3 chen nhau ngẫu nhiên, mỗi phiên 20 lượt, mọi phiên chung 3 000 token đầu. GPU dành 2 000 khối 64 token (15,6 GiB) cho cache. Mỗi request chọn điểm cắt tốt nhất với hằng số H100 giả định. Trung bình 3 seed (nhỏ nhất–lớn nhất) của thời gian nạp cộng prefill, không tính hàng đợi và các lần chép ra:

| Tầng dưới GPU | Trung bình (ms) | p95 (ms) | Token phải tính | Token nạp lại |
|---|---|---|---|---|
| Không có | 83,5 (81,6–84,4) | 302 | 33 % | 0 |
| RAM 31 GiB | 39,5 (38,3–41,4) | 188 (170–206) | 13 % | 20 % |
| RAM 31 GiB + SSD 7 GB/s | 32,9 (32,5–33,5) | 111 (103–120) | 7 % | 26 % |
| RAM 31 GiB + SSD 2 GB/s | 40,1 (39,0–41,9) | 194 (169–206) | 13 % | 20 % |
| RAM 62,5 GiB | 26,0 (25,8–26,0) | 47,5 | 7 % | 26 % |

Bốn điều đọc được từ bảng:

- RAM cắt thời gian trung bình còn một nửa.
- SSD 7 GB/s chủ yếu cứu **đuôi** của phân phối, tức những phiên đã rơi khỏi RAM: p95 giảm từ 188 xuống 111 ms.
- SSD 2 GB/s vô dụng. Nó chậm hơn tính lại nên phép chọn điểm cắt hầu như không dùng tới, đúng như $W^*$ dự đoán, trong khi mỗi khối chuyển xuống vẫn tốn một lần ghi đĩa.
- Gấp đôi RAM thì hơn cả hai loại SSD, vì cả tải chỉ cần khoảng 56 GiB.

Thứ tự các dòng giữ nguyên khi đổi $(\eta_F, \eta_W)$ thành $(0{,}5;\ 0{,}6)$ và $(0{,}9;\ 0{,}9)$, trừ dòng SSD 2 GB/s, luôn trong khoảng dao động của dòng chỉ có RAM. Nó cũng giữ nguyên khi mọi bước có cache phía trước lâu gấp rưỡi: các giá trị trung bình khi đó là 112, 54, 43, 54 và 36 ms. Hai tốc độ SSD là ví dụ giả định; hãy đo ổ của bạn.

## Khi nạp thất bại

Đĩa lỗi, máy giữ cache tắt, khối bị xóa giữa lúc lập kế hoạch và lúc đọc. Nạp lại có một ưu thế lớn so với đọc dữ liệu thông thường: **bản gốc luôn còn**, là chính các token. Vì vậy cách xử lý đúng rất đơn giản:

1. Dừng ở khối đầu tiên không đọc được. Các khối trước nó vẫn tốt.
2. Đặt số token có sẵn bằng đúng phần đã đến, và tính lại phần sau.
3. Xóa khối hỏng khỏi bảng, để request sau không lập kế hoạch với nó nữa.
4. Bỏ ghim mọi khối, kể cả trên đường lỗi. Quên bước này thì tầng RAM đầy dần các khối không ai đuổi được.

Điều **không** được làm là tiếp tục với khối chưa đến. Các ô đó chứa số 0 hoặc cache của người khác, attention vẫn chạy, và câu trả lời sai mà không có lỗi nào. Cũng vì vậy, chỉ cho request vào bước tính sau khi lần nạp đã xong, và thử lại vô hạn một ổ đĩa hỏng thì tệ hơn tính lại ngay. Trong vLLM 0.35.0, cách xử lý là một tùy chọn của connector, `kv_load_failure_policy`: mặc định là `fail`, trả lỗi cho request; `recompute` thì tính lại. Hãy chọn có chủ ý.

Một khối đọc được nhưng sai nội dung thì nguy hiểm hơn. Khi ghi ra đĩa hoặc gửi qua mạng, hãy lưu kèm một checksum của nội dung; tên khối ở bài 2 là hash của **token**, nên không phát hiện được byte hỏng. Tên cũng phải bao gồm những gì đổi cách xếp byte: kiểu số của cache, kích thước khối, cách chia mô hình ra nhiều GPU. Nếu không, một engine khởi động lại với cấu hình mới sẽ đọc cache cũ của nó như rác.

:::question reload-or-recompute

:::question failed-load

## Bài tập

Viết `tiering.py`: `prefill_seconds` và `break_even_bandwidth` cho hai vế của phép so sánh; `load_seconds` và `plan_restore` chọn điểm cắt; `TieredStore` với `locate`, `put`, `load`, `pin` và `_make_room` giữ khối qua nhiều tầng. Việc chép thật là một hàm được truyền vào, nên test có thể làm nó thất bại.

Test kiểm tra công thức bằng ví dụ tính tay, kế hoạch bằng cách thử mọi điểm cắt, và kho bằng các chuỗi phép ngẫu nhiên so với một mô hình viết bằng danh sách. Nhiều test nhắm vào thất bại: lần chép trả `False` hoặc ném lỗi không được để lại khối nào được ghi tên mà không có nội dung.

:::exercise tiered-kv-cache

## Tóm tắt

- Nạp lại thắng khi đường truyền nhanh hơn $W^* = \kappa \eta_F F / 2N$, tốc độ mà GPU sản xuất cache. $W^*$ nhỏ đi với mô hình lớn, cache gọn và prompt rất dài.
- Với Llama 3 8B trên H100 giả định, $W^*$ khoảng 4–7 GB/s ở 1 024 token và 1,3–2,3 GB/s ở 131 072 token: RAM qua PCIe luôn thắng rõ, SSD 7 GB/s sát ngưỡng khi prompt ngắn, tầng 2 GB/s thường thua.
- Token cuối luôn phải tính, và bước đó có giá cố định, nên điểm cắt tốt nhất phải tìm bằng một hàm chi phí đo được (mục 17.1, bài 1).
- Chép xong rồi mới ghi tên, ghim khối đang đọc, đuổi đuôi trước đầu.
- Token là bản gốc của cache: nạp hỏng thì cắt về phần đã đến và tính lại. Mục 19.1, bài 2 dùng lại phép so sánh này cho chuỗi bị thu hồi, mục 22.1 cho cache gửi giữa hai máy.
