# LoRA và QLoRA

Bài 1 kết thúc ở một con số: fine-tune toàn bộ Llama 3 8B cần 119,66 GiB trước khi tính activation, vì mỗi tham số được huấn luyện tốn 16 byte. **LoRA** (Hu và cộng sự, 2021) giữ nguyên mọi trọng số và chỉ huấn luyện một cập nhật hạng thấp; **QLoRA** (Dettmers và cộng sự, 2023) lưu thêm phần trọng số đứng yên đó ở 4 bit. Cùng mô hình 8 tỉ tham số khi đó cần khoảng 6 GiB.

Mục 2.1, bài 4 đã có công thức, số tham số và phép gộp của LoRA. Bài này đi từ công thức tới một bản cài đặt chạy được: khởi tạo và gradient của bước đầu tiên, hệ số scale, chọn lớp, gắn vào mô hình, gộp và cái giá làm tròn của nó, rồi định dạng NF4 tới từng byte.

Các chi tiết về thư viện đọc từ mã nguồn của `peft` 0.22.0, `bitsandbytes` 0.51.0 và `transformers` 5.27.1. Bản cài đặt của bài tập cho logit giống `peft` từng bit trên một Llama nhỏ khi dùng cùng $A$ và $B$, và mã 4 bit giống hệt `bitsandbytes`.

Phép đo huấn luyện dùng lại ba mô hình gốc (ba seed), hai miền và lịch 400 bước của bài 1, không weight decay cho adapter. "Miền đích" và "miền nguồn" trong các bảng là loss trên validation tính bằng bit mỗi byte, càng thấp càng tốt; mỗi số là trung bình ba seed, trong ngoặc là thấp nhất và cao nhất.

## Một lớp LoRA

Một lớp LoRA bọc quanh một lớp tuyến tính $y = xW^\top$ và cộng thêm một nhánh hạng $r$ (mục 2.1, bài 4), với $s$ là hệ số scale:

$$y = xW^\top + s\,(xA^\top)B^\top, \qquad A \in \mathbb{R}^{r \times d_\text{in}},\ B \in \mathbb{R}^{d_\text{out} \times r},\ s = \frac{\alpha}{r}$$

$W$ đóng băng; $A$ và $B$ là tham số duy nhất. `peft` khởi tạo $B = 0$ và $A$ bằng `kaiming_uniform_(a=sqrt(5))`, khởi tạo mặc định của `nn.Linear`. Thay $a = \sqrt 5$ vào công thức của Kaiming (mục 5.2, bài 2), biên của phân phối đều là $\sqrt{6 / ((1 + 5)\, d_\text{in})} = 1/\sqrt{d_\text{in}}$: mỗi phần tử của $A$ nằm trong $[-1/\sqrt{d_\text{in}},\ 1/\sqrt{d_\text{in}}]$. (Bài báo LoRA mô tả $A$ là Gauss; `peft` cũng có tùy chọn đó, `init_lora_weights="gaussian"`.)

**Bước đầu tiên chỉ có $B$ di chuyển.** Gọi $G = \partial \mathcal{L} / \partial W$ là gradient mà $W$ sẽ nhận nếu không bị đóng băng. Vì $W' = W + s BA$, quy tắc chuỗi (mục 2.2, bài 2) cho

$$\frac{\partial \mathcal{L}}{\partial B} = s\, G A^\top, \qquad \frac{\partial \mathcal{L}}{\partial A} = s\, B^\top G$$

Với $B = 0$, gradient của $A$ đúng bằng 0 ở mọi phần tử; test của bài tập kiểm tra điều này. Bước đầu tiên, $B$ di chuyển theo $G$ chiếu lên $r$ hướng ngẫu nhiên của $A$; từ bước hai $A$ mới bắt đầu xoay các hướng đó. Nếu khởi tạo cả hai bằng 0, cả hai gradient đều bằng 0 mãi mãi. Nếu cả hai ngẫu nhiên, mô hình bị cộng nhiễu ngay từ đầu và loss ban đầu xấu hơn mô hình gốc.

Backward không dựng $G$: autograd nhân $x$ với $A^\top$ rồi với $B^\top$, và giữ lại hai tensor cho nhánh này, $x$ (để tính gradient của $A$) và $xA^\top$ chỉ có $r$ chiều (để tính gradient của $B$). Gradient theo **đầu vào** của lớp vẫn đi qua $W$ (mục 5.1, bài 1), nên $W$ phải có mặt trong backward và activation của các lớp phi tuyến vẫn phải giữ. LoRA tiết kiệm bộ nhớ tham số, không tiết kiệm bộ nhớ activation. Về tính toán, nó chỉ bỏ được phép nhân cho gradient của $W$: khoảng $4N$ FLOP mỗi token thay vì $6N$ (mục 9.1, bài 2).

:::question first-step

## Hệ số scale và learning rate

$\alpha$ không phải một siêu tham số độc lập: với Adam, đổi $\alpha$ gần giống đổi learning rate (bài báo LoRA nói đúng như vậy, và cố định $\alpha$ ở giá trị đầu tiên họ thử). Điều đáng quan tâm là $s$ thay đổi ra sao khi **$r$** đổi. `LoraConfig` mặc định `r=8`, `lora_alpha=8`, tức $s = 1$; tăng lên $r = 64$ mà quên $\alpha$ thì $s = 1/8$.

**rsLoRA** (Kalajdzievski, 2023) dùng $s = \alpha/\sqrt r$ (`use_rslora=True`). Lập luận: $BA$ là tổng của $r$ thành phần hạng 1; nếu chúng gần như không tương quan, độ lớn của tổng tăng theo $\sqrt r$, nên chia cho $r$ làm cập nhật nhỏ dần khi hạng tăng. Đo với $\alpha = 8$ cố định, cùng learning rate $10^{-2}$, mọi lớp tuyến tính trong khối:

| $r$ | $s = \alpha/r$ | Miền đích | $s = \alpha/\sqrt r$ | Miền đích |
|---|---|---|---|---|
| 1 | 8 | 2,611 (2,603–2,618) | 8 | 2,611 (2,603–2,618) |
| 4 | 2 | 2,386 (2,369–2,410) | 4 | 2,374 (2,362–2,387) |
| 16 | 0,5 | 2,256 (2,230–2,273) | 2 | 2,264 (2,235–2,285) |
| 64 | 0,125 | **2,241** (2,225–2,255) | 1 | 2,268 (2,261–2,271) |

Ở learning rate này rsLoRA không thắng: với $r = 64$ nó còn quên nhiều hơn hẳn, miền nguồn 6,090 (5,831–6,289) so với 3,496 (3,433–3,611). Lý do là $10^{-2}$ đã sát mức cao nhất mà $r = 8$ chịu được (bảng dưới), nên ở hạng cao $\alpha/r$ làm đúng việc của một learning rate nhỏ hơn. Bài học chung là $s$, $r$ và learning rate phải chỉnh **cùng nhau**: đổi một thứ mà giữ hai thứ kia là đổi cỡ của cập nhật.

**Learning rate.** LoRA cần learning rate cao hơn fine-tune toàn bộ. Quét với $r = 8$, $\alpha = 16$, mọi lớp tuyến tính trong khối:

| Learning rate | Miền đích | Miền nguồn |
|---|---|---|
| $10^{-3}$ | 2,467 (2,444–2,495) | 2,435 (2,328–2,505) |
| $3 \times 10^{-3}$ | 2,344 (2,318–2,367) | 3,043 (2,926–3,164) |
| $10^{-2}$ | **2,301** (2,296–2,307) | 4,138 (3,985–4,258) |
| $3 \times 10^{-2}$ | 2,799 (2,745–2,897) | 7,380 (7,174–7,514) |

Giá trị tốt nhất cho miền đích là $10^{-2}$, gấp mười lần của fine-tune toàn bộ. Mang nguyên learning rate của fine-tune toàn bộ sang LoRA mất 0,17 bit; tăng thêm ba lần thì hỏng hẳn.

Biderman và cộng sự (2024) thấy cùng chiều trên Llama 2 7B: learning rate tốt nhất của LoRA là $5 \times 10^{-4}$ cho code và $2 \times 10^{-4}$ cho toán, gấp 10 và 20 lần của fine-tune toàn bộ (bài 1). LoRA+ (Hayou và cộng sự, 2024) còn cho $B$ một learning rate lớn hơn $A$: 2–4 lần trên Llama, khoảng 16 lần trên RoBERTa trong thí nghiệm của họ.

:::question rslora-scale

## Chọn lớp nào

Bài báo LoRA chỉ gắn vào attention, phần lớn thí nghiệm chỉ $W_q$ và $W_v$, và `peft` vẫn giữ mặc định đó: không khai `target_modules` thì với Llama, Mistral hay Qwen nó gắn vào `q_proj` và `v_proj`. QLoRA gắn vào mọi lớp tuyến tính, và Biderman và cộng sự khuyên như vậy: chỉ attention thì kém rõ, phần lớn lợi ích đến từ MLP. Đo với $r = 8$, $\alpha = 16$, learning rate $10^{-2}$; một ma trận $d_\text{in} \to d_\text{out}$ thêm $r(d_\text{in} + d_\text{out})$ tham số (mục 2.1, bài 4):

| Lớp đích | Tham số | Miền đích | Miền nguồn |
|---|---|---|---|
| `q_proj`, `v_proj` | 14 336 | 2,661 (2,645–2,669) | 3,242 (3,095–3,476) |
| cả attention | 28 672 | 2,472 (2,463–2,489) | 3,414 (3,192–3,698) |
| chỉ MLP | 45 312 | 2,375 (2,357–2,394) | 3,904 (3,762–4,093) |
| tất cả | 73 984 | **2,301** (2,296–2,307) | 4,138 (3,985–4,258) |

Mặc định của `peft` kém 0,36 bit so với gắn vào mọi lớp. Một phần là do số tham số, nhưng không phải tất cả: ở bảng hạng bên dưới, $r = 2$ trên mọi lớp chỉ có 18 496 tham số mà đạt 2,479, bằng cả attention ở $r = 8$ với 28 672 tham số. Phần thiếu là MLP: chỉ MLP ở $r = 8$ (45 312 tham số, 2,375) gần như nằm trên đường của mọi lớp ($r = 4$, 36 992 tham số, 2,386), còn chỉ attention thì kém hơn đường đó.

**Gắn theo tên.** `inject_lora` của bài tập duyệt `named_modules()`, tìm các lớp tuyến tính có **thành phần cuối** của tên khớp đích, và thay từng lớp trong module cha. Hai chỗ dễ sai: so chuỗi con thay vì so cả thành phần (`q_proj` khớp luôn `q_proj_extra`), và một tên không khớp gì mà không báo lỗi, để lại một mô hình không có tham số nào để huấn luyện ở lớp đó.

`target_modules="all-linear"` của `peft` lấy mọi `nn.Linear` trừ lớp đầu ra. Lý do chừa `lm_head`: ma trận $d \times V$ lớn, và với weight tying nó cũng chính là embedding, nên một adapter gắn vào đó khi gộp sẽ đổi luôn embedding đầu vào (`peft` cảnh báo trường hợp này). Nếu có thêm token mới, embedding và `lm_head` phải được huấn luyện đầy đủ, khai trong `modules_to_save`; adapter khi đó chứa cả hai ma trận và không còn nhỏ.

**Lưu adapter.** Checkpoint chỉ cần $A$, $B$ và cấu hình ($r$, $\alpha$, lớp đích, tên mô hình gốc). $\alpha$ không nằm trong tensor nào: mất cấu hình là mất hệ số $s$, và adapter vẫn nạp được nhưng tác động sai độ lớn. Tương tự, adapter chỉ có nghĩa với đúng mô hình gốc của nó; nạp vào một bản gốc khác cùng shape sẽ không có lỗi nào được báo.

:::question adapter-size

## Hạng bao nhiêu là đủ

Quét hạng với $\alpha = 2r$ (giữ $s = 2$, như Biderman và cộng sự), so với fine-tune toàn bộ của bài 1:

| $r$ | Tham số | Đích, $\eta = 3 \times 10^{-3}$ | Nguồn | Đích, $\eta = 10^{-2}$ | Nguồn |
|---|---|---|---|---|---|
| 1 | 9 248 | 2,675 (2,656–2,707) | 2,546 (2,430–2,715) | 2,630 (2,620–2,650) | 3,026 (2,932–3,110) |
| 2 | 18 496 | 2,560 (2,541–2,577) | 2,772 (2,643–2,848) | 2,479 (2,461–2,499) | 3,500 (3,350–3,579) |
| 4 | 36 992 | 2,447 (2,420–2,477) | 2,941 (2,855–3,045) | 2,386 (2,369–2,410) | 3,830 (3,668–3,914) |
| 8 | 73 984 | 2,344 (2,318–2,367) | 3,043 (2,926–3,164) | 2,301 (2,296–2,307) | 4,138 (3,985–4,258) |
| 16 | 147 968 | 2,275 (2,250–2,298) | 3,277 (3,215–3,386) | **2,264** (2,235–2,285) | 4,663 (4,496–4,815) |
| 32 | 295 936 | 2,244 (2,228–2,255) | 3,616 (3,512–3,760) | 2,281 (2,272–2,290) | 5,992 (5,879–6,075) |
| 64 | 591 872 | **2,235** (2,218–2,250) | 4,009 (3,935–4,086) | 2,496 (2,451–2,525) | 7,543 (7,181–7,929) |
| toàn bộ, $\eta = 10^{-3}$ | 791 936 | | | 2,213 (2,196–2,224) | 3,987 (3,896–4,075) |

Hai điều đọc được. Chỉ 1,2 % số tham số ($r = 1$) đã lấy được 0,87 trong 1,28 bit mà fine-tune toàn bộ học được; mỗi lần gấp đôi hạng sau đó thêm một phần nhỏ dần. Và learning rate tốt nhất **giảm** khi hạng tăng: ở $10^{-2}$, từ $r = 32$ trở đi miền đích xấu đi, trong khi ở $3 \times 10^{-3}$ nó vẫn cải thiện. Một phép quét hạng với một learning rate duy nhất sẽ kết luận sai rằng hạng cao có hại.

**Cập nhật thật có hạng thấp không?** Lấy $\Delta W = W_\text{sau} - W_\text{trước}$ của lần fine-tune toàn bộ ở learning rate $10^{-3}$, tính số giá trị kỳ dị cần để giữ 90 % năng lượng (mục 2.1, bài 4):

| Ma trận | Hạng tối đa | Hạng giữ 90 % năng lượng của $\Delta W$ | $\lVert \Delta W \rVert / \lVert W \rVert$ |
|---|---|---|---|
| `q_proj` | 128 | 31 (23–39) | 0,24 (0,22–0,26) |
| `k_proj` | 64 | 23 (16–27) | 0,20 (0,18–0,23) |
| `v_proj` | 64 | 26 (22–28) | 0,24 (0,19–0,36) |
| `o_proj` | 128 | 41 (37–46) | 0,29 (0,24–0,42) |
| ba ma trận MLP | 128 | 58 (38–68) | 0,25 (0,22–0,29) |

(Trung bình trên 4 lớp và 3 seed, trong ngoặc là thấp nhất và cao nhất.) $\Delta W$ của fine-tune toàn bộ **không** có hạng thấp: nó cần một phần tư tới một nửa số hạng tối đa. Để so: chính $W$ cần 36, 23, 32, 44 và 64 theo thứ tự các dòng, còn một ma trận Gauss $128 \times 128$ cần 65. Biderman và cộng sự thấy cùng điều đó trên Llama 2 7B, nơi 90 % năng lượng cần hạng gấp 10 tới 100 lần hạng LoRA thường dùng. LoRA không tìm lại $\Delta W$ đó; nó tìm một cập nhật khác, hạng thấp, cũng làm loss giảm.

**LoRA có quên ít hơn không?** Kết luận của "LoRA Learns Less and Forgets Less" gồm hai nửa: ở các hạng thường dùng, LoRA học kém fine-tune toàn bộ, và nó giữ mô hình gốc tốt hơn. Nửa sau so hai cách sau cùng một lượng huấn luyện. Khi so ở cùng mức học, chính bài báo nói khó kết luận chung: LoRA có đánh đổi lợi hơn với code, fine-tune toàn bộ lợi hơn với toán.

Phép đo ở đây xác nhận nửa đầu với hạng nhỏ. Với nửa sau, phải chọn learning rate riêng cho từng hạng rồi so các dòng có miền đích gần nhau:

| Cách | Learning rate | Miền đích | Miền nguồn |
|---|---|---|---|
| toàn bộ | $3 \times 10^{-4}$ | 2,279 (2,262–2,296) | 2,629 (2,564–2,680) |
| toàn bộ | $5 \times 10^{-4}$ | 2,238 (2,221–2,250) | 3,071 (2,993–3,130) |
| LoRA $r = 8$ | $3 \times 10^{-3}$ | 2,344 (2,318–2,367) | 3,043 (2,926–3,164) |
| LoRA $r = 8$ | $10^{-2}$ | 2,301 (2,296–2,307) | 4,138 (3,985–4,258) |
| LoRA $r = 16$ | $3 \times 10^{-3}$ | 2,275 (2,250–2,298) | 3,277 (3,215–3,386) |
| LoRA $r = 64$ | $3 \times 10^{-4}$ | 2,366 (2,346–2,387) | 2,250 (2,174–2,314) |
| LoRA $r = 64$ | $10^{-3}$ | 2,243 (2,227–2,254) | 2,867 (2,776–3,036) |
| LoRA $r = 64$ | $3 \times 10^{-3}$ | 2,235 (2,218–2,250) | 4,009 (3,935–4,086) |
| đủ hạng, chỉ các ma trận LoRA gắn vào | $3 \times 10^{-4}$ | 2,296 (2,278–2,312) | 2,234 (2,179–2,304) |
| đủ hạng, chỉ các ma trận LoRA gắn vào | $10^{-3}$ | 2,213 (2,198–2,223) | 3,006 (2,872–3,145) |

Ở cùng mức học, LoRA $r = 8$ và $r = 16$ quên **nhiều hơn** fine-tune toàn bộ trong cả ba seed. LoRA $r = 64$ ở $10^{-3}$ thì ngang fine-tune toàn bộ ở $5 \times 10^{-4}$. Learning rate quyết định nhiều: với $r = 64$, $3 \times 10^{-3}$ cho miền đích gần như cũ mà quên thêm 1,14 bit.

Hai dòng cuối tách hai thứ mà LoRA làm cùng lúc: giới hạn hạng, và không đụng tới embedding, chuẩn hóa, `lm_head`. Huấn luyện đủ hạng đúng 28 ma trận đó quên ít hơn cả fine-tune toàn bộ lẫn LoRA ở cùng mức học. Vậy trên mô hình này phần giảm quên đến từ việc để yên lớp đầu ra (bài 1), không từ hạng thấp.

Một mô hình 0,8 triệu tham số không trả lời được câu hỏi này cho mô hình lớn, và bài báo đo quên bằng HellaSwag, ARC-Challenge và WinoGrande chứ không bằng loss trên văn bản nguồn. Điều mang theo được là cách so: chỉnh learning rate cho từng cách, so ở cùng mức học, và luôn đo miền nguồn. Các cách chống quên của bài 1, trước hết là rehearsal, vẫn dùng được với LoRA. Nhân $s$ với 0,85 sau khi huấn luyện, tức WiSE-FT cho adapter, cải thiện cả hai miền của $r = 8$ ở $10^{-2}$: 2,279 (2,270–2,288) và 3,448 (3,350–3,527).

**DoRA** (Liu và cộng sự, 2024) tách mỗi hàng của trọng số thành độ dài và hướng: $W' = m \odot \dfrac{W + sBA}{\lVert W + sBA \rVert}$, với chuẩn tính theo từng hàng của $W$ (từng đầu ra) và $m \in \mathbb{R}^{d_\text{out}}$ khởi tạo bằng chuẩn của $W$. LoRA học hướng, $m$ học độ dài riêng. Cái giá: mỗi forward phải tính chuẩn của $W + sBA$, tức dựng cả tích $BA$ khi huấn luyện; `peft` tách chuẩn này khỏi đồ thị gradient như bài báo đề nghị. Sau khi gộp thì không còn chi phí thêm.

## Gộp và sai số làm tròn

Gộp thay $W$ bằng $W + sBA$, và bỏ nhánh LoRA khỏi forward. Về toán học hai cách bằng nhau. Trong máy, $W$ thường ở BF16, chỉ có 8 bit có nghĩa (mục 2.6, bài 1): khoảng cách giữa hai số liền nhau quanh $w$ cỡ $|w|/128$ tới $|w|/256$, và phần của $\Delta W$ nhỏ hơn nửa khoảng đó biến mất. Trước khi gộp, nhánh LoRA tính riêng ở FP32 nên không mất gì.

Đo với adapter $r = 8$ huấn luyện trên bản gốc FP32, rồi phục vụ trên ba bản gốc:

| Trọng số gốc | Miền đích, nhánh riêng | Miền đích, đã gộp | Chênh logit lớn nhất | Sai số của $\Delta W$ sau làm tròn | Trọng số khác bản gốc sau gộp rồi tách |
|---|---|---|---|---|---|
| FP32 | 2,301 (2,296–2,307) | 2,301 (2,296–2,307) | $3 \times 10^{-5}$ | $5 \times 10^{-8}$ | 30 % |
| BF16 | 2,301 (2,296–2,306) | 2,301 (2,296–2,307) | 0,31–0,38 | 0,3 % | 27 % |
| NF4 | 2,329 (2,327–2,332) | 2,370 (2,366–2,373) | 3,6–5,0 | 16 % (16,3–16,5) | 93 % |

Với FP32, 30 % trọng số khác bản gốc sau một vòng, dù chỉ ở những bit cuối: phép trừ không phải nghịch đảo chính xác của phép cộng trong số thực dấu phẩy động (mục 2.6, bài 2). Với BF16, loss trung bình không đổi ở ba chữ số, nhưng từng logit đổi tới 0,38, đủ để đổi token được chọn ở những vị trí hai ứng viên sát nhau. Với NF4, gộp nghĩa là giải lượng tử (dequantize: đổi mã 4 bit về số thực), cộng, rồi lượng tử hóa **lại**: một phần sáu của $\Delta W$ mất trong lưới 16 mức, và loss tăng 0,04 bit. `peft` cho phép gộp như vậy nhưng cảnh báo kết quả sinh có thể khác.

Ba quy tắc rút ra. Gộp từ bản gốc chưa gộp, không gộp rồi tách rồi gộp tiếp. Tính tổng ở FP32 và làm tròn **một lần** ở cuối. Và đánh giá lại mô hình **sau** khi gộp, ở đúng dtype sẽ phục vụ: đó mới là mô hình người dùng gặp.

Khi có nhiều adapter trên một mô hình gốc thì không gộp, mà giữ $A$, $B$ riêng và chọn theo request (multi-LoRA serving, mục 22.1, bài 3).

:::question merge-lossy

## NF4: 16 mức ở phân vị của phân phối chuẩn

Với LoRA, trọng số gốc đứng yên, nên có thể lưu nó thô hơn. Bốn bit cho 16 mức. Đặt chúng ở đâu? Mục 4.4, bài 1 đã so mức cách đều với codebook k-means học riêng cho từng hàng. **NF4** (4-bit NormalFloat) là lựa chọn ở giữa: một codebook **cố định**, đặt theo phân vị của $\mathcal{N}(0, 1)$, vì trọng số của một lớp thường gần phân phối chuẩn.

`create_normal_map` của `bitsandbytes` dựng nó như sau, với $Q$ là hàm phân vị chuẩn:

- 8 mức dương: $Q$ tại 8 điểm đầu của 9 điểm cách đều từ 0,9677083 xuống 0,5;
- 7 mức âm: $-Q$ tại 7 điểm đầu của 8 điểm cách đều trên cùng khoảng;
- thêm 0, sắp xếp, rồi chia cho mức lớn nhất $Q(0{,}9677083) = 1{,}848$.

Hằng số 0,9677083 là trung bình của $31/32$ và $29/30$. Kết quả là 16 mức trong $[-1, 1]$:

$$-1;\ -0{,}696;\ -0{,}525;\ -0{,}395;\ -0{,}284;\ -0{,}185;\ -0{,}091;\ 0;\ 0{,}080;\ 0{,}161;\ 0{,}246;\ 0{,}338;\ 0{,}441;\ 0{,}563;\ 0{,}723;\ 1$$

Các mức dày ở gần 0, nơi có nhiều trọng số, và thưa ở đuôi. Bộ mức không đối xứng (8 dương, 7 âm) để số 0 có mức riêng. Công thức (4) trong bài báo QLoRA, trung bình hai phân vị liền nhau của $i/17$, không cho đúng bảng này: ở $i = 0$ nó cần $Q(0) = -\infty$, ở $i = 16$ cần $Q(1) = +\infty$; phần chữ sau đó mô tả một bộ mức bất đối xứng nhưng không cho hằng số. Bảng trong code mới là định nghĩa thật, và bài tập dựng lại nó với chênh dưới $2 \times 10^{-7}$.

**Khối và thang đo.** Mỗi 64 trọng số liền nhau (theo thứ tự hàng) là một khối, chia cho trị tuyệt đối lớn nhất của khối để về $[-1, 1]$, rồi lấy mức gần nhất. Tính tay với một khối bốn trọng số $0{,}030;\ -0{,}012;\ 0{,}050;\ -0{,}021$: thang 0,050, giá trị chuẩn hóa $0{,}6;\ -0{,}24;\ 1;\ -0{,}42$, mức gần nhất $0{,}563;\ -0{,}284;\ 1;\ -0{,}395$, giải mã thành $0{,}0281;\ -0{,}0142;\ 0{,}0500;\ -0{,}0197$. Hai mã 4 bit được gói vào một byte, mã đầu ở nửa cao. Trọng số lớn nhất của khối luôn đúng; một giá trị ngoại lai chỉ làm hỏng 63 láng giềng của nó, không làm hỏng cả ma trận.

Kích thước khối đánh đổi sai số lấy số thang phải lưu. Đo trên một ma trận Gauss $4\,096 \times 1\,024$ (một seed), sai số tương đối $\lVert \hat W - W \rVert / \lVert W \rVert$ (không bình phương; mục 4.4, bài 1 ghi bình phương của nó, nên 0,092 ở đây ứng với 0,0085 ở đó, trên dữ liệu khác); int4 là 15 mức cách đều đối xứng, FP4 là kiểu 4 bit còn lại của `bitsandbytes`:

| Khối | NF4 | int4 | FP4 | Bit mỗi trọng số, thang FP32 | Double quantization |
|---|---|---|---|---|---|
| 32 | 0,087 | 0,097 | 0,114 | 5,000 | 4,254 |
| **64** | **0,092** | 0,108 | 0,122 | 4,500 | **4,127** |
| 128 | 0,096 | 0,117 | 0,129 | 4,250 | 4,063 |
| 256 | 0,099 | 0,126 | 0,135 | 4,125 | 4,032 |
| 1 024 | 0,104 | 0,143 | 0,146 | 4,031 | 4,008 |

Codebook đặt đúng chỗ cũng làm sai số ít nhạy với khối lớn hơn: từ 64 lên 1 024, NF4 tăng 13 %, int4 tăng 32 %.

:::question nf4-encode

## Double quantization: 4,127 bit

Một thang FP32 cho 64 trọng số thêm $32/64 = 0{,}5$ bit mỗi trọng số, một phần tám của phần mã. **Double quantization** lượng tử hóa chính các thang: gom 256 thang liền nhau, trừ trung bình của mọi thang trong ma trận, rồi lưu mỗi thang bằng 8 bit với một thang bậc hai FP32 cho cả nhóm:

$$4 + \frac{8}{64} + \frac{32}{64 \cdot 256} = 4 + 0{,}125 + 0{,}00195 = 4{,}127 \text{ bit}$$

Trừ trung bình là cần thiết vì các thang đều dương và gần nhau (với trọng số chuẩn, thang của khối 64 trung bình là $2{,}6\sigma$): không trừ thì một nửa số mức, phần âm, bị bỏ phí. Mức 8 bit ở đây là một codebook FP8 256 giá trị, dày ở gần 0, không phải int8.

Đo trên một ma trận $512 \times 1\,024$: 294 912 byte với thang FP32, 270 468 byte với double quantization ($262\,144$ byte mã, $8\,192$ thang 8 bit, 32 thang bậc hai và một trung bình, mỗi số 4 byte), sai số tương đối 0,09200 và 0,09203. Tiết kiệm 0,373 bit mỗi trọng số gần như không mất gì. Cả hai số byte và mọi byte mã trùng với `bitsandbytes`.

Riêng 12 trong 8 192 thang 8 bit chọn mức liền kề. Bản CPU của `bitsandbytes` không tìm mức gần nhất mà làm tròn giá trị về lưới 65 536 điểm trên $[-1, 1]$ rồi tra bảng, nên giá trị nằm sát điểm giữa hai mức (trong khoảng $1{,}5 \times 10^{-5}$) có thể rơi sang mức bên cạnh. Sai số thêm không đáng kể.

:::warning
`BitsAndBytesConfig` của transformers mặc định `bnb_4bit_quant_type="fp4"` và `bnb_4bit_use_double_quant=False`. Chỉ bật `load_in_4bit=True` thì **không** phải là cấu hình của QLoRA: phải khai `"nf4"` và `True`.
:::

:::question nf4-bits

## QLoRA: gradient đi qua, không đi vào

Forward của một lớp QLoRA giải lượng tử $\hat W$ từ NF4 ra dtype tính toán, nhân, rồi bỏ nó đi:

$$y = x\hat W^\top + s\,(xA^\top)B^\top$$

Trọng số 4 bit không có gradient và cũng không thể có: các mã là số nguyên. Nhưng $\hat W$ là một hằng số bình thường trong đồ thị. Với $\bar y = \partial \mathcal{L}/\partial y$ (mục 2.2, bài 2), $\partial \mathcal{L}/\partial x = \bar y\, \hat W + \dots$ vẫn đi xuống các lớp dưới, và $A$, $B$ của **mọi** lớp nhận gradient đúng. Vì không ai lấy đạo hàm qua phép lượng tử hóa, không cần mẹo straight-through estimator (coi đạo hàm của phép làm tròn là 1) như khi huấn luyện chính các trọng số lượng tử hóa.

`NF4Linear` của bài tập lưu mã dưới dạng thuộc tính, không phải `Parameter`, và test so gradient của $A$, $B$ với một mô hình thường mang đúng $\hat W$.

Adapter ở FP32, kể cả khi mô hình tính ở BF16 (`peft` cũng tự nâng adapter BF16 lên FP32): cập nhật nhỏ mỗi bước của Adam sẽ biến mất trong BF16 (mục 5.2, bài 3).

Đo trên mô hình của bài, lượng tử hóa mọi lớp tuyến tính trong khối với double quantization, rồi huấn luyện cùng một adapter $r = 8$ trên từng bản gốc:

| Mô hình | Miền đích | Miền nguồn |
|---|---|---|
| gốc, FP32 | 3,497 (3,476–3,514) | 1,771 (1,764–1,779) |
| gốc, NF4 | 3,509 (3,485–3,527) | 1,786 (1,781–1,793) |
| LoRA học trên FP32, chạy trên FP32 | 2,301 (2,296–2,307) | 4,138 (3,985–4,258) |
| QLoRA: học trên NF4, chạy trên NF4 | 2,301 (2,299–2,304) | 4,122 (3,911–4,248) |
| học trên NF4, gộp vào FP32 | 2,326 (2,317–2,337) | 4,091 (3,863–4,212) |
| học trên NF4, gộp vào FP32 rồi lượng tử hóa lại | 2,363 (2,359–2,368) | 4,113 (3,906–4,243) |
| học trên FP32, chạy trên NF4 | 2,329 (2,327–2,332) | 4,183 (4,026–4,294) |

Lượng tử hóa làm sai số trọng số 9,2 % (9,0–9,4 % tùy lớp) nhưng chỉ thêm 0,01 bit vào loss của mô hình gốc, và sau khi huấn luyện QLoRA bằng LoRA trên FP32: kết quả hợp với cách hiểu rằng adapter học luôn phần bù cho sai số của đúng bản gốc nó thấy. Mặt trái nằm ở ba dòng cuối. Đổi bản gốc sau khi huấn luyện thì mất 0,025–0,03 bit dù đổi theo chiều nào, kể cả khi đổi sang bản **chính xác hơn**; gộp rồi lượng tử hóa lại mất 0,06 bit. Muốn giữ kết quả thì phục vụ adapter trên đúng bản NF4 đã huấn luyện; nếu gộp để chạy nhanh hơn thì phải đo lại.

:::question qlora-steps

## Từng byte của một mô hình 8 tỉ tham số

Llama 3 8B: 224 lớp tuyến tính trong khối có 6 979 321 856 tham số; phần còn lại (embedding, `lm_head`, chuẩn hóa) là 1 050 939 392. `transformers` để `lm_head` ngoài phép lượng tử hóa, và embedding không phải lớp tuyến tính. Adapter $r = 16$ trên mọi lớp tuyến tính có 41 943 040 tham số, 0,52 %:

| Thành phần | Fine-tune toàn bộ | LoRA, gốc BF16 | QLoRA |
|---|---|---|---|
| Lớp tuyến tính trong khối | 13,00 GiB | 13,00 GiB | 3,35 GiB |
| Embedding, `lm_head`, chuẩn hóa, BF16 | 1,96 GiB | 1,96 GiB | 1,96 GiB |
| Gradient, bản chính FP32, hai moment | 104,70 GiB | | |
| Adapter: trọng số, gradient, hai moment, FP32 | | 0,63 GiB | 0,63 GiB |
| **Tổng, chưa tính activation** | **119,66 GiB** | **15,58 GiB** | **5,94 GiB** |

Tham số của adapter cũng tốn 16 byte: 4 trọng số FP32, 4 gradient, 8 cho hai moment. Tăng lên $r = 64$ thì phần adapter là 2,50 GiB, và tổng của QLoRA là 7,81 GiB. Khi các lớp trong khối đã xuống 4 bit, embedding và `lm_head` chiếm hơn một phần ba số byte của mô hình gốc.

Một chi tiết hay làm con số thật cao hơn bảng: `prepare_model_for_kbit_training` của `peft` đưa mọi tham số BF16 còn lại lên **FP32**, tức embedding, `lm_head` và chuẩn hóa thành 3,92 GiB, và mô hình gốc từ 5,31 lên 7,27 GiB.

**Activation** chưa có trong bảng. Bài báo QLoRA đo với LLaMA 7B, batch 1: gradient theo đầu vào (input gradient) của các lớp có LoRA chiếm 567 MB trong khi tham số LoRA chỉ 26 MB; với activation checkpointing (mục 5.3, bài 3) còn trung bình 18 MB mỗi chuỗi. Vì vậy `prepare_model_for_kbit_training` bật nó mặc định. Hạ hạng xuống thấp nữa thì ít đáng: từ $r = 16$ xuống $r = 8$ chỉ bớt 0,31 GiB. Bài báo còn dùng **paged optimizer**: trạng thái Adam nằm trong bộ nhớ hợp nhất của NVIDIA, tự chuyển sang RAM của CPU khi GPU đầy vì một chuỗi dài bất thường.

Cái giá của QLoRA là thời gian: mỗi forward và mỗi lần tính lại phải giải lượng tử mọi trọng số. NF4 cũng là định dạng cho **huấn luyện** adapter; các phương pháp lượng tử hóa để phục vụ (int8, GPTQ, AWQ) dùng dữ liệu hiệu chỉnh để giảm sai số của đầu ra chứ không chỉ của trọng số, và là chủ đề của mục 21.1.

## Bài tập

Phần cần viết trong `lora.py`:

- `LoRALinear`: khởi tạo, forward, `merge` và `unmerge` trên gốc FP32, BF16 và NF4.
- `inject_lora`, `adapter_state_dict`, `load_adapter`: gắn theo tên, lưu và nạp riêng adapter.
- `nf4_codebook`, `blockwise_quantize`, `pack_nibbles` và các chiều ngược: từng mảnh của định dạng.
- `quantize_nf4`, `dequantize_nf4`, `nf4_bytes`: một ma trận trong NF4, có và không có double quantization.
- `NF4Linear.forward`, `quantize_linears`, `memory_report`: mô hình gốc 4 bit và số byte của nó.

Test kiểm tra gradient của bước đầu tiên theo công thức, khởi tạo theo đúng một lời gọi ngẫu nhiên, gộp vào BF16 làm tròn đúng một lần, `inject_lora` để mô hình nguyên vẹn khi có lỗi, codebook so với bảng của `bitsandbytes` và với `scipy`, lượng tử hóa so với một vòng lặp từng giá trị, số byte đếm tay, và gradient của QLoRA so với LoRA trên trọng số đã giải lượng tử. Cuối cùng, huấn luyện adapter trên cả hai loại gốc phải giảm loss và không đổi một bit nào của trọng số gốc.

:::exercise lora-qlora

## Tóm tắt

- LoRA giữ $W$ đứng yên và học $sBA$, với $B = 0$ lúc đầu để mô hình xuất phát đúng ở bản gốc. Nó tiết kiệm bộ nhớ tham số, không tiết kiệm activation.
- Chỉnh $s$, $r$ và learning rate cùng nhau. Trên mô hình của bài, gắn vào mọi lớp tuyến tính hơn chỉ `q_proj`, `v_proj`, và hạng thấp không tự làm giảm quên.
- Gộp từ bản gốc chưa gộp, làm tròn một lần, rồi đánh giá lại.
- NF4 đặt 16 mức theo phân vị chuẩn và chia thang theo khối. Phục vụ adapter trên đúng bản gốc đã huấn luyện; đổi bản gốc thì đo lại.
- Nhiều adapter trên một mô hình: mục 22.1, bài 3; lượng tử hóa để phục vụ: mục 21.1.
