# Prefill theo khúc

Ba mươi hai người đang đọc câu trả lời chạy ra đều đặn, mỗi token cách nhau khoảng 11 ms. Người thứ ba mươi ba dán vào một tài liệu 8 000 token. Với batch liên tục của bài 1, prefill của tài liệu ấy đi chung một bước với ba mươi hai người kia, và bước đó dài gần hai trăm mili giây. Cả ba mươi hai dòng chữ cùng đứng lại. Bài này chia prefill thành nhiều **khúc** (chunk; cả kỹ thuật gọi là chunked prefill) và trả lời hai câu hỏi: khúc dài bao nhiêu thì không ai nhận ra, và người gửi tài liệu phải trả gì.

## Một prompt dài chặn mọi người

Lấy Llama 3 8B trên H100 với các hằng số giả định của bài 1 ($t_0 = 2$ ms, $\eta_F = 0{,}7$, $\eta_W = 0{,}8$). Bước decode của $B = 32$ chuỗi, mỗi chuỗi có 2 048 token trong cache, gồm ba phần:

$$2 + \underbrace{\frac{16 \cdot 10^9}{2{,}68 \cdot 10^{12}}}_{\text{đọc trọng số: } 6{,}0} + \underbrace{\frac{131\,072 \cdot 65\,536}{2{,}68 \cdot 10^{12}}}_{\text{đọc cache: } 3{,}2} = 11{,}2 \text{ ms}$$

Thêm vào bước đó một prompt 8 192 token. Số token đi qua trọng số là $x = 8\,224$, phần tuyến tính thành $16 \cdot 10^9 \cdot 8\,224 / 692{,}7 \cdot 10^{12} = 190$ ms, và cả bước là 195 ms. Mỗi người đang đọc chờ lâu gấp 17 lần bình thường cho một token.

Đổi thứ tự không giúp được. Cho prefill chạy riêng một bước trước thì decode vẫn đứng 191 ms. Cho decode chạy trước, để prefill chờ tới khi không còn ai decode, thì ITL đẹp nhưng người gửi tài liệu có thể chờ vô hạn, và lúc prefill chạy thì mọi người cùng dừng. Bài báo Sarathi-Serve (Agrawal và cộng sự, 2024) đo điều này trên hệ thống thật: trộn nguyên một prompt dài vào batch decode kéo khoảng cách giữa hai token lên tới 28,3 lần.

Vấn đề không nằm ở thứ tự mà ở **kích thước của một đơn vị công việc**. Bước là đơn vị nhỏ nhất mà bộ lập lịch điều khiển được; chừng nào một prompt là một bước, người khác phải chờ trọn nó.

:::question stall-length

## Cắt prefill mà không đổi kết quả

Prefill không bắt buộc phải làm một lần. Attention nhân quả chỉ cho một token nhìn về phía trước nó, nên các token đầu của prompt có key và value không phụ thuộc phần sau. Tính 512 token đầu, cất key và value vào cache, rồi bước sau tính 512 token kế tiếp với cache đó: đây chính là decode, chỉ khác là mỗi lần thêm 512 token thay vì một.

Khi đã có $k$ token trong cache và khúc mới dài $c$, ma trận điểm attention có $c$ hàng, $k + c$ cột. Hàng $i$ của khúc (đếm từ 0) là token ở vị trí $k + i$ nên được nhìn các cột $j \le k + i$. Mask là một tam giác dưới có đường chéo dịch sang phải $k$ cột. Với $k = 2$, $c = 3$:

$$\begin{pmatrix} 1 & 1 & 1 & 0 & 0 \\ 1 & 1 & 1 & 1 & 0 \\ 1 & 1 & 1 & 1 & 1 \end{pmatrix}$$

Hai trường hợp quen thuộc là hai đầu của cùng công thức: $k = 0$ cho mask của prefill trọn, $c = 1$ cho một hàng toàn số 1 của decode. Quên phần dịch $k$, hoặc đánh vị trí RoPE của khúc lại từ 0, cho một kết quả sai mà không báo lỗi. Mục 8.2, bài 3 đã kiểm tra rằng prefill theo khúc cho cùng logit với một lần forward, tới sai số làm tròn.

Chỉ khúc **cuối cùng** sinh ra token. Logit ở cuối các khúc trước dự đoán những token đã có sẵn trong prompt, nên bỏ đi.

## Phần tính toán còn thừa trong bước decode

Trong một bước decode, các đơn vị tính toán phần lớn thời gian chờ đọc trọng số. Đọc rồi thì dùng cho thêm vài token nữa có tốn gì không? Phần này tính câu trả lời của mô hình, phần sau đặt số đo bên cạnh. Phần tuyến tính của một bước là

$$\max\left(\frac{2Nx}{\eta_F F},\ \frac{S}{\eta_W W}\right)$$

Chừng nào vế trái còn nhỏ hơn vế phải, tăng $x$ không làm bước dài thêm. Hai vế bằng nhau tại

$$x^* = \frac{S}{2N} \cdot \frac{\eta_F F}{\eta_W W}$$

Đây là **điểm gãy** của bước, đã gặp ở mục 18.1, bài 3 khi chọn chỗ cắt một prompt. Với trọng số BF16, $S = 2N$ byte nên $x^*$ là độ cân bằng $R = F/W$ của GPU, nhân tỉ số hai hiệu suất. H100 có $R \approx 295$, với hằng số giả định thì $x^* = 0{,}7/0{,}8 \cdot 295 = 258$ token. Trong đó $B$ token đã thuộc về các chuỗi đang decode, nên mô hình dự đoán phần còn trống cho prefill là

$$c_\text{thừa} \approx x^* - B$$

tức khoảng 226 token với $B = 32$. Có hai điều đáng để ý.

**Kích thước cache không có mặt trong công thức.** Đọc cache là một phép toán khác, chạy ở lớp attention, sau khi lớp tuyến tính xong. Nó kéo dài bước, nhưng không tạo thêm chỗ trống cho lớp tuyến tính. Trực giác "cache dài thì bước dài, nên nhét được nhiều token hơn" là sai: 32 chuỗi rỗng hay 32 chuỗi 2 048 token đều thừa cùng một lượng.

**Batch lớn ăn hết phần thừa.** Khi $B$ tới gần $x^*$, mỗi token prefill thêm vào đều kéo dài bước, khoảng $16 \cdot 10^9 / 692{,}7 \cdot 10^{12} = 23$ µs một token.

:::question free-tokens

## Đo thật: khúc nhỏ rẻ hơn, không miễn phí

$c_\text{thừa}$ là **dự đoán của mô hình**, và số đo không xác nhận chữ "thừa". Mục 17.1, bài 1 đo bước trộn trên RTX 5060 Ti (điểm gãy ở khoảng 100 token), mô hình cỡ Llama 3.2 3B, 32 chuỗi decode có 512 token trong cache. Mỗi dòng có mốc "chỉ decode" riêng, đo xen kẽ với bước trộn đó (ms):

| Khúc $c$ | Prompt đã có trong cache | Chỉ decode | Bước trộn | Thêm | Thêm trên mỗi token | Mô hình cho bước trộn |
|---|---|---|---|---|---|---|
| 32 | 0 | 27,85 | 30,97 | 3,12 | 0,10 | 25,6 |
| 96 | 0 | 27,82 | 34,51 | 6,69 | 0,07 | 28,3 |
| 128 | 0 | 27,87 | 40,18 | 12,31 | 0,10 | 33,0 |
| 256 | 0 | 28,03 | 57,26 | 29,23 | 0,11 | 51,9 |
| 128 | 2 048 | 28,13 | 51,11 | 22,98 | 0,18 | 33,6 |
| 512 | 2 048 | 28,62 | 122,29 | 93,67 | 0,18 | 90,3 |

**Khúc đầu của prompt** (bốn dòng trên) được giảm giá, không được miễn phí. Mỗi token thêm 0,07–0,11 ms, trong khi một token của prefill 1 024 token chạy riêng tốn 0,14 ms. Một phần lý do là thời gian các lớp tuyến tính đi theo **cầu thang**, nhảy ngay sau mỗi bội của 64: với $B = 32$, khúc 96 cho $x = 128$ còn trọn trong bậc, khúc 128 đã sang bậc sau. Chỗ đặt các bậc thuộc về card và thư viện đó; ta không đem nó sang H100.

**Từ khúc thứ hai trở đi** (hai dòng cuối) thì đắt hơn hẳn. Mô hình thấp 34 % và 26 %, nên **không dùng được cho các khúc này nếu không cộng thêm phần thiếu**. Phần thiếu nằm ngoài các phép nhân với trọng số; có lẽ ở attention của khúc với cache, nhưng điều đó chưa được tách ra. Trộn vẫn đáng làm: ở mọi tổ hợp đã đo, bước trộn rẻ hơn hai bước riêng 10–18 ms.

Vì vậy mỗi lời khuyên trong bài được thử thêm hai lần:

1. Công thức **bi quan**, trong đó mỗi token của khúc trả đủ giá:

$$t_\text{step} = t_0 + \frac{S}{\eta_W W} + \frac{2Nc}{\eta_F F} + \frac{\kappa\, n_\text{read}}{\eta_W W}$$

2. **Bi quan, có phụ phí khúc sau**: ở hai dòng cuối, công thức bi quan cho 45,0 và 101,4 ms, bước thật dài gấp 1,14 và 1,21 lần. Ta nhân 1,2 cho mọi bước chứa **khúc sau**, tức khúc của một prompt đã có phần đầu trong cache. Hệ số này đo ở đúng một độ dài cache, nên với prompt dài hơn hãy đo lại.

Cả hai chỉ dành cho bước trộn; một bước decode thuần vẫn dùng công thức gốc.

## Ngân sách token cho mỗi bước

Thay vì chọn độ dài khúc cho từng prompt, engine đặt một **ngân sách** $C$: tổng số token đi qua trọng số ở mỗi bước không vượt quá $C$. Sarathi-Serve tiêu ngân sách theo thứ tự cố định:

1. **Mỗi chuỗi đang decode một token.** Chúng rẻ, và có người đang nhìn.
2. **Các prompt đã bắt đầu** nhưng chưa prefill xong, theo thứ tự vào; mỗi prompt lấy nhiều nhất phần ngân sách còn lại.
3. **Request mới** từ đầu hàng đợi, cũng vậy, chừng nào còn chỗ.

Ví dụ với $C = 512$. Đang có 30 chuỗi decode, một prompt còn 700 token chưa prefill, và hai request mới dài 100 và 900 token. Bước 1: 30 token decode, 482 token của prompt dở dang. Bước 2: 30 decode, 218 token còn lại của prompt ấy (nó nhận token đầu tiên), 100 token của request thứ nhất (cũng xong), 164 token đầu của request thứ hai. Bước 3: 32 decode, 480 token tiếp theo. Mọi bước đều đúng 512 token, nên dài gần như nhau.

Thứ tự này có ba hệ quả kiểm tra được:

- **Mỗi bước chỉ để lại nhiều nhất một prompt dở dang.** Muốn bắt đầu prompt sau thì prompt trước phải lấy đủ phần của nó mà ngân sách vẫn còn. Prompt dở dang giữ bộ nhớ mà chưa cho ra token nào, nên càng ít càng tốt.
- **$C$ phải lớn hơn hoặc bằng số chuỗi tối đa.** Nếu không, có bước không đủ một token cho mỗi chuỗi decode, và những chuỗi cuối danh sách bị bỏ đói. vLLM từ chối khởi động khi `max_num_batched_tokens` nhỏ hơn `max_num_seqs`.
- **Token nháp cũng tính vào ngân sách.** Với speculative decoding $K$ token nháp, mỗi chuỗi decode tiêu $K + 1$ token thay vì một (mục 20.1, bài 1).

:::question decode-first

:::question plan-one-step

## Chọn ngân sách từ một mục tiêu ITL

Bước dài nhất có thể là bước dùng hết ngân sách. Giả sử ta hứa ITL không quá 25 ms, với 32 chuỗi giữ tổng cộng 65 536 token cache. Đặt $x = C$ rồi giải ngược:

$$C = \frac{\eta_F F}{2N}\left(t_\text{SLO} - t_0 - \frac{\kappa \sum n_i}{\eta_W W}\right) = \frac{692{,}7 \cdot 10^{12}}{16 \cdot 10^9}\,(25 - 2 - 3{,}21) \cdot 10^{-3} \approx 856$$

Với công thức bi quan, bước decode đã mất 11,2 ms và mỗi token của khúc thêm 23,1 µs, nên $c = (25 - 11{,}2) / 0{,}0231 \approx 598$ và $C = c + 32 \approx 630$. Nhưng nếu khúc ấy nối tiếp một prompt dở dang, phụ phí đưa bước lên 28–30 ms và lời hứa vỡ. Thay 25 bằng $25/1{,}2 = 20{,}8$ rồi giải lại thì còn $C \approx 450$. Prompt dài nào cũng có khúc sau, nên hãy bắt đầu từ số nhỏ nhất này rồi đo trên máy của bạn. Ba lưu ý:

- Đừng dùng cận dưới ($t_0 = 0$, $\eta = 1$) để chọn $C$. Cận dưới nói bước **không thể ngắn hơn**; một SLO cần biết bước **không dài hơn**.
- $\sum n_i$ lớn dần khi các câu trả lời dài ra, nên cùng $C$ mà ITL tăng theo. Phần đã prefill của prompt đang cắt cũng được đọc: khúc cuối của prompt 131 072 token thêm 6,4 ms. Hãy tính với lượng cache lớn nhất bạn chấp nhận.
- Khi riêng decode đã vượt mục tiêu, không có $C$ nào cứu được. Phải giảm số chuỗi.

Vì thời gian một bước không bao giờ giảm khi thêm token, ngân sách lớn nhất tìm được bằng tìm kiếm nhị phân trên bất kỳ hàm giá nào, kể cả một bảng đo. Bài tập làm đúng như vậy.

## Giá của việc cắt

**Người gửi prompt dài chờ thêm.** Prefill 8 192 token trọn một lần mất 195 ms. Với ngân sách $C$ và 32 chuỗi decode, mỗi bước chỉ tiến được $C - 32$ token:

| $C$ | Số bước | Bước đầu (ms): gốc / bi quan | Prefill xong sau (s): gốc / bi quan |
|---|---|---|---|
| 8 192 | 2 | 194 / 200 | 0,21 / 0,21 |
| 2 048 | 5 | 53 / 58 | 0,22 / 0,25 |
| 512 | 18 | 17 / 22 | 0,30 / 0,39 |
| 256 | 37 | 11 / 16 | 0,42 / 0,61 |
| 128 | 86 | 11 / 13 | 0,98 / 1,17 |
| 64 | 256 | 11 / 12 | 2,91 / 3,10 |

(Ước lượng, cache của 32 chuỗi coi như không đổi. Thêm phụ phí khúc sau, hàng 2 048 có bước dài nhất 70 ms và xong sau 0,28 s; hàng 512 là 27 ms và 0,47 s.) Từ 8 192 xuống 512, khoảng lặng giảm chín tới mười một lần, còn prefill chậm thêm từ một nửa tới gần gấp đôi. Từ 512 xuống 128, khoảng lặng chỉ giảm thêm 6–9 ms, vì riêng phần decode đã mất 11 ms, mà prefill chậm đi ba lần. Cắt nhỏ hơn nữa chỉ làm người gửi prompt chờ lâu hơn. Kết luận này đúng với cả hai công thức.

**Đọc lại phần đã cache.** Khúc thứ $j$ phải đọc cache của $j - 1$ khúc trước. Với $m = P/c$ khúc, tổng số token đọc lại là

$$c \left(0 + 1 + \dots + (m-1)\right) = c\,\frac{m(m-1)}{2} \approx \frac{P^2}{2c}$$

Với $P = 8\,192$, $c = 512$: $m = 16$, đọc lại 61 440 token, mất 3,0 ms so với 189 ms tính toán, tức 1,6 %. Với $c = 128$ là 6,7 %. Chi phí này tăng theo **bình phương** độ dài: prompt 131 072 token cắt khúc 512 đọc lại gần 16,7 triệu token, mất 0,82 s. Nhưng FLOP của attention, thứ mô hình bỏ qua, cũng tăng theo bình phương ($2 L H d_\text{head} P(P+1)$, mục 14, bài 3): ở độ dài ấy nó mất 6,5 s, thêm vào 3,0 s của lớp tuyến tính. Vậy đọc lại chiếm khoảng 9 %, và tỉ lệ này không tăng mãi.

Sarathi-Serve đo tổng chi phí cắt trên Yi-34B: nhiều nhất khoảng 25 % ở khúc 512 và gần như không đáng kể ở 2 048. Bài báo cũng gặp cầu thang: khúc 257 token chậm hơn khúc 256 tới 32 %. Thứ cần tròn là tổng số token của bước, không phải riêng khúc. Khi ngân sách được tiêu hết thì $x = C$, nên hãy chọn $C$ là bội số tròn, và đo cả hai phía.

:::question chunk-reread

## Ngân sách trên một tải trộn

Mô phỏng dưới có hai loại người dùng: chat đến 6 request/s (prompt trung vị 500 token) và tài liệu đến 0,5 request/s (prompt trung vị 12 000 token); câu trả lời trung vị 200 token; tối đa 128 chuỗi; ba phút tải. Bảng đầu dùng công thức gốc, nên **lạc quan** với mọi khúc sau. Trung bình của năm seed; trong ngoặc là khoảng nhỏ nhất–lớn nhất ở những ô dao động mạnh. ITL tính trên mọi khoảng cách, TTFT trên các request.

| $C$ | ITL p99 (ms) | ITL dài nhất (ms) | TTFT chat p50 (s) | TTFT chat p99 (s) | TTFT tài liệu p50 (s) |
|---|---|---|---|---|---|
| không giới hạn | 52 (47–59) | 667 (563–901) | 0,026 | 0,56 | 0,32 |
| 8 192 | 112 (91–136) | 197 | 0,026 | 0,48 | 0,36 |
| 2 048 | 53 | 55 | 0,026 | 0,52 | 0,37 |
| 1 024 | 30 | 32 | 0,027 | 0,61 | 0,39 |
| 512 | 18 | 19 | 0,033 | 0,81 | 0,45 |
| 256 | 12 | 13 | 0,045 | 1,3 (1,1–1,7) | 0,57 |
| 128 | 11 | 12 | 2,3 (1,4–4,8) | 8,5 (7,0–10,6) | 3,4 (2,1–5,6) |

Thông lượng gần như không đổi, 1 627–1 647 token/s, vì ở tải này engine theo kịp mọi request. Bảng có ba điều không hiển nhiên.

**p99 có thể tăng khi mọi thứ tốt lên.** Từ không giới hạn xuống 8 192, khoảng lặng dài nhất giảm hơn ba lần nhưng ITL p99 tăng gấp đôi. Vài khoảng lặng cực dài, đủ hiếm để nằm ngoài 1 %, bị chia thành nhiều khoảng lặng 200 ms, đủ nhiều để lọt vào 1 %. Nhìn một phân vị duy nhất, bạn sẽ kết luận ngược.

**Dưới một ngưỡng, TTFT sụp.** Prefill cần theo kịp tốc độ prompt đi vào. Tải này đưa vào khoảng 10 400 token prompt mỗi giây; với bước 9,7 ms, đó là 101 token mỗi bước, cộng khoảng 16 chuỗi decode là 117. Ngân sách 128 chỉ vừa nhỉnh hơn, nên hàng đợi rất dài. Điều kiện chung là

$$\frac{C - \bar{B}}{t_\text{step}} > \lambda\, \mathbb{E}[P]$$

với $\bar{B}$ là số chuỗi decode trung bình, $\lambda$ là số request đến mỗi giây và $\mathbb{E}[P]$ là độ dài prompt trung bình: vế trái là tốc độ prefill, vế phải là tốc độ prompt đi vào. Trong hai góc có $\eta_W = 0{,}6$, bước dài 12,4 ms, vế phải đòi khoảng 129 token mỗi bước chưa kể decode, và $C = 128$ làm hàng đợi dài mãi: TTFT trung vị lên 18 s.

**Chat trả tiền cho tài liệu.** TTFT p99 của chat tăng từ 0,5 lên 1,3 s khi $C$ giảm xuống 256. Prompt dở dang đi trước request mới, nên một câu hỏi ngắn tới sau một tài liệu phải chờ tài liệu ấy prefill xong. Khúc nhỏ bảo vệ người đang decode, không bảo vệ người đang xếp hàng.

### Lời khuyên có đứng vững khi khúc nhỏ không miễn phí?

Chạy lại cùng tải với công thức bi quan (phép thử 1):

| $C$ | ITL p50 (ms) | ITL p99 (ms) | TTFT chat p50 (s) | TTFT chat p99 (s) | TTFT tài liệu p50 (s) |
|---|---|---|---|---|---|
| 8 192 | 10 | 137 (112–159) | 0,032 | 0,50 | 0,37 |
| 2 048 | 10 | 59 | 0,033 | 0,62 | 0,41 |
| 1 024 | 10 | 36 | 0,035 | 0,84 | 0,48 |
| 512 | 11 | 24 | 0,055 | 1,5 (1,3–2,1) | 0,64 |
| 256 | 15 | 18 | 0,38 | 3,9 (3,0–4,9) | 1,2 |
| 128 | 12 | 14 | 17 (10–28) | 32 (26–40) | 17 (13–23) |

Hướng của mọi cột giữ nguyên, nhưng ngưỡng mà TTFT sụp dịch lên. Ở bảng trước $C = 256$ trông như lựa chọn tốt nhất; ở đây TTFT chat trung vị của nó gấp bảy lần $C = 512$. Thử thêm phụ phí khúc sau, góc xấu nhất của khoảng hằng số ($\eta_F = 0{,}5$, $\eta_W = 0{,}6$) và tải cao hơn; ô là TTFT chat p50 (s):

| Phép thử | $C = 512$ | 1 024 | 2 048 |
|---|---|---|---|
| công thức gốc | 0,033 | 0,027 | 0,026 |
| bi quan | 0,055 | 0,035 | 0,033 |
| bi quan, phụ phí | 0,092 | 0,039 | 0,035 |
| bi quan, phụ phí, góc xấu nhất | 1,2 | 0,14 | 0,06 |
| bi quan, tải gấp rưỡi | 1,1 | 0,09 | 0,05 |
| bi quan, tải gấp đôi | 16 | 4,4 | 3,4 |

Với phụ phí, $C = 256$ cho 2,3 s và 128 không còn theo kịp tải. Lời khuyên còn lại là **bắt đầu ở 1 024–2 048 rồi đo**: ở tải ban đầu, ITL p99 khi đó nằm trong 23–101 ms. Ở tải gấp đôi thì không $C$ nào cứu được, vì máy hết sức. Chỉ đi thấp hơn khi ITL bắt buộc, như mục tiêu 25 ms ở trên, và khi đó phải nhìn TTFT của chính tải mình.

:::question budget-tradeoff

## Trong vLLM 0.35.0

Prefill theo khúc bật sẵn. Ngân sách là `max_num_batched_tokens`, mặc định của server API là 2 048 trên GPU dưới 70 GiB, 8 192 trên GPU từ 70 GiB (trừ A100), và 16 384 từ 160 GiB. So với bảng trên, 8 192 nghiêng về phía TTFT; ai cần ITL đều phải tự hạ xuống.

Trong code không có dòng nào viết "decode trước". Bộ lập lịch duyệt `running` theo thứ tự vào, rồi mới tới hàng đợi. Chuỗi đang decode đã vào trước, nên tự nhiên đứng trước prompt dở dang; prompt dở dang tự nhiên đứng trước request mới.

`long_prefill_token_threshold` (mặc định 0, tức tắt) chặn số token mà một prompt dài được lấy trong một bước, để phần ngân sách còn lại đi tới các prompt ngắn đứng sau. Đó là câu trả lời cho vấn đề "chat trả tiền cho tài liệu", đổi lại có nhiều prompt dở dang cùng lúc.

Cắt khúc giới hạn khoảng lặng chứ không xóa nó: prefill và decode vẫn tranh nhau một GPU. Bước tiếp theo là cho chúng hai GPU khác nhau, và khi nào điều đó đáng giá là nội dung của mục 22.1, bài 2.

:::question too-small-budget

## Bài tập

Bạn viết phần lõi của một bộ lập lịch theo ngân sách trong `chunking.py`. Trạng thái là dữ liệu bất biến: lập kế hoạch và áp kế hoạch là hai hàm thuần, nên từng bước kiểm tra được riêng.

- `plan_step`: tiêu ngân sách theo ba bước ở trên.
- `cached_tokens_read`: $n_\text{read}$ của một kế hoạch, gồm cả phần đã prefill của prompt dở dang.
- `apply_plan`: trạng thái sau một bước và ai nhận token.
- `largest_budget`: tìm kiếm nhị phân ngân sách lớn nhất giữ được một mục tiêu ITL.

Test kiểm tra rằng ngân sách không bao giờ bị vượt, không chuỗi decode nào bị bỏ qua, mỗi bước để lại nhiều nhất một prompt dở dang, chỉ khúc cuối sinh token, và ngân sách rất lớn cho lại prefill trọn. `largest_budget` được so với cách thử từng giá trị, trên cả hàm giá có đoạn phẳng và bước nhảy, và số lần gọi hàm giá bị giới hạn.

:::exercise token-budget-planner

## Tóm tắt

- Một bước là đơn vị nhỏ nhất bộ lập lịch điều khiển được. Prompt dài trong một bước làm mọi chuỗi đang decode đứng lại suốt prefill của nó.
- Cắt prefill thành khúc cho cùng kết quả, miễn là mask và vị trí được dịch theo phần đã có trong cache (mục 8.2, bài 3).
- Mô hình một bước dự đoán bước decode còn thừa sức cho $x^* - B$ token prefill, với điểm gãy $x^*$ cỡ $R$, không phụ thuộc cache. Số đo (mục 17.1, bài 1) cho thấy khúc đầu rẻ hơn chứ không miễn phí, còn các khúc sau đắt hơn mô hình 1,35–1,52 lần, nên ngân sách phải tính cả phụ phí đó.
- Ngân sách $C$ đặt trần cho ITL: decode trước, prompt dở dang sau, request mới cuối cùng. $C$ quá nhỏ làm prefill không theo kịp tải và TTFT sụp.
- Khúc nhỏ không giúp người đang xếp hàng. Ai được đi trước trong hàng là nội dung của bài 4.
