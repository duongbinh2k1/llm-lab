# Chi phí và năng lực phục vụ

Bài 1 cho biết khi nào lời hứa bị phá. Muốn giữ lời thì cứ thuê thật nhiều GPU, cho tới khi hết tiền. Câu hỏi của bài: **với một dự báo tải, cần bao nhiêu máy, thuê theo kiểu nào, và một triệu token khi ấy tốn bao nhiêu?**

Mọi giá trong bài là **giả định**, để tính cho gọn: một GPU giá 3 đơn vị tiền mỗi giờ. Điều đáng nhớ là công thức và chỗ nó còn đúng.

## Từ giờ GPU tới giá một triệu token

GPU tính tiền theo giờ, dù nó làm gì. Gọi $c$ là giá thuê mỗi giờ, $X$ là số token GPU sinh ra mỗi giây khi bận, và $u$ là phần thời gian nó bận. Một triệu token tốn

$$\frac{10^6\, c}{3600\, X\, u} .$$

Với $c = 3$, $X = 2\,000$ token/s và $u = 0{,}5$: $3 \cdot 10^6/(3600 \cdot 1\,000) = 0{,}83$.

:::question price-from-throughput

**Token vào và token ra không cùng giá.** Mô hình bước của mục 17.1, bài 1 nói vì sao. Lấy Llama 3 8B trên H100: $N = 8 \cdot 10^9$ tham số, trọng số $S$ = 16 GB, tốc độ tính $F$ = 989,5 TFLOP/s, băng thông bộ nhớ $W$ = 3,35 TB/s. Theo các hằng số **giả định** của mục đó, GPU đạt được $\eta_F$ = 0,7 của $F$ và $\eta_W$ = 0,8 của $W$, và mỗi bước có phần cố định $t_0$ = 2 ms. Mỗi token trong KV cache chiếm $\kappa$ = 131 072 byte.

*Prefill* bị giới hạn bởi tính toán: mỗi token prompt tốn $2N/(\eta_F F) = 16 \cdot 10^9/(0{,}7 \cdot 989{,}5 \cdot 10^{12}) = 23{,}1$ µs. Điều này đúng khi bước có nhiều token hơn điểm gãy, khoảng 258, nơi tính lâu bằng đọc trọng số. Nó chưa gồm $t_0$: prompt 1 000 token đi một bước riêng thì tốn 25,1 µs mỗi token. Ở 3 mỗi giờ, một triệu token vào tốn 0,019.

*Decode* bị giới hạn bởi băng thông: mỗi bước đọc hết trọng số, và lần đọc đó chia cho $B$ chuỗi đang chạy. Mỗi token ra tốn $t_\text{step}/B$, với $t_\text{step}$ là thời gian một bước, gồm cả $t_0$. Với mỗi chuỗi dài 1 000 token:

| $B$ | GPU-giây mỗi triệu token ra | Giá mỗi triệu token ra | Gấp mấy lần token vào |
|---|---|---|---|
| 1 | 8 019 | 6,7 | 347 |
| 8 | 1 045 | 0,87 | 45 |
| 64 | 173 | 0,14 | 7,5 |
| 256 | 80 | 0,067 | 3,5 |

Khi một bảng giá API đặt token ra đắt hơn token vào, cột cuối cho một lý do kỹ thuật. Nó cũng cho thấy tỉ số ấy **không phải hằng số**: nó giảm khi $B$ tăng. Hằng số giả định cũng dời nó: với $\eta_F$ là 0,5 hoặc 0,9 và $\eta_W$ là 0,6 hoặc 0,9, tỉ số ở $B = 64$ nằm trong khoảng 4,9–12. Chuỗi dài hơn làm token ra đắt lên, vì mỗi bước phải đọc nhiều KV hơn: ở $B = 32$, dài 8 000 token thay vì 1 000, một triệu token ra tốn 640 GPU-giây thay vì 298.

**Cẩn thận với $u$.** Tải thấp làm batch **nhỏ** nhiều hơn là làm máy nghỉ. Mô phỏng vòng lặp của engine với cùng mô hình bước, mỗi request 1 000 token vào và 200 token ra: ở 2 request/s máy chỉ sinh 400 token ra mỗi giây mà đã bận 96 % thời gian (94–98 % khi đổi $\eta_F$, $\eta_W$ như trên). Lấy 2 000 token/s đo ở 10 request/s rồi nhân với 96 % thì ra giá thấp hơn sự thật gần năm lần. Cách chắc chắn là chia tiền của cả tháng cho số token **đã sinh** trong tháng.

**Chia một hóa đơn.** Trên một máy thật, prefill và decode dùng chung một hóa đơn, và cả hai còn chịu phần máy rảnh. Một cách chia là theo thời gian bận, rồi rải giờ rảnh theo cùng tỉ lệ. Lấy một giờ: 700 s prefill, 1 500 s decode, 1 400 s không có request nào, 30 triệu token vào, 8 triệu token ra.

- Prefill gánh $3 \cdot 700/2\,200 = 0{,}95$, tức 0,032 mỗi triệu token vào.
- Decode gánh $3 \cdot 1\,500/2\,200 = 2{,}05$, tức 0,26 mỗi triệu token ra.
- Kiểm tra: $30 \cdot 0{,}0318 + 8 \cdot 0{,}2557 = 3$. Không đồng nào biến mất.

Không có giờ rảnh thì cả hai giá giảm còn 61 %. Quên giờ rảnh khi so giá tự chạy với giá API là lấy giá của một máy luôn bận.

Cách chia là một **quy ước**, tổng thì không. Trong một bước vừa có khúc prefill vừa có decode, cùng một lần đọc trọng số phục vụ cả hai, nên không có câu trả lời duy nhất cho "phần này của ai". Hãy ghi quy ước ra, và chỉ tin những kết luận không đổi khi quy ước đổi. Token prompt trúng prefix cache thì gần như không tốn phép tính, chỉ tốn chỗ, nên phải đếm riêng khỏi token vào thường.

**Tốc độ nào thì được tính?** Đẩy tải lên thì $B$ tăng và giá mỗi token giảm, nhưng ITL và TTFT xấu đi. Giả sử một máy chạy 12 request/s mà chỉ 60 % đạt SLO, hoặc 10 request/s với 99 % đạt. Chia cho mọi request thì cách đầu rẻ hơn. Chia cho request **đạt SLO**: 7,2 so với 9,9 request/s, tức 0,116 so với 0,084 cho một nghìn request. Mẫu số đúng là goodput của phục vụ (mục 17.1, bài 2).

:::question cheaper-token

## Bao nhiêu máy

Trong bài này một **máy** là một server của bài 1: một engine cùng GPU của nó. Gọi $M$ là số máy, và $\mu$ là **tốc độ tối đa đạt SLO** của một máy, tính bằng request/s; "đạt SLO" nghĩa là đủ tỉ lệ request mà SLO của bài 1 đòi, ví dụ 99 %, giữ được mọi giới hạn độ trễ (mục 17.1 lấy 90 %). $\mu$ phải **đo** với đúng phân phối độ dài của tải thật, bằng tải mở (mục 17.1, bài 2). Đo với prompt 128 token thì mọi phép tính sau đó đều sai.

Số máy cho tải đỉnh $\lambda_{\max}$, với phần dự phòng dự báo $h$:

$$M_0 = \left\lceil \frac{\lambda_{\max}(1 + h)}{\mu} \right\rceil .$$

Đỉnh tính theo **phút** bận nhất. Với $\lambda_{\max} = 90$, $h = 0{,}2$ và $\mu = 10$: $\lceil 10{,}8 \rceil = 11$ máy.

**Rồi một máy hỏng.** Với 11 máy, mất một máy là mất năng lực đúng lúc cần nó. **N+1** (N ở đây là số máy cần) nghĩa là thêm một máy, để sau khi mất một máy vẫn đủ: 12. Phát hành bản mới lần lượt từng máy cũng dùng tới máy dư này, nên N+1 không đủ cho một máy hỏng **trong lúc** đang phát hành. Máy dư không cứu request gửi vào máy chết trước khi router loại nó (mục 26.1, bài 2).

**Rồi cả một vùng hỏng.** Chia máy đều cho $z$ vùng (zone). Mất vùng lớn nhất, có $\lceil M/z \rceil$ máy, mà vẫn đủ $M_0$ máy:

$$M - \lceil M / z \rceil \ge M_0 .$$

Hai vùng cần 22 máy, gấp đôi. Ba vùng cần 17: vùng lớn nhất có 6, còn lại 11. Nhiều vùng hơn thì phần dư nhỏ đi, gần $M_0/(z-1)$.

:::question zone-loss

**Cụm nhỏ cần dư nhiều hơn.** Ngay cả khi tải trung bình không đổi, số request đang chạy vẫn dao động. Giả sử request tới theo Poisson với tốc độ $\lambda$ và không ai phải chờ. Khi đó số request đang chạy cũng theo phân phối Poisson, với trung bình $\bar{B} = \lambda \bar{w}$ theo định luật Little (mục 17.1, bài 2), trong đó $\bar{w}$ là thời gian chạy trung bình của một request. Độ lệch chuẩn là $\sqrt{\bar{B}}$, nên dao động **tương đối** là $1/\sqrt{\bar{B}}$: cụm càng lớn, phần phải để dư càng nhỏ.

Lấy máy chạy được tối đa 64 request cùng lúc, tức có 64 **chỗ**, và đòi số request vượt số chỗ không quá 1 % thời gian. Tính chính xác từ phân phối Poisson:

| Số máy | Số chỗ | Số request đang chạy trung bình, tối đa | Phần chỗ được dùng |
|---|---|---|---|
| 1 | 64 | 47,7 | 75 % |
| 4 | 256 | 221 | 86 % |
| 16 | 1 024 | 952 | 93 % |
| 64 | 4 096 | 3 950 | 96 % |

Vì vậy mười dịch vụ nhỏ, mỗi dịch vụ một cụm riêng, tốn hơn một cụm chung. Bảng giả định router luôn tìm ra chỗ trống. Router với thông tin cũ (mục 26.1, bài 2) đạt ít hơn. Tải thật còn dao động mạnh hơn Poisson, nên coi bảng này là cận lạc quan.

## Tự động thêm máy, và cái giá của khởi động chậm

Giữ số máy của giờ cao điểm suốt 24 giờ là trả tiền cho máy rảnh. **Autoscaling** thêm và bớt máy theo tải. Nhưng máy phục vụ LLM khởi động chậm. Thời gian khởi động $\tau$ gồm (thời gian chờ và tốc độ chép là **giả định**):

1. Xin một node có GPU: vài phút, hoặc không có máy nào.
2. Kéo image: 10 GB ở 100 MB/s là 100 s.
3. Nạp trọng số: 140 GB (mô hình 70B, 16 bit) ở 1 GB/s là 140 s.
4. Khởi động engine: cấp phát KV cache, biên dịch, chạy thử vài request trước khi nhận tải thật.

Cộng vào $\tau$ cả thời gian để **thấy** tải tăng: bộ co giãn của Kubernetes ở dưới mặc định tính lại mỗi 15 giây, trên số đo đã cũ hơn thế. Giảm $\tau$ thường rẻ hơn thêm máy dư: giữ image và trọng số sẵn trên đĩa của node, giữ vài node chờ.

**Dư bao nhiêu thì đủ?** Trong lúc máy mới khởi động, chỉ có máy cũ. Gọi **mức dùng** $\rho$ là tải chia cho tổng năng lực $M\mu$; nó khác phần thời gian bận $u$, vì một GPU bận suốt vẫn có thể nhận thêm request. Nếu tải có thể tăng thêm một phần $g$ trong khoảng $\tau$, thì để không ai phải chờ cần $\rho(1 + g) \le 1$, tức

$$\rho \le \frac{1}{1 + g} .$$

Vậy mức dùng mục tiêu không phải một con số để tra. Nó đến từ **mức tăng tải trong thời gian khởi động**. Tải tăng 50 % trong mười phút và máy cần mười phút: mục tiêu tối đa là 67 %. Máy cần hai phút, lúc đó tải mới tăng 10 %: 91 % là đủ.

**Không đủ thì trả giá thế nào?** Tải nhảy từ 40 lên 80 request/s. Đang có 5 máy, mỗi máy 10 request/s; 5 máy nữa được gọi ngay và sẵn sàng sau 8 phút.

- Trong 8 phút, mỗi giây dồn lại $80 - 50 = 30$ request: hàng đợi lên tới $30 \cdot 480 = 14\,400$.
- Sau đó năng lực là 100, dư 20 mỗi giây: cần $14\,400/20 = 720$ s nữa mới hết hàng đợi.
- Request chờ lâu nhất đợi 180 s. Nó tới ở giây 300, sau $80 \cdot 300 = 24\,000$ request khác, đúng bằng số mà năm máy cũ phục vụ được trong 480 s. Ai tới sau nó thì đã có máy mới giúp.

Máy tới sau 8 phút, nhưng người dùng chịu **20 phút**. Hàng đợi vơi chậm vì cụm mới chỉ dư 20 request/s so với tải. Vì vậy hàng đợi phải có trần: từ chối sớm (mục 25.1, bài 1) tốt hơn phục vụ những người đã bỏ đi.

:::question queue-after-jump

**Một ngày mô phỏng.** Tải hình sin từ 20 tới 100 request/s, đỉnh lúc 15 giờ. Từ 9 giờ tới 10 giờ có thêm 50 %, tăng dần trong năm phút đầu. Một máy phục vụ 600 request mỗi phút. Cuối mỗi phút, số máy cần là số request tới trong phút ấy cộng số đang đợi, chia cho $600 \times$ mục tiêu, làm tròn lên. Chỉ bớt máy khi năm phút liền không cần tới nó.

Mô phỏng tất định, coi request như chất lỏng. Mỗi ô là số giờ máy phải trả trong ngày, rồi phần request **phải chờ**, tức là tới trong một phút mà cuối phút vẫn còn hàng đợi:

| Khởi động | Mục tiêu 95 % | 80 % | 65 % |
|---|---|---|---|
| 2 phút | 169 giờ máy; 0,4 % phải chờ | 197; 0 | 241; 0 |
| 10 phút | 173; 1,5 % | 199; 1,1 % | 241; 0 |
| 20 phút | 182; 3,6 % | 205; 2,6 % | 241; 0,9 % |

Vậy mục tiêu cao nhất mà không ai phải chờ là bao nhiêu? Chạy lại với mục tiêu cách nhau 1 điểm phần trăm; $g$ là mức tăng tải lớn nhất của ngày này trong khoảng $\tau$. Để so công bằng, cụm cố định cũng chỉ hứa đúng điều ấy: 11 máy cho đỉnh 105 request/s, không dự phòng, không N+1, tức **264 giờ máy**.

| Khởi động | $g$ | $1/(1+g)$ | Mục tiêu cao nhất, mô phỏng | Giờ máy | Tiết kiệm so với 264 |
|---|---|---|---|---|---|
| 2 phút | 21 % | 83 % | 85 % | 186 | 30 % |
| 10 phút | 54 % | 65 % | 65 % | 241 | 9 % |
| 20 phút | 59 % | 63 % | 63 % | 246 | 7 % |

Công thức đoán đúng trong vòng 2 điểm. Kết quả phụ thuộc vào cú nhảy lúc 9 giờ: nó buộc cụm giữ mức dư ấy **cả ngày**. Bỏ cú nhảy đi, khởi động 20 phút vẫn tiết kiệm 30 % (169 so với 240 giờ máy của 10 máy cố định). Dời cú nhảy tới đỉnh 15 giờ thì tiết kiệm 38 %, vì cụm cố định cũng phải lớn hơn (15 máy). Mô phỏng bỏ qua dao động ngẫu nhiên, máy hỏng và việc xin máy bị từ chối, nên thực tế phải đặt mục tiêu thấp hơn.

**Co giãn theo tín hiệu nào?** HPA (Horizontal Pod Autoscaler), bộ co giãn của Kubernetes, tính

$$M' = \left\lceil M \cdot \frac{\text{giá trị đo trung bình}}{\text{mục tiêu}} \right\rceil,$$

và đứng yên khi tỉ số cách 1 không quá 0,1. Công thức ngầm coi giá trị đo **tỉ lệ thuận với tải trên mỗi máy**. Ba tín hiệu quen thuộc không như vậy.

- *GPU utilisation của `nvidia-smi`* gần 100 % ngay khi chỉ có một request (mục 14, bài 4).
- *Tỉ lệ KV cache đã dùng* và *số chuỗi đang chạy* tăng theo tải rồi **chạm trần**. Với mục tiêu 80 %, tỉ số tối đa là 1,25, dù hàng đợi dài mười nghìn. Cần 20 máy mà đang có 5 thì phải qua 5, 7, 9, 12, 15, 19, 24: sáu vòng. Nếu mỗi vòng phải đợi máy của vòng trước, với $\tau$ là 8 phút, đó là 48 phút.
- *TTFT* chỉ xấu đi khi đã muộn, và tăng vọt, không theo tỉ lệ.

Tín hiệu dùng được là tổng **số đang chạy và số đang chờ** trên mỗi máy, miễn là hàng đợi không có trần. Nếu có, tổng ấy cũng chạm trần: hãy dùng tốc độ request tới chia cho $\mu$, đo ở router và đếm cả request **bị từ chối**. Tải của ngày lặp lại, nên hãy thêm máy theo **lịch**, trước giờ cao điểm: với phần tải dự báo được, không ai phải chờ máy khởi động.

**Bớt máy thì chậm lại.** Thêm nhầm một máy tốn vài phút tiền; bớt nhầm một máy tốn cả $\tau$ để lấy lại. HPA vì thế mặc định lấy đề nghị **cao nhất** trong năm phút qua khi giảm. Máy bị bớt phải trả lời xong các request đang chạy trước khi tắt (mục 26.1, bài 2), và prefix cache của nó mất theo.

:::question scaling-signal

## Đặt trước hay thuê theo giờ

Nhà cung cấp bán cùng một máy theo hai kiểu: **theo giờ** (on-demand) với giá $d$, hoặc **đặt trước** (reserved) một thời gian dài với giá $r < d$, trả cả khi không dùng.

Xếp các máy thành lớp. Lớp $k$ là máy thứ $k$, chỉ cần tới trong những giờ mà nhu cầu ít nhất là $k$. Gọi $H$ là tổng số giờ, $H_k$ là số giờ như vậy. Đặt trước lớp $k$ tốn $rH$; thuê theo giờ tốn $dH_k$. Vậy đặt trước khi

$$\frac{H_k}{H} > \frac{r}{d} .$$

$H_k$ không bao giờ tăng khi $k$ tăng, nên tập các lớp nên đặt trước luôn là $1, 2, \dots, k^*$. Chỉ cần dừng ở lớp đầu tiên không đạt.

Một ngày cần, theo từng giờ: 4, 3, 3, 2, 2, 3, 4, 6, 8, 10, 11, 12, 12, 12, 11, 11, 10, 10, 9, 9, 8, 7, 6, 5. Với $r/d = 0{,}6$: lớp 6 cần trong 16 trên 24 giờ, 67 %, nên đặt. Lớp 7 cần 14 giờ, 58 %, nên thuê. Lấy $d = 1$, chi phí mỗi ngày:

| Cách thuê | Chi phí |
|---|---|
| Mọi máy theo giờ | 178 |
| Đặt trước 12 máy, đủ cho đỉnh | 172,8 |
| Đặt trước 6 máy, phần còn lại theo giờ | **142,4** |

Nhu cầu ở đây là số máy autoscaler **giữ**, gồm cả máy dư, không phải số máy tải cần. Công thức không biết hai điều:

- Đặt trước một năm là cược vào nhu cầu của **cả năm**: $H_k/H$ phải là phần giờ kỳ vọng trên cả kỳ hạn, không phải của tháng vừa qua. Đặt thêm thì lúc nào cũng được, trả lại thì không, nên khi chưa chắc, chỉ đặt những lớp cao hơn hẳn $r/d$.
- Máy theo giờ có thể **không có** đúng lúc cao điểm, khi mọi người cùng cần. Nếu thiếu một lớp là SLO vỡ, hãy đặt trước lớp đó, kể cả khi phép tính nói không.

Kiểu thứ ba là **spot**: rẻ hơn, nhưng có thể bị lấy lại; AWS báo trước hai phút. Nó hợp với việc làm lại được, như sinh dữ liệu theo lô. Theo tài liệu của AWS, máy spot cùng loại trong một vùng lấy từ chung một nguồn máy trống. Nguồn ấy cạn thì nhiều máy có thể mất **cùng lúc**, và N+1 không che được.

:::question reserve-layers

## Tự chạy hay gọi API

API tính tiền theo token: không dùng thì không trả. Tự chạy thì trả một phần cố định $A$ (người trực, giám sát, máy dự phòng) và một phần theo máy. Gọi $p$ là giá API trung bình mỗi token theo đúng tỉ lệ vào/ra của tải, và $c_t$ là tiền máy mỗi token ở **mức dùng thật**. Hòa vốn khi $pV = A + c_tV$:

$$V^* \approx \frac{A}{p - c_t} \qquad \text{khi } p > c_t .$$

Khi $c_t \ge p$ và mức dùng không đổi thì **không** khối lượng nào làm tự chạy rẻ hơn. Tăng tải chỉ giúp qua việc nâng mức dùng, và giúp có hạn: từ 75 % lên 96 % như bảng số chỗ ở trên, $c_t$ giảm khoảng 22 %.

Chỉ là xấp xỉ, vì máy mua theo chiếc: chi phí tự chạy là hàm bậc thang. Quanh điểm hòa vốn, bên rẻ hơn có thể đổi qua đổi lại mỗi lần cần thêm một máy. Bài tập tính hai đầu của khoảng ấy.

Ví dụ, mọi giá là giả định: máy 2 190 mỗi tháng (3 mỗi giờ, 730 giờ), $\mu$ = 10 request/s, mỗi request 1 000 token vào và 200 token ra, một máy dự phòng, người và công cụ 20 000 mỗi tháng.

| Mức dùng trung bình | Giá API mỗi triệu token | Tiền máy mỗi triệu token | Hòa vốn, tỉ token mỗi tháng | Bằng tải trung bình |
|---|---|---|---|---|
| 50 % | 0,4 | 0,14 | 88 | 28 request/s |
| 50 % | 1,0 | 0,14 | 27 | 8,4 request/s |
| 50 % | 0,2 | 0,14 | 374–396 | khoảng 120 request/s |
| 25 % | 0,4 | 0,28 | 187–198 | khoảng 60 request/s |
| 10 % | 0,4 | 0,69 | không bao giờ, nếu mức dùng vẫn là 10 % | – |

Bỏ phần người ra khỏi dòng đầu, hòa vốn rơi xuống 11–16 tỉ, giảm hơn năm lần. Một bản tính quên người trực vì vậy luôn nghiêng về tự chạy. Trước khi tin một bản so sánh, hỏi ba điều: mức dùng là thật hay giả sử, người trực có trong đó không, và hai bên có cùng chất lượng và cùng SLO không.

Bảng cũng chỉ đúng khi API bán đúng mô hình bạn cần. Dữ liệu không được rời khỏi hệ thống, mô hình tự tinh chỉnh, hay SLO mà API không hứa là những lý do tự chạy không nằm trong phép chia này. Tải nhỏ và thất thường thì thường nghiêng về API.

:::question self-host-claims

## Ghép thành một kế hoạch

1. Viết SLO, rồi đo $\mu$ của một máy tại SLO đó với phân phối độ dài thật.
2. Dự báo tải theo giờ, và ghi mức tăng nhanh nhất trong một khoảng $\tau$. Dự báo cả số token mỗi request.
3. Tính số máy cho đỉnh, cộng N+1 hoặc mất vùng.
4. Chọn mục tiêu của autoscaler không quá $1/(1+g)$, và thêm máy theo lịch cho phần dự báo được.
5. Lấy nhu cầu từng giờ sau bước 4 để quyết định số máy đặt trước.
6. Chia tổng tiền cho số request đạt SLO. Tới đây mới so với API.
7. Mỗi tháng so dự báo với thực tế; có bản mô hình hay engine mới thì đo lại $\mu$.

## Bài tập

Bạn viết một bộ lập kế hoạch trong `capacity.py`. Mọi giá, tốc độ và năng lực là tham số.

- `token_prices`: chia một hóa đơn, kể cả giờ rảnh, cho token vào và token ra.
- `fleet_size`: số máy nhỏ nhất chịu được mất máy dự phòng hoặc mất một vùng.
- `fleet_cost`, `best_reserved`: chi phí của một ngày và số máy nên đặt trước.
- `desired_replicas`, `simulate_fleet`: luật của HPA, và một cụm có khởi động chậm.
- `self_hosting_cost`, `break_even`: hàm bậc thang và khoảng hòa vốn của nó.

Test kiểm tra rằng hóa đơn chia ra cộng lại vẫn đủ, `fleet_size` và `best_reserved` so với cách thử mọi khả năng, khoảng hòa vốn so với việc quét hàng nghìn khối lượng, và từng bước của mô phỏng: máy đang khởi động đã phải trả tiền nhưng chưa phục vụ, không gọi hai lần cùng một máy, và chỉ bớt máy sau đủ số bước chờ.

:::exercise capacity-planner

## Tóm tắt

- Giá mỗi token là giá giờ GPU chia cho số token **thật sự** sinh ra, kể cả giờ rảnh. Token ra đắt hơn token vào vì mỗi bước decode đọc cả trọng số; tỉ số giảm khi $B$ tăng (mục 17.1, bài 1).
- Số máy tính từ đỉnh và từ $\mu$ đo tại SLO, cộng phần chịu hỏng. Cụm nhỏ cần dư nhiều hơn.
- Mức dùng mục tiêu tối đa là $1/(1+g)$, với $g$ là mức tăng tải trong thời gian khởi động. Co giãn theo tín hiệu không có trần.
- Đặt trước lớp máy thứ $k$ khi phần giờ cần nó lớn hơn tỉ số giá $r/d$.
- Tự chạy chỉ hòa vốn khi tiền máy mỗi token, ở mức dùng thật, thấp hơn giá API. Tính cả người trực: họ nhận cảnh báo của bài 1.
