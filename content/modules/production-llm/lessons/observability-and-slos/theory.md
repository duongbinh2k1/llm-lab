# Quan sát hệ thống và SLO

Một dịch vụ LLM hứa rằng 99,9 % request được trả lời, và token đầu tới trong một giây. Dịch vụ ấy chạy trên năm mươi server, nhận hàng triệu request mỗi ngày. Mục 17.1, bài 2 định nghĩa TTFT, ITL và goodput từ mọi dấu thời gian; trên production ta chỉ giữ vài bộ đếm. Câu hỏi của bài: **từ những bộ đếm rẻ ấy, làm sao biết lời hứa còn được giữ, và lúc nào thì phải đánh thức một người?**

## Ba loại tín hiệu

- **Metric** là một con số theo thời gian: số request đang chờ, số token đã sinh. Nó trả lời *bao nhiêu, từ lúc nào*. Giá phụ thuộc số **chuỗi thời gian** (time series), không phụ thuộc số request.
- **Trace** là đường đi của **một** request: một cây gồm các khoảng thời gian (span), mỗi span là một việc. Nó trả lời *chậm ở đâu*. Giá tỉ lệ với số request được giữ lại.
- **Log** là các sự kiện rời rạc có nội dung. Nó trả lời *chính xác chuyện gì đã xảy ra*. Giá tỉ lệ với số sự kiện.

**Đếm chuỗi thời gian.** Prometheus, hệ thống thu metric mà vLLM hỗ trợ sẵn, đọc đều đặn các con số của từng server và lưu mỗi con số thành một chuỗi. Độ trễ được ghi bằng **histogram**: số lần đo rơi vào từng khoảng (**bucket**) giữa các ranh giới chọn trước. Histogram TTFT của vLLM 0.35.0 có 22 ranh giới, mỗi ranh giới một chuỗi; thêm bucket $+\infty$, tổng các giá trị và số lần đo là 25 chuỗi mỗi server.

Mỗi tổ hợp giá trị của các nhãn (label) là một bộ chuỗi riêng. Năm mươi server là 1 250 chuỗi, không đáng kể. Thêm nhãn `tenant` với 10 000 khách: 12,5 triệu. Vì vậy id của request, của người dùng, hay chuỗi prompt không bao giờ được làm nhãn; chúng thuộc về trace và log. Nhãn chỉ dành cho thứ có ít giá trị và biết trước: mô hình, vùng, lớp dịch vụ.

**Một dòng token thì trace thế nào?** Một span cho mỗi token thì quá nhiều: một triệu request mỗi ngày, mỗi câu trả lời 300 token, là 300 triệu span. Hãy ghi một span cho mỗi **pha** (chờ, prefill, decode), kèm thuộc tính như số token prompt, số token trúng cache, khoảng lặng dài nhất.

Giữ trace nào? Lấy ngẫu nhiên 1 % lúc request tới (head sampling) thì rẻ, nhưng bỏ mất 99 % số request hỏng. Chọn sau khi request xong (tail sampling) giữ được mọi request lỗi hay chậm, nhưng cần nơi tạm giữ span của những request chưa xong.

:::warning
Prompt và câu trả lời là dữ liệu của người dùng, thường có thông tin cá nhân. Mặc định chỉ ghi độ dài, phiên bản mô hình và lý do kết thúc. Ghi nội dung thì cần sự đồng ý, hạn xóa và quyền đọc riêng.
:::

:::question series-count

## Phân vị không cộng được

Mỗi server có thể tự tính p99 rồi gửi về. Con số ấy vô dụng ngay khi có server thứ hai. Server A nhận 9 000 request: 8 100 cái có TTFT 0,2 s, 855 cái 0,4 s, 45 cái 0,9 s. B đang có vấn đề và chỉ nhận 100 request: 50 cái 0,4 s, 40 cái 2 s, 10 cái 4 s. Ở đây phân vị $q$ là giá trị nhỏ nhất sao cho ít nhất một phần $q$ số request không vượt quá nó.

- p99 của A: request thứ 8 910, tức **0,4 s**.
- p99 của B: request thứ 99, tức **4 s**.
- p99 của cả 9 100 request: request thứ 9 009. Có $8\,955 + 50 = 9\,005$ request không quá 0,4 s, nên nó là **0,9 s**.

Trung bình của hai p99 là 2,2 s, gấp hơn hai lần giá trị thật. Trung bình có trọng số theo số request là 0,44 s, chưa tới một nửa. Không phép tính nào trên hai số 0,4 và 4 cho ra 0,9, vì thông tin cần thiết (có bao nhiêu request của A nằm trên 0,4 s) đã mất. Gộp p99 của từng phút thành p99 của một ngày cũng sai y như vậy.

Số đếm thì cộng được: "bao nhiêu request không quá 1 s" của hai server cộng lại đúng bằng số đếm chung. Vậy hãy gửi số đếm, và chỉ tính phân vị ở bước **cuối cùng**.

:::question average-of-p99

## Histogram và sai số của nó

Chọn trước các ranh giới $b_1 < b_2 < \dots < b_k$. Với mỗi ranh giới, server giữ một bộ đếm số lần đo **không vượt quá** $b_i$, cộng một bộ đếm cho mọi lần đo (ranh giới $+\infty$). Đó là histogram **tích lũy**. Hai histogram có cùng ranh giới thì cộng từng bộ đếm.

**Bộ đếm chỉ tăng**, và về 0 khi tiến trình khởi động lại. Muốn biết chuyện gì xảy ra trong năm phút, ta lấy hiệu của hai lần đọc. Nếu một bucket chứa ít lần đo hơn lần trước thì đã có một lần khởi động lại, và mọi thứ trong lần đọc sau đều là mới. Phải xét từng bucket, vì số tích lũy có thể không giảm ở đâu cả: từ 5; 9 sang 9; 9, bucket thứ hai đã tụt từ 4 về 0.

Từ đó có một thứ tự bắt buộc: tính phần tăng của **từng server** trước, cộng các server sau. Cộng trước thì tổng **tụt** khi một server khởi động lại, và phép tính tưởng mọi server cùng về 0. Với 50 server đã đếm 17 280 mỗi máy, 49 máy thêm 300 và một máy khởi động lại rồi đếm 150, phần tăng 14 850 thành 861 570.

(Những gì server đếm giữa lần đọc cuối và lúc chết thì mất hẳn. Bộ đếm kịp vượt giá trị cũ trước lần đọc sau thì lần khởi động lại không để lại dấu vết. Đọc thường xuyên làm cả hai hiếm đi.)

**Từ bộ đếm tới phân vị.** Có tất cả $m$ lần đo. Prometheus tính hạng $q\,m$, tìm bucket đầu tiên có số đếm tích lũy đạt hạng ấy, rồi **nội suy thẳng**: coi các lần đo rải đều trong bucket. Với bucket $(b_{i-1}, b_i]$, và $C_i$ là số đếm tích lũy tại $b_i$,

$$\hat{x}_q = b_{i-1} + (b_i - b_{i-1})\,\frac{q\,m - C_{i-1}}{C_i - C_{i-1}} .$$

Bucket đầu tiên bắt đầu từ 0. Ví dụ: ranh giới 0,25; 0,5; 1; 2,5; 5, và hai server ở trên. Số đếm chung là 8 100; 9 005; 9 050; 9 090; 9 100. Hạng của p99 là 9 009, rơi vào bucket $(0{,}5;\ 1]$, nên $\hat{x} = 0{,}5 + 0{,}5 \cdot 4/45 = 0{,}54$ s. Giá trị thật là 0,9.

**Sai bao nhiêu?** Gọi $x_q$ là phân vị thật, tức lần đo thứ $\lceil q m \rceil$. Số đếm là số nguyên, nên $C_i \ge q m$ khi và chỉ khi $C_i \ge \lceil q m\rceil$. Vậy bucket được chọn chính là bucket chứa $x_q$, và

$$|\hat{x}_q - x_q| \le b_i - b_{i-1}.$$

Lời hứa chỉ có thế: đúng **bucket**. Nếu các ranh giới tăng theo tỉ lệ cố định $b_i = \gamma\, b_{i-1}$, cận này thành sai số tương đối: $\hat{x}_q / x_q$ nằm giữa $1/\gamma$ và $\gamma$, trừ bucket đầu (bắt đầu từ 0) và bucket $+\infty$.

Bảng dưới tính từ hàm phân phối, không lấy mẫu, nên mọi sai số đều do bucket. Phân phối 1 là log-chuẩn, trung vị 0,3 s, $\sigma = 0{,}6$. Phân phối 2 trộn 95 % request nhanh (trung vị 0,12 s, $\sigma = 0{,}4$) với 5 % phải xếp hàng (trung vị 3 s, $\sigma = 0{,}3$).

| | Thật (s) | 22 ranh giới của vLLM (s) | Bucket của vLLM | 26 ranh giới, $\gamma = 1{,}25$ (s) |
|---|---|---|---|---|
| Phân phối 1, p50 | 0,300 | 0,321 (+7 %) | 0,25–0,5 | 0,300 |
| p95 | 0,805 | 0,832 (+3 %) | 0,75–1 | 0,824 (+2 %) |
| p99 | 1,21 | **1,84 (+52 %)** | 1–2,5 | 1,25 (+3 %) |
| Phân phối 2, p50 | 0,123 | 0,147 (+19 %) | 0,1–0,25 | 0,123 |
| p95 | 0,840 | 0,813 (−3 %) | 0,75–1 | 0,849 (+1 %) |
| p99 | 3,86 | 4,43 (+15 %) | 2,5–5 | 3,95 (+2 %) |

Sai nhiều nhất là p99 của phân phối 1 và **p50** của phân phối 2: cả hai nằm gần mép trái của một bucket có mép phải gấp 2,5 lần mép trái. Cột cuối chỉ phủ từ 0,05 tới 13 s. Prometheus nay có thêm **native histogram**, tự chọn ranh giới theo cấp số nhân; cận sai số ở trên vẫn áp dụng, với $\gamma$ do độ phân giải quyết định.

**Bucket cuối là một cái trần.** Khi phân vị rơi vào bucket $+\infty$, Prometheus trả về ranh giới hữu hạn lớn nhất. Đo phân phối 2 với các ranh giới 0,1; 0,25; 0,5; 1 thì p99 là đúng 1 s, và sẽ vẫn là 1 s khi người dùng đợi mười phút.

**Cho SLO thì đừng dùng phân vị.** Câu "99 % request có TTFT không quá 1 s" chỉ cần số đếm tại ranh giới 1 s, và số đếm ấy **chính xác**. Giới hạn 2 s thì không phải ranh giới của vLLM: nội suy giữa 1 và 2,5 s cho phân phối 1 ra 99,24 %, trong khi sự thật là 99,92 %. Với SLO 99,5 %, đó là báo động cho một lời hứa đang được giữ. Vậy chọn SLO trước, rồi đặt ranh giới đúng vào đó; vLLM cho đặt lại.

:::question bucket-quantile

## SLI, SLO và ngân sách lỗi

**SLI** (service level indicator) là số đo của lời hứa, thường là một tỉ lệ:

$$\text{SLI} = \frac{\text{số sự kiện tốt}}{\text{số sự kiện hợp lệ}} .$$

**SLO** là mức SLI phải đạt trên một quãng dài $D$, ví dụ 99,9 % trong 30 ngày. (Mục 17.1, bài 2 gọi giới hạn cho từng request là SLO; ở đây giới hạn ấy chỉ định nghĩa sự kiện tốt.) Phần còn lại, $\varepsilon = 1 - \text{SLO}$, là **ngân sách lỗi** (error budget): số sự kiện được phép hỏng. Mười triệu request mỗi 30 ngày với SLO 99,9 % là mười nghìn request, hay 43,2 phút hỏng hoàn toàn nếu tải đều.

Còn nhiều ngân sách thì cứ phát hành, hết thì dừng thay đổi và sửa độ tin cậy.

**Cái gì là hợp lệ, cái gì là tốt?** Với giới hạn TTFT 1 s:

| Request | Đếm thế nào | Vì sao |
|---|---|---|
| Trả lời xong, token đầu sau 0,4 s | tốt | |
| Trả lời xong, token đầu sau 3 s | xấu | đúng nội dung, sai lời hứa |
| Bị từ chối vì quá tải (429, 503) | xấu | người dùng không được phục vụ |
| Lỗi giữa chừng, sau token đầu | xấu | một nửa câu trả lời không phải câu trả lời |
| JSON hỏng, vượt giới hạn ngữ cảnh (400) | không đếm | lỗi của phía gọi |
| Người dùng hủy sau 0,3 s, chưa có token | không đếm | ta chưa kịp giữ hay phá lời hứa |
| Người dùng hủy sau 20 s, chưa có token | xấu | họ bỏ đi **vì** ta chậm |

Dòng cuối là cái bẫy lớn nhất. Trong vLLM 0.35.0, histogram TTFT chỉ ghi khi token đầu **ra đời**. Request bị hủy trong hàng đợi, bị từ chối, hay kẹt mãi mãi đều không có mặt trong đó. Khi nhiều người bỏ hàng đợi, TTFT của những người ở lại có thể vẫn đẹp. Vì vậy SLI nên đo ở router, nơi thấy mọi request, và mẫu số là mọi request **tới**, trừ hai loại không đếm trong bảng.

**Đơn vị của sự kiện.** Mục 17.1, bài 2 cho thấy khoảng lặng làm hỏng trải nghiệm mà TPOT không thấy. Nếu sự kiện là **khoảng cách**, một câu trả lời 500 khoảng cách với một lần đứng 3 s có 99,8 % khoảng cách tốt. Nếu sự kiện là **request**, và tốt nghĩa là mọi khoảng cách không quá 1 s, request ấy là xấu. Danh sách metric của vLLM 0.35.0 có histogram ITL trên khoảng cách nhưng không có "khoảng lặng dài nhất của mỗi request": phải tự đo ở router.

:::question valid-events

## Tốc độ đốt ngân sách

Không thể đợi tới cuối tháng mới biết SLO vỡ. Cũng không thể báo động mỗi khi tỉ lệ lỗi vượt $\varepsilon$: *The Site Reliability Workbook* của Google (sổ tay SRE, chương 5) tính rằng luật ấy với cửa sổ 10 phút có thể kêu tới 144 lần mỗi ngày trong khi SLO vẫn được giữ.

Gọi $e$ là tỉ lệ lỗi trong một cửa sổ. **Tốc độ đốt** (burn rate) là

$$\beta = \frac{e}{\varepsilon} .$$

Với tải đều, ngân sách cạn sau $D/\beta$: $\beta = 1$ là đúng cuối kỳ, $\beta = 10$ là sau 3 ngày.

**Ngưỡng từ đâu ra.** Ta muốn báo theo **thiệt hại**: khi đã mất một phần $\phi$ của ngân sách. Trong cửa sổ dài $w$, tải đều với tốc độ đốt $\beta$ thì mất $\beta w / D$ ngân sách. Đặt bằng $\phi$:

$$\beta^* = \phi\,\frac{D}{w} .$$

Mất 2 % trong một giờ: $0{,}02 \cdot 720 = 14{,}4$. Mất 5 % trong 6 giờ: 6. Mất 10 % trong 3 ngày: 1. Đó là ba ngưỡng mà sổ tay SRE đề nghị làm điểm khởi đầu: hai luật đầu gọi người dậy, luật thứ ba chỉ tạo một việc cần làm trong giờ hành chính. Khi tải có ngày đêm, từ 20 tới 100 request/s với trung bình 60, cùng ngưỡng 14,4 ấy ứng với 3,3 % ngân sách lúc cao điểm và 0,7 % lúc vắng nhất.

**Bao lâu thì kêu?** Sự cố có tỉ lệ lỗi $e$ bắt đầu lúc 0, trước đó sạch. Sau $t < w$, tỉ lệ lỗi của cửa sổ là $e\,t/w$. Nó chạm ngưỡng $\beta^*\varepsilon$ khi

$$t = \frac{\beta^* \varepsilon}{e}\, w = \frac{\beta^*}{\beta}\, w .$$

Hỏng 10 % request ($\beta = 100$) thì luật một giờ kêu sau $0{,}144 \cdot 60 = 8{,}6$ phút. Hỏng hết thì sau 52 giây. Với tải đều, lúc kêu luôn đã mất đúng $\phi$. Nếu $\beta \le \beta^*$, luật ấy không bao giờ kêu; việc đó để cho luật có cửa sổ dài hơn.

:::question burn-threshold

**Cửa sổ ngắn để biết khi nào thôi.** Sự cố đã hết, nhưng cửa sổ một giờ còn chứa nó, nên cảnh báo còn kêu gần một giờ. Vậy đòi thêm rằng một cửa sổ **ngắn** cũng vượt cùng ngưỡng. Cửa sổ dài nói "đã mất đủ nhiều để đáng dậy", cửa sổ ngắn nói "và vẫn đang mất". Sổ tay SRE lấy cửa sổ ngắn bằng 1/12 cửa sổ dài.

Mô phỏng từng phút với tải đều, SLO 99,9 % trên 30 ngày. Mỗi ô là số phút từ lúc sự cố bắt đầu tới lúc kêu, rồi số phút từ lúc sự cố hết tới lúc im:

| Sự cố | Mất ngân sách | 5 phút, $\beta > 1$ | 1 giờ, $\beta > 14{,}4$ | 1 giờ **và** 5 phút, 14,4 | 6 giờ và 30 phút, 6 | 3 ngày và 6 giờ, 1 |
|---|---|---|---|---|---|---|
| Hỏng 100 %, 10 phút | 23 % | 1 / 5 | 1 / 60 | 1 / 5 | 3 / 30 | 5 / 360 |
| Hỏng 10 %, 30 phút | 6,9 % | 1 / 5 | 9 / 52 | 9 / 5 | 22 / 29 | không |
| Hỏng 2 %, 90 phút | 4,2 % | 1 / 5 | 44 / 17 | 44 / 2 | không | không |
| Hỏng 2 %, 30 phút | 1,4 % | 1 / 5 | không | không | không | không |
| Hỏng 0,2 %, 3 ngày | 20 % | 3 / 3 | không | không | không | 2 161 / 180 |

Luật đầu nhanh nhất và vô dụng: nó kêu y như nhau cho sự cố mất 1,4 % và 23 % ngân sách. Dòng cuối là lý do phải có luật ba ngày: các luật 1 giờ và 6 giờ đều im, mà một phần năm ngân sách đã mất.

**Hai chỗ công thức hỏng.**

*SLO thấp.* Tỉ lệ lỗi không vượt 100 %, nên $\beta \le 1/\varepsilon$. Với SLO về độ trễ là 90 %, tốc độ đốt tối đa là 10: luật 14,4 **không bao giờ** kêu, kể cả khi mọi request đều trễ. Với SLO 95 %, nó cần 72 % số request trễ. Với SLO thấp, giữ $\phi$ và tăng $w$ sao cho $\phi D / w$ nhỏ hơn hẳn $1/\varepsilon$.

*Ít request.* Với 10 request mỗi giờ, một request hỏng là 10 % lỗi, $\beta = 100$. Khoảng Wilson 95 % (mục 3.3, bài 1) của 1 lỗi trên 10 request là 1,8–40 %: một giờ như vậy hầu như không nói gì về tỉ lệ lỗi thật. Giả sử dịch vụ hoàn toàn khỏe, mỗi request hỏng độc lập với xác suất 0,05 %, nửa mức cho phép. Xác suất nhị thức để một giờ vượt 1,44 %:

| Request mỗi giờ | Số lỗi đủ để vượt | Xác suất mỗi giờ | Số giờ như vậy trong 30 ngày |
|---|---|---|---|
| 10 | 1 | 0,50 % | 3,6 |
| 100 | 2 | 0,12 % | 0,86 |
| 1 000 | 15 | dưới $10^{-16}$ | gần 0 |

Cửa sổ trượt còn bắt được hai lỗi nằm hai bên mốc giờ: ở dòng thứ hai nó kêu khoảng 1,7 lần, gấp đôi bảng. Dưới vài trăm request mỗi giờ, hãy đòi thêm một số lỗi tối thiểu, gộp các dịch vụ nhỏ, hoặc gửi request thử đều đặn. Giả định độc lập cũng lạc quan: lỗi thật đi thành chùm (mục 12.1, bài 2).

## Điều cảnh báo không thấy

Ba thứ lọt qua các luật trên:

- **Im lặng.** Không có sự kiện nào thì tỉ lệ lỗi là $0/0$, và phép so sánh cho ra "không kêu". Server chết hẳn, DNS hỏng, hay chính hệ thống đo chết đều trông giống một đêm yên tĩnh. Engine treo cũng vậy nếu ta chỉ đếm khi request **kết thúc**: hãy đếm xấu ngay lúc quá giới hạn mà chưa có token. Cần một cảnh báo riêng cho việc **thiếu dữ liệu**, và request thử từ bên ngoài.
- **Trung bình che một lát.** Một mô hình nhỏ hỏng hoàn toàn nhưng chỉ chiếm 0,05 % lưu lượng thì SLO chung vẫn đạt. Tính SLI theo từng mô hình và từng lớp dịch vụ.
- **Chất lượng.** Câu trả lời sai tới trong 0,3 s là sự kiện tốt, và canary cũng chỉ đếm lỗi thấy ngay. Phải chấm một mẫu ngẫu nhiên lưu lượng thật (mục 12.1, bài 2).

:::question window-pair

**Báo theo triệu chứng, chẩn đoán theo nguyên nhân.** Đừng gọi người dậy vì KV cache đầy 95 %: đó chỉ là nguyên nhân *có thể* của việc chờ lâu. Khi đã dậy, hãy đọc các metric ấy cạnh nhau:

| Thấy cùng lúc | Nghi trước tiên |
|---|---|
| TTFT tăng, hàng đợi dài, ITL như cũ | thiếu máy, hoặc tải tăng (bài 2) |
| ITL tăng, số token prompt mỗi bước tăng | prompt dài chen vào decode (mục 19.1, bài 3) |
| Số lần thu hồi tăng, cache gần 100 % | câu trả lời dài hơn dự tính (mục 19.1, bài 2) |
| Chỉ một server chậm | phần cứng của nó; rút nó ra |

## Khi có sự cố

Cảnh báo kêu lúc 10:14. Bản mới lên lúc 10:00 và 30 % request vượt giới hạn TTFT. SLO là 99,5 %, nên $\beta = 0{,}3/0{,}005 = 60$, và luật một giờ kêu sau $60 \cdot 14{,}4/60 = 14{,}4$ phút, khi đã mất 2 % ngân sách. Mỗi phút sau đó mất thêm $60/43\,200 = 0{,}14\,\%$.

- Rollback về bản cũ 15 phút sau khi cảnh báo kêu: tổng 29,4 phút, mất **4,1 %**.
- Tìm nguyên nhân hai giờ rồi mới rollback: 134,4 phút, mất **18,7 %**.

**Giảm thiệt hại trước, tìm nguyên nhân sau.** Rollback, chuyển tải sang vùng khác, hạ `max_tokens`, tạm từ chối lớp dịch vụ ít quan trọng. Trước khi khởi động lại một server, giữ lại log: bằng chứng mất cùng tiến trình.

**Ai làm gì.** Sổ tay SRE tách ba vai. Người **điều phối** (incident commander) giữ bức tranh chung, chia việc và ra quyết định. Người **vận hành** sửa hệ thống. Người **liên lạc** báo cho bên ngoài. Mọi hành động ghi vào một dòng thời gian chung, kèm giờ, để không có hai người cùng sửa mà không biết nhau.

**Sau sự cố** là bản **postmortem**: ảnh hưởng (bao nhiêu request, bao nhiêu ngân sách), dòng thời gian, nguyên nhân, và việc phải làm có tên người và hạn. Nó không tìm người có lỗi. "Kỹ sư A phát hành nhầm" không sửa được gì; "một lệnh phát hành được mà không qua canary" thì sửa được.

**Chính sách ngân sách** thì viết từ trước. Ví dụ trong sổ tay SRE: hết ngân sách của bốn tuần vừa qua thì ngừng mọi thay đổi trừ sửa lỗi khẩn và bảo mật; một sự cố ăn hơn 20 % ngân sách thì bắt buộc có postmortem.

:::question incident-order

## Bài tập

Bạn viết phần lõi của một bộ theo dõi SLO trong `slo_monitor.py`.

- `classify`: sự kiện tốt, xấu hay không đếm, theo bảng ở trên.
- `observe`, `increase`, `merge`: từ lần đo tới histogram, phần tăng giữa các lần đọc có khởi động lại, và gộp server.
- `quantile`, `count_within`: phân vị kèm bucket chứa nó, và số đếm chính xác tại một ranh giới.
- `burn_rate`, `budget_left`, `firing`: tốc độ đốt, ngân sách còn lại, và luật hai cửa sổ trên từng phút.

Test kiểm tra từng dòng của bảng phân loại, các biên (giá trị đúng bằng ranh giới, đúng bằng ngưỡng, cửa sổ không có sự kiện), phần tăng so với một server mô phỏng khởi động lại hai lần, rằng phân vị thật luôn nằm trong bucket được báo, và luật cảnh báo so với định nghĩa trên các chuỗi ngẫu nhiên. Một test đếm số phép cộng: cửa sổ dài không được làm mỗi phút tốn thêm việc.

:::exercise slo-monitor

## Tóm tắt

- Số chuỗi thời gian là tích số giá trị của các nhãn, nên id không bao giờ làm nhãn.
- Phân vị không lấy trung bình được; số đếm thì cộng được. Tính phần tăng từng server, cộng lại, rồi mới tính phân vị; sai số tối đa bằng bề rộng bucket. Giới hạn của SLO phải là một ranh giới.
- Request bị từ chối, và request bị bỏ vì đợi quá lâu, là sự kiện xấu, dù histogram TTFT không thấy chúng (mục 19.1, bài 4).
- Ngưỡng $\beta^* = \phi D / w$ báo theo phần ngân sách đã mất. Cửa sổ ngắn cho biết đã thôi chưa. Xem lại ngưỡng khi SLO thấp hay ít request.
- Khi có sự cố: giảm thiệt hại trước, nguyên nhân sau (rollback: mục 12.1, bài 2).
