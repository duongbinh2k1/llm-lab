# Chỉ số độ trễ, tải và goodput

Bài 1 dự đoán được một lần sinh chạy một mình. Một dịch vụ thì có nhiều request tới vào những lúc không ai chọn, xếp hàng, và chia nhau từng bước của GPU. Câu hỏi của bài này là: những con số nào cho biết dịch vụ đủ nhanh, và nó đủ nhanh tới mức tải nào?

Trả lời sai rất dễ, vì phép đo nào cũng cho ra một con số trông hợp lý. Cùng một engine mô phỏng trong bài này, ở cùng một mức thông lượng, có p99 của thời gian chờ token đầu là 0,58 s theo cách đo này và 45 s theo cách đo kia. Cả hai đều tính đúng.

## Từ dấu thời gian tới chỉ số

Mọi chỉ số độ trễ đều tính từ vài dấu thời gian của một request: lúc nó **tới** ($t_\text{arr}$) và lúc từng token được giao ra ($t_1 \le t_2 \le \dots \le t_T$), với $T$ là số token sinh ra.

- **TTFT** (time to first token) $= t_1 - t_\text{arr}$. Nó gồm cả thời gian xếp hàng, không chỉ prefill.
- **ITL** (inter-token latency): một khoảng cách giữa hai lần giao liên tiếp. Một request có nhiều ITL.
- **TPOT** (time per output token) $= (t_T - t_1)/(T - 1)$: trung bình của **một** request, tính trên token.
- **Độ trễ toàn phần** (end-to-end latency) $= t_T - t_\text{arr}$.

Từ định nghĩa của TPOT, $t_T - t_1 = (T-1)\,\text{TPOT}$, nên

$$\text{độ trễ toàn phần} = \text{TTFT} + (T - 1)\,\text{TPOT}.$$

Đây là một đồng nhất thức cho từng request. Nó **không** đúng cho phân vị: p99 của độ trễ toàn phần không phải p99 của TTFT cộng với gì cả, vì các request chậm ở hai đại lượng thường không phải là cùng những request.

Ví dụ tính tay. Request tới lúc 2,0 s; token ra lúc 2,5; 2,6; 2,7; 3,5 và 3,6 s. TTFT là 0,5 s. Bốn ITL là 0,1; 0,1; 0,8 và 0,1 s. TPOT là $1{,}1/4 = 0{,}275$ s. Độ trễ toàn phần là $0{,}5 + 4 \cdot 0{,}275 = 1{,}6$ s, đúng bằng $3{,}6 - 2{,}0$.

Hai trường hợp ở biên cần một quy ước, và quy ước phải được viết ra:

- **$T = 1$**: không có khoảng cách nào, TPOT không xác định. Bỏ request đó khỏi phân vị của TPOT, và coi nó đạt mọi giới hạn về TPOT. Ghi TPOT bằng 0 rồi lấy phân vị thì kéo con số xuống một cách giả tạo.
- **Nhiều token ra cùng lúc**, như với speculative decoding (mục 20.1, bài 1). Người dùng thấy một lần giao, nên đó là **một** ITL. TPOT vẫn chia cho số token. Khi đó tổng các ITL vẫn bằng $t_T - t_1$, nhưng trung bình các ITL lớn hơn TPOT.

TTFT và ITL do hai pha khác nhau quyết định, và người dùng cảm nhận chúng khác nhau. TTFT là lúc màn hình còn trống. ITL là nhịp chữ chạy ra. Người đọc trực tiếp cần cả hai; một job tóm tắt chạy đêm chỉ cần độ trễ toàn phần, hoặc chỉ cần thông lượng.

:::question metrics-by-hand

## Phân vị trên cái gì

Mục 3.3, bài 3 đã nói vì sao nhìn p99 chứ không chỉ trung bình. Với LLM còn một câu hỏi nữa: phân vị lấy **trên tập nào**?

- TTFT, TPOT và độ trễ toàn phần có một giá trị mỗi request: phân vị trên các **request**.
- ITL có $T - 1$ giá trị mỗi request: phân vị trên **mọi khoảng cách** gộp lại. Request dài đóng góp nhiều hơn.

Hai cách gộp cho hai con số khác nhau ngay ở trung bình. Lấy hai request: request A có 2 token cách nhau 100 ms, request B có 101 token cách nhau đều 20 ms. Trung bình của TPOT là $(100 + 20)/2 = 60$ ms. Trung bình của ITL là $(100 + 100 \cdot 20)/101 = 20{,}8$ ms. Con số thứ nhất nói về một request điển hình, con số thứ hai về một token điển hình. Ghi "độ trễ mỗi token 20,8 ms" mà không nói lấy trên gì thì không ai tái lập được.

**TPOT che các khoảng lặng.** Đây là khác biệt quan trọng hơn. Ở bước mà engine prefill một prompt dài của người khác, mọi request đang decode phải đợi. Với chúng, đó là một ITL dài nằm giữa hàng trăm ITL ngắn. TPOT chia đều khoảng lặng đó cho cả câu trả lời.

Trong mô phỏng ở phần sau, với tải 3 request/s, p99 của TPOT là 49 ms còn p99 của ITL là 233 ms, và ITL dài nhất khoảng 1,5 s. Người dùng thấy chữ dừng lại một giây rưỡi; bảng theo dõi chỉ có TPOT thì không có gì bất thường. Chia nhỏ prefill để chữa hiện tượng này là việc của mục 19.1, bài 3.

Chiều ngược lại cũng xảy ra: p50 của ITL là 24 ms trong khi p50 của TPOT là 32 ms. Hơn 90 % số khoảng cách không gặp prefill nào, nhưng hơn 95 % số request gặp ít nhất ba lần. Vì vậy hãy báo TTFT, TPOT **và** ITL, mỗi cái với p50 và p99, kèm tập đã lấy phân vị.

:::question stall-in-which

## vLLM bấm đồng hồ ở đâu

Công cụ đo cũng phải chọn quy ước. Dưới đây là lựa chọn của `vllm bench serve` ở bản 0.35.0 (`vllm/benchmarks/serve.py` và `lib/endpoint_request_func.py`), đáng biết vì rất nhiều con số được công bố đi ra từ nó.

- TTFT là lúc nhận được **mẩu** (chunk) đầu tiên của phản hồi trừ lúc **gửi** request. ITL là khoảng cách giữa hai mẩu liên tiếp, nên một mẩu chứa nhiều token là một ITL. TPOT chia cho số token trừ một. Đó là các định nghĩa ở trên, nhìn từ phía client, gồm cả thời gian đi qua mạng và tầng HTTP.
- Request chỉ có một token bị bỏ khỏi phân vị TPOT và được coi là đạt mọi giới hạn về TPOT (công cụ gán cho nó TPOT bằng 0 ở phép so này).
- Request **hỏng** không có mặt trong bất kỳ phân vị nào. Một server từ chối một nửa số request lúc quá tải có thể cho bảng độ trễ rất đẹp, nên phải đọc số request hỏng trước.
- Mặc định `--request-rate` là vô cùng: mọi request được gửi ở thời điểm 0. Phép đo đó cho thông lượng tối đa. TTFT của nó chủ yếu là thời gian xếp hàng, nên không nói gì về độ trễ ở tải bình thường.
- Khi có tốc độ hữu hạn, các khoảng cách ngẫu nhiên được co giãn để request cuối trong $m$ request được gửi đúng lúc $m/\lambda$, với $\lambda$ là tốc độ gửi. Nhờ vậy thông lượng ít dao động giữa các seed.

Chỗ dễ sai nhất là `--max-concurrency`. Tham số này giới hạn số request đang chờ trả lời. Request vượt giới hạn đứng đợi **trong client**, và đồng hồ TTFT chỉ chạy khi nó được gửi đi. TTFT in ra không gồm thời gian đợi đó, và theo mặc định công cụ cũng không in nó: phải thêm `client_queue_time` vào `--percentile-metrics`.

Phía server có đồng hồ riêng (`vllm/v1/metrics/stats.py`): TTFT tính từ lúc request tới server, còn thời gian xếp hàng tính từ lúc vào hàng đợi tới lúc được lập lịch **lần đầu**. Khi so hai hệ thống, hãy chắc rằng hai đồng hồ bắt đầu ở cùng một chỗ.

:::question vllm-clock

## Định luật Little

Có bao nhiêu request nằm trong hệ thống cùng một lúc? Câu trả lời quyết định cần bao nhiêu chỗ cho KV cache, và nó chỉ cần hai trung bình.

Xét một cửa sổ thời gian dài $D$, bắt đầu và kết thúc lúc hệ thống trống, trong đó có $m$ request. Request $i$ ở trong hệ thống một khoảng dài $w_i$. Gọi $c(t)$ là số request có mặt lúc $t$ (không phải cỡ khúc $c$ của bài 1), tức là $c(t) = \sum_i \mathbb{1}[\text{request } i \text{ có mặt lúc } t]$. Trung bình theo thời gian của nó là

$$\bar{c} = \frac{1}{D}\int_0^D c(t)\,dt = \frac{1}{D}\sum_{i=1}^{m} \int_0^D \mathbb{1}[i \text{ có mặt lúc } t]\,dt = \frac{1}{D}\sum_{i=1}^{m} w_i .$$

Bước giữa chỉ đổi thứ tự của tổng và tích phân: diện tích dưới đường $c(t)$ có thể cộng theo cột (thời gian) hoặc theo hàng (request). Nhân và chia cho $m$:

$$\bar{c} = \frac{m}{D} \cdot \frac{1}{m}\sum_{i=1}^m w_i = \lambda\,\bar{w}.$$

Đó là **định luật Little** (Little, 1961): số request trung bình trong hệ thống bằng tốc độ tới nhân thời gian ở lại trung bình. Lập luận trên không giả định gì về phân phối, thứ tự phục vụ hay số máy. Với cửa sổ bắt đầu và kết thúc lúc trống, nó đúng **tuyệt đối**, không phải xấp xỉ. Với cửa sổ cắt ngang, sai số đến từ các request vắt qua hai mép; nó nhỏ dần khi $D$ lớn, miễn là hàng đợi không dài mãi.

"Hệ thống" là bất cứ cái hộp nào ta vẽ, miễn là $\bar{w}$ đo thời gian ở trong đúng cái hộp đó:

- Hộp gồm cả hàng đợi: $\bar{w}$ là độ trễ toàn phần, $\bar{c}$ đếm cả request đang chờ.
- Hộp chỉ gồm engine: $\bar{w}$ là thời gian **đang chạy**, và $\bar{c}$ là $\bar{B}$, số request chạy trung bình.

Lẫn hai hộp là lỗi hay gặp. Trong mô phỏng ở tải 4 request/s, trung bình có 35,4 request trong hệ thống nhưng chỉ 28,4 đang chạy; 7 request còn lại đang xếp hàng và chưa tốn byte cache nào.

**Dùng để ước lượng.** Một dịch vụ Llama 3 8B nhận 10 request/s; mỗi request chạy 0,2 s cho token đầu rồi 150 token nữa ở 20 ms, tổng 3,2 s. Vậy $\bar{B} = 10 \cdot 3{,}2 = 32$ request chạy cùng lúc. Nếu mỗi request giữ trung bình 1 000 token trong cache thì cần $32 \cdot 1\,000 \cdot 131\,072$ byte $\approx 3{,}9$ GiB, và đó mới là **trung bình**: lúc cao điểm cần nhiều hơn.

:::question little-running

## Tải mở và tải đóng

Để đo, ta phải tạo tải, và có hai cách khác hẳn nhau:

- **Tải mở** (open load): request tới theo một lịch riêng, không quan tâm server đang bận hay không. Người dùng trên Internet là như vậy: người thứ một nghìn không biết 999 người kia đang chờ.
- **Tải đóng** (closed load): có $U$ client, mỗi client chỉ gửi request mới khi request trước đã xong. Các vòng lặp `for` gọi API, và mọi công cụ có tham số "số kết nối đồng thời", là như vậy.

Lịch tới thường dùng cho tải mở là **quá trình Poisson**: khoảng cách giữa hai lần tới độc lập và theo phân phối mũ với trung bình $1/\lambda$. Nó là mô hình hợp lý cho rất nhiều người dùng độc lập. Lưu lượng thật còn có cụm và có giờ cao điểm, nên hay tệ hơn Poisson.

**Tải đóng tự hãm lại.** Khi server chậm đi, client của tải đóng cũng gửi chậm đi, nên số request trong hệ thống không bao giờ vượt $U$. Little cho ngay hệ quả: với thông lượng $X$ request/s và mọi client luôn bận, $U = X \bar{w}$. Tăng $U$ khi server đã đầy ($X$ không tăng nữa) chỉ làm $\bar{w}$ tăng theo tỉ lệ.

Tải mở thì không hãm. Nếu $\lambda$ lớn hơn thông lượng tối đa $X_\text{max}$, hàng đợi dài thêm $\lambda - X_\text{max}$ request mỗi giây cho tới khi người ta ngừng gửi. Schroeder và cộng sự (NSDI 2006) chỉ ra khác biệt này trên nhiều hệ thống, và lưu ý rằng nhiều công cụ đo không nói mình thuộc loại nào.

:::question open-or-closed

## Đường cong thông lượng – độ trễ

Ta mô phỏng cả hai loại tải trên cùng một engine. Thời gian mỗi bước lấy từ mô hình chi phí của bài 1, với **một bộ hằng số** khớp trên RTX 5060 Ti cho mô hình cỡ 3B ($t_0$ = 3,8 ms, $\eta_F$ = 0,81, $\eta_W$ = 0,85). Engine rất đơn giản: tối đa 32 request chạy cùng lúc; có chỗ trống và có người chờ thì bước kế tiếp là prefill cả prompt của người đến trước nhất, nếu không thì decode một token cho mọi request đang chạy. Mục 19.1 thay bộ lập lịch này bằng những cái tốt hơn; ở đây nó chỉ là vật để đo.

Mỗi lần chạy có 3 000 request, độ dài theo phân phối log-chuẩn (log-normal; trung vị 400 token prompt, 150 token sinh). **SLO** (service level objective) là lời hứa về độ trễ, ở đây là TTFT không quá 1 s **và** TPOT không quá 50 ms; **goodput** là số request mỗi giây giữ được lời hứa đó. Bảng là trung bình của 5 seed; đây là kết quả mô phỏng, không phải đo trên GPU.

| Tải mở $\lambda$ (request/s) | Token ra/s | TTFT p50 (s) | TTFT p99 (s), nhỏ nhất – lớn nhất | TPOT p99 (ms) | ITL p99 (ms) | Đạt SLO | Goodput (request/s) |
|---|---|---|---|---|---|---|---|
| 1 | 181 | 0,08 | 0,41 (0,40–0,44) | 30 | 94 | 100 % | 1,00 |
| 2 | 360 | 0,08 | 0,47 (0,44–0,52) | 39 | 162 | 100 % | 2,00 |
| 3 | 538 | 0,09 | 0,78 (0,57–1,18) | 49 | 233 | 98,6 % | 2,94 |
| 3,5 | 625 | 0,11 | 2,75 (1,82–5,02) | 52 | 259 | 90,7 % | **3,14** |
| 4 | 709 | 1,08 | 8,24 (4,39–14,1) | 52 | 261 | 53,2 % | 2,08 |
| 4,5 | 751 | 22,3 | 45,1 (30,0–63,7) | 53 | 252 | 4,1 % | 0,17 |
| 6 | 755 | 102 | 204 (189–221) | 53 | 250 | 1,7 % | 0,07 |

| Tải đóng, $U$ client | Token ra/s | TTFT p50 (s) | TTFT p99 (s), nhỏ nhất – lớn nhất | TPOT p99 (ms) | ITL p99 (ms) | Đạt SLO | Goodput (request/s) |
|---|---|---|---|---|---|---|---|
| 8 | 309 | 0,06 | 0,41 (0,38–0,43) | 31 | 126 | 100 % | 1,71 |
| 32 | 757 | 0,07 | **0,58** (0,55–0,59) | 53 | 251 | 96,9 % | 4,07 |
| 64 | 757 | 7,60 | 9,64 (9,26–10,0) | 53 | 251 | 0,2 % | 0,01 |

**Thông lượng tối đa tính được bằng tay.** Prompt dài trung bình khoảng 550 token, mỗi lần prefill tốn khoảng 85 ms. Ở 4,2 request/s, prefill chiếm $4{,}2 \cdot 0{,}085 \approx 36\,\%$ thời gian. Phần còn lại dành cho các bước decode, mỗi bước khoảng 27 ms (p50 của ITL ở mức trần) và ra gần 32 token: $0{,}64 \cdot 31{,}6 / 0{,}027 \approx 750$ token/s, khớp với bảng. Muốn tăng trần này phải làm bước nhanh hơn, hoặc cho nhiều request vào mỗi bước hơn.

**Độ trễ tăng trước khi thông lượng chạm trần.** Từ 3 lên 4 request/s, thông lượng còn tăng 32 % nhưng TTFT p99 tăng hơn mười lần. TPOT thì gần như không nói gì: số request chạy bị chặn ở 32, nên phần quá tải dồn hết vào hàng đợi, tức là vào TTFT.

**Cùng thông lượng, hai kết luận.** Tải đóng với 32 client cho 757 token/s và TTFT p99 là 0,58 s. Tải mở ở 4,5 request/s cho 751 token/s và TTFT p99 là 45 s. Người đo bằng tải đóng sẽ báo rằng server phục vụ được 4,2 request/s, 97 % đạt SLO. Cho đúng tốc độ đó tới theo lịch Poisson thì trung bình chỉ 27 % số request đạt SLO (từ 2 tới 51 % tùy lần chạy), và TTFT p99 từ 6 tới 25 s.

**Quá điểm bão hòa, con số phụ thuộc vào độ dài phép đo.** Request cuối cùng trong $m$ request tới lúc $m/\lambda$ nhưng chỉ xong lúc khoảng $m/X_\text{max}$, nên nó đợi chừng

$$m\left(\frac{1}{X_\text{max}} - \frac{1}{\lambda}\right),$$

và request ở giữa đợi một nửa số đó. Với $\lambda = 5$ và $X_\text{max} = 4{,}2$, công thức cho trung vị 19, 57 và 114 s ở 1 000, 3 000 và 6 000 request. Mô phỏng cho 17,9; 53,3 và 113 s. Vì vậy "TTFT ở tải 5 request/s" không phải một tính chất của server này: chỉ có thể nói rằng nó không chịu được tải đó.

**`--max-concurrency` xóa hàng đợi khỏi số đo.** Giả sử client chỉ cho 32 request đi cùng lúc và bấm giờ từ lúc gửi. Mô phỏng lại các tải trong bảng như vậy, p99 của TTFT nằm giữa 0,40 và 0,51 s ở **mọi** tải. Từ 3 lên 6 request/s nó còn *giảm*, từ 0,51 xuống 0,40 s, trong khi người dùng đợi tới 204 s. Hàng đợi vẫn ở đó, chỉ chuyển sang một chỗ đồng hồ không chạy.

## Goodput dưới SLO

Hai cột cuối của bảng cần một định nghĩa chặt. **Goodput của phục vụ** là số request mỗi giây đạt **mọi** giới hạn của SLO:

$$\text{goodput} = \frac{\#\{\text{request đạt mọi SLO}\}}{\text{thời gian đo}} .$$

Mục 9.1, bài 2 dùng cùng từ này cho phần thời gian huấn luyện có ích; hai khái niệm chỉ chung ý tưởng "chỉ đếm phần dùng được".

Goodput gộp độ trễ và thông lượng vào một số mà không thưởng cho việc hy sinh bên này để đẹp bên kia. Trong bảng, thông lượng cứ tăng tới 4,2 request/s, còn goodput đạt đỉnh 3,14 ở $\lambda = 3{,}5$ rồi **sụp**: ở $\lambda = 4{,}5$ GPU không nghỉ lúc nào, và 96 % số request không được phục vụ đúng lời hứa.

Phải xét từng request trên mọi giới hạn cùng lúc. Nếu 92 % request đạt TTFT và 92 % đạt TPOT, tỉ lệ đạt cả hai nằm đâu đó từ 84 % tới 92 %. Hai phân vị riêng rẽ không cho biết con số nào.

**Hai nghĩa của cùng một từ.** `vllm bench serve --goodput` báo đúng công thức trên, tại tải đang chạy. Bài báo DistServe (2024) định nghĩa goodput là **tốc độ lớn nhất** mà một tỉ lệ cho trước, ví dụ 90 %, số request vẫn đạt SLO, tính trên mỗi GPU. Khóa học gọi đại lượng thứ hai là **tốc độ tối đa đạt SLO**. (Goodput khi huấn luyện, ở mục 9.1, bài 2, lại là thứ khác: công việc có ích chia cho thời gian thật.) Nó cần cả một loạt phép đo ở các tải tăng dần. Trên lưới cách nhau 0,25 request/s, engine này đạt 3,25 hoặc 3,5 request/s tùy seed.

Khi dò tốc độ tối đa, dừng ở tải **đầu tiên** không đạt. Một tải cao hơn tình cờ đạt sau đó là nhiễu, không phải năng lực.

Con số nào cũng gắn với phân phối độ dài và SLO đã chọn. Đổi SLO của TPOT từ 50 xuống 40 ms, hay đổi trung vị prompt từ 400 lên 4 000 token, thì phải đo lại từ đầu.

:::question goodput-output

## Một quy trình đo tải

1. **Chọn khối lượng công việc và SLO** trước khi thấy kết quả: phân phối độ dài prompt và câu trả lời lấy từ nhật ký thật, hoặc ghi rõ phân phối giả. Độ dài cố định giấu mất các khoảng lặng do prompt dài.
2. **Làm nóng**: gửi vài request trước khi đo, và tránh để chúng làm sẵn prefix cache cho phần đo.
3. **Đo trần**: gửi mọi request cùng lúc, đọc thông lượng, bỏ qua TTFT.
4. **Quét tải mở** ở các tốc độ từ khoảng 20 % tới trên 100 % trần. Ở mỗi tốc độ, đọc số request hỏng trước, rồi TTFT, TPOT, ITL (p50 và p99) và tỉ lệ đạt SLO.
5. **Lặp lại với seed khác** quanh tốc độ mà tỉ lệ đạt SLO bắt đầu tụt.
6. **Báo** tốc độ tối đa đạt SLO kèm khối lượng công việc, SLO, phiên bản phần mềm và phần cứng.

Bước 5 cần nói thêm. Mục 3.3, bài 3 tính rằng p99 cần ít nhất 368 mẫu **độc lập** để có khoảng tin cậy 95 %. Các request trong một lần chạy không độc lập: một cụm tới sát nhau làm cả cụm chậm. Trong bảng, ở $\lambda = 3{,}5$, mỗi lần chạy có tới 3 000 request mà TTFT p99 vẫn dao động từ 1,8 tới 5,0 s giữa các seed. Coi 3 000 request là 3 000 mẫu độc lập sẽ cho một khoảng tin cậy hẹp và sai; hãy coi mỗi **lần chạy** là một mẫu.

Mô phỏng này bỏ qua nhiều thứ có thật: giới hạn bộ nhớ của cache (mục 18.1), thu hồi request (mục 19.1, bài 2), thời gian mạng và tokenizer. Chúng dời tốc độ tối đa đạt SLO.

Hằng số của mô hình bước cũng dời nó: với $\eta_F$ từ 0,5 tới 0,9 và $\eta_W$ từ 0,6 tới 0,9, kể cả khi đổi cả hai cùng lúc, thông lượng tối đa đi từ 2,9 tới 4,5 request/s. Hai kết luận thì giữ nguyên ở mọi bộ hằng số đã thử: ở 110 % mức trần, goodput trung bình không quá 4 % của trần, và tải đóng với 32 client luôn cho TTFT p99 dưới 1 s. Tỉ lệ đạt SLO của tải đóng thì không giữ: ở góc chậm nhất chỉ còn 5 %, vì TPOT vượt 50 ms.

:::question load-test-steps

## Bài tập

`load_metrics.py` có sẵn các dataclass, engine đơn giản của bài và một bộ ghi dấu thời gian. Phần cần viết:

- `request_metrics`, `summarize`: từ dấu thời gian tới chỉ số và phân vị.
- `mean_count`: số request có mặt trung bình trong một cửa sổ, để kiểm định luật Little.
- `meets_slo`, `goodput`, `max_rate`: SLO và hai nghĩa của goodput.
- `poisson_arrivals`, `run_open`, `run_closed`: hai loại tải trên đồng hồ mô phỏng.

Test kiểm tra các ví dụ tính tay, quy ước ở biên ($T = 1$, nhiều token một lần giao, giá trị đúng bằng giới hạn), phân vị so với NumPy, trung bình theo thời gian so với tích phân trực tiếp, tải mở so với một vòng sự kiện viết độc lập, số client không đổi của tải đóng, định luật Little đúng tới sai số làm tròn ở cả hai cái hộp, và rằng cùng một engine cho hai kết luận trái nhau dưới hai loại tải.

:::exercise load-metrics

## Tóm tắt

- TTFT tính từ lúc request tới và gồm cả hàng đợi; TPOT là trung bình của một request và che các khoảng lặng; ITL thì cho thấy chúng. Luôn nói phân vị lấy trên request hay trên khoảng cách.
- Định luật Little, $\bar{c} = \lambda \bar{w}$, là việc cộng cùng một diện tích theo hai chiều. Chọn hộp trước: có hàng đợi, hay chỉ gồm request đang chạy (chỗ của KV cache, mục 18.1).
- Tải đóng tự hãm và giấu hàng đợi; muốn biết server chịu được gì thì dùng tải mở, bấm giờ từ lúc request tới.
- Goodput đếm request đạt mọi SLO và sụp khi quá tải; tốc độ tối đa đạt SLO là con số để so hai hệ thống (mục 19.1, bài 4 và mục 22.1, bài 2).
- Bài 1 cho thời gian một bước, bài này cho thời gian một request; mục 19.1 thay đổi cách ghép request vào bước.
