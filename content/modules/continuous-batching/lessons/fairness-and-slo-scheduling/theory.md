# Công bằng, hạn chót và chọn máy

Ba bài trước giả định một hàng đợi duy nhất, ai đến trước đi trước. Khi máy còn thừa sức, luật nào cũng tốt như nhau vì hàng đợi gần như rỗng. Khi máy hết sức, luật xếp hàng quyết định **ai** phải chịu. Một khách hàng đẩy vào mười nghìn request chạy đêm có được phép làm chatbot của người khác đứng hình không? Một request đã trễ hẹn có nên chạy trước một request còn kịp? Mỗi câu hỏi như vậy có một luật khác nhau, vì mỗi câu tối ưu một thứ khác nhau.

## Đến trước phục vụ trước, và người gửi nhiều

FCFS đối xử công bằng với từng **request**. Nó không biết request ấy của ai. Nếu một tenant (một khách hàng, một nhóm, một API key) gửi 30 request/s còn ba tenant khác mỗi nơi 1 request/s, thì hàng đợi chung chứa chủ yếu request của tenant thứ nhất, và ba nơi kia phải xếp sau chúng.

Mô phỏng tình huống đó, vẫn với Llama 3 8B trên H100 và các hằng số giả định của bài 1. Request đến trong 60 giây; prompt trung vị 500 token, câu trả lời trung vị 200; mỗi request giữ chỗ đủ cho cả prompt lẫn câu trả lời (mô phỏng biết trước độ dài; engine thật phải giữ theo `max_tokens`, bài 2), và tổng chỗ là 65 536 token (8 GiB cache). Tổng tải vượt sức máy. Ở mọi bảng mô phỏng của bài, số liệu là trung bình của năm seed, trong ngoặc là khoảng nhỏ nhất–lớn nhất; TTFT tính trên các request.

| Luật | TTFT tenant nhỏ, p50 (s) | p99 (s) | TTFT tenant lớn, p50 (s) | p99 (s) | Token ra/s |
|---|---|---|---|---|---|
| FCFS | 30 (27–34) | 64 | 32 (29–36) | 66 | 3 933 |
| đếm token (phần dưới) | 0,08 | 0,48 (0,43–0,54) | 38 (35–40) | 67 | 3 944 |

Ba tenant nhỏ không làm gì sai mà chờ nửa phút. Với luật thứ hai họ gần như không thấy hàng đợi, vì mỗi nơi xin ít hơn một phần tư sức máy; thông lượng không đổi, và tenant lớn chờ thêm hơn năm giây. Kết quả giữ nguyên ở cả bốn góc của khoảng hằng số, và khi tenant lớn gửi từ 15 tới 60 request/s. Nó có hai giới hạn: ở 8 request/s máy còn thừa sức và hai luật như nhau; còn khi mỗi tenant nhỏ gửi 5 request/s, tức xin **hơn** một phần tư sức máy, chính họ cũng phải xếp hàng, 9,5 s.

Cách chữa quen thuộc là giới hạn số request mỗi phút của từng khách. Nó chặn được tenant lớn, nhưng chặn cả khi máy đang rảnh, và đếm sai đơn vị: một request có thể là 20 token hay 20 000 token. Thứ ta cần là một luật không bao giờ để máy rảnh khi còn việc, và đo đúng lượng máy mà mỗi bên đã dùng.

## Đếm dịch vụ bằng token

Gọi **dịch vụ** mà tenant $i$ đã nhận là

$$\text{dịch vụ}_i = w_\text{in} \cdot (\text{token prompt}) + w_\text{out} \cdot (\text{token sinh ra})$$

Cần hai trọng số vì hai loại token tốn khác nhau: nhiều token prompt đi chung một bước, còn mỗi token sinh ra cần một bước riêng cùng một lần đọc cache. Tỉ lệ 1 : 2 dùng ở đây là một lựa chọn; bảng giá API thường để tỉ lệ cao hơn.

**Virtual Token Counter** (VTC; Sheng và cộng sự, OSDI 2024) giữ một bộ đếm $v_i$ cho mỗi tenant và làm ba việc:

1. **Chọn.** Khi có chỗ, lấy request cũ nhất của tenant có $v_i$ nhỏ nhất trong số những tenant đang có request chờ.
2. **Tính tiền.** Lúc nhận, cộng ngay $w_\text{in} P$. Sau mỗi bước, cộng $w_\text{out}$ cho mỗi token vừa sinh. Không cần đoán trước câu trả lời dài bao nhiêu, và đó là lý do luật này hợp với LLM.
3. **Nâng.** Khi một tenant gửi request mới mà trước đó không có request nào đang chờ, nâng $v_i$ lên ít nhất bằng bộ đếm nhỏ nhất trong hàng đợi.

Bước thứ ba dễ bị bỏ quên nhất. Giả sử tenant A làm việc cả buổi sáng, $v_A = 90\,000$, còn B nghỉ từ đầu, $v_B = 0$. B quay lại với một loạt request. Không có bước nâng, B được ưu tiên tuyệt đối cho tới khi dùng hết 90 000 đơn vị, tức A bị phạt vì đã dùng lúc máy **không ai cần**. Thời gian B không gửi gì không được để dành thành quyền ưu tiên. Nâng $v_B$ lên 90 000 thì hai bên chia đều từ lúc này.

Phép nâng chỉ đi lên: một tenant vừa dùng nhiều, rời hàng đợi rồi quay lại ngay, vẫn giữ bộ đếm cao của mình. Nếu hàng đợi đang rỗng thì không có bộ đếm nào để so; khi đó VTC dùng bộ đếm của tenant rời hàng đợi sau cùng.

:::question counter-lift

:::question vtc-trace

## Vì sao khoảng cách bị chặn

VTC không chia đều ở từng thời điểm. Nó hứa một điều yếu hơn mà vẫn mạnh: khi hai tenant cùng luôn có request chờ, chênh lệch dịch vụ giữa họ **không vượt quá một hằng số, dù quãng thời gian dài bao nhiêu**. Ta chứng minh điều đó với ba giả thiết: mỗi request được giữ chỗ $P + T$ token cho tới khi xong và tổng chỗ là $M_\text{tok}$; không ai bị thu hồi; $w_\text{in} \le w_\text{out}$. Xét một quãng mà hàng đợi không lúc nào rỗng, và gọi $m(t)$ là bộ đếm nhỏ nhất trong số tenant đang chờ.

**Bước 1: $m(t)$ không bao giờ giảm.** Bộ đếm chỉ tăng khi tính tiền. Tenant mới vào hàng đợi được nâng lên ít nhất $m(t)$. Tenant rời hàng đợi chỉ có thể làm giá trị nhỏ nhất tăng lên. (Nếu hàng đợi có lúc rỗng, phép nâng theo tenant rời sau cùng đóng vai trò của $m$, nên giá trị này vẫn không tụt.)

**Bước 2: không ai vượt $m$ quá xa.** Lấy tenant $f$, và gọi $t'$ là lần gần nhất nó được chọn hoặc được nâng (chưa có lần nào thì $v_f = 0$, không vượt ai). Cộng hai phần:

- *Lúc $t'$*, ngay trước khi tính tiền, bộ đếm của nó bằng giá trị nhỏ nhất: $v_f = m(t')$.
- *Từ $t'$ tới nay*, $v_f$ chỉ tăng do các request của $f$ đang chạy: tiền prompt của request vừa nhận và tiền các token sinh ra. Mỗi request tốn nhiều nhất $w_\text{in} P + w_\text{out} T \le w_\text{out}(P + T)$, và tổng $P + T$ của các request cùng chạy lúc $t'$ không quá $M_\text{tok}$.

Vậy

$$v_f(t) \le m(t') + U, \qquad U = w_\text{out} M_\text{tok}$$

**Bước 3: không ai tụt sau $m$.** Tenant $g$ đang chờ có $v_g(t) \ge m(t) \ge m(t')$ theo bước 1. Trừ hai vế: $v_f(t) - v_g(t) \le U$. Vai trò của $f$ và $g$ đổi được cho nhau, nên $|v_f - v_g| \le U$ ở mọi lúc cả hai cùng chờ.

**Bước 4: từ bộ đếm tới dịch vụ.** Tenant luôn có request chờ thì không bao giờ bị nâng, nên dịch vụ nó nhận trong $[t_1, t_2]$ đúng bằng $v(t_2) - v(t_1)$. Chênh lệch dịch vụ giữa $f$ và $g$ là hiệu của $v_f - v_g$ ở hai đầu, nên không quá $2U$.

Với $w_\text{out} = 2$, $M_\text{tok} = 65\,536$: $2U = 262\,144$ đơn vị. Bài báo phát biểu cận này dưới dạng tổng quát hơn, và chứng minh rằng không luật nào vừa không để máy rảnh vừa không thu hồi có thể tốt hơn quá một hằng số nhân.

Đo trên mô phỏng: hai tenant có sẵn toàn bộ request từ đầu, A nhiều gấp ba B. Chênh lệch lớn nhất trên mọi quãng con mà cả hai còn chờ:

| Luật | 480 request | 1 440 request | Cận $2U$ |
|---|---|---|---|
| FCFS | 249 000 (239 000–273 500) | 840 000 (809 000–887 000) | không có |
| VTC | 5 900 (3 500–8 800) | 9 000 (6 700–13 300) | 262 144 |

Với FCFS, gấp ba thời gian thì chênh lệch cũng gấp ba. Với VTC nó gần như đứng yên và cách xa cận: cận phải đúng cả khi một tenant chiếm trọn batch bằng những request dài nhất, điều hiếm khi xảy ra với tải trộn đều.

Không bỏ được giả thiết "không thu hồi". Khi có thu hồi như ở bài 2, token tính lại nên tính tiền cho ai là một câu hỏi khác, và chính bài báo để phần thu hồi lại cho nghiên cứu sau. Chứng minh còn dựa vào việc luôn chọn bộ đếm nhỏ nhất: ghép VTC với luật cho vượt người đứng đầu ở phần sau thì cận này không còn đúng.

:::question service-bound

## Người đứng đầu chắn đường

Bộ lập lịch của bài 2 dừng nhận ở request đầu tiên không vừa. Nếu người đứng đầu cần 24 000 token mà chỉ còn trống 20 000, mọi câu hỏi ngắn phía sau cùng đứng, dù chỗ trống đủ cho hàng chục câu. Đây là **head-of-line blocking**.

Bỏ qua người đứng đầu và nhận người vừa phía sau thì hết tắc, nhưng đẻ ra một lỗi khác: mỗi khi có chỗ trống, một request nhỏ lại lấp vào, và chỗ trống không bao giờ lớn tới 24 000. Request lớn có thể chờ mãi. Thỏa hiệp là đặt một **hạn kiên nhẫn** cho người đứng đầu: trong hạn, người sau được vượt; quá hạn, không ai được vào trước nó nữa, và chỗ trống dồn lại cho nó. Đây là một dạng của aging, tức quyền ưu tiên tăng theo thời gian chờ.

Mô phỏng: 3,5 request/s trong bốn phút, 8 % request có prompt 24 000 token, chỗ chứa vẫn 65 536 token:

| Hạn kiên nhẫn | TTFT request nhỏ, p50 (ms) | p99 (s) | TTFT request lớn, p50 (s) | dài nhất (s) |
|---|---|---|---|---|
| 0 (đúng thứ tự) | 40 (23–59) | 5,5 (2,4–8,9) | 0,70 | 6,7 (3,1–10,2) |
| 2 s | 29 (23–34) | 4,6 (1,0–8,7) | 0,70 | 6,7 (3,3–10,0) |
| 5 s | 27 (22–31) | 3,0 (0,7–6,4) | 0,65 | 6,8 (3,1–10,2) |
| 10 s | 26 (22–29) | 1,5 (0,7–2,3) | 0,65 | 6,9 (3,1–10,4) |

Cho vượt trong mười giây làm p99 của request nhỏ giảm gần bốn lần, còn request lớn gần như không mất gì. Bộ nhớ lúc này mới dùng 57 %, nên tắc không phải vì đầy mà vì phần trống không đủ **một lần**. Ở 3 request/s kết quả cùng chiều (4,7 xuống 0,8 s). Mức lợi phụ thuộc hằng số: ở ba góc, hạn mười giây giảm p99 ấy 2,6–5,2 lần; ở góc chậm nhất ($\eta_F = 0{,}5$, $\eta_W = 0{,}6$) chỉ từ 16,1 xuống 14,7 s, dù chỗ chứa ở đó đã dùng tới 76 %.

Khi quá tải thì khác. Ở 9 request/s, hạn mười giây không giúp gì: ai cũng chờ hơn mười giây, nên người đứng đầu luôn quá hạn và luật quay về đúng thứ tự. Bỏ hẳn hạn đưa TTFT trung vị của request nhỏ từ 64 s xuống 0,4 s, và request lớn trả bằng cách chờ 88 s thay vì 63. Lúc đó chỉ còn câu hỏi ai quan trọng hơn.

## Độ ưu tiên

Trả lời câu hỏi "ai quan trọng hơn" một cách tường minh là đặt độ ưu tiên cho từng request. vLLM có `policy="priority"`: hàng đợi xếp theo cặp (độ ưu tiên, thời điểm đến), số nhỏ đi trước, bằng một heap như ở mục 1.1, bài 4. Khi hết khối, nạn nhân là chuỗi có cặp ấy lớn nhất chứ không phải chuỗi vào sau cùng.

Điều dễ hiểu lầm: trong vLLM 0.35.0, một request khẩn **đến** không làm ai bị thu hồi. Thu hồi chỉ xảy ra khi một chuỗi **đang chạy** thiếu khối. Request khẩn đứng đầu hàng đợi, nhưng nếu mọi chỗ đã có người thì nó chờ như thường, có thể tới hết một câu trả lời dài. Muốn TTFT của lớp khẩn được bảo đảm, phải chừa chỗ cho nó: giới hạn số chuỗi của lớp thường, hoặc cho nó máy riêng.

Ưu tiên tuyệt đối còn bỏ đói lớp dưới khi lớp trên đủ đông. Hai công cụ đã có sẵn ở trên chữa được: aging nâng độ ưu tiên theo thời gian chờ, còn VTC có thể mang trọng số riêng cho mỗi tenant để chia 3 : 1 thay vì tất cả hoặc không gì cả.

:::question priority-vllm

## Hạn chót

Với một SLO cho TTFT, mỗi request có hạn chót $d_i$ = lúc đến + SLO. **Earliest deadline first** (EDF) chọn request có hạn gần nhất.

Trong một mô hình đơn giản, EDF là tốt nhất. Giả sử mọi request đã có mặt, máy làm từng prefill một, prefill $i$ mất $p_i$ giây. Khi đó: *nếu có một thứ tự nào giữ được mọi hạn, thì thứ tự EDF cũng giữ được.*

Chứng minh bằng cách đổi chỗ. Lấy một thứ tự giữ được mọi hạn. Nếu nó không phải EDF thì có hai request đứng liền nhau, $i$ ngay trước $j$, mà $d_i > d_j$. Đổi chỗ chúng:

- $j$ xong sớm hơn trước, nên vẫn kịp.
- $i$ bây giờ xong đúng vào lúc trước kia $j$ xong. Lúc đó không muộn hơn $d_j$, mà $d_j < d_i$, nên $i$ cũng kịp.
- Mọi request khác không đổi thời điểm xong.

Mỗi lần đổi bớt một cặp ngược; sau hữu hạn lần, thứ tự thành EDF mà chưa hạn nào bị lỡ.

Hãy đọc kỹ chữ **nếu**. Khi không thứ tự nào giữ được mọi hạn, định lý không nói gì, và EDF có thể tệ. Bốn prefill, mỗi cái 1 s, có hạn 0,9; 1,9; 2,9; 3,9 s. EDF làm theo thứ tự đó, xong ở 1, 2, 3, 4 s, và trễ **cả bốn**. Request đầu tiên không thể cứu, nhưng EDF dành cho nó giây đầu tiên rồi kéo mọi người trễ theo. Bỏ nó đi thì ba cái sau xong ở 1, 2, 3 s, đều kịp.

Cách sửa là **bỏ request vô vọng**: nếu bắt đầu ngay bây giờ cũng trễ, trả lỗi luôn. Request bị bỏ không được cộng vào goodput (mục 17.1, bài 2) và vẫn là một **thất bại** trong tỉ lệ đạt hạn; bỏ nó khỏi mẫu số là tự lừa mình.

Mô phỏng hai phút tải, với độ dài và chỗ chứa như ở bảng đầu. Một nửa request là chat, được hứa TTFT 1 s; nửa kia thuộc lớp chậm, 10 s. Ô là phần trăm request đạt hạn, tính cả request bị bỏ:

| Tải (request/s) | FCFS | EDF | FCFS, bỏ vô vọng | EDF, bỏ vô vọng |
|---|---|---|---|---|
| 14 | 95 (80–100) | 100 | 99 | 100 |
| 16 | 63 (40–79) | 80 (37–100) | 95 (90–97) | 99 (95–100) |
| 18 | 34 (23–49) | 32 (22–45) | 87 (84–88) | 92 (89–93) |
| 20 | 19 (11–22) | 21 (13–27) | 79 (76–82) | 88 (86–89) |
| 24 | 10 (8–13) | 10 (8–12) | 65 (61–68) | 76 (74–78) |

Quanh mức vừa đủ tải, xếp theo hạn giúp thật. Quá tải thì EDF đơn thuần không hơn FCFS, cả hai sụp như nhau, và gần như toàn bộ phần cứu được đến từ việc **bỏ** request vô vọng. Khi đã bỏ rồi, EDF hơn FCFS thêm 4–11 điểm vì nó không để chat chờ sau lớp chậm. Lớp chậm trả một phần: ở 24 request/s, tỉ lệ đạt hạn của nó từ 100 % xuống 77 %, còn chat từ 31 % lên 76 %.

Trên cả 22 tổ hợp tải và hằng số đã thử, EDF có bỏ không thua luật nào; và cứ khi FCFS lẫn EDF đơn thuần đều lỡ hơn một phần ba số hạn thì hai luật có bỏ hơn hẳn.

Đọc theo **tốc độ tối đa đạt SLO** (mục 17.1, bài 2) với yêu cầu 90 % request đạt hạn, trong các mức đã thử: FCFS và EDF đơn thuần dừng ở 14 request/s, FCFS có bỏ ở 16, EDF có bỏ ở 18.

Engine thật khác mô hình của định lý ở hai chỗ. Nhiều prefill đi chung một bước. Và request đến dần, nên định lý **sai** nếu một prefill đã bắt đầu thì không dừng được: A cần 4 s, hạn 10, có mặt từ đầu; B cần 1 s, hạn 2, đến ở giây 1. EDF chạy A ngay nên B trễ, dù chờ B rồi mới chạy A thì cả hai kịp. Nếu dừng được giữa chừng, EDF chuyển sang B ở giây 1 và cả hai lại kịp. Prefill theo khúc (bài 3) cho chỗ dừng sau mỗi khúc, nhưng kế hoạch của bài 3 vẫn để A đi trước vì A đang dở dang: muốn được như EDF, phải xếp cả prompt dở dang theo hạn.

:::question edf-overload

## Chọn máy theo tiền tố

Khi có nhiều máy cùng phục vụ một mô hình, quyết định đầu tiên xảy ra trước mọi bộ lập lịch: request đi tới máy nào. Nếu các request không có gì chung, chọn máy ít việc nhất là đủ. Nhưng system prompt, ví dụ mẫu và lịch sử trò chuyện lặp lại, và máy đã có tiền tố ấy trong cache thì bỏ qua được phần lớn prefill (mục 18.1, bài 2).

Hai luật cực đoan đều có chỗ hỏng. **Chỉ nhìn tải** rải cùng một tiền tố ra mọi máy, mỗi máy tính lại một lần và đuổi tiền tố khác để lấy chỗ. **Chỉ nhìn tiền tố** (mỗi tiền tố gắn với một máy) trúng cache gần như luôn luôn, nhưng một tiền tố được ưa chuộng biến máy của nó thành điểm nóng.

Đặt cả hai lên cùng một đơn vị thì so được. Token đầu tiên của request phải chờ các prompt đã xếp hàng ở máy đó, rồi chờ phần chưa có trong cache của chính nó:

$$\text{chi phí}_j = (\text{token đang chờ prefill ở máy } j) + (\text{token của prompt này chưa có trong cache của máy } j)$$

Số hạng đầu chỉ đếm phần máy **còn phải tính**: một prompt 6 200 token đang chờ mà đã có 6 000 token trong cache góp 200. Đếm cả độ dài prompt thì máy có cache nóng trông bận hơn thật; trong mô phỏng dưới, ở 60 request/s, lỗi ấy đưa TTFT trung vị từ 0,1 lên 10 s.

Chọn máy có tổng nhỏ nhất. Ví dụ, prompt 6 200 token. Máy 1 có sẵn 6 000 token đầu và đang có 3 000 token chờ tính: $3\,000 + 200 = 3\,200$. Máy 2 rảnh nhưng không có gì: $0 + 6\,200 = 6\,200$. Chọn máy 1. Khi hàng ở máy 1 dài quá 6 000 token, máy 2 thắng, và từ đó cũng có tiền tố ấy trong cache. Tiền tố nóng tự lan ra vừa đủ số máy nó cần.

Mô phỏng bốn máy trong một phút tải, 24 tiền tố dài 6 000 token với độ phổ biến giảm theo $1/\text{hạng}$, mỗi máy giữ được 8 tiền tố (đuổi cái lâu không dùng nhất), phần riêng của prompt trung vị 200 token, câu trả lời trung vị 100:

| Luật, 40 request/s | Trúng tiền tố | TTFT p50 (s) | TTFT p99 (s) | Máy bận nhất nhận |
|---|---|---|---|---|
| lần lượt | 59 % | 5,0 (3,9–6,8) | 12,5 (11,0–14,2) | 25 % |
| ít việc nhất | 59 % | 4,3 (3,6–5,5) | 11,1 (10,3–12,3) | 26 % |
| theo tiền tố | 99 % | 0,07 (0,02–0,24) | 6,4 (0,5–19,6) | 43 % |
| tổng chi phí | 97 % | 0,02 | 0,30 (0,28–0,32) | 37 % |

Ở đây nhìn tải mà bỏ qua tiền tố là sai lầm đắt nhất: hai luật đầu làm hệ thống quá tải bằng prefill thừa. Luật theo tiền tố có trung vị tốt nhưng p99 phụ thuộc may rủi, tùy các tiền tố phổ biến có rơi vào cùng một máy không.

Luật tổng tránh được cả hai, và có p99 thấp nhất ở cả bốn góc của khoảng hằng số. Ba luật kia thì đổi chỗ: ở hai góc có $\eta_F = 0{,}9$, p99 của luật theo tiền tố không còn thấp hơn hai luật đầu. Bốn máy ở đây chứa được 32 tiền tố, thừa cho 24. Khi mỗi máy chỉ giữ 4, luật tổng trúng 71 % và p99 lên 4,7 s, vẫn thấp nhất (ba luật kia 18–30 s). Nó không luôn thắng: ở 20 request/s, khi không máy nào nóng, luật theo tiền tố có p99 0,15 s so với 0,21.

Công thức bỏ qua hai thứ mà một router thật phải đối mặt: các chuỗi đang decode cũng làm chậm máy, và số liệu về hàng đợi hay cache luôn cũ một chút. Cách router lấy những số liệu ấy và chịu lỗi thuộc về mục 26.1. Hãy nhớ rằng thời gian trả lời để lộ việc trúng cache; chỉ dùng chung tiền tố giữa những bên được phép (mục 18.1, bài 2).

Ý tưởng này cũng dùng được trong một máy: SGLang (Zheng và cộng sự, 2024) xếp hàng đợi theo tiền tố chung dài nhất để tăng tỉ lệ trúng. Luật này cũng có thể bỏ đói: request không giống ai cứ bị đẩy lùi.

:::question route-cost

:::question policy-goal

## Bài tập

Bạn viết bốn luật trong `fairness.py`. Một engine nhỏ có giữ chỗ (`serve`) được cho sẵn, nhận luật xếp hàng làm tham số.

- `VirtualTokenCounter`: chọn, tính tiền và nâng bộ đếm.
- `largest_service_gap`: chênh lệch dịch vụ lớn nhất trên mọi quãng con; một lượt duyệt là đủ.
- `first_that_fits`: cho vượt người đứng đầu trong hạn kiên nhẫn.
- `next_by_deadline`: EDF có bỏ request vô vọng.
- `route`: chọn máy theo tổng chi phí.

Test kiểm tra cận $2U$ trên nhiều tải ngẫu nhiên, và cho thấy FCFS vượt cận ấy; so EDF với cách thử mọi thứ tự; so chênh lệch dịch vụ với cách thử mọi cặp thời điểm. Các biên cũng được kiểm tra: một tenant duy nhất thì VTC giống hệt FCFS, hạn chót vừa khít thì không bỏ, người đứng đầu chờ đúng bằng hạn kiên nhẫn thì không ai được vượt.

:::exercise fair-scheduler

## Tóm tắt

- FCFS công bằng giữa các request, không phải giữa các tenant. VTC đếm token đã phục vụ, chọn bên dùng ít nhất, và nâng bộ đếm của bên vừa quay lại.
- Hai tenant cùng luôn có việc chờ thì dịch vụ chênh nhau không quá $2 w_\text{out} M_\text{tok}$ với mọi độ dài quãng thời gian, miễn là không có thu hồi (bài 2).
- Cho vượt người đứng đầu bớt tắc, hạn kiên nhẫn chặn bỏ đói. Khi quá tải thật sự, phải chọn ai chịu thiệt.
- EDF tối ưu khi còn thứ tự giữ được mọi hạn. Quá tải thì phải bỏ request vô vọng mới giữ được goodput (mục 17.1, bài 2), và request bị bỏ vẫn tính là thất bại.
- Chọn máy theo tổng số token đang chờ và token chưa có trong cache cân được hai phía mà từng luật riêng lẻ bỏ sót (mục 18.1, bài 2).
