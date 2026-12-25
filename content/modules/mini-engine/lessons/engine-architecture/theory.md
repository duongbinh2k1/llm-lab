# Kiến trúc của một inference engine

Các mục trước cho bạn bảng khối (mục 18.1), bộ lập lịch (mục 19.1), mô hình (mục 8.7), cách chọn token (mục 8.8). Ghép chúng lại thì lỗi xuất hiện ở chỗ nối: người dùng đóng tab đúng lúc GPU đang tính request của họ, một khối được trả lại hai lần, model runner vẫn nhớ bảng khối cũ của một request vừa bị thu hồi. Lỗi như vậy không báo gì, và thường hiện ra ở câu trả lời của **người khác**.

Bài này trả lời hai câu hỏi: vì sao engine được cắt ở đúng những chỗ đó, và sau mỗi bước điều gì phải đúng. Bài 2 lắp mô hình thật vào.

## Một request là hai con số

Ký hiệu $P$ là số token của prompt, $T$ là số token đã sinh, $s$ là số token mỗi khối KV. Một request đi qua nhiều giai đoạn: chờ, prefill, decode, bị thu hồi. Viết code theo giai đoạn thì trường hợp hiếm (bị thu hồi khi mới prefill được một nửa) dễ bị bỏ quên. Gọn hơn, trạng thái của request chỉ gồm:

- `tokens`: danh sách token đã biết, gồm prompt và phần đã sinh, dài $P + T$;
- `computed`: bao nhiêu token đầu tiên đã có key và value trong cache.

Mọi việc engine làm là một luật duy nhất: **cho `computed` đuổi kịp `len(tokens)`; khi vừa kịp thì sinh thêm một token**. Các giai đoạn chỉ là những giá trị khác nhau của hai số ấy:

| tình huống | `len(tokens)` | `computed` | việc của bước này |
| --- | --- | --- | --- |
| mới tới | $P$ | 0 | tính cả prompt, hay một khúc của nó |
| prefill dở dang | $P$ | giữa 0 và $P$ | tính khúc tiếp theo |
| decode | $P + T$ | $P + T - 1$ | tính 1 token |
| vừa bị thu hồi | $P + T$ | 0 | tính lại từ đầu, kể cả phần đã sinh |

Thu hồi bằng cách tính lại (mục 19.1, bài 2) không cần code riêng: đặt `computed` về 0 và giữ nguyên `tokens`, vì người dùng đã đọc các token đã sinh. Request trở thành một request mới có prompt dài hơn.

Hàm `schedule()` của vLLM 0.35.0 làm đúng như vậy với `num_computed_tokens`. Prefix cache (bắt đầu với `computed` lớn hơn 0) và bản nháp của speculative decoding (thêm token chưa chắc đúng vào cuối) cũng theo luật này.

:::question two-numbers

## Cắt ở đâu

Engine được cắt để mỗi mảnh trạng thái có **đúng một chủ**, tức một nơi duy nhất được sửa nó.

| bộ phận | sở hữu | không biết gì về |
| --- | --- | --- |
| bộ cấp phát khối | danh sách khối trống | nội dung của khối, request là gì |
| bộ lập lịch | hàng đợi, danh sách đang chạy, `tokens`, `computed`, bảng khối | tensor, logit, cách chọn token |
| model runner | trọng số, pool key/value, bản sao của những gì đã được báo | vì sao request này chạy mà request kia chờ |
| phần chọn token | không giữ gì | batch, request khác |
| kênh ra | token chưa được đọc | khối, bước, mô hình |

Ranh giới quan trọng nhất nằm giữa bộ lập lịch, chỉ có số nguyên, và model runner, chỉ có tensor. Nhờ vậy bộ lập lịch kiểm tra được mà không cần GPU hay mô hình, như trong bài tập. Và khi chạy trên nhiều GPU (mục 23.1), một bộ lập lịch gửi cùng một kế hoạch cho nhiều runner.

Bộ lập lịch chuyển `temperature` và `seed` cho runner mà không đọc. Giá trị token duy nhất nó so sánh là token kết thúc (EOS). Bộ lập lịch cùng bộ cấp phát khối gọi chung là **phần lõi**, hay lõi (`core` trong code).

:::question who-owns-it

## Một bước là ba pha

Mỗi bước gồm ba lời gọi:

```python
plan = core.schedule()          # chỉ số nguyên: ai chạy, bao nhiêu token, khối nào
sampled = runner.execute(plan)  # chỉ tensor: ghi key/value, attention, chọn token
outputs = core.commit(sampled)  # chỉ ở đây tokens dài ra và computed tăng
```

**Lập kế hoạch.** Bộ lập lịch đi qua các request đang chạy, cũ nhất trước, và cấp cho mỗi request đủ khối cho mọi token của nó. Thiếu khối thì thu hồi request vào sau cùng và đưa nó về đầu hàng đợi. Chỉ khi không phải thu hồi request nào, nó mới nhận thêm từ đầu hàng đợi. Cuối cùng nó chia ngân sách token theo thứ tự ấy (mục 19.1, bài 2 và 3).

**Chạy.** Runner làm đúng theo kế hoạch và trả về một ánh xạ từ id của request sang token, chỉ cho những request được tính tới token cuối cùng. Khúc ở giữa prompt không sinh token.

**Ghi nhận.** `commit` tăng `computed`, nối token mới, kiểm tra điều kiện dừng, và lấy lại khối của những request đã xong. Nó trả về các token mới, kèm lý do kết thúc nếu có, cho kênh ra.

### Kế hoạch là một thông điệp

Cách đơn giản nhất là gửi toàn bộ trạng thái. Với $B = 256$ request trong một bước, mỗi request $n = 4\,000$ token, mỗi id 4 byte, riêng token đã là:

$$256 \cdot 4\,000 \cdot 4 = 4{,}096 \text{ MB mỗi bước}$$

Trong khi đó mỗi request chỉ thêm một token. Gửi phần thay đổi thì mỗi request cần id, token mới và số token phải tính (12 byte), cộng một id khối sau mỗi $s = 64$ bước: khoảng 3,1 KB mỗi bước, ít hơn 1 300 lần.

Kế hoạch gồm ba loại tin:

- `Started`: request mà runner **chưa biết**. Mang đủ mọi thứ: token, bảng khối, tham số lấy mẫu.
- `Continued`: request runner đã biết. Chỉ mang token mới và khối mới.
- `dropped`: các id mà runner phải **quên**, vì chúng đã xong, bị hủy, hay bị thu hồi.

vLLM 0.35.0 có đúng ba phần này trong `SchedulerOutput`: `NewRequestData`, `CachedRequestData` (chỉ gửi phần khác biệt), và các tập id đã xong hoặc bị thu hồi.

Cái giá là runner giờ có một **bản sao** của trạng thái, và bản sao có thể sai. Vì vậy mọi thay đổi phải được gửi đúng một lần, theo thứ tự, kể cả khi kế hoạch chỉ có `dropped`.

Runner xử lý `dropped` **trước** `Started`. Request bị thu hồi quay lại dưới cùng một id. Nếu cả hai tin về id đó nằm trong một kế hoạch, làm ngược thứ tự sẽ xóa mất request vừa nhận. Bộ lập lịch của bài không nhận ai trong bước có thu hồi nên không bao giờ gửi kế hoạch như vậy, nhưng giao thức vẫn phải định rõ thứ tự (bài 2 có test).

:::question delta-bytes

### Một ví dụ chạy tay

Năm khối, mỗi khối 4 token, ngân sách 6 token mỗi bước, nhiều nhất ba request cùng chạy. Request 0, 1 và 2 có prompt dài 4, 7 và 3 token, mỗi request được sinh tối đa 6 token. Đây là các bước đầu của chương trình mẫu trong bài tập; `S` là `Started`, `C` là `Continued`, số sau dấu cộng là số token được tính:

| bước | `dropped` | việc | điều vừa xảy ra |
| --- | --- | --- | --- |
| 0 | | S0+4, S1+2 | request 1 chỉ còn 2 token ngân sách |
| 1 | | C0+1, C1+5 | request 1 xong prefill |
| 2 | | C0+1, C1+1, S2+3 | có ngân sách và còn một khối cho request 2 |
| 3 | 2 | C0+1, C1+1 | request 1 cần khối thứ ba, request 2 bị thu hồi |
| 4 | | C0+1, C1+1 | request 1 bị hủy khi bước đang chạy |
| 5 | 1 | C0+1, S2+4 | request 2 trở lại với 4 token: prompt và một token đã sinh |

:::question step-order

## Khi request bị hủy giữa lúc GPU chạy

Giữa `schedule` và `commit` có khoảng mười mili giây. Request mới tới chỉ việc vào hàng đợi. Người dùng bỏ đi thì khó hơn: không gọi lại được một bước đã gửi cho GPU. Cách làm là hủy ngay trong sổ sách, để GPU tính nốt, rồi **bỏ qua kết quả** của những request không còn sống. vLLM làm đúng như vậy trong `update_from_output`.

Khối của request bị hủy được trả ngay, dù GPU có thể còn đang ghi vào chúng. Điều này an toàn vì chủ mới chỉ nhận khối ở lần `schedule` kế tiếp, nên ghi trong một bước **sau**, mà GPU chạy các bước theo thứ tự. Lập luận này hỏng nếu có ai đọc hay ghi khối ngoài thứ tự đó, chẳng hạn khi chuyển KV cache qua mạng (mục 22.1, bài 2); khi ấy phải hoãn việc trả khối tới khi chuyển xong.

Nếu kết quả thiếu token của một request còn sống, hay có token cho một request chưa tính tới token cuối, thì runner có lỗi và engine phải báo ngay. `commit` kiểm tra toàn bộ kết quả trước khi sửa trạng thái.

Nếu chính `execute` ném lỗi, chẳng hạn hết VRAM, thì **engine này dừng hẳn**: lõi vẫn coi kế hoạch là chưa xong, và mọi lần `schedule` sau đó báo lỗi. Không được gửi lại kế hoạch, vì runner có thể đã đọc một phần tin, và đọc lần nữa sẽ nối token mới hai lần. Bên gọi báo lỗi cho mọi request còn sống rồi dựng engine mới. vLLM 0.35.0 cũng vậy: gặp ngoại lệ trong vòng lặp, engine core báo rằng nó đã chết.

Còn một cái bẫy: **id dùng lại**. Client tự đặt id, hủy request `chat-7` rồi gửi ngay một request mới cũng tên `chat-7`. Kết quả của request cũ về tới, tìm thấy một `chat-7` còn sống, và nối token cũ vào câu trả lời mới. Vì vậy engine tự cấp id tăng dần. vLLM thì nối thêm tám ký tự ngẫu nhiên vào id của client.

Một request có thể xong đúng lúc lệnh hủy đang tới, nên hủy một request không còn sống chỉ trả về `False`.

:::question stale-result

## Bất biến sau mỗi bước

Một khối bị giao cho hai request ở bước 40 có thể chỉ lộ ra ở bước 900, khi cả hai cùng ghi. Để tìm ra sớm, viết những điều phải đúng thành một hàm, và gọi nó sau mỗi bước khi kiểm thử.

| bất biến | bỏ nó thì sao |
| --- | --- |
| mỗi khối ở đúng một nơi: trống, hoặc trong bảng của một request | thiếu: pool cạn dần sau vài giờ. Thừa: hai request ghi đè lên nhau |
| request đang chạy rồi tới đang chờ, id tăng dần | request tới trước bị vượt, có thể chờ mãi |
| request đang chờ không giữ khối, `computed` bằng 0 | request không chạy vẫn chiếm bộ nhớ |
| số request đang chạy không vượt giới hạn | ngân sách không đủ mỗi request một token |
| bảng khối đủ cho `computed`, và không dài hơn mức `tokens` cần | thiếu: ghi ra ngoài bảng. Thừa: giữ khối không dùng |
| `computed` nhỏ hơn `len(tokens)` với mọi request đang chạy | không còn gì để tính, request treo mãi |
| chỉ request đang chạy **cuối cùng** còn hơn một token chưa tính | prompt dở dang ăn hết ngân sách, request đứng sau không được token nào |

Bất biến đầu tiên nên được viết như một phép so sánh cả tập: gom khối trống và mọi bảng, sắp xếp, so với $0, 1, \dots$ cho tới hết pool. Đếm tổng số thì một khối mất và một khối nhân đôi bù nhau.

Bảy điều này chỉ nói về sổ sách của lõi. Điều thứ tám nằm giữa hai bộ phận: **bản sao của runner phải khớp với lõi**. Hàm này không thấy bản sao ấy, nên lỗi "runner vẫn nhớ bảng khối cũ" lọt qua. Bài tập bắt nó bằng câu trả lời.

### Vì sao engine luôn tiến lên

Theo hai bất biến cuối, mọi request đang chạy, trừ request cuối, có đúng một token chưa tính. Nếu ngân sách không nhỏ hơn số request tối đa được chạy, mỗi request ấy nhận đủ một token, và request cuối nhận ít nhất một. Vậy **mọi** request đang chạy tiến lên ở mọi bước.

Bất biến cuối đúng nhờ luật nhận (mục 19.1, bài 3): request mới chỉ được vào khi ngân sách còn dư sau khi trừ phần chưa tính của mọi request đang chạy, nên không request nào vào được sau một prompt mà bước này chưa tính hết.

Mọi request rồi cũng xong (mục 19.1, bài 2): request cũ nhất không bao giờ bị thu hồi, nên nó xong, rồi tới request kế tiếp. Lập luận ấy cần mỗi request vừa pool khi chạy một mình. Vì vậy `submit` từ chối request mà $P + T_\text{max} - 1$ token không vừa cả pool, với $T_\text{max}$ là `max_tokens` (token cuối không bao giờ vào cache). Thiếu phép kiểm tra này, một request quá lớn chặn mọi request phía sau.

:::question find-violation

## Đường ra

**Vòng lặp của engine không được chờ người đọc.** Mỗi request vì vậy có một **kênh ra** (output stream) riêng, nơi engine đặt token vào mà không bao giờ bị chặn. Những token chưa đọc **gộp** thành một mẩu, nhiều nhất `max_tokens` id mỗi request.

**Tín hiệu kết thúc chỉ được giao một lần**, kèm lý do: `STOP` khi gặp EOS, `LENGTH` khi đủ số token, `ABORT` khi bị hủy.

**Chuỗi dừng nằm ngoài lõi.** Chuỗi dừng là văn bản, có thể vắt qua ranh giới token (mục 8.8, bài 2), nên phải giải mã rồi mới tìm được. Phần giải mã tìm thấy chuỗi dừng thì trả lời client với lý do `STOP` và gửi lệnh hủy vào lõi. Trong lúc lệnh đi, lõi có thể đặt thêm một hai token vào kênh ra, rồi tới `ABORT`; phần giải mã đọc và bỏ chúng.

### Không báo hủy thì mất gì

Client ngắt kết nối mà không ai báo cho lõi thì không có gì hỏng: GPU chỉ viết nốt những câu trả lời không ai đọc. Dưới đây là mô phỏng với cách lập lịch của bài tập và mô hình một bước (mục 17.1, bài 1) cho Llama 3 8B (hằng số giả định, không đo trên H100):

- 1 500 request tới theo quá trình Poisson, prompt 100–1 500 token, câu trả lời trung bình khoảng 400 token;
- tối đa 64 request cùng chạy, ngân sách 512 token, pool 96 000 token nên không thu hồi ai;
- thời điểm bỏ đi phân phối đều trên câu trả lời, và lệnh hủy có tác dụng ngay ở token kế tiếp.

Cột "sinh thừa" là số token đầu ra sinh sau khi người đọc đã đi, chia cho **mọi token đầu ra**. TTFT như ở mục 17.1, bài 2.

| request/s | người bỏ đi | báo hủy | sinh thừa (%) | TTFT p50 (ms) | TTFT p99 (ms) |
| --- | --- | --- | --- | --- | --- |
| 8 | 10 % hoặc 30 % | không | 5,0 hoặc 14,9 | 38 (36–41) | 97 (84–131) |
| 8 | 10 % | có | dưới 0,1 | 37 (35–40) | 94 (86–126) |
| 8 | 30 % | có | 0,1 | 36 (34–38) | 92 (81–118) |
| 12 | 10 % hoặc 30 % | không | 5,0 hoặc 14,9 | 89 (49–3 590) | 2 406 (737–6 350) |
| 12 | 10 % | có | dưới 0,1 | 55 (48–1 803) | 1 340 (159–3 805) |
| 12 | 30 % | có | 0,1 | 47 (43–58) | 326 (116–1 233) |

(Trung vị và khoảng của 40 seed. Không báo hủy thì hai tỉ lệ cho cùng một TTFT.) Chia cho mọi token qua trọng số, kể cả prompt, phần sinh thừa chỉ là 1,6 % và 4,9 %.

Vài phần trăm ấy không giải thích được cột cuối. Lý do là **chỗ chạy**: người đã đi vẫn giữ một trong 64 chỗ. Ở 12 request/s với 30 % bỏ đi, chỗ chạy kín trong 41 % số bước; báo hủy hạ xuống 4 %. So trên từng seed, p99 giảm 3,0–22 lần, trung vị 6,9; với 10 % bỏ đi là 1,2–4,8 lần, trung vị 1,7. Gấp đôi pool không đổi gì. Gấp đôi số chỗ thì tới lượt thiếu khối: p99 là 237 ms khi không báo hủy, 127 ms khi có. Gấp đôi cả hai: 145 và 127 ms.

Vậy báo hủy luôn bớt token thừa, nhưng chỉ rút ngắn hàng đợi khi thiếu chỗ chạy hoặc khối. Với tỉ lệ đạt được của tốc độ tính $\eta_F \in \{0{,}5; 0{,}9\}$ và của băng thông $\eta_W \in \{0{,}6; 0{,}9\}$ (12 request/s, 30 %), trung vị của mức giảm là 2,7–6,9 lần, nhưng ở góc nhanh nhất có seed chỉ 1,05. Với bước hỗn hợp đắt hơn, theo công thức bi quan của mục 19.1, bài 3, còn khoảng 4–5 lần. Lần chạy dài hơn thì p99 còn tăng: 4 948 và 657 ms với 6 000 request (8 seed).

## Tiến trình nào làm gì

Trong vLLM 0.35.0, các bộ phận trên nằm ở ba loại tiến trình:

- **API server**: nhận HTTP, tokenize, giải mã, tìm chuỗi dừng, giữ kênh ra, phát hiện ngắt kết nối.
- **engine core**: phần lõi và vòng lặp `schedule`, chạy, ghi nhận. Hai luồng phụ (thread, mục 1.4, bài 3) lo socket.
- **worker**: mỗi GPU một runner. Với một GPU, worker mặc định nằm ngay trong tiến trình engine core.

Trong một tiến trình CPython thông thường, mỗi lúc chỉ một luồng được chạy bytecode. Giải mã văn bản cho 256 request ngay cạnh bộ lập lịch sẽ kéo dài phần CPU mà GPU phải chờ ở mỗi bước.

### Lập kế hoạch trước khi có kết quả

Việc gửi kernel đã chồng lên lúc GPU chạy (mục 17.1, bài 1), phần CPU còn lại thì chưa. Gọi $t_\text{CPU}$ là thời gian ghi nhận, lập kế hoạch và dựng batch của một bước, $t_\text{GPU}$ là thời gian GPU chạy. Làm lần lượt thì mỗi bước dài $t_\text{CPU} + t_\text{GPU}$. Với 3 ms và 11 ms, GPU nghỉ 21 % thời gian.

Có thể lập kế hoạch cho bước $k+1$ trong lúc bước $k$ còn chạy không? Bộ lập lịch cần biết `len(tokens)` và `computed` sau bước $k$. Cả hai đoán trước được mà **không cần biết token là gì**: request nào tính tới cuối thì sẽ dài thêm đúng một. Giá trị của token đang ở sẵn trên GPU, nơi runner cần nó. Khi hai việc chồng lên nhau, mỗi bước dài

$$\max(t_\text{CPU}, t_\text{GPU})$$

tức 11 ms thay vì 14 ms. vLLM gọi cách này là async scheduling, bật sẵn trong đa số cấu hình.

Riêng EOS thì không đoán trước được. Khi biết bước $k$ sinh ra EOS thì bước $k+1$ đã chạy với request ấy trong batch. Kết quả thừa bị bỏ qua như của request bị hủy: một token tính thừa cho mỗi request dừng vì EOS. Dừng vì đủ `max_tokens` thì đoán trước được. Structured output thì cần token vừa sinh để dựng mask, nên một request như vậy kéo cả bước về nhịp cũ (mục 22.1, bài 4). Bài tập làm lần lượt.

:::question async-timeline

## Áp lực ngược

Có 500 request đứng trước và 10 request xong mỗi giây thì 50 giây mới tới lượt. Hàng đợi có trần đẩy sự chậm trễ về phía gửi: đó là áp lực ngược (backpressure; mục 1.4, bài 3). Ở đó `push` đứng chờ; ở đây engine **từ chối sớm**, để bên gửi còn kịp thử máy khác.

Có hai kiểu từ chối:

- **Quá lớn**: request không bao giờ vừa pool, gửi lại vô ích. Đây là lỗi của request (HTTP 400).
- **Đang bận**: hàng đợi đầy. Gửi lại sau, hay gửi tới máy khác, có thể được (HTTP 503).

Kiểm tra "quá lớn" trước, để client không thử lại vô ích. Cửa vào cũng là chỗ chặn mọi giá trị làm hỏng một bước, như seed âm, nhiệt độ âm hay id ngoài từ vựng. Để lọt thì runner báo lỗi ở giữa bước, và cả engine dừng vì một request.

Trần nên đặt bao nhiêu? Request cuối hàng chờ khoảng số token prompt đứng trước chia cho tốc độ hàng đợi rút đi. Muốn TTFT dưới 2 giây khi hàng đợi rút 10 000 token mỗi giây thì trần là $2 \cdot 10\,000 = 20\,000$ token. Phải đo tốc độ này lúc máy **đầy**: khi chỗ chạy đã kín, hàng đợi chỉ rút nhanh bằng số request xong. Trong mô phỏng ở trên (12 request/s, không báo hủy) đó là khoảng 9 400 token mỗi giây, còn prefill chạy riêng đạt 37 000.

vLLM 0.35.0 có hai trần: `max_num_queued_reqs` đếm request chưa xong (đang chờ và đang chạy) và `max_num_queued_tokens` đếm token chờ prefill; tài liệu của tham số thứ hai đưa ra công thức trên. Cả hai **mặc định tắt**. Client nên thử lại thế nào là nội dung của mục 26.1, bài 2.

## Bài tập

Bạn viết phần lõi trong `core.py`. Thay cho mô hình, `fake_model.py` là một runner giả: "key và value" của một token là chính token đó, ghi vào đúng ô mà bảng khối chỉ, và token kế tiếp là checksum của những gì đọc lại được qua bảng khối. Khối sai, tin gửi thiếu hay vị trí sai đều đổi câu trả lời.

- `submit`, `abort`, `schedule`, `commit`: nhận hay từ chối, hủy, lập kế hoạch, ghi nhận.
- `violations`: bảy bất biến ở trên, trên một ảnh chụp trạng thái.
- `OutputStream`: gộp, không chặn, kết thúc đúng một lần.

`python run.py` in ra ví dụ chạy tay ở trên.

Test kiểm tra từng luật riêng lẻ, rồi chạy sáu loại tải ngẫu nhiên với bộ nhớ chật, ngân sách nhỏ, EOS và request bị hủy ở mọi thời điểm. Mỗi câu trả lời phải bằng câu trả lời khi request chạy một mình, và một phép kiểm tra bất biến viết riêng trong file test được gọi sau mỗi bước. `violations` của bạn được thử trên mười bảy trạng thái cố tình làm hỏng.

:::exercise engine-core

## Tóm tắt

- Trạng thái của một request là (`tokens`, `computed`). Prefill, khúc, decode và chạy lại sau thu hồi (mục 19.1, bài 2) đều là `computed` đuổi theo `len(tokens)`.
- Mỗi mảnh trạng thái có một chủ. Bộ lập lịch chỉ có số nguyên, runner chỉ có tensor, và kế hoạch chỉ mang phần thay đổi cùng danh sách phải quên.
- Kết quả của GPU có thể về muộn: hủy trong sổ sách ngay, bỏ qua kết quả của request không còn sống, không dùng lại id.
- Bất biến viết thành hàm và gọi sau mỗi bước. Cùng với phép kiểm tra lúc nhận, chúng cho thấy mọi request rồi cũng xong.
- Người đọc chậm không được làm engine chậm, và hàng đợi phải có trần. Không báo hủy thì người đã bỏ đi vẫn giữ chỗ chạy và khối, và đó là phần đắt khi thiếu chúng.
