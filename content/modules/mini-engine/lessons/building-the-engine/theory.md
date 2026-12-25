# Dựng một mini engine

Bài 1 dựng phần lõi: ai chạy, trong khối nào, bao nhiêu token. Bài này lắp vào đó một mô hình PyTorch thật, KV cache chia khối và phần chọn token, để có một engine nhỏ nhưng đủ.

Khó nhất là biết nó **đúng**: một engine trộn nhầm key của hai request vẫn sinh ra văn bản trôi chảy. Vậy làm sao biết mỗi request nhận đúng câu trả lời mà nó sẽ nhận nếu được chạy một mình?

## Đặc tả là một phép so sánh

Engine không chịu trách nhiệm về chất lượng câu trả lời, chỉ chịu trách nhiệm không làm thay đổi nó. Đặc tả gói trong một câu:

> Với mọi tập request, mọi thời điểm tới, mọi kích thước pool và ngân sách, token của mỗi request bằng token của chính nó khi chạy một mình, không cache, không batch.

Vế phải rất ngắn (`reference.py` trong bài tập): mỗi token mới là một forward trên toàn bộ dãy. Nó chậm, nhưng không có bảng khối, khúc hay batch để mà sai. Đó là chuẩn để so. Request bị từ chối thì không có câu trả lời; request bị hủy nhận phần đầu của câu trả lời ấy. Batch, KV cache, khúc và thu hồi được phép đổi thời gian, không được phép đổi kết quả. Hai tối ưu cần nói riêng:

- **Quantization trọng số** (mục 21.1) đổi chính mô hình, nên cả hai vế phải chạy mô hình đã quantize.
- **Speculative decoding** khi lấy mẫu (mục 20.1, bài 1) chỉ giữ đúng **phân phối** của câu trả lời (mục 2.3, bài 4), không giữ từng token: cùng một seed có thể cho câu khác, nên phải kiểm tra bằng thống kê. Ở greedy thì phép so sánh vẫn dùng được.

Phép so sánh bằng nhau tuyệt đối cần hai điều kiện: cách chọn token không phụ thuộc ai chạy cùng, và phép tính số thực không phụ thuộc hình dạng của batch (batch invariance, mục 2.6, bài 2). Điều thứ nhất do ta thiết kế. Điều thứ hai chỉ gần đúng, và phần sau của bài đo nó.

## Từ kế hoạch tới một hàng token

Runner nhận một kế hoạch gồm nhiều request, mỗi request một số token khác nhau. Như ở mục 19.1, bài 1, không đệm: nối tất cả thành **một hàng dài**, và giữ kèm thông tin để biết token nào của ai.

Lấy khối 2 token và một bước có ba việc. Mỗi việc có `computed`, số token đã tính, và `count`, số token được tính ở bước này:

- request 7 đang decode: 4 token, đã tính 3, bảng khối `[4, 1]`;
- request 8 ở giữa prompt: 6 token, đã tính 2, được cấp 3 token, bảng khối `[0, 5, 2]`;
- request 9 vừa tới: prompt 2 token, bảng khối `[3]`.

| | request 7 | request 8 | | | request 9 | |
| --- | --- | --- | --- | --- | --- | --- |
| chỗ trong hàng | 0 | 1 | 2 | 3 | 4 | 5 |
| vị trí trong request | 3 | 2 | 3 | 4 | 0 | 1 |
| ô ghi trong pool | 3 | 10 | 11 | 4 | 6 | 7 |
| cần logit | có | | | | | có |

(Bộ lập lịch của bài 1 không cắt request 8 rồi vẫn cho request 9 chạy. Ví dụ cố ý rộng hơn: runner không được dựa vào thói quen của bộ lập lịch.)

**Vị trí** là chỗ của token trong request của nó, không phải trong hàng, cũng không phải trong khúc. RoPE xoay theo số này. Khúc bắt đầu ở `computed`, nên vị trí cũng vậy.

**Ô** (slot) là chỗ trong pool. Pool là một dãy ô liền nhau: khối 0 giữ $s$ ô đầu, khối 1 giữ $s$ ô kế tiếp, và cứ thế, với $s$ là số token mỗi khối. Token ở vị trí $i$ của request có bảng khối `table` nằm ở ô

$$\text{table}[\lfloor i / s \rfloor] \cdot s + (i \bmod s)$$

Vị trí 4 của request 8 thuộc khối thứ ba trong bảng, tức khối 2, nên ở ô $2 \cdot 2 + 0 = 4$.

**Logit** chỉ cần ở token cuối của request mà bước này tính tới cuối. Request 8 còn thiếu một token nên chưa cần logit: dự đoán ở đó là một token đã có sẵn trong prompt. Tính ít logit cũng đỡ nhiều phép nhân, vì `lm_head` là một ma trận lớn.

:::question flat-batch

:::question slot-of-a-token

## Hai loại phép tính

Embedding, chuẩn hóa, các phép chiếu, MLP và lm_head xử lý **từng token**. Cả hàng dài đi qua chúng trong một phép nhân ma trận, và mô hình không cần biết token nào của ai. Đây là chỗ batch có lợi: đọc trọng số một lần cho cả hàng.

Attention là phép duy nhất cho các token nhìn nhau, nên là chỗ duy nhất mà ranh giới giữa các request có ý nghĩa. Trong mỗi lớp, thứ tự là:

1. chiếu cả hàng thành query, key, value, xoay theo vị trí;
2. **ghi** key và value mới vào pool, ở các ô của chúng;
3. với mỗi request, **đọc** key và value ở các ô của vị trí $0$ tới $\text{computed} + \text{count} - 1$, rồi cho các query mới của nó nhìn vào đó;
4. nối kết quả lại thành hàng, đi tiếp qua MLP.

Ghi phải trước đọc: token thứ ba của một khúc cần key của token thứ hai cùng khúc, và mọi token cần key của chính nó. Sau bước 2, cache và token mới nằm chung một chỗ nên bước 3 không phải phân biệt chúng.

Với một request, viết $c$ cho `count` và $n$ cho `computed + count`. Ma trận điểm có $c$ hàng, $n$ cột. Hàng $i$ (đếm từ 0) là vị trí $n - c + i$ và chỉ được nhìn các cột $j \le n - c + i$; đây là mask của mục 19.1, bài 3, nơi `computed` được viết là $k$.

Bước 3 dừng đúng ở `computed + count`, không đọc hết khối cuối. Các ô phía sau thuộc về request này nhưng **chưa được ghi**: chúng còn giữ key và value của chủ trước (mục 18.1, bài 1). Không có gì trong tensor cho biết điều đó. Chỉ con số `computed` bảo vệ bạn.

Engine thật thay vòng lặp qua từng request ở bước 3 bằng một kernel nhận thẳng bảng khối. Bài này giữ vòng lặp vì nó dễ đọc và dễ kiểm tra.

## Chứng minh bằng quy nạp

Có vô số cách xếp lịch, nên không thử hết được. Nhưng có một phát biểu giữ được qua **mọi** bước. Sau mỗi bước, với mỗi request còn sống:

- **(a)** `tokens` là phần đầu của dãy mà request nhận được khi chạy một mình;
- **(b)** ở mọi lớp, các ô của vị trí $0$ tới $\text{computed} - 1$ chứa đúng key và value của lần chạy một mình;
- **(c)** nếu runner biết request này thì bản sao của nó khớp với lõi: cùng `computed`, cùng bảng khối, và token là phần đầu của `tokens`.

Lần chạy một mình tính lại cả dãy cho mỗi token, vậy "key và value của nó" là của lần tính nào? Của lần nào cũng được, vì attention **nhân quả**: vị trí $i$ chỉ nhìn các vị trí tới $i$, nên key và value ở đó không đổi khi dãy dài thêm.

Lúc request mới tới, (a) đúng vì `tokens` là prompt; (b) và (c) không khẳng định gì, vì `computed` bằng 0 và runner chưa biết nó. Giả sử cả ba đúng trước một bước. Xét từng điều có thể xảy ra.

**Request được tính `count` token.** Tin trong kế hoạch mang đủ token và khối mới, nên (c) được giữ và runner tính đúng những token cần tính.

Đi qua các lớp theo thứ tự. Đầu vào của lớp đầu là embedding của token, giống lần chạy một mình nhờ (a). Nếu đầu vào của một lớp giống nhau thì query, key, value mới giống nhau, vì mỗi token được chiếu riêng, theo vị trí của nó. Trong attention, token mới ở vị trí $i$ nhìn đúng các vị trí $0$ tới $i$: các ô cũ, đúng nhờ (b), và các ô vừa ghi. Vậy đầu ra của lớp giống nhau, và lớp sau có đầu vào giống nhau. Sau lớp cuối, (b) đúng cho `computed + count`.

**Request sinh token.** Logit giống lần chạy một mình. Nếu cách chọn token là một hàm chỉ của logit, tham số lấy mẫu và vị trí, token cũng giống. (a) đúng cho dãy dài thêm một.

**Request khác ghi vào pool.** Nó chỉ ghi vào khối của nó. Mỗi khối ở đúng một nơi, đó là bất biến đầu tiên của bài 1, nên không ô nào của request đang xét đổi.

**Request bị thu hồi.** `computed` về 0 và runner quên nó, nên (b) và (c) lại không khẳng định gì. `tokens` giữ nguyên nên (a) còn đúng. Khi chạy lại, nó là một request mới có prompt dài hơn.

**Request xong hay bị hủy.** Nó rời đi; khối của nó đổi chủ. Chủ mới chỉ dùng chúng cho những vị trí chưa tính, và ghi ở một bước sau, nên (b) của chủ mới không bị ảnh hưởng. Token đã giao là phần đầu của câu trả lời đúng, nhờ (a).

Vậy cả ba đúng mãi. Bài 1 đã cho thấy request không bị hủy rồi cũng xong; khi đó (a) cộng điều kiện dừng chính là đặc tả.

Giá trị của chứng minh nằm ở danh sách những điều nó **giả định**, ngoài phép tính chính xác:

- attention nhân quả, và mọi phép khác xử lý từng token riêng (một lớp MoE có giới hạn capacity thì không, mục 8.10, bài 1);
- vị trí tính theo request; ghi trước, đọc sau, và không đọc quá phần đã tính;
- các bảng khối rời nhau, và bản sao bảng khối ở runner khớp với lõi;
- lập kế hoạch, chạy, ghi nhận diễn ra đúng thứ tự ấy, bước này xong mới tới bước sau;
- cách chọn token chỉ nhìn logit, tham số và vị trí.

Mỗi điều cần ít nhất một test hỏng khi nó bị vi phạm. Lập kế hoạch trước khi có kết quả (bài 1) bỏ điều thứ tư, nên cần một lập luận riêng.

Prefix cache (mục 18.1, bài 2) đổi điều thứ ba: bảng khối không còn rời nhau, nhưng khối dùng chung đã đầy, không ai ghi nữa. Request bắt đầu với `computed` lớn hơn 0, và (b) đúng vì khối ấy được tính từ cùng phần đầu của dãy.

:::question induction-hypothesis

## Chọn token không nhìn sang bên cạnh

Greedy là một hàm của logit, miễn là nói rõ khi hai logit bằng nhau thì lấy id nhỏ hơn. Lấy mẫu cần số ngẫu nhiên, và đây là chỗ chứng minh dễ gãy.

Dùng một bộ sinh số chung cho cả engine thì mỗi request rút số theo thứ tự trong batch: thêm một request, mọi request phía sau nhận số khác. Cho mỗi request một bộ sinh riêng tốt hơn, nhưng đó là một trạng thái phải giữ, phải gửi, và phải khôi phục đúng khi request bị thu hồi rồi chạy lại.

Cách không cần trạng thái: tính một số $u$ phân phối đều trên $[0, 1)$ **từ** `(seed, vị trí)`, với vị trí là số token đứng trước token sắp sinh.

```python
u = np.random.default_rng((seed, position)).random()
```

Token ở vị trí 57 luôn dùng cùng một $u$, dù nó được sinh ở bước nào, cạnh ai, sau bao nhiêu lần thu hồi. Sau đó lấy token đầu tiên có xác suất cộng dồn vượt $u$ (nghịch đảo CDF, mục 2.3, bài 4). Nhiễu Gumbel mà vLLM tính bằng hàm băm của seed, vị trí và id token (mục 8.8, bài 1) theo cùng ý tưởng.

Cả hai thành phần đều cần. Chỉ dùng seed thì mọi vị trí nhận cùng một $u$. Cộng `seed + position` thì request có seed 5 ở vị trí 8 trùng số với request có seed 6 ở vị trí 7: hai câu trả lời đáng lẽ độc lập lại dùng chung một dãy số, chỉ dịch đi một chỗ. Request không gửi seed phải được cấp một seed ngẫu nhiên, như vLLM làm; nếu ai cũng nhận seed 0, một prompt gửi mười lần cho mười câu giống hệt nhau.

:::question seed-rule

## Ghép vòng lặp

Phần còn lại rất ngắn:

```python
plan = core.schedule()
if plan is None:
    return False
for output in core.commit(runner.execute(plan)):
    streams[output.request_id].put(output.token, output.finish)
return True
```

Bên trong `execute`: quên các id trong `dropped`, cập nhật bản sao theo từng tin, xếp token thành một hàng, chạy mô hình **một lần**, tăng `computed` của bản sao, chọn token. Kế hoạch chỉ có `dropped` thì không chạy mô hình.

Hủy phải làm ở hai nơi: lõi gỡ request, rồi kênh ra nhận kết thúc `ABORT` sau những token đã có. Khi lõi trả về `False`, request đã xong từ trước và kênh ra đã có lý do kết thúc thật, nên không được đụng vào nó. Engine chỉ quên một kênh khi tín hiệu kết thúc đã được đọc, nên khi client biến mất, phần phát hiện ngắt kết nối phải hủy rồi đọc nốt kênh ấy.

Nếu `execute` ném lỗi, `step` để lỗi đi ra ngoài và engine dừng hẳn (bài 1).

## Tải nào bắt được lỗi nào

Một test với một request, so với chuẩn, trông có vẻ thuyết phục. Để biết nó đáng tin tới đâu, ta cài lần lượt tám lỗi vào engine đúng và chạy sáu loại tải, mỗi loại 20 seed (trừ cột đầu, đều 8 request). Mỗi ô là số lần có ít nhất một câu trả lời sai hoặc chương trình báo lỗi. Mô hình nhỏ, trọng số ngẫu nhiên, FP64.

| lỗi | 1 request | 8 request, rộng | ngân sách 9 token | pool 7 khối | cả hai | rộng, nhiệt độ 1 |
| --- | --- | --- | --- | --- | --- | --- |
| mask quên phần đã có trong cache | 20 | 20 | 20 | 20 | 20 | 20 |
| vị trí đánh lại từ 0 ở mỗi khúc | 20 | 20 | 20 | 20 | 20 | 20 |
| đọc hết khối cuối, bỏ cả mask nhân quả | 17 | 20 | 20 | 20 | 20 | 20 |
| không gửi khối mới cho runner | 19 | 20 | 20 | 20 | 20 | 20 |
| sinh token sau mọi khúc, `commit` không kiểm tra | 0 | 0 | 20 | 0 | 20 | 0 |
| thu hồi mà giữ `computed` cũ | 0 | 0 | 0 | 20 | 20 | 0 |
| thu hồi làm mất token đã sinh | 0 | 0 | 0 | 20 | 20 | 0 |
| một bộ sinh số chung | 0 | 0 | 0 | 0 | 0 | 20 |

Nửa trên lộ ra ngay với một request. Nửa dưới chỉ gây hại khi có khúc, có thu hồi, hay có lấy mẫu trong một batch. Tám request trong một pool rộng, tức cách thử "có batch" thông thường, không bắt thêm loại nào. Test có ích phải làm cho **điều hiếm xảy ra thường xuyên**: pool chỉ vừa đủ, ngân sách vài token, khối kích thước lẻ, hủy ở mọi thời điểm, và lấy mẫu chứ không chỉ greedy.

Còn hai kỹ thuật nữa. Một là **ghi số rác** (poisoning): sau mỗi bước, ghi số rất lớn vào mọi ô không chứa token đã tính. Đọc nhầm một ô như vậy sẽ làm hỏng kết quả ngay, thay vì chỉ sai chút ít.

Hai là **test hợp đồng** (contract test): đưa thẳng cho runner một kế hoạch hợp lệ mà bộ lập lịch hiện tại không tạo ra. Lý do nằm ở lỗi thứ chín: runner xử lý `dropped` sau `Started`. Cả 120 lần chạy đều đúng. Bộ lập lịch này không nhận ai trong bước có thu hồi, nên không bao giờ gửi `dropped` và `Started` của cùng một id trong một kế hoạch (bài 1). Ngày ai đó đổi bộ lập lịch, người dùng sẽ là người đầu tiên gặp lỗi ấy. Chỉ test hợp đồng bắt được nó từ bây giờ.

:::question bug-to-load

## Bằng nhau tới đâu

Chứng minh ở trên coi phép tính là chính xác. Số thực dấu phẩy động thì không: cộng theo thứ tự khác cho kết quả khác ở các bit cuối (mục 2.6, bài 2), và thư viện chọn thứ tự theo hình dạng của ma trận. Cùng một token, tính trong hàng 5 token hay hàng 500 token, có thể ra logit hơi khác.

Chạy 300 request, mỗi request 60 token, một mình rồi cùng nhau, với pool rộng và pool chật (mô hình nhỏ, trọng số ngẫu nhiên, greedy, trên CPU). Không câu trả lời nào đổi ở cả ba độ chính xác, nhưng vì ba lý do khác nhau:

| | logit chênh nhiều nhất | hai logit cao nhất cách nhau ít nhất |
| --- | --- | --- |
| FP64 | $6 \cdot 10^{-14}$ | $7 \cdot 10^{-6}$ |
| FP32 | $2{,}8 \cdot 10^{-5}$ | $6 \cdot 10^{-6}$ |
| BF16 | 0 khi rộng; 0,0625 khi chật | 0 (ở 2,1 % số lần chọn) |

- **FP64**: sai số nhỏ hơn khoảng cách hẹp nhất tám bậc.
- **FP32**: không đổi là điều nên đợi, không phải điều được bảo đảm. Sai số của hiệu hai logit cao nhất trung bình là $2 \cdot 10^{-6}$. Với mật độ những chỗ sát nhau của mô hình này, trong 18 000 lần chọn chỉ đợi 0,03 lần đổi.
- **BF16**: trên CPU đã đo, logit trùng từng bit ở mọi lần chọn khi pool rộng, ở 99,5 % khi chật. Điều đó không nói gì về GPU. Và khi hai logit cao nhất **bằng hệt nhau**, một bit cuối khác đi là đủ đổi token.

Để xem sai số lớn hơn làm gì, ta cộng nhiễu đều trong $[-\varepsilon, \varepsilon]$ vào mọi logit của cùng 300 request, 5 seed:

| $\varepsilon$ | câu trả lời khác đi | khoảng |
| --- | --- | --- |
| $10^{-5}$ | 0,1 % | 0–0,3 % |
| $10^{-4}$ | 0,3 % | 0–0,7 % |
| $10^{-3}$ | 3,9 % | 2,3–5,0 % |
| $10^{-2}$ | 28,7 % | 25,7–30,3 % |
| $10^{-1}$ | 96,7 % | 95,7–97,3 % |

Chỉ cần một token khác là phần còn lại đi hướng khác. Con số cụ thể thuộc về mô hình này. Hệ quả thực tế:

- Kiểm tra logic của engine bằng **FP64**, đòi bằng nhau tuyệt đối. Khác một token thì gần như chắc chắn là có lỗi.
- Ở BF16 trên GPU, đừng đòi bằng nhau tuyệt đối. Tìm token đầu tiên khác nhau và xem khoảng cách giữa hai ứng viên ở đó: cỡ sai số làm tròn thì chấp nhận, lớn hơn hẳn thì là lỗi.
- `temperature = 0` không hứa cùng một câu trả lời ở mọi lần gọi, vì ai ở cùng batch thay đổi theo tải.

:::question what-breaks-equality

## Được gì

Cho 200 request vào cùng lúc (prompt 100–1 500 token, trả lời trung bình khoảng 400), đếm số bước bằng lõi của bài 1 và ước lượng thời gian bằng mô hình một bước (mục 17.1, bài 1) cho Llama 3 8B (hằng số giả định, không đo trên H100):

| | lần chạy qua trọng số | token qua trọng số | thời gian ước lượng |
| --- | --- | --- | --- |
| từng request một | 76 388–79 931 | 231 954–245 292 | 615–643 s |
| tối đa 64 cùng chạy | 2 080–2 422 | như trên | 23–26 s |

(Khoảng trên 5 seed; ngân sách 512 token, pool đủ rộng nên không thu hồi ai.) Số token phải tính **không đổi**. Cái giảm là số lần đọc trọng số, 33–37 lần, và thời gian giảm 25–27 lần vì mỗi bước giờ dài hơn. Với $\eta_F \in \{0{,}5; 0{,}9\}$ và $\eta_W \in \{0{,}6; 0{,}9\}$ (tỉ lệ đạt được của tốc độ tính và của băng thông), tỉ số thời gian của seed đầu nằm trong 23–26 lần. Batch không làm ít việc hơn; nó chia một lần đọc trọng số cho nhiều request.

:::question count-passes

So với vLLM, engine này còn thiếu: copy-on-write (mục 18.1, bài 1), prefix cache (mục 18.1, bài 2), kernel attention đọc thẳng bảng khối, lập kế hoạch trước (bài 1), speculative decoding (mục 20.1, bài 1), nhiều GPU (mục 23.1). Thêm từng thứ, cùng một bộ test cho biết nó có làm đổi câu trả lời không, trừ speculative decoding khi lấy mẫu.

## Bài tập

Bạn viết `engine.py`. `core.py` là phần lõi hoàn chỉnh của bài 1, `model.py` là một GPT nhỏ kiểu Llama chỉ gồm các phép xử lý từng token, `reference.py` là bản chạy một mình; cả ba chỉ để đọc.

- `token_slots`, `build_batch`: từ kế hoạch tới hàng token.
- `attend`: attention nhân quả của một request, với một phần token đã có trong cache.
- `choose_token`: hàm của logit, tham số và vị trí.
- `ModelRunner`: bản sao trạng thái, ghi rồi đọc pool, một lần chạy mỗi bước.
- `Engine`: vòng lặp, hủy, và `generate` cho nhiều request hơn hàng đợi chứa được.

`python run.py` chạy năm request greedy trên một pool quá nhỏ và so từng câu trả lời với `reference.py`. Bản ấy không dùng dòng nào của bạn, nên lỗi có cả khi chạy một mình cũng hiện ra.

Test kiểm tra từng hàm, rồi cả engine ở FP64 so với bản tham chiếu ấy cộng luật lấy mẫu, viết riêng trong file test. Năm loại tải (rộng, chật, khúc nhỏ, chật cả hai, khối một token) chạy với greedy và lấy mẫu, và có ghi số rác sau mỗi bước. Một tải khác cho request tới, bị hủy và được đọc ở thời điểm ngẫu nhiên. Runner còn được đưa riêng một kế hoạch có `dropped` và `Started` cùng id.

:::exercise batched-engine

## Tóm tắt

- Đặc tả của engine: mỗi request nhận đúng câu trả lời khi chạy một mình. Batch, khúc và thu hồi chỉ được đổi thời gian.
- Mọi phép tính trừ attention xử lý từng token. Attention ghi trước, đọc sau, và không bao giờ đọc quá phần đã tính (mục 18.1, bài 1).
- Chứng minh bằng quy nạp cho biết đúng những điều phải giữ, và mỗi điều cần một tải làm nó lộ ra. Một request chạy đúng không nói gì về thu hồi.
- Số ngẫu nhiên tính từ (seed, vị trí) làm câu trả lời không phụ thuộc request cùng batch (mục 8.8, bài 1).
- Đòi bằng nhau tuyệt đối ở FP64. Ở độ chính xác thấp, sai số làm tròn có thể đổi một token, rồi đổi cả phần sau (mục 2.6, bài 2).
