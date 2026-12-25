# Batch cố định và batch liên tục

Một bước decode đọc toàn bộ trọng số dù batch có một chuỗi hay ba mươi hai chuỗi (mục 14, bài 3), nên phục vụ LLM rẻ hay đắt phụ thuộc vào việc batch có đầy hay không. Giữ batch đầy khó hơn nghe qua: request đến lúc nào cũng được, prompt dài ngắn khác nhau, và không ai biết trước câu trả lời sẽ dừng ở token nào. Bài này so hai cách gom. Cách thứ nhất chốt danh sách request rồi chạy tới khi tất cả xong. Cách thứ hai xếp lại danh sách ở **mỗi bước**, và là cách các engine như vLLM và SGLang dùng.

## Batch cố định

Hàng đợi có khóa của mục 1.4, bài 3 đã có một phép gom: luồng của mô hình lấy mọi request đang có, tối đa một số cho trước, rồi chạy cả nhóm. Với mô hình phân loại ảnh, đó là toàn bộ câu chuyện, vì mỗi request cần đúng một lần forward. Với mô hình sinh văn bản, một nhóm cần hàng trăm lần forward, và câu hỏi là khi nào nhóm được phép thay đổi.

**Batch cố định** (static batching, hay request-level batching) trả lời: không bao giờ, cho tới khi mọi câu trả lời trong nhóm đã xong. Engine lấy tối đa $B$ request, đệm các prompt về cùng độ dài, prefill một lần, rồi decode cả nhóm. Đây là điều `model.generate` của transformers làm khi bạn đưa vào một danh sách prompt (mục 8.7, bài 1). Nó đơn giản vì tensor luôn là hình chữ nhật: $B$ hàng, mỗi hàng dài bằng nhau.

Cái giá xuất hiện ngay khi một hàng xong trước. Lấy bốn request đến cùng lúc, engine có hai chỗ, mỗi bước tốn một đơn vị thời gian và cho mỗi hàng một token (token đầu tiên do chính bước prefill sinh ra). Độ dài câu trả lời là A 2, B 5, C 3, D 2 token.

| Bước | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Chỗ 1 | A | A | trống | trống | trống | C | C | C |
| Chỗ 2 | B | B | B | B | B | D | D | trống |

Tám bước, mười sáu ô, mười hai token. Bốn ô để trống không miễn phí: hàng của A vẫn đi qua mọi lớp ở bước 3–5, sinh ra token đệm rồi bị bỏ đi, và cache của nó vẫn chiếm chỗ. Trong khi đó C đứng chờ tới hết bước 5 dù một chỗ đã trống từ sau bước 2.

Trả câu trả lời của A cho người dùng ngay ở bước 2 là việc nên làm, nhưng nó chỉ sửa độ trễ của A. Chỗ của A vẫn không dùng được cho ai, vì bước kế tiếp của tensor vẫn có hai hàng.

:::question why-early-finish

## Phần chỗ bị bỏ trống

Gọi $T_1, \dots, T_B$ là độ dài các câu trả lời của một nhóm. Nhóm chạy $\max_i T_i$ bước, mỗi bước có $B$ hàng, và chỉ $\sum_i T_i$ ô cho ra token có người cần. Qua nhiều nhóm liên tiếp, tỉ lệ ô có ích là

$$e = \frac{\mathbb{E}\left[\sum_i T_i\right]}{\mathbb{E}\left[B \max_i T_i\right]} = \frac{\mathbb{E}[T]}{\mathbb{E}[\max(T_1, \dots, T_B)]}$$

Tử số không phụ thuộc $B$. Mẫu số thì có: gom càng nhiều câu trả lời, câu dài nhất càng dài. Vậy thứ quyết định $e$ là **độ tản** của độ dài, không phải độ dài trung bình. Nếu mọi câu trả lời dài bằng nhau thì $e = 1$ với mọi $B$.

Có một trường hợp tính được trọn vẹn. Giả sử độ dài theo phân phối mũ với trung bình $\mu$, tức là ở mọi thời điểm, xác suất dừng trong bước kế tiếp không phụ thuộc vào việc đã viết được bao nhiêu. Cho cả $B$ hàng chạy cùng lúc:

1. Khi còn $j$ hàng chưa xong, mỗi hàng dừng với tốc độ $1/\mu$, nên có ai đó dừng với tốc độ $j/\mu$. Thời gian chờ tới lần dừng kế tiếp trung bình là $\mu/j$.
2. Phân phối mũ không nhớ quá khứ, nên sau mỗi lần dừng, các hàng còn lại lại như mới bắt đầu, chỉ là ít hơn một hàng.
3. Cộng các khoảng chờ từ $j = B$ xuống $j = 1$:

$$\mathbb{E}[\max] = \mu \left(\frac{1}{B} + \frac{1}{B-1} + \dots + 1\right) = \mu H_B, \qquad e = \frac{1}{H_B}$$

$H_B$ là số điều hòa thứ $B$. Với $B = 8$, $H_8 = 2{,}718$ nên $e = 37$ %. Với $B = 32$, $H_{32} = 4{,}059$ nên $e = 25$ %. Batch lớn gấp bốn lần, nhưng số ô có ích mỗi bước chỉ tăng từ $8 \cdot 0{,}368 = 2{,}9$ lên $32 \cdot 0{,}246 = 7{,}9$, tức 2,7 lần.

Độ dài thật không theo phân phối mũ. Bảng dưới lấy 64 000 độ dài từ vài phân phối rồi cắt thành nhóm (mô phỏng; trung bình của năm seed, các seed cách nhau dưới 0,01):

| Độ dài câu trả lời | $e$ ở $B = 8$ | $e$ ở $B = 32$ |
|---|---|---|
| bằng nhau | 100 % | 100 % |
| đều trên 1–400 | 56 % | 52 % |
| mũ, trung bình 200 | 37 % | 25 % |
| log-chuẩn, trung vị 200, $\sigma = 0{,}8$ | 39 % | 25 % |

Hàng thứ hai cho thấy đuôi quan trọng hơn độ rộng. Phân phối đều có trần ở 400, nên câu dài nhất không thể vượt hai lần trung bình và $e$ không xuống dưới một nửa. Hai phân phối cuối có đuôi dài: thỉnh thoảng một câu trả lời dài gấp năm, sáu lần trung bình, và cả nhóm phải chờ nó.

Phần lãng phí thứ hai nằm ở prefill. Các prompt cũng được đệm về độ dài của prompt dài nhất, nên prefill của nhóm tốn $B \cdot \max_i P_i$ token chứ không phải $\sum_i P_i$. Lập luận trên áp dụng y nguyên, với $P$ thay cho $T$.

:::question seat-efficiency

## Xếp lại batch ở mỗi bước

Không có lý do nào bắt danh sách request phải đứng yên. Sau mỗi bước, engine đã biết hàng nào vừa sinh token kết thúc. Nó có thể trả hàng đó, lấy một request mới từ hàng đợi vào đúng chỗ ấy, rồi chạy bước kế tiếp với danh sách mới. Đây là **iteration-level scheduling** của Orca (Yu và cộng sự, OSDI 2022), ngày nay thường gọi là **batch liên tục** (continuous batching):

```text
lặp:
    đưa các request vừa đến vào hàng đợi
    nhận request từ đầu hàng đợi, chừng nào còn chỗ
    chạy một bước cho mọi request đang chạy
    gửi token mới đi; bỏ các request vừa xong
```

Cùng bốn request ở trên, vẫn hai chỗ:

| Bước | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Chỗ 1 | A | A | C | C | C | D | D |
| Chỗ 2 | B | B | B | B | B | trống | trống |

Bảy bước thay vì tám. Quan trọng hơn là C: token đầu tiên của nó tới ở bước 3 thay vì bước 6. Ở cuối bảng vẫn có ô trống, nhưng vì hàng đợi đã hết, không phải vì luật gom. Khi hàng đợi không bao giờ cạn, mọi chỗ đều có người dùng, và tỉ lệ ô có ích tiến tới 1 dù độ dài tản ra sao.

Thứ tự nhận vẫn là đến trước phục vụ trước (FCFS). Với luật này, không request nào bị một request đến sau nó giành chỗ. Lời hứa đó chỉ nói về lúc **bắt đầu**: một request dài bắt đầu trước vẫn có thể kết thúc sau một request ngắn. Thay FCFS bằng luật khác là chuyện của bài 4.

Hai điều vừa đổi ở phía CPU. Bộ lập lịch bây giờ chạy ở **mỗi bước**, tức hàng chục tới hàng trăm lần mỗi giây, nên mọi việc nó làm đều có thể kéo dài phần thời gian cố định của bước đó (mục 17.1, bài 1). Và một request phải được mô tả đủ để xen vào giữa chừng: token đã sinh, độ dài cache, tham số lấy mẫu riêng, bộ dò chuỗi dừng riêng (mục 8.8, bài 2). Không còn "tham số của batch" nữa.

:::question iteration-trace

## Batch không cần chữ nhật

Muốn C vào cạnh B ở bước 3, một bước phải chứa cả prefill của C lẫn decode của B. Với tensor chữ nhật thì không xếp được. Orca liệt kê ba cặp không gom được theo cách cũ: hai request cùng prefill nhưng prompt dài khác nhau; hai request cùng decode nhưng đang ở vị trí khác nhau, nên key và value của chúng dài khác nhau; một request prefill cạnh một request decode. Request đến ở những thời điểm khác nhau gần như luôn rơi vào một trong ba cặp đó.

Lối ra là nhìn xem phép toán nào thật sự cần biết token thuộc chuỗi nào:

- **Lớp tuyến tính, MLP, chuẩn hóa, embedding** xử lý từng token độc lập. Chúng chỉ cần một ma trận $[x, d_\text{model}]$, với $x$ là tổng số token đi qua trọng số ở bước này. Token đó là token thứ mấy của ai không quan trọng.
- **RoPE** cần vị trí của token trong chuỗi của chính nó.
- **Attention** cần biết ranh giới chuỗi: query của một token chỉ nhìn key trong cache của chuỗi mình.

Vậy ta xếp mọi token mới liền nhau thành một hàng dài, kèm vị trí và các mốc ranh giới. Lớp tuyến tính chạy một lần trên cả hàng; attention chạy theo từng chuỗi. Orca gọi cách này là **selective batching**. Ví dụ, một prompt mới ba token đi cùng hai chuỗi đang decode, đã có 10 và 4 token trong cache:

| | chuỗi 0 (prompt mới) | | | chuỗi 1 | chuỗi 2 |
|---|---|---|---|---|---|
| token | 5 | 6 | 7 | 42 | 17 |
| vị trí | 0 | 1 | 2 | 10 | 4 |

Mốc ranh giới là $[0, 3, 4, 5]$: chuỗi thứ $i$ giữ các token từ mốc $i$ tới trước mốc $i + 1$. Chỉ token cuối của mỗi chuỗi cần logit, tức các chỉ số 2, 3, 4; tính logit cho hai token đầu của prompt là nhân thêm hai lần với ma trận từ vựng rồi bỏ đi.

So với tensor chữ nhật $3 \times 3$ (đệm hai chuỗi decode lên ba token), hàng dài có 5 token thay vì 9. Với một prompt 2 000 token đi cùng 31 chuỗi decode, đó là 2 031 token so với 64 000. Không engine nào chịu nổi cách thứ hai, nên "không đệm" không phải là một tối ưu nhỏ mà là điều kiện để trộn được hai pha.

Phần attention phải trả giá cho sự linh hoạt này: mỗi chuỗi có một cache dài riêng, lớn dần, và rải rác trong bộ nhớ. Kernel attention phải nhận độ dài từng chuỗi và nơi tìm cache của nó. Cách cấp phát cache để làm được điều đó là nội dung của mục 18.1, bài 1.

:::question selective-batching

## Tính thời gian của một bước

Để biết hai cách gom khác nhau bao nhiêu theo giây, ta cần thời gian của một bước. Bài này và ba bài sau dùng mô hình của mục 17.1, bài 1:

$$t_\text{step} = t_0 + \max\left(\frac{2Nx}{\eta_F F}, \frac{S}{\eta_W W}\right) + \frac{\kappa\, n_\text{read}}{\eta_W W}$$

$x$ là số token đi qua trọng số, $n_\text{read}$ là số token đã nằm trong cache mà bước này phải đọc. $N$ là số tham số, $S$ là số byte trọng số đọc trong một bước, $\kappa$ là số byte cache của một token. $F$ và $W$ là tốc độ tính và băng thông bộ nhớ ghi trên giấy, $\eta_F$ và $\eta_W$ là tỉ lệ đạt được, $t_0$ là phần thời gian cố định của mỗi bước. Hàng dài ở trên cho ngay cả hai: mỗi chuỗi decode góp 1 vào $x$ và độ dài cache của nó vào $n_\text{read}$; mỗi prompt mới góp $P$ vào $x$ và 0 vào $n_\text{read}$. FLOP của attention và việc ghi cache được bỏ qua.

Các bảng mô phỏng của module này dùng Llama 3 8B trên H100: $N = 8 \cdot 10^9$, $S = 16$ GB, $\kappa = 131\,072$ byte mỗi token, $F = 989{,}5$ TFLOP/s, $W = 3{,}35$ TB/s, cùng ba hằng số $t_0 = 2$ ms, $\eta_F = 0{,}7$, $\eta_W = 0{,}8$. Ba số cuối là **giả định, không đo trên H100**; chúng lấy theo cỡ các giá trị mà mục 17.1 khớp được trên RTX 5060 Ti, với $\eta_F$ đặt thấp hơn một chút. Vì thế mỗi kết luận được chạy lại với $\eta_F \in \{0{,}5; 0{,}9\}$ và $\eta_W \in \{0{,}6; 0{,}9\}$, và bài sẽ nói chỗ nào kết luận đổi.

Thử tay một bước: 31 chuỗi decode, mỗi chuỗi 800 token trong cache, cùng một prompt mới 500 token. Ta có $x = 531$, $n_\text{read} = 24\,800$. Phần tuyến tính là $\max(16 \cdot 10^9 \cdot 531 / 692{,}7 \cdot 10^{12};\ 16 \cdot 10^9 / 2{,}68 \cdot 10^{12}) = \max(12{,}3; 6{,}0) = 12{,}3$ ms. Đọc cache tốn $131\,072 \cdot 24\,800 / 2{,}68 \cdot 10^{12} = 1{,}2$ ms. Cả bước là $2 + 12{,}3 + 1{,}2 = 15{,}5$ ms, so với 9,2 ms nếu không có prompt mới. Cả 31 người đang đọc câu trả lời của mình đều chờ thêm 6,3 ms đó.

## Được gì, trả gì

Mô phỏng dưới cho 1 500 request đến ngẫu nhiên (khoảng cách theo phân phối mũ), prompt trung vị 500 token, câu trả lời trung vị 200 token, cả hai log-chuẩn với $\sigma = 0{,}8$, tối đa 32 request chạy cùng lúc. Mỗi ô là trung bình của năm seed, trong ngoặc là khoảng nhỏ nhất–lớn nhất. TTFT tính trên các request, ITL tính trên các khoảng cách giữa hai token (mục 17.1, bài 2).

| Tải | Cách gom | Thông lượng (token ra/s) | TTFT p50 (s) | TTFT p99 (s) | ITL p99 (ms) |
|---|---|---|---|---|---|
| 1 request/s | cố định | 274 | 2,9 | 15,6 | 12,3 |
| | liên tục | 276 | 0,018 | 0,077 | 8,5 |
| 2 request/s | cố định | 512 (465–543) | 43 | 72 | 18,9 |
| | liên tục | 548 (523–575) | 0,019 | 0,080 | 11,6 |
| 4 request/s | cố định | 526 (469–572) | 209 | 406 | 19,1 |
| | liên tục | 1 083 (1 033–1 141) | 0,020 | 0,087 | 21,0 |
| 8 request/s | cố định | 533 (465–594) | 304 | 579 | 19,1 |
| | liên tục | 2 106 (2 014–2 239) | 0,023 | 0,46 | 33,3 |

**Thông lượng.** Batch cố định chạm trần ở khoảng 530 token/s. Từ 2 request/s trở lên nó không theo kịp, hàng đợi dài ra mãi, và TTFT trong bảng chỉ phản ánh việc mô phỏng dừng sau 1 500 request: chạy lâu hơn thì con số còn lớn hơn. Batch liên tục vẫn theo kịp ở 8 request/s. Trần của nó, đo ở 12 request/s, là 2 786 token/s (2 659–2 880), gấp khoảng năm lần.

**TTFT.** Ở 1 request/s cả hai cách đều theo kịp tải, thông lượng như nhau, mà TTFT trung vị vẫn chênh 160 lần. Thông lượng không nhìn thấy điều này. Request đến giữa chừng một batch cố định phải chờ hết câu trả lời dài nhất của người khác; với batch liên tục, nó chờ hết **bước** đang chạy.

**ITL.** Đây là chỗ batch liên tục phải trả. Từ 4 request/s trở lên, ITL p99 của nó tệ hơn, và **khoảng lặng** dài nhất (ITL lớn nhất; mục 17.1, bài 2) lên tới khoảng 160 ms so với 20 ms của batch cố định, vì prefill của người mới chen vào giữa hai token của người cũ. Ở tải thấp thì ngược lại: batch cố định có ITL p99 xấu hơn, vì nó đọc cả phần cache đệm và luôn kéo theo các hàng đã xong.

Hai kết luận đầu giữ nguyên ở cả bốn góc của khoảng hằng số: ở 8 request/s, batch cố định đạt 410–600 token/s, batch liên tục 2 065–2 117. Kết luận về ITL p99 thì phụ thuộc hằng số: ở 4 request/s, với $\eta_F = 0{,}9$ (prefill rẻ hơn), batch cố định vẫn là bên xấu hơn. Riêng khoảng lặng **dài nhất** luôn thuộc về batch liên tục, và bài 3 xử lý nó.

Mục 17.1, bài 1 còn đo thấy một prefill nhỏ trộn vào decode tốn hơn công thức nói. Vì vậy ta chạy lại với giả định xấu nhất: ở bước có prefill, mọi token đều trả đủ giá tính toán, cộng thêm vào thời gian đọc trọng số (bài 3 dùng một công thức gần như vậy, chỉ tính đủ giá cho token của khúc). Trần của batch liên tục còn 2 652 token/s; hai kết luận đầu không đổi.

Orca, so với hệ thống tốt nhất trước nó là FasterTransformer, báo thông lượng cao hơn 36,9 lần ở cùng độ trễ, đo với GPT-3 175B. Đừng mang con số ấy đi nơi khác: nó phụ thuộc độ tản của độ dài, mức độ trễ được chọn để so, và cả hai bản cài đặt.

:::question ttft-static

## Khi nào batch cố định là đủ

Công thức của $e$ cũng cho biết khi nào không cần gì phức tạp hơn:

- **Không sinh token.** Mô hình embedding, reranker và bộ phân loại (mục 8.9, bài 1) chỉ chạy một lần forward. Mọi hàng xong cùng lúc, nên $e = 1$. Gom các đầu vào có độ dài gần nhau để bớt đệm là đủ.
- **Độ dài đầu ra biết trước và bằng nhau**, ví dụ luôn sinh đúng một nhãn.
- **Xử lý ngoại tuyến** có thể bớt lãng phí bằng cách sắp theo độ dài, nhưng thường chỉ biết độ dài prompt. Độ dài câu trả lời vẫn tản, nên engine liên tục vẫn thắng về thông lượng dù không ai quan tâm TTFT.

Thử kiểm tra khi hàng đợi không bao giờ cạn (100 request/s, năm seed). Với độ dài tản như trên, batch cố định đạt 532 token/s, batch liên tục 2 831, gấp 5,3 lần. Cho mọi câu trả lời dài đúng 200 token: 1 412 so với 2 766, còn hai lần, vì prompt vẫn phải đệm. Cho cả prompt dài bằng nhau: 2 932 so với 3 050, còn 4 %. Điều này dẫn tới một bẫy khi đo: một benchmark đặt mọi prompt và mọi câu trả lời cùng độ dài đã xóa mất chính thứ làm hai cách gom khác nhau. Muốn chọn engine cho tải của mình, hãy phát lại phân phối độ dài thật.

Còn một hệ quả ít người ngờ. Trong batch liên tục, những ai chạy cùng bạn thay đổi ở từng bước, nên kích thước ma trận đi vào các lớp tuyến tính cũng thay đổi, và với nó là thứ tự cộng dồn số thực. Mục 2.6, bài 2 đã cho thấy hậu quả: cùng prompt, nhiệt độ 0, hai lần gọi vẫn có thể rẽ sang hai câu trả lời.

:::question when-static-is-fine

Bài này đã giả định một điều dễ dãi: có 32 chỗ, và ai vào chỗ cũng chạy được tới cuối. Thật ra cache của mỗi chuỗi lớn thêm ở mỗi bước, và không ai biết nó sẽ lớn tới đâu. Chuyện gì xảy ra khi bộ nhớ hết giữa chừng là nội dung của bài 2.

## Bài tập

Bạn viết hai bộ mô phỏng trong `batching.py`. Thời gian chỉ đến từ một hàm giá `step_cost(weight_tokens, cached_tokens)` được truyền vào, tức $x$ và $n_\text{read}$ của bài, nên cùng một đầu vào luôn cho cùng một kết quả.

- `batch_efficiency`: tỉ lệ ô có ích của batch cố định.
- `flatten_step`: xếp token của nhiều chuỗi thành một hàng dài, kèm vị trí, mốc ranh giới và chỉ số cần logit.
- `run_static_batch`, `simulate_static`: một nhóm chạy tới hết câu dài nhất, và cả hàng đợi các nhóm.
- `simulate_continuous`: xếp lại danh sách ở mỗi bước.

Test kiểm tra hai công thức với ví dụ tính tay và với $1/H_B$, từng con số $x$ và $n_\text{read}$ mà hàm giá nhận được, thứ tự nhận request, request đến đúng lúc một bước vừa hết, đồng hồ nhảy qua lúc không có việc, và việc hai cách gom cho cùng kết quả khi chỉ có một request hoặc khi mọi request giống hệt nhau.

:::exercise batching-simulator

## Tóm tắt

- Batch cố định chạy tới hết câu trả lời dài nhất, nên chỉ $\mathbb{E}[T]/\mathbb{E}[\max T]$ số ô có ích: khoảng 25 % ở $B = 32$ khi độ dài có đuôi dài. Độ tản của độ dài quyết định, không phải độ dài trung bình.
- Batch liên tục chọn lại danh sách ở mỗi bước. Request mới chờ hết một bước thay vì chờ hết câu trả lời của người khác, và chỗ trống được dùng lại ngay.
- Trộn prefill với decode đòi bỏ tensor chữ nhật: lớp tuyến tính nhận một hàng token liền nhau, attention chạy theo từng chuỗi trên cache cấp phát ở mục 18.1, bài 1.
- Đổi lại, prefill của người mới tạo khoảng lặng giữa hai token của người đang chạy. Bài 3 chia nhỏ prefill để giới hạn khoảng lặng đó.
- Số chỗ không phải là giới hạn thật; bộ nhớ cho cache mới là giới hạn. Bài 2 bàn việc nhận ai và lấy lại chỗ của ai.
