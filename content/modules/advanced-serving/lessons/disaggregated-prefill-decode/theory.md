# Tách prefill và decode: khi nào đáng

Một GPU vừa làm prefill vừa làm decode buộc hai loại việc rất khác nhau chờ nhau. Ý tưởng tách chúng ra nghe hiển nhiên: vài GPU chỉ làm prefill, vài GPU chỉ làm decode, và chuyển KV cache ở giữa. Bài 1 cho thấy việc chuyển có thể rẻ. Nhưng số GPU không đổi, nên GPU dành cho pha này là GPU lấy đi của pha kia. Câu hỏi của bài: **với cùng số GPU, tách hai pha có phục vụ được nhiều request hơn trong giới hạn độ trễ không?**

Câu trả lời ngắn, từ mô phỏng của bài: khi giới hạn TPOT chặt thì tùy một khúc prefill làm bước decode chậm đi bao nhiêu; khi giới hạn lỏng thì không.

## Hai pha giẫm lên nhau thế nào

Nhắc lại mô hình một bước của mục 17.1, bài 1:

$$t_\text{step} = t_0 + \max\!\left(\frac{2Nx}{\eta_F F},\ \frac{S}{\eta_W W}\right) + \frac{\kappa\, n_\text{read}}{\eta_W W}$$

với $x$ là số token đi qua trọng số, $n_\text{read}$ là số token cache phải đọc, $N$ là số tham số, $S$ là số byte trọng số, $\kappa$ là số byte KV cache mỗi token. $F$ và $W$ là FLOP/s và băng thông bộ nhớ lý thuyết của GPU; $\eta_F$ và $\eta_W$ là phần đạt được của chúng. Bài dùng Llama 3 8B trên một H100 **giả định**: $t_0$ = 2 ms, $\eta_F$ = 0,7, $\eta_W$ = 0,8, không số nào đo trên H100. FLOP của attention và byte ghi cache bị bỏ qua.

**Tính tay.** GPU đang decode 64 chuỗi, mỗi chuỗi có 1 000 token cache.

- Phần tuyến tính: 64 token cần 1,5 ms tính, đọc trọng số cần $16 / (0{,}8 \cdot 3\,350)$ = 5,97 ms. Lấy số lớn: 5,97.
- Đọc cache: $131\,072 \cdot 64\,000 / 2{,}68 \cdot 10^{12}$ = 3,13 ms.
- Một bước: $2 + 5{,}97 + 3{,}13$ = **11,1 ms**.

Giờ một prompt 2 000 token tới, và cả prompt vào cùng bước đó. $x$ = 2 064, phần tuyến tính thành 47,7 ms, bước dài **52,8 ms**. Cả 64 người đang đọc thấy chữ đứng lại gần năm lần lâu hơn bình thường. Chiều ngược lại cũng có: prompt phải chờ bước đang chạy xong, và chia công suất tính với decode.

Mục 19.1, bài 3 có thuốc: **chunked prefill**. Đặt ngân sách token mỗi bước, chẳng hạn 256: 64 cho decode, 192 cho prompt. Prompt cần 11 bước thay vì một, và mỗi bước ngắn hơn. Đây mới là đối thủ thật của việc tách.

## Đường đi của một request

Khi tách, một request đi qua các bước sau. Gọi P là máy prefill, D là máy decode.

1. Router gửi prompt cho P, với giới hạn sinh một token.
2. P tính prompt, sinh token đầu, và **giữ lại** các khối KV cache của request.
3. P trả lời kèm chỗ tìm các khối đó: máy nào, khối nào.
4. Router gửi request cùng thông tin ấy cho D.
5. D cấp chỗ, đọc các khối từ P (bài 1), rồi báo cho P biết để P thả chúng.
6. D decode tới hết.

:::question request-path

**Thời gian chuyển hiện ra ở đâu?** Tùy ai đưa token đầu cho người dùng.

- Nếu P gửi token đầu ngay, TTFT không chứa việc chuyển. Nó nằm trong **khoảng cách đầu tiên**, giữa token một và token hai. Splitwise tả đúng như vậy: phần trễ nhìn thấy rơi vào token thứ hai. Bài tập dùng cách này.
- Trong router mẫu đi cùng bài kiểm tra của vLLM 0.35.0, token của P bị bỏ đi. D nhận đủ cache của prompt, tính lại token cuối cùng của prompt để có logits, và sinh token đầu. Khi đó việc chuyển và lần chờ ở D nằm trong **TTFT**.

Trước khi so TTFT của hai bên, hãy hỏi token đầu đến từ máy nào.

TPOT gần như không thấy việc chuyển: với $T$ token đầu ra, nó chia thời gian cho $T - 1$. Với $T$ = 200, một lần chuyển 5 ms thêm 0,025 ms vào TPOT. Muốn thấy nó thì nhìn khoảng cách đầu tiên, hoặc phân vị cao của ITL (mục 17.1, bài 2).

:::question where-transfer-lands

## Bao nhiêu GPU cho mỗi pha

Mỗi pha có một **công suất**, số request mỗi giây một GPU chịu nổi. Hai pha nối tiếp, nên hệ thống nhanh bằng pha yếu hơn.

**Tính tay**, với prompt 2 000 token, đầu ra 200 token, giới hạn TPOT 15 ms.

*Prefill.* Một prompt mất $2 + 46{,}2$ = 48,2 ms. Một GPU làm tối đa $1/0{,}0482$ = **20,7** request/s.

*Decode.* Mỗi chuỗi có trung bình khoảng 2 100 token cache, nên thêm một chuỗi là thêm 0,103 ms đọc. Bước 15 ms chứa được $(15 - 2 - 5{,}97)/0{,}103 \approx 68$ chuỗi. Mỗi request ở lại $199 \cdot 15$ ms = 2,99 s. Theo định luật Little, tốc độ là $68/2{,}99$ = **22,8** request/s.

Hai công suất gần bằng nhau, nên tỉ lệ đúng là khoảng 1 : 1. Bốn GPU chia 2P + 2D chịu được $\min(41{,}4;\ 45{,}6)$ = 41,4 request/s. Chia 1P + 3D chỉ được 20,7, và hai GPU decode gần như ngồi chơi.

Đó là cái giá đầu tiên: **số GPU là số nguyên, còn tỉ lệ thì trôi**. Prompt dài gấp đôi vào buổi chiều, hay đầu ra ngắn đi sau khi đổi sản phẩm, là tỉ lệ đúng đổi. Engine dùng chung thì tự cân bằng, vì mọi GPU làm được cả hai việc. Con số 41,4 cũng là trần lý tưởng: request tới ngẫu nhiên nên tạo hàng đợi trước khi chạm trần.

:::question ratio

## Bước trộn tốn bao nhiêu

Với engine dùng chung, mọi thứ quy về một con số: thêm $c$ token prompt vào một bước đang decode $B$ chuỗi thì bước dài thêm bao nhiêu? Có ba cách tính, và bài mô phỏng cả ba.

**Một lượt.** Mọi token đi qua trọng số trong một phép nhân: $\max(2N(B + c)/\eta_F F,\ S/\eta_W W)$. Decode một mình bị giới hạn bởi băng thông, GPU có dư sức tính, nên khúc prompt **đi nhờ miễn phí** tới khi $B + c$ chạm điểm gãy, ở đây khoảng 258 token. Đây là dạng chuẩn của khóa học.

**Khúc cộng thêm.** Bước decode, rồi cộng trọn thời gian tính của khúc: thêm $2Nc/\eta_F F$ từ token đầu tiên. Không có gì miễn phí, nhưng trọng số chỉ đọc một lần. Đây là công thức bi quan của mục 19.1, bài 3.

**Hai lượt.** Một lượt decode rồi một lượt prefill, mỗi lượt đọc trọng số một lần. Đây là một giả định "nếu như", cho một engine không trộn hai loại việc trong một bước.

Với 64 chuỗi ở trên và khúc $c$ = 192:

| Cách tính | Phần tuyến tính | Cả bước |
|---|---|---|
| Decode một mình | 5,97 ms | 11,1 ms |
| Một lượt | $\max(5{,}91;\ 5{,}97)$ | 11,1 ms |
| Khúc cộng thêm | $5{,}97 + 4{,}44$ | 15,5 ms |
| Hai lượt | $5{,}97 + 5{,}97$ | 17,1 ms |

:::question mixed-step

**Số đo ủng hộ cách nào?** Mục 17.1, bài 1 đo bước trộn trên RTX 5060 Ti, với một mô hình cỡ 3B và PyTorch chạy eager: 32 chuỗi, mỗi chuỗi có 512 token trong cache. Bảng này trích bốn dòng của bảng ở đó. Mỗi dòng có mốc "chỉ decode" riêng, đo xen kẽ với nó. Hai cột cuối là hai cách tính đầu, với hằng số khớp cho chính máy đó; đơn vị là ms:

| Khúc $c$ | Phần trước của prompt trong cache | Chỉ decode | Bước trộn | Một lượt | Khúc cộng thêm |
|---|---|---|---|---|---|
| 96 | 0 | 27,82 | 34,51 | 28,3 | 39,7 |
| 128 | 0 | 27,87 | 40,18 | 33,0 | 44,4 |
| 128 | 2 048 | 28,13 | 51,11 | 33,6 | 45,0 |
| 512 | 2 048 | 28,62 | 122,29 | 90,3 | 101,4 |

Ba điều đọc được từ bảng:

- **Khúc nhỏ không miễn phí.** 128 token làm bước dài thêm 12,3 ms. Dạng "một lượt" thấp tới 18 % ở các khúc nhỏ này, còn dạng "khúc cộng thêm" thường cao, tới 15 %.
- **Khúc sau đắt hơn khúc đầu.** Hai dòng cuối là khúc của một prompt đã có 2 048 token trong cache. "Một lượt" thấp 34 % và 26 %, và cả "khúc cộng thêm" cũng thấp 12 % và 17 %. Trong chunked prefill, **mọi** khúc từ khúc thứ hai là loại này, nên mô phỏng bỏ qua phần thiếu ấy thì lạc quan cho engine chung.
- **Bước trộn không phải hai lượt**: nó rẻ hơn hai bước riêng 10 tới 18 ms trong đợt đo ấy.

Vì sao mô hình thiếu? Mục 17.1 chỉ ra một phần: thời gian nhân với trọng số tăng theo bậc thang chứ không phẳng tới điểm gãy. Phần còn lại là việc riêng của khúc ngoài các phép nhân đó. Có lẽ nó ở attention, nhưng chưa ai tách ra được, nên hãy coi nguyên nhân là câu hỏi mở.

Vậy với khúc nhỏ, cách thứ hai gần số đo hơn, **trên máy đó, với phần mềm đó**. Ta không biết một engine tối ưu trên H100 nằm ở đâu. Vì vậy bài báo cả hai.

## So sánh công bằng

Một so sánh giữa hai kiến trúc cần bốn thứ:

- **Cùng số GPU.** Ở đây là bốn.
- **Cùng luồng request**, cùng thời điểm tới, cùng độ dài.
- **Mỗi bên đều được chỉnh.** Engine chung được chọn ngân sách tốt nhất trong bảy mức từ 128 tới 16 384 (mức cuối là "cả prompt một lần"). Bên tách được chọn cách chia tốt nhất trong ba cách, và máy prefill chạy trọn một prompt mỗi bước hoặc gom tới 16 384 token, tùy cách nào hơn.
- **Một thước đo có giới hạn độ trễ.** Ta dùng **tốc độ tối đa đạt SLO**: tốc độ tới cao nhất mà ít nhất 90 % request đạt cả TTFT lẫn TPOT. DistServe gọi đại lượng này, chia cho số GPU, là goodput. Khóa học giữ chữ goodput cho số request đạt SLO mỗi giây ở **một tải cho trước** (mục 17.1, bài 2).

Hai loại tải mô phỏng, độ dài theo phân phối log-chuẩn: *chat* (trung vị 600 token vào, 200 ra, TTFT 0,4 s) và *tài liệu dài* (4 000 vào, 200 ra, TTFT 1 s). Cache đi qua NDR sau khi prefill xong. Mỗi GPU chạy tối đa 256 chuỗi chat hoặc 90 chuỗi dài, vì KV cache được giả định khoảng 56 GB (mục 14, bài 3 tính tối đa 67,3 GB khi chỉ dự trữ 2 GiB).

**Phụ phí của khúc sau.** Cả "một lượt" lẫn "khúc cộng thêm" đều tính thiếu cho khúc có cache phía trước, nên mỗi dạng được chạy thêm với phần bù. Mọi bước chứa khúc loại đó nhân với 1,35 rồi 1,52 ở dạng "một lượt" (bù mức thiếu 26 % và 34 %), và với 1,2 ở dạng "khúc cộng thêm" (bù 17 %). Quy tắc áp cho cả hai bên; máy prefill chạy mỗi bước trọn một prompt thì không có khúc sau nào.

Kết quả **mô phỏng**, trung vị của ba seed. Cột hai là tốc độ tối đa đạt SLO của bên tách, request/s cho cả bốn GPU, và nó như nhau ở mọi cách tính vì ở đó không có bước trộn. Các cột sau là **tỉ số tách / chung**: lớn hơn 1 là tách thắng. Lưới tốc độ có bước 7 tới 12,5 %, nên hãy coi 0,9 tới 1,1 là hòa.

| Giới hạn TPOT, tải | Tách | Một lượt | Một lượt, phụ phí 1,35 / 1,52 | Khúc cộng thêm, có hay không phụ phí |
|---|---|---|---|---|
| 10 ms, chat | 40 (1P + 3D) | 0,67 | 1,25 / 1,67 | 2,00 |
| 10 ms, dài | 7,5 (1P + 3D) | 0,68 | 1,50 / 1,88 | 2,31 |
| 15 ms, chat | 72 (2P + 2D) | 0,82 | 1,20 / 1,20 | 1,38 |
| 15 ms, dài | 16 (2P + 2D) | 0,89 | 1,23 / 1,60 | 1,60 |
| 25 ms, chat | 88 (2P + 2D) | 0,92 | 1,00 / 1,00 | 1,10 |
| 25 ms, dài | 18 (2P + 2D) | 0,82 | 1,12 / 1,12 | 1,12 |
| 50 ms, chat | 88 (2P + 2D) | 0,79 | 0,79 / 0,79 | 0,79 |
| 50 ms, dài | 18 (2P + 2D) | 0,75 | 0,82 / 0,82 | 0,82 |

"Hai lượt" cho đúng các số của "khúc cộng thêm": ngân sách tốt nhất khi đó là khúc lớn, và từ khoảng 258 token thì lượt prefill bị giới hạn bởi phép tính, nên lần đọc trọng số thừa không làm nó dài thêm.

Đọc bảng theo giới hạn TPOT, từ dưới lên:

- **50 ms: tách không thắng ở cột nào.** Mỗi chuỗi chịu được phần prefill chen vào, và cả bốn GPU đều làm được mọi việc.
- **25 ms: không bên nào thắng rõ.** Tỉ số nằm từ 0,82 tới 1,12, và đổi phía theo hằng số ở bảng dưới.
- **10 và 15 ms: kết quả tùy giá của bước trộn.** Nếu mỗi token của khúc trả đủ giá, tách thắng rõ. Nếu khúc được đi nhờ và không có phụ phí, engine chung thắng, vì nó dùng phần sức tính mà decode bỏ phí. Nếu đi nhờ mà khúc sau chịu phụ phí nhân, tách thắng.

Vì sao chỉnh ngân sách không cứu được engine chung ở cột cuối? TPOT là một **trung bình**. Chia nhỏ prompt chỉ rải thời gian prefill ra nhiều khoảng cách, không giảm tổng. Khi mỗi token prompt có giá cố định, cách duy nhất để bớt tổng đó là đưa prefill đi chỗ khác.

**Kết luận có bền không?** Ta lặp lại tám dòng trên với $\eta_F$ bằng 0,5 và 0,9, rồi $\eta_W$ bằng 0,6 và 0,9; cộng bộ gốc là 40 cấu hình. Hai cấu hình 10 ms ở $\eta_W$ = 0,6 không bên nào làm được, vì riêng đọc trọng số đã mất 8 ms. Ta cũng thử một dạng phụ phí khác cho "một lượt": nó **lớn dần** theo cache, tới nửa thời gian tính của khúc ở 2 048 token rồi giữ nguyên. Khoảng của tỉ số tách / chung:

| Cách tính bước trộn | 10 và 15 ms | 25 ms | 50 ms |
|---|---|---|---|
| Một lượt | 0,60–1,00 | 0,81–1,00 | 0,68–0,94 |
| Một lượt, phụ phí 1,35 | 1,00–1,69 | 0,83–1,23 | 0,68–1,00 |
| Một lượt, phụ phí 1,52 | 1,10–2,00 | 0,83–1,23 | 0,68–1,00 |
| Một lượt, phụ phí lớn dần | 0,73–1,25 | 0,83–1,20 | 0,68–1,00 |
| Khúc cộng thêm, có hay không phụ phí | 1,25–2,31 | 0,94–1,33 | 0,68–1,00 |

Hai đầu của bảng đứng vững với mọi hằng số đã thử: 50 ms thì tách không thắng, và "khúc cộng thêm" ở 10 và 15 ms thì tách thắng. Một bộ mô phỏng thứ hai, viết độc lập, cho cùng hai kết luận đó ở bộ hằng số gốc, và cho khoảng 0,68–1,28 ở ô 10 và 15 ms của dòng "phụ phí lớn dần".

**Chỗ còn mở** là "một lượt" ở 10 và 15 ms: phụ phí nhân cho tách thắng hoặc hòa, phụ phí lớn dần cho cả hai phía. Ta chỉ có số đo ở 2 048 token cache, trên một RTX 5060 Ti, nên không biết dạng nào đúng khi cache mới có vài trăm token.

"Chặt" và "lỏng" ở đây là so với bước decode ngắn nhất, $2 + 5{,}97 \approx 8$ ms: 15 ms là chưa tới hai lần, 50 ms là hơn sáu lần. Mô hình lớn hơn thì cả thang dời lên.

Vậy thứ quyết định không phải là $\eta$ mà là **giá của bước trộn**. Trước khi mua phần cứng cho một hệ thống tách, hãy đo đúng con số đó ở tải của bạn: thời gian bước decode khi không có khúc, có khúc đầu, và có khúc sau của một prompt dài.

:::question fair-baseline

**Mốc so sánh đổi kết quả thế nào.** Lấy dòng đầu, cột "một lượt": bên tách đạt 40 request/s, engine chung đã chỉnh đạt 60, còn engine chung không chia prompt chỉ đạt 24. So với 24, tách thắng 1,7 lần; so với 60, tách thua 1,5 lần.

DistServe (arXiv 2401.09670v3), với các mô hình OPT trên A100 và tải chat, báo tốc độ gấp 2,0–4,6 lần vLLM thời đó, không chia prompt, và gấp 1,6–7,4 lần DeepSpeed-MII, **có** chia. Giới hạn TPOT của họ là 100–200 ms. Mô hình, phần cứng và mốc đều khác ở đây, nên đừng so con số ấy với bảng trên, và đừng mang các ngưỡng mili giây của bảng sang hệ thống khác. DistServe cũng viết rằng khi mục tiêu là thông lượng chứ không phải độ trễ, chunked prefill có thể là lựa chọn tốt hơn.

## Khi nào không đáng, và khi nào vẫn đáng

**Không đáng** trong bốn trường hợp:

1. **Giới hạn TPOT lỏng hoặc không có**, như xử lý theo lô ban đêm. Tài liệu vLLM 0.35.0 nói thẳng: tách prefill **không** tăng thông lượng.
2. **Ít GPU.** Hai GPU chỉ có một cách chia, và một máy hỏng là mất cả một pha.
3. **Mạng dưới $W^*$** (bài 1): khi đủ tải, P sinh cache nhanh hơn cổng ra chở đi, và hàng đợi ở đó cứ dài thêm.
4. **Prompt ngắn hoặc phần lớn trúng prefix cache.** Khi prefill gần như không còn việc thì không còn gì để tách.

**Vẫn đáng** vì những lý do mà mô phỏng này không có:

- **Hai loại phần cứng.** Prefill cần FLOP/s, decode cần byte/s và chỗ cho cache. Splitwise nghiên cứu đúng việc ghép GPU mới cho prefill với GPU cũ hơn cho decode.
- **Song song hóa khác nhau** cho hai pha. Mooncake nêu đây là một lý do giữ máy prefill riêng dù chunked prefill đã có: prompt rất dài cần nhiều máy cùng tính (mục 23.1, bài 2).
- **Đuôi của ITL.** Trung bình che các khoảng lặng. Một sản phẩm giọng nói đặt giới hạn trên **mỗi** khoảng cách thì máy decode không bao giờ gặp prompt. Engine chung chỉ chặn được khoảng cách dài nhất bằng ngân sách nhỏ, và trả bằng prefill chậm (mục 19.1, bài 3).
- **Chỉnh riêng** TTFT và ITL: thêm máy P mà không đụng tới D.

Mooncake chọn một đường giữa: prompt nào vừa một khúc và không phá giới hạn của decode thì cho chạy ngay trên máy decode. Vậy "tách hay không" có thể là quyết định cho **từng request**.

:::question goodput-vs-throughput

## Hỏng giữa chừng

Engine chung chết thì mất các request trên nó. Hệ thống tách có thêm một trạng thái: P đã xong, D chưa đọc. Lúc đó các khối nằm trên P mà P không còn việc gì với chúng. Ai chịu trách nhiệm thả chúng ra?

**Hợp đồng thuê.** Nếu P chờ D báo mãi mãi thì một D chết làm rò bộ nhớ của P. Nếu P chờ một thời hạn cố định thì khó chọn: ngắn thì D đang bận mất cache, dài thì khối bị giam vô ích. vLLM 0.35.0 dùng **lease**: P giữ khối trong 30 giây, và D gửi nhịp tim khoảng 5 giây một lần để gia hạn chừng nào request còn chờ ở D. D chết thì nhịp dừng, và P thả khối sau khi lease hết.

Có một khe hở. Nhịp tim chỉ bắt đầu khi D **đã nhận** request. Nếu router giữ request trong hàng đợi của chính nó, không ai gia hạn, và lease có thể hết trước khi D biết tới request.

Đọc một khối đã hết hạn nguy hiểm hơn một lỗi thường. RDMA một phía không hỏi P: địa chỉ vẫn hợp lệ, phép đọc vẫn **thành công**, nhưng khối đã được cấp cho request khác. D sẽ decode trên cache của người lạ, và không có thông báo lỗi nào. Vì vậy D từ chối đọc khi lease sắp hết, thay vì thử vận may.

:::question lease-expiry

**Khi không có cache thì làm gì?** Có hai lựa chọn: báo lỗi, hoặc tính lại. Tính lại nghe tử tế hơn, nhưng nó biến máy D thành máy prefill. Khi một P hỏng và hàng trăm request cùng tính lại trên D, mọi người đang decode ở đó bị khựng: đúng thứ mà việc tách sinh ra để tránh. vLLM mặc định báo lỗi, và để chọn `recompute` qua `kv_load_failure_policy`. Nếu chọn nó, hãy giới hạn số lần tính lại chạy cùng lúc.

**Áp lực ngược** (backpressure). Khi D đầy, cache xong ở P không có chỗ đi và chiếm bộ nhớ của P, rồi P hết chỗ cho prompt mới. Hàng đợi vì thế dồn ngược về router, và đó là chỗ đúng để từ chối: trước khi tốn prefill. Mooncake đưa việc này vào bộ lập lịch, ước lượng tải của D trước khi nhận một request.

## Bài tập

Bài tập là chính bộ mô phỏng của bài, không đo gì và không cần GPU. `LinearCost` có sẵn, với ba cách tính bước trộn. Phần cần viết trong `disagg.py`:

- `plan_prefill` và `run_engine`: một GPU chạy từng bước, với ngân sách token và trần số chuỗi.
- `summarize`, `simulate_shared`: các chỉ số và bốn engine dùng chung.
- `transfer_ends`, `simulate_separate`: hàng đợi trên liên kết, và hai nhóm máy.
- `attainment`, `max_rate`: tỉ lệ đạt SLO và tốc độ tối đa đạt SLO.

Chạy `python disagg.py` để xem hai cách phục vụ cạnh nhau, rồi thử đổi `mixed`.

Test kiểm tra thời điểm của từng token trên các ca tính tay, chi phí mà mỗi bước bị tính, rằng ngân sách và trần không bao giờ bị vượt, rằng việc chuyển rơi vào khoảng cách đầu tiên, và rằng ở giới hạn TPOT chặt kết luận đổi theo cách tính bước trộn, còn ở giới hạn lỏng thì engine chung hơn trong cả ba cách.

:::exercise disagg-sim

## Tóm tắt

- Cùng số GPU, trong mô phỏng của bài: ở giới hạn TPOT lỏng (50 ms) tách prefill không thắng trong cách tính nào; ở giới hạn chặt (10 và 15 ms) nó thắng nếu mỗi token của khúc trả đủ giá, và còn tùy phụ phí của khúc sau nếu khúc được đi nhờ.
- Số đo ở mục 17.1 trên RTX 5060 Ti: khúc nhỏ không miễn phí, và khúc sau của một prompt dài còn đắt hơn. Hãy đo bước trộn trên máy của bạn trước khi quyết định.
- So với engine chung đã chỉnh ngân sách (mục 19.1, bài 3), không phải với engine nhét cả prompt vào một bước.
- Việc chuyển cache hiện ở khoảng cách đầu tiên hay ở TTFT tùy máy nào đưa token đầu; TPOT gần như không thấy nó.
- Khối đã xong ở P cần một lease; đọc khối hết hạn không báo lỗi mà trả về cache của request khác. Bài 1 cho mô hình của lần chuyển này.
