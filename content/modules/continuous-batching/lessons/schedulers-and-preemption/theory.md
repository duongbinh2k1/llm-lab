# Nhận request và thu hồi

Bài 1 cho batch liên tục sẵn 32 chỗ, và ai vào được chỗ thì chạy được tới cuối. Engine thật không đếm chỗ mà đếm bộ nhớ: mỗi chuỗi giữ một KV cache lớn thêm một token ở mỗi bước, và không ai biết nó sẽ lớn tới đâu. Nhận ít người thì GPU chạy không hết sức. Nhận nhiều thì tới một lúc nào đó, giữa chừng câu trả lời của ai đó, bộ nhớ hết. Bài này trả lời hai câu hỏi đi liền nhau: nhận ai khi chưa biết độ dài câu trả lời, và khi hết chỗ thì lấy lại chỗ của ai.

## Ba giới hạn của một bước

Một engine kiểm tra ba con số trước khi cho một request vào:

1. **Số chuỗi đang chạy**, một trần cứng (`max_num_seqs` trong vLLM). Nó giữ cho công việc theo từng chuỗi, như lấy mẫu, dò chuỗi dừng và gửi token, không phình ra.
2. **Số token đi qua trọng số** trong một bước ($x$ của bài 1). Một prompt dài đẩy $x$ lên hàng nghìn và kéo dài bước cho mọi người. Bài 3 bàn riêng giới hạn này; ở đây mỗi prompt được prefill trọn trong một bước.
3. **Số khối KV còn trống.** Cache được cấp theo khối $s$ token (mục 18.1, bài 1). Chuỗi có $n$ token trong cache giữ $\lceil n/s \rceil$ khối.

Với LLM, giới hạn thứ ba thường chạm trước. Llama 3 8B tốn 128 KiB cho mỗi token trong cache, nên 6,25 GiB chỉ chứa 51 200 token, tức 3 200 khối 16 token. Nếu mỗi request giữ trung bình 1 000 token, đó là khoảng 51 request, dù GPU còn thừa sức tính cho nhiều hơn.

Bộ lập lịch chỉ cần biết **còn bao nhiêu** khối trống. Khối nào của ai, khối nào dùng chung, là việc của bộ cấp phát ở mục 18.1. Tách như vậy có lý do thực tế: luật nhận và luật thu hồi có thể kiểm tra trọn vẹn bằng vài con số, không cần GPU, và đó là điều bài tập sẽ làm.

Token cuối cùng của câu trả lời được gửi đi nhưng không bao giờ đưa lại vào mô hình, nên không cần chỗ. Một request có prompt $P$ và sinh nhiều nhất $T_\text{max}$ token (tham số `max_tokens`) cần nhiều nhất

$$\left\lceil \frac{P + T_\text{max} - 1}{s} \right\rceil \text{ khối}$$

:::question blocks-needed

## Giữ chỗ trước hay nhận lạc quan

**Giữ chỗ trước.** Orca giữ đủ chỗ cho $T_\text{max}$ token ngay khi nhận request. Khi đã vào, nó chắc chắn chạy được tới cuối, và bộ lập lịch không bao giờ phải lấy lại chỗ của ai. Cái giá là phần chỗ giữ mà không dùng. Lấy một request có prompt 500 token, `max_tokens` 1 024, và câu trả lời thật dài 275 token. Nó giữ chỗ cho 1 523 token, nhưng lúc nhiều nhất chỉ dùng 774, và trung bình trong suốt thời gian decode chỉ khoảng 637. Hơn một nửa bộ nhớ của nó đứng yên. Người dùng hiếm khi biết câu trả lời dài bao nhiêu, nên họ để `max_tokens` lớn cho chắc, và phần đứng yên càng lớn.

**Nhận lạc quan** (cấp dần). Chỉ cấp khối cho những token đã có, và cấp thêm khi chuỗi lớn lên. Bộ nhớ gần như luôn chứa dữ liệu thật, nên nhiều chuỗi chạy cùng lúc hơn. Đổi lại, tổng nhu cầu có thể vượt bộ nhớ: năm mươi chuỗi đang chạy, mỗi chuỗi cần thêm một khối, mà không còn khối nào. vLLM chọn cách này (Kwon và cộng sự, 2023).

Khác biệt giữa hai cách là khác biệt giữa giữ chỗ theo **trường hợp xấu nhất** và theo **hiện tại**. Cách thứ hai cần một câu trả lời cho lúc hết chỗ.

:::question reserve-or-grow

## Thu hồi

Khi một chuỗi đang chạy cần khối mà không còn, bộ lập lịch **thu hồi** (preempt) một chuỗi khác: dừng nó lại, giải phóng **mọi** khối của nó, và đưa nó về hàng đợi. Lấy lại một phần cache thì vô ích, vì bước kế tiếp của chuỗi ấy cần đọc toàn bộ cache; giữ nửa cache là chiếm chỗ mà không chạy được.

Chọn nạn nhân nào? vLLM với luật FCFS chọn chuỗi **vào sau cùng**, và đặt nó ở **đầu** hàng đợi. Một bước diễn ra như sau:

```text
với từng chuỗi đang chạy, từ cũ nhất tới mới nhất:
    chừng nào chưa đủ khối cho nó:
        thu hồi chuỗi vào sau cùng, đặt vào đầu hàng đợi
        nếu chuỗi vừa bị thu hồi chính là nó: dừng vòng lặp
    cấp khối
nếu không ai bị thu hồi: nhận thêm từ đầu hàng đợi, chừng nào còn đủ khối
chạy một bước cho mọi chuỗi đang chạy
```

Ví dụ với khối 4 token và ba khối tất cả. A, B, C có prompt 4 token, mỗi chuỗi vào với một khối đầy. Bước sau, mỗi chuỗi cần chỗ cho token thứ năm, tức một khối nữa. A đi trước, không còn khối trống, nên C bị thu hồi và khối của C sang tay A. Tới lượt B: vẫn không còn khối, chuỗi vào sau cùng bây giờ là chính B, nên B tự bị thu hồi. A chạy một mình, B và C đứng đầu hàng đợi, đúng thứ tự cũ, và một khối còn trống.

Điều kiện "nếu không ai bị thu hồi" ở gần cuối tránh cho nạn nhân vừa ra đã vào lại. Với đúng luật này nó tự thỏa mãn: người đứng đầu hàng đợi là nạn nhân cuối cùng, và nó luôn cần nhiều khối hơn số đang trống. Nếu nó nhường chỗ cho chuỗi khác, một phần số khối nó trả đã sang tay chuỗi ấy. Nếu nó tự bị thu hồi như B, thì chính vì khối trống cộng khối của nó vẫn không đủ cho nó. vLLM vẫn viết điều kiện ra, vì khi có độ ưu tiên hay prefix cache thì lập luận này không còn đúng.

Hai chi tiết khác của luật cũng có lý do.

**Nạn nhân về đầu hàng đợi, nên thứ tự đến được giữ nguyên.** Nối danh sách đang chạy với hàng đợi, ta luôn có các request theo đúng thứ tự đến. Đặt nạn nhân về cuối hàng thì nó phải chờ sau cả những người đến sau nó nhiều phút.

**Request cũ nhất luôn tiến lên.** Đây là lý do hệ thống không kẹt. Giả sử mỗi request, khi chạy một mình, đều vừa bộ nhớ. Ở mỗi bước, request cũ nhất được cấp khối đầu tiên. Nếu thiếu, bộ lập lịch lần lượt thu hồi từ cuối lên. Trường hợp xấu nhất, mọi chuỗi khác đều bị thu hồi, toàn bộ bộ nhớ là của nó, và theo giả thiết thì đủ. Vậy bước nào nó cũng nhận một token. Sau hữu hạn bước nó xong, request cũ thứ hai trở thành cũ nhất, và lập luận lặp lại. Mọi request đều kết thúc.

Giả thiết "vừa bộ nhớ khi chạy một mình" phải được **kiểm tra khi request tới**. Một request cần nhiều khối hơn cả bộ nhớ, nếu lọt vào, sẽ thu hồi tất cả mọi người, rồi tự thu hồi chính mình, rồi lại vào, mãi mãi. Từ chối nó ngay với một lỗi rõ ràng là cách duy nhất đúng.

Chọn nạn nhân theo thứ tự khác vẫn chạy được, nhưng mất lời bảo đảm. Thu hồi chuỗi đang giữ nhiều khối nhất nghe có vẻ hiệu quả vì một lần lấy được nhiều chỗ; nhưng chuỗi dài nhất thường là chuỗi đã chạy lâu nhất, và nó có thể bị thu hồi lặp đi lặp lại ngay trước khi xong.

:::question progress-guarantee

:::question victim-trace

## Tính lại hay chép ra rồi chép về

Chuỗi bị thu hồi rồi sẽ được chạy tiếp, và khi đó nó cần lại cache. Có hai cách.

**Tính lại** (recompute): vứt cache. Khi quay lại, nối prompt với các token đã sinh thành một prompt mới rồi prefill một lần. Một câu trả lời đã sinh 300 token không cần 300 bước để dựng lại, chỉ cần một bước.

**Chép ra rồi chép về** (swap): đưa cache sang RAM của máy chủ qua PCIe, và chép về khi có chỗ. Không phép tính nào làm lại, nhưng đường truyền phải đi hai lượt.

Cả hai chi phí đều tỉ lệ với số token $n$ mà chuỗi đang giữ, nên $n$ triệt tiêu và ta so trên **một token**:

$$\text{tính lại: } \frac{2N}{\eta_F F} \qquad\qquad \text{swap: } \frac{2\kappa}{W_\text{link}}$$

$N$ là số tham số, $\eta_F F$ là tốc độ tính đạt được, $\kappa$ là số byte cache của một token, $W_\text{link}$ là băng thông một chiều của đường truyền. Số 2 ở vế trái là hai phép tính cho mỗi tham số; số 2 ở vế phải là hai lượt đi về. Mục 18.1, bài 3 đã dẫn ra băng thông hòa vốn cho **một lượt** nạp lại, $W^* = \kappa\, \eta_F F / (2N)$. Ở đây có hai lượt nên cần $W_\text{link} > 2W^*$ thì swap mới rẻ hơn.

Ước lượng trên H100 với $\eta_F = 0{,}7$ (giả định như ở bài 1) và PCIe 5.0 x16 ở 54 GB/s mỗi chiều (ngoại suy từ một máy PCIe 4.0, mục 13.1, bài 2):

| Mô hình | $\kappa$ mỗi token | Tính lại (µs/token) | Swap, hai lượt (µs/token) | $2W^*$ (GB/s) |
|---|---|---|---|---|
| Llama 2 7B, 32 head KV | 512 KiB | 20,2 | 19,4 | 52 |
| Llama 3 8B, 8 head KV | 128 KiB | 23,1 | 4,9 | 11 |
| Llama 3 70B, 8 head KV | 320 KiB | 202 | 12,1 | 3,2 |

Hàng 70B dùng $F$ và đường truyền của một GPU; chia mô hình trên $p$ GPU thì cả hai tử số cùng được chia cho $p$, tỉ lệ không đổi. Thử tay hàng giữa: $16 \cdot 10^9 / 692{,}7 \cdot 10^{12} = 23{,}1$ µs, và $2 \cdot 131\,072 / 54 \cdot 10^9 = 4{,}9$ µs. Với một chuỗi giữ 1 000 token: 23 ms so với 5 ms.

Hàng đầu gần như hòa, và đổi bên theo $\eta_F$: ở 0,9 thì tính lại rẻ hơn. GQA thu nhỏ $\kappa$ mà không thu nhỏ $N$, nên mô hình mới nghiêng về phía swap.

Vậy mà vLLM 0.35.0 chỉ tính lại: lúc thu hồi, bộ lập lịch đặt số token đã tính về 0 và không chép gì cả. (Nếu bật tầng RAM của mục 18.1, bài 3 thì khối đã lưu ra từ trước vẫn nạp lại được.) Lý do nêu trong tài liệu của vLLM là tính lại có chi phí phụ thấp hơn trong kiến trúc V1. Bài báo gốc cho thêm một dữ kiện: với OPT-13B, hai cách cho hiệu năng ngang nhau khi khối dài 16–64 token, còn khối nhỏ làm swap chậm hẳn vì nhiều lần chép nhỏ không dùng hết băng thông.

Phép so trên một token bỏ qua FLOP của attention, thứ làm tính lại đắt dần theo độ dài: ở 131 072 token, ngưỡng một lượt của Llama 3 8B tụt còn 1,8 GB/s (mục 18.1, bài 3), tức càng nghiêng về swap. Nó cũng bỏ qua ít nhất hai điều có lợi cho tính lại. Cả hai là **giả thuyết**, chưa được đo cho một chuỗi bị thu hồi:

- Token tính lại đi chung một bước với các chuỗi đang decode. Phần tuyến tính của bước đó còn sức tính bỏ không, nên những token đầu tiên có thể rẻ hơn con số trong bảng. Bài 3 cho thấy chúng rẻ hơn, nhưng không miễn phí.
- Khối bị giải phóng không bị xóa ngay. Nếu chưa ai ghi đè, chuỗi quay lại tìm thấy chính tiền tố của mình trong prefix cache (mục 18.1, bài 2) và chỉ phải tính phần đuôi.

Điều chắc chắn là swap còn cần bộ nhớ pinned, một đường chép không chặn engine, và một cách xử lý khi việc chép hỏng giữa chừng. Chỉ nên thêm chừng ấy phức tạp khi đã đo được phần lợi.

:::question recompute-or-swap

## Người dùng thấy gì

Token đã gửi đi thì không rút lại được, và không cần rút: chuỗi quay lại đúng chỗ nó dừng. Người đọc chỉ thấy dòng chữ đứng yên một lúc rồi chạy tiếp. Trong số đo, đó là **một** ITL rất dài: thời gian chờ trong hàng đợi cộng bước tính lại. TTFT không đổi, vì token đầu tiên đã đến từ trước. TPOT chỉ nhích lên, vì khoảng lặng bị chia cho hàng trăm token. Một bảng theo dõi chỉ có TTFT và TPOT trung bình có thể không thấy gì, trong khi người dùng phàn nàn rằng chữ bị khựng.

Tính lại có một hệ quả tinh vi hơn: cache dựng lại bằng một lần prefill không trùng từng bit với cache đã lớn lên qua từng bước decode, vì kích thước ma trận khác nên thứ tự cộng dồn khác (mục 2.6, bài 2). Bản thân token đã gửi không đổi, nhưng phần tiếp theo có thể khác phần mà chuỗi sẽ viết nếu không bị thu hồi.

:::question what-user-sees

## Chừa chỗ trước khi nhận

Thu hồi là công việc làm hai lần. Nó hay xảy ra ngay sau khi nhận quá tay: bộ lập lịch thấy còn đúng đủ khối cho prompt mới, cho vào, và ở bước sau không còn khối nào cho năm mươi chuỗi đang lớn. Chuỗi vừa vào cũng là chuỗi vào sau cùng, nên nó bị thu hồi trước tiên, và prefill vừa làm xong bị vứt đi.

Cách chữa là **watermark**: chỉ nhận người mới nếu sau đó vẫn còn ít nhất một số khối trống cho trước. Khi không có ai đang chạy thì bỏ qua điều kiện này, nếu không một prompt lớn có thể không bao giờ được vào dù máy đang rảnh.

Cần chừa bao nhiêu? $B$ chuỗi, mỗi chuỗi thêm một token mỗi bước, tiêu thụ $B/s$ khối mỗi bước. Mặt khác, cứ một chuỗi xong là trả lại cả $n/s$ khối một lúc. Phần chừa chỉ cần cầm cự qua quãng giữa hai lần có người xong. Với $B = 49$ và $s = 16$, mỗi bước tốn khoảng 3 khối; 64 khối cầm được khoảng 21 bước. Câu trả lời dài trung bình chừng 270 token thì trong 49 chuỗi, cứ năm, sáu bước lại có một chuỗi xong. Vậy vài chục khối, tức một vài phần trăm của 3 200, đã là nhiều.

Mô phỏng dưới kiểm tra ước lượng đó. Bộ nhớ 3 200 khối 16 token; 1 200 request đến với tốc độ 30 request/s, nhiều hơn sức máy; prompt trung vị 500 token, câu trả lời trung vị 200, `max_tokens` 1 024; tối đa 256 chuỗi. Hằng số thời gian như bài 1; ITL tính trên các khoảng cách; trung bình của năm seed, trong ngoặc là khoảng nhỏ nhất–lớn nhất.

| Luật nhận | Token ra/s | Số chuỗi chạy | Thu hồi trên 100 request | Token tính lại | ITL p99 (ms) | ITL dài nhất (s) |
|---|---|---|---|---|---|---|
| giữ chỗ trước | 2 652 (2 516–2 727) | 27,6 | 0 | 0 | 41 | 0,14 |
| lạc quan | 3 673 (3 439–3 817) | 48,9 | 29,7 | 17,6 % | 72 | 0,60 |
| lạc quan, chừa 1 % | 3 842 (3 592–3 997) | 48,7 | 5,0 | 3,5 % | 67 | 0,49 |
| lạc quan, chừa 2 % | 3 855 (3 597–4 011) | 48,4 | 0,9 | 0,6 % | 66 | 0,37 |
| lạc quan, chừa 5 % | 3 797 (3 541–3 951) | 47,1 | 0 | 0 | 65 | 0,17 |
| lạc quan, chừa 20 % | 3 446 (3 192–3 587) | 40,6 | 0 | 0 | 60 | 0,16 |
| lạc quan, swap | 3 836 (3 587–3 989) | 48,9 | 29,7 | 0 | 67 | 0,55 |

"Token tính lại" là phần của mọi token đi qua trọng số. Các khoảng chồng lên nhau vì mỗi seed là một tải khác; so trong cùng một seed thì chừa 2 % hơn không chừa ở cả năm seed, 4–6 %.

Đọc bảng theo ba bước:

1. **Lạc quan thắng giữ chỗ trước 39 %**, dù một phần sáu công việc của nó là làm lại. Nhiều chuỗi hơn cho mỗi lần đọc trọng số quan trọng hơn sự lãng phí ấy. ITL p99 của giữ chỗ trước thấp hơn chính vì nó chạy ít chuỗi hơn.
2. **Chừa 2 % xóa gần hết thu hồi** và cho thông lượng cao nhất. Từ 5 % trở lên không còn thu hồi nào, khoảng lặng dài nhất giảm hơn ba lần, còn thông lượng bắt đầu giảm vì chỗ chừa là chỗ không dùng.
3. **Swap được lợi ngang chừa 1 %**, dù mô phỏng cho nó chặn cả engine khi chép. Nhưng khoảng lặng dài nhất vẫn trên nửa giây: chuỗi bị thu hồi chủ yếu chờ **chỗ**, không chờ cache.

Ba kết luận giữ nguyên ở cả bốn góc của khoảng hằng số ($\eta_F$ 0,5 và 0,9; $\eta_W$ 0,6 và 0,9): giữ chỗ trước luôn thấp nhất, lạc quan không chừa luôn thua lạc quan chừa 2 % từ 3 tới 8 %, và mức 5 % luôn hết thu hồi. Thứ tự ấy cũng giữ ở ba tải khác nhiều hơn sức máy; dưới sức máy thì ba luật cấp dần hòa nhau.

Hai con số thì tùy tải. Phần thắng 39 % đến từ `max_tokens` thừa: đặt nó bằng đúng độ dài thật thì chỉ còn 6 %. Và khi câu trả lời dài hơn prompt nhiều lần (trung vị 1 000 so với 200 token), chừa 2 % vẫn để lại 131 lần thu hồi trên 100 request, chừa 10 % còn 19: mỗi chuỗi lớn lên nhiều lần so với lúc vào, và các lần xong thưa hơn.

## Đọc bộ lập lịch của vLLM 0.35.0

Hàm `schedule()` đi đúng khung ở trên: duyệt `running` trước, thu hồi `running[-1]` khi thiếu khối, và chỉ xét hàng đợi nếu bước này không thu hồi ai. Vài điểm nên biết khi vận hành:

- `watermark` mặc định là 0,0, tức tắt. Theo bảng trên, đây là thứ đầu tiên nên thử khi nhật ký báo thu hồi liên tục.
- `scheduler_reserve_full_isl` mặc định bật: trước khi nhận, engine kiểm tra **cả prompt** có vừa không, dù prompt được prefill theo từng phần (bài 3). Chỉ nhìn phần đầu sẽ nhận vào những prompt không bao giờ có chỗ cho phần cuối. Nó giữ chỗ cho đầu vào, không cho đầu ra.
- Vòng lặp nhận dừng ở request đầu tiên không vừa. Người đứng sau, dù nhỏ, cũng phải đợi; bài 4 xét cái giá của điều này.
- Giảm `max_num_seqs` hay `max_tokens` cũng bớt thu hồi, nhưng bằng cách chạy ít hơn. Thêm bộ nhớ cho cache mới chữa tận gốc.

:::question preemption-order

## Bài tập

Bạn viết bộ lập lịch theo khối trong `preemption.py`. Nó chỉ giữ một bộ đếm khối trống; thời gian đến từ `step_cost` như ở bài 1.

- `blocks_for`, `cheaper_recovery`: hai phép tính của bài.
- `BlockScheduler.submit`, `full_blocks`, `blocks_to_admit`, `admit_waiting`: từ chối request không bao giờ vừa, và nhận theo hai luật, có watermark.
- `BlockScheduler.preempt_last`, `grow_running`: thu hồi chuỗi vào sau cùng.
- `BlockScheduler.step`: một bước, với số token đi qua trọng số, đọc từ cache, tính lại và chép.

Test kiểm tra, trên nhiều tải ngẫu nhiên và bốn cấu hình (giữ chỗ trước, cấp dần với tính lại, với swap, với watermark), rằng số khối luôn được bảo toàn, request cũ nhất nhận token ở mọi bước, thứ tự đến được giữ, và mỗi request nhận đúng số token của nó. Ngoài ra có các trường hợp tính tay: chuỗi tự thu hồi chính mình, watermark chạm đúng biên, khối chỉ được cấp khi qua mốc, và công việc làm lại đúng bằng phần cache đã vứt.

:::exercise preemptive-scheduler

## Tóm tắt

- Bộ nhớ cho cache thường là giới hạn chạm trước. Giữ chỗ theo `max_tokens` thì an toàn, nhưng hơn một nửa chỗ đã giữ có thể nằm trống; cấp dần theo hiện tại chạy được nhiều chuỗi hơn và phải có luật thu hồi.
- Thu hồi chuỗi vào sau cùng, đưa về đầu hàng đợi: thứ tự đến được giữ và request cũ nhất luôn tiến lên, miễn là request không bao giờ vừa bị từ chối ngay khi tới.
- Tính lại hay swap được quyết định bởi $2N/(\eta_F F)$ so với $2\kappa/W_\text{link}$ trên mỗi token; độ dài chỉ vào cuộc khi chuỗi đủ dài để FLOP của attention đáng kể. Chi phí nạp lại một lượt ở mục 18.1, bài 3.
- Khi câu trả lời không dài hơn prompt nhiều, chừa vài phần trăm khối lúc nhận người mới xóa gần hết thu hồi; câu trả lời dài cần chừa nhiều hơn, và chừa quá thì ít chuỗi chạy hơn.
- Thu hồi hiện ra như một ITL rất dài, không hiện trong TTFT. Khoảng lặng do prompt dài của người khác là chuyện của bài 3.
