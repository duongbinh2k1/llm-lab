# Thống kê cho benchmark hiệu năng

"Bản mới nhanh hơn 8 %": câu này xuất hiện trong rất nhiều pull request, và phần lớn không trả lời được những câu hỏi sau: đo mấy lần, độ phân tán bao nhiêu, đo xen kẽ hay đo nối tiếp, máy có đang làm việc khác không? Thời gian chạy không phải một hằng số mà là một biến ngẫu nhiên, với phân phối lệch phải, có trôi theo thời gian, và có những cái bẫy riêng trên GPU. Bài này áp dụng hai bài trước vào việc đo hiệu năng: đo sao cho có số đáng tin, báo con số nào, đặt thanh sai số cho phân vị và tỉ số tốc độ, và quyết định khi nào một thay đổi thật sự làm chương trình chậm đi.

## Thời gian đo được là một phân phối

Cùng một đoạn code, cùng input, mỗi lần chạy cho một thời gian khác. Những nguồn nhiễu chính:

- **Tần số CPU**: turbo boost, tiết kiệm điện, và giảm xung khi nóng. Một benchmark chạy lâu có thể chậm dần vì máy nóng lên.
- **Bộ nhớ đệm và bộ nhớ**: lần chạy đầu đọc dữ liệu và code từ RAM (hay đĩa), các lần sau từ cache. Vị trí dữ liệu trong bộ nhớ, TLB, căn lề cũng thay đổi giữa các lần.
- **Hệ điều hành**: tiến trình khác, ngắt, bộ lập lịch chuyển luồng sang lõi khác. Trong máy ảo (WSL2 là một máy ảo) còn có thêm lớp ảo hóa.
- **Runtime**: bộ gom rác của Python, bộ cấp phát bộ nhớ, khởi tạo lười (lần đầu import một thư viện, tạo handle cuBLAS, biên dịch JIT của `torch.compile`, autotune của Triton).

Hầu hết các nguồn này chỉ **cộng thêm** thời gian, nên phân phối lệch phải: có một đáy cứng (thời gian khi mọi thứ thuận lợi) và một đuôi dài. Đo 3 000 lần `np.sort` trên 200 000 số thực trong container của lab (bỏ 100 lần đầu):

| Lần đầu | min | median | mean | p99 | max |
|---|---|---|---|---|---|
| 4,05 ms | 3,58 ms | 3,64 ms | 3,67 ms | 3,90 ms | 12,5 ms |

Lần đầu chậm hơn median 11 %. Đa số lần đo nằm trong vài phần trăm quanh median, nhưng lần chậm nhất gấp 3,4 lần, và độ xiên (skewness) là 18: một vài giá trị rất xa kéo trung bình lên. Trên một máy đang bận (trình duyệt, IDE, build), đuôi này dày hơn nhiều.

:::question noise-sources

## Đồng hồ, warmup và phép đo quá nhỏ

Dùng `time.perf_counter()` (hay `perf_counter_ns`): đơn điệu, độ phân giải cao, không bị chỉnh theo giờ hệ thống như `time.time()`. Trong container, độ phân giải báo là 1 ns, nhưng **gọi** đồng hồ hai lần liên tiếp đã tốn 83 ns. Một phép đo vài trăm nano giây vì thế mang theo một phần đáng kể là chi phí của chính phép đo. Với những thao tác dưới vài micro giây, đo **cả một vòng** $k$ lần gọi rồi chia cho $k$; `timeit` làm đúng việc này, tự chọn $k$ để mỗi lần đo đủ dài.

**Warmup**: chạy vài lần không tính giờ trước khi đo, để cache, khởi tạo lười, JIT và autotune xong xuôi. Lần đầu thường không đại diện cho chế độ hoạt động ổn định, nhưng đừng quên rằng **chính** chi phí lần đầu cũng có thể là thứ cần đo (thời gian khởi động một server, độ trễ của request đầu tiên sau khi deploy); khi đó đo nó riêng, có chủ đích.

## Đo trên GPU: bất đồng bộ

Lệnh CUDA từ PyTorch **bất đồng bộ**: `z = x @ y` chỉ đưa kernel vào hàng đợi của GPU rồi trả về ngay, trong khi kernel còn đang chạy (hay chưa bắt đầu). Bấm giờ quanh dòng đó bằng `perf_counter` đo thời gian **đưa lệnh vào hàng đợi**, vài micro giây, không phải thời gian tính. Hai cách đúng:

```python
torch.cuda.synchronize()                 # wait for earlier work
start = time.perf_counter()
z = x @ y
torch.cuda.synchronize()                 # wait for this kernel to finish
elapsed = time.perf_counter() - start

start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)
start_event.record(); z = x @ y; end_event.record()
end_event.synchronize()
elapsed_ms = start_event.elapsed_time(end_event)  # measured on the GPU's own clock
```

CUDA event đo trên chính dòng thời gian của GPU nên phần lớn không tính độ trễ phía CPU (trừ khi GPU phải ngồi chờ CPU đưa lệnh vào giữa hai event, như với chuỗi kernel nhỏ bị giới hạn bởi tốc độ launch); `synchronize` thì tính cả chi phí gọi từ Python, gần với thời gian người dùng thấy. Những cái bẫy khác: lần gọi đầu khởi tạo context, cuBLAS và chọn thuật toán; GPU tăng và giảm xung theo nhiệt và điện năng; một phép chép về CPU (`.item()`, `.cpu()`, in ra) tự đồng bộ hóa, nên có thể "vô tình đúng" ở chỗ này và sai ở chỗ khác. Module về hiệu năng GPU sau này dùng lại các quy tắc ở đây.

:::question gpu-timing

## Min, median, trung bình hay p99?

Không có con số "đúng" chung; mỗi con số trả lời một câu hỏi khác:

- **Min**: thời gian tốt nhất đạt được khi không có nhiễu. Hợp để so hai cài đặt của cùng một đoạn code nhỏ (microbenchmark), vì nhiễu chỉ cộng thêm. Nhưng nó giấu mọi thứ về độ phân tán, và một cài đặt có min tốt hơn có thể có đuôi tệ hơn.
- **Median**: lần chạy điển hình, bền với các giá trị ngoại lai. Lựa chọn mặc định tốt cho "bên nào nhanh hơn".
- **Trung bình**: là thứ quyết định **tổng** thời gian và thông lượng (1 000 lần gọi tốn 1 000 lần trung bình), nên đúng khi câu hỏi là chi phí. Nhưng nó nhạy với ngoại lai: một lần GC hay một lần máy bận đủ để kéo nó đi.
- **p95, p99**: đuôi, thứ người dùng thấy trong những lần tệ. Một dịch vụ cam kết độ trễ (SLO) cam kết theo phân vị cao.

Đuôi quan trọng hơn ta tưởng vì **khuếch đại do tỏa nhánh** (fan-out): một request phải chờ 100 lời gọi song song tới các shard thì chỉ nhanh khi **cả 100** đều nhanh. Xác suất cả 100 lời gọi đều dưới p99 của chúng là $0{,}99^{100} = 36{,}6\%$: với request lớn, độ trễ p99 của từng lời gọi trở thành độ trễ điển hình. Với một bộ phục vụ LLM, thời gian tới token đầu tiên (TTFT) và thời gian mỗi token tiếp theo là hai phân phối riêng, nên báo median và p99 của từng cái.

:::question statistic-choice

:::question fanout-tail

## Đo đan xen để triệt tiêu trôi

Cách đo hay gặp: chạy bản cũ 100 lần, rồi bản mới 100 lần. Nếu máy chậm dần (nóng lên, một tác vụ nền bắt đầu chạy), bản mới bị đo trong điều kiện tệ hơn, và trôi đó bị đọc thành khác biệt giữa hai bản. Mô phỏng hai bản **như nhau** trên một máy chậm đi 30 % đều đặn trong suốt phép đo: đo theo khối cho tỉ số median 1,14, tức "bản mới chậm hơn 14 %"; đo xen kẽ cho 1,002.

**Đo đan xen** (interleaving): mỗi vòng chạy mỗi phiên bản một lần, trong một thứ tự **ngẫu nhiên** mới cho mỗi vòng. Trôi chậm khi đó tác động như nhau lên mọi phiên bản. Thứ tự ngẫu nhiên (chứ không phải luôn A rồi B) tránh một sai lệch có hệ thống khác: bản chạy sau có thể hưởng cache do bản trước để lại, hay chịu cái nóng do bản trước tạo ra. Đó là việc của `measure` trong bài tập. Cùng tinh thần: so hai bản **trên cùng máy, trong cùng một lần chạy**, không so với một con số đo hôm qua trên một máy khác.

## Khoảng tin cậy cho phân vị

Bootstrap kém ở phân vị cao (bài 1: mẫu lấy lại không vượt được max). Có một cách chính xác hơn và không giả định gì về phân phối, dựa trên **thống kê thứ tự** (order statistics). Gọi $\xi_q$ là phân vị $q$ thật. Mỗi lần đo độc lập nằm dưới $\xi_q$ với xác suất $q$, nên số lần đo dưới nó là $K \sim \text{Bin}(n, q)$. Sắp các lần đo tăng dần $x_{(1)} \le \dots \le x_{(n)}$. Khoảng $[x_{(l)}, x_{(u)}]$ chứa $\xi_q$ khi $l \le K \le u - 1$, nên chọn

$$l = F^{-1}_{\text{Bin}(n,q)}\!\left(\tfrac{1 - \text{level}}{2}\right), \qquad u = F^{-1}_{\text{Bin}(n,q)}\!\left(\tfrac{1 + \text{level}}{2}\right) + 1$$

với $F^{-1}$ là hàm phân vị của nhị thức (`stats.binom.ppf`). Vì nhị thức rời rạc, độ phủ **ít nhất** bằng mức yêu cầu. Với $n = 1\,000$: khoảng 95 % cho median là từ giá trị thứ 469 tới thứ 532; cho p99 là từ thứ 983 tới thứ 997.

Hệ quả thực tế: cần $u \le n$, tức xác suất **mọi** lần đo đều dưới $\xi_{0{,}99}$ phải nhỏ hơn 2,5 %: $0{,}99^n \le 0{,}025$, nên $n \ge 368$. Dưới 368 lần đo, không thể đặt khoảng 95 % hai phía cho p99, và một "p99" tính từ 100 lần đo gần như chỉ là giá trị lớn thứ nhì. Với p99,9 cần ít nhất 3 688 lần đo. Báo phân vị cao từ ít mẫu là báo nhiễu.

Mọi khoảng ở đây đều giả định các lần đo độc lập và cùng phân phối. Trôi và tự tương quan (máy nóng dần, một tác vụ nền kéo dài qua nhiều lần đo liên tiếp) phá giả định đó và làm khoảng hẹp hơn thực tế: đo đan xen, warmup và lặp lại cả phép đo vào lúc khác là cách kiểm tra.

:::question quantile-ranks

## Tỉ số tốc độ và phát hiện chậm đi

Báo khác biệt hiệu năng bằng **tỉ số**, không bằng hiệu: "nhanh hơn 1,25 lần" có nghĩa ở mọi thang thời gian, còn "nhanh hơn 3 ms" thì không. Ước lượng tỉ số median $\text{median}(\text{cũ}) / \text{median}(\text{mới})$ kèm một khoảng bootstrap: lấy mẫu lại độc lập từng phía, tính tỉ số median cho mỗi cặp mẫu lấy lại, lấy phân vị. Cách này bỏ qua việc ghép cặp theo vòng mà đo đan xen tạo ra, và với rất ít lần đo (dưới khoảng 20) khoảng bootstrap của median phủ kém hơn mức hứa; đó là thêm lý do để đo đủ nhiều. Khi tổng hợp tỉ số qua nhiều benchmark, dùng **trung bình nhân** (geometric mean), không dùng trung bình cộng: trung bình cộng của 2× và 0,5× là 1,25×, trung bình nhân là 1×, đúng với việc hai thay đổi triệt tiêu nhau.

Một hệ thống CI phát hiện chậm đi (performance regression) phải cân hai loại lỗi như bài 2: báo động giả làm mọi người học cách bỏ qua cảnh báo, bỏ sót thì để chương trình chậm dần qua từng commit. Quy tắc hợp lý cần **cả hai** điều kiện:

- **Ý nghĩa thực tế**: một ngưỡng, ví dụ chậm hơn 5 %. Chậm 0,5 % có thật cũng không đáng chặn một pull request.
- **Ý nghĩa thống kê**: không chỉ ước lượng điểm vượt ngưỡng, mà **cận dưới** của khoảng tin cậy cho $\text{median}(\text{mới}) / \text{median}(\text{cũ})$ vượt $1 + \text{ngưỡng}$.

Với 8 lần đo nhiễu, median có thể cho thấy chậm 15 % chỉ do may rủi; khoảng tin cậy rộng sẽ chặn báo động đó. Với 400 lần đo, chậm 2 % có thể chắc chắn về mặt thống kê nhưng nằm dưới ngưỡng. Kết hợp với đo đan xen trên cùng máy, quy tắc này cho rất ít báo động giả. Cái giá: một lần chậm thật chỉ nhỉnh hơn ngưỡng (6 % với ngưỡng 5 %) chỉ được bắt chắc chắn khi có rất nhiều lần đo, vì cận dưới phải vượt ngưỡng. Nếu bỏ sót đắt hơn báo động giả, dùng quy tắc nhẹ hơn: ước lượng điểm vượt $1 + \text{ngưỡng}$ **và** cận dưới vượt 1.

:::question benchmark-steps

## Bài tập

Bài tập dựng một bộ công cụ benchmark nhỏ:

- `measure`: warmup không tính giờ, rồi các vòng đan xen với thứ tự ngẫu nhiên mới mỗi vòng. Test dùng một **đồng hồ giả** (chỉ tiến khi hàm giả chạy) nên kết quả tất định trên mọi máy; một test mô phỏng máy chậm dần và kiểm tra rằng đo đan xen cho tỉ số gần 1, còn đo theo khối thì không.
- `quantile_ci`: khoảng cho phân vị từ thống kê thứ tự như trên. Test kiểm tra đúng hạng 983 và 997 với $n = 1\,000$, ngưỡng 368 mẫu cho p99, và độ phủ đo bằng mô phỏng.
- `speedup_ci`: tỉ số median kèm khoảng bootstrap vector hóa, theo đúng quy trình lấy mẫu trong đề.
- `is_regression`: chỉ báo chậm đi khi cận dưới của khoảng vượt ngưỡng. Test có một trường hợp 8 lần đo mà ước lượng điểm trông như chậm đi, nhưng không đủ chắc để báo.

:::exercise bench-compare

## Tóm tắt

- Nhiễu hầu như chỉ cộng thêm thời gian, nên phân phối lệch phải. Chọn theo câu hỏi: min cho đoạn code nhỏ, median cho lần điển hình, trung bình cho tổng chi phí, p99 cho đuôi.
- Warmup trước khi đo; trên GPU phải đồng bộ hay dùng CUDA event, nếu không chỉ đo được thời gian đưa lệnh vào hàng đợi.
- Đo đan xen theo thứ tự ngẫu nhiên để trôi không bị đọc thành khác biệt giữa hai bản.
- Khoảng cho phân vị lấy từ thống kê thứ tự; với p99, dưới 368 lần đo thì không có khoảng 95 % hai phía.
- Báo chậm đi khi cận dưới của tỉ số median vượt ngưỡng đã chọn trước. Mục 17.1, bài 2 đo độ trễ của vòng sinh token.
