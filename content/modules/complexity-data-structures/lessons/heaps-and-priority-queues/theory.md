# Heap và hàng đợi ưu tiên

Nhiều bài toán chỉ cần biết **phần tử nhỏ nhất** (hay lớn nhất) trong một tập đang thay đổi, không cần cả tập được sắp xếp: bộ lập lịch chọn yêu cầu có độ ưu tiên cao nhất, Dijkstra chọn đỉnh gần nhất, beam search giữ $k$ giả thuyết tốt nhất, một server suy luận chọn request có hạn chót sớm nhất, top-k sampling chọn $k$ token có logit lớn nhất. Sắp xếp lại mỗi lần là $O(n \log n)$; duyệt tìm min là $O(n)$. **Heap nhị phân** làm cả chèn lẫn lấy min trong $O(\log n)$, xây từ $n$ phần tử trong $O(n)$, và chỉ cần một mảng. Bài này đi từ cấu trúc của heap, hai thao tác sift, chứng minh heapify tuyến tính, tới các mẫu dùng heap thường gặp: top-k, trộn $k$ dãy đã sắp, xóa lười, và các bẫy của `heapq` trong Python.

## Heap là một cây nằm trong mảng

Một **min-heap** là một cây nhị phân thỏa hai điều:

1. **Hình dạng**: cây đầy đủ, mọi tầng đều kín trừ tầng cuối, tầng cuối lấp từ trái sang. Nhờ vậy cây có chiều cao $\lfloor \log_2 n \rfloor$ và lưu được trong một mảng mà không cần con trỏ.
2. **Thứ tự heap**: mỗi nút không lớn hơn các con của nó. Hệ quả: gốc là phần tử nhỏ nhất. Hai anh em không có thứ tự gì với nhau, nên heap **không** phải một mảng đã sắp xếp.

Đánh số các nút theo tầng, từ trái sang, bắt đầu từ 0. Với nút ở chỉ số $i$:

$$\text{cha}(i) = \left\lfloor \frac{i - 1}{2} \right\rfloor, \qquad \text{con trái}(i) = 2i + 1, \qquad \text{con phải}(i) = 2i + 2.$$

Ví dụ mảng `[1, 3, 2, 7, 4, 5, 9]` là cây gốc 1, hai con 3 và 2; con của 3 là 7 và 4, con của 2 là 5 và 9. Phần tử cuối mảng luôn là lá phải nhất của tầng cuối, nên thêm hay bớt ở cuối mảng giữ nguyên tính chất hình dạng.

:::question heap-index

## Hai thao tác: sift up, sift down

**Chèn** (push): đặt phần tử mới vào cuối mảng (giữ hình dạng), rồi **sift up**: chừng nào nó nhỏ hơn cha, đổi chỗ với cha. Mỗi bước đi lên một tầng, nên tối đa $\log_2 n$ phép so sánh. Với dữ liệu ngẫu nhiên, nó thường dừng rất sớm: một nửa số nút là lá và phần tử mới thường lớn hơn cha của nó. Đo với `heapq.heappush` 100 000 số ngẫu nhiên: trung bình **2,3** phép so sánh mỗi lần chèn, gần như hằng số.

**Lấy min** (pop): gốc là kết quả. Đưa phần tử **cuối** lên thay gốc (giữ hình dạng), rồi **sift down**: so nó với con **nhỏ hơn** trong hai con; nếu con đó nhỏ hơn nó, đổi chỗ và lặp lại ở vị trí mới. Phải chọn con nhỏ hơn: đổi với con lớn hơn sẽ đặt con lớn đó lên trên con nhỏ, phá thứ tự heap. Mỗi tầng tốn 2 phép so sánh (hai con với nhau, rồi con nhỏ với phần tử đang chìm), tổng cộng tối đa $2 \log_2 n$.

Phần tử cuối mảng thường là một phần tử lớn, nên khi sift down nó gần như luôn chìm tới tận đáy. `heapq` khai thác điều đó (một ý của Floyd): đẩy con nhỏ hơn lên liên tục cho tới lá, **không** so với phần tử đang chìm (1 phép so sánh mỗi tầng), đặt phần tử vào chỗ trống ở lá rồi sift up một đoạn ngắn. Đo trên một heap đầy 100 000 phần tử: khoảng **18** phép so sánh mỗi lần thay đỉnh (`heapreplace`), so với khoảng $2 \log_2 10^5 \approx 33$ của cách thông thường.

| Thao tác | Thời gian |
|---|---|
| `top` (xem min) | $O(1)$ |
| `push` | $O(\log n)$, trung bình $O(1)$ với dữ liệu ngẫu nhiên |
| `pop` | $O(\log n)$ |
| xây heap từ $n$ phần tử | $O(n)$ |
| tìm hay xóa một phần tử bất kỳ | $O(n)$ để tìm, rồi $O(\log n)$ |

:::question sift-down

## Xây heap trong O(n)

Chèn $n$ phần tử lần lượt tốn $O(n \log n)$ trong trường hợp xấu nhất. Có cách tốt hơn, **heapify** từ dưới lên: coi mảng là một cây hình dạng đúng nhưng chưa có thứ tự, rồi gọi sift down cho từng nút **không phải lá**, từ nút cuối ($\lfloor n/2 \rfloor - 1$) ngược về gốc. Khi xử lý nút $i$, hai cây con của nó đã là heap, nên sift down biến cây con gốc $i$ thành heap.

Vì sao tuyến tính? Chi phí sift down từ một nút tỉ lệ với **chiều cao** của nút đó, không phải với chiều cao của cả cây. Khoảng $n/2$ nút là lá (chiều cao 0, không tốn gì), $n/4$ nút có chiều cao 1, $n/8$ nút chiều cao 2, …:

$$\sum_{h \ge 1} \frac{n}{2^{h+1}} \cdot h = \frac{n}{2} \sum_{h \ge 1} \frac{h}{2^h} = \frac{n}{2} \cdot 2 = n.$$

Mỗi tầng sift down tốn tối đa 2 phép so sánh, nên heapify dùng **không quá $2n$** phép so sánh. Đo với `heapq.heapify` trên 100 000 số ngẫu nhiên: 1,65 phép so sánh mỗi phần tử. Phần lớn công việc rơi vào số đông các nút thấp, nơi đường đi ngắn; đi theo hướng ngược lại (sift up khi chèn lần lượt) thì số đông các nút lại có đường đi dài nhất.

Hệ quả: **heapsort** (heapify rồi pop $n$ lần) là $O(n \log n)$, tại chỗ, không cần bộ nhớ thêm, nhưng thực tế chậm hơn quicksort hay Timsort vì sift down nhảy khắp mảng (chỉ số gấp đôi mỗi tầng), không thân thiện cache. Nó được dùng làm phương án dự phòng trong introsort (`std::sort`), khi quicksort đệ quy quá sâu.

:::question heapify-cost

## Các mẫu dùng heap

### Top-k: heap nhỏ ngược chiều

$k$ phần tử **lớn nhất** trong $n$ phần tử (ví dụ $k = 10$ trong một triệu điểm số): giữ một **min**-heap gồm $k$ phần tử lớn nhất đã thấy. Với mỗi phần tử mới, so nó với **đỉnh** (phần tử nhỏ nhất trong $k$ phần tử tốt nhất); nếu lớn hơn thì thay đỉnh bằng nó và sift down. Chi phí $O(n \log k)$ và bộ nhớ $O(k)$, nên chạy được trên một luồng dữ liệu không vừa bộ nhớ. Hơn nữa, khi dữ liệu ngẫu nhiên, phần tử thứ $i$ chỉ lọt vào top-k với xác suất $k/i$, nên số lần phải sift chỉ khoảng $k \ln(n/k)$: gần như mọi phần tử tốn đúng **một** phép so sánh với đỉnh. Đo bằng Python: `heapq.nlargest(10, xs)` trên một triệu số mất 9 ms, còn `sorted(xs, reverse=True)[:10]` mất 147 ms.

Điều dễ nhầm: muốn $k$ phần tử **lớn nhất** thì dùng **min**-heap (để biết nhanh phần tử yếu nhất cần loại), và ngược lại.

:::question topk-heap

Khi cần cả $k$ phần tử theo thứ tự trên GPU, `torch.topk` dùng các thuật toán khác (radix select, sắp xếp theo khối), nhưng ý tưởng "không sắp xếp cả mảng để lấy vài phần tử" là một. Top-k sampling khi sinh văn bản làm đúng việc này trên vector logit cỡ từ vựng (32 000 tới 256 000) ở mỗi bước sinh.

### Trộn k dãy đã sắp xếp

Có $k$ dãy đã sắp (ví dụ $k$ file đã sắp xếp trong một bài toán sắp xếp ngoài, hay các shard của một chỉ mục), cần trộn thành một dãy. Đặt phần tử đầu mỗi dãy vào một min-heap cùng với chỉ số dãy và vị trí; lặp lại: pop phần tử nhỏ nhất, ghi ra, đẩy phần tử kế tiếp của **cùng dãy đó** vào heap. Heap không bao giờ quá $k$ phần tử, tổng chi phí $O(N \log k)$ với $N$ là tổng độ dài. `heapq.merge` làm việc này một cách lười (generator).

### Thứ tự tie-break và đối tượng không so sánh được

`heapq` so sánh trực tiếp các phần tử, nên khi lưu cặp `(priority, item)` mà hai priority bằng nhau, Python so sang `item`: lỗi `TypeError` nếu `item` là dict hay một đối tượng không định nghĩa `<`, và thứ tự phụ thuộc vào nội dung item nếu không lỗi. Mẫu chuẩn là chèn một bộ đếm tăng dần làm thành phần thứ hai: `(priority, next(counter), item)`. Bộ đếm luôn khác nhau nên không bao giờ so tới `item`, và các phần tử cùng priority ra theo thứ tự vào (FIFO), điều mà một bộ lập lịch công bằng cần.

`heapq` chỉ có min-heap; với max-heap, đẩy vào `-priority`. (Python 3.14 thêm các hàm `heapq.heappush_max`, `heappop_max`.)

### Đổi độ ưu tiên và xóa lười

Heap nhị phân không hỗ trợ tìm một phần tử, nên "đổi độ ưu tiên của yêu cầu X" hay "hủy yêu cầu X" không có thao tác trực tiếp. Hai cách:

- **Xóa lười** (lazy deletion): đẩy một bản ghi mới với độ ưu tiên mới, và đánh dấu bản cũ là hết hiệu lực (trong một dict từ id tới bản ghi hiện hành). Khi pop ra một bản ghi hết hiệu lực, bỏ qua và pop tiếp. Đơn giản, đúng, chi phí khấu hao vẫn $O(\log n)$; đổi lại heap chứa rác, cần dọn (heapify lại) nếu tỉ lệ rác quá cao. Dijkstra trong thực tế thường làm đúng như vậy.
- **Heap có chỉ mục** (indexed heap): giữ thêm một mảng vị trí từ id tới chỉ số trong heap, cập nhật nó mỗi khi đổi chỗ, để sift up hay sift down tại chỗ một phần tử bất kỳ trong $O(\log n)$.

:::question tie-break

## Hàng đợi ưu tiên trong hệ thống LLM

- **Lập lịch request**: server suy luận chọn request nào chạy tiếp theo độ ưu tiên, hạn chót, hay thời gian chờ (chính sách FCFS, ưu tiên theo lớp, shortest-job-first ước lượng). Một heap với khóa `(priority, arrival_time, counter)` là cấu trúc tự nhiên. vLLM có chế độ lập lịch theo priority dùng đúng một heap như vậy.
- **Beam search**: ở mỗi bước, mỗi giả thuyết trong $B$ giả thuyết sinh ra $V$ ứng viên; chỉ giữ $B$ ứng viên có log-xác suất tổng cao nhất, tức top-k trên $B \cdot V$ phần tử.
- **Sampling**: top-k giữ $k$ token có logit lớn nhất; top-p (nucleus) sắp các xác suất giảm dần và giữ đủ token để tổng đạt ít nhất $p$, là một bài toán "lấy phần tử lớn nhất cho tới khi đủ" mà heap hay sắp xếp một phần đều làm được.
- **Đuổi khỏi cache**: một prefix cache hay KV cache cần chọn khối nào đuổi trước (ít dùng gần đây nhất, hay ưu tiên thấp nhất): một heap theo thời điểm dùng cuối, kèm xóa lười khi khối được dùng lại.

## Bài tập

Bạn sẽ viết một min-heap tổng quát bằng C++ (comparator tùy chọn, heapify $O(n)$), rồi dùng nó cho `top_k` và trộn $k$ dãy đã sắp. Test so kết quả với `std::sort`, và **đếm phép so sánh** qua một comparator đếm: heapify không quá $2n$, pop không quá $2 \log_2 n + 2$, và top-k trên dữ liệu ngẫu nhiên gần với $n$.

:::exercise binary-heap

## Tóm tắt

- Heap nhị phân là cây đầy đủ lưu trong mảng: cha $\lfloor (i-1)/2 \rfloor$, con $2i+1$ và $2i+2$; mỗi nút không lớn hơn con, gốc là min.
- Push đặt cuối rồi sift up; pop đưa phần tử cuối lên gốc rồi sift down, đổi với con **nhỏ hơn**. Cả hai $O(\log n)$.
- Heapify từ dưới lên là $O(n)$, không quá $2n$ phép so sánh, vì đa số nút gần lá.
- Top-k lớn nhất dùng min-heap cỡ $k$: $O(n \log k)$, bộ nhớ $O(k)$. Trộn $k$ dãy: heap cỡ $k$, $O(N \log k)$.
- Thêm bộ đếm để phá hòa và giữ FIFO; dùng xóa lười hoặc heap có chỉ mục để đổi độ ưu tiên.
- Heap có mặt khắp hệ thống LLM: lập lịch request, beam search, top-k sampling, chọn khối cache để đuổi.
