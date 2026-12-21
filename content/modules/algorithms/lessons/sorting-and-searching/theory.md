# Sắp xếp và tìm kiếm

Sắp xếp là việc máy tính làm nhiều nhất sau việc chép dữ liệu: gom batch theo độ dài, chọn top-k, xếp hạng kết quả tìm kiếm, gộp file, khử trùng lặp, tính trung vị và phân vị của độ trễ. Bạn gần như không bao giờ tự viết một hàm sắp xếp, nhưng phải biết nó tốn bao nhiêu, khi nào nó nhanh bất ngờ, khi nào nó **ổn định**, và khi nào **không cần** sắp xếp cả mảng. Tìm kiếm nhị phân thì ngược lại: ai cũng nghĩ mình viết được, nhưng phiên bản trong thư viện chuẩn Java đã sai suốt chín năm. Bài này đi từ giới hạn dưới của sắp xếp so sánh, qua merge sort, quicksort và Timsort, các cách sắp xếp không so sánh, quickselect, tới tìm kiếm nhị phân viết đúng theo bất biến và tìm kiếm nhị phân **trên đáp án**.

## Giới hạn dưới: vì sao không có sắp xếp nào nhanh hơn n log n

Một giải thuật sắp xếp **dựa trên so sánh** chỉ học được về dữ liệu qua các câu hỏi "$a < b$?". Coi toàn bộ quá trình như một cây quyết định: mỗi nút trong là một phép so sánh, mỗi lá là một hoán vị kết quả. Với $n$ phần tử khác nhau có $n!$ thứ tự đầu vào, mỗi thứ tự cần một lá khác nhau (hai đầu vào khác thứ tự không thể được sắp bằng cùng một chuỗi hoán đổi). Cây nhị phân có $n!$ lá thì cao ít nhất $\log_2 n!$, và theo Stirling:

$$\log_2 n! = n \log_2 n - n \log_2 e + O(\log n) \approx n \log_2 n - 1{,}44\,n.$$

Vậy mọi sắp xếp so sánh cần $\Omega(n \log n)$ phép so sánh trong trường hợp xấu nhất (và cả trung bình). Đo `sorted` của Python trên 100 000 số ngẫu nhiên: **1 529 019** phép so sánh, trong khi $\log_2 100000! \approx 1\,516\,704$. Timsort chỉ dư khoảng 1% so với giới hạn lý thuyết.

:::question sort-lower-bound

## Ba giải thuật nền

**Merge sort**: chia đôi, sắp hai nửa đệ quy, **trộn** hai nửa đã sắp bằng hai con trỏ. Mỗi tầng đệ quy trộn tổng cộng $n$ phần tử, có $\log_2 n$ tầng: $O(n \log n)$ trong **mọi** trường hợp, cần $O(n)$ bộ nhớ phụ, và **ổn định** nếu khi hai phần tử bằng nhau ta lấy phần tử của nửa trái trước. Phép trộn đọc ghi tuần tự, nên merge sort hợp với dữ liệu không vừa bộ nhớ: **sắp xếp ngoài** chia file lớn thành các đoạn vừa RAM, sắp từng đoạn, ghi ra đĩa, rồi trộn $k$ đoạn bằng heap (bài trước).

**Quicksort**: chọn một **chốt** (pivot), **phân hoạch** mảng thành phần nhỏ hơn và phần lớn hơn chốt (tại chỗ), rồi sắp đệ quy hai phần. Trung bình $O(n \log n)$ với hằng số nhỏ và rất thân thiện cache, nhưng nếu chốt luôn là phần tử nhỏ nhất (lấy phần tử đầu làm chốt và đầu vào đã sắp xếp), mỗi lần chỉ bớt được một phần tử: $O(n^2)$ và đệ quy sâu $n$ tầng. Một quicksort Python ngây thơ trên `list(range(2000))` báo `RecursionError`; trên 900 phần tử đã sắp, nó chậm hơn 19 lần so với 900 phần tử xáo trộn. Cách chữa: chọn chốt **ngẫu nhiên** (hay trung vị của ba), phân hoạch **ba ngả** (nhỏ hơn, bằng, lớn hơn) để mảng nhiều phần tử trùng không suy biến, và đệ quy vào phần nhỏ trước để ngăn xếp chỉ sâu $O(\log n)$. `std::sort` của C++ là **introsort**: quicksort, chuyển sang heapsort khi đệ quy quá sâu (bảo đảm $O(n \log n)$), và insertion sort cho các đoạn nhỏ dưới khoảng 16 phần tử.

**Insertion sort**: chèn từng phần tử vào đúng chỗ trong phần đầu đã sắp. $O(n^2)$, nhưng $O(n)$ trên mảng gần như đã sắp, và nhanh nhất với mảng rất nhỏ; vì vậy mọi sắp xếp thực tế đều dùng nó cho các đoạn nhỏ.

### Timsort: khai thác thứ tự có sẵn

`list.sort` và `sorted` của Python (cũng là sắp xếp đối tượng của Java, và của Android, V8; Rust từng dùng một biến thể tương tự, từ 1.81 chuyển sang driftsort cùng họ) dùng **Timsort** (Python 3.11 trở đi dùng chiến lược trộn **powersort**, cùng ý tưởng). Nó tìm các **run**, những đoạn đã tăng dần sẵn (hoặc giảm hẳn, thì đảo lại), kéo dài các run ngắn bằng insertion sort, rồi trộn các run theo một quy tắc giữ cho việc trộn cân bằng. Dữ liệu thật thường có thứ tự sẵn: log theo thời gian, dữ liệu đã sắp rồi thêm vài phần tử, hai danh sách đã sắp nối nhau. Đo với 100 000 phần tử:

| Đầu vào | Phép so sánh | Mỗi phần tử |
|---|---|---|
| ngẫu nhiên | 1 529 019 | 15,3 |
| đã sắp xếp | 99 999 | 1,0 |
| sắp xếp ngược | 99 999 | 1,0 |
| hai nửa đã sắp nối nhau | 200 000 | 2,0 |
| đã sắp rồi thêm 10 phần tử ngẫu nhiên ở cuối | 100 283 | 1,0 |

Sắp xếp lại một triệu số đã sắp mất 19 ms, so với 144 ms cho dữ liệu ngẫu nhiên. Vì vậy "thêm phần tử rồi `sort()` lại" rẻ hơn nhiều so với vẻ ngoài của nó.

:::question timsort-input

### Ổn định và khóa sắp xếp

Một sắp xếp **ổn định** giữ nguyên thứ tự tương đối của các phần tử có khóa bằng nhau. Timsort và merge sort ổn định; quicksort và heapsort thì không. Tính chất này cho phép sắp **nhiều khóa** bằng nhiều lượt: sắp theo khóa phụ trước, rồi theo khóa chính; vì lượt sau ổn định, trong mỗi nhóm khóa chính, thứ tự theo khóa phụ được giữ. Thường thì gọn hơn khi dùng một khóa tuple: `sorted(rows, key=lambda r: (r.priority, -r.score))`.

Tham số `key` được gọi **một lần** cho mỗi phần tử (decorate, sort, undecorate), không phải mỗi lần so sánh, nên một khóa đắt tiền vẫn chỉ tốn $n$ lần gọi. Còn `functools.cmp_to_key` với một hàm so sánh tự viết thì gọi hàm đó $O(n \log n)$ lần, chậm hơn nhiều.

:::question stable-sort

## Không so sánh: counting sort và radix sort

Giới hạn $n \log n$ chỉ áp dụng cho sắp xếp **so sánh**. Nếu khóa là số nguyên trong một miền nhỏ $[0, K)$, **counting sort** đếm số lần xuất hiện của mỗi giá trị, tính tổng tiền tố để biết vị trí bắt đầu của mỗi giá trị, rồi đặt từng phần tử vào chỗ: $O(n + K)$, ổn định. **Radix sort** áp dụng counting sort lần lượt cho từng chữ số (từ chữ số thấp nhất, mỗi lượt ổn định) của khóa: số nguyên 32 bit sắp bằng 4 lượt, mỗi lượt một byte, $O(4(n + 256))$. Đây là cách GPU sắp xếp: `torch.sort` và CUB dùng radix sort, nên sắp xếp hàng triệu khóa trên GPU tốn chưa tới một mili giây.

Gom batch theo độ dài là một counting sort tự nhiên: độ dài chuỗi là số nguyên nhỏ (dưới độ dài ngữ cảnh), nên chia các mẫu vào các "xô" theo độ dài là $O(n)$, không cần $O(n \log n)$.

## Không cần sắp xếp cả mảng: quickselect

Trung vị, phân vị p99 của độ trễ, phần tử thứ $k$: chỉ cần **một** vị trí của mảng đã sắp. **Quickselect** phân hoạch như quicksort, nhưng chỉ đệ quy vào **một** phía, phía chứa vị trí $k$. Với chốt ngẫu nhiên, mỗi lần phân hoạch thu nhỏ mảng trung bình một tỉ lệ cố định, nên tổng công việc là chuỗi hình học $n + \tfrac{3}{4}n + \left(\tfrac{3}{4}\right)^2 n + \dots = O(n)$ trung bình (cụ thể, nếu mỗi phần tử được so với chốt một lần mỗi vòng, số phép so sánh kỳ vọng không quá khoảng $3{,}4n$ với $k$ bất kỳ, và khoảng $2n$ với $k$ ở rìa). Xấu nhất vẫn $O(n^2)$ nếu chốt tồi liên tục, nhưng với chốt ngẫu nhiên, xác suất đó nhỏ không đáng kể; giải thuật **median of medians** bảo đảm $O(n)$ xấu nhất nhưng hằng số lớn nên hiếm khi dùng.

`np.partition(a, k)` (introselect) đặt phần tử thứ $k$ vào đúng chỗ, mọi phần tử nhỏ hơn ở trước và lớn hơn ở sau, không sắp gì thêm: trên một triệu số, 10 ms so với 51 ms của `np.sort`. `torch.topk`, `torch.kthvalue`, `np.percentile` dựa trên cùng ý tưởng. Nhưng $O(n)$ trung bình không có nghĩa là luôn thắng: trên dữ liệu **đã sắp sẵn**, Timsort chỉ cần $n$ phép so sánh, ít hơn quickselect (bài tập sẽ cho bạn đo). Khi chọn giữa các cách:

| Nhu cầu | Cách | Chi phí |
|---|---|---|
| phần tử thứ $k$, trung vị | quickselect, `np.partition` | $O(n)$ trung bình |
| $k$ phần tử lớn nhất, $k$ nhỏ, dữ liệu dạng luồng | heap cỡ $k$ | $O(n \log k)$, bộ nhớ $O(k)$ |
| $k$ phần tử lớn nhất theo thứ tự, có cả mảng | partition rồi sắp $k$ phần tử | $O(n + k \log k)$ |
| toàn bộ thứ tự | sắp xếp | $O(n \log n)$ |

:::question selection-choice

## Tìm kiếm nhị phân viết đúng

Ý tưởng thì đơn giản: trên một mảng đã sắp, so với phần tử giữa, bỏ một nửa. Viết đúng thì khó: Jon Bentley kể rằng phần lớn lập trình viên chuyên nghiệp ông thử đều viết sai, và hàm `binarySearch` của Java chứa lỗi tràn số `(low + high) / 2` suốt chín năm, tới khi có mảng hơn một tỉ phần tử (Python không tràn số nguyên, nhưng C++, Java và CUDA thì có; viết `low + (high - low) / 2`).

Cách không sai là viết theo **bất biến** trên một **khoảng nửa mở**. Bài toán chuẩn: `lower_bound(a, x)`, vị trí đầu tiên $i$ mà `a[i] >= x` (bằng `len(a)` nếu không có).

```python
def lower_bound(a: list[int], x: int) -> int:
    lo, hi = 0, len(a)            # invariant: a[:lo] < x  and  a[hi:] >= x
    while lo < hi:                # the answer is in [lo, hi]
        mid = (lo + hi) // 2      # lo <= mid < hi, so mid is a valid index
        if a[mid] < x:
            lo = mid + 1          # a[:mid + 1] < x: the invariant still holds
        else:
            hi = mid              # a[mid:] >= x
    return lo                     # lo == hi: everything before is < x, everything after is >= x
```

Ba điều cần kiểm cho mọi biến thể: (1) bất biến đúng lúc khởi tạo, (2) mỗi nhánh giữ bất biến, (3) khoảng **thực sự co lại** ở mỗi vòng. Lỗi kinh điển vi phạm (3): viết `lo = mid` khi `mid` có thể bằng `lo`, vòng lặp chạy mãi khi `hi = lo + 1`. Lỗi kinh điển khác: lẫn lộn khoảng đóng `[lo, hi]` với nửa mở, trả về `lo - 1` hay `hi` sai một đơn vị, hay quên trường hợp mảng rỗng.

Từ `lower_bound` suy ra mọi thứ: `upper_bound` (đổi `<` thành `<=`) là vị trí đầu tiên lớn hơn $x$; số lần $x$ xuất hiện là `upper_bound - lower_bound`; "có $x$ không" là `i < len(a) and a[i] == x`. Python có sẵn `bisect_left` và `bisect_right` (bài trước), từ 3.10 nhận cả tham số `key`.

:::question binary-search-loop

### Tìm kiếm nhị phân trên đáp án

Tìm kiếm nhị phân không cần một mảng: nó cần một **vị từ đơn điệu** $P(x)$, sai với mọi $x$ nhỏ và đúng với mọi $x$ đủ lớn (hay ngược lại). Cần tìm điểm chuyển, `first_true(lo, hi, P)`, với cùng bất biến như trên, tốn khoảng $\lceil \log_2 (hi - lo + 1) \rceil$ lần gọi $P$ (có $hi - lo + 1$ đáp án ứng viên). Rất nhiều bài toán kỹ thuật có dạng này:

- **Batch size lớn nhất vừa bộ nhớ GPU**: "batch $b$ chạy được" là đơn điệu theo $b$ (lớn hơn thì càng tốn bộ nhớ). Thay vì thử 1, 2, 3, …, thử nhị phân: từ 1 tới 4096 chỉ cần 12 lần chạy thử. Các công cụ tự tìm batch size (như trong PyTorch Lightning) nhân đôi đến khi hết bộ nhớ rồi tìm nhị phân trong khoảng cuối.
- **`git bisect`**: "commit này đã có lỗi" đơn điệu theo lịch sử (bài Git): 1000 commit chỉ cần khoảng 10 lần build và test.
- **Ngưỡng nhỏ nhất đạt yêu cầu**: thời gian chờ ngắn nhất để gom batch mà vẫn đạt thông lượng mục tiêu, số replica ít nhất để giữ p99 dưới một mức, nhiệt độ nhỏ nhất cho độ đa dạng mong muốn, miễn là đại lượng đó đơn điệu.
- **Lấy mẫu theo phân phối**: chọn token $i$ với xác suất $p_i$ bằng cách lấy $u$ ngẫu nhiên trong $[0, 1)$ rồi tìm vị trí đầu tiên mà tổng tích lũy **lớn hơn** $u$: `bisect_right(cumsum, u)`, $O(\log V)$. Tổng tích lũy bằng float có thể dừng ở 0,9999999999999999 thay vì 1, nên lấy $u$ trong $[0, \text{cumsum}[-1])$ (nhân $u$ với phần tử cuối), nếu không `bisect_right` có thể trả về $V$, ngoài mảng. Top-p sampling cũng tìm điểm cắt trên tổng tích lũy của các xác suất đã sắp giảm dần (có thể dùng `torch.searchsorted`; nhiều cài đặt thực tế dựng một mặt nạ từ tổng tích lũy thay vì tìm kiếm).

Điều kiện bắt buộc là tính đơn điệu. Nếu $P$ không đơn điệu (bộ nhớ dao động, phép đo nhiễu), tìm kiếm nhị phân vẫn trả về **một** điểm chuyển nào đó mà không báo lỗi. Với phép đo nhiễu, thêm biên an toàn hay đo lặp lại ở điểm cuối.

:::question search-on-answer

## Liên hệ: sắp xếp trong pipeline LLM

- **Gom batch theo độ dài**: sắp hay chia xô các mẫu theo độ dài trước khi gom batch giảm padding (bài quy hoạch động sẽ tìm cách chia tối ưu). Đổi lại, các batch không còn ngẫu nhiên; thường người ta xáo thứ tự **giữa** các batch.
- **Khử trùng lặp**: sắp rồi bỏ các phần tử liền nhau bằng nhau là $O(n \log n)$ và chạy được ngoài bộ nhớ; dùng `set` là $O(n)$ nhưng phải vừa RAM.
- **Đánh giá**: tính AUC, các phân vị độ trễ, xếp hạng trong tìm kiếm ngữ nghĩa (sắp theo độ tương đồng, mà thật ra chỉ cần top-k).

## Bài tập

Hai bài: sửa ba hàm tìm kiếm nhị phân có lỗi biên (test đếm số lần gọi vị từ và có giới hạn thời gian để bắt vòng lặp vô hạn), và viết quickselect với chốt ngẫu nhiên và phân hoạch ba ngả, đếm phép so sánh trên đầu vào ngẫu nhiên, đã sắp, và toàn phần tử bằng nhau.

:::exercise debug-binary-search

:::exercise quickselect

## Tóm tắt

- Sắp xếp so sánh cần ít nhất $\log_2 n! \approx n \log_2 n - 1{,}44n$ phép so sánh; Timsort chỉ dư khoảng 1% trên dữ liệu ngẫu nhiên và $O(n)$ trên dữ liệu đã có thứ tự.
- Merge sort: $O(n \log n)$ mọi trường hợp, ổn định, hợp sắp xếp ngoài. Quicksort: nhanh trung bình, cần chốt ngẫu nhiên và phân hoạch ba ngả để tránh $O(n^2)$; introsort kết hợp cả ba.
- Sắp xếp ổn định cho phép sắp nhiều khóa theo nhiều lượt; `key` được gọi $n$ lần.
- Khóa nguyên miền nhỏ: counting sort, radix sort, $O(n)$; GPU sắp bằng radix sort.
- Phần tử thứ $k$: quickselect hay `np.partition`, $O(n)$ trung bình; top-k dạng luồng: heap.
- Tìm kiếm nhị phân viết theo bất biến trên khoảng nửa mở, kiểm khoảng co lại mỗi vòng; nó áp dụng cho mọi vị từ đơn điệu: batch size, `git bisect`, ngưỡng, lấy mẫu theo tổng tích lũy.
