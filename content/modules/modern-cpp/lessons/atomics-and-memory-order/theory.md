# Atomics và memory order

Bài trước đồng bộ các luồng bằng mutex: đúng, dễ hiểu, và đủ cho hầu hết code. Nhưng ở những chỗ nóng nhất, như bộ đếm tham chiếu của mỗi tensor, đường chuyền token từ luồng giải mã sang luồng stream, hay thống kê được cập nhật hàng triệu lần mỗi giây, cái giá của một mutex có tranh chấp là đáng kể. Bài này dạy **`std::atomic`**: các phép toán không thể bị chia cắt, chi phí của chúng và của **false sharing**, **memory order** (vì sao CPU và trình biên dịch sắp xếp lại các lệnh, và `acquire`/`release` dựng lại thứ tự cần thiết), vòng lặp **compare-exchange**, và cách dựng một hàng đợi **lock-free** một producer một consumer. Bài tập là đúng hàng đợi đó, cùng một `fetch_max` nguyên tử, chạy dưới ThreadSanitizer.

## Phép toán nguyên tử

Một biến `std::atomic<T>` bảo đảm mỗi phép toán trên nó là **nguyên tử**: không luồng nào thấy được trạng thái "làm dở", và truy cập đồng thời không phải là data race.

```cpp
std::atomic<long> tokens_generated{0};
tokens_generated.fetch_add(1);              // read-modify-write: never loses an update
long now = tokens_generated.load();
tokens_generated.store(0);
long old = tokens_generated.exchange(5);    // store and return the previous value
```

Ví dụ 4 luồng cùng tăng một biến ở bài trước mất gần 3 triệu lần tăng; với `fetch_add` thì không mất lần nào. Các phép **read-modify-write** (RMW: `fetch_add`, `fetch_sub`, `fetch_and`, `exchange`, `compare_exchange`) đọc và ghi như một bước duy nhất. Lưu ý `counter = counter + 1` trên một `std::atomic` vẫn là **hai** phép toán (một `load`, một `store`), nên vẫn mất cập nhật; phải dùng `fetch_add` hay `++counter`.

Atomic dành cho các kiểu nhỏ, sao chép được bằng byte (trivially copyable). Với số nguyên và con trỏ, phần cứng có lệnh riêng nên chúng **lock-free**; `std::atomic<T>::is_always_lock_free` cho biết điều đó lúc biên dịch. Một struct 16 byte trong container Lab (GCC, ARM64) **không bảo đảm** lock-free: GCC gọi sang thư viện `libatomic` (phải link thêm `-latomic`), và tùy CPU, thư viện đó có thể dùng một khóa ẩn. Atomic không làm cho một thao tác **nhiều bước** trở nên nguyên tử: hai `fetch_add` trên hai biến khác nhau vẫn có thể bị luồng khác nhìn thấy ở giữa. Bất biến gồm nhiều biến vẫn cần mutex.

**Chi phí đo được** (container Lab, ARM64):

Các dòng nhiều luồng ghi thời gian **của một luồng** cho một lần tăng (thời gian chạy chia cho số lần tăng của mỗi luồng), để so được với dòng một luồng.

| Thao tác | Thời gian mỗi lần tăng |
|---|---|
| tăng một `long` thường | 0,37 ns |
| `fetch_add` relaxed, một luồng | 2,2 ns |
| `fetch_add` seq_cst (mặc định), một luồng | 6,9 ns |
| `store` release hay seq_cst | 0,3 ns |
| `fetch_add` relaxed, 2 luồng trên **cùng** một biến | 10 ns |
| `fetch_add` relaxed, 4 luồng trên cùng một biến | 67 ns |
| 2 luồng, mỗi luồng một biến riêng, **cùng cache line** | 12,2 ns |
| 2 luồng, mỗi luồng một biến riêng, khác cache line | 2,2 ns |

Phép atomic relaxed không tranh chấp rẻ hơn mutex nhiều (khóa và mở một mutex là 9 ns; một `fetch_add` seq_cst đã gần bằng), nhưng khi nhiều lõi cùng ghi một biến, cache line chứa nó bị chuyền qua lại giữa các lõi (giao thức cache coherence, ví dụ MESI): chi phí tăng theo số lõi tranh chấp. Thiết kế tốt nhất vẫn là **không chia sẻ**: mỗi luồng đếm vào biến riêng và gộp lại khi cần đọc.

## False sharing

Hai dòng cuối của bảng là điều đáng ngạc nhiên nhất: hai luồng ghi hai biến **khác nhau** vẫn chậm 5,5 lần, chỉ vì hai biến nằm chung một cache line 64 byte. Cache coherence làm việc theo **cache line**, không theo biến: mỗi lần lõi A ghi `a`, bản sao của cả line trong cache của lõi B bị vô hiệu, và B phải lấy lại trước khi ghi `b`. Đây là **false sharing**. Cách sửa là đặt mỗi biến được các luồng khác nhau ghi lên cache line riêng:

```cpp
struct PerThreadCounters {
    alignas(64) std::atomic<long> produced{0};   // written by the producer
    alignas(64) std::atomic<long> consumed{0};   // written by the consumer
};
```

C++17 có `std::hardware_destructive_interference_size` cho hằng số này, nhưng GCC cảnh báo khi dùng nó trong header vì giá trị phụ thuộc cờ biên dịch, nên nhiều dự án (và bài tập) tự định nghĩa 64 (GCC trên ARM64 thậm chí cho nó giá trị 256). (Apple M1 và một số CPU ARM dùng cache line 128 byte; x86 dùng 64.) False sharing xuất hiện khắp nơi trong code đa luồng: mảng `partial[w]` của bài trước, nếu mỗi luồng cập nhật phần tử của mình liên tục thay vì ghi một lần, chính là trường hợp này. Trên GPU, cơ chế khác nhưng bài học giống: nhiều luồng `atomicAdd` vào cùng một địa chỉ bị tuần tự hóa, và cách sửa cũng là cộng riêng rồi gộp (mục về CUDA).

:::question false-sharing

## Vì sao cần memory order

Xét mẫu **chuyền tin** (message passing): luồng A chuẩn bị dữ liệu rồi bật cờ, luồng B chờ cờ rồi đọc dữ liệu.

```cpp
std::string payload;                 // plain data
std::atomic<bool> ready{false};

// thread A                          // thread B
payload = "next token";              while (!ready.load(std::memory_order_relaxed)) {}
ready.store(true, std::memory_order_relaxed);
                                     use(payload);   // may see an empty or half-written string
```

Với `relaxed`, chương trình này sai, dù `ready` là atomic. Cả **trình biên dịch** lẫn **CPU** được phép sắp xếp lại các truy cập bộ nhớ độc lập, miễn kết quả nhìn từ chính luồng đó không đổi. Trình biên dịch có thể đưa phép ghi `ready` lên trước phép ghi `payload`. CPU có **store buffer**: các phép ghi chờ ở đó rồi mới tới cache. Trên x86, store buffer giữ đúng thứ tự ghi, và các phép đọc cũng giữ thứ tự với nhau; kiểu sắp xếp lại duy nhất là một phép đọc vượt lên trước một phép ghi **trước nó** (store→load). ARM và POWER cho phép sắp xếp lại mọi cặp: ghi-ghi, đọc-đọc, đọc-ghi. Vì vậy trên x86 chỉ trình biên dịch làm hỏng được ví dụ này, và nhiều lỗi kiểu này "chạy đúng" trên laptop x86 rồi hỏng trên server ARM (Graviton, Grace). Luồng B có thể thấy `ready == true` trước khi thấy `payload` mới.

**Memory order** là cách nói cho trình biên dịch và CPU biết những thứ tự nào phải được giữ:

| Order | Ý nghĩa | Dùng cho |
|---|---|---|
| `relaxed` | chỉ bảo đảm tính nguyên tử, không ràng buộc thứ tự với các truy cập khác | bộ đếm thống kê, `fetch_max` của một giá trị đứng riêng |
| `release` (store) | mọi đọc/ghi **trước** nó trong luồng này không được dời xuống sau nó | công bố dữ liệu: ghi dữ liệu rồi store release một cờ/chỉ số |
| `acquire` (load) | mọi đọc/ghi **sau** nó không được dời lên trước nó | nhận dữ liệu: load acquire cờ/chỉ số rồi đọc dữ liệu |
| `acq_rel` (RMW) | cả hai | một RMW vừa nhận vừa công bố (giảm refcount về 0) |
| `seq_cst` (mặc định) | acquire/release, cộng một thứ tự toàn cục duy nhất cho mọi phép seq_cst | khi suy luận cần "mọi luồng thấy cùng một thứ tự" |

Cặp then chốt là **release/acquire**: nếu luồng B `load(acquire)` và đọc được giá trị mà luồng A đã `store(release)`, thì mọi thứ A ghi trước lần store đó đều **xảy ra trước** (happens-before) mọi thứ B làm sau lần load. Sửa ví dụ trên: `ready.store(true, std::memory_order_release)` và `ready.load(std::memory_order_acquire)`. Đó là toàn bộ cơ chế của hàng đợi SPSC trong bài tập, và cũng là thứ `mutex.unlock()` (release) và `mutex.lock()` (acquire) làm bên trong. Trên ARM64, store release và load acquire là các lệnh riêng (`stlr`, `ldar`) gần như không tốn thêm gì; trên x86, mọi load đã là acquire và mọi store đã là release.

Release/acquire không phải lúc nào cũng đủ. Ví dụ kinh điển (mẫu của thuật toán Dekker), với `x`, `y` atomic, ban đầu bằng 0:

```cpp
// thread A                          // thread B
x.store(1, order);                   y.store(1, order);
int r1 = y.load(order);              int r2 = x.load(order);
```

Mỗi luồng ghi biến của mình rồi đọc biến của luồng kia. Trực giác nói ít nhất một luồng phải thấy giá trị 1. Nhưng với `release`/`acquire` (và cả trên phần cứng x86, đúng kiểu sắp xếp lại store→load nói trên), kết quả `r1 == 0 && r2 == 0` được phép: mỗi phép đọc vượt lên trước phép ghi của chính luồng đó. Chỉ `seq_cst` cấm kết quả này, vì nó buộc mọi phép seq_cst nằm trong **một** thứ tự toàn cục mà mọi luồng cùng thấy. Mẫu "tôi báo tôi muốn vào, rồi xem anh có muốn vào không" xuất hiện trong khóa tự viết và trong việc kiểm tra "có ai đang ngủ không" trước khi đánh thức.

`seq_cst` là mặc định vì nó dễ suy luận nhất. Trong bảng đo, một `fetch_add` seq_cst tốn gấp ba relaxed trên ARM64. Quy tắc thực tế: mặc định dùng `seq_cst`; chỉ hạ xuống acquire/release hay relaxed ở những chỗ nóng đã đo, với một lời chú thích nói **cái gì** được công bố, **cho ai**. Tuyệt đối không "thử relaxed xem có chạy không": lỗi memory order hiếm, phụ thuộc kiến trúc, và test thường không bắt được. ThreadSanitizer hiểu memory order và báo race khi một lần đọc dữ liệu không có cạnh happens-before tới lần ghi nó, như test của bài tập.

:::question message-passing

:::question order-choice

## Compare-exchange

Phép RMW tổng quát nhất là **compare-exchange** (CAS): "nếu giá trị hiện tại bằng `expected` thì ghi `desired` và trả về `true`; nếu không, nạp giá trị hiện tại vào `expected` và trả về `false`", tất cả nguyên tử. Mọi phép cập nhật không có sẵn lệnh riêng được viết bằng một vòng CAS:

```cpp
long fetch_max(std::atomic<long>& target, long value) {
    long current = target.load(std::memory_order_relaxed);
    while (current < value && !target.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
        // another thread changed target: current now holds its value, check again
    }
    return current;
}
```

Vòng lặp chỉ thử ghi khi giá trị mới lớn hơn; nếu luồng khác đã ghi một giá trị lớn hơn trong lúc đó, CAS thất bại, `current` được nạp lại, và điều kiện `current < value` dừng vòng lặp. Cách viết ngây thơ `if (target.load() < value) target.store(value);` để một luồng ghi đè một giá trị lớn hơn vừa được luồng khác ghi: test của bài tập đếm được hàng nghìn lần cực đại bị **giảm**. (C++26 thêm sẵn `fetch_max`; GCC 13 chưa có.)

`compare_exchange_weak` được phép thất bại giả (trả về `false` dù giá trị bằng `expected`) trên các kiến trúc dùng cặp lệnh load-linked/store-conditional (ARM trước v8.1, POWER, RISC-V). Bên trong một vòng lặp thì không sao và nó nhanh hơn; ngoài vòng lặp, dùng `compare_exchange_strong`.

**Vấn đề ABA.** CAS chỉ so sánh **giá trị**: nếu một con trỏ đổi từ A sang B rồi lại về A (nút A bị giải phóng rồi một nút mới tình cờ được cấp đúng địa chỉ đó), CAS vẫn thành công dù cấu trúc đã thay đổi. Đó là lý do các stack và hàng đợi lock-free **nhiều** producer/consumer khó viết đúng (cần con trỏ gắn bộ đếm, hazard pointer hay epoch). Hàng đợi một producer một consumer tránh hẳn vấn đề này, vì mỗi chỉ số chỉ có một luồng ghi.

:::question cas-loop

## Hàng đợi lock-free một producer, một consumer

Khi đúng **một** luồng đưa vào và đúng **một** luồng lấy ra (luồng giải mã đưa token sang luồng stream, luồng đọc dữ liệu đưa batch sang luồng huấn luyện), một ring buffer với hai chỉ số atomic là đủ, không cần khóa:

- `tail_`: chỉ producer ghi; số phần tử đã từng được đưa vào.
- `head_`: chỉ consumer ghi; số phần tử đã từng được lấy ra.
- Ô của một chỉ số là `index & (Capacity - 1)` (vì vậy `Capacity` là lũy thừa của 2). Số phần tử là `tail - head`; vòng đầy khi bằng `Capacity`. Hai bộ đếm chỉ tăng, nên phân biệt được "đầy" với "rỗng" mà không phải bỏ phí một ô như cách lưu vị trí ô (cùng bài toán với iterator của bài 1). Trên số không dấu, phép trừ vẫn đúng cả khi bộ đếm quay vòng sau $2^{64}$ lần.

Producer ghi phần tử vào ô rồi `tail_.store(tail + 1, release)`: công bố ô. Consumer `tail_.load(acquire)`: khi thấy chỉ số mới, nó chắc chắn thấy cả nội dung ô. Chiều ngược lại đối xứng: consumer move phần tử ra **rồi** `head_.store(head + 1, release)`, trả ô cho producer; producer `head_.load(acquire)` trước khi ghi đè. Trả ô trước khi đọc xong là cho producer ghi đè lên một phần tử đang được đọc.

Đo trong container Lab, chuyền 5 triệu số nguyên giữa hai luồng:

| Hàng đợi | Thời gian mỗi phần tử |
|---|---|
| ring SPSC, `head_` và `tail_` trên hai cache line riêng | 36 ns |
| ring SPSC, `head_` và `tail_` chung một cache line | 44 ns |
| `std::deque` + `std::mutex` | 206 ns |

Lock-free nhanh hơn mutex gần 6 lần ở đây vì không luồng nào phải ngủ và được đánh thức. Phần lớn 36 ns còn lại là chi phí chuyền cache line của chính các chỉ số và các ô giữa hai lõi; các thư viện như `folly::ProducerConsumerQueue` hay `rigtorp::SPSCQueue` giảm thêm bằng cách mỗi phía giữ một bản sao cục bộ của chỉ số bên kia và chỉ đọc lại khi tưởng là đầy hay rỗng.

**Khi nào không nên dùng lock-free.** Một hàng đợi lock-free không biết **chờ**: `try_pop` trên một hàng đợi rỗng trả về ngay, và vòng lặp gọi lại nó đốt trọn một lõi (chương trình chạy của bài tập làm đúng như vậy). Khi việc đến không đều, cần kết hợp với một cơ chế ngủ (condition variable, hay `std::atomic::wait`/`notify_one` của C++20) như hàng đợi có chặn ở bài trước. Lock-free cũng không tự động nhanh hơn: một mutex không tranh chấp chỉ tốn 9 ns. Viết lock-free khi đo thấy tranh chấp khóa là nút thắt, và chỉ dùng những cấu trúc đã được kiểm chứng.

**Atomic trên GPU.** Các kernel CUDA dùng `atomicAdd` để cộng dồn từ nhiều luồng (ví dụ gradient của embedding khi nhiều token cùng trỏ vào một hàng). Vì thứ tự cộng phụ thuộc lịch chạy và phép cộng số thực không kết hợp (mục 2.6), kết quả khác nhau ở các chữ số cuối giữa các lần chạy: đó là một nguồn chính của tính **không tất định** trong huấn luyện, và lý do `torch.use_deterministic_algorithms(True)` phải chọn các kernel không dùng atomic.

:::question spsc-counters

:::question lock-free-claims

## Bài tập

Bạn sẽ viết `try_push`, `try_pop` của `SpscRing<T, Capacity>` và `fetch_max`. Test kiểm tra dung lượng dùng hết `Capacity` ô và quay vòng đúng qua 100 000 thao tác, một lần push thất bại không làm mất giá trị, 200 000 số đi qua giữa hai luồng theo đúng thứ tự, các chuỗi trên heap đến nơi nguyên vẹn, và `fetch_max` từ 4 luồng không bao giờ làm giảm cực đại. Mọi thứ chạy dưới ThreadSanitizer: chọn sai memory order là một báo cáo data race.

:::exercise spsc-ring

## Tóm tắt

- `std::atomic` cho các phép toán nguyên tử trên kiểu nhỏ; `fetch_add`, không phải `x = x + 1`. Bất biến nhiều biến vẫn cần mutex.
- Atomic không tranh chấp rẻ; nhiều lõi ghi cùng một cache line thì đắt, kể cả khi là các biến khác nhau (false sharing): tách bằng `alignas(64)`.
- Trình biên dịch và CPU sắp xếp lại truy cập bộ nhớ; release (store) và acquire (load) dựng quan hệ happens-before để công bố dữ liệu. Mặc định `seq_cst`; hạ xuống chỉ ở chỗ nóng, có lý do.
- Vòng compare-exchange viết được mọi phép cập nhật nguyên tử; cẩn thận ABA với con trỏ.
- Ring SPSC với hai chỉ số tăng mãi và release/acquire là lock-free đúng và nhanh; nó không biết chờ, nên cần kết hợp với cơ chế ngủ khi tải không đều.
