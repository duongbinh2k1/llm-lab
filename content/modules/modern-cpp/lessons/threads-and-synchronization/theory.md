# Luồng và đồng bộ

Một server suy luận làm nhiều việc cùng lúc: nhận request trên nhiều kết nối, tokenize, gom batch, chạy mô hình, stream token về. Trong Python, GIL làm phần lớn việc đó chạy trên một lõi; các engine viết bằng C++ (llama.cpp, TensorRT-LLM, phần lõi C++ của PyTorch) dùng **luồng** thật. Bài này dạy `std::thread` và `std::jthread`, **data race** và vì sao nó là undefined behavior, `std::mutex` và các lock RAII, deadlock và cách tránh, **condition variable** để chờ mà không tốn CPU, mẫu producer-consumer với hàng đợi có giới hạn, và chi phí đo được của từng thứ. Bài tập là hàng đợi giữa các luồng nhận request và luồng gom batch, kiểm tra bằng ThreadSanitizer.

## Luồng

Một **luồng** (thread) là một dòng thực thi riêng, có stack riêng (mục 1.3) nhưng **chung** heap, biến toàn cục và mọi thứ khác của tiến trình. Hệ điều hành chia các luồng lên các lõi CPU; container Lab báo `std::thread::hardware_concurrency()` là 4.

```cpp
std::vector<float> partial(4);
std::vector<std::thread> workers;
for (int w = 0; w < 4; ++w) {
    workers.emplace_back([&partial, &data, w] {          // each thread writes its own slot
        partial[w] = sum_of(chunk(data, w, 4));
    });
}
for (auto& t : workers) t.join();                        // wait for all of them
float total = std::accumulate(partial.begin(), partial.end(), 0.0f);
```

Một `std::thread` phải được `join()` (chờ nó kết thúc) hay `detach()` (thả cho chạy tự do) trước khi bị hủy; nếu không, destructor của nó gọi `std::terminate`. Đây là cái bẫy RAII ngược: một ngoại lệ ném giữa lúc tạo luồng và lúc `join` làm chương trình chết. **`std::jthread`** (C++20) sửa điều đó: destructor của nó tự yêu cầu dừng rồi `join`. "Yêu cầu dừng" không giết luồng: nó chỉ bật một cờ mà hàm của luồng phải tự kiểm tra, qua một `std::stop_token` nhận làm tham số đầu, ví dụ `std::jthread worker([](std::stop_token st) { while (!st.stop_requested()) step(); });`. Một hàm không nhìn cờ đó thì destructor sẽ chờ nó chạy xong. `detach` gần như luôn sai: luồng bị thả có thể còn chạy khi các đối tượng nó tham chiếu đã bị hủy (lambda capture `[&]` ở bài trước), và không ai biết khi nào nó xong.

**Tạo luồng không rẻ.** Đo trong container Lab, tạo và `join` một luồng rỗng mất khoảng 49 µs: một lời gọi hệ thống, cấp phát stack (8 MiB không gian địa chỉ ảo), lập lịch. Một server tạo một luồng cho mỗi request nhỏ sẽ tốn nhiều thời gian cho việc tạo luồng hơn là cho việc thật. Vì vậy các hệ thống dùng một **thread pool**: một số luồng cố định, sống suốt chương trình, lấy việc từ một hàng đợi. Đó chính là thứ bài tập xây một nửa. PyTorch có một pool cho các phép toán trên CPU (`torch.set_num_threads`), llama.cpp có một pool chia các phép nhân ma trận theo hàng.

:::question thread-cost

## Data race

Hai luồng truy cập **cùng một vị trí bộ nhớ**, ít nhất một trong hai **ghi**, và không có đồng bộ nào giữa chúng: đó là một **data race**, và trong C++ nó là undefined behavior (mục 1.3), không chỉ là "kết quả sai".

```cpp
long count = 0;
auto work = [&] { for (int i = 0; i < 1'000'000; ++i) count = count + 1; };
```

Đo trong container Lab với 4 luồng chạy `work`: kết quả là 1 114 941 thay vì 4 000 000. `count = count + 1` là ba bước (đọc, cộng, ghi); hai luồng đọc cùng giá trị cũ rồi cùng ghi, một lần tăng bị mất. Còn tệ hơn: vì data race là UB, trình biên dịch được phép giả định không luồng nào khác đụng tới `count`, giữ nó trong thanh ghi suốt vòng lặp và chỉ ghi một lần ở cuối. Một vòng `while (!ready) {}` chờ một cờ `bool` thường mà luồng khác đặt có thể bị biên dịch thành vòng lặp vô hạn. `volatile` **không** sửa được điều này trong C++: nó không tạo ra đồng bộ giữa các luồng.

Hai cách đúng: bảo vệ dữ liệu chung bằng một **mutex** (phần dưới), hay dùng **`std::atomic`** cho các biến đơn giản (bài sau). Cách thứ ba, tốt nhất khi làm được: **không chia sẻ**. Mỗi luồng ghi vào phần riêng của nó (như `partial[w]` ở trên) và chỉ gộp sau khi `join`. `join` tự nó là một điểm đồng bộ: mọi thứ luồng con đã ghi đều nhìn thấy được sau khi `join` trả về.

**ThreadSanitizer** (`-fsanitize=thread`, TSan) ghi lại từng truy cập bộ nhớ cùng "đồng hồ" đồng bộ của mỗi luồng, và báo một data race khi hai truy cập không có quan hệ trước-sau. Nó tìm được race ngay cả khi lần chạy đó tình cờ cho kết quả đúng, đổi lại chương trình chậm 5 tới 15 lần và tốn nhiều bộ nhớ hơn. Không dùng chung được với ASan. Mọi test của bài tập chạy dưới TSan.

:::question data-race

## Mutex và lock

Một **mutex** (mutual exclusion) cho phép tại mỗi thời điểm chỉ một luồng ở trong **vùng găng** (critical section). Không bao giờ gọi `lock()`/`unlock()` bằng tay: một ngoại lệ hay một `return` sớm sẽ để mutex bị khóa mãi. Dùng các lock RAII:

| Lock | Dùng khi |
|---|---|
| `std::lock_guard<std::mutex>` | khóa một mutex cho cả khối, đơn giản nhất |
| `std::unique_lock<std::mutex>` | cần mở khóa sớm, khóa lại, hay đưa cho condition variable |
| `std::scoped_lock` (C++17) | khóa **nhiều** mutex cùng lúc mà không deadlock |
| `std::shared_mutex` + `std::shared_lock` | nhiều luồng đọc cùng lúc, một luồng ghi |

```cpp
class Stats {
public:
    void record(double latency_ms) {
        std::lock_guard lock(mutex_);       // unlocked by the destructor on every path
        count_ += 1;
        total_ms_ += latency_ms;
    }
private:
    std::mutex mutex_;
    long count_ = 0;
    double total_ms_ = 0;
};
```

Mutex bảo vệ một **bất biến**, không chỉ một biến: `count_` và `total_ms_` phải được cập nhật cùng nhau, nên phải nằm trong cùng một vùng găng. Hai mutex riêng cho hai biến vẫn cho phép một luồng đọc thấy `count_` mới với `total_ms_` cũ.

**Chi phí.** Khóa và mở một mutex không có tranh chấp tốn khoảng 9 ns trong container Lab: vài phép atomic, không cần hệ điều hành. Khi nhiều luồng tranh nhau, mỗi lần tăng một biến đếm chung tốn 30 tới 90 ns (số đo dao động theo lịch của hệ điều hành), chậm hơn hẳn một luồng làm một mình: các lõi chuyền nhau cache line chứa mutex, và luồng thua phải ngủ rồi được đánh thức. Giữ vùng găng **ngắn**: chuẩn bị dữ liệu ngoài khóa, chỉ khóa để đọc hay ghi trạng thái chung, và không bao giờ gọi I/O, chạy mô hình hay gọi một callback lạ trong lúc giữ khóa.

## Deadlock

Hai luồng, mỗi luồng giữ một mutex và chờ mutex kia: cả hai chờ mãi. Đây là **deadlock**:

```cpp
// thread 1                          // thread 2
std::lock_guard a(cache_mutex);      std::lock_guard b(stats_mutex);
std::lock_guard b(stats_mutex);      std::lock_guard a(cache_mutex);   // each waits for the other
```

Cách tránh, theo thứ tự ưu tiên:

1. **Không giữ hai khóa cùng lúc.** Thường thiết kế lại được: sao chép thứ cần ra khỏi vùng găng thứ nhất rồi mới vào vùng thứ hai.
2. **Khóa cùng lúc bằng `std::scoped_lock a_and_b(cache_mutex, stats_mutex);`**: nó dùng một giải thuật tránh deadlock bất kể thứ tự các luồng truyền vào.
3. **Một thứ tự khóa toàn cục**: mọi luồng luôn khóa theo cùng một thứ tự (ví dụ theo cấp trong hệ thống).
4. Không gọi code bạn không kiểm soát (callback, hàm ảo của người dùng) trong lúc giữ khóa: nó có thể tự khóa một mutex khác.

Một `std::mutex` thường cũng không cho khóa lại từ chính luồng đang giữ nó: đó là UB, thực tế thường là treo.

:::question deadlock

## Condition variable: chờ mà không tốn CPU

Một consumer cần chờ tới khi hàng đợi có phần tử. Quay vòng kiểm tra (`while (queue.empty()) {}`) đốt trọn một lõi; thêm `sleep_for(1ms)` thì vừa tốn CPU vừa trễ. **`std::condition_variable`** để luồng ngủ tới khi được báo:

```cpp
std::optional<T> pop() {
    std::unique_lock lock(mutex_);
    not_empty_.wait(lock, [&] { return closed_ || !items_.empty(); });
    if (items_.empty()) return std::nullopt;      // closed and drained
    T value = std::move(items_.front());
    items_.pop_front();
    lock.unlock();
    not_full_.notify_one();                       // a producer may be waiting for a free slot
    return value;
}
```

`wait(lock, pred)` chính là `while (!pred()) wait(lock);`: `pred` luôn được kiểm tra trong lúc **giữ** khóa; nếu sai, `wait(lock)` mở khóa và bắt đầu ngủ như **một bước nguyên tử** đối với `notify` (không có khe hở nào để một lần báo lọt mất); khi được đánh thức, nó khóa lại rồi vòng lặp kiểm tra `pred` **lần nữa**. Vòng lặp kiểm tra lại là bắt buộc, vì hai lẽ:

- **Spurious wake-up**: chuẩn cho phép `wait` trả về mà không ai báo.
- **Wake-up bị cướp**: một producer thêm một phần tử và `notify_one`; trước khi luồng được đánh thức kịp khóa lại, một consumer khác vừa tới đã lấy mất phần tử. Viết `if (items_.empty()) cv.wait(lock);` thay cho dạng có predicate sẽ để luồng được đánh thức đọc một hàng đợi rỗng. Test của bài tập bắt đúng lỗi này: với 6 consumer, vài consumer nhận `std::nullopt` trước khi hàng đợi bị đóng.

Ba quy tắc nữa:

- **Thay đổi trạng thái trong lúc giữ mutex**, kể cả khi trạng thái là một cờ `bool`. Nếu `close()` đặt `closed_ = true` không khóa, một consumer có thể vừa kiểm tra predicate (thấy chưa đóng), và trước khi kịp ngủ thì `close()` đã đặt cờ và báo xong: lời báo bị mất, consumer ngủ mãi (**lost wake-up**). Đó cũng là một data race mà TSan báo.
- **`notify_one` hay `notify_all`**: `notify_one` khi một sự kiện chỉ cho phép một luồng tiến lên (một phần tử mới, một ô trống); `notify_all` khi mọi luồng đang chờ cần biết (đóng hàng đợi, giải phóng nhiều ô cùng lúc). Dùng một condition variable cho mỗi điều kiện (`not_empty_`, `not_full_`); nếu producer và consumer cùng chờ trên một biến, `notify_one` có thể đánh thức nhầm một luồng cùng phía, lời báo bị phí và hệ thống có thể treo.
- **Báo sau khi mở khóa** (như trên) là đúng và tránh việc luồng được đánh thức lập tức phải chờ lại mutex; báo trong lúc giữ khóa cũng đúng, chỉ chậm hơn một chút. Ngoại lệ: nếu luồng được đánh thức có thể **hủy** chính condition variable (một cv trên stack của hàm đang chờ, kiểu "chờ một lần rồi thôi"), hãy báo trong lúc giữ khóa, vì sau khi mở khóa cv có thể đã không còn.

:::question condvar-rules

:::question pop-order

## Producer-consumer và backpressure

Hàng đợi **có giới hạn** (bounded) là quyết định thiết kế quan trọng nhất của mẫu này. Khi consumer (mô hình) chậm hơn producer (luồng nhận request), một hàng đợi không giới hạn lớn mãi tới khi hết bộ nhớ, và độ trễ của mỗi request tăng theo độ dài hàng đợi. Một hàng đợi đầy làm `push` chờ: áp lực đó (**backpressure**) truyền ngược về phía nhận request, nơi có thể từ chối (HTTP 429/503) hay giảm tốc thay vì nhận việc không làm kịp. Các server LLM đặt giới hạn số request đang chờ chính vì lẽ đó.

:::question backpressure

**Đóng hàng đợi** là cách dừng gọn: `close()` đánh thức mọi luồng, các `push` sau đó thất bại, consumer lấy nốt phần còn lại rồi nhận tín hiệu kết thúc (`std::nullopt`). Không có nó, việc dừng một server đa luồng thường phải dùng các phần tử "thuốc độc" đặc biệt hay hủy luồng một cách thô bạo.

**Gom batch động** (dynamic batching): luồng của mô hình gọi `pop_batch(max)`, chờ tới khi có ít nhất một request rồi lấy mọi request **đang có**, tối đa `max`, không chờ thêm. Khi tải thấp, mỗi batch có một request và độ trễ thấp nhất; khi tải cao, batch tự lớn lên và thông lượng tăng. Đây là phiên bản đơn giản của dynamic batcher trong Triton Inference Server (bộ đó còn chờ thêm tối đa `max_queue_delay` để batch đầy hơn). Các engine LLM như vLLM đi xa hơn với **continuous batching**: batch được xếp lại ở **mỗi bước giải mã**, request mới vào và request xong ra giữa chừng, nên không ai phải chờ cả batch sinh xong; giới hạn tính theo số token và bộ nhớ KV cache, không chỉ số request (mục 19.1, bài 1). Chương trình chạy của bài tập cho thấy kích thước batch tự thay đổi theo tốc độ đến của ba client.

## Bài tập

Bạn sẽ viết `push`, `pop`, `pop_batch` và `close` cho `BoundedQueue<T>`. Test chạy 4 producer với 6 consumer qua một hàng đợi 4 ô, kiểm tra mỗi phần tử được nhận đúng một lần, `push` chờ khi đầy và `pop` chờ khi rỗng, một luồng đang chờ không đốt CPU, `close()` đánh thức mọi luồng, và `pop_batch` gom đúng. Mọi thứ chạy dưới ThreadSanitizer; một deadlock hay một lời báo bị mất làm test treo và bị dừng sau 5 giây.

:::exercise bounded-queue

## Tóm tắt

- Luồng chung bộ nhớ; tạo luồng tốn hàng chục µs, nên dùng thread pool. `jthread` tự `join`; `detach` gần như luôn sai.
- Data race (hai truy cập, một ghi, không đồng bộ) là undefined behavior; `volatile` không sửa được; TSan tìm được nó.
- Mutex bảo vệ một bất biến; luôn khóa bằng lock RAII; giữ vùng găng ngắn.
- Tránh deadlock: không giữ hai khóa, hay khóa cùng lúc bằng `scoped_lock`, hay một thứ tự khóa toàn cục.
- Condition variable: luôn chờ với predicate, đổi trạng thái trong lúc giữ mutex, một biến cho mỗi điều kiện, `notify_all` khi đóng.
- Hàng đợi có giới hạn tạo backpressure; `close()` dừng gọn; `pop_batch` là dynamic batching ở dạng đơn giản nhất.
