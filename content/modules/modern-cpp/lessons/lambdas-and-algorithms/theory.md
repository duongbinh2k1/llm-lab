# Lambda và giải thuật chuẩn

Bài trước cho thấy iterator nối container với giải thuật. Bài này là nửa còn lại: **giải thuật chuẩn** (`<algorithm>`, `<numeric>`, `<ranges>`) và **lambda**, cách đưa một đoạn logic nhỏ (một phép so sánh, một điều kiện lọc) vào giải thuật mà không mất tốc độ. Bài dạy lambda thật ra là gì (một lớp do trình biên dịch sinh ra), các kiểu capture và cái bẫy của chúng, vì sao truyền lambda qua template nhanh hơn qua `std::function` hay con trỏ hàm, các giải thuật đáng thuộc với chi phí đo được, và ranges của C++20. Bài tập là phần lọc ứng viên của một bộ lấy mẫu LLM: top-k và nucleus (top-p), với một ngân sách số lần so sánh.

## Lambda là một lớp

Một **lambda** là một biểu thức tạo ra một **closure**: đối tượng có thể gọi như hàm.

```cpp
float temperature = 0.7f;
auto scale = [temperature](float logit) { return logit / temperature; };
std::transform(logits.begin(), logits.end(), logits.begin(), scale);
```

Trình biên dịch dịch nó thành gần đúng như sau: một lớp không tên, các biến được capture thành thành viên, và thân lambda thành `operator()` const.

```cpp
class __lambda_1 {
public:
    explicit __lambda_1(float t) : temperature(t) {}
    float operator()(float logit) const { return logit / temperature; }
private:
    float temperature;
};
```

Hệ quả: mỗi lambda có **kiểu riêng**, không ai viết ra được tên, nên phải lưu bằng `auto` hay truyền vào một tham số template. Kích thước của closure bằng tổng những gì nó capture: đo trong container Lab, lambda không capture gì rộng 1 byte (kích thước tối thiểu của một đối tượng), `[a, b]` với hai `int` là 8 byte, `[&a, &b]` là 16 byte (hai con trỏ), và `[base]` với một `std::vector` là 24 byte, kèm một **bản sao** của cả vector.

## Capture và cái bẫy của nó

| Cú pháp | Nghĩa |
|---|---|
| `[]` | không capture gì; chuyển ngầm được thành con trỏ hàm |
| `[x]` | sao chép `x` lúc **tạo** lambda |
| `[&x]` | tham chiếu tới `x`; thấy giá trị lúc **gọi** |
| `[=]`, `[&]` | capture mọi biến được dùng, theo giá trị hay theo tham chiếu |
| `[this]` | con trỏ tới đối tượng hiện tại (truy cập thành viên) |
| `[buf = std::move(buf)]` | init capture (C++14): tạo thành viên mới, ví dụ để **move** một đối tượng vào closure |
| `[n = 0]() mutable` | thành viên có thể sửa; `operator()` không còn là const |

Hai cái bẫy, cả hai đều là lỗi đời sống của mục 1.3:

- **Capture theo tham chiếu rồi gọi sau.** Một lambda `[&]` được đưa vào một hàng đợi việc, một callback hay một luồng (bài sau) sẽ chạy khi biến cục bộ đã chết. Quy tắc: lambda được gọi ngay (truyền vào `std::sort`, `std::find_if`) thì `[&]` an toàn và rẻ; lambda được **lưu lại** thì capture theo giá trị, hay move vào bằng init capture.
- **`[=]` trong một hàm thành viên capture `this`**, không capture các thành viên. Lambda sống lâu hơn đối tượng sẽ đọc qua một con trỏ lơ lửng dù trông như đã sao chép. C++20 coi việc ngầm capture `this` bằng `[=]` là lỗi thời; viết `[*this]` để sao chép cả đối tượng, hay liệt kê rõ từng thứ.

Một lambda `mutable` mang trạng thái riêng, và **sao chép closure là sao chép trạng thái**: hai bản sau đó đếm độc lập. Các giải thuật chuẩn được phép sao chép đối tượng hàm bạn truyền vào, nên đừng dựa vào trạng thái trong một predicate; muốn đếm, capture một biến đếm bên ngoài theo tham chiếu (như test của bài tập đếm số lần so sánh).

**Generic lambda.** Tham số `auto` biến `operator()` thành một template: `[](const auto& a, const auto& b) { return a.size() < b.size(); }` dùng được cho mọi kiểu có `size()`. C++20 còn cho viết tham số template tường minh: `[]<class T>(std::span<const T> xs) { ... }`.

:::question captures

## Truyền một hàm: template, con trỏ hàm hay `std::function`

Có ba cách nhận "một thứ gọi được":

```cpp
template <class Less> void sort_by(std::vector<float>& v, Less less);   // 1. template parameter
void sort_by(std::vector<float>& v, bool (*less)(float, float));        // 2. function pointer
void sort_by(std::vector<float>& v, std::function<bool(float, float)>); // 3. type erasure
```

Với **template**, kiểu của lambda là một phần của kiểu hàm được instantiate, nên trình biên dịch thấy thân lambda tại chỗ gọi và **inline** nó vào vòng lặp. Với **con trỏ hàm**, mỗi lần gọi là một lời gọi gián tiếp mà trình biên dịch thường không inline được. **`std::function`** xóa kiểu (type erasure): nó chứa được mọi thứ gọi được có cùng chữ ký, kể cả lambda có capture, đổi lại mỗi lần gọi qua một con trỏ gián tiếp, và nếu closure lớn hơn bộ đệm nội bộ thì phải cấp phát heap. Đo trong container Lab, sắp xếp 10 triệu `float`:

| Comparator | Thời gian |
|---|---|
| lambda (template) | 787 ms |
| con trỏ hàm | 932 ms |
| `std::function` | 1360 ms |

Chênh lệch 1,7 lần chỉ vì cách truyền một phép so sánh `a < b`. Đó cũng là lý do `std::sort` của C++ nhanh hơn `qsort` của C: `qsort` nhận con trỏ hàm và so sánh qua `void*`. `sizeof(std::function<...>)` là 32 byte trong libstdc++.

Quy tắc: tham số "gọi được" của một hàm generic nhận theo template (có thể ràng buộc bằng `std::invocable` hay `std::predicate`); dùng `std::function` khi cần **lưu** các hàm có kiểu khác nhau vào cùng một chỗ, như một bảng callback hay một hàng đợi việc, nơi chi phí vài ns mỗi lần gọi không đáng kể.

:::question callable-cost

## Giải thuật đáng thuộc

`<algorithm>` có hơn 100 giải thuật. Viết bằng chúng thay cho vòng lặp tay làm code nói ra **ý định** (`find_if` thay vì một vòng `for` có `break`), và thường nhanh bằng hay nhanh hơn.

| Nhóm | Giải thuật | Chi phí | Ghi chú |
|---|---|---|---|
| Sắp xếp | `sort` | O(n log n) | introsort, không ổn định |
| | `stable_sort` | O(n log n) | giữ thứ tự phần tử bằng nhau; cần thêm bộ nhớ |
| | `partial_sort(first, mid, last)` | O(n log k) | k phần tử nhỏ nhất, đã sắp xếp |
| | `nth_element(first, nth, last)` | O(n) trung bình | phần tử thứ n đúng chỗ, bên trái không lớn hơn nó |
| Phân hoạch | `partition`, `stable_partition` | O(n) | đưa phần tử thỏa điều kiện lên đầu |
| Tìm, đếm | `find_if`, `any_of`, `count_if` | O(n) | `find_if`, `any_of` dừng sớm; `count_if` luôn duyệt hết |
| | `lower_bound`, `upper_bound`, `equal_range` | O(log n) | trên dãy đã sắp xếp (mục 1.2) |
| | `max_element`, `minmax_element` | O(n) | |
| Biến đổi | `transform`, `copy_if`, `remove_if` + `erase` | O(n) | C++20: `std::erase_if(v, pred)` |
| Số học | `accumulate`, `reduce`, `transform_reduce`, `inclusive_scan` | O(n) | `<numeric>` |

**Số lần so sánh của bài toán top-k.** Chọn k = 50 phần tử lớn nhất trong n = 100 000 logit (kích thước vocab của một LLM nhỏ), đếm số lần gọi comparator trong container Lab:

| Cách | Số lần so sánh |
|---|---|
| `sort` toàn bộ rồi lấy k đầu | 2 134 162 (21,3 n) |
| `nth_element` rồi `sort` k phần tử | 195 169 (2,0 n) |
| `partial_sort` | 102 693 (1,0 n) |

`partial_sort` dùng một heap kích thước k (mục 1.1): mỗi phần tử mới chỉ cần một lần so sánh với đỉnh heap, và với dữ liệu ngẫu nhiên hiếm khi phải chèn vào. Khi k lớn (k = n/2), `nth_element` + `sort` thắng (12 n so với 14 n). Đây chính là bài toán top-k sampling của mọi engine suy luận; trên GPU, `torch.topk` dùng radix select và FlashInfer dùng rejection sampling, cùng một ý tưởng: không sắp xếp cả vocab.

**`accumulate` và kiểu của giá trị khởi đầu.** `std::accumulate(first, last, init)` cộng dồn trong **kiểu của `init`**, không phải kiểu phần tử. `accumulate(v.begin(), v.end(), 0)` trên một `vector<double>` cộng trong `int` và cắt mất phần thập phân ở mỗi bước; `0.0f` trên một vector float dài tích lũy sai số làm tròn của float (mục 2.6). `std::reduce` (C++17) cho phép cộng **không theo thứ tự**, để vector hóa hay chạy song song với `std::execution::par`, nên kết quả float có thể khác `accumulate` ở các chữ số cuối. (Với libstdc++, chính sách song song cần thư viện TBB để thực sự chạy song song; không có TBB nó chạy tuần tự, và container Lab không cài sẵn TBB.)

**Phép so sánh phải là strict weak order.** `sort`, `nth_element`, `lower_bound` và `map` giả định comparator thỏa: không phản xạ (`less(a, a)` là false), bắc cầu, và "không ai nhỏ hơn ai" cũng bắc cầu. Dùng `<=` thay cho `<`, hay so sánh `float` có `NaN` (mọi phép so sánh thứ tự và `==` với NaN đều false), vi phạm điều đó và là **undefined behavior**: `std::sort` có thể đọc ra ngoài mảng. Concept `std::strict_weak_order<Less, T, T>` chỉ kiểm tra được chữ ký, không kiểm tra được ngữ nghĩa. Muốn thứ tự xác định khi có giá trị bằng nhau, thêm một khóa phụ (như chỉ số) vào chính phép so sánh: đó là điều bài tập yêu cầu.

:::question algorithm-choice

:::question accumulate-type

:::question strict-weak-order

## Ranges (C++20)

`<ranges>` cho phép gọi giải thuật trên cả container (`std::ranges::sort(v)` thay vì `std::sort(v.begin(), v.end())`), có **projection** (`std::ranges::sort(requests, {}, &Request::arrival)`: sắp xếp theo một trường mà không cần viết lambda), và **views**: các bộ điều hợp lười, ghép bằng `|`:

```cpp
auto long_prompts = requests
    | std::views::filter([](const Request& r) { return r.prompt_tokens > 2048; })
    | std::views::transform(&Request::id)
    | std::views::take(8);
for (int id : long_prompts) schedule(id);   // nothing is computed until this loop
```

View không chép dữ liệu và không cấp phát: mỗi phần tử được lọc và biến đổi khi vòng lặp đi tới nó. Nhưng chúng không miễn phí: đo trong container Lab, cộng gấp đôi các số chia hết cho 3 trong 10 triệu số mất 3,4 ms với vòng lặp viết tay và 6,6 ms với pipeline `filter | transform`, vì `filter` làm khó việc vector hóa. Dùng views cho rõ ràng ở những chỗ không nóng; đo trước khi dùng trong vòng lặp nóng. Một view cũng là một tham chiếu tới dữ liệu gốc, với mọi rủi ro lơ lửng của `span` và `string_view`. Thêm một chi tiết dễ vấp: `filter_view` (và `drop_while_view`) **nhớ** `begin()` sau lần gọi đầu, để lần duyệt sau không phải lọc lại từ đầu. Hệ quả là không duyệt được nó qua `const&`, và sửa hay cấp phát lại dữ liệu gốc sau lần duyệt đầu (ví dụ `push_back` làm vector đổi bộ nhớ) rồi duyệt lại là undefined behavior. Quy tắc an toàn: tạo view ngay trước khi duyệt, đừng giữ nó lâu.

:::question views-lazy

## Bài tập

Bạn sẽ viết `top_k`, generic theo kiểu điểm và phép so sánh, và `nucleus`, bộ lọc top-p mà hầu hết API sinh văn bản cho phép đặt (mục 8.8, bài 1). Test so sánh với một lời giải brute force trên dữ liệu có nhiều giá trị bằng nhau, dùng `std::greater` và một lambda so sánh theo độ dài chuỗi, và đếm số lần gọi comparator trên 100 000 logit: sắp xếp toàn bộ vượt ngân sách 8 n.

:::exercise topk-sampling

## Tóm tắt

- Lambda là một lớp do trình biên dịch sinh, mỗi lambda một kiểu; capture thành các thành viên.
- `[&]` an toàn khi lambda được gọi ngay; lambda được lưu lại thì capture theo giá trị hay move vào. `[=]` trong hàm thành viên capture `this`.
- Nhận thứ gọi được qua tham số template để được inline; `std::function` dành cho việc lưu trữ, đổi lại một lời gọi gián tiếp.
- Chọn giải thuật theo chi phí: `nth_element` và `partial_sort` cho top-k, không sắp xếp cả mảng; comparator phải là strict weak order.
- `accumulate` cộng trong kiểu của giá trị khởi đầu; `reduce` không giữ thứ tự.
- Ranges và views làm code rõ ràng và lười, nhưng có thể chậm hơn vòng lặp tay trong code nóng.
