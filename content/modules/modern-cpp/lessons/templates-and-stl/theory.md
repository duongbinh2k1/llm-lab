# Templates và thư viện chuẩn

Mục 1.3 dạy bộ nhớ ở mức từng đối tượng. Mục này dạy C++ hiện đại (C++17/20) ở mức viết thư viện: code dùng chung cho nhiều kiểu mà không mất tốc độ, lambda và giải thuật, và luồng. Bài đầu tiên là **template**, cơ chế đứng sau mọi container và giải thuật của thư viện chuẩn, sau `at::Tensor` dispatch theo dtype của PyTorch, và sau các kernel nhân ma trận của CUTLASS. Bài dạy cách template được biên dịch, **concepts** của C++20 để ràng buộc chúng, `if constexpr`, rồi đi qua thư viện chuẩn: chọn container theo số đo thật, các kiểu từ vựng (`optional`, `variant`, `span`), và **iterator**, giao thức nối container với giải thuật. Bài tập là một `RingBuffer<T>` có iterator dùng được với mọi giải thuật chuẩn.

## Function template

Một hàm tính tích vô hướng viết cho `float` phải viết lại cho `double`, `int8_t`, `bfloat16`. Một **template** là một khuôn để trình biên dịch tự sinh ra các bản đó:

```cpp
template <class T>
T dot(std::span<const T> a, std::span<const T> b) {
    T sum{};
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

std::vector<float> x(4, 1.0f), y(4, 2.0f);
float r = dot<float>(x, y);     // T given explicitly
```

Khi gặp `dot<float>`, trình biên dịch **instantiate** template: thay `T` bằng `float` và biên dịch một hàm bình thường, nhanh y như viết tay, vì không còn gì "generic" lúc chạy. Đây là khác biệt cốt lõi với generic của Java hay Python: không có lớp gián tiếp, không có boxing, mỗi kiểu có mã máy riêng được tối ưu riêng (vector hóa với `float`, khác với `int8_t`).

**Suy luận đối số template.** Thường không cần ghi `<float>`: trình biên dịch suy `T` từ đối số. Suy luận khớp **chính xác** kiểu, không chuyển đổi ngầm: `std::max(1, 2.0)` không biên dịch vì `T` không thể vừa là `int` vừa là `double`. (Với `dot` ở trên, truyền thẳng `std::vector<float>` cũng không suy được `T`, vì `vector` không phải `span`; khi đó phải ghi `dot<float>` hay truyền `std::span<const float>(x)`.) Với class template, C++17 có **CTAD**: `std::vector v{1, 2, 3};` tự suy ra `std::vector<int>`.

**Nạp chồng và template.** Khi một hàm thường và một template cùng khớp như nhau, hàm thường thắng; giữa hai template, bản **chuyên biệt hơn** thắng (`T*` chuyên biệt hơn `T`). Ghi đối số template tường minh (`show<int>(i)`) loại hàm thường khỏi cuộc chọn.

:::question overload-resolution

## Template được biên dịch thế nào

Ba hệ quả thực tế của việc instantiate:

- **Định nghĩa phải nằm trong header.** Trình biên dịch cần thấy toàn bộ thân template tại chỗ dùng để sinh mã, nên thư viện template (STL, Eigen, CUTLASS) phần lớn là header-only.
- **Thời gian biên dịch và kích thước nhị phân.** Mỗi tổ hợp kiểu là một bản mã riêng. PyTorch dùng các macro `AT_DISPATCH_FLOATING_TYPES(...)` để instantiate mỗi kernel cho từng dtype; đó là một lý do bản build CUDA của PyTorch mất hàng giờ và thư viện nặng hàng trăm MB. Kỹ thuật giảm: `extern template` (khai báo một instantiation sẽ có ở file khác), hay đưa phần không phụ thuộc kiểu ra hàm thường.
- **Lỗi được phát hiện lúc instantiate.** Một template chỉ được kiểm tra đầy đủ khi biết `T`. Gọi `dot` với `std::string` sinh ra lỗi ở sâu bên trong thân hàm (không có `operator*` cho chuỗi), thường kèm hàng chục dòng ngữ cảnh instantiate. Đó là bài toán concepts giải.

**Tham số template không phải kiểu.** Template còn nhận giá trị lúc biên dịch: `std::array<float, 16>`, hay `template <int TileM, int TileN> void gemm_tile(...)`. CUTLASS và các kernel CUDA viết tay chọn kích thước tile qua tham số như vậy (Triton có `tl.constexpr` tương tự): kích thước là hằng số lúc biên dịch nên vòng lặp được trải phẳng và thanh ghi được cấp phát tĩnh.

## Concepts: ràng buộc template

Một **concept** (C++20) là một điều kiện có tên trên kiểu, kiểm tra lúc biên dịch:

```cpp
template <std::floating_point T>            // only float, double, long double
T dot(std::span<const T> a, std::span<const T> b);

template <class T>
concept Scalar = std::integral<T> || std::floating_point<T>;

template <class T>
    requires Scalar<T> && (sizeof(T) <= 8)   // a requires-clause can combine conditions
T sum(std::span<const T> xs);
```

Gọi `dot` với `std::string` giờ báo một lỗi ngắn ở **chỗ gọi**: "constraints not satisfied: `std::floating_point<std::string>` is false". Thư viện chuẩn có sẵn nhiều concept: `std::integral`, `std::floating_point`, `std::movable`, `std::copyable`, `std::invocable<F, Args...>`, `std::totally_ordered`, và cả họ concept cho iterator và range. `RingBuffer` của bài tập dùng `template <std::movable T>`: nó cần di chuyển được phần tử vào và ra, không cần sao chép, nên chứa được `std::unique_ptr`.

Tự định nghĩa một concept bằng `requires`-expression, liệt kê các biểu thức phải hợp lệ:

```cpp
template <class B>
concept TokenBatch = requires(const B& b, std::size_t i) {
    { b.size() } -> std::convertible_to<std::size_t>;
    { b[i] } -> std::convertible_to<int>;
};
```

Concepts còn chọn nạp chồng: một bản nhận `std::random_access_iterator` và một bản nhận `std::forward_iterator`, trình biên dịch chọn bản ràng buộc chặt hơn. Cùng ý tưởng đó (trước C++20 viết bằng tag dispatch) cho phép `std::distance` chạy O(1) với vector và O(n) với list. Trong một thân hàm, **`if constexpr`** chọn nhánh lúc biên dịch, và nhánh bị loại không được instantiate:

```cpp
template <class T>
void store(std::span<const T> xs, std::FILE* f) {
    if constexpr (std::is_trivially_copyable_v<T>) {
        std::fwrite(xs.data(), sizeof(T), xs.size(), f);   // raw bytes are enough
    } else {
        for (const T& x : xs) serialize(x, f);              // compiled only for other types
    }
}
```

:::question concepts

## Chọn container theo số đo

Thư viện chuẩn có nhiều container, và lựa chọn mặc định đúng gần như luôn là `std::vector`. Mục 1.1 đã giải thích vì sao: dữ liệu liên tiếp, cache và prefetcher làm việc tốt. Đo trong container Lab:

| Thao tác (1 triệu phần tử) | `vector` | `deque` | `list` |
|---|---|---|---|
| Cộng tất cả phần tử | 0,31 ns/phần tử | 0,38 ns | 1,36 ns |

| Tra 1 triệu khóa ngẫu nhiên trong 1 triệu khóa | thời gian mỗi lần |
|---|---|
| `std::unordered_map` | 34 ns |
| `std::vector` đã sắp xếp + `binary_search` | 103 ns |
| `std::map` (cây đỏ-đen) | 892 ns |

Phép cộng trên `list` ở đây còn được lợi vì các nút được cấp phát liên tiếp ngay khi tạo; trong một chương trình chạy lâu, các nút rải khắp heap và khoảng cách còn lớn hơn nhiều. `std::map` chậm gần 9 lần `vector` đã sắp xếp dù cả hai đều O(log n), vì mỗi bước đi xuống cây là một lần cache miss (mục 1.1, B-tree). Bảng tóm tắt:

| Container | Dùng khi | Chi phí đáng nhớ |
|---|---|---|
| `std::array<T, N>` | kích thước biết lúc biên dịch | không cấp phát, nằm ngay trong đối tượng |
| `std::vector<T>` | mặc định cho mọi dãy | chèn giữa O(n); cấp phát lại vô hiệu con trỏ |
| `std::deque<T>` | thêm/bớt ở cả hai đầu | các khối rời, duyệt chậm hơn vector một chút |
| `std::list<T>` | hiếm khi: cần nối/tách danh sách O(1) và địa chỉ ổn định | một cấp phát mỗi phần tử, duyệt chậm |
| `std::unordered_map<K, V>` | tra theo khóa, không cần thứ tự | một nút mỗi phần tử; rehash |
| `std::map<K, V>` | cần duyệt theo thứ tự khóa, `lower_bound` | cache miss mỗi tầng cây |
| `vector` đã sắp xếp | tra nhiều, sửa ít | chèn O(n); C++23 có sẵn `std::flat_map` (GCC 13 chưa có) |

`std::unordered_map` của thư viện chuẩn bị ràng buộc bởi yêu cầu địa chỉ phần tử ổn định (mục 1.3), nên phải dùng các nút riêng; các bảng băm địa chỉ mở như `absl::flat_hash_map` (giống bảng bạn viết ở mục 1.1) nhanh hơn thêm vài lần. Vì vậy code phục vụ mô hình viết bằng C++ (các ô KV cache của llama.cpp, TensorRT-LLM) thường dùng vector và chỉ số thay cho map khi có thể.

:::question container-choice

:::question lookup-cost

## Kiểu từ vựng: `optional`, `variant`, `span`

Ba kiểu nhỏ của C++17/20 thay cho các quy ước dễ sai:

- **`std::optional<T>`**: một `T` hoặc không có gì, thay cho giá trị đặc biệt (`-1`, `nullptr`) hay cặp `bool` + giá trị. Nó lưu `T` ngay bên trong (không cấp phát), cùng một cờ. `RingBuffer::push` trả về `std::optional<T>`: phần tử bị đẩy ra, nếu có. `RingBuffer` cũng dùng một `std::vector<std::optional<T>>` làm vùng chứa, để ô trống không cần một `T` được dựng mặc định. (Thư viện thật dùng vùng nhớ thô với `std::construct_at`, như cảnh báo về arena ở mục 1.3, để tiết kiệm cờ; `optional` an toàn hơn cho bài học.)
- **`std::variant<A, B, C>`**: đúng một trong các kiểu, có kiểm tra. Đây là "tagged union" an toàn, thay cho cây kế thừa với hàm ảo khi tập kiểu đã đóng. Xử lý bằng `std::visit` với một tập lambda; quên một kiểu là lỗi biên dịch, **trừ khi** một lambda khác nhận được nó qua chuyển kiểu ngầm: bỏ lambda `double` trong ví dụ dưới, `0.5` lặng lẽ chuyển thành `int` và in `token:0`. Muốn chắc chắn, viết một lambda nhận `auto` và rẽ nhánh bằng `if constexpr (std::is_same_v<std::decay_t<decltype(x)>, double>)` cho từng kiểu, với nhánh `else` cuối là `static_assert(always_false<decltype(x)>)` (trong đó `template <class> constexpr bool always_false = false;`): quên một kiểu là lỗi biên dịch thật. Kích thước bằng kiểu lớn nhất cộng chỉ số: `std::variant<int, std::string, double>` là 40 byte trên libstdc++ (32 của `string` cộng chỉ số và căn lề).
- **`std::span<T>`**: một con trỏ và một độ dài nhìn vào dãy liên tiếp bất kỳ (`vector`, `array`, mảng C, một phần tensor). Hàm nhận `std::span<const float>` dùng được với mọi container liên tiếp mà không cần template. Nó không sở hữu, nên mang mọi rủi ro lơ lửng của mục 1.3.

`overloaded` dưới đây dùng **variadic template**: `template <class... Fs>` nhận một danh sách kiểu bất kỳ độ dài (một *parameter pack*); `Fs...` **trải** danh sách đó ra tại chỗ dùng, ở đây thành danh sách lớp cha, và `using Fs::operator()...;` đưa `operator()` của mọi lớp cha vào cùng một tập overload. `sizeof...(Fs)` là số kiểu, và *fold expression* như `(args + ...)` gộp một pack bằng một toán tử. Đây cũng là cách `emplace_back(args...)` và `std::make_unique<T>(args...)` chuyển tiếp mọi đối số tới constructor. `overloaded{lambda1, lambda2}` là một aggregate, và C++20 tự suy ra `Fs` từ các lambda.

```cpp
using Event = std::variant<int, std::string, double>;    // token id, stop reason, probability
template <class... Fs> struct overloaded : Fs... { using Fs::operator()...; };

for (const Event& e : events) {
    std::visit(overloaded{[](int t) { std::printf("token:%d ", t); },
                          [](const std::string& s) { std::printf("stop:%s ", s.c_str()); },
                          [](double p) { std::printf("p:%.1f ", p); }}, e);
}
```

:::question variant-visit

## Iterator: giao thức giữa container và giải thuật

Thư viện chuẩn tách **container** (giữ dữ liệu) khỏi **giải thuật** (`sort`, `find`, `accumulate`) bằng **iterator**: một đối tượng giống con trỏ, biết đi tới phần tử kế tiếp và đọc phần tử hiện tại. Mỗi giải thuật được viết một lần cho iterator; mỗi container chỉ cần cung cấp `begin()` và `end()`. $M$ container và $N$ giải thuật cần $M + N$ đoạn code thay vì $M \times N$.

Iterator được phân loại theo những gì chúng làm được, và mỗi giải thuật đòi một loại tối thiểu:

| Loại (concept C++20) | Làm được | Ví dụ | Giải thuật cần nó |
|---|---|---|---|
| `input_iterator` | đọc, `++`, một lượt | đọc từ stream | `find`, `accumulate` |
| `forward_iterator` | như trên, nhiều lượt, so sánh `==` | `forward_list`, `unordered_map`, `RingBuffer` của bài tập | `max_element`, `search` |
| `bidirectional_iterator` | thêm `--` | `list`, `map` | `reverse` |
| `random_access_iterator` | thêm `it + n`, `it[n]`, `<`, hiệu | `deque` | `sort`, `nth_element`, `binary_search` nhanh |
| `contiguous_iterator` | phần tử liên tiếp trong bộ nhớ | `vector`, `array`, `span` | chép bằng `memcpy` |

Đó là lý do `std::sort(list.begin(), list.end())` không biên dịch và `std::list` có hàm `sort` riêng.

**Viết một iterator.** Một forward iterator cần: các kiểu thành viên (`value_type`, `difference_type`, và `iterator_category = std::forward_iterator_tag` để cả các giải thuật cũ dựa trên `iterator_traits` như `std::distance` nhận ra nó), `operator*`, `operator++` (cả tiền tố và hậu tố), `operator==`, và dựng mặc định được. C++20 kiểm tra tất cả bằng `static_assert(std::forward_iterator<It>)`; thiếu một thứ thì `std::ranges::find` từ chối biên dịch. Thường một lớp template `Iterator<bool Const>` sinh ra cả `iterator` lẫn `const_iterator`, cùng một phép chuyển ngầm từ cái trước sang cái sau.

**Cái bẫy của bộ đệm vòng.** Iterator của một bộ đệm vòng không nên lưu chỉ số **ô** (slot): khi bộ đệm đầy, ô của phần tử cũ nhất trùng với ô "sau phần tử mới nhất", nên `begin() == end()` và vòng lặp không chạy lần nào trên một bộ đệm đầy. Lưu **vị trí logic** từ 0 tới `size()` và chỉ đổi sang ô khi đọc (`(head + position) % capacity`) thì `end()` luôn khác `begin()`. Đây là cùng bài toán "đầy hay rỗng" mà mọi hàng đợi vòng gặp, và bài 4 gặp lại ở hàng đợi lock-free.

:::question iterator-categories

## Bài tập

`RingBuffer<T>` giữ `capacity` phần tử gần nhất: `push` khi đầy đẩy phần tử cũ nhất ra và trả về nó, `pop_front` lấy phần tử cũ nhất, `r[0]` là phần tử cũ nhất, và iterator đi từ cũ tới mới. Đây là cấu trúc của cửa sổ trượt (sliding window attention chỉ giữ $W$ token gần nhất trong KV cache), của các thống kê độ trễ "N bước gần nhất", và của bộ đệm token khi stream. Test so sánh với `std::deque` qua 20 000 thao tác ngẫu nhiên, kiểm tra iterator với `std::accumulate` và `std::ranges::find`, chứa `std::unique_ptr`, và đếm để chắc không phần tử nào bị sao chép.

:::exercise ring-buffer

## Tóm tắt

- Template sinh mã riêng cho mỗi kiểu lúc biên dịch: nhanh như viết tay, nhưng phải nằm trong header và làm tăng thời gian biên dịch và kích thước nhị phân.
- Suy luận đối số template khớp chính xác kiểu; hàm thường thắng template khi khớp như nhau; bản chuyên biệt hơn thắng.
- Concepts ràng buộc template, cho lỗi ngắn ở chỗ gọi và chọn nạp chồng theo khả năng của kiểu; `if constexpr` chọn nhánh lúc biên dịch.
- `vector` là mặc định; `unordered_map` để tra theo khóa; `map` chỉ khi cần thứ tự; đo thay vì đoán.
- `optional`, `variant`, `span` thay cho giá trị đặc biệt, union thủ công và cặp con trỏ + độ dài.
- Iterator nối container với giải thuật; loại iterator quyết định giải thuật nào dùng được.
