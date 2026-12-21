# Đời sống đối tượng và undefined behavior

Lỗi bộ nhớ trong C++ hiếm khi làm chương trình chết ngay. Thường hơn, chương trình chạy đúng trên máy bạn, sai trên máy khác, đúng ở `-O0` và sai ở `-O2`, hay chạy đúng một nghìn lần rồi trả về một token rác ở lần thứ một nghìn lẻ một. Lý do là các lỗi đó đều là **undefined behavior**: chuẩn C++ không đặt ra bất kỳ yêu cầu nào về điều xảy ra. Bài này dạy **đời sống** (lifetime) của đối tượng, ba nguồn lỗi bộ nhớ phổ biến nhất (con trỏ lơ lửng, iterator bị vô hiệu, truy cập ngoài mảng), undefined behavior là gì và vì sao trình biên dịch tối ưu dựa trên nó, và cách tìm các lỗi này bằng **sanitizer** thay vì bằng may mắn.

## Đời sống của một đối tượng

Mỗi đối tượng có một **đời sống**: bắt đầu khi nó được khởi tạo xong, kết thúc khi destructor của nó bắt đầu chạy (hay khi vùng nhớ của nó được dùng lại). Vùng nhớ có thể tồn tại lâu hơn đối tượng, nhưng truy cập một đối tượng ngoài đời sống của nó là undefined behavior.

- Biến cục bộ sống tới dấu `}` đóng khối khai báo nó.
- Đối tượng tạo bằng `new` sống tới `delete`.
- Một **đối tượng tạm** (temporary), như kết quả `a + b` của hai `std::string`, sống tới **cuối biểu thức đầy đủ** chứa nó, tức tới dấu `;`.
- Ngoại lệ: gắn một temporary trực tiếp vào một tham chiếu `const T&` (hay `T&&`) cục bộ thì đời sống của nó được **kéo dài** bằng đời sống của tham chiếu. Quy tắc này **không** đi xuyên qua lời gọi hàm: một hàm nhận `const std::string&` rồi trả nó về không kéo dài được gì.

Các phần tử bên trong một container sống tới khi chúng bị xóa, hay tới khi container **di chuyển** chúng sang vùng nhớ khác.

:::question lifetime-extension

## Con trỏ lơ lửng

Một con trỏ hay tham chiếu **lơ lửng** (dangling) trỏ vào một đối tượng đã hết đời sống. Đọc qua nó có thể trả về giá trị cũ (vùng nhớ chưa bị ghi đè), giá trị rác, hay làm chương trình crash, tùy vận may.

```cpp
const std::string& name() {
    std::string s = "llama";
    return s;                       // s dies here: the caller gets a dangling reference
}

std::string_view first_word(const std::string& text);
std::string_view w = first_word(std::string("hello world"));  // the temporary dies at the ';'
std::printf("%.*s\n", int(w.size()), w.data());               // reads a destroyed string
```

`std::string_view` và `std::span` là hai nguồn lơ lửng phổ biến nhất trong C++ hiện đại, vì chúng trông như giá trị nhưng thật ra là **một con trỏ và một độ dài**, không sở hữu gì. Quy tắc: một view không bao giờ được sống lâu hơn thứ nó nhìn vào. Trả về `std::string_view` chỉ an toàn khi nó trỏ vào thứ mà người gọi đã sở hữu (ví dụ một hàm tách từ trả về các view vào chính chuỗi `text` mà người gọi truyền vào và còn giữ), không bao giờ vào một biến cục bộ của hàm.

Một biến thể tinh vi hơn: một lambda **bắt theo tham chiếu** (`[&]`) một biến cục bộ, rồi được lưu lại (vào một hàng đợi việc, một callback) và gọi sau khi hàm đã trả về. Mục 1.4 quay lại chuyện này khi bàn về luồng.

:::question dangling-sources

## Iterator, con trỏ và tham chiếu bị vô hiệu

Một container có thể **di chuyển** các phần tử của nó. Khi đó mọi con trỏ, tham chiếu và iterator trỏ vào vị trí cũ bị **vô hiệu** (invalidated): chúng trở thành con trỏ lơ lửng, dù phần tử vẫn còn (ở chỗ khác).

`std::vector` là trường hợp hay gặp nhất. Khi `push_back` vượt quá `capacity()`, nó xin một vùng lớn hơn (thường gấp đôi, bài khấu hao ở mục 1.1), chuyển mọi phần tử sang, rồi trả vùng cũ. Đo trong container Lab: 1000 lần `push_back` lên một vector rỗng làm vùng nhớ đổi chỗ 11 lần. Mỗi lần như vậy, mọi `&v[i]` và `v.begin()` lấy trước đó đều chết.

:::question growth-moves

```cpp
std::vector<Request> queue = load();
Request& first = queue.front();
queue.push_back(make_request());     // may reallocate
first.priority = 0;                  // writes into freed memory
```

Quy tắc vô hiệu hóa của các container chuẩn khác nhau, và đáng thuộc:

| Container | Thao tác | Con trỏ/tham chiếu tới phần tử | Iterator |
|---|---|---|---|
| `vector` | `push_back`, `insert` khi vượt capacity | vô hiệu tất cả | vô hiệu tất cả |
| `vector` | `insert`/`erase` không cấp phát lại | vô hiệu từ vị trí đó về sau | như vậy |
| `deque` | `push_back`/`push_front` | **còn hiệu lực** | vô hiệu tất cả |
| `deque` | `insert`/`erase` ở giữa | vô hiệu tất cả | vô hiệu tất cả |
| `unordered_map` | chèn gây rehash | **còn hiệu lực** (các nút không di chuyển) | vô hiệu tất cả |
| `map`, `set`, `list` | chèn | còn hiệu lực | còn hiệu lực |
| `list`, `map`, `set`, `unordered_*` | `erase` một phần tử | chỉ vô hiệu phần tử bị xóa | như vậy |

Hệ quả thực tế: giữ **chỉ số** thay vì con trỏ vào một vector đang lớn lên, hay `reserve()` đủ chỗ trước, hay dùng một container có địa chỉ ổn định (`deque` nếu chỉ thêm ở hai đầu, `unordered_map`, `list`, mảng các `unique_ptr`). Lưu ý cả `push_back` không cấp phát lại vẫn làm `end()` cũ mất hiệu lực. Vòng lặp `for (auto& x : v)` mà bên trong `push_back` vào chính `v` là lỗi kinh điển; xóa phần tử trong lúc duyệt phải dùng giá trị trả về của `erase` (hay `std::erase_if` của C++20).

:::question invalidation

## Undefined behavior

Chuẩn C++ chia các chương trình sai thành nhiều loại. **Undefined behavior** (UB) là loại nặng nhất: chuẩn không đặt ra yêu cầu nào cho cả chương trình, kể cả những phần chạy **trước** chỗ có lỗi. Các loại UB hay gặp:

| UB | Ví dụ |
|---|---|
| Truy cập ngoài mảng | `v[v.size()]`, vòng lặp `<=` thay vì `<` |
| Dùng sau khi giải phóng (use-after-free) | con trỏ lơ lửng, iterator bị vô hiệu |
| Giải phóng hai lần, `delete` sai loại | `delete` một con trỏ từ `new[]` |
| Đọc biến chưa khởi tạo | `int n; total += n;` (C++26 đổi thành *erroneous behavior*, nhưng vẫn là lỗi) |
| Tràn số nguyên **có dấu** | `int` nhân hai số lớn |
| Dereference con trỏ null | |
| Vi phạm strict aliasing | đọc bit của một `float` qua một `int*` |
| Data race | hai luồng ghi một biến không đồng bộ (mục 1.4) |

Tràn số nguyên **không dấu** thì **không** phải UB: nó được định nghĩa là quay vòng theo modulo $2^n$. Đó là lý do phép kiểm tra trong arena ở bài trước phải được viết cẩn thận: một tổng `size_t` tràn không làm chương trình chết, nó lặng lẽ cho ra một số nhỏ.

**Vì sao UB không chỉ là "giá trị rác".** Trình biên dịch được phép **giả định UB không xảy ra** và tối ưu dựa trên giả định đó. Vì tràn `int` là UB, `x + 1 > x` với `x` là `int` được rút gọn thành `true`; một vòng lặp `for (int i = 0; i <= n; ++i)` được coi là chắc chắn kết thúc. Một phép đọc qua con trỏ `p` ở dòng trên cho phép trình biên dịch bỏ phép kiểm tra `if (p == nullptr)` ở dòng dưới. Kết quả là UB có thể làm biến mất cả code xung quanh nó, và chương trình đổi hành vi khi đổi mức tối ưu.

Một ví dụ có thật từ việc viết bài tập của bài này: hàm `padded_slots` nhân hai `int` (tràn khi tích vượt $2^{31} - 1$) rồi trả về `int64_t`. Khi test so sánh **trực tiếp** kết quả với $2{,}8 \cdot 10^9$, GCC ở `-O2` nhận ra một tích `int` không bao giờ bằng số đó, rút gọn cả phép so sánh thành `false`, và phép nhân cùng phép kiểm tra tràn của UBSan biến mất theo. Test chỉ thấy "sai giá trị", không thấy "tràn số". Lưu kết quả vào một biến `volatile` trước khi so sánh thì UBSan báo đúng lỗi.

**Đọc bit của một kiểu khác cho đúng.** Muốn xem các bit của một `float` (bài định dạng số, mục 2.6, làm điều này rất nhiều), đừng ép con trỏ `reinterpret_cast<std::uint32_t*>(&f)`: đó là vi phạm strict aliasing. Dùng `std::bit_cast<std::uint32_t>(f)` (C++20) hay `std::memcpy` sang một biến `uint32_t`; cả hai đều được định nghĩa rõ và trình biên dịch tối ưu chúng thành một lệnh.

:::question ub-or-not

:::question ub-optimization

## Tìm lỗi bằng công cụ

Đọc code kỹ không đủ: các lỗi này phụ thuộc thời điểm, dữ liệu và vận may. Ba lớp công cụ, từ rẻ tới đắt:

**Cảnh báo của trình biên dịch.** `-Wall -Wextra` bắt được trả về tham chiếu tới biến cục bộ, biến chưa khởi tạo trong nhiều trường hợp, so sánh có dấu với không dấu. Nên bật luôn, và coi cảnh báo như lỗi (`-Werror`) trong CI.

**Kiểm tra trong thư viện chuẩn.** `v.at(i)` kiểm tra chỉ số và ném `std::out_of_range`; `v[i]` thì không. Biên dịch với `-D_GLIBCXX_ASSERTIONS` bật kiểm tra chỉ số cho `operator[]` và nhiều điều kiện khác của libstdc++ với chi phí nhỏ.

**Sanitizer**: trình biên dịch chèn thêm code kiểm tra vào chương trình.

- **AddressSanitizer** (`-fsanitize=address`, ASan): giữ một vùng **shadow memory** đánh dấu byte nào đang hợp lệ, đặt **vùng đệm độc** (redzone) quanh mỗi khối cấp phát, và giữ các khối vừa giải phóng trong một **hàng cách ly** (quarantine) thay vì cho dùng lại ngay. Nhờ đó nó bắt được truy cập ngoài mảng trên heap, stack và biến toàn cục, use-after-free, double free, use-after-return (khi bật `detect_stack_use_after_return`). Báo cáo có loại lỗi, stack trace của chỗ truy cập, chỗ cấp phát và chỗ giải phóng. Một lỗ hổng cần biết: `v[v.size()]` khi `size() < capacity()` đọc vào phần dự trữ vẫn thuộc khối cấp phát, không có redzone, nên ASan **không** thấy; bật thêm `-D_GLIBCXX_SANITIZE_VECTOR` (libstdc++ đánh dấu phần dự trữ cho ASan) hay `-D_GLIBCXX_ASSERTIONS` (kiểm tra chỉ số của `operator[]`) để bắt nó.
- **LeakSanitizer** (đi kèm ASan trên Linux): khi chương trình kết thúc, tìm các khối heap không còn con trỏ nào trỏ tới.
- **UndefinedBehaviorSanitizer** (`-fsanitize=undefined`, UBSan): tràn số có dấu, dịch bit quá độ rộng, dereference null, truy cập lệch căn lề, chia cho 0, và nhiều loại khác. Mặc định UBSan in lỗi rồi chạy tiếp; `-fno-sanitize-recover=all` làm nó dừng ngay.
- **ThreadSanitizer** (`-fsanitize=thread`) tìm data race (mục 1.4); **MemorySanitizer** (chỉ Clang) tìm đọc bộ nhớ chưa khởi tạo.

Đo trong container Lab, ASan làm sắp xếp 5 triệu số chậm 1,3 lần, tạo một triệu chuỗi chậm 2,8 lần, nhưng một triệu lần chèn vào `unordered_map` (một cấp phát nhỏ mỗi nút mới) chậm tới 40 lần; UBSan một mình chậm 1,9 tới 2,7 lần. **Valgrind** (memcheck) không cần biên dịch lại, chạy chương trình trên một CPU giả lập: cùng các phép đo đó chậm 6 tới 33 lần. Vì vậy sanitizer được bật trong các bản build test và CI, không phải bản phát hành. PyTorch có các job CI build với ASan và UBSan; với code CUDA, `compute-sanitizer` đóng vai trò tương tự cho bộ nhớ GPU.

**Đọc một báo cáo ASan.** Dòng đầu cho loại lỗi (`heap-use-after-free`, `heap-buffer-overflow`, `stack-use-after-return`), rồi một stack trace của phép đọc hay ghi sai, rồi "freed by thread T0 here" (ai đã giải phóng) và "previously allocated by" (ai đã cấp phát). Biên dịch với `-g` để có tên file và số dòng, `-fno-omit-frame-pointer` để stack trace đầy đủ. Lỗi nằm ở **khoảng giữa** chỗ giải phóng và chỗ dùng: một ai đó giữ một con trỏ lâu hơn đời sống của thứ nó trỏ tới.

:::question sanitizer-choice

## Bài tập

`batch.hpp` biến văn bản thành một batch token id có padding và chứa bốn lỗi: một view lơ lửng, một con trỏ bị vô hiệu khi vector lớn lên, một lần đọc ngoài mảng, và một phép tràn số có dấu. Biên dịch thường, nó có thể in ra kết quả đúng. Test và chương trình được biên dịch với ASan và UBSan; mỗi test chạy trong một tiến trình con riêng, nên mỗi lỗi hiện ra thành đúng một báo cáo.

:::exercise debug-memory-bugs

## Tóm tắt

- Mỗi đối tượng có một đời sống; temporary chết ở cuối biểu thức đầy đủ, trừ khi gắn trực tiếp vào một tham chiếu `const` cục bộ.
- Con trỏ, tham chiếu, `string_view`, `span` và lambda bắt `[&]` không được sống lâu hơn thứ chúng trỏ tới.
- Container di chuyển phần tử của nó: `vector` vô hiệu mọi con trỏ khi cấp phát lại; giữ chỉ số, `reserve`, hay dùng container có địa chỉ ổn định.
- Undefined behavior không có yêu cầu nào; trình biên dịch tối ưu dựa trên giả định nó không xảy ra, nên UB có thể làm biến mất cả code xung quanh. Tràn không dấu thì được định nghĩa; dùng `std::bit_cast` thay vì ép con trỏ.
- Bật cảnh báo, kiểm tra của thư viện chuẩn, và chạy test dưới ASan, UBSan (và TSan cho code đa luồng) trong CI.
