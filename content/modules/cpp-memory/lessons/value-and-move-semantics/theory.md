# Value và move semantics

C++ mặc định là ngôn ngữ **giá trị**: `b = a` sao chép cả đối tượng, không sao chép một tham chiếu như Python. Với một `int` thì không sao; với một tensor 4096 × 4096 thì đó là 64 MiB bị sao chép mà người viết có thể không hề để ý. C++11 thêm **move semantics**: một cách nói "tôi không cần đối tượng này nữa, lấy luôn tài nguyên của nó". Bài này dạy value category (lvalue, rvalue), `std::move` thật ra làm gì, năm hàm đặc biệt và các quy tắc rule of zero, three, five, vì sao move constructor phải `noexcept`, copy elision, cách nhận tham số, và trạng thái của một đối tượng sau khi bị move. Bài tập là viết tay năm hàm đó cho một `Tensor` sở hữu buffer.

## Sao chép một giá trị

```cpp
std::vector<float> a(16'777'216);   // 64 MiB
std::vector<float> b = a;           // a second 64 MiB buffer and a copy of every byte
b[0] = 1.0f;                        // a is unchanged
```

Đây là **ngữ nghĩa giá trị** (value semantics): mỗi biến là một đối tượng độc lập, sửa cái này không ảnh hưởng cái kia. Nó làm code dễ suy luận (không có aliasing bất ngờ, không cần đếm tham chiếu) nhưng mỗi bản sao tốn một lần cấp phát và một lần chép toàn bộ dữ liệu. Python và PyTorch thì ngược lại: `b = a` chỉ thêm một tên cho cùng một tensor, muốn bản sao thật phải gọi `a.clone()`.

Nhiều bản sao trong C++ là **thừa**: đối tượng nguồn sắp bị hủy ngay sau đó (một giá trị trả về, một temporary, một biến cục bộ ở dòng cuối cùng nó được dùng). Sao chép 64 MiB rồi giải phóng bản gốc là phí; chỉ cần chuyển con trỏ tới buffer. Đó là việc của move.

## Value category và `std::move`

Mỗi biểu thức C++ có một **value category**. Hai loại cần biết:

- **lvalue**: có tên, có địa chỉ, sống tiếp sau biểu thức: `a`, `v[3]`, `*p`.
- **rvalue**: một giá trị tạm, sắp chết: `a + b`, `make_tensor()`, `Tensor(2, 3)`, một literal số như `42` (literal chuỗi `"abc"` thì là lvalue).

Một **rvalue reference** `T&&` chỉ gắn được vào rvalue. Nạp chồng hàm theo `const T&` và `T&&` cho phép chọn hành vi: nếu đối số là rvalue, hàm được phép "cướp" tài nguyên của nó vì không ai còn dùng nó nữa.

```cpp
void push(const Tensor& t);   // called with an lvalue: must copy
void push(Tensor&& t);        // called with an rvalue: may steal t's buffer
```

`std::move(x)` **không di chuyển gì cả**. Nó chỉ là một phép ép kiểu `static_cast<T&&>(x)`: biến một lvalue thành một rvalue (chính xác hơn là xvalue, "sắp hết hạn"), để nạp chồng nhận `T&&` được chọn. Việc di chuyển thật sự là của move constructor hay move assignment được gọi sau đó. Nếu kiểu không có move constructor, `std::move` rơi về copy, không báo lỗi gì.

Hai hệ quả hay bị quên:

- Một biến có kiểu `T&&` mà **có tên** là một lvalue. Bên trong `push(Tensor&& t)`, muốn chuyển `t` đi tiếp phải viết `std::move(t)` lần nữa.
- `std::move` một đối tượng `const` không di chuyển được: `const T&&` không gắn vào move constructor (nhận `T&&`), nên nó sao chép.

:::question value-category

## Năm hàm đặc biệt

Một lớp có năm hàm quyết định đời sống và việc sao chép của nó: destructor, copy constructor, copy assignment, move constructor, move assignment. Trình biên dịch tự sinh chúng khi cần, theo quy tắc: mỗi thành viên được hủy, sao chép hay di chuyển theo cách của chính nó.

**Rule of zero.** Nếu mọi thành viên đã là kiểu RAII đúng (`std::vector`, `std::string`, `std::unique_ptr`), các hàm sinh tự động đã đúng: đừng viết gì cả. Đây là mặc định cho gần như mọi lớp.

```cpp
struct Layer {                  // rule of zero: copy, move and destruction are all correct
    std::string name;
    std::vector<float> weights;
    std::unique_ptr<Optimizer> state;   // makes Layer move-only, which is also correct
};
```

**Rule of three / five.** Một lớp tự quản lý trực tiếp một tài nguyên (một con trỏ thô tới buffer, một file descriptor, một handle CUDA) phải viết destructor. Và nếu nó viết destructor, các hàm sao chép tự sinh gần như chắc chắn sai: chúng sao chép con trỏ, không sao chép buffer, nên hai đối tượng cùng giải phóng một buffer (double free). Quy tắc là: viết một trong ba (destructor, copy constructor, copy assignment) thì phải viết cả ba; thêm hai hàm move thì là năm.

Quy tắc sinh tự động mà trình biên dịch dùng, và vì sao nó dễ gây bất ngờ:

| Bạn khai báo | Copy tự sinh | Move tự sinh |
|---|---|---|
| không gì cả | có | có |
| destructor | có (đã lỗi thời, nhưng vẫn sinh) | **không** (move rơi về copy) |
| copy constructor hay copy assignment | phần còn lại có | **không** |
| move constructor hay move assignment | **bị xóa** | phần còn lại không |

Dòng thứ hai là cái bẫy: thêm một destructor chỉ để ghi log là lặng lẽ biến mọi move của lớp thành copy. Cách an toàn: hoặc không khai báo hàm nào (rule of zero), hoặc khai báo cả năm, dùng `= default` hay `= delete` cho những hàm không cần viết tay.

Cách thực tế nhất để có rule of five đúng là gom tài nguyên vào **một** lớp nhỏ chỉ làm việc đó (như `Tensor` của bài tập, hay `unique_ptr` với deleter), rồi mọi lớp khác dùng nó theo rule of zero.

:::question special-members

## Viết move và copy cho đúng

**Move constructor** lấy tài nguyên và để lại nguồn ở một trạng thái hợp lệ, thường là rỗng. `std::exchange` làm điều này gọn:

```cpp
Tensor(Tensor&& other) noexcept
    : rows_(std::exchange(other.rows_, 0)),
      cols_(std::exchange(other.cols_, 0)),
      data_(std::exchange(other.data_, nullptr)) {}
```

Quên đặt `other.data_ = nullptr` là một double free: destructor của nguồn sẽ giải phóng buffer mà đích vừa lấy.

**Copy assignment** có ba cái bẫy: phải giải phóng buffer cũ (không thì rò rỉ), phải an toàn khi gán cho chính nó (`a = a`), và phải an toàn khi cấp phát ném ngoại lệ. Cách viết ngây thơ "giải phóng cũ, cấp phát mới, chép" sai cả hai cái sau: với `a = a`, `other.data_` chính là `data_`, nên sau khi cấp phát nó chép buffer mới chưa khởi tạo lên chính nó và dữ liệu cũ mất hẳn; còn nếu cấp phát ném thì đối tượng còn giữ một con trỏ đã giải phóng, rồi destructor giải phóng nó lần nữa. Kỹ thuật **copy-and-swap** tránh cả ba:

```cpp
Tensor& operator=(const Tensor& other) {
    if (this != &other) {
        Tensor copy(other);   // may throw: *this is not touched yet
        swap(copy);           // noexcept
    }                         // copy's destructor frees the old buffer
    return *this;
}

void swap(Tensor& other) noexcept {   // swaps three fields, never allocates, never throws
    std::swap(rows_, other.rows_);
    std::swap(cols_, other.cols_);
    std::swap(data_, other.data_);
}
```

**Move assignment** theo cùng ý: chuyển nguồn vào một biến tạm rồi swap; buffer cũ của đích rời đi cùng biến tạm. Kiểm tra `this != &other` làm `a = std::move(a)` vô hại (thư viện chuẩn chỉ yêu cầu tự move để lại đối tượng hợp lệ, nhưng giữ nguyên giá trị là cách lịch sự nhất).

```cpp
Tensor& operator=(Tensor&& other) noexcept {
    if (this != &other) {
        Tensor taken(std::move(other));   // other is now empty
        swap(taken);                      // taken leaves with the old buffer
    }
    return *this;
}
```

Đây là **bảo đảm mạnh**: hoặc phép gán thành công, hoặc ngoại lệ được ném và đích giữ nguyên như trước. Giá phải trả là luôn cấp phát một buffer mới, kể cả khi buffer cũ đủ lớn để dùng lại. `std::vector` chọn ngược lại: phép gán của nó dùng lại vùng nhớ cũ khi đủ chỗ và chỉ cho bảo đảm cơ bản. Cả hai đều hợp lý; điều quan trọng là biết mình đang hứa gì.

:::question copy-assignment-bug

## Vì sao move phải `noexcept`

Khi `std::vector` cấp phát lại, nó phải chuyển các phần tử sang vùng mới. `push_back` hứa bảo đảm mạnh: nếu thao tác ném ngoại lệ, vector giữ nguyên như trước. Nếu nó **di chuyển** các phần tử và một move constructor ném ở giữa chừng, một nửa phần tử đã bị lấy mất khỏi vùng cũ, không quay lại được. Vì vậy vector chỉ di chuyển khi move constructor là `noexcept` (qua `std::move_if_noexcept`); nếu không và kiểu sao chép được, nó **sao chép**. Một kiểu chỉ-move (chứa `unique_ptr`) thì vẫn được move, và `push_back` mất bảo đảm mạnh.

Đo trong container Lab: 1000 lần `emplace_back` vào một vector của một kiểu chứa `std::vector<float>`, với move constructor không có `noexcept`, tốn **1023 lần sao chép** (tổng các lần cấp phát lại 1 + 2 + 4 + ... + 512) và 0 lần move. Chỉ thêm `noexcept`: **0 lần sao chép**, 1023 lần move. Với các tensor lớn, đó là khác biệt giữa chuyển con trỏ và chép hàng gigabyte.

Quy tắc: move constructor và move assignment, cùng `swap` và destructor, nên là `noexcept`. Các hàm tự sinh tự là `noexcept` nếu mọi thành viên của nó như vậy. Kiểm tra bằng `static_assert(std::is_nothrow_move_constructible_v<T>)`.

:::question noexcept-growth

## Copy elision và trả về theo giá trị

Trả về một đối tượng lớn theo giá trị không tốn bản sao nào:

```cpp
Tensor make_mask(std::size_t n) {
    Tensor mask(n, n, 0.0f);
    // ... fill ...
    return mask;         // NRVO: mask is built directly in the caller's storage
}
Tensor m = make_mask(4096);        // no copy, no move
```

Từ C++17, khi trả về một **prvalue** (`return Tensor(n, n);`), việc tạo trực tiếp vào chỗ của người gọi là **bắt buộc** (guaranteed copy elision): không copy hay move constructor nào được gọi, thậm chí kiểu không cần có chúng. Khi trả về một **biến cục bộ có tên** (NRVO, như trên), elision là tùy chọn nhưng mọi trình biên dịch lớn đều làm; nếu không làm được, biến cục bộ được tự động coi là rvalue: **move** nếu kiểu có move constructor, còn không thì vẫn copy (như lớp chỉ khai báo destructor ở trên). Đo trong container Lab: trả về một biến cục bộ tốn 0 copy, 0 move; tắt elision bằng `-fno-elide-constructors` thì tốn 1 move, vẫn 0 copy.

Hệ quả: **đừng** viết `return std::move(local);`. Nó biến biểu thức thành một xvalue, chặn NRVO, và bắt buộc một lần move (GCC cảnh báo với `-Wpessimizing-move`). Và đừng trả về qua tham số ra (`void make(Tensor& out)`) chỉ vì sợ sao chép.

## Nhận tham số thế nào

| Hàm làm gì với đối số | Nhận | Gọi với lvalue | Gọi với rvalue |
|---|---|---|---|
| chỉ đọc | `const T&` | không copy | không copy |
| sửa đối số của người gọi | `T&` | | |
| giữ lại một bản (lưu vào thành viên) | `T` theo giá trị rồi `std::move` vào chỗ lưu | 1 copy + 1 move | 2 move |
| kiểu rẻ để sao chép (`int`, `span`, `string_view`) | `T` theo giá trị | | |

Dòng thứ ba là mẫu **sink parameter**: `void set_name(std::string name) { name_ = std::move(name); }`. Một hàm thay cho hai nạp chồng `const std::string&` và `std::string&&`, đổi lại thêm một lần move rẻ. Code generic nhận "mọi thứ" dùng **forwarding reference** `template <class U> void f(U&& x)` cùng `std::forward<U>(x)` để giữ nguyên value category; đó là cách `emplace_back` chuyển đối số thẳng tới constructor của phần tử mà không tạo bản tạm.

:::question parameter-passing

## Sau khi bị move

Chuẩn chỉ yêu cầu một đối tượng thư viện chuẩn bị move ở trạng thái **hợp lệ nhưng không xác định**: bạn được hủy nó, gán giá trị mới cho nó, gọi các hàm không có điều kiện tiên quyết (`size()`, `clear()`, `empty()`), nhưng không được dựa vào giá trị của nó. Trong thực tế, `std::vector` và `std::string` dài bị move thường để lại rỗng (đo được: một chuỗi dài bị move còn kích thước 0), nhưng đừng viết code dựa vào điều đó. Lớp của bạn nên ghi rõ trạng thái sau move; `Tensor` trong bài tập hứa 0 × 0, không có buffer.

Hai chi tiết đáng biết:

- **Small string optimization (SSO).** Trong libstdc++, `sizeof(std::string)` là 32 byte và một chuỗi rỗng đã có capacity 15: chuỗi tới 15 ký tự nằm ngay trong đối tượng, không cấp phát heap. Move một chuỗi ngắn vì vậy phải chép các ký tự, không rẻ hơn copy. Các token và tên ngắn trong tokenizer hưởng lợi rất nhiều từ SSO.
- Tool phân tích tĩnh (clang-tidy `bugprone-use-after-move`) bắt được phần lớn các lần dùng biến sau khi đã `std::move` nó.

:::question moved-from

## Bài tập

Bạn sẽ viết copy constructor, move constructor, copy assignment và move assignment cho `Tensor`. Test đếm từng lần cấp phát và từng buffer còn sống, gán một tensor cho chính nó, ép cấp phát thất bại giữa phép gán, và kiểm tra rằng `std::vector<Tensor>` di chuyển phần tử khi lớn lên. Một con trỏ bị sao chép nông hay quên đặt về `nullptr` sẽ hiện ra thành một báo cáo double free của AddressSanitizer.

:::exercise tensor-rule-of-five

## Tóm tắt

- C++ sao chép giá trị theo mặc định; move chuyển tài nguyên khỏi một đối tượng sắp hết hạn thay vì chép nó.
- `std::move` chỉ là một phép ép kiểu sang rvalue; move thật sự do move constructor hay move assignment làm. Một tham số `T&&` có tên là lvalue.
- Rule of zero là mặc định; một lớp tự quản lý tài nguyên viết cả năm hàm đặc biệt. Khai báo destructor làm mất move tự sinh.
- Copy-and-swap cho bảo đảm mạnh và an toàn khi tự gán; move phải để nguồn ở trạng thái hợp lệ và phải `noexcept`, không thì `vector` sao chép khi lớn lên.
- Trả về theo giá trị (elision bắt buộc với prvalue, NRVO với biến có tên), không `return std::move(local)`. Nhận `const T&` để đọc, `T` theo giá trị để giữ lại.
