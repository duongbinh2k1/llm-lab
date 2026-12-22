# RAII và smart pointer

Hai bài trước cho thấy quản lý bộ nhớ bằng tay khó tới mức nào: mỗi `new` cần đúng một `delete`, ở đúng thời điểm, trên mọi đường đi của chương trình, kể cả khi có ngoại lệ. Và bộ nhớ không phải tài nguyên duy nhất: file, socket, khóa (mutex), luồng, vùng nhớ GPU, CUDA stream, kết nối cơ sở dữ liệu đều phải được trả. C++ giải bài toán này bằng một ý tưởng duy nhất, **RAII**: gắn mỗi tài nguyên với đời sống của một đối tượng, để destructor trả nó. Bài này dạy RAII, destructor và quá trình tháo stack khi có ngoại lệ, ba smart pointer của thư viện chuẩn (`unique_ptr`, `shared_ptr`, `weak_ptr`) với chi phí đo được của chúng, và cách diễn đạt **quyền sở hữu** trong một API. Bài tập là một buffer pool kiểu caching allocator của PyTorch.

## Destructor và RAII

Destructor `~T()` của một đối tượng chạy **tự động** và **chắc chắn** khi đời sống của nó kết thúc: biến cục bộ ra khỏi khối, phần tử bị xóa khỏi container, đối tượng chứa nó bị hủy. Các thành viên bị hủy theo thứ tự **ngược** với thứ tự khai báo, sau thân destructor.

**RAII** (Resource Acquisition Is Initialization, "lấy tài nguyên là khởi tạo") là quy ước: constructor lấy tài nguyên, destructor trả nó, và tài nguyên không bao giờ tồn tại mà không có một đối tượng sở hữu. Thư viện chuẩn đầy những kiểu RAII:

| Kiểu | Tài nguyên | Destructor làm gì |
|---|---|---|
| `std::vector`, `std::string` | vùng nhớ heap | giải phóng |
| `std::unique_ptr<T>` | một đối tượng trên heap | `delete` |
| `std::fstream` | file | đóng file |
| `std::lock_guard`, `std::unique_lock` | một mutex đang khóa | mở khóa |
| `std::jthread` (C++20) | một luồng | yêu cầu dừng rồi chờ nó kết thúc |

Ví dụ ở tầng Python mà bạn đã dùng: `with open(...) as f:` và `with torch.no_grad():` là RAII của Python, chỉ khác là phải viết `with` tường minh. Trong C++, mọi biến cục bộ đều là một khối `with`.

## Ngoại lệ và tháo stack

Khi một ngoại lệ được ném, runtime **tháo stack** (stack unwinding): rời từng khung hàm từ chỗ ném tới chỗ bắt, và gọi destructor của mọi đối tượng cục bộ đã khởi tạo xong trên đường đi. Đó là lý do RAII làm code **an toàn ngoại lệ** mà không cần `try`/`catch` ở mọi nơi:

```cpp
void serve(BufferPool& pool, const Request& request) {
    auto activations = pool.acquire();   // returned by its destructor
    auto logits = pool.acquire();        // returned by its destructor
    run_model(request, activations.get(), logits.get());   // may throw
}                                         // both buffers go back on every path, throw or not
```

Viết bằng con trỏ thô, mỗi lệnh có thể ném sẽ cần một nhánh dọn dẹp riêng, và nhánh nào bị quên là một rò rỉ. Chương trình chạy của bài tập có một trong bảy request ném ngoại lệ giữa chừng; sau 1000 request, pool vẫn chỉ cần đúng hai khối.

Ba quy tắc đi kèm:

- **Destructor không được ném ngoại lệ.** Chúng mặc định là `noexcept`, nên bất kỳ ngoại lệ nào thoát ra khỏi một destructor đều làm chương trình gọi `std::terminate`; kể cả một destructor khai báo `noexcept(false)`, ném trong lúc đang tháo stack vì một ngoại lệ khác cũng dẫn tới `std::terminate`. Một destructor mà việc dọn dẹp có thể thất bại (đóng file và flush dữ liệu) nên nuốt lỗi, hay ghi log, và cung cấp một hàm `close()` tường minh cho ai muốn biết lỗi.
- **Constructor ném ngoại lệ thì destructor không chạy**, nhưng các thành viên đã khởi tạo xong vẫn được hủy. Nên một lớp giữ hai tài nguyên nên giữ chúng qua hai thành viên RAII, không qua hai con trỏ thô.
- Ba mức **bảo đảm an toàn ngoại lệ**: *cơ bản* (không rò rỉ, đối tượng còn hợp lệ), *mạnh* (thao tác thất bại thì trạng thái như chưa làm gì), *không ném* (`noexcept`). Bài sau dùng chúng khi viết phép gán.

:::question unwinding-order

## `std::unique_ptr`: một chủ sở hữu

`std::unique_ptr<T>` sở hữu **duy nhất** một đối tượng trên heap và `delete` nó trong destructor. Nó **không sao chép được** (hai chủ sở hữu sẽ `delete` hai lần), chỉ **di chuyển** được: `std::move` chuyển quyền sở hữu và để lại nguồn rỗng.

```cpp
auto layer = std::make_unique<Linear>(4096, 4096);   // preferred over new
std::vector<std::unique_ptr<Layer>> model;
model.push_back(std::move(layer));                    // layer is now empty
auto weights = std::make_unique<float[]>(n);          // array form: delete[], values zeroed
auto scratch = std::make_unique_for_overwrite<float[]>(n);   // C++20: no zeroing, for buffers about to be filled
```

`unique_ptr` **gần như không tốn gì thêm** so với con trỏ thô: đo trong container Lab, `sizeof(std::unique_ptr<T>)` là 8 byte, đúng bằng một con trỏ, và mọi thao tác được inline (chi phí nhỏ duy nhất: truyền một `unique_ptr` theo giá trị qua ranh giới hàm không inline đi qua bộ nhớ thay vì thanh ghi, vì nó có destructor). Vì vậy nó nên là mặc định cho mọi đối tượng sở hữu trên heap.

**Deleter tự viết.** Tham số thứ hai là cách hủy. Một kiểu deleter không có trạng thái (một struct có `operator()`) không làm `unique_ptr` lớn thêm; một con trỏ hàm làm nó thành 16 byte; một deleter có trạng thái thêm đúng kích thước trạng thái đó. Deleter là cách bọc mọi tài nguyên kiểu C vào RAII:

```cpp
struct FileCloser {
    void operator()(std::FILE* f) const noexcept { std::fclose(f); }
};
std::unique_ptr<std::FILE, FileCloser> log(std::fopen("run.log", "w"));

struct CudaFree {
    void operator()(void* p) const noexcept { cudaFree(p); }
};
```

Deleter cũng không bắt buộc phải **giải phóng**: deleter của bài tập đưa khối về pool. Cùng một kiểu `unique_ptr`, người dùng không cần biết khối đến từ đâu.

:::question unique-ptr-size

## `std::shared_ptr`: nhiều chủ sở hữu

Khi một đối tượng thật sự có nhiều chủ sở hữu và không ai biết ai dùng nó cuối cùng, `std::shared_ptr<T>` đếm số chủ: mỗi bản sao tăng **bộ đếm tham chiếu**, mỗi bản bị hủy giảm nó, bản cuối cùng `delete` đối tượng. Ví dụ: các tensor view trong PyTorch cùng giữ một `Storage`; vùng nhớ chỉ được trả khi view cuối cùng bị hủy (PyTorch dùng `c10::intrusive_ptr`, bộ đếm nằm ngay trong đối tượng, cùng ý tưởng mà `make_shared` xấp xỉ). Các khối KV cache dùng chung tiền tố (prefix caching, mục 18.1) cũng đếm tham chiếu theo cách tương tự.

Bộ đếm nằm trong một **khối điều khiển** (control block) riêng, cùng với deleter và bộ đếm của `weak_ptr`. Một `shared_ptr` vì thế rộng 16 byte (con trỏ tới đối tượng và con trỏ tới khối điều khiển). Chi phí đo được:

- `std::shared_ptr<T>(new T)` tốn **hai** lần cấp phát (đối tượng, khối điều khiển); `std::make_shared<T>()` tốn **một**, đặt cả hai cạnh nhau. Mặc định dùng `make_shared`; trừ khi cần deleter riêng (`make_shared` không nhận deleter), hay đối tượng lớn mà `weak_ptr` có thể sống lâu hơn nó: vì đối tượng và khối điều khiển chung một lần cấp phát, vùng nhớ của đối tượng chỉ được trả khi `weak_ptr` cuối cùng cũng mất.
- Bộ đếm là **atomic**, để an toàn khi nhiều luồng sao chép cùng một con trỏ. Truyền `shared_ptr` theo giá trị vào một hàm tốn khoảng 5 ns mỗi lần trên một luồng (một tăng và một giảm atomic); truyền theo `const&` gần như miễn phí. Bốn luồng cùng sao chép **một** `shared_ptr` tốn khoảng 300 ns mỗi lần, chậm 20 lần so với mỗi luồng một con trỏ riêng (15 ns), vì các lõi tranh nhau cùng một cache line chứa bộ đếm (mục 1.4). Atomic chỉ bảo vệ **bộ đếm**: đối tượng được trỏ tới không tự an toàn giữa các luồng, và nhiều luồng cùng gán vào **một** biến `shared_ptr` vẫn là data race (cần `std::atomic<std::shared_ptr<T>>` của C++20).

Quy tắc: chỉ truyền `shared_ptr` theo giá trị khi hàm thật sự **giữ lại** một chủ sở hữu (lưu vào một thành viên, một hàng đợi). Một hàm chỉ dùng đối tượng nhận `T&` hay `const T&`; nó không cần biết đối tượng được sở hữu thế nào.

### Chu trình và `std::weak_ptr`

Hai đối tượng giữ `shared_ptr` tới nhau không bao giờ được giải phóng: mỗi bên giữ bộ đếm của bên kia ở mức ít nhất 1. Đây là rò rỉ bộ nhớ mà đếm tham chiếu không tự phát hiện được (Python có thêm một bộ gom rác chu trình chính vì vậy; C++ thì không).

`std::weak_ptr<T>` **quan sát** một đối tượng mà không sở hữu nó: không tăng bộ đếm chính. Muốn dùng, gọi `lock()`, trả về một `shared_ptr` (giữ đối tượng sống trong lúc dùng) hay một con trỏ rỗng nếu đối tượng đã bị hủy. Dùng `weak_ptr` cho:

- cạnh "ngược" của một cấu trúc có cha và con (con giữ `weak_ptr` tới cha), để phá chu trình;
- **cache** và **registry**: giữ một tham chiếu tới đối tượng nếu nó còn sống mà không giữ nó sống;
- **callback** có thể chạy sau khi chủ của nó đã bị hủy: callback `lock()` trước, nếu rỗng thì không làm gì. Muốn vậy, chủ phải được quản lý bằng `shared_ptr`, và lấy `weak_ptr` tới chính nó qua `weak_from_this()` khi kế thừa `std::enable_shared_from_this<T>`. Deleter trong bài tập làm đúng điều này: nếu pool đã bị hủy, nó trả khối thẳng về allocator thay vì ghi vào một pool đã chết.

:::question shared-ptr-cost

:::question weak-ptr-use

## Quyền sở hữu trong API

Chữ ký của một hàm nên nói rõ ai sở hữu gì. Theo C++ Core Guidelines:

| Tham số | Nghĩa |
|---|---|
| `T&`, `const T&`, `T*` | chỉ dùng, không sở hữu; `T*` khi được phép là null |
| `std::span<T>`, `std::string_view` | nhìn vào một đoạn liên tiếp, không sở hữu |
| `std::unique_ptr<T>` theo giá trị | nhận quyền sở hữu (người gọi phải `std::move`) |
| `std::shared_ptr<T>` theo giá trị | trở thành một trong các chủ sở hữu |
| trả về `std::unique_ptr<T>` | trao quyền sở hữu cho người gọi (một factory) |

Một con trỏ thô trong code C++ hiện đại vì thế mang nghĩa "không sở hữu": nếu thấy `delete` trên một con trỏ thô bên ngoài một lớp RAII cấp thấp, đó là mùi code. Và **rule of zero**: một lớp mà mọi thành viên đã là RAII (`vector`, `string`, `unique_ptr`) không cần viết destructor, copy hay move: các hàm mặc định đã đúng. Bài sau bàn trường hợp ngược lại, khi chính lớp của bạn là lớp RAII cấp thấp đó.

:::question ownership-signature

## Caching allocator: RAII cho bộ nhớ GPU

`cudaMalloc` chậm hơn `malloc` nhiều bậc và `cudaFree` đồng bộ cả GPU, nên PyTorch không gọi chúng cho mỗi tensor. **Caching allocator** của nó giữ các khối đã trả trong các pool theo kích thước và cấp lại cho tensor sau; khi một tensor bị hủy (bộ đếm tham chiếu của storage về 0), khối quay về pool chứ không về driver. Hệ quả mà bạn có thể đã thấy: `nvidia-smi` báo bộ nhớ GPU vẫn bị chiếm sau khi tensor đã bị xóa, vì pool vẫn giữ nó (`torch.cuda.empty_cache()` trả các khối rảnh về driver), và `torch.cuda.memory_reserved()` lớn hơn `memory_allocated()`. Bài tập là phiên bản thu nhỏ của nó: các khối cùng kích thước, một giới hạn số khối, buffer là `unique_ptr` với deleter đưa khối về pool, và trạng thái dùng chung qua `shared_ptr`/`weak_ptr` để một buffer sống lâu hơn pool vẫn an toàn.

## Bài tập

Bạn sẽ viết `acquire`, deleter `Return` và destructor của trạng thái pool. Test đếm từng lần cấp và trả của allocator giả lập, ném ngoại lệ giữa một request, di chuyển buffer, và hủy pool trong khi vẫn còn buffer đang dùng. Mọi thứ chạy dưới AddressSanitizer; trên Linux, LeakSanitizer báo mọi khối bị rò rỉ.

:::exercise buffer-pool

## Tóm tắt

- RAII gắn mỗi tài nguyên với đời sống của một đối tượng; destructor chạy chắc chắn, kể cả khi tháo stack vì ngoại lệ, nên code an toàn ngoại lệ mà không cần dọn dẹp bằng tay.
- Destructor không ném; constructor ném thì các thành viên đã khởi tạo vẫn được hủy.
- `unique_ptr` là sở hữu duy nhất, chỉ di chuyển, gần như không tốn gì thêm; deleter tự viết bọc được mọi tài nguyên.
- `shared_ptr` đếm tham chiếu atomic trong một khối điều khiển: dùng `make_shared`, truyền theo `const&` khi không giữ lại, và cẩn thận với tranh chấp giữa các luồng.
- `weak_ptr` quan sát mà không sở hữu: phá chu trình, làm cache và callback an toàn.
- Chữ ký hàm nói rõ quyền sở hữu; con trỏ thô nghĩa là không sở hữu; rule of zero là mặc định.
