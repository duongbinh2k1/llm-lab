# Stack, heap và con trỏ

Phần lõi của mọi framework ML được viết bằng C++ (hay CUDA, là C++ chạy trên GPU): kernel của PyTorch, llama.cpp, vLLM, TensorRT-LLM, FAISS. Ở tầng đó, một tensor không phải một đối tượng Python mà là **một con trỏ tới một vùng nhớ**, kèm shape và stride; KV cache là một mảng lớn chia thành các khối; một lượt forward là hàng nghìn lần xin và trả bộ nhớ tạm. Bài này dạy mô hình bộ nhớ mà C++ dựa vào: không gian địa chỉ của một tiến trình, stack và heap, con trỏ và tham chiếu, phép tính trên con trỏ, kích thước, căn lề và padding của dữ liệu. Bài tập là một **arena allocator**, kiểu cấp phát mà các engine suy luận dùng cho bộ nhớ tạm.

Module này giả định bạn đã viết được C++ cơ bản (biến, hàm, vòng lặp, `std::vector`) như trong các bài tập C++ của mục 1.1.

## Không gian địa chỉ của một tiến trình

Mỗi tiến trình thấy một dải **địa chỉ ảo** riêng; hệ điều hành ánh xạ từng trang (4 KiB, có khi lớn hơn) sang bộ nhớ vật lý khi được dùng tới. Trong dải đó, các vùng được đặt theo một bố cục quen thuộc. Một chương trình nhỏ in địa chỉ của vài thứ, chạy trong container Lab (Linux, arm64):

| Thứ được in | Địa chỉ | Vùng |
|---|---|---|
| hàm `main` | `0xaaaacb670a80` | **text**: mã máy, chỉ đọc và thực thi |
| chuỗi hằng `"lab"` | `0xaaaacb670ee0` | **rodata**: hằng số, chỉ đọc |
| biến toàn cục | `0xaaaacb69001c` | **data/bss**: biến toàn cục và `static` |
| `new int(1)` | `0xaaaada8e42b0` | **heap**: cấp phát động |
| biến cục bộ | `0xffffe6fc4c48` | **stack** của luồng chính |

Ba vùng đầu đến từ file thực thi, cố định suốt đời tiến trình. Heap nằm phía trên chúng, cách một khoảng ngẫu nhiên, và lớn dần lên; các khối lớn (thư viện dùng chung, `mmap` file, cấp phát rất lớn) được đặt ở vùng ánh xạ riêng; stack nằm ở địa chỉ cao và lớn dần **xuống**. Bạn có thể xem bản đồ thật của một tiến trình trong `/proc/<pid>/maps` (bài Linux). Mỗi lần chạy địa chỉ khác nhau vì **ASLR** (ngẫu nhiên hóa không gian địa chỉ), một biện pháp bảo mật.

C++ phân loại đối tượng theo **thời hạn lưu trữ** (storage duration), và mỗi loại sống ở một vùng:

- **tự động** (automatic): biến cục bộ và tham số, sống tới cuối khối `{}` chứa nó, nằm trên stack;
- **tĩnh** (static): biến toàn cục, biến `static`, sống suốt chương trình, nằm ở data/bss;
- **động** (dynamic): tạo bằng `new`, sống cho tới khi `delete`, nằm trên heap;
- **luồng** (thread): biến `thread_local`, mỗi luồng một bản.

:::question address-regions

## Stack

Mỗi lần gọi hàm, chương trình đẩy một **khung** (stack frame) lên stack: địa chỉ trả về, các thanh ghi cần lưu, và chỗ cho mọi biến cục bộ của hàm. Hàm trả về thì khung bị bỏ đi. Cấp phát trên stack chỉ là trừ con trỏ stack một lượng đã biết lúc biên dịch: gần như miễn phí, và bộ nhớ vừa dùng thường còn nóng trong cache.

Đổi lại, stack có ba giới hạn:

- **Kích thước nhỏ và cố định**: mặc định 8 MiB trên Linux (`ulimit -s` in `8192`, đơn vị KiB); với glibc, luồng phụ cũng nhận mặc định đó, còn macOS cho luồng phụ 512 KiB và musl (Alpine) chỉ 128 KiB. Một mảng cục bộ `float x[4096 * 1024]` (16 MiB) hay đệ quy quá sâu làm **tràn stack** (stack overflow): tiến trình chết với segmentation fault. Không bao giờ đặt tensor lên stack.
- **Kích thước phải biết lúc biên dịch** (mảng có độ dài biến đổi không phải C++ chuẩn).
- **Đời sống gắn với hàm**: mọi thứ biến mất khi hàm trả về. Trả về con trỏ hay tham chiếu tới một biến cục bộ là trả về một địa chỉ sắp bị khung khác ghi đè: một lỗi kinh điển, chủ đề của bài sau.

## Heap

Bộ nhớ trên **heap** (free store) được xin và trả tường minh:

```cpp
int* one = new int(42);              // one int, initialised to 42
float* many = new float[1024];       // 1024 floats, uninitialised
delete one;                          // every new has exactly one delete
delete[] many;                       // every new[] has exactly one delete[]
```

`new` gọi bộ cấp phát (thường là `malloc` của thư viện C) để lấy chỗ, rồi **khởi tạo** đối tượng tại đó; `delete` hủy đối tượng rồi trả chỗ. Dùng lẫn `delete` với `new[]` là undefined behavior. Kích thước được quyết định lúc chạy và đối tượng sống bao lâu tùy chương trình: đó là lý do mọi dữ liệu lớn hay có kích thước thay đổi (tensor, `std::vector`, `std::string` dài) nằm trên heap. Khi không xin được chỗ, `new` không trả về null mà **ném** ngoại lệ `std::bad_alloc` (chỉ `new (std::nothrow)` và `malloc` trả về null); bài 4 dùng điều này khi viết phép gán an toàn ngoại lệ.

Heap có chi phí. Đo trong container Lab, một cặp `malloc` + `free` tốn khoảng 7 ns cho khối 16 hay 256 byte và 15 ns cho 4 KiB; nhỏ, nhưng một vòng lặp gọi nó hàng triệu lần thì thành đáng kể. Mỗi khối còn tốn thêm chỗ cho thông tin quản lý: trên glibc, `malloc(1)` thật ra giữ 24 byte dùng được, `malloc(25)` giữ 40. Sau nhiều lần xin và trả xen kẽ, heap bị **phân mảnh** (fragmentation): tổng chỗ trống đủ nhưng không có đoạn liên tục nào đủ lớn. (Trình biên dịch có thể bỏ hẳn một cặp `new`/`delete` khi thấy không cần, nên muốn đo phải chặn việc tối ưu đó.)

Đây là lý do các hệ thống hiệu năng cao **tự quản lý bộ nhớ** phía trên `malloc`: PyTorch giữ một **caching allocator** cho GPU (`cudaMalloc` chậm hơn `malloc` nhiều bậc và `cudaFree` đồng bộ cả GPU, nên khối đã trả được giữ lại để dùng lại; `torch.cuda.memory_reserved()` lớn hơn `memory_allocated()` chính vì thế), vLLM chia KV cache thành các khối cố định cấp từ một vùng xin sẵn (PagedAttention, mục 18.1), và llama.cpp đặt mọi tensor của một đồ thị tính toán trong một vùng nhớ xin một lần.

:::question stack-or-heap

## Con trỏ

Một **con trỏ** là một biến chứa địa chỉ. `&x` lấy địa chỉ của `x`; `*p` là đối tượng mà `p` trỏ tới.

```cpp
int x = 7;
int* p = &x;        // p holds the address of x
*p = 8;             // writes x through p
int* none = nullptr; // points nowhere; dereferencing it is undefined behavior
```

Con trỏ có **kiểu**: `int*` biết đối tượng ở đó là `int`, nên biết nó rộng 4 byte. Nhờ đó **phép tính trên con trỏ** (pointer arithmetic) tính theo **phần tử**, không theo byte: nếu `p` trỏ vào một mảng `int`, `p + 2` là phần tử thứ hai sau đó, cách 8 byte. Hiệu hai con trỏ trong cùng mảng là số phần tử giữa chúng (kiểu `std::ptrdiff_t`). `p[i]` chỉ là cách viết khác của `*(p + i)`.

Một mảng kiểu C **phân rã** (decay) thành con trỏ tới phần tử đầu khi truyền vào hàm, và mất luôn độ dài. Đó là gốc của vô số lỗi tràn mảng. C++20 có `std::span<T>`: một cặp (con trỏ, độ dài) không sở hữu dữ liệu, cách chuẩn để truyền "một đoạn liên tiếp của mảng ai đó" vào hàm.

Các luật mà phép tính trên con trỏ phải tuân theo:

- Chỉ được tính trong phạm vi một mảng, cộng thêm vị trí **ngay sau phần tử cuối** (`a + n`): con trỏ này hợp lệ để so sánh và trừ, nhưng không được đọc qua nó. Đó là `end()` của mọi container.
- Ra ngoài phạm vi đó, kể cả chỉ tính ra mà chưa đọc, là undefined behavior.
- So sánh `<` hai con trỏ thuộc hai mảng khác nhau không có nghĩa.

Một **tensor** trong PyTorch hay ggml thật ra là: một con trỏ `data` tới vùng nhớ, shape, và **stride** (bước nhảy theo số phần tử cho mỗi chiều). Phần tử $(i, j)$ của một ma trận hàng chính (row-major) nằm ở `data[i * stride0 + j * stride1]`. Một view, như `x[:, 1:]` hay `x.T`, chỉ là con trỏ khác hay stride khác trên **cùng** vùng nhớ, không sao chép gì (bài mảng và cache, mục 1.1).

:::question pointer-arithmetic

## Tham chiếu và `const`

Một **tham chiếu** `int& r = x;` là một tên khác cho `x`: phải gắn vào một đối tượng ngay khi khai báo, không gắn lại được, và không có "tham chiếu null". Truyền tham chiếu tới `const` (`const std::vector<float>& v`) là cách chuẩn để cho một hàm đọc dữ liệu lớn mà không sao chép. Dùng con trỏ khi "không có gì" là một giá trị hợp lệ (`nullptr`) hay khi cần trỏ sang chỗ khác.

`const` gắn vào thứ đứng ngay bên trái nó (hay bên phải, nếu bên trái không có gì). Đọc khai báo từ phải sang trái:

| Khai báo | Nghĩa |
|---|---|
| `const float* p` | con trỏ tới `float` hằng: không ghi qua `p` được, nhưng đổi `p` được |
| `float* const p` | con trỏ hằng tới `float`: ghi qua `p` được, nhưng không trỏ chỗ khác được |
| `const float* const p` | không đổi được cả hai |
| `float** pp` | con trỏ tới một con trỏ `float`, như một mảng các hàng |

:::question const-pointers

## Kích thước, căn lề và padding

Mỗi kiểu có một kích thước (`sizeof`) và một **yêu cầu căn lề** (`alignof`): địa chỉ của đối tượng phải là bội của số đó. Trên các máy 64 bit thông dụng, `int32_t` và `float` căn 4, `double` và con trỏ căn 8. Bộ xử lý đọc dữ liệu căn lề trong một lần truy cập; dữ liệu lệch có thể chậm hơn, và trên một số kiến trúc hay với lệnh SIMD thì không đọc được.

Để mọi thành viên của một `struct` được căn lề, trình biên dịch chèn **padding**. Thứ tự khai báo quyết định bao nhiêu:

```cpp
struct Bad  { char a; double b; char c; };   // 1 + 7 padding + 8 + 1 + 7 padding = 24 bytes
struct Good { double b; char a; char c; };   // 8 + 1 + 1 + 6 padding = 16 bytes
```

Padding ở cuối tồn tại để trong một **mảng** `Bad[n]`, phần tử thứ hai cũng được căn lề: kích thước của một struct luôn là bội của căn lề của nó. Sắp các thành viên từ lớn tới nhỏ thường cho kích thước nhỏ nhất; với một triệu bản ghi, 24 so với 16 byte là 8 MB thừa và 50% thêm băng thông bộ nhớ. Đó cũng là lý do định dạng dữ liệu cột (struct of arrays: một mảng `ids`, một mảng `logprobs`) thường thắng mảng các struct khi chỉ đọc vài trường: không có padding, và mỗi lần đọc một trường chỉ kéo vào cache đúng dữ liệu cần (bài mảng và cache).

`alignas(64)` yêu cầu căn lề lớn hơn, ví dụ để một biến đếm của mỗi luồng nằm trên một cache line riêng (tránh false sharing, mục 1.4). Vùng nhớ cho GPU thường được căn 256 byte trở lên để mỗi warp đọc trọn các đoạn bộ nhớ thẳng hàng (coalescing, mục 13.2, bài 2) và để các lệnh đọc vector 128 bit (cần căn 16 byte) luôn hợp lệ; `cudaMalloc` bảo đảm 256 byte, còn một allocator tự viết thì phải tự làm.

**Căn một địa chỉ.** Đổi con trỏ sang số nguyên bằng `reinterpret_cast<std::uintptr_t>(p)`, rồi làm tròn lên bội của $a$ (một lũy thừa của 2):

$$\text{aligned} = (x + a - 1) \mathbin{\&} \lnot(a - 1).$$

Ví dụ $x = 1000$, $a = 64$: $1063 \mathbin{\&} \lnot 63 = 1024$. Phép AND xóa 6 bit thấp, vì $a - 1 = 63$ là 6 bit 1. Lưu ý phải căn **địa chỉ**, không phải offset tính từ đầu một khối: offset 64 trong một khối bắt đầu ở địa chỉ chỉ là bội của 16 không phải là địa chỉ bội của 64.

:::question struct-size

:::question align-up

## Arena: cấp phát bằng cách tăng một con trỏ

Một **arena** (bump allocator, linear allocator) xin một khối lớn một lần, rồi cấp phát bằng cách căn vị trí hiện tại và tăng nó lên: vài phép tính số nguyên, không khóa, không thông tin quản lý cho từng khối. Nó không giải phóng từng khối; thay vào đó, `mark()` ghi lại vị trí hiện tại và `rewind(marker)` trả mọi thứ cấp sau đó cùng lúc, hay `reset()` trả tất cả.

Mẫu này hợp với những thứ có đời sống **lồng nhau** hay **theo đợt**: bộ nhớ tạm của một tầng mạng nơ-ron chỉ cần tới khi tầng đó xong, của một request chỉ cần tới khi request xong. Chương trình chạy của bài tập giả lập 24 tầng, mỗi tầng xin chỗ cho QKV, ma trận điểm attention và MLP của 512 token: cộng lại là 362 MiB, nhưng vì mỗi tầng rewind về đầu tầng, arena chỉ cần 17 MiB cùng lúc. ggml (llama.cpp) dùng đúng ý tưởng này: mọi tensor trung gian của một đồ thị nằm trong một vùng nhớ, và một bước lập kế hoạch tính trước offset của từng tensor để những tensor không sống cùng lúc dùng chung chỗ.

Arena có cái giá của nó: một đối tượng cấp giữa chừng không trả riêng được, và quên rewind thì arena đầy. Con trỏ lấy từ arena trở nên **lơ lửng** (dangling) ngay khi rewind qua nó, một dạng lỗi đời sống mà bài sau sẽ bàn kỹ.

:::warning
`allocate_array<T>` chỉ trả về **vùng nhớ thô** ép sang `T*`: không constructor nào chạy, và `rewind` không gọi destructor nào. Điều đó chỉ đúng với các kiểu tầm thường như `float`, `int` hay một struct chỉ gồm chúng (kiểu có *implicit lifetime*). Đặt một `std::string` hay `std::vector` vào arena theo cách đó là undefined behavior; với các kiểu như vậy phải dựng đối tượng bằng placement `new` (`std::construct_at(p, args...)`) và tự gọi `std::destroy_at` trước khi rewind. Arena trong các engine suy luận chỉ chứa tensor số nên không gặp vấn đề này.
:::

## Bài tập

Bạn sẽ viết `allocate`, `allocate_array` và `rewind` cho một arena. Test kiểm tra căn lề tới 4096 byte trên các khối mà địa chỉ đầu chỉ căn 16, không có hai khối chồng nhau, dùng đúng tới byte cuối, không tràn số trong phép kiểm tra sức chứa, và các marker. Mọi thứ được biên dịch với AddressSanitizer và UndefinedBehaviorSanitizer, công cụ mà bài sau giới thiệu.

:::exercise arena-allocator

## Tóm tắt

- Một tiến trình có các vùng text, rodata, data/bss, heap, mmap và stack; thời hạn lưu trữ (tự động, tĩnh, động, luồng) quyết định đối tượng sống ở đâu và bao lâu.
- Stack nhanh nhưng nhỏ (8 MiB) và gắn với đời sống của hàm; heap linh hoạt nhưng mỗi lần cấp có chi phí, có phần thừa và gây phân mảnh. Hệ thống hiệu năng cao xây allocator riêng phía trên.
- Con trỏ có kiểu; phép tính trên con trỏ tính theo phần tử và chỉ hợp lệ trong một mảng cộng vị trí ngay sau cuối. Tensor là con trỏ cộng shape và stride.
- Tham chiếu là tên khác, không null, không gắn lại; đọc `const` từ phải sang trái.
- `alignof`, padding và thứ tự thành viên quyết định kích thước struct; căn địa chỉ bằng `(x + a - 1) & ~(a - 1)`.
- Arena cấp phát bằng cách tăng một con trỏ và giải phóng theo đợt: hợp với bộ nhớ tạm của từng tầng hay từng request.
