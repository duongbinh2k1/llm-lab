# Mảng và bộ nhớ đệm

Hai vòng lặp cùng cộng 16,7 triệu số thực trong cùng một ma trận, cùng $\Theta(n^2)$ phép cộng. Một vòng xong trong 33 ms, vòng kia 68 ms. Hai hàm nhân ma trận cùng $2n^3$ phép tính: một hàm chạy 1,26 giây, hàm kia 82 ms, nhanh gấp **15 lần**, chỉ khác nhau thứ tự ba vòng `for`. Big-O không giải thích được điều này, vì nó bỏ đi đúng phần quyết định: CPU tính nhanh hơn rất nhiều so với tốc độ bộ nhớ đưa dữ liệu tới. Bài này nói về bộ nhớ đệm (cache) của CPU, vì sao **cách** bạn đi qua dữ liệu quan trọng ngang **số lượng** phép tính, và cách bố trí dữ liệu cho hợp. Những ý này đi thẳng vào GPU: tiling trong CUDA hay FlashAttention là cùng một kỹ thuật, ở một tầng bộ nhớ khác.

## Hệ thống phân cấp bộ nhớ

Một lõi CPU hiện đại làm được vài phép tính số thực mỗi chu kỳ, mỗi chu kỳ dưới 1/3 nano giây. Đọc một giá trị từ RAM mất khoảng 80 đến 100 ns, tức vài trăm chu kỳ. Để CPU không ngồi chờ, giữa nó và RAM có nhiều tầng bộ nhớ nhỏ hơn, nhanh hơn:

| Tầng | Dung lượng (một lõi, x86 điển hình) | Độ trễ |
|---|---|---|
| Thanh ghi | vài trăm byte | 0 chu kỳ |
| L1 data cache | 32 đến 48 KB | khoảng 1 ns (4 đến 5 chu kỳ) |
| L2 | 1 đến 2 MB | khoảng 4 ns |
| L3 (chia sẻ giữa các lõi) | 16 đến 100 MB | khoảng 10 đến 20 ns |
| RAM | hàng chục GB | 80 đến 100 ns |
| SSD NVMe | TB | khoảng 100 000 ns |

Con số cụ thể khác nhau giữa các đời CPU; điều không đổi là giữa các tầng cache, mỗi tầng xuống dưới chậm hơn khoảng 3 đến 10 lần và lớn hơn rất nhiều; từ RAM xuống SSD là cả nghìn lần. GPU có cùng cấu trúc: thanh ghi, shared memory và L1 (vài chục đến vài trăm KB mỗi SM), L2 (vài chục MB), rồi HBM (vài chục GB, băng thông vài TB/s nhưng độ trễ hàng trăm chu kỳ).

Hai đặc điểm của cache quyết định mọi thứ phía sau:

- **Cache line.** Bộ nhớ không được chuyển từng byte mà theo từng khối, thường là **64 byte** trên x86 (128 byte trên Apple M). Đọc một `float` 4 byte là kéo cả 16 `float` liền kề vào L1. Nếu bạn dùng cả 16, lần đọc RAM đó được chia cho 16; nếu bạn chỉ dùng 1 rồi nhảy đi chỗ khác, 15/16 băng thông bị phí.
- **Prefetcher.** Phần cứng theo dõi mẫu truy cập. Khi thấy bạn đọc tuần tự (hay theo bước nhảy đều), nó tải trước các cache line tiếp theo, nên độ trễ RAM gần như biến mất. Khi các địa chỉ không đoán được (đi theo con trỏ), nó không giúp được gì.

Từ đó có hai nguyên tắc **cục bộ** (locality):

- **Cục bộ không gian**: dùng dữ liệu nằm cạnh dữ liệu vừa dùng, để tận dụng cả cache line và prefetcher.
- **Cục bộ thời gian**: dùng lại dữ liệu khi nó còn trong cache, thay vì đọc nó lại sau khi đã bị đẩy ra.

:::question memory-latency

## Mảng hai chiều nằm trong bộ nhớ thế nào

Bộ nhớ là một dãy byte một chiều. Một ma trận $R \times C$ trong C, C++, NumPy và PyTorch mặc định được lưu theo **hàng** (row-major, "C order"): hết hàng 0 rồi tới hàng 1. Phần tử $(i, j)$ nằm ở vị trí $i \cdot C + j$. Fortran, MATLAB, Julia và thư viện BLAS gốc lưu theo **cột** (column-major).

NumPy và PyTorch mô tả bố trí đó bằng **stride**: số byte (NumPy) hay số phần tử (PyTorch) phải nhảy để tăng một chỉ số. Một mảng `float32` hình `(128, 256)` có stride `(1024, 4)`: sang hàng sau nhảy 256 × 4 byte, sang cột sau nhảy 4 byte. Nhiều phép toán **không chép dữ liệu** mà chỉ tạo một **view** với stride khác:

| Phép | Stride (byte) | Liền mạch? |
|---|---|---|
| `a` | `(1024, 4)` | có |
| `a.T` | `(4, 1024)` | không: đi theo hàng của `a.T` là nhảy 1024 byte |
| `a[2:5]` | `(1024, 4)` | có |
| `a[:, ::2]` | `(1024, 8)` | không |
| `a[:, 3:7]` | `(1024, 4)` | không: mỗi hàng chỉ dùng 4 trong 256 phần tử |

Một tensor **liền mạch** (contiguous) là tensor mà đi qua nó theo thứ tự chỉ số thường cũng là đi tuần tự trong bộ nhớ. Kernel nhanh thường giả định điều đó, nên `torch.Tensor.view` từ chối khi shape mới không biểu diễn được bằng stride hiện có ("view size is not compatible with input tensor's size and stride"), điều thường xảy ra sau `transpose` hay `permute`, còn `reshape` khi đó âm thầm chép (và không chép nếu không cần). `.contiguous()` (PyTorch) hay `np.ascontiguousarray` chép ra một bản liền mạch: đáng làm **một lần** trước một vòng lặp nặng, không đáng làm ở mỗi bước. Khi thấy một `.contiguous()` trong code PyTorch, thường có một `transpose` hay `permute` ngay trước nó.

:::question strides

## Duyệt theo hàng, duyệt theo cột

Cộng mọi phần tử của một ma trận `float` $4096 \times 4096$ (64 MB, lớn hơn mọi cache), đo trên một laptop Apple M với `g++ -O2`:

```cpp
for (int i = 0; i < n; ++i)          // by rows: 32,5 ms
    for (int j = 0; j < n; ++j) s += m[i * n + j];

for (int j = 0; j < n; ++j)          // by columns: 68,3 ms
    for (int i = 0; i < n; ++i) s += m[i * n + j];
```

Duyệt theo hàng đọc bộ nhớ tuần tự: mỗi cache line được dùng hết, prefetcher chạy trước. Duyệt theo cột nhảy $n \cdot 4 = 16$ KB mỗi bước: mỗi lần đọc là một cache line khác, chỉ dùng một `float` trong đó, và khi quay lại cột tiếp theo, những line đó đã bị đẩy khỏi cache từ lâu. Ở đây chỉ chậm gấp 2, vì chính vòng theo hàng cũng bị giới hạn: `s += ...` cộng dồn vào một biến nên mỗi phép cộng phải chờ phép trước, và trình biên dịch không được dùng SIMD để tách nó (mục sau giải thích vì sao). Trên nhiều máy x86 và với ma trận lớn hơn, khoảng cách là 5 tới 10 lần. Bước nhảy đúng bằng một lũy thừa của 2 (16 KB) còn làm các cache line rơi vào cùng vài **set** của cache và đẩy nhau ra sớm hơn.

Cấu trúc dữ liệu dựa trên con trỏ còn tệ hơn. Cộng 10 triệu số `int`: trong `std::vector` mất 0,9 ms, trong `std::list` (danh sách liên kết, mỗi phần tử là một nút cấp phát riêng) mất 36,7 ms, chậm 40 lần. Mỗi bước phải đọc xong nút hiện tại mới biết địa chỉ nút sau (**pointer chasing**), nên CPU không thể tải trước hay làm song song. Đây là lý do danh sách liên kết, dù có `insert` $O(1)$ trên giấy, gần như luôn thua mảng trong thực tế, trừ khi phần tử rất lớn hay bạn thật sự cần chèn giữa với một con trỏ đã có sẵn.

### List của Python là một mảng con trỏ

`[0.0] * 1_000_000` là một mảng 8 MB chứa **con trỏ**, mỗi con trỏ trỏ tới một đối tượng `float` 24 byte nằm đâu đó trên heap (ở ví dụ này cả triệu con trỏ cùng trỏ tới một đối tượng, nhưng một list số tính ra thì có một triệu đối tượng riêng, tổng cộng khoảng 32 MB). Cộng chúng là một triệu lần pointer chasing, mỗi lần kèm việc trình thông dịch kiểm tra kiểu. Một mảng NumPy `float64` cùng độ dài là **8 MB số liền nhau**, và `a.sum()` chạy một vòng lặp C trên bộ nhớ tuần tự, dùng lệnh SIMD cộng 4 hay 8 số một lúc. Khoảng cách 50 tới 100 lần giữa một vòng `for` Python và NumPy đến từ cả ba (hàm `sum` có sẵn, viết bằng C, chỉ chậm hơn `a.sum()` khoảng 15 lần): không có trình thông dịch, bộ nhớ liền mạch, và SIMD.

:::question row-vs-column

## Thứ tự vòng lặp trong nhân ma trận

$C = A B$ với các ma trận $n \times n$ lưu theo hàng. Cách viết theo định nghĩa, $C_{ij} = \sum_p A_{ip} B_{pj}$:

```cpp
for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
        float s = 0;
        for (int p = 0; p < n; ++p) s += A[i * n + p] * B[p * n + j];   // B by columns
        C[i * n + j] = s;
    }
```

Vòng trong cùng đi dọc **cột** $j$ của $B$: mỗi bước nhảy $n$ phần tử, đúng mẫu xấu ở mục trước. Ba vòng lặp có thể đổi thứ tự tùy ý mà kết quả vẫn đúng (chỉ khác thứ tự cộng). Đưa vòng $p$ ra giữa:

```cpp
for (int i = 0; i < n; ++i)
    for (int p = 0; p < n; ++p) {
        float a = A[i * n + p];                                           // reused n times
        for (int j = 0; j < n; ++j) C[i * n + j] += a * B[p * n + j];     // rows of B and C
    }
```

Giờ vòng trong cùng đi dọc **hàng** $p$ của $B$ và hàng $i$ của $C$, cả hai tuần tự, và $A_{ip}$ nằm yên trong một thanh ghi. Thêm một lợi ích: vòng trong không còn phụ thuộc giữa các bước (mỗi $C_{ij}$ độc lập), nên trình biên dịch dùng được lệnh **SIMD** tính 4 tới 16 phần tử cùng lúc. Trên cùng laptop (Clang, `-O2`), $n = 1024$: thứ tự $ijk$ mất 1264 ms (1,7 GFLOP/s), $ikj$ mất 82 ms (26 GFLOP/s). Cùng $2n^3$ phép tính, nhanh gấp 15 lần.

Hai nguồn lợi này tách bạch được. GCC ở `-O2` (từ bản 12) chỉ vector hóa những vòng lặp "rất rẻ"; vòng $ikj$ cần một phép kiểm tra lúc chạy xem $B$ và $C$ có chồng lên nhau không, nên GCC không vector hóa nó. Đo trong container Lab với GCC 13, $n = 512$: ở `-O2`, $ikj$ chỉ nhanh hơn khoảng **3 lần**, phần thắng nhờ cache; ở `-O3`, khi vòng lặp được vector hóa, nó nhanh hơn **15 lần**. Bài tập vì vậy được biên dịch với `-O3`. Khi viết code hiệu năng, đừng đoán: xem trình biên dịch đã làm gì (`-fopt-info-vec` với GCC, `-Rpass=loop-vectorize` với Clang, hay đọc assembly), và dùng `__restrict` để hứa với nó rằng các con trỏ không chồng nhau.

Lưu ý: cách viết $ikj$ **cộng dồn** vào $C$, nên $C$ phải được đặt về 0 trước.

Một cách sửa khác là chuyển vị $B$ trước rồi tính tích vô hướng của hàng $A$ với hàng $B^T$: cả hai đều tuần tự, và trên laptop đó nó nhanh hơn $ijk$ khoảng 1,5 lần, ít hơn hẳn $ikj$. Lý do: tích vô hướng cộng dồn vào **một** biến `s`, mỗi bước phụ thuộc bước trước. Dùng SIMD nghĩa là cộng theo thứ tự khác, và với số thực, $(a + b) + c$ không chắc bằng $a + (b + c)$ (chương số học máy tính), nên trình biên dịch không được phép đổi trừ khi bạn cho phép (`-ffast-math`). Thứ tự $ikj$ không gặp vấn đề này vì mỗi $C_{ij}$ là một phép tính riêng.

### Tiling: chia để vừa cache

Ngay cả $ikj$ cũng đọc lại toàn bộ $B$ ($n^2$ số) cho mỗi hàng $i$. Với $n = 4096$, $B$ là 64 MB, không vừa cache nào, nên nó được kéo từ RAM $n$ lần. **Tiling** (hay blocking) chia các ma trận thành các khối nhỏ, ví dụ $64 \times 64$, và nhân từng cặp khối: ba khối $64 \times 64$ `float` là 48 KB, vừa L1 hay L2, và mỗi phần tử được tải vào được dùng lại 64 lần trước khi bị đẩy ra.

Đây là ý tưởng trung tâm của tính toán hiệu năng cao. Đại lượng đo nó là **cường độ số học** (arithmetic intensity): số phép tính trên mỗi byte đọc từ bộ nhớ chậm. Phép cộng hai vector có cường độ rất thấp (một phép cộng cho 12 byte), nên nó luôn bị giới hạn bởi băng thông bộ nhớ, dù CPU hay GPU nhanh đến đâu. Với những phép như vậy, cách tăng tốc duy nhất là đọc ghi **ít byte hơn**: gộp nhiều phép theo từng phần tử liên tiếp (cộng bias, GELU, dropout) vào một kernel để dữ liệu chỉ đi qua bộ nhớ một lần, gọi là **kernel fusion**, việc mà `torch.compile` và Triton làm. Nhân ma trận có thể đạt cường độ cao nếu tiling tốt, và chỉ khi đó mới chạm được tốc độ tính toán đỉnh. Thư viện BLAS (OpenBLAS, MKL) và cuBLAS trên GPU là nhiều tầng tiling lồng nhau, mỗi tầng ứng với một tầng bộ nhớ; chương CUDA sẽ viết một kernel nhân ma trận tiled bằng shared memory, và FlashAttention là việc áp đúng ý này cho attention: chia $Q$, $K$, $V$ thành khối vừa SRAM của GPU để không bao giờ ghi ma trận $n \times n$ ra HBM.

:::question loop-order

:::question intensity

## Bố trí dữ liệu: mảng cấu trúc hay cấu trúc mảng

Có một triệu hạt, mỗi hạt có vị trí, vận tốc, khối lượng. Hai cách lưu:

```cpp
struct Particle { float x, y, z, vx, vy, vz, mass, charge; };   // array of structs (AoS)
std::vector<Particle> particles;

struct Particles { std::vector<float> x, y, z, vx, vy, vz, mass, charge; };   // struct of arrays (SoA)
```

Một vòng lặp chỉ cập nhật `x += vx` đọc 8 byte có ích trong mỗi hạt 32 byte nếu dùng AoS: 3/4 băng thông bị phí, và không dùng SIMD dễ dàng. Với SoA, `x` và `vx` là hai mảng liền mạch, dùng trọn từng cache line và SIMD. Ngược lại, khi luôn dùng **mọi** trường của một phần tử cùng lúc, AoS giữ chúng trong cùng cache line.

Thế giới ML hầu như là SoA: một batch là các tensor riêng cho `input_ids`, `attention_mask`, `labels`, không phải một list đối tượng mỗi mẫu một cái; định dạng cột như Parquet và Arrow (mục 3.2, bài 3 và mục 11.1, bài 1) lưu mỗi cột liền nhau vì phân tích thường đọc vài cột trên mọi hàng. Một `DataFrame.apply` theo từng hàng, hay một vòng lặp Python qua list các dict, đang chạy theo kiểu AoS tệ nhất: mỗi phần tử là một đối tượng rải rác.

### Chia sẻ giả giữa các luồng

Cache line còn ảnh hưởng tới code đa luồng. Hai luồng ghi vào hai biến **khác nhau** nhưng nằm chung một cache line (ví dụ hai bộ đếm liền nhau trong một mảng) buộc các lõi chuyền qua lại quyền sở hữu line đó sau mỗi lần ghi: chậm như thể chúng chia sẻ một biến. Hiện tượng này gọi là **false sharing**; cách chữa là đặt dữ liệu riêng của mỗi luồng cách nhau ít nhất một cache line (`alignas(64)` trong C++, hay gom kết quả vào biến cục bộ và chỉ ghi một lần cuối).

:::question aos-soa

## Bài tập

Hàm `matmul` trong bài tập đúng nhưng dùng thứ tự $ijk$. Viết lại để nó nhanh hơn ít nhất 3 lần so với bản $ijk$, đo trong cùng một lần chạy với cùng dữ liệu. Không cần thư viện, không cần đa luồng: chỉ thứ tự vòng lặp (và nếu muốn, tiling). Bấm Run để in GFLOP/s của cả hai bản ở vài kích thước.

:::exercise benchmark-matmul-order

## Tóm tắt

- RAM chậm hơn tính toán hàng trăm lần; cache L1, L2, L3 bù lại, nhưng chỉ khi truy cập có tính cục bộ.
- Dữ liệu đi theo cache line (64 byte trên x86): đọc tuần tự dùng trọn mỗi line và được prefetcher hỗ trợ; nhảy cóc và đi theo con trỏ thì không.
- Mảng hai chiều mặc định lưu theo hàng; stride mô tả bố trí; `transpose`, `permute`, slicing theo cột tạo view không liền mạch.
- Cùng số phép tính, thứ tự vòng lặp quyết định tốc độ: $ikj$ nhanh hơn $ijk$ cả chục lần vì đọc tuần tự và cho phép SIMD (với GCC cần `-O3` để vector hóa). Tiling giữ khối dữ liệu trong cache để dùng lại, cùng ý với tiling trên GPU và FlashAttention.
- List Python là mảng con trỏ tới các đối tượng rải rác; NumPy là số liền mạch. SoA thường thắng AoS khi vòng lặp chỉ dùng vài trường. Tránh false sharing giữa các luồng.
