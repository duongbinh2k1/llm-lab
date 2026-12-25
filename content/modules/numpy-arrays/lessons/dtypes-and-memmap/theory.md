# dtype, bộ nhớ và memmap

Một tỉ token huấn luyện lưu bằng `int64`, kiểu mặc định của `np.array([...])` cho số nguyên, chiếm 8 GB; lưu bằng `uint16` chỉ còn 2 GB, và khi việc đọc bị giới hạn bởi đĩa thì nhanh hơn khoảng bấy nhiêu lần. Một tập dữ liệu lớn hơn RAM vẫn huấn luyện được nếu không bao giờ phải nạp cả tập vào bộ nhớ. Bài này nói về hai việc mà các bài trước bỏ qua: chọn **dtype** (và những cái bẫy đi kèm: tràn số nguyên âm thầm, quy tắc ép kiểu), và đưa dữ liệu từ **đĩa** vào mảng (định dạng tệp, byte order, memory mapping, ghi tệp an toàn). Bài tập dựng đúng đường ống mà các dự án huấn luyện LLM nhỏ như nanoGPT hay llm.c dùng: các **shard** token nhị phân có header, đọc bằng memmap, lấy batch ngẫu nhiên. Số đo lấy từ container của Lab (NumPy 2.5).

## Bảng dtype và ngân sách bộ nhớ

| dtype | Byte | Khoảng giá trị | Dùng cho |
|---|---|---|---|
| `bool` | 1 | | mặt nạ (mỗi phần tử một byte, không phải một bit) |
| `uint8` | 1 | 0 … 255 | byte văn bản, ảnh |
| `uint16` | 2 | 0 … 65 535 | token id khi từ vựng ≤ 65 536 (GPT-2: 50 257) |
| `int32` / `uint32` | 4 | ±2,1 tỉ / 0 … 4,3 tỉ | token id từ vựng lớn (Llama 3: 128 256), chỉ số |
| `int64` | 8 | ±9,2 × 10¹⁸ | chỉ số khi cần đánh chỉ số tensor PyTorch, bộ đếm |
| `float16` | 2 | ±65 504 | trọng số, activation (mục 2.6) |
| `float32` | 4 | ±3,4 × 10³⁸ | tính toán mặc định |
| `float64` | 8 | ±1,8 × 10³⁰⁸ | cộng dồn, thống kê |

NumPy không có `bfloat16`; PyTorch có (`torch.bfloat16`), và gói `ml_dtypes` (mà JAX dùng) thêm nó vào NumPy. Mục 2.6 đã nói kỹ về các định dạng số thực; ở đây chỉ nhắc lại một hệ quả về khoảng giá trị: `np.float16(70000.0)` là `inf`.

Ngân sách bộ nhớ là phép nhân đơn giản nhưng hay bị bỏ qua: số phần tử × số byte. Một tỉ token: 2 GB với `uint16`, 4 GB với `uint32`, 8 GB với `int64`. Một mặt nạ `bool` cỡ $10^9$ là 1 GB; `np.packbits` nén nó xuống 125 MB, tám phần tử một byte. Quy tắc: **lưu bằng dtype nhỏ nhất đúng, tính bằng dtype đủ rộng.** Token lưu `uint16` trên đĩa, nhưng đổi sang `int64` ở bước tạo batch, vì `nn.Embedding` của PyTorch nhận chỉ số `int64` (hay `int32`) và vì số học trên chỉ số cần khoảng rộng hơn (phần sau).

:::question shard-size

## Tràn số nguyên và quy tắc ép kiểu

Số nguyên trong mảng NumPy có độ rộng cố định và **tràn âm thầm**, quay vòng theo modulo:

- `np.array([65535], dtype=np.uint16) + 1` cho `[0]`, không cảnh báo gì.
- `np.array([100], dtype=np.int8) + np.array([100], dtype=np.int8)` cho `[-56]`.
- Chỉ phép toán trên **scalar** NumPy mới cảnh báo: `np.uint16(65535) + np.uint16(1)` phát `RuntimeWarning: overflow encountered in scalar add`.

Trong code LLM, cái bẫy điển hình là số học trên token id lưu `uint16`: mã hóa một cặp thành `a * V + b` (như bài tập bigram ở mục 2.3) vượt 65 535 ngay lập tức. Phải đổi sang `int64` **trước** khi nhân.

NumPy 2 đổi quy tắc ép kiểu (NEP 50) theo hướng chặt hơn: kiểu của kết quả được quyết định bởi **dtype của mảng**, còn số Python (`int`, `float`) là "yếu", chỉ nhận kiểu của mảng:

| Biểu thức | NumPy 2 |
|---|---|
| `uint16_array + 1` | `uint16`, và 65 535 + 1 quay về 0 |
| `uint16_array * 65536` | `OverflowError: Python integer 65536 out of bounds for uint16` |
| `int8_array + 200` | `OverflowError` |
| `uint16_array * np.int64(65536)` | `int64`: scalar NumPy là "mạnh" |
| `float32_array + 1.5` | `float32` |
| `float32_array + np.float64(1.5)` | `float64` |
| `float32_array + float64_array` | `float64` |

Hai hệ quả thực tế. Thứ nhất, nhân với một số Python quá lớn giờ báo lỗi thay vì âm thầm cho kết quả sai, một thay đổi tốt. Thứ hai, một scalar `np.float64` (ví dụ kết quả của `x.mean()` trên một mảng float64) lẫn vào một phép tính float32 sẽ âm thầm nâng cả mảng lên float64, gấp đôi bộ nhớ.

Các phép rút gọn trên số nguyên được NumPy tự nâng kiểu cộng dồn: `np.ones(300, np.uint8).sum()` cho 300 với kiểu `uint64`, không tràn. Phép rút gọn số thực thì không: kết quả và biến cộng dồn của float32 vẫn là float32. `np.sum` cộng theo cặp (pairwise summation, mục 2.6) nên sai số vẫn nhỏ, nhưng `np.cumsum` cộng tuần tự, và trong float32 sai số tích tụ (bài 2: sai số 576 trong trung bình trượt tính từ tổng tích lũy quanh $10^{11}$). Dùng `dtype=np.float64` khi cần.

:::question uint16-overflow

:::question promotion-rules

## Byte order và định dạng tệp

Một số nhiều byte có thể được ghi theo hai thứ tự: **little-endian** (byte thấp trước; x86, ARM, mọi GPU) hay **big-endian** (byte cao trước; chuẩn mạng, một số định dạng cũ). dtype NumPy mang byte order trong tên: `'<u2'` là uint16 little-endian, `'>u2'` big-endian, `'=u2'` theo máy đang chạy. Một định dạng tệp nhị phân phải **cố định** byte order, không phụ thuộc máy ghi.

Ba cách lưu mảng ra đĩa:

- **Byte thô** (`arr.tofile`, `arr.tobytes()`, đọc bằng `np.fromfile`): không có gì ngoài dữ liệu. Người đọc phải biết dtype, byte order và shape bằng cách khác; một header tự viết ở đầu tệp giải quyết điều đó, và đó là việc của bài tập.
- **`.npy`** (`np.save`, `np.load`): chuỗi magic `\x93NUMPY`, 2 byte phiên bản, 2 byte độ dài header, rồi một header văn bản là một dict Python, đệm bằng dấu cách để dữ liệu bắt đầu ở bội số của 64 byte, rồi tới dữ liệu thô. Header của tệp 200 triệu token `uint16` là `{'descr': '<u2', 'fortran_order': False, 'shape': (200000000,), }`; cả phần đầu chiếm 128 byte, nên tệp đúng 400 000 128 byte. `np.load(path, mmap_mode="r")` mở nó bằng memmap.
- **safetensors** (định dạng trọng số của Hugging Face): một header JSON mô tả tên, dtype, shape và vị trí của từng tensor, rồi tới dữ liệu thô little-endian. Nó memmap được, và quan trọng hơn, **không chạy code nào khi đọc**. Ngược lại, `torch.save` và `torch.load` mặc định dùng `pickle`, mà một tệp pickle độc có thể chạy lệnh tùy ý lúc nạp; đó là lý do PyTorch chuyển `torch.load` sang `weights_only=True` mặc định, và lý do không bao giờ nạp checkpoint pickle từ nguồn không tin cậy.

## Memory mapping

`mmap` yêu cầu hệ điều hành ánh xạ một tệp vào **không gian địa chỉ ảo** của tiến trình: các byte của tệp hiện ra như một vùng nhớ, nhưng chưa byte nào được đọc. Lần đầu chương trình chạm vào một địa chỉ, CPU gây ra một **page fault**, hệ điều hành đọc trang 4 KB tương ứng từ đĩa vào **page cache** (thường đọc trước cả các trang kế tiếp, gọi là readahead, vì truy cập tuần tự rất phổ biến), rồi cho chương trình chạy tiếp. Các lần sau đọc thẳng từ RAM. Khi thiếu bộ nhớ, hệ điều hành tự bỏ các trang ít dùng, vì chúng luôn đọc lại được từ tệp.

`np.memmap` (hay `np.load(..., mmap_mode="r")`) bọc cơ chế đó thành một ndarray. Đo trên tệp 200 triệu token `uint16` (400 MB):

| Thao tác | Thời gian | Bộ nhớ |
|---|---|---|
| `np.load` cả tệp | 57 ms | 400 MB |
| Mở bằng `mmap_mode="r"` | 58 µs | gần như 0 |
| Lấy 64 cửa sổ ngẫu nhiên × 1025 token | 0,27 ms | đỉnh 1,2 MB |
| Cộng cả tệp qua memmap | 87 ms | page cache |

Các số trên đo khi tệp đã nằm trong page cache (vừa được ghi). Với tệp **chưa** trong cache, mỗi trang chạm lần đầu là một lần đọc đĩa: cỡ 0,1 ms cho một lần đọc ngẫu nhiên trên SSD NVMe, lâu hơn nhiều trên ổ đĩa quay hay ổ mạng. Vài điều cần biết:

- **RSS tăng không có nghĩa là rò rỉ.** Sau khi duyệt hết tệp, bộ nhớ thường trú (RSS) của tiến trình là 465 MB, vì các trang tệp đã chạm được tính vào. Đó là page cache dùng chung, hệ điều hành thu hồi được bất kỳ lúc nào. Trong container (như Lab), page cache của các tệp container đọc được tính vào giới hạn bộ nhớ của cgroup, nhưng vẫn bị thu hồi trước khi tiến trình bị OOM-kill.
- **Chia sẻ giữa các worker.** Nhiều tiến trình (các worker của `DataLoader`) memmap cùng một tệp thì dùng chung một bản trong page cache, thay vì mỗi worker giữ một bản riêng.
- **Truy cập ngẫu nhiên trên tệp nguội là chậm**: nếu tập dữ liệu lớn hơn RAM nhiều lần, đọc tuần tự từng khối lớn rồi xáo trộn trong bộ nhớ hiệu quả hơn nhảy ngẫu nhiên khắp tệp.
- **Trên WSL2, giữ dữ liệu trong hệ thống tệp của Linux**, không phải dưới `/mnt/c`: truy cập tệp Windows từ WSL2 đi qua một lớp chia sẻ tệp chậm hơn nhiều lần, và memmap trên đó càng tệ.

:::question memmap-behaviour

## Ghi tệp nguyên tử

Một chương trình bị dừng giữa lúc ghi (hết bộ nhớ, mất điện, bị kill khi hết thời gian) để lại một tệp **ghi dở**: header nói 100 triệu token nhưng chỉ có 60 triệu. Cách chuẩn để tránh: ghi vào một **tệp tạm cùng thư mục**, đóng nó, rồi `os.replace(tmp, path)`. Trên POSIX, đổi tên trong cùng một hệ thống tệp là **nguyên tử**: bất kỳ ai đọc `path` cũng thấy hoặc tệp cũ nguyên vẹn, hoặc tệp mới đầy đủ, không bao giờ thấy nửa chừng. Nếu có lỗi, xóa tệp tạm và tệp cũ vẫn còn. (Muốn chắc dữ liệu đã thật sự xuống đĩa trước khi đổi tên, như khi lưu checkpoint, còn cần `os.fsync` trên tệp trước khi đổi tên, và `os.fsync` trên thư mục sau khi đổi tên để chính việc đổi tên không mất khi mất điện; mục 5.3 nói về checkpoint.)

Kiểm tra cũng là một phần của việc đọc an toàn: một shard phải có magic number đúng, version mà code hiểu, và kích thước tệp khớp **chính xác** với số token mà header khai báo. Thiếu byte là tệp ghi dở; thừa byte là tệp sai định dạng. Cả hai phải báo lỗi rõ ràng thay vì âm thầm đọc ra rác.

:::question atomic-write

## Từ shard tới batch

Đường ống dữ liệu điển hình cho tiền huấn luyện một mô hình ngôn ngữ nhỏ:

1. Tokenize kho văn bản **một lần**, nối các văn bản lại với một token phân cách (như `<|endoftext|>`).
2. Ghi thành các shard cỡ vài trăm MB, mỗi shard một header và các token `uint16` hay `uint32`.
3. Lúc huấn luyện, memmap các shard; mỗi bước chọn ngẫu nhiên `batch_size` vị trí bắt đầu, đọc `block_size + 1` token liên tiếp ở mỗi vị trí, rồi tách thành đầu vào `x` (các token đầu) và mục tiêu `y` (dịch đi một token). Mô hình học dự đoán `y[t]` từ `x[:t+1]` ở mọi vị trí cùng lúc: loss là NLL trung bình của mục 2.3 (bài 2), và mask nhân quả của attention (mục 8.3-8.6) bảo đảm vị trí $t$ không nhìn thấy token sau nó.

Phép đánh chỉ số `tokens[starts[:, None] + np.arange(block_size + 1)]` (fancy indexing, bài 1) chỉ chạm vào các trang chứa các cửa sổ được chọn. Vị trí bắt đầu lấy trong $[0, n - \text{block\_size})$: cửa sổ cuối cùng kết thúc đúng ở token cuối, nên mọi token trừ token đầu tiên đều có thể làm mục tiêu.

:::question dtype-choice

## Bài tập

Bài tập dựng định dạng shard: `token_dtype` chọn `uint16` hay `uint32` theo kích thước từ vựng, `write_shard` kiểm tra đầu vào rồi ghi nguyên tử với header int64 little-endian (test giả lập một lần crash ở `os.replace` và kiểm tra shard cũ còn nguyên), `open_shard` kiểm tra magic, version, itemsize và kích thước tệp rồi trả về một memmap chỉ đọc, và `get_batch` lấy các cặp `(x, y)` int64. Test mở một shard 20 triệu token và lấy một batch với bộ nhớ đỉnh dưới 2 MB.

:::exercise token-shards

## Tóm tắt

- Lưu bằng dtype nhỏ nhất đúng, tính bằng dtype đủ rộng. Số học trên mảng số nguyên tràn âm thầm, nên đổi sang `int64` trước khi nhân token id.
- Trong NumPy 2, số Python nhận kiểu của mảng, còn scalar NumPy thì "mạnh": một `np.float64` nâng cả mảng float32 lên float64.
- memmap mở tệp gần như tức thì và chỉ đọc các trang bị chạm. Tệp lớn hơn RAM nhiều lần thì nên đọc tuần tự từng khối rồi xáo trộn.
- Định dạng nhị phân phải cố định byte order. Ghi nguyên tử để không ai đọc phải tệp dở, thêm `os.fsync` để chịu được mất điện, và kiểm tra kích thước tệp lúc đọc.
- Mục 9.1, bài 1 dùng shard và memmap cho dữ liệu tiền huấn luyện.
