# Bộ nhớ, định dạng tệp và dữ liệu lớn hơn RAM

pandas giữ cả bảng trong bộ nhớ, và thường cần gấp vài lần kích thước bảng trong lúc tính (các mảng tạm, như mục 3.1). Một log request vài chục GB, metadata của một tập huấn luyện hàng trăm triệu tài liệu, hay đơn giản là một máy 16 GB RAM chạy song song vài notebook: sớm hay muộn bảng sẽ không vừa. Bài này đi theo thứ tự nên thử: đo bộ nhớ cho đúng, thu gọn dtype, đổi định dạng tệp, đọc theo chunk với các thống kê gộp được, và cuối cùng là khi nào rời pandas. Số đo lấy trong container của Lab (pandas 3.1, pyarrow 27) trên 1 triệu dòng log: `endpoint` (3 giá trị), `status`, `latency_ms`, `user_id`, `request_id` (mỗi dòng một giá trị).

## Đo bộ nhớ cho đúng

`df.memory_usage(deep=True)` cho số byte của từng cột, kể cả phần dữ liệu chuỗi:

| Cột | dtype | MB |
|---|---|---|
| `endpoint` | `str` | 16,0 |
| `status`, `latency_ms`, `user_id` | `int64`, `float64`, `int64` | 8,0 mỗi cột |
| `request_id` | `str` | 20,0 |

Hai bẫy khi đo:

- **Không có `deep=True`**, cột `object` chỉ được tính 8 byte mỗi con trỏ, bỏ qua chính các chuỗi (mỗi chuỗi Python ngắn tốn khoảng 50 byte).
- **`tracemalloc` không thấy bộ nhớ của Arrow.** NumPy báo các lần cấp phát của nó cho `tracemalloc`, nhưng cột `str` của pandas 3 lưu trong bộ nhớ do thư viện Arrow cấp phát, ngoài tầm của `tracemalloc`. Đọc lại bảng log đánh giá của bài 1 từ CSV (1 triệu dòng; hai cột chuỗi `model`, `task` và 17 MB số): `tracemalloc` báo đỉnh 17,2 MB, đúng bằng phần số, trong khi `memory_usage(deep=True)` cho 47,3 MB. `pyarrow.total_allocated_bytes()` cho phần cấp phát qua bộ nhớ mặc định của Arrow (tạo 1 triệu chuỗi `request_id`: 20 MB), dù không phải đường đi nào của pandas cũng qua đó. Bộ nhớ thường trú của tiến trình (RSS, mục 3.1 bài 3) thấy tất cả, nhưng gồm cả những thứ không liên quan. Test của bài tập đo bằng `tracemalloc` nên chỉ dựa trên các cột số.

:::question tracemalloc-arrow

## Thu gọn dtype

| Thay đổi | Trước | Sau |
|---|---|---|
| `endpoint` → `category` | 16,0 MB | 1,0 MB |
| `status` (200, 500) → `uint16` | 8,0 MB | 2,0 MB |
| `user_id` (< 10⁶) → `uint32` | 8,0 MB | 4,0 MB |
| `request_id` (duy nhất) | 20,0 MB | giữ nguyên |

**category** lưu mỗi giá trị khác nhau một lần, và mỗi hàng chỉ giữ một mã số nguyên (int8 khi có tối đa 126 giá trị). Lợi ích không chỉ là bộ nhớ: groupby theo cột category mất 12,8 ms so với 22,2 ms, và so sánh `== "/health"` mất 0,1 ms so với 4,7 ms, vì chỉ cần so mã số. Nhưng category chỉ có lợi khi số giá trị khác nhau **nhỏ so với số hàng**: với `request_id` (mỗi hàng một giá trị), category lưu cả bảng giá trị lẫn mã, tốn hơn. Cũng cần biết: ghép (`concat`, `merge`) hai cột category có bảng giá trị khác nhau trả về cột `object` hay `str`; và gán một giá trị không có trong bảng báo lỗi.

**Downcast số nguyên**: `pd.to_numeric(col, downcast="unsigned")` chọn kiểu nhỏ nhất chứa được mọi giá trị hiện có. Đây là quyết định theo dữ liệu **hôm nay**: một `user_id` vượt 4,3 tỉ ngày mai sẽ không vừa `uint32`, và số học trên kiểu hẹp tràn âm thầm (mục 3.1 bài 3). Số thực **không** nên tự động hạ xuống float32: mất chữ số là mất thông tin, khác với số nguyên vừa khít.

Cách rẻ nhất là chỉ định dtype **ngay lúc đọc**: `read_csv(..., dtype={"endpoint": "category", "status": "uint16"}, usecols=[...])` không bao giờ tạo bản int64 hay bản chuỗi rời.

:::question category-memory

## CSV và Parquet

**CSV** là văn bản: không có kiểu (mọi thứ phải đoán lại khi đọc), không nén, phải đọc tuần tự từ đầu. **Parquet** là định dạng **theo cột** có kiểu và nén: mỗi cột được lưu liền nhau, chia thành các **row group** (mặc định khoảng 1 triệu hàng; ở đây 100 000), mỗi row group lưu kèm thống kê min/max của từng cột.

| | CSV | Parquet |
|---|---|---|
| Kích thước | 52,2 MB | 23,4 MB |
| Đọc cả bảng | 40 ms | 29 ms |
| Đọc 2 cột | vẫn phải quét cả tệp | 8,3 ms |
| Kiểu dữ liệu | đoán lại khi đọc | giữ nguyên (cả `category`, thời điểm có múi giờ) |

Đọc **theo cột** (`read_parquet(path, columns=[...])`) chỉ đọc phần tệp của các cột đó. Đọc **theo bộ lọc** (`filters=[("status", "==", 500)]`) bỏ qua các row group mà thống kê min/max loại trừ được; với dữ liệu xáo trộn ngẫu nhiên, mọi row group đều chứa cả 200 và 500 nên không bỏ được gì: 27 ms, so với 40 ms khi `read_parquet` cả tệp rồi lọc bằng mặt nạ, chỉ nhờ lọc ngay trong lúc đọc. (Tệp thử ghi bằng `to_parquet(path, row_group_size=100_000)`; với mặc định, 1 triệu hàng nằm gọn trong một row group và bộ lọc không có gì để bỏ.) Bộ lọc hiệu quả khi dữ liệu được **sắp xếp hay phân vùng** theo cột lọc: log ghi theo thời gian thì lọc theo thời gian bỏ được gần hết tệp (mục 11.1, bài 1 đi vào từng byte và từng trường hợp thống kê không dùng được). Các tập dữ liệu huấn luyện lớn (FineWeb, FineWeb-Edu, The Stack v2) đều phát hành dưới dạng nhiều tệp Parquet vì đúng những lý do này.

Lưu ý: `engine="pyarrow"` của `read_csv` không phải lúc nào cũng nhanh hơn (61 ms so với 40 ms ở đây, vì thêm bước chuyển đổi); đo trước khi đổi.

:::question parquet-vs-csv

## Đọc theo chunk và thống kê gộp được

Khi tệp không vừa bộ nhớ, `pd.read_csv(path, chunksize=100_000)` trả về một iterator các DataFrame 100 000 hàng. Đọc 1 triệu dòng log theo chunk và tính thống kê theo endpoint: bộ nhớ đỉnh (`tracemalloc`) 2,7 MB, so với 16 MB khi đọc cả ba cột cần thiết một lần và 65 MB khi đọc cả tệp rồi groupby. Cái giá là thời gian: 0,61 s so với 0,19 s, vì mỗi chunk phải groupby riêng và kết quả phải gộp lại.

Điều kiện để đọc theo chunk là thống kê phải **gộp được**: biết kết quả của hai phần thì tính được kết quả của cả hai mà không xem lại dữ liệu.

| Thống kê | Giữ cho mỗi phần | Gộp |
|---|---|---|
| count, sum, max, min | chính nó | cộng, max, min |
| mean | (count, mean) | trung bình có trọng số |
| phương sai | (count, mean, M2) | công thức của Chan (mục 2.3) |
| top-k | k phần tử lớn nhất | nối hai danh sách, lấy lại top k |
| median, phân vị | **không có** dạng gọn chính xác | xấp xỉ: t-digest, histogram |
| số giá trị khác nhau | **không có** dạng gọn chính xác | tập hợp đầy đủ, hay HyperLogLog |

**Phương sai phải gộp bằng (count, mean, M2)**, không bằng tổng bình phương: công thức $\text{Var} = E[x^2] - E[x]^2$ trừ hai số gần bằng nhau, và với độ trễ quanh $10^9$ ms (thời điểm tính bằng mili giây, hay một offset lớn) cùng độ lệch cỡ 0,1, $E[x^2] \approx 10^{18}$ còn sai số làm tròn của float64 ở độ lớn đó là khoảng $10^2$: phương sai thật bị xóa sạch. M2 là tổng bình phương **độ lệch so với trung bình của phần đó**, nhỏ và chính xác; công thức gộp của Chan với $n = n_a + n_b$ và $\delta = \bar x_b - \bar x_a$:

$$\bar x = \bar x_a + \delta \frac{n_b}{n}, \qquad M_2 = M_{2,a} + M_{2,b} + \delta^2 \frac{n_a n_b}{n}$$

Đây cũng là cách các khung xử lý phân tán (Spark, Dask) tính phương sai trên nhiều máy, và là cùng công thức với lớp `RunningStats` ở mục 2.3.

**Phân vị không gộp được**: p95 của hai nửa không cho p95 của cả hai. Có ba lựa chọn: giữ toàn bộ cột latency (8 byte mỗi request, thường vẫn vừa dù cả bảng không vừa), dùng một cấu trúc xấp xỉ có sai số chặn được (t-digest, histogram với bucket theo log như HdrHistogram mà các hệ thống giám sát dùng), hay tính chính xác bằng hai lượt (lượt đầu histogram thô để biết phân vị nằm trong bucket nào, lượt sau chỉ giữ các giá trị trong bucket đó).

:::question mergeable-stats

:::question variance-merge

## Khi nào rời pandas

Các phép tính của pandas chạy một luồng (chỉ phần đọc tệp qua Arrow dùng nhiều luồng), pandas giữ cả bảng trong bộ nhớ, và thực thi từng phép ngay khi gọi (eager), nên không thể gộp hay sắp xếp lại các phép. Khi những điều đó thành giới hạn:

- **Polars**: DataFrame viết bằng Rust trên định dạng Arrow, chạy đa luồng, có chế độ **lazy** (`scan_parquet(...).filter(...).group_by(...).collect()`) tối ưu cả truy vấn trước khi chạy (đẩy bộ lọc và chọn cột xuống tầng đọc tệp) và chế độ streaming cho dữ liệu lớn hơn RAM.
- **DuckDB**: một cơ sở dữ liệu phân tích chạy ngay trong tiến trình, viết SQL trực tiếp trên tệp Parquet hay CSV (`SELECT endpoint, avg(latency_ms) FROM 'logs/*.parquet' GROUP BY 1`), tự xử lý dữ liệu lớn hơn RAM bằng cách tràn xuống đĩa.
- **PyArrow / Arrow Dataset**: đọc và lọc các tập Parquet phân vùng nhiều tệp; cũng là định dạng trao đổi không chép giữa pandas, Polars, DuckDB và thư viện `datasets` của Hugging Face.

Lab không cài sẵn Polars hay DuckDB; các khái niệm của bài (đọc theo cột, đẩy bộ lọc xuống, thống kê gộp được) áp dụng y nguyên cho chúng.

:::question tool-choice

## Bài tập

Bài tập xử lý một log request: `shrink_dtypes` thu gọn kiểu mà không đổi giá trị, `endpoint_stats` đọc CSV theo chunk và gộp count, mean, M2, max và số lỗi theo công thức của Chan (test so với đọc cả tệp, kiểm tra độ ổn định số học với độ trễ quanh $10^9$, và đo bộ nhớ đỉnh dưới 3 MB trên 400 000 dòng với chunk 20 000 hàng), và `slowest_requests` giữ top k qua các chunk.

:::exercise request-logs

## Tóm tắt

- Đo bộ nhớ bằng `memory_usage(deep=True)`; `tracemalloc` không thấy phần chuỗi do Arrow cấp phát.
- Chỉ định dtype ngay lúc đọc. `category` có lợi khi số giá trị khác nhau nhỏ so với số hàng; kiểu số nguyên vừa khít hôm nay có thể không vừa dữ liệu ngày mai.
- Parquet giữ kiểu, nén và đọc riêng được từng cột. Bộ lọc chỉ bỏ qua được row group khi dữ liệu được sắp xếp hay phân vùng theo cột lọc.
- Đọc theo chunk đổi thời gian lấy bộ nhớ, và chỉ chính xác với thống kê gộp được. Phương sai gộp bằng (count, mean, M2); phân vị thì phải giữ cả cột, xấp xỉ, hay đọc hai lượt.
- Mục 11.1, bài 1 đi vào từng byte của Parquet.
