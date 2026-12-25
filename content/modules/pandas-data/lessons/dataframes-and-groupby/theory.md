# DataFrame, chọn dữ liệu và groupby

Phần lớn công việc quanh một mô hình ngôn ngữ không phải là huấn luyện mà là đọc bảng: log đánh giá hàng triệu dòng (model, task, mẫu, đúng/sai, độ trễ), kết quả benchmark theo batch size và độ dài chuỗi, metadata của một tập dữ liệu (nguồn, ngôn ngữ, độ dài, điểm chất lượng). pandas là công cụ mặc định cho các bảng vừa với bộ nhớ. Bài này đi từ cấu trúc bên trong của DataFrame tới groupby, và kết thúc ở phần dễ sai nhất: tính thống kê đánh giá cho đúng. Số đo lấy trong container của Lab (pandas 3.1, NumPy 2.5) trên một bảng 1 triệu hàng: hai cột string `model` (20 giá trị) và `task` (50 giá trị), `latency_ms` float64, `tokens` int64, `correct` bool.

## DataFrame từ bên trong

Một DataFrame là một tập **cột có tên**, mỗi cột một mảng có kiểu (một mảng NumPy, hay một mảng Arrow), và tất cả dùng chung một **index**: nhãn của các hàng. Hệ quả quan trọng nhất: pandas là **lưu theo cột**. Một phép trên cả cột chạy trên một mảng liền mạch, ở tốc độ NumPy (bài vectorization của mục 3.1). Một phép trên từng hàng phải nhặt một phần tử từ mỗi cột và đóng gói chúng thành một đối tượng Python.

| dtype | Ví dụ | Ghi chú |
|---|---|---|
| `int64`, `float64`, `bool` | `tokens`, `latency_ms`, `correct` | mảng NumPy |
| `str` | `model` | mặc định cho chuỗi từ pandas 3, lưu bằng Arrow nếu có pyarrow; thiếu giá trị là `NaN` |
| `object` | | mảng con trỏ tới đối tượng Python; cách lưu chuỗi của pandas 2 |
| `category` | `model.astype("category")` | mã số nguyên + bảng các giá trị khác nhau |
| `datetime64[us, UTC]` | thời điểm | int64 micro giây kèm múi giờ (pandas 3; trước đó là nano giây) |
| `Int64`, `boolean`, `Float64` | | kiểu "nullable": có giá trị thiếu `pd.NA` mà không đổi sang float (bài 2) |

`df.dtypes` cho kiểu từng cột; `df.memory_usage(deep=True)` cho dung lượng thật, kể cả phần chuỗi (không có `deep=True`, cột `object` chỉ được tính 8 byte mỗi con trỏ). Trên bảng thử, cột `model` chiếm 15,5 MB với kiểu `str`, 56,5 MB nếu là `object`, và 1,0 MB nếu là `category`. Bài 3 quay lại chuyện bộ nhớ.

## Chọn dữ liệu và căn theo nhãn

- `df["col"]` lấy một cột (Series), `df[["a", "b"]]` lấy nhiều cột.
- `df.loc[rows, cols]` chọn theo **nhãn**: nhãn index, danh sách nhãn, slice nhãn (**tính cả hai đầu**), hay mặt nạ bool.
- `df.iloc[rows, cols]` chọn theo **vị trí**, như NumPy (slice không tính đầu cuối).
- Mặt nạ bool: `df.loc[(df.model == "m1") & (df.latency_ms > 500)]`, với `&`, `|`, `~` và **dấu ngoặc** quanh từng điều kiện (toán tử `&` ưu tiên cao hơn `==`). `and`/`or` của Python báo lỗi "truth value of a Series is ambiguous".
- `df.query("model == 'm1' and latency_ms > 500")` viết cùng điều đó dưới dạng chuỗi.

Lọc bằng mặt nạ trên cột string 1 triệu hàng mất 7,6 ms (so sánh từng phần tử). Nếu index đã được đặt bằng cột đó và **sắp xếp**, `s.loc["model-3"]` tìm bằng tìm kiếm nhị phân: 1,3 ms.

**Phép tính giữa hai Series căn theo nhãn, không theo vị trí.** `a = pd.Series([1, 2, 3], index=["x", "y", "z"])` cộng `b = pd.Series([10, 20], index=["y", "x"])` cho `x: 21, y: 12, z: NaN`: mỗi nhãn được ghép với nhãn cùng tên, nhãn chỉ có ở một bên cho `NaN`, và kết quả là float vì có `NaN`. Đây vừa là sức mạnh (ghép hai bảng thống kê theo model mà không cần sắp xếp) vừa là nguồn lỗi phổ biến: gán một Series vào một cột (`df["x"] = s`) cũng căn theo index, nên một Series có index khác cho ra các giá trị lệch hàng hay `NaN`. Ví dụ điển hình: `s = df.x.sort_values().reset_index(drop=True)` rồi `df["y"] = s` ghép giá trị nhỏ nhất vào hàng 0, dù nó đến từ một hàng khác; còn trên một `df` đã lọc (index 3, 7, 12, ...), gán một Series index `0..n-1` cho phần lớn là `NaN`. (Chỉ `sort_values` mà không `reset_index` thì vẫn đúng: nhãn đi theo giá trị.) Khi thật sự muốn ghép theo vị trí, dùng `s.to_numpy()`.

:::question label-alignment

## Copy-on-Write

pandas 3 bật **Copy-on-Write** (CoW) và không cho tắt: mọi DataFrame hay Series lấy ra từ một DataFrame khác **hành xử như một bản sao**. Bên trong, chúng vẫn chia sẻ vùng nhớ (lấy một cột không chép gì), và chỉ khi một trong hai bị ghi thì phần bị ghi mới được chép. Trên bảng 1 triệu hàng, `df["latency_ms"]` mất 0,01 ms, `df.reset_index()` 0,3 ms và `df.rename(...)` 0,1 ms: kết quả dùng chung các cột số với `df` (kiểm chứng bằng `np.shares_memory`). Riêng `df.copy()` vẫn là một bản sao sâu thật sự: nó chép các cột NumPy (0,6 ms cho 17 MB số), chỉ dùng chung các buffer chuỗi Arrow vốn không bao giờ bị sửa tại chỗ.

Ba hệ quả:

1. **Ghi vào một phần lấy ra không bao giờ làm thay đổi bảng gốc.** `col = df["a"]; col[0] = 100` chỉ đổi `col`, và `sub = df[df.a > 1]; sub["a"] = 0` chỉ đổi `sub`. Trong pandas 2, lệnh đầu đổi luôn `df` (một cột lấy ra là view), còn lệnh sau thì không (lọc bằng mặt nạ luôn chép) nhưng phát cảnh báo `SettingWithCopyWarning` nổi tiếng: kết quả phụ thuộc vào chi tiết nội bộ mà người viết không nhìn thấy.
2. **Chained assignment không bao giờ có tác dụng.** `df["a"][0] = 100` ghi vào Series tạm `df["a"]`, rồi bỏ nó đi; pandas 3 cảnh báo "chained assignment never works". Muốn sửa bảng gốc, ghi **một bước** vào chính nó: `df.loc[0, "a"] = 100`, `df.loc[mask, "a"] = 0`.
3. **Hàm nhận một DataFrame không vô tình sửa dữ liệu của người gọi**, trừ khi nó ghi thẳng vào chính đối tượng đó (`runs["x"] = ...`, `runs.sort_values(..., inplace=True)`). Cách an toàn là tạo bảng mới: `df.assign(rel=...)`, hay trả về một Series riêng. Bài tập kiểm tra đúng điều này.

:::question copy-on-write

## Cái giá của lặp theo hàng

Tính `tokens / latency_ms` (dòng đầu trên cả 1 triệu hàng, các dòng sau trên 100 000 hàng):

| Cách | Thời gian |
|---|---|
| `df.tokens / df.latency_ms` (cả cột, 1 triệu hàng) | 0,58 ms |
| `for r in df.itertuples()` | 194 ms |
| `df.apply(lambda r: r.tokens / r.latency_ms, axis=1)` | 761 ms |
| `for _, r in df.iterrows()` | 1 985 ms |

Quy ra mỗi hàng: phép trên cột tốn 0,6 ns, `iterrows` tốn 20 µs, chênh khoảng 34 000 lần. `iterrows` tạo một Series mới cho mỗi hàng (kèm index, và ép mọi giá trị về một kiểu chung), `apply(axis=1)` làm gần như vậy. `itertuples` nhanh hơn chục lần vì chỉ tạo namedtuple, nhưng vẫn là vòng lặp Python. Quy tắc giống mục 3.1: diễn đạt phép tính trên **cột**; `np.where`, `Series.where`, `.clip`, `.str.*`, `.dt.*`, `pd.cut` thay cho các nhánh `if` theo hàng.

## groupby: split, apply, combine

`df.groupby(keys)` **chia** bảng thành các nhóm theo giá trị của `keys`, **áp dụng** một phép lên từng nhóm, rồi **ghép** kết quả lại. Phép áp dụng quyết định hình dạng kết quả:

| Phương thức | Mỗi nhóm cho ra | Kết quả |
|---|---|---|
| `agg` (`.mean()`, `.sum()`, `.agg(...)`) | một giá trị | một hàng mỗi nhóm, index là khóa nhóm |
| `transform` | một Series cùng độ dài với nhóm | cùng index với bảng gốc |
| `filter` | `True`/`False` | các hàng của những nhóm được giữ |
| `apply` | bất kỳ | tùy: gọi một hàm Python cho từng nhóm |

Ví dụ với `k = [a, a, b]`, `v = [1, 3, 10]`: `groupby("k").v.sum()` cho `a: 4, b: 10`; `transform("sum")` cho `[4, 4, 10]`, mỗi hàng nhận tổng của nhóm nó; `filter(lambda g: len(g) > 1)` giữ hai hàng của nhóm `a`.

**Named aggregation** đặt tên cột kết quả và tính nhiều thứ một lượt:

```python
runs.groupby("model").agg(
    n=("latency_ms", "size"),
    accuracy=("correct", "mean"),
    p95_ms=("latency_ms", lambda s: s.quantile(0.95)),
)
```

`lambda` ở đây tiện nhưng bị gọi một lần cho mỗi nhóm (phần dưới); khi có nhiều nhóm, tính phân vị riêng bằng phương thức dựng sẵn: `runs.groupby("model").latency_ms.quantile([0.5, 0.95]).unstack()`.

Với 1 000 nhóm (model, task) trên 1 triệu hàng:

| Phép | Thời gian |
|---|---|
| `.latency_ms.mean()` | 32 ms |
| cùng phép, khóa là `category` | 20 ms |
| `.agg(lambda s: s.mean())` | 58 ms |
| `.transform("median")` | 47 ms |
| `.apply(lambda s: s / s.median())` | 279 ms |

Các hàm dựng sẵn (`"mean"`, `"median"`, `"size"`, `"quantile"`, chuỗi tên hay phương thức) chạy trong code Cython trên toàn bộ cột một lượt. Một `lambda` bị gọi một lần cho mỗi nhóm: với 1 000 nhóm chi phí đó còn chấp nhận được, với 1 triệu nhóm (mỗi người dùng, mỗi tài liệu) thì không. Vài chi tiết:

- `"size"` đếm cả hàng có `NaN`, `"count"` thì không.
- Khóa nhóm có `NaN` bị **bỏ** khỏi kết quả, trừ khi `dropna=False`.
- Kết quả được sắp theo khóa; `sort=False` giữ thứ tự xuất hiện và nhanh hơn một chút (29,5 ms).
- Với khóa kiểu `category`, pandas 3 mặc định `observed=True`: chỉ các giá trị thật sự xuất hiện. (pandas 2 mặc định tạo một hàng cho **mọi** category, kể cả rỗng; với nhiều khóa category, số tổ hợp có thể bùng nổ.)

:::question groupby-shapes

:::question transform-output

## pivot và reshape

`pivot_table(index="model", columns="task", values="correct", aggfunc="mean")` là một groupby theo hai khóa rồi trải khóa thứ hai thành cột (33 ms): đúng hình dạng của một bảng kết quả đánh giá. `pivot` (không có `_table`) chỉ sắp xếp lại, không gộp, và báo lỗi nếu một cặp (hàng, cột) xuất hiện hai lần. Hai phép nền tảng bên dưới:

- `unstack()` chuyển một mức của index thành cột: `groupby(["model", "task"]).correct.mean().unstack()` cho cùng bảng.
- `stack()` (hay `melt`, bài 2) làm ngược lại: từ dạng rộng về dạng dài, một hàng mỗi quan sát.

Kết quả của groupby nhiều khóa có **MultiIndex**: index gồm nhiều mức. `s.loc[("m1", "math")]` chọn một ô, `s.xs("math", level="task")` lấy một lát theo một mức, `groupby(level="task")` nhóm lại theo một mức, `reset_index()` đổi các mức về thành cột.

## Thống kê đánh giá cho đúng

Các phép trên đều dễ, nhưng con số cuối cùng chỉ đúng nếu chọn đúng phép gộp. Bốn bẫy thường gặp khi báo cáo kết quả đánh giá mô hình:

**Macro và micro.** Một model chạy task A 900 mẫu với accuracy 0,9 và task B 100 mẫu với accuracy 0,5. Accuracy **micro** (gộp mọi mẫu): $(810 + 50) / 1000 = 0{,}86$. Accuracy **macro** (trung bình các task, mỗi task một phiếu): $(0{,}9 + 0{,}5) / 2 = 0{,}7$. Không cái nào sai, nhưng chúng trả lời hai câu hỏi khác nhau, và một bảng xếp hạng phải nói rõ dùng cái nào. Với benchmark gồm nhiều task (như MMLU theo môn), có nơi báo macro để task nhiều mẫu không lấn át, có nơi báo micro: hãy kiểm tra trước khi so hai con số. Một task mà model **chưa chạy** phải là `NaN` và bị bỏ qua khỏi trung bình, không phải 0.

**Trung bình của tỉ lệ và tỉ lệ của tổng.** Throughput của một model là tổng token sinh ra chia tổng thời gian. Lấy trung bình của `tokens / seconds` từng lần chạy cho mỗi lần chạy một phiếu bằng nhau, kể cả các lần chạy rất ngắn (ít token, độ trễ cố định chiếm phần lớn) vốn có tỉ lệ thấp bất thường. Với hai lần chạy 10 token trong 0,1 s và 1 000 token trong 2 s: trung bình các tỉ lệ là $(100 + 500)/2 = 300$ token/s, tỉ lệ của tổng là $1010 / 2{,}1 \approx 481$ token/s, và chỉ con số sau trả lời "hệ thống sinh được bao nhiêu token mỗi giây".

**So sánh cặp.** So hai model chỉ có nghĩa trên **cùng** các mẫu. Nếu model mới chạy thêm một nhóm mẫu khó mà model cũ chưa chạy, accuracy tổng của nó giảm dù trên các mẫu chung nó ngang bằng. `pivot_table(index=["task", "sample_id"], columns="model", values="correct")` rồi `dropna()` giữ đúng các mẫu chung. So sánh cặp còn cho phép một kiểm định thống kê mạnh hơn (McNemar, trên các mẫu hai model trả lời khác nhau), vì phương sai do độ khó từng mẫu bị triệt tiêu.

**Nghịch lý Simpson.** Model A đúng 81/87 câu dễ (0,93) và 192/263 câu khó (0,73); model B đúng 234/270 câu dễ (0,87) và 55/80 câu khó (0,69). A tốt hơn ở **cả hai** nhóm, nhưng tổng cộng A được 273/350 = 0,78 còn B được 289/350 = 0,83. Lý do: A được giao phần lớn câu khó. Gộp các nhóm có cơ cấu khác nhau có thể đảo ngược kết luận; báo cáo theo nhóm (và so sánh trên cùng các mẫu) tránh được điều đó.

:::question macro-accuracy

:::question loop-cost-order

## Bài tập

Bài tập xây một báo cáo đánh giá từ log chạy: bảng accuracy model × task có cột macro (`pivot_table`), tóm tắt độ trễ với p50/p95 và throughput bằng tỉ lệ của tổng, độ trễ tương đối trong nhóm bằng `transform` (test so thời gian với một `apply` theo nhóm), và danh sách các task bị giảm chất lượng giữa hai model, chỉ tính trên các mẫu chung. Một test kiểm tra rằng hàm không sửa DataFrame đầu vào.

:::exercise eval-report

## Tóm tắt

- pandas lưu theo cột: diễn đạt phép tính trên cả cột, tránh `iterrows` và `apply(axis=1)`. Trong groupby, `lambda` bị gọi một lần cho mỗi nhóm, nên ưu tiên hàm dựng sẵn.
- Phép tính và phép gán giữa các Series căn theo nhãn. Cần ghép theo vị trí thì dùng `s.to_numpy()`.
- Với Copy-on-Write của pandas 3, ghi vào phần lấy ra không đổi bảng gốc; muốn sửa bảng gốc thì ghi một bước bằng `df.loc[...]`.
- Chọn phép gộp theo câu hỏi: nói rõ macro hay micro, tính throughput bằng tỉ lệ của tổng, và so hai model trên cùng các mẫu.
- Bài 2 làm sạch và ghép các bảng này; bài 3 xử lý khi bảng không vừa RAM.
