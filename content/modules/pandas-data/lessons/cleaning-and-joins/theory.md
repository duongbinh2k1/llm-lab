# Làm sạch dữ liệu và join

Dữ liệu thật không bao giờ sạch. Một tập prompt/response thu thập từ nhiều nguồn có id lúc là số lúc là chuỗi, thời điểm ghi theo ba múi giờ, điểm đánh giá là `"4"`, `" 5"`, `"n/a"` hay rỗng, cùng một câu hỏi xuất hiện năm lần với hoa thường khác nhau, và nhãn nằm ở một bảng khác cần ghép vào. Mỗi bước làm sạch là một quyết định có hậu quả: bỏ hàng nào, giữ bản nào, coi giá trị lạ là gì. Bài này đi qua các công cụ của pandas cho từng bước và những cái bẫy của chúng, rồi dựng một đường ống hoàn chỉnh cho một tập fine-tuning (SFT). Số đo lấy trong container của Lab (pandas 3.1).

## Giá trị thiếu: NaN, None, pd.NA

pandas có ba cách biểu diễn "không có giá trị":

- **`NaN`** (giá trị số thực đặc biệt của IEEE 754): giá trị thiếu mặc định của cột float, và của cột `str` mặc định. `NaN == NaN` là `False`, nên phải kiểm tra bằng `isna()`, không bằng `== np.nan`.
- **`None`**: chỉ còn trong cột `object`.
- **`pd.NA`**: giá trị thiếu của các kiểu **nullable** (`Int64`, `boolean`, `Float64`, và `"string"`: một `StringDtype` dùng `pd.NA`, khác kiểu `str` mặc định dùng `NaN`). Nó lan truyền theo logic ba trị: `pd.NA | True` là `True` (dù vế kia là gì, kết quả vẫn đúng), `pd.NA & False` là `False`, còn `pd.NA > 0` là `pd.NA`.

Hệ quả thực tế lớn nhất: một cột số nguyên có **một** giá trị thiếu bị đổi sang float. `pd.Series([1, None, 3])` có kiểu `float64`; id 12345678901234567 lưu bằng float64 đã mất chính xác (float64 có 53 bit phần định trị nên chỉ giữ đúng mọi số nguyên tới $2^{53} \approx 9 \times 10^{15}$). Kiểu nullable giữ số nguyên: `pd.Series([1, None, 3], dtype="Int64")` là `[1, <NA>, 3]`.

Các phép rút gọn bỏ qua giá trị thiếu: `s.sum()` của `[1, NaN, 3]` là 4, `s.mean()` là 2 (chia cho 2, không phải 3), `s.count()` là 2 còn `len(s)` là 3. Đó thường là điều bạn muốn, nhưng nên biết rằng một cột toàn `NaN` có tổng là 0. Bộ công cụ: `isna`/`notna`, `fillna`, `dropna(subset=[...])`, `where` (giữ giá trị khi điều kiện đúng, còn lại thành thiếu) và `mask` (ngược lại).

:::question missing-values

## Ép kiểu có kiểm soát

Dữ liệu từ CSV, JSON hay một form web đến dưới dạng chuỗi. Hai hàm chính:

- `pd.to_numeric(s, errors="coerce")`: `"12"`, `" 12 "`, `"007"` thành số; `"abc"`, `""` thành `NaN`. Với `errors="raise"` (mặc định) một giá trị lạ làm hỏng cả cột, điều nên muốn khi dữ liệu **phải** sạch. Lưu ý: chỉ cần một giá trị lỗi là cả cột thành float64, và một id 16 chữ số như `9007199254740993` bị làm tròn thành `9007199254740992`. Với **định danh** (id, mã), đừng coi chúng là số: kiểm tra dạng bằng regex (`s.str.strip().str.fullmatch(r"\d{1,18}")`) rồi `astype("int64")` trực tiếp từ chuỗi, hay giữ nguyên là chuỗi.
- `pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601")`: đọc các chuỗi ISO 8601 có offset khác nhau, đổi tất cả về UTC; chuỗi không đọc được thành `NaT`. Chuỗi **không** có offset được coi là đã ở UTC khi `utc=True`, giả định cần đúng với nguồn dữ liệu; nếu nguồn ghi giờ địa phương, đọc **không** kèm `utc=True`, gắn múi giờ bằng `.dt.tz_localize("Asia/Ho_Chi_Minh")`, rồi `.dt.tz_convert("UTC")`.

Lưu mọi thời điểm ở **UTC** và chỉ đổi sang giờ địa phương khi hiển thị: so sánh, sắp xếp và tính khoảng cách giữa các thời điểm có múi giờ khác nhau dễ sai, và giờ địa phương có những giờ lặp lại hay biến mất khi đổi giờ mùa hè. Từ pandas 3, độ phân giải mặc định khi đọc thời điểm là micro giây (`datetime64[us, UTC]`), không còn là nano giây.

Sau khi ép, **kiểm tra miền giá trị**: một điểm đánh giá đọc được là 4,5 hay 9 vẫn sai với thang 1 tới 5. `s.where((s % 1 == 0) & s.between(1, 5))` đổi mọi giá trị ngoài miền thành thiếu, và `.astype("Int64")` giữ phần còn lại là số nguyên. Có một lựa chọn phải ghi rõ trong code: một hàng có trường không hợp lệ thì **bỏ cả hàng** (id hỏng: không dùng được), hay **giữ hàng với trường thiếu** (thời điểm hỏng: mẫu vẫn dùng được để huấn luyện).

## Chuỗi

Phương thức `.str` áp dụng một phép chuỗi lên cả cột: `strip`, `lower`, `casefold`, `replace` (có regex), `contains`, `startswith`, `split`, `len`, `extract` (nhóm regex thành cột). Với kiểu `str` của pandas 3 (lưu bằng Arrow), `.str.strip().str.lower()` trên 1 triệu chuỗi mất 24 ms; với cột `object` kiểu cũ mất 228 ms, vì mỗi chuỗi là một đối tượng Python riêng.

Chuẩn hóa văn bản để so sánh: `s.str.replace(r"\s+", " ", regex=True).str.strip()` gộp mọi khoảng trắng (cả tab và xuống dòng), `casefold()` mạnh hơn `lower()` cho so sánh không phân biệt hoa thường (`"ß".casefold()` là `"ss"`). Nhưng chỉ chuẩn hóa **khóa** dùng để so sánh; văn bản đưa vào huấn luyện giữ như gốc trừ khi có lý do.

## Trùng lặp

`df.duplicated(subset)` đánh dấu các hàng trùng, `drop_duplicates(subset, keep="first")` bỏ chúng. "Trùng" là một định nghĩa phải chọn: trùng nguyên văn, trùng sau chuẩn hóa khoảng trắng và hoa thường, hay gần trùng (khác vài từ, cần MinHash, mục 9.1, bài 1, hay embedding). Và khi có trùng, **giữ bản nào** cũng là một quyết định. Cách chuẩn: sắp xếp sao cho bản muốn giữ đứng trước, rồi `keep="first"`. Ví dụ giữ bản mới nhất: `sort_values("created_at", ascending=False, na_position="last", kind="stable")`.

`kind="stable"` không phải chi tiết thừa: sort mặc định (quicksort) không giữ thứ tự của các hàng có khóa bằng nhau, nên "giữ hàng đứng trước khi thời điểm bằng nhau" chỉ đúng với sort ổn định. Sort theo nhiều cột (`sort_values([a, b])`) luôn ổn định.

Khử trùng lặp quan trọng hơn vẻ ngoài của nó: các mẫu trùng làm mô hình học thuộc chúng, làm lệch phân phối, và nếu trùng giữa tập train và tập đánh giá thì điểm đánh giá bị thổi phồng (phần cuối bài).

:::question dedup-keep

## merge

`left.merge(right, on="k", how=...)` ghép hai bảng theo khóa, như JOIN của SQL. `how` là `"inner"` (chỉ khóa có ở cả hai), `"left"` (mọi hàng bên trái), `"right"`, `"outer"` (mọi hàng của cả hai). Số hàng của kết quả là điều cần dự đoán **trước khi** chạy:

- Mỗi cặp hàng có cùng khóa tạo **một** hàng kết quả. Khóa xuất hiện $a$ lần bên trái và $b$ lần bên phải cho $a \cdot b$ hàng. Với `left.k = [1, 1, 2]` và `right.k = [1, 1, 1, 3]`: inner 6 hàng, left 7, outer 8.
- Khóa trùng không mong muốn là lỗi merge phổ biến nhất: một bảng nhãn lỡ có hai nhãn cho một mẫu làm mẫu đó xuất hiện hai lần, và lỗi chỉ lộ ra khi số hàng tăng một cách khó hiểu. Hai bảng 10 000 hàng với khóa ngẫu nhiên trong 1 000 giá trị cho gần 100 000 hàng.
- **`validate="one_to_one"`**, `"one_to_many"`, `"many_to_one"` kiểm tra tính duy nhất của khóa và báo `MergeError` (một `ValueError`) nếu sai. Merge 1 triệu hàng với bảng 10 000 hàng mất 16 ms, thêm `validate` thành 26 ms: rẻ so với một lỗi âm thầm.
- **`indicator=True`** thêm cột `_merge` với giá trị `both`, `left_only`, `right_only`: cách trực tiếp để đếm hay liệt kê các khóa không khớp.
- **Khóa phải cùng kiểu.** Ghép khóa chuỗi `"1"` với khóa số `1` báo lỗi "You are trying to merge on str and int64 columns". Ép kiểu trước, có kiểm tra.
- **Khóa NaN khớp với nhau.** Khác SQL (NULL không bằng gì), pandas ghép một khóa `NaN` bên trái với khóa `NaN` bên phải. Bỏ các hàng có khóa thiếu trước khi merge nếu đó không phải điều bạn muốn.

Khi khóa bên phải là index, `left.join(right_indexed, on="k")` (17 ms) hay `left.k.map(right_indexed.col)` cho một cột (12 ms) là các cách viết khác của cùng phép many-to-one.

:::question merge-rows

:::question merge-pitfalls

## concat, melt và pivot

- `pd.concat([df1, df2], ignore_index=True)` xếp các bảng chồng lên nhau, căn theo **tên cột**; cột chỉ có ở một bảng được điền giá trị thiếu (và một cột số nguyên vì thế thành float). `axis=1` ghép theo chiều ngang, căn theo index.
- **Dạng rộng** (một hàng mỗi model, một cột mỗi task) dễ đọc; **dạng dài** (một hàng mỗi quan sát: model, task, accuracy) dễ xử lý: groupby, merge, vẽ biểu đồ đều cần dạng dài. `wide.melt(id_vars="model", var_name="task", value_name="acc")` đổi rộng thành dài, `long.pivot(index="model", columns="task", values="acc")` đổi ngược lại (bài 1).

:::question wide-long

## Chia train/validation không rò rỉ

Cách chia thông thường, `df.sample(frac=0.1, random_state=0)`, có hai vấn đề với dữ liệu văn bản. Kết quả phụ thuộc vào **thứ tự và số hàng**: thêm dữ liệu mới rồi chia lại thì một phần tập validation cũ rơi sang train, và mô hình đã thấy các mẫu dùng để đánh giá nó. Và các bản **gần trùng** (khác hoa thường, khoảng trắng) được chia độc lập, nên một câu có thể ở train còn bản sao của nó ở validation: điểm validation đo khả năng nhớ, không phải khả năng tổng quát. Đó là **rò rỉ dữ liệu** (data leakage), cùng họ với vấn đề nhiễm bẩn benchmark (benchmark contamination) của LLM.

Cách khắc phục: quyết định phía của mỗi mẫu bằng một **hash ổn định của khóa đã chuẩn hóa**. `pd.util.hash_pandas_object(key, index=False)` cho mỗi giá trị một số uint64 xác định (1 triệu prompt khác nhau: 300 ms, hay 160 ms với `categorize=False`; mặc định nó gom các giá trị trùng trước nên cột ít giá trị khác nhau chỉ mất 16 ms); `hash % 10000 < 1000` đưa khoảng 10 % vào validation. Cùng khóa luôn cùng phía, bất kể thứ tự, số lượng hay lần chạy. Không dùng `hash()` của Python: với chuỗi, nó được **ngẫu nhiên hóa mỗi tiến trình** (biến `PYTHONHASHSEED`) để chống tấn công từ chối dịch vụ vào dict, nên hai lần chạy cho hai cách chia khác nhau.

:::question hash-split

## Bài tập

Bài tập dựng một đường ống SFT hoàn chỉnh: `clean_samples` ép kiểu id, thời điểm UTC và điểm đánh giá nullable, chuẩn hóa văn bản, bỏ hàng không dùng được, và khử trùng lặp giữ bản mới nhất (test kiểm tra cả trường hợp hòa trên 3 000 hàng, nơi chỉ sort ổn định cho kết quả đúng); `attach_labels` ghép nhãn bằng merge `how="left"` có `validate`, giữ nguyên thứ tự mẫu, và liệt kê các nhãn không khớp; `split_by_hash` chia train/validation bằng hash ổn định (test chạy lại trong một tiến trình với `PYTHONHASHSEED` khác).

:::exercise sft-dataset

## Tóm tắt

- Một giá trị thiếu đổi cả cột số nguyên sang float và có thể làm hỏng id lớn. Dùng `Int64`, và đừng đưa định danh qua số thực.
- Ép kiểu với `errors="coerce"` rồi kiểm tra miền giá trị; lưu thời điểm ở UTC. Bỏ hay giữ hàng hỏng là quyết định phải ghi rõ trong code.
- Khử trùng lặp cần định nghĩa thế nào là trùng và giữ bản nào; chỉ sort ổn định mới giữ thứ tự khi khóa bằng nhau.
- Dự đoán số hàng trước khi merge: khóa trùng nhân số hàng lên. `validate` bắt lỗi đó.
- Chia train/validation bằng hash ổn định của khóa đã chuẩn hóa để tránh rò rỉ khi dữ liệu thêm vào. Khử gần trùng bằng MinHash ở mục 9.1, bài 1.
