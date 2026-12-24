# Bên trong Arrow và Parquet

Mục 3.2, bài 3 đã cho thấy Parquet nhỏ hơn CSV, đọc được riêng vài cột và bỏ qua được một số row group. Bài đó đo kết quả; bài này mở từng byte ra để trả lời vì sao. Hai câu hỏi của người vận hành dữ liệu cho LLM phụ thuộc vào phần này: một bộ lọc trên 10 TB metadata sẽ đọc bao nhiêu byte, và vì sao cùng định dạng đó lại tệ khi bộ huấn luyện cần lấy ngẫu nhiên từng cửa sổ token.

**Arrow** là cách bố trí cột trong **bộ nhớ**, để tính toán ngay trên đó. **Parquet** là cách bố trí cột trên **đĩa**, để tốn ít byte. Các chi tiết dưới đây được kiểm với đặc tả Arrow Columnar Format 1.5, đặc tả parquet-format 2.12.0, và các tệp do pyarrow 27.0.0 ghi.

## Arrow: một cột là vài vùng nhớ

Một cột số có hai vùng nhớ liền mạch: **values**, và **validity bitmap** với một bit cho mỗi hàng, 1 là có giá trị, 0 là null. Bit của hàng $j$ là bit thứ $j \bmod 8$ của byte $\lfloor j/8 \rfloor$, đếm từ bit **thấp nhất**. Ô values của một hàng null chứa gì cũng được. Cột không có null thì có thể không có bitmap.

Token của một tài liệu là một danh sách dài ngắn khác nhau, kiểu `list<int32>`. Arrow nối mọi token thành một vùng values và thêm vùng **offsets**: hàng $j$ là `values[offsets[j]:offsets[j+1]]`. Với bốn hàng `[5, 7]`, null, `[]`, `[7, 7, 9]`:

| Vùng nhớ | Nội dung | Byte |
|---|---|---|
| validity | `0b1101`: hàng 1 là null, đọc từ phải sang | 1 |
| offsets (`int32`) | `0 2 2 2 5` | 20 |
| values (`int32`) | `5 7 7 7 9` | 20 |

Bảng này là đúng những gì `pa.array(...).buffers()` trả về. Hàng null và hàng rỗng có cùng offsets; chỉ bitmap phân biệt chúng. Đây chính là CSR của mục 1.2, bài 2. Vì offset là `int32`, một mảng `list` chứa tối đa $2^{31} - 1$ token; `large_list` dùng `int64`. Đặc tả khuyên cấp phát ở địa chỉ chia hết cho 8 hay 64 byte, để lệnh SIMD đọc được cả khối.

**Slice** không chép gì: với `a` là mảng trong bảng, `s = a.slice(2, 2)` giữ nguyên ba vùng nhớ và chỉ ghi thêm "bắt đầu từ hàng 2, dài 2". Từ đó sinh ra một lỗi hay gặp: `s.values` vẫn trả về cả năm token, còn `s.flatten()` mới trả về `7 7 9`. Code đọc thẳng vùng nhớ phải cộng độ dời của slice, cả vào offsets lẫn vào bitmap.

:::question arrow-buffers

## Khi nào thật sự không chép

**Zero-copy** nghĩa là hai đối tượng trỏ tới cùng một địa chỉ. Đừng suy từ tốc độ; hãy so địa chỉ. Kết quả trên một cột một triệu `int32` với pyarrow 27:

| Phép | Cùng địa chỉ? |
|---|---|
| `pa.array(x)` từ mảng NumPy liền mạch, và `to_numpy()` trở lại | có |
| `slice`, `view` sang `uint32` | có |
| `pa.array(x[::2])` | không: bước nhảy khác 1 phần tử |
| `filter`, `take`, `cast` sang `int64` hay `uint32` | không (nhưng `cast` từ `int64` sang `timestamp` thì có) |
| `combine_chunks` trên hai đoạn | không: phải nối lại |
| `to_numpy()` khi có null hay kiểu `bool` | báo `ArrowInvalid`; với `zero_copy_only=False` thì chép |

Dòng cuối có hệ quả về kiểu: `[1, null, 3]` kiểu `int32` ra NumPy thành `float64` `[1, nan, 3]`. Một id lớn hơn $2^{53}$ sẽ bị làm tròn trên đường đi. Dòng đầu cũng có hệ quả: mảng NumPy lấy từ Arrow là chỉ đọc, vì sửa nó là sửa dữ liệu dùng chung.

Arrow ghi được ra đĩa nguyên dạng (định dạng IPC). Khi tệp không nén, mở nó bằng memory map và đọc cả bảng, bộ cấp phát của Arrow cấp thêm **0 byte**: các vùng nhớ trỏ thẳng vào page cache (mục 3.1, bài 3). Đọc cùng cột từ Parquet cấp 4,1 MB cho 4,0 MB dữ liệu, kể cả khi bật `memory_map=True`, vì phải giải mã. Thư viện `datasets` của Hugging Face vì thế lưu cache dưới dạng Arrow rồi memory map.

## Parquet: từ tệp tới page

Một tệp Parquet là một cây:

- **Row group**: một đoạn hàng liên tiếp. pyarrow mặc định cắt sau 1 048 576 hàng.
- **Column chunk**: phần của một cột trong một row group, nằm liền nhau trên đĩa.
- **Page**: đơn vị mã hóa và nén. Đầu column chunk có thể có một **dictionary page**, sau đó là các **data page**. pyarrow mặc định cắt page ở khoảng 1 MiB hay 20 000 hàng.
- **Footer** ở **cuối** tệp: schema, và cho mỗi column chunk vị trí, số byte, thống kê. Bốn byte sau footer là độ dài của nó, rồi tới bốn chữ `PAR1`.

Trình đọc bắt đầu từ cuối tệp, đọc footer, rồi mới quyết định đọc đoạn nào. Footer ghi sau cùng nên ghi được tệp trong một lượt, và một tệp bị ngắt giữa chừng thì không có footer: hỏng cả tệp, chứ không phải thiếu vài hàng. Bài 2 dùng tính chất này.

Mỗi data page đi qua hai bước: **mã hóa** (encoding), hiểu kiểu dữ liệu, rồi **nén** (compression) bằng Snappy hay Zstandard, chỉ thấy một dãy byte.

### Dictionary, bit packing và RLE

Lấy cột `lang` không cho phép null (`nullable=False`), có 22 hàng: `vi en vi vi code en vi vi`, rồi 12 lần `vi`, rồi `en en`. **Dictionary encoding** ghi mỗi giá trị một lần theo thứ tự gặp (`vi` = 0, `en` = 1, `code` = 2) vào dictionary page, còn data page chỉ ghi chỉ số. Ba giá trị cần 2 bit. Data page mà pyarrow ghi ra dài đúng 8 byte:

```text
02 | 03 04 06 | 18 00 | 04 01
```

Byte đầu là **độ rộng**: 2 bit. Phần sau là một dãy **run** thuộc hai loại. Mỗi run mở đầu bằng một số nguyên viết theo **varint**: 7 bit mỗi byte, phần thấp trước, bit cao nhất báo còn byte tiếp theo. Bit thấp nhất của số đó cho biết loại:

- **Bit-packed** (bit thấp là 1): phần còn lại là số **nhóm 8 giá trị**, các giá trị xếp sát nhau.
- **RLE** (bit thấp là 0): phần còn lại là số lần lặp, tiếp theo là giá trị, viết trong số byte vừa đủ chứa độ rộng.

Giải mã bằng tay:

1. `03` = 2·1 + 1: bit-packed, một nhóm, tức 8 × 2 bit = 2 byte. `04` = `00 00 01 00`, đọc từ phải sang theo cặp bit: 0, 1, 0, 0. `06` = `00 00 01 10`: 2, 1, 0, 0.
2. `18` = 24 = 2·12: RLE, 12 lần giá trị `00`.
3. `04` = 2·2: RLE, 2 lần giá trị `01`.

Ghép lại đúng 22 chỉ số. Ở dạng PLAIN, mỗi chuỗi tốn 4 byte độ dài cộng nội dung: cột này tốn 134 byte. Ở đây là 8 byte, cộng 20 byte cho từ điển.

Người ghi được tự do chọn chỗ cắt run, nên hai tệp khác byte vẫn có thể cùng nội dung. Trình đọc phải nhận mọi cách cắt hợp lệ. Nhóm cuối được đệm thêm số 0, nên cũng phải biết số giá trị từ header của page; chỉ nhìn các run thì không biết dừng ở đâu.

:::question decode-page

### Delta và byte stream split

**DELTA_BINARY_PACKED** ghi giá trị đầu, rồi cho mỗi khối 128 giá trị trở lên: hiệu nhỏ nhất, và các hiệu trừ đi hiệu nhỏ nhất đó, xếp bit với độ rộng riêng cho từng khối con. Ví dụ `100 103 104 109`: các hiệu là 3, 1, 5; trừ hiệu nhỏ nhất 1 còn 2, 0, 4, mỗi số vừa 3 bit. Cách này hợp với số nguyên tăng chậm, như thời điểm và offset. Với chuỗi, **DELTA_LENGTH_BYTE_ARRAY** ("delta length" trong bảng dưới) ghi mọi độ dài bằng delta rồi nối nội dung các chuỗi.

**BYTE_STREAM_SPLIT** không làm nhỏ đi: nó gom byte thứ nhất của mọi số (thực hay nguyên) lại một chỗ, rồi byte thứ hai, để bộ nén phía sau thấy các byte giống nhau nằm gần nhau.

### List: repetition và definition level

Parquet không ghi offsets. Mỗi phần tử có hai số nhỏ đi kèm. **Repetition level** nói phần tử này mở hàng mới (0) hay nối tiếp danh sách (1). **Definition level** đếm xem trên đường từ hàng xuống giá trị có mấy nấc thật sự có mặt. Với danh sách được phép null, phần tử không được null, có hai nấc là danh sách và phần tử: 0 là danh sách null, 1 là danh sách rỗng, 2 là có phần tử. Bốn hàng ở trên thành:

| Mục | `5` | `7` | null | `[]` | `7` | `7` | `9` |
|---|---|---|---|---|---|---|---|
| repetition | 0 | 1 | 0 | 0 | 0 | 1 | 1 |
| definition | 2 | 2 | 0 | 1 | 2 | 2 | 2 |
| giá trị ghi ra | 5 | 7 | – | – | 7 | 7 | 9 |

Bảy mục nhưng năm giá trị. Để dựng lại hàng: mỗi repetition 0 mở một hàng; definition cho biết hàng đó null, rỗng hay có phần tử. Hai dãy level cũng được ghi bằng run như trên, nên cột không có null gần như không tốn gì cho definition level. Nếu phần tử cũng được phép null (mặc định của `pa.list_(pa.int32())`) thì thêm một nấc: 2 là phần tử null, 3 là có giá trị. Level lớn nhất suy ra từ schema.

:::question levels

## Mã hóa nào cho cột nào

Dữ liệu thử là metadata tự sinh của một triệu tài liệu, theo thứ tự thu thập, một row group. `crawl_ms` là thời điểm, khoảng cách theo phân phối mũ trung bình 40 ms; `domain` có 20 000 tên theo luật Zipf; `lang` có 8 giá trị; `doc_hash` là số 64 bit ngẫu nhiên; `score` là `float32` ngẫu nhiên theo phân phối beta; cột thứ sáu, `n_tokens`, là số token và không có trong bảng. Bảng cho số MB của column chunk, không nén và sau khi nén bằng Zstandard ở mức mặc định:

| Cột | PLAIN | Dictionary | Mã hóa thứ ba |
|---|---|---|---|
| `crawl_ms` | 8,00 → 1,32 | 8,27 → 1,59 | delta: 1,03 → **0,91** |
| `domain` | 22,00 → 2,42 | 2,30 → **1,70** | delta length: 18,04 → 2,39 |
| `lang` | 6,00 → 0,82 | 0,38 → **0,35** | delta length: 2,04 → 0,51 |
| `doc_hash` | 8,00 → **8,00** | 8,28 → 8,26 | delta: 8,07 → 8,07 |
| `score` | 4,00 → 3,43 | 4,56 → 3,98 | byte stream split: 4,00 → **3,18** |

Con số của `lang` tính trước được: 8 giá trị cần 3 bit, $10^6 \cdot 3 / 8 = 0{,}375$ MB. `domain` cần 15 bit mỗi hàng và một từ điển 0,44 MB, khoảng 2,3 MB.

`crawl_ms`, `doc_hash` và `score` cho thấy chỗ dictionary **thua**. Khi gần như mọi giá trị khác nhau, từ điển chứa cả cột mà vẫn phải ghi thêm chỉ số. pyarrow bỏ cuộc và quay về PLAIN khi từ điển vượt 1 MiB (131 072 số 64 bit). Nhưng với row group 100 000 hàng, từ điển của `doc_hash` chỉ có 0,8 MB, không bao giờ chạm ngưỡng: mỗi hàng tốn 64 bit cho từ điển cộng tối đa 17 bit chỉ số, và cột phình từ 8,0 lên 10,03 MB, nén xong vẫn 9,95 MB.

Mọi bit của `doc_hash` đều ngẫu nhiên nên không mã hóa nào làm nó nhỏ đi. `score` cũng ngẫu nhiên nhưng không đều, và byte cao nhất của mỗi số (dấu và phần lớn số mũ) ít thay đổi, nên byte stream split cộng nén vẫn bớt được một phần.

Chọn tay (dictionary cho `domain`, `lang`, `n_tokens`; delta cho `crawl_ms`; byte stream split cho `score`; PLAIN cho `doc_hash`) đưa cả tệp ở row group 100 000 hàng từ 22,6 xuống 16,1 MB.

:::question dictionary-cost

## Thống kê và bỏ qua

Với mỗi column chunk, footer ghi min, max và số null (với cột danh sách, số này đếm cả danh sách rỗng: bốn hàng ở trên có `null_count` = 2). Bộ lọc `crawl_ms >= a` bỏ được row group có max nhỏ hơn a. Luật quan trọng nhất: thống kê chỉ được dùng để **chứng minh rằng không hàng nào khớp**. Không chứng minh được thì phải đọc. Những chỗ dễ chứng minh sai:

- **Không có thống kê** khác với "không có hàng khớp". pyarrow không ghi min, max cho chuỗi dài 5 000 ký tự, hay cho cột toàn NaN. `null_count` vắng mặt không có nghĩa là 0; đặc tả cấm hiểu như vậy.
- **Min và max là chặn**, không nhất thiết là giá trị có thật: người ghi được phép cắt ngắn chuỗi dài, miễn là chặn vẫn đúng.
- **NaN không vào min, max**, và thống kê không nói có NaN hay không (parquet-format 2.13.0 thêm trường `nan_count`; tệp của pyarrow 27 chưa có). Hàng NaN thỏa `x != 1.0`. Cột `[1.0, NaN, 1.0]` có min = max = 1, trông như không hàng nào khớp.

Điểm cuối không phải lý thuyết. Với pyarrow 27.0.0, ghi cột đó ra tệp rồi gọi `read_table(..., filters=[("x", "!=", 1.0)])` trả về **0 hàng**, trong khi lọc cùng bảng trong bộ nhớ trả về 1 hàng. Lọc bằng `pc.is_nan` cũng ra 0. Ghi lại tệp với `write_statistics=False` thì cả hai ra 1: thủ phạm là phép suy rằng mọi hàng không null đều nằm trong [min, max]. Các hàng NaN mất mà không có lỗi nào.

Min khác max vẫn chưa đủ an toàn. Cũng ở bản đó, với cột `[1.0, NaN, 2.0]`, `!=` thì đúng, nhưng `~(x >= 1)` làm mất hàng NaN, còn `dataset.count_rows(filter=x >= 1)` đếm thừa nó: 3 thay vì 2. Cách phòng là đổi NaN thành null lúc ghi, và tìm các hàng đó bằng `is_null`, vì null không thỏa `!=`. Với tệp có sẵn, đọc không lọc theo cột đó rồi lọc trong bộ nhớ. Hàm `may_match` bạn viết trong bài tập theo luật chặt hơn pyarrow: với `!=`, chỉ chặn kiểu số nguyên mới đủ để bỏ qua.

:::question safe-pruning

### Thứ tự hàng quyết định bỏ qua được bao nhiêu

Lọc 1 % số hàng theo một khoảng thời gian (10 000 hàng liên tiếp, không khớp ranh giới row group), lấy ba cột `crawl_ms`, `lang`, `n_tokens`. Tệp dùng mã hóa mặc định của pyarrow, nén Zstandard. "Đọc" là số byte pyarrow thật sự lấy từ tệp, kể cả footer. Bảng dùng một seed; hai seed khác cho cùng kết luận.

| Thứ tự hàng | Hàng mỗi row group | Tệp (MB) | Row group phải đọc | Đọc (MB) |
|---|---|---|---|---|
| Theo thời gian | 1 000 000 | 17,5 | 1 / 1 | 3,65 |
| | 100 000 | 22,6 | 1 / 10 | 0,60 |
| | 10 000 | 22,7 | 2 / 100 | **0,17** |
| | 1 000 | 23,6 | 11 / 1 000 | 0,74 |
| Xáo ngẫu nhiên | 1 000 000 | 19,9 | 1 / 1 | 6,06 |
| | 100 000 | 25,1 | 10 / 10 | 7,89 |
| | 10 000 | 25,1 | 100 / 100 | 7,86 |
| | 1 000 | 26,0 | 1 000 / 1 000 | 9,12 |

Cùng dữ liệu, cùng cỡ row group 10 000: 0,17 MB so với 7,86 MB. Trong bảng xáo trộn, mỗi row group chứa thời điểm từ đầu tới cuối đợt thu thập, nên không cái nào bỏ được. Khi 1 % số hàng khớp rải đều, một nhóm 1 000 hàng gần như chắc chắn có ít nhất một hàng: $1 - 0{,}99^{1000} \approx 1$.

**Gần đúng thứ tự** cũng chưa đủ. Trên một log hội thoại tự sinh 300 000 hàng, nhóm 3 000 hàng, lọc 3 000 hàng liên tiếp, chỉ cần 0,1 % số hàng tới muộn là số nhóm phải đọc tăng từ 2 lên 45 trong 100: một hàng cũ kéo min của cả nhóm xuống. Hãy sắp lại trước khi ghi.

Một tệp chỉ có **một** thứ tự chính. Sắp theo `lang` rồi `domain` thì `lang = 'ru'` (4 % số hàng) chỉ cần đọc 4 / 100 row group và 0,35 MB, thay vì 5,49 MB khi xếp theo thời gian; đổi lại bộ lọc thời gian phải đọc 98 / 100. Vì thế hãy sắp theo cột được lọc nhiều nhất. Lưu ý `lang` xếp liền nhau gần như biến mất (0,38 → 0,002 MB không nén), nhưng `crawl_ms` hết tăng đều nên lớn gấp đôi, và cả tệp ở một row group không nhỏ đi: 17,8 so với 17,5 MB.

### Cỡ row group là một đánh đổi

- **Nhỏ** thì bỏ qua mịn hơn. Nhưng mỗi nhóm thêm một phần footer: ở 1 000 hàng mỗi nhóm, footer dài 605 kB và chiếm phần lớn 0,74 MB ở trên, lại phải đọc trước mọi truy vấn. Từ điển cũng phải ghi lại ở mỗi nhóm.
- **Lớn** thì tốn bộ nhớ: người ghi phải giữ cả nhóm, người đọc giữ các column chunk đang giải mã. Đọc tuần tự cả bảng, đỉnh bộ nhớ của Arrow là 25,2 MB với một nhóm một triệu hàng, 8,2 MB với nhóm 100 000 và 1,1 MB với nhóm 10 000 (từng lô 1 000 hàng, một luồng). Đặt `buffer_size` 64 KiB để đọc column chunk từng đoạn thì trường hợp đầu còn 8,8 MB.

Đặc tả gợi ý row group 512 MB–1 GB, tính cho HDFS và quét tuần tự. Hãy chọn cỡ theo số **byte** trong bảng của bạn, không theo số hàng: một triệu hàng toàn số nhỏ là vài MB, còn một triệu hàng chứa văn bản có thể là vài GB.

**Page index** cho phép row group lớn mà vẫn bỏ qua mịn: min, max và vị trí của từng page được gom gần footer. Với một row group một triệu hàng xếp theo thời gian, chỉ đọc các page có thể chứa hàng khớp (cộng từ điển) là 0,30 MB thay vì 3,65 MB, tính từ kích thước các page trong tệp. Nhưng cả hai phía phải hỗ trợ: tài liệu của pyarrow 27 nói nó ghi được page index (tắt theo mặc định) mà chưa dùng khi đọc. **Bloom filter** thì trả lời câu "giá trị này chắc chắn không có", cho cột như `doc_hash` mà min, max luôn trải khắp miền.

:::question prune-predict

## Token shard: chỗ Parquet thua

Tiền huấn luyện lấy ngẫu nhiên từng cửa sổ $n + 1$ token. Kho thử là 1 124 mục trong các tài liệu Markdown của Lab ở một commit cố định, tách bằng một BPE 16 384 token huấn luyện trên chính kho đó: 515 791 token. Mỗi mục là một hàng `list<int32>`. Với 200 vị trí ngẫu nhiên, mỗi lần lấy 1 025 token:

| Cách lưu | Kích thước (kB) | Byte đọc mỗi mẫu, không kể footer: trung bình (nhỏ nhất–lớn nhất) |
|---|---|---|
| `uint16` thô, memmap | 1 032 | 2 050 (hệ điều hành làm tròn lên theo trang) |
| Parquet zstd, 1 row group | 820 | 819 658 |
| Parquet zstd, 100 hàng mỗi nhóm | 827 | 74 453 (9 149–143 756) |
| Parquet zstd, 10 hàng mỗi nhóm | 943 | 10 805 (4 997–27 722) |

Parquet nhỏ hơn 21 % nhưng phải đọc và giải mã cả column chunk để lấy 1 025 token: nhiều hơn 5 tới 400 lần. Token thô thì vị trí của token $i$ là $2i$, không cần tra gì. Nén cũng không cứu được nhiều, vì token đã khá ngẫu nhiên: entropy của tần suất là 9,9 bit mỗi token, so với 14 bit của chỉ số trong từ điển và 16 bit thô.

Cho nên mỗi giai đoạn có định dạng riêng:

- **Parquet** cho văn bản và metadata: lọc theo ngôn ngữ, điểm, thời gian, chọn vài cột, lưu lâu dài, trao đổi.
- **Shard nhị phân + memmap** (mục 3.1, bài 3) cho token đã xếp thành dòng (mục 9.1, bài 1): đọc ngẫu nhiên, một cột.
- **Arrow IPC** ở giữa: có schema và nhiều cột, truy cập hàng bất kỳ không giải mã, đổi lại lớn hơn vì không mã hóa.

:::question which-format

## Schema thay đổi theo thời gian

Mỗi tệp mang schema của riêng nó, nên một thư mục tích lũy qua nhiều tháng sẽ chứa vài schema. Khi mở cả thư mục, `pyarrow.dataset` mặc định lấy schema của tệp **đầu tiên**. Thử với hai tệp:

| Tệp sau khác ở chỗ | Kết quả |
|---|---|
| thêm cột `lang` | cột mới **biến mất**, không báo lỗi |
| đổi tên `n` thành `n_tokens` | `n` là null ở mọi hàng của tệp sau, không báo lỗi |
| `n` từ `int32` lên `int64`, có giá trị lớn | báo `ArrowInvalid` khi gặp giá trị không vừa |

Vậy hãy giữ schema chung ở một chỗ, đưa nó vào lúc đọc, và kiểm tra mỗi tệp trước khi nhận. Thêm cột được phép null là thay đổi an toàn: tệp cũ trả về null. Đổi tên hay đổi nghĩa một cột là bỏ cột cũ và thêm cột mới; dữ liệu cũ phải ghi lại, việc mà bài 2 gọi là backfill.

## Bài tập

Viết `columnar.py`: xếp bit, bộ mã hóa và giải mã run, dictionary page, cột danh sách với slice, đổi qua lại giữa offsets và level, thống kê và bỏ qua row group. Phần khung tệp (Thrift, footer) có sẵn, nên các byte của bạn thành một tệp Parquet thật.

Test kiểm tra ví dụ của đặc tả và đúng tám byte ở trên; các page do pyarrow ghi, theo cả hai phiên bản data page của đặc tả (V1 và V2, khác nhau ở header và chỗ đặt level); tệp ghi bằng hàm của bạn được pyarrow đọc lại; run bị cụt, chỉ số ngoài từ điển và level vô lý phải báo lỗi; slice không chép; và trên 400 bảng ngẫu nhiên có null và NaN, việc bỏ qua không bao giờ làm mất một hàng khớp.

:::exercise columnar-encoding

## Tóm tắt

- Arrow là vài vùng nhớ liền mạch cho mỗi cột; slice, view và memory map không chép, còn lọc, nối, phần lớn phép ép kiểu và null khi sang NumPy thì có. Kiểm bằng địa chỉ.
- Parquet mã hóa rồi mới nén. Từ điển cộng run rất hiệu quả khi ít giá trị khác nhau, và tốn thêm chỗ khi giá trị là duy nhất.
- Repetition level mở hàng, definition level phân biệt null, rỗng và có giá trị.
- Thống kê chỉ dùng để chứng minh không có hàng khớp; coi chừng NaN và thống kê vắng mặt. Thứ tự hàng quyết định bỏ qua được bao nhiêu, cỡ row group quyết định mịn tới đâu với giá nào.
- Quét và lọc thì dùng Parquet; lấy ngẫu nhiên token thì dùng shard và memmap (mục 3.1, bài 3 và mục 9.1, bài 1). Bài 2 ghi các tệp này sao cho hỏng giữa chừng vẫn an toàn.
