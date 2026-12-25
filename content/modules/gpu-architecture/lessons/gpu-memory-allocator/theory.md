# Cấp phát bộ nhớ GPU: caching allocator, phân mảnh và OOM

`torch.OutOfMemoryError` là lỗi mà ai làm việc với LLM cũng gặp, và thông báo của nó thường có một dòng khó hiểu: còn hơn 1 GiB "reserved by PyTorch but unallocated", vậy mà 950 MiB không cấp phát được. Bài này giải thích dòng đó. Bạn sẽ học các quy tắc mà PyTorch dùng để chia bộ nhớ GPU, đủ chính xác để dự đoán từng byte, rồi dùng chúng để chẩn đoán và sửa.

Mục 1.3 (bài 1 và bài 3) đã giới thiệu ý chính: PyTorch không trả bộ nhớ đã xóa về driver mà giữ lại để dùng lại. Các quy tắc dưới đây được đọc từ `c10/cuda/CUDACachingAllocator.cpp` của PyTorch 2.16.0, với tùy chọn mặc định, rồi kiểm lại trên RTX 5060 Ti.

## Vì sao phải giữ lại bộ nhớ

Mỗi phép toán PyTorch tạo một tensor kết quả, và phần lớn các tensor đó chết ngay sau vài phép toán. Một bước decode của mô hình 32 lớp vì vậy cấp phát và giải phóng hàng trăm lần. Nếu mỗi lần đều hỏi driver thì tốn bao nhiêu? Đo cấp phát rồi xóa một tensor, một lần để cache phục vụ, một lần gọi `empty_cache()` ngay sau đó để lần sau phải qua driver. Mỗi con số là thời gian CPU mỗi cặp, trung vị của 7 loạt (500 cặp hoặc 20 cặp mỗi loạt), rồi trung vị của ba tiến trình (chênh nhau dưới 20 %).

| Kích thước | Từ cache (µs) | Qua driver (µs) |
|---|---|---|
| 1 MiB | 1,74 | 379 |
| 64 MiB | 1,64 | 1 748 |
| 1 024 MiB | 1,70 | 23 057 |

Từ cache, thời gian không phụ thuộc kích thước: PyTorch chỉ sửa một bản ghi trên CPU. Qua driver, nó tăng theo kích thước, tới 23 ms cho 1 GiB. Driver còn có cái giá thứ hai: trả bộ nhớ về buộc CPU chờ GPU làm xong các kernel đang xếp hàng, trong khi bình thường CPU chỉ xếp kernel vào hàng rồi chạy tiếp. PyTorch vì vậy xin từng mảng lớn và tự chia.

Cái giá của việc tự chia là có hai con số khác nhau, và nhầm chúng là nguồn của phần lớn hiểu lầm về OOM:

- **allocated** (`torch.cuda.memory_allocated()`): byte đang giao cho các tensor còn sống, sau khi làm tròn.
- **reserved** (`torch.cuda.memory_reserved()`): byte PyTorch đã xin từ driver và đang giữ, dù có tensor nằm trong đó hay không.

## Quy tắc kích thước

Có hai bước làm tròn, một cho tensor và một cho mảng xin từ driver.

**Tensor** được làm tròn lên bội của 512 byte. Tensor một phần tử vẫn chiếm 512 byte.

**Mảng xin từ driver** gọi là **segment**. PyTorch chỉ xin segment mới khi không có chỗ trống nào vừa, và kích thước tùy theo yêu cầu đã làm tròn $s$:

1. $s \le 1$ MiB: segment 2 MiB, thuộc **pool nhỏ**.
2. $1 \text{ MiB} < s < 10$ MiB: segment 20 MiB, thuộc **pool lớn**.
3. $s \ge 10$ MiB: segment bằng $s$ làm tròn lên bội của 2 MiB, cũng thuộc pool lớn.

Hai pool không bao giờ dùng chung segment. Nhờ vậy vài tensor nhỏ sống lâu không nằm rải rác trong các mảng lớn. Bảng sau là số đo trên GPU, mỗi dòng một tensor trong một cache rỗng:

| Yêu cầu (byte) | allocated (byte) | reserved |
|---|---|---|
| 1 | 512 | 2 MiB |
| 513 | 1 024 | 2 MiB |
| 1 MiB | 1 MiB | 2 MiB |
| 1 MiB + 1 | 1 049 088 | 20 MiB |
| 10 MiB − 512 | 10 485 248 | 20 MiB |
| 10 MiB | 10 MiB | 10 MiB |
| 10 MiB + 1 | 10 486 272 | 12 MiB |

Hãy nhìn dòng 3 và 4: thêm **một byte** làm reserved nhảy từ 2 lên 20 MiB. Với mô hình lớn điều này không đáng kể, nhưng nó giải thích vì sao một mô hình thử nghiệm bé xíu đã giữ vài chục MiB.

:::question rounded-size

:::question segment-size

## Tìm, cắt, gộp

Trong một segment, bộ nhớ là một dãy khối liền nhau, mỗi khối hoặc đang dùng hoặc trống. Ba thao tác quyết định mọi thứ:

**Tìm (best fit).** Trong các khối trống của đúng pool, chọn khối **nhỏ nhất** còn đủ chỗ. Bằng nhau thì chọn segment được xin trước, rồi địa chỉ thấp hơn. Khối nhỏ nhất để dành khối lớn cho yêu cầu lớn.

**Cắt (split).** Khối tìm được thường lớn hơn cần thiết. PyTorch cắt phần dư thành một khối trống mới khi nó đủ đáng giữ: từ 512 byte trở lên ở pool nhỏ, **lớn hơn 1 MiB** ở pool lớn. Nếu không cắt, tensor nhận cả khối, và allocated tính cả phần thừa: yêu cầu 11 MiB nằm trọn trong segment 12 MiB và được tính là 12 MiB.

**Gộp (merge).** Khi một tensor bị xóa, khối của nó gộp với khối trống liền kề ở hai bên, nếu có. Chỉ trong cùng segment: hai segment là hai lần xin riêng từ driver, không chắc nằm cạnh nhau, nên không bao giờ gộp.

:::question split-or-not

**Đi từng bước.** Cache rỗng, ba yêu cầu 5 MiB. Yêu cầu đầu xin segment 20 MiB và cắt: `[5 dùng][15 trống]`. Hai yêu cầu sau lấy từ phần trống: `[5 dùng][5 dùng][5 dùng][5 trống]`. Xóa tensor đầu và tensor thứ ba:

`[5 trống][5 dùng][10 trống]`

Khối thứ ba đã gộp với phần cuối. Bây giờ allocated là 5 MiB, reserved là 20 MiB, và có 15 MiB trống. Yêu cầu 12 MiB có vừa không? Không: khối trống lớn nhất là 10 MiB. PyTorch phải xin thêm segment 12 MiB dù đang giữ 15 MiB trống. Xóa nốt tensor ở giữa thì cả ba gộp thành một khối 20 MiB.

## Phân mảnh

Tình trạng vừa rồi gọi là **phân mảnh** (fragmentation): tổng chỗ trống đủ nhưng không có khối nào đủ. Nó cũng xảy ra với heap của CPU (mục 1.3, bài 1), nhưng trên GPU nặng hơn vì hai lý do. Tensor của LLM lớn so với tổng bộ nhớ, nên chỉ vài chỗ hở là hết đường. Và một địa chỉ đã giao thì không dời được: PyTorch không thể dồn các tensor lại, vì các kernel đang xếp hàng đã giữ địa chỉ của chúng.

Có thêm một hệ quả ở tầng segment. Driver chỉ nhận lại **cả** segment. Một segment 1 000 MiB chứa đúng một tensor 1 MiB còn sống thì không trả được, và 999 MiB còn lại chỉ có ích cho yêu cầu vừa vào các mảnh của nó. PyTorch đếm phần này trong `inactive_split_bytes`: các khối trống nằm trong segment đã bị cắt.

**Một kịch bản OOM.** Giới hạn PyTorch ở 4 096 MiB (`set_per_process_memory_fraction`), rồi:

| Bước | allocated (MiB) | reserved (MiB) | inactive split (MiB) |
|---|---|---|---|
| Bốn tensor 1 000 MiB | 4 000 | 4 000 | 0 |
| Xóa cả bốn | 0 | 4 000 | 0 |
| Thêm 100 MiB | 100 | 4 000 | 900 |
| Thêm 950 MiB | 1 050 | 4 000 | 950 |
| Thêm 950 MiB | 2 000 | 4 000 | 1 000 |
| Thêm 950 MiB | 2 950 | 4 000 | 1 050 |
| Thêm 950 MiB | **OOM** | 4 000 | 1 050 |

Tensor 100 MiB vào segment đầu tiên, và nó làm hỏng segment đó: còn 900 MiB, không đủ cho 950. Ba tensor 950 MiB tiếp theo lấy ba segment còn lại, mỗi cái thừa 50 MiB. Tới tensor cuối, chỗ trống là $900 + 3 \cdot 50 = 1\,050$ MiB, nhiều hơn yêu cầu, nhưng khối lớn nhất là 900. Và PyTorch không xin thêm được: $4\,000 + 950 > 4\,096$.

:::question memory-numbers

## Khi không còn chỗ

Trước khi báo lỗi, PyTorch thử theo thứ tự sau:

1. Tìm khối trống vừa trong pool.
2. Không có thì xin segment mới từ driver.
3. Driver từ chối, hoặc vượt giới hạn: tăng bộ đếm `num_alloc_retries`, trả về driver **mọi segment đang trống hoàn toàn** của cả hai pool, rồi xin lại.
4. Vẫn không được thì ném `OutOfMemoryError`.

Bước 3 chính là việc `torch.cuda.empty_cache()` làm. Vì vậy lời khuyên quen thuộc "gặp OOM thì gọi `empty_cache()`" gần như vô ích ở đúng lúc lỗi xảy ra: PyTorch đã tự làm rồi. Chạy lại kịch bản trên và gọi `empty_cache()` ngay trước yêu cầu cuối: reserved vẫn là 4 000 MiB, vì không segment nào trống hoàn toàn, và lỗi vẫn thế. Nhưng gọi nó **sớm hơn**, ngay sau khi xóa bốn tensor đầu, thì cả bốn segment còn nguyên và được trả hết; sau đó mỗi yêu cầu có segment vừa khít và tensor 950 MiB cuối cùng thành công, với 3 900 MiB allocated và reserved. Thời điểm mới là điều quyết định.

`empty_cache()` còn hai công dụng thật: nhường bộ nhớ cho tiến trình khác, và làm sạch giữa hai giai đoạn có kích thước tensor khác hẳn nhau. Gọi nó trong mỗi bước là sai lầm, vì mỗi lần cấp phát sau đó lại trả giá của cột "Qua driver".

:::question retry-order

**Đọc thông báo lỗi.** Lỗi của kịch bản trên, bỏ bớt phần giữa:

```text
CUDA out of memory. Tried to allocate 950.00 MiB. [...] 4.00 GiB allowed; Of the allocated
memory 2.88 GiB is allocated by PyTorch, and 1.03 GiB is reserved by PyTorch but unallocated.
```

Đổi về MiB: 2,88 GiB là 2 950 MiB allocated, 1,03 GiB là $4\,000 - 2\,950 = 1\,050$ MiB. Số sau "Tried to allocate" là kích thước **segment** định xin, không phải của tensor: thiếu chỗ cho một tensor 2 MiB thì thông báo ghi 20 MiB. Cách đọc chỉ có hai nhánh:

- Phần "reserved but unallocated" **nhỏ** so với yêu cầu: bộ nhớ thật sự đầy. Giảm batch, độ dài chuỗi hay độ chính xác, dùng activation checkpointing (mục 5.3, bài 3), hoặc tìm tensor bị giữ quên. Đổi tùy chọn của bộ cấp phát không cứu được.
- Phần đó **bằng hoặc lớn hơn** yêu cầu: phân mảnh. Đọc phần tiếp theo.

Tensor bị giữ quên thường là `loss` được cộng dồn mà không gọi `.item()`, kéo theo cả đồ thị autograd (mục 5.1, bài 1), hoặc một biến cục bộ mà ngoại lệ đang giữ: trong khối `except`, traceback còn trỏ tới mọi biến của hàm lỗi, nên hãy thử lại **sau khi** đã ra khỏi khối đó. Khi không đoán được, `torch.cuda.memory._record_memory_history()` rồi `_dump_snapshot()` ghi lại từng lần cấp phát kèm stack trace, xem tại `pytorch.org/memory_viz`.

:::question oom-diagnosis

## Cách sửa

Chạy cùng kịch bản với từng cách:

| Cách | Tensor 950 MiB cuối | reserved cuối (MiB) |
|---|---|---|
| Mặc định | OOM | 4 000 |
| `empty_cache()` ngay trước yêu cầu cuối | OOM | 4 000 |
| `empty_cache()` ngay sau khi xóa bốn tensor đầu | thành công | 3 900 |
| `max_split_size_mb:200` | thành công | 3 900 |
| `expandable_segments:True` | thành công | 4 000 |

**`expandable_segments:True`** đổi chính quy tắc gây ra vấn đề. Thay vì nhiều segment có kích thước cố định, PyTorch dành một dải địa chỉ ảo rất dài rồi ánh xạ dần các trang bộ nhớ thật vào đó, như page table ở mục 13.1, bài 1: trang 20 MiB cho pool lớn, 2 MiB cho pool nhỏ. Mọi khối lớn nằm trong cùng một dải nên gộp được với nhau, và các trang trống ở giữa trả được riêng. Bật bằng biến môi trường `PYTORCH_ALLOC_CONF=expandable_segments:True` (tên cũ `PYTORCH_CUDA_ALLOC_CONF` vẫn dùng được) trước khi tiến trình chạm vào GPU. Nó không chữa mọi phân mảnh: một tensor nhỏ nằm giữa dải vẫn chia đôi chỗ trống quanh nó.

**`max_split_size_mb`** cấm cắt các khối lớn hơn ngưỡng. Ở đây tensor 100 MiB không được cắt segment 1 000 MiB nữa, nên PyTorch trả bớt một segment trống và xin đúng 100 MiB. Cái giá là nhiều lần gọi driver hơn. Hãy thử nó sau `expandable_segments`.

**Không tạo ra vấn đề** là cách tốt nhất, và KV cache là ví dụ quan trọng nhất. Cách viết tự nhiên khi decode là nối thêm key và value của token mới vào tensor cũ bằng `torch.cat` (mục 8.3–8.6, bài 4 đã tính số lần chép). Nhưng `cat` không nối tại chỗ: nó cấp phát tensor **mới** dài hơn, sao chép, rồi tensor cũ mới bị xóa. Tại thời điểm sao chép, cả hai cùng sống. Với cache đi từ $n - 1$ lên $n$ token, đỉnh là

$$(n - 1) + n = 2n - 1 \text{ token, gần gấp đôi thứ cần giữ.}$$

Tệ hơn nữa, tensor cũ luôn **nhỏ hơn** tensor tiếp theo, nên chỗ nó để lại không bao giờ đủ cho lần sau. Đo với 150 bước, mỗi bước thêm 10 MiB, giới hạn 4 096 MiB, mặc định của PyTorch:

| Cách viết | Cần giữ (MiB) | Đỉnh allocated (MiB) | Đỉnh reserved (MiB) | Số lần phải dọn cache |
|---|---|---|---|---|
| `torch.cat` mỗi bước | 1 500 | 3 000 | 4 090 | 46 |
| Cấp phát 1 500 MiB một lần, ghi vào từng phần | 1 500 | 1 510 | 1 510 | 0 |

Đỉnh 3 000 gồm tensor cũ 1 490, tensor mới 1 500 và phần 10 MiB đang được nối. `cat` đã chạm trần 4 GiB và chỉ sống sót nhờ bước 3 ở trên, 46 lần. `expandable_segments` không cứu được ở đây: đỉnh allocated vẫn là 3 000 vì hai tensor thật sự cùng sống. Tổng số byte sao chép cũng tăng theo bình phương số bước, như mảng động không nhân đôi ở mục 1.1, bài 1.

:::question growing-cache-peak

## Nhiều chuỗi cùng lúc

Cấp phát trước giải quyết một chuỗi. Khi phục vụ nhiều request, mỗi chuỗi dài một kiểu và kết thúc vào lúc bất kỳ, tức là đúng loại tải làm bộ nhớ phân mảnh. Để thấy độ lớn, dùng chính bộ cấp phát của bài tập (nó khớp PyTorch từng bước) làm một mô phỏng.

GPU giả có 8 GiB. Mỗi chuỗi cấp phát trọn 32 tensor KV, một cho mỗi lớp, 4 KiB mỗi token (cỡ của Llama 3 8B ở BF16), độ dài đều trong khoảng 256–4 096 token. Ở mỗi bước trong 120 bước, nhận chuỗi mới chừng nào tổng allocated còn dưới một giới hạn, rồi cho một chuỗi ngẫu nhiên kết thúc. Bảng đếm số chuỗi bị OOM dù còn dưới giới hạn, trung vị và khoảng của 8 seed:

| Giới hạn allocated | Độ dài chính xác | Làm tròn lên bội của 256 token | Làm tròn lên bội của 1 024 token |
|---|---|---|---|
| 70 % | 0 (0–0) | 0 (0–0) | 0 (0–0) |
| 80 % | 1 (0–3) | 0 (0–0) | 0 (0–0) |
| 90 % | 34 (22–47) | 9,5 (2–36) | 8,5 (3–26) |
| 95 % | 84 (74–94) | 42 (30–52) | 28 (11–45) |

Để không gặp OOM, tải này chỉ dùng được khoảng 70–80 % bộ nhớ. Làm tròn độ dài giúp nhiều, vì chỗ của chuỗi vừa xong khớp với nhiều chuỗi sau hơn, nhưng phần làm tròn lại là bộ nhớ bỏ phí bên trong mỗi tensor. Đẩy ý này tới cùng, nếu **mọi** khối có cùng một kích thước nhỏ thì khối nào trống cũng dùng được cho bất kỳ ai, và phân mảnh giữa các khối biến mất. Đó là điểm xuất phát của PagedAttention: engine cấp phát toàn bộ KV cache một lần khi khởi động, rồi tự chia thành các khối cố định (mục 18.1, bài 1).

## Ngoài tầm nhìn của bộ cấp phát

`nvidia-smi` luôn báo nhiều hơn `memory_reserved()`. Trên máy Lab, trước khi PyTorch cấp phát byte nào, `torch.cuda.mem_get_info()` đã cho thấy 1 125 MiB trong 16 283 MiB không còn trống: màn hình của Windows, các tiến trình khác, và **context** CUDA của chính tiến trình, tức trạng thái mà driver giữ trên GPU cho mỗi tiến trình dùng nó. Sau đó cấp phát 1 000 MiB làm chỗ trống giảm đúng 1 000. Nhưng phép nhân ma trận đầu tiên làm nó giảm thêm 102 MiB, trong khi reserved chỉ tăng 34: 68 MiB còn lại do thư viện nạp ngoài bộ cấp phát.

## Theo dõi bộ nhớ của một chương trình

**Đo đỉnh, không đo lúc nghỉ.** `memory_allocated()` gọi giữa hai bước cho con số lúc các tensor tạm đã chết, còn OOM xảy ra ở lúc chúng cùng sống. Với `cat` ở trên, đo giữa hai bước chỉ thấy tối đa 1 500 MiB trong khi đỉnh là 3 000. Cách đo đúng là `torch.cuda.reset_peak_memory_stats()` trước đoạn cần đo rồi `max_memory_allocated()` và `max_memory_reserved()` sau nó, chạy với đầu vào **lớn nhất** mà bạn định cho phép: batch lớn nhất, prompt dài nhất. Khi huấn luyện, hãy tính cả lần `step()` đầu tiên của optimizer, vì AdamW chỉ cấp phát hai trạng thái của nó ở đó.

Độ dài thay đổi cũng làm reserved tăng dần dù allocated không đổi, vì mỗi độ dài mới lại cắt các khối theo một cách khác. Nên chạy thử batch lớn nhất **trước tiên**: các segment được xin ở kích thước lớn nhất ngay từ đầu, và phần lớn batch nhỏ hơn sau đó nằm vừa trong chúng.

Mỗi tiến trình có context riêng và cache riêng, và cache của tiến trình này vô hình với tiến trình kia. Vì vậy khi chia một GPU cho nhiều tiến trình, hoặc khi đặt một engine ở mức dùng 95 % bộ nhớ, hãy chừa phần này ra. Ba con số để ghi lại khi theo dõi một dịch vụ là allocated, reserved và chỗ trống từ `mem_get_info()`: allocated tăng mãi là rò rỉ tensor; reserved xa allocated là phân mảnh; chỗ trống giảm khi cả hai đứng yên là ai đó khác.

## Bài tập

Bạn sẽ viết lại bộ cấp phát trong `caching_allocator.py`, chạy trên một GPU giả chỉ gồm sổ sách:

- `round_size` và `segment_size`: hai bước làm tròn.
- `_best_fit`, `_occupy`, `_merge_free` và `free`: tìm, cắt, gộp.
- `_reserve` và `empty_cache`: xin segment, dọn rồi thử lại, và OOM.

Test kiểm tra từng ngưỡng ở cả hai phía, quy tắc phân xử khi bằng nhau, gộp trái, phải và hai bên, xóa hai lần, kịch bản OOM của bài, và các bất biến trên 1 500 lệnh ngẫu nhiên. Sau cùng là bốn chuỗi lệnh đã ghi từ PyTorch 2.16.0 thật trên RTX 5060 Ti, gồm một chuỗi sát trần bộ nhớ với 54 lần OOM: ở mỗi bước, allocated, reserved, inactive split, số segment và số lần thử lại phải khớp từng byte.

:::exercise caching-allocator

## Tóm tắt

- PyTorch giữ bộ nhớ đã xóa vì hỏi driver chậm hơn hàng trăm tới hàng chục nghìn lần. allocated là phần tensor đang dùng, reserved là phần đang giữ.
- Tensor làm tròn lên 512 byte; segment là 2 MiB, 20 MiB hoặc bằng yêu cầu; khối trống chỉ gộp trong cùng segment, và chỉ segment trống hoàn toàn mới trả được.
- OOM có hai loại. "Reserved but unallocated" nhỏ là đầy thật; bằng hoặc lớn hơn yêu cầu là phân mảnh, và `expandable_segments:True` là thứ nên thử trước.
- Nối dài một tensor cần gần gấp đôi bộ nhớ của nó. KV cache nên được cấp phát trước (mục 8.3–8.6, bài 4), và mục 18.1, bài 1 chia nó thành khối cố định cho nhiều request.
