# Pipeline dữ liệu chạy lại được

Mục 9.1, bài 1 đã đi từ trang web tới batch: lọc, khử trùng lặp, token hóa, đóng gói. Mỗi bước đúng khi chạy trọn vẹn một lần, nhưng thực tế chúng chạy trên hàng nghìn phần dữ liệu, trong nhiều ngày, trên những máy có lúc chết. Rồi người ta sửa luật lọc và phải chạy lại, và sáu tháng sau có người hỏi mô hình này đã học trên đúng những hàng nào.

Bài này xây một pipeline trả lời được ba câu: **hỏng ở bất kỳ đâu thì chạy lại có ra đúng kết quả không, đổi một thứ thì phải tính lại những gì, và dữ liệu xấu bị chặn ở đâu**.

## Đồ thị các task trên từng partition

Chia dữ liệu thành **partition** (phân vùng), chẳng hạn theo ngày. Một **task** là một bước trên một partition: `clean/17` đọc `raw/17` và ghi kết quả của ngày 17. Task và các đầu vào của nó thành một DAG, chạy theo thứ tự topo (mục 1.2, bài 2). Một task như khử trùng lặp toàn kho thì nhận mọi partition.

Partition cho ba thứ: chạy song song, chạy lại **một** phần khi hỏng, và tính lại một phần khi dữ liệu của ngày đó đổi. Để được vậy, task phải **tất định**: cùng đầu vào, cùng tham số thì cùng kết quả. Những thứ phá tính chất này:

- đọc "dữ liệu mới nhất" thay vì một partition có tên;
- gọi giờ hiện tại, hay bộ sinh số ngẫu nhiên không có seed từ tham số;
- phụ thuộc thứ tự duyệt của tập hợp hay của thư mục;
- gọi một dịch vụ hay một mô hình có thể trả lời khác ở lần sau. Khi không tránh được, hãy lưu câu trả lời thành dữ liệu nguồn rồi làm tiếp từ đó.

## Bốn chỗ có thể chết

Một bảng đã có ngày A (hai hàng). Task thêm ngày B (bốn hàng) và tiến trình bị giết tại một trong bốn thời điểm. Chương trình điều phối (**orchestrator**) chỉ biết task không báo xong, nên chạy lại nó. Ba cách ghi, mỗi ô là số hàng của ngày B mà người đọc thấy **sau lần chết → sau lần chạy lại** (đúng là 4):

| Chết lúc | Nối vào một tệp | Ghi đè tệp của ngày B | Ghi chỗ mới rồi công bố |
|---|---|---|---|
| Trước khi ghi | 0 → 4 | 0 → 4 | 0 → 4 |
| Đang ghi | 2 → **6** | **2** → 4 | 0 → 4 |
| Ghi xong, chưa công bố | – | – | 0 → 4 |
| Xong hết, chưa kịp báo | 4 → **8** | 4 → 4 | 4 → 4 |

**Nối thêm (append)** hỏng vì lần chạy hai không biết lần một đã làm tới đâu. Ngay cả khi dữ liệu đã đủ, chỉ cần lời báo "xong" bị mất là có bản sao. Một nghìn task, mỗi task có 1 % khả năng mất lời báo: trung bình 10 partition bị nhân đôi, và khả năng không cái nào bị là $0{,}99^{1000} = 0{,}004$ %.

**Ghi đè đúng tệp của partition** là **idempotent**: chạy hai lần cũng như một lần. Nhưng trong lúc ghi, và từ lúc chết tới lúc chạy lại, người đọc thấy nửa ngày B mà không có dấu hiệu gì. Nếu là Parquet thì tệp thiếu footer (bài 1): lỗi rõ ràng, nhưng vẫn ở phía người đọc.

**Ghi chỗ mới rồi công bố** không có hai lỗi đó. Người đọc không bao giờ dò thư mục; họ bắt đầu từ một **con trỏ** tên `current`, nói phiên bản hiện hành gồm những tệp nào. Quy trình:

1. Ghi tệp ở một đường dẫn tạm **riêng của lần chạy này** (lần trước tưởng đã chết có thể vẫn đang ghi), rồi đổi sang tên cuối cùng, đặt theo hash nội dung. Nội dung khác thì tên khác, nên tệp đã có tên cuối không bao giờ bị sửa.
2. Khi **mọi** tệp đã có, thay con trỏ bằng một thao tác nguyên tử.

Trên đĩa sau mỗi lần chết, theo thứ tự bốn dòng của bảng: chưa có gì mới; một tệp tạm dở; một tệp hoàn chỉnh chưa ai trỏ tới; phiên bản mới trọn vẹn. Ba trường hợp đầu người đọc vẫn thấy phiên bản **cũ, đầy đủ**. Lần chạy lại bỏ qua tệp tạm dở, dùng lại tệp hoàn chỉnh và công bố.

:::question crash-append

### Thao tác nguyên tử là gì, trên hệ nào

**Nguyên tử** nghĩa là ai đọc cũng thấy trạng thái trước hoặc trạng thái sau, không thấy gì ở giữa. Trên một hệ thống tệp POSIX, đó là `os.replace`. Còn `fsync` lo việc khác: dữ liệu còn đó sau khi mất điện (mục 3.1, bài 3). Lần chạy lại tin vào tên cuối cùng, nên phải `fsync` mỗi tệp **trước** khi đổi tên nó, và `fsync` thư mục trước khi ghi thứ trỏ tới nó.

Bucket S3 thông thường không có đổi tên (chỉ directory bucket có `RenameObject`). Ở đó một lần `PUT` hoặc xong cả đối tượng hoặc không có gì, nên ghi thẳng vào tên cuối. Việc đổi con trỏ dùng ghi có điều kiện: `If-None-Match: *` chỉ ghi khi khóa chưa tồn tại, `If-Match` chỉ ghi khi ETag của đối tượng vẫn là ETag ta đã đọc. Không thỏa thì trả mã 412, và ghi đồng thời có thể trả 409. Gặp 412 sau một lần timeout thì hãy đọc lại con trỏ trước: có thể chính lần ghi đầu của ta đã thành công.

Apache Iceberg (đặc tả ở bản 1.12.0) dựng cả một định dạng bảng trên ý này: mỗi thay đổi tạo một tệp metadata mới, và commit là đổi con trỏ từ metadata cũ sang mới.

Điều kiện "vẫn đúng phiên bản đã đọc" cần thiết khi có **hai** người ghi. Nếu cả hai đọc phiên bản 5, mỗi người thêm một ngày rồi ghi đè con trỏ, ngày của người trước biến mất. Phiên bản đem so phải là phiên bản đọc lúc **bắt đầu** chạy; đọc ngay trước khi ghi thì một lần chạy cũ và chậm vẫn đè được lên kết quả mới hơn. Bài tập giả định chỉ một tiến trình ghi, nên dùng tên tạm cố định và không so phiên bản; nhiều máy cùng ghi thì xem mục 26.1.

Orchestrator thường chỉ hứa **at-least-once**: mỗi task được chạy ít nhất một lần. Không ai hứa được đúng một lần, vì chết trước hay sau khi xong nhìn từ ngoài giống nhau (mục 10.3, bài 2). Nhưng *chạy nhiều lần* cộng *công bố idempotent* cho **một tác dụng**. Tác dụng ra ngoài kho, như gửi email hay gọi API có tính tiền, không nằm trong lời hứa này và cần khóa idempotency riêng.

:::question publish-order

## Fingerprint: khi nào kết quả cũ còn dùng được

Chết ở task thứ 900 trong 1 000 task thì không ai muốn làm lại 899 task. So thời gian sửa tệp thì không đáng tin: sao chép làm đổi thời gian mà không đổi nội dung, còn sửa tham số thì không đổi thời gian tệp nào.

**Fingerprint** của một task là hash của mọi thứ quyết định kết quả:

$$F(t) = H\big(\text{tên},\ \text{phiên bản code},\ \text{tham số},\ F(\text{đầu vào}_1), \dots, F(\text{đầu vào}_k)\big)$$

Với dữ liệu nguồn, $F$ là hash của nội dung, tính trên đúng những byte mà task sẽ đọc: nguồn còn đổi được trong lúc chạy thì phải chép ra một bản cố định trước. Vì fingerprint đầu vào nằm trong hash, một thay đổi ở đâu cũng lan tới **mọi** thứ phía sau và **không** chạm tới thứ gì khác. Git làm điều tương tự với commit và tree (mục 0.2, bài 1); thư viện `datasets` của Hugging Face (bản 5.2.0) cũng tính fingerprint mới từ fingerprint cũ và hash của phép biến đổi.

Mỗi task xong thì ghi một **manifest** tại `manifests/<task>/<fingerprint>`: fingerprint của đầu vào, số hàng, và hash của tệp kết quả. Manifest được ghi **sau cùng**, nên nó tồn tại nghĩa là task đã xong. Chạy lại chỉ là: với mỗi task, có manifest cho fingerprint này **và** các tệp nó nhắc tới vẫn còn thì dùng lại, không thì chạy. Phải kiểm cả tệp, vì bước dọn (ở dưới) cũng có thể chết giữa chừng.

Kho thử có 30 ngày, mỗi ngày ba task nối tiếp (`extract` → `clean` → `count`), cộng ba task toàn kho: `dedup` đọc mọi `clean`, `shards` đọc `dedup`, `stats` đọc mọi `count`. Tổng 93 task. Số task phải chạy lại:

| Thay đổi | Phải chạy |
|---|---|
| Không gì cả | 0 |
| Thêm hàng tới muộn vào ngày 17 | 6: ba task của ngày 17, ba task toàn kho |
| Sửa luật trong `clean` | 63: 30 `clean`, 30 `count`, 3 toàn kho |
| Sửa cách chia `shards` | 1 |
| Sửa `extract` | 93 |

Tính lại kết quả của nhiều ngày cũ bằng code mới gọi là **backfill**. Với fingerprint thì chỉ cần đổi phiên bản rồi chạy: các partition cần tính tự lộ ra. Quay lại phiên bản cũ thì không phải chạy gì, chừng nào manifest và tệp cũ chưa bị dọn.

:::question invalidate

### Fingerprint sai theo hai kiểu

**Thiếu một thứ có ảnh hưởng**: kết quả cũ được dùng lại dù đã sai. Hay gặp nhất là quên tăng phiên bản khi sửa code, sau đó là phiên bản thư viện, tệp tokenizer, danh sách từ cấm đọc từ đường dẫn cố định. Cách phòng: hash luôn những tệp đó như dữ liệu nguồn, và lấy phiên bản code từ commit (khi không còn sửa đổi chưa commit) cùng lock file (mục 0.3, bài 2).

**Thừa một thứ không ảnh hưởng**: tính lại vô ích. Đưa số worker, đường dẫn tạm hay giờ chạy vào tham số thì fingerprint không bao giờ trùng. Hỏng kiểu này chỉ tốn tiền, còn kiểu trên thì sai âm thầm; khi phân vân, hãy đưa vào.

Có một cách khác là hash **nội dung** của đầu vào thay cho fingerprint của nó. Khi đó sửa `clean` mà kết quả không đổi byte nào thì các task sau được bỏ qua. Đổi lại, không lập được kế hoạch trước khi chạy, vì phải có kết quả mới biết hash. Bài tập dùng cách thứ nhất, nên `plan` lập được danh sách mà không chạy gì.

## Phiên bản, lineage và xóa

Con trỏ `current` chỉ tới một **snapshot**: danh sách (task, fingerprint) bất biến. `current` bị thay ở lần công bố sau, nên hãy lưu thêm mỗi danh sách thành một tệp riêng, đặt tên theo hash của nó, **trước** khi đổi con trỏ, và ghi hash ấy cùng mỗi lần huấn luyện (mục 12.1, bài 1). Sáu tháng sau vẫn mở lại được đúng dữ liệu, miễn là snapshot còn được giữ. Ghi "bảng `train` ngày 3 tháng 5" thì không mở lại được, vì bảng đó đã bị ghi đè. (Bài tập làm gọn: danh sách chỉ nằm trong `current`.)

Một công việc đọc nhiều dataset phải đọc `current` **một lần** rồi đi theo các tên trong đó; đọc hai lần có thể nhận hai phiên bản.

**Lineage** là đi ngược các manifest: từ dữ liệu huấn luyện, qua từng task, tới hash của từng partition nguồn. Nó trả lời "mô hình này có học từ đợt thu thập bị lỗi không", và chiều ngược lại, "partition này đã vào những phiên bản nào". Muốn tới từng hàng thì mỗi hàng phải mang theo id nguồn xuyên suốt, kể cả qua khử trùng lặp.

Giữ mãi mọi phiên bản thì tốn chỗ, và mâu thuẫn với một nghĩa vụ khác: khi có yêu cầu **xóa** dữ liệu của một người, dữ liệu còn trong snapshot cũ là chưa xóa. Thứ tự làm:

1. Ghi id vào danh sách loại trừ mà bước thu thập áp dụng **trước** khi ghi partition nguồn, chờ đợt đang chạy xong, rồi mới xóa ở nguồn. Làm ngược lại thì một đợt chen giữa đưa nó trở lại. Tìm cả các bản trùng nội dung mang id khác: bỏ một bản thì bước khử trùng lặp có thể giữ bản kia.
2. Chạy lại **và công bố**; chỉ phải tính các partition có id đó và những gì phía sau chúng.
3. Bỏ các snapshot chứa dữ liệu cũ khỏi danh sách giữ, rồi dọn mọi tệp không còn snapshot nào tới được, cả vùng cách ly, bản chép cố định của nguồn, bản sao lưu, và các version cũ nếu bucket bật versioning.
4. Dùng lineage liệt kê các mô hình đã học từ dữ liệu đó. Trọng số không đổi khi tệp bị xóa; xử lý chúng ra sao là một quyết định riêng.

Thời điểm dọn cũng quan trọng: một lần chạy đang dở có những tệp hoàn chỉnh mà chưa snapshot nào trỏ tới. Luật hay gặp, chỉ xóa tệp cũ hơn thời gian chạy dài nhất, **sai** khi lần chạy còn dùng lại kết quả cũ: quay về phiên bản trước, các tệp nó cần đã cũ mà chưa ai trỏ tới, bị dọn ngay trước lúc công bố, và `current` trỏ vào chỗ trống.

Luật đúng: **bước dọn cũng là một người ghi**. Nó giữ cùng một khóa mà mỗi lần chạy giữ từ lúc tìm kết quả cũ tới lúc công bố xong, rồi xóa những gì không tới được từ các snapshot đang giữ.

Thử với kho của bài tập, cho bước dọn chen vào mọi thời điểm của lần chạy quay về phiên bản cũ: theo tuổi tệp thì 4 trong 5 thời điểm làm hỏng phiên bản vừa công bố, theo khóa thì không lần nào. Luật này giả định khóa tự nhả khi tiến trình chết nhưng không mất khi nó còn sống (khóa có hạn giờ không bảo đảm điều này, mục 26.1), và snapshot được giữ lâu hơn lần đọc dài nhất. Cái giá là task đã xong của một lần chạy chết cũng bị dọn và phải tính lại.

:::question delete-request

## Cổng chất lượng

Dữ liệu hỏng thường không làm chương trình hỏng. Một trang web đổi khuôn, `text` thành chuỗi rỗng, và pipeline vẫn chạy xong. Vì vậy kiểm tra phải là một phần của task, đứng **trước** lúc ghi manifest: không qua thì task thất bại, các task sau bị chặn, và `current` vẫn trỏ tới phiên bản tốt gần nhất. Cổng quyết định hàng nào được nhận, nên các ngưỡng của nó cũng nằm trong fingerprint.

| Kiểm tra | Bắt được | Khi vi phạm |
|---|---|---|
| Schema: đủ cột, đúng kiểu | nguồn đổi định dạng | chặn |
| Khóa có mặt và duy nhất | join nhân hàng, ghi hai lần | cách ly hàng, chặn khi quá ngân sách |
| Giá trị trong miền | đơn vị sai, điểm ngoài [0, 1] | cách ly hàng, chặn khi quá ngân sách |
| Tỉ lệ null của cột | trường bị đổi tên (bài 1) | chặn |
| Số hàng so với phiên bản trước | mất nguồn, nhân đôi | giữ lại chờ người xem |

**Cách ly (quarantine)** là đặt hàng xấu sang một tệp riêng cùng lý do, thay vì dừng cả triệu hàng vì một hàng hỏng. Nhưng phải có **ngân sách**, chẳng hạn 1 %. Nếu không, một nguồn hỏng 60 % vẫn "chạy thành công" với 40 % dữ liệu. Tỉ lệ này tính trên số hàng vào, còn tỉ lệ null tính trên số hàng được nhận.

Hai chi tiết dễ sai. So sánh với NaN luôn cho `False`, nên `x < lo or x > hi` để NaN lọt qua; viết `not lo <= x <= hi`. JSON cũng không chứa được NaN, nên hàng cách ly phải được đổi sang một dạng ghi được, nếu không chính hàng xấu đó làm hỏng cả task. Và một lô **rỗng** qua được mọi kiểm tra theo tỉ lệ, nên phải kiểm số hàng riêng.

Kiểm tra với phiên bản trước khác các kiểm tra kia: vi phạm chưa chắc là lỗi. Nguồn tăng gấp đôi vì đợt thu thập mới cũng trông như ghi hai lần. Vì vậy các task vẫn xong, chỉ việc **công bố** dừng lại. Người xem đồng ý với **đúng các fingerprint** bị giữ thì chạy lại không có giới hạn đó: mọi task được dùng lại và con trỏ được thay ngay. Fingerprint đã đổi thì phải xem lại từ đầu.

Đặt ngưỡng từ biến động của các phiên bản trước, và so với phiên bản **đã công bố** chứ không phải lần chạy gần nhất, nếu không thì chạy lại lần hai là dữ liệu bất thường trông bình thường. Nhiều lần giảm nhỏ liên tiếp vẫn lọt qua, nên thỉnh thoảng hãy nhìn cả chuỗi dài.

:::question gate-numbers

## Thời điểm xảy ra và thời điểm nhận

Log hội thoại lúc 23:59 ngày 16 có thể tới kho lúc 00:07 ngày 17. **Event time** là lúc việc xảy ra, **processing time** là lúc hệ thống nhận được. Phân vùng theo processing time thì đơn giản và không bao giờ sửa partition cũ, nhưng thống kê theo ngày bị méo, và nếu không lưu giờ nhận cùng hàng thì chạy lại hôm khác ra kết quả khác. Phân vùng theo event time thì đúng nghĩa, nhưng không biết khi nào ngày 16 đã đủ.

**Watermark** là lời phỏng đoán "mọi sự kiện trước $w$ đã tới", thường lấy bằng event time lớn nhất đã thấy trừ một khoảng chờ. Partition được đóng khi watermark vượt cuối ngày. Chờ lâu thì ít bỏ sót, nhưng kết quả ra muộn. Hàng tới sau khi đóng vẫn cần một chỗ đi: bỏ, để riêng, hay đưa vào partition cũ rồi tính lại. Với pipeline theo lô, cách cuối rẻ: đó là dòng "ngày 17" của bảng trên, 6 trong 93 task.

:::question watermark

## Nhiều máy: skew và máy chậm

Một bước chỉ xong khi partition **cuối cùng** xong. Mục 1.2, bài 2 cho chặn của list scheduling; với các task độc lập trên $W$ worker, tổng thời gian chạy $S$ và task chạy lâu nhất $d_\text{max}$ (đều tính trên máy đã nhận task), một lịch mất ít nhất

$$\max\!\Big(\frac{S}{W},\ d_\text{max}\Big),$$

và giao việc cho máy rảnh thì không quá $S/W + d_\text{max}$. Có hai nguyên nhân khiến $d_\text{max}$ lớn, với hai cách chữa.

Mô phỏng: 16 worker, tổng việc 16, nên lý tưởng là 1. Mỗi task thêm 0,002 thời gian khởi động. "Đều" là các partition bằng nhau; "Zipf" là 100 000 khóa với tần suất tỉ lệ $1/k^{1{,}2}$, băm vào các partition; "máy chậm" là một worker chạy ở 1/5 tốc độ. Với **bản sao dự phòng**, worker rảnh chạy thêm một bản của task đang chạy lâu nhất, bản nào xong trước thì lấy. Thời gian hoàn thành, trung bình trên 200 seed (trong ngoặc là nhỏ nhất–lớn nhất, giống nhau ở hai dòng Zipf; hai dòng "Đều" không đổi theo seed):

| Tình huống | 16 partition | 64 | 256 | 1 024 |
|---|---|---|---|---|
| Đều, một máy chậm | 5,00 | 1,26 | 1,26 | 1,20 |
| Đều, một máy chậm, có bản sao | 2,00 | 1,26 | 1,10 | 1,20 |
| Zipf, không máy chậm | 3,96 (3,44–5,42) | 3,60 (3,20–5,08) | 3,52 (3,15–5,08) | 3,55 (3,15–4,22) |
| Zipf, không máy chậm, có bản sao | 3,96 | 3,60 | 3,52 | 3,55 |

**Máy chậm (straggler)**: chia 64 partition thay vì 16 đã kéo từ 5,00 xuống 1,26, vì máy chậm nhận ít việc hơn. Nhưng 64 là con số may: với 80 partition, máy chậm nhận thêm một task lúc gần cuối và cả bước mất 2,00; có bản sao thì 1,21. Bản sao giúp nhiều nhất khi partition to (5,00 xuống 2,00), còn giúp ở 256 (1,26 xuống 1,10), và từ 512 thì không thêm gì.

Chia quá nhỏ thì chi phí khởi động lên: với partition đều và không máy nào chậm, 1 024 partition mất 1,13. Bài báo MapReduce (Dean và Ghemawat, 2004) khuyên dùng nhiều task hơn hẳn số máy, và đo một lần sắp xếp chậm đi 44 % khi tắt bản sao.

**Skew**: khóa phổ biến nhất chiếm 19,6 % dữ liệu, bằng 3,14 lần phần việc của một worker. Mọi hàng của nó rơi vào một partition, nên cả thêm partition lẫn bản sao đều vô ích: bản sao cũng phải làm ngần ấy việc. Phải tách khóa: thêm một hậu tố ngẫu nhiên có seed, tính từng mảnh, rồi gộp. Tách 26 khóa lớn nhất thành các mảnh không quá 1/256 dữ liệu, thời gian ở 256 partition còn 1,13 (1,06–1,31), chưa tính bước gộp. Cách này đòi phép tính gộp được (mục 3.2, bài 3); đếm và trung bình thì được, trung vị chính xác thì không.

Mô phỏng coi thời gian tỉ lệ với số hàng và bỏ qua mạng, nên nó giúp hiểu cơ chế, không dự đoán cụm máy của bạn. Bản sao cũng là hai người cùng ghi, nên cần tệp tạm riêng và công bố idempotent.

:::question straggler-or-skew

## Orchestrator làm gì cho bạn

Một orchestrator như Airflow giữ đồ thị, chạy theo lịch, thử lại khi hỏng, chạy backfill và cho xem log. Nó **không** làm cho task của bạn an toàn khi chạy lại. Tài liệu của Airflow 3.4.1 nói thẳng: coi task như giao dịch, không để lại kết quả dở, không dùng `INSERT` khi chạy lại, đọc và ghi một partition cụ thể, không gọi `now()` trong phần tính toán. Trạng thái "thành công" của nó nghĩa là tiến trình kết thúc không lỗi, không nói dữ liệu đúng.

## Bài tập

Viết `pipeline.py` bằng thư viện chuẩn: kiểm tra và xếp thứ tự đồ thị, fingerprint, cổng chất lượng có cách ly, ghi và công bố nguyên tử, chạy tiếp, lập kế hoạch tính lại, chặn khi số hàng đổi bất thường, và lineage. Kho dữ liệu nằm trong bộ nhớ và chết được ở từng thao tác.

Test kiểm tra: tiến trình bị giết ở **mọi** thời điểm (trước, giữa, sau mỗi lần ghi, trước và sau mỗi lần đổi tên), ở lần chạy đầu và ở lần cập nhật; sau mỗi lần chết người đọc chỉ thấy phiên bản cũ hay mới trọn vẹn; chạy lại cho kho giống từng byte với lần chạy không hỏng, không làm lại task đã xong. Ngoài ra là fingerprint đổi đúng phần phía sau, thứ tự lý do cách ly, ngân sách ở đúng ngưỡng, hàng NaN bị cách ly mà vẫn đọc lại được, và chu trình trong đồ thị.

:::exercise pipeline-runner

## Tóm tắt

- Ghi vào chỗ mới, ghi manifest khi task xong, rồi công bố cả phiên bản bằng một thao tác nguyên tử. Nhờ vậy chạy nhiều lần vẫn chỉ có một tác dụng trong kho; nối thêm thì không.
- Fingerprint gồm code, tham số và fingerprint đầu vào: nó cho biết phải tính lại gì. Thiếu một thứ thì sai âm thầm, thừa một thứ thì chỉ tốn.
- Snapshot bất biến cho phép tái lập và truy lineage; yêu cầu xóa phải đi tới cả snapshot cũ, và bước dọn không được chạy cùng lúc với pipeline.
- Cổng chất lượng chặn trước khi công bố, và cách ly phải có ngân sách. Chia nhỏ partition chữa máy chậm, tách khóa chữa skew.
- Liên quan: mục 9.1, bài 1 (lọc, khử trùng lặp) và mục 10.3, bài 2 (khóa idempotency).
