# Pipeline của CPU và bộ nhớ ảo

Cùng một vòng lặp chạy trên hai mảng byte dài bằng nhau, đọc tuần tự như nhau: trên mảng này nó chậm hơn trên mảng kia 13 lần. Một chương trình khác đọc một cache line trong mỗi trang, theo cùng một kiểu ngẫu nhiên: đổi cỡ trang của hệ điều hành thì mỗi lần đọc bớt được hơn một phần ba thời gian. Mục 1.1, bài 2 giải thích tốc độ bằng cache, nhưng ở cả hai ví dụ, cache không phải nguyên nhân.

Bài này nói về hai cơ chế còn lại: cách CPU chồng các lệnh lên nhau, và **bộ nhớ ảo**, nơi mỗi địa chỉ đều phải được dịch và việc dịch có giá. Bộ nhớ ảo là nền của bài 2 (vì sao GPU cần bộ nhớ pinned) và là khuôn mẫu của cách chia KV cache thành khối ở mục 18.1.

Các thời gian trong bài đo trên một máy: Core i5-14400F, Linux trong WSL2, GCC 13.3 `-O2`, tắt vector hóa, một luồng ghim vào một CPU. Máy khác cho số khác; hãy giữ lại tỉ lệ và cách suy ra nó.

## Một lệnh đi qua pipeline

Chạy một lệnh gồm nhiều việc: lấy lệnh, giải mã, lấy toán hạng, tính, ghi kết quả. Nếu lệnh sau phải chờ lệnh trước xong hết, phần cứng của mỗi việc phần lớn thời gian ngồi không. **Pipeline** chia việc chạy lệnh thành các tầng, và cho lệnh sau vào tầng đầu ngay khi lệnh trước rời tầng đó.

Với $D$ tầng, mỗi tầng một chu kỳ, lệnh đầu tiên xong sau $D$ chu kỳ, rồi mỗi chu kỳ có thêm một lệnh xong. $M$ lệnh cần

$$D + (M - 1) \text{ chu kỳ, thay vì } D \cdot M.$$

Với $D = 5$, $M = 1\,000$: 1 004 chu kỳ thay vì 5 000. Mỗi lệnh vẫn mất 5 chu kỳ; chỉ là **nhiều lệnh** xong đều đặn hơn. **Độ trễ** là thời gian của một việc, **thông lượng** là số việc xong trong một đơn vị thời gian.

Lõi hiện đại còn nhận nhiều lệnh trong một chu kỳ. Lõi Golden Cove của Intel (lõi hiệu năng của dòng Alder Lake) nhận tới 6 micro-op, tức lệnh nhỏ sau khi giải mã, mỗi chu kỳ và có 12 cổng thực thi (Intel, *Optimization Reference Manual*, 248966-051, mục 2.4). Công thức trên là trường hợp không có gì phải chờ. Trong thực tế có ba lý do để chờ: **thiếu toán hạng**, **không biết lệnh tiếp theo là lệnh nào** (rẽ nhánh), và **dữ liệu chưa tới** (cache trượt, TLB trượt).

:::question pipeline-cycles

## Chờ kết quả: chuỗi phụ thuộc

Khi một lệnh phải chờ, lõi **out-of-order** không dừng lại: nó nhìn trước vài trăm lệnh, chạy những lệnh đã đủ toán hạng, rồi cho kết quả có hiệu lực theo đúng thứ tự chương trình. Nhờ vậy các việc **độc lập** chồng lên nhau được. Nhưng không phần cứng nào chồng được một **chuỗi phụ thuộc**, trong đó lệnh sau cần kết quả của lệnh trước.

Lấy một vòng lặp có $M$ phép tính, mỗi phép có độ trễ $\ell$ chu kỳ, và CPU có $u$ đơn vị làm được phép đó. Có hai cận dưới, độc lập với nhau:

- Các phép trong một chuỗi phải nối tiếp, nên cần ít nhất $\ell$ nhân với độ dài chuỗi dài nhất.
- Mỗi chu kỳ khởi động được nhiều nhất $u$ phép, nên cần ít nhất $M / u$ chu kỳ.

$$\text{số chu kỳ} \ \ge\ \max\!\Big(\ell \cdot \text{độ dài chuỗi dài nhất},\ \frac{M}{u}\Big)$$

Áp dụng cho phép cộng dồn `s += v[i]` trên 4 096 số `double` nằm gọn trong L1. Mỗi phép cộng cần `s` của phép trước: cả vòng lặp là **một chuỗi** dài $M$. Dùng $A$ biến cộng dồn, lần lượt chia phần tử cho từng biến, thì có $A$ chuỗi, mỗi chuỗi dài $M/A$. Tài liệu của Intel cho Golden Cove ghi $\ell = 2$ khi các phép cộng nối tiếp nhau, và $u = 2$ đơn vị cộng. Bài không xác minh lõi của máy đo thuộc họ nào, nên hai số này là giả thiết để bảng dưới kiểm tra. Mỗi phép cộng cần ít nhất $\max(2/A,\ 1/2)$ chu kỳ:

| Số biến cộng dồn $A$ | Cận dưới (chu kỳ mỗi phép) | Tỉ lệ dự đoán | Đo được (ns mỗi phép) | Tỉ lệ đo |
|---|---|---|---|---|
| 1 | 2 | 1 | 0,488 | 1 |
| 2 | 1 | 0,5 | 0,245 | 0,50 |
| 4 | 0,5 | 0,25 | 0,131 | 0,27 |
| 8 | 0,5 | 0,25 | 0,132 | 0,27 |

(Trung vị của ba lần chạy chương trình, mỗi lần 201 phép đo; thời gian giữa các lần chạy chênh nhau 10–20 %, tỉ lệ thì gần như không đổi.)

Từ 1 lên 4 biến, chuỗi phụ thuộc quyết định và thời gian giảm theo $A$. Từ 4 lên 8, hai đơn vị cộng đã đầy và thêm biến không giúp gì. Đây là lý do mục 1.1, bài 2 thấy tích vô hướng cộng vào một biến chậm hơn hẳn: trình biên dịch không được tự tách chuỗi, vì đổi thứ tự cộng số thực làm đổi kết quả.

Vòng decode của một LLM là một chuỗi phụ thuộc: token thứ $i + 1$ cần token thứ $i$. Thêm phần cứng làm được nhiều chuỗi cùng lúc (batch), không rút ngắn được một chuỗi. Speculative decoding (mục 20.1, bài 1) là cách phá chuỗi đó, và nó mượn đúng ý của phần kế tiếp: đoán trước, làm trước, sai thì bỏ.

:::question accumulators

## Đoán nhánh

Gặp một lệnh rẽ nhánh, CPU chưa biết lệnh kế tiếp nằm ở đâu cho tới khi điều kiện được tính xong. Chờ thì pipeline trống. Thay vào đó, **bộ đoán nhánh** (branch predictor) đoán hướng đi dựa trên lịch sử, và CPU chạy luôn theo hướng đó, gọi là chạy **suy đoán** (speculative execution). Đoán đúng: gần như miễn phí. Đoán sai: mọi việc đã làm theo hướng sai bị bỏ và pipeline nạp lại từ đầu.

Gọi tỉ lệ đoán sai là $r$ và giá của một lần sai là $t_\text{sai}$. Chi phí trung bình mà việc rẽ nhánh thêm vào mỗi phần tử là

$$r \cdot t_\text{sai}.$$

Số lệnh không có trong công thức. Vòng lặp dưới đây cộng các byte từ 128 trở lên, trên $2^{20}$ byte, mỗi byte "lớn" với xác suất $q$, độc lập với các byte khác:

```cpp
for (std::uint8_t x : data)                              // branch
    if (x >= 128) { sum += x; asm volatile("" : "+r"(sum)); }
for (std::uint8_t x : data) {                            // no branch: a conditional move or a mask
    long y = x >= 128 ? x : 0;
    asm volatile("" : "+r"(y));
    sum += y;
}
```

Dòng `asm` rỗng không sinh lệnh nào, chỉ cấm trình biên dịch viết lại vòng lặp. Thiếu nó, trình biên dịch có thể tự đổi vòng đầu thành dạng không nhánh, và phép đo không còn thấy ảnh hưởng của $q$.

Khi các byte độc lập, lịch sử không cho biết gì về byte kế tiếp. Cách đoán tốt nhất là luôn đoán hướng hay gặp hơn, nên $r$ ít nhất là $\min(q, 1 - q)$.

| $q$ | $\min(q, 1 - q)$ | Có nhánh (ns/byte) | Không nhánh (ns/byte) | Phần thêm chia cho $\min(q, 1 - q)$ |
|---|---|---|---|---|
| 0 | 0 | 0,31 | 0,41 | |
| 0,05 | 0,05 | 0,82 | 0,40 | 10 ns |
| 0,10 | 0,10 | 1,31 | 0,43 | 10 ns |
| 0,25 | 0,25 | 2,50 | 0,47 | 9 ns |
| 0,50 | 0,50 | 4,02 | 0,50 | 7 ns |

(Trung vị của ba lần chạy, mỗi lần 41 phép đo.) Ở $q = 0{,}5$, vòng có nhánh chậm hơn chính nó ở $q = 0$ là 13 lần, dù chạy cùng mã trên cùng số byte. Vòng không nhánh gần như không đổi. Cột cuối là giá của một lần đoán sai **trên máy này, trong vòng lặp này**: khoảng 7 tới 10 ns, tức vài chục chu kỳ. Nó là ước lượng: số lần đoán sai được suy ra chứ không đếm.

Sắp xếp dữ liệu cũng chữa được, vì hướng rẽ chỉ đổi một lần: trong một phép đo khác, 0,22–0,30 ns thay vì 3,2–4,0 ns.

Một nhánh có mẫu đều (điều kiện lặp, kiểm tra lỗi) gần như miễn phí. Nhánh **phụ thuộc dữ liệu khó đoán** trong vòng lặp nóng mới đáng: phân loại từng byte trong tokenizer, so khóa trong tìm kiếm nhị phân. Dạng không nhánh có cái giá riêng: nó luôn làm việc của cả hai phía, nên ở $q = 0$ nó chậm hơn. GPU xử lý rẽ nhánh theo cách khác hẳn (mục 13.2, bài 1).

:::question branch-cost

## Địa chỉ ảo và page table

Lý do chờ thứ ba là dữ liệu chưa tới. Mục 1.1 đã nói về cache trượt; phần còn lại của bài nói về việc dịch địa chỉ.

Mỗi tiến trình thấy một không gian địa chỉ riêng (mục 1.3, bài 1). Bộ nhớ được chia thành **trang** (page), thường 4 KiB; RAM được chia thành **khung** (frame) cùng cỡ. **Page table** ghi trang nào nằm ở khung nào, kèm quyền đọc, ghi, thực thi. Lợi ích là cách ly (không địa chỉ nào của tiến trình dẫn tới bộ nhớ riêng của tiến trình khác), linh hoạt (vùng ảo liền nhau không cần khung liền nhau) và chia sẻ (hai trang ảo trỏ tới một khung).

Bảng này nên có hình dạng nào? x86-64 thông dụng dùng địa chỉ 48 bit. Với trang 4 KiB, 12 bit thấp là **offset**, tức vị trí của byte trong trang, còn 36 bit cao là số trang. Một mảng phẳng cần $2^{36}$ mục 8 byte, tức **512 GiB cho mỗi tiến trình**, dù tiến trình chỉ dùng vài MB. Vì vậy page table là một **cây**: 36 bit chia thành bốn nhóm 9 bit, mỗi nhóm chọn một trong 512 mục của một bảng, và mỗi bảng vừa đúng một trang ($512 \times 8 = 4\,096$ byte). Nhánh nào không dùng thì không tồn tại.

Dịch thử địa chỉ `0x201234`. Tách theo lũy thừa của 2: $\texttt{0x201234} = 1 \cdot 2^{21} + 1 \cdot 2^{12} + \texttt{0x234}$. Đánh số tầng từ 0 ở bảng gốc: chỉ số tầng 0 và tầng 1 là 0, tầng 2 là 1, tầng 3 là 1, offset là `0x234`. CPU đọc lần lượt bốn mục đó, lấy số khung ở mục cuối rồi ghép với offset. Đường đi này gọi là một **page walk**: bốn lần đọc bộ nhớ, và lần sau cần kết quả của lần trước. Lại là một chuỗi phụ thuộc.

Cây rẻ tới đâu? 1 024 trang liền nhau, bắt đầu ở một bội của 2 MiB, cần 2 bảng ở tầng cuối và 3 bảng phía trên: 5 bảng, 20 KiB cho 4 MiB dữ liệu. Nhưng 100 trang rải rác, mỗi trang dưới một mục riêng của bảng gốc, cần $1 + 3 \cdot 100 = 301$ bảng, nhiều hơn cả dữ liệu. Cây rẻ khi địa chỉ dùng **tập trung**.

Địa chỉ người dùng trên Linux nằm dưới $2^{47}$; nửa kia dành cho kernel. CPU máy chủ mới có thêm tầng thứ năm (57 bit); bài tập dùng bốn tầng.

## TLB: cache của phép dịch

Nếu mỗi lần truy cập kéo theo bốn lần đọc page table thì quá đắt, nên CPU giữ các phép dịch vừa dùng trong **TLB** (translation lookaside buffer), một cache nhỏ mà mỗi mục là "trang này ở khung kia". Trúng TLB thì phép dịch gần như không thêm gì. Trượt thì phải walk. CPU còn nhớ riêng các mục ở tầng trên, nên một walk thật thường chỉ đọc một hai mục cuối; bốn là trường hợp xấu nhất, và là số mà bài tập đếm.

TLB cũng có nhiều tầng như cache. Tầng đầu của Golden Cove có 96 mục cho các phép đọc trang 4 KiB (cùng tài liệu Intel, mục 2.4.1.1), phía sau là một TLB lớn hơn nhiều, chậm hơn một chút. Để không phải so với mọi mục, phần cứng chia TLB thành các **set**, mỗi set có một số chỗ cố định gọi là **way**. Số trang chia lấy dư cho số set cho biết trang nằm ở set nào. Với 4 set, trang 5 và trang 9 cùng dư 1, nên tranh nhau set 1 dù các set khác còn chỗ. Set đầy thì mục lâu nhất chưa dùng bị đẩy ra (**LRU**; CPU thật thường chỉ xấp xỉ luật này). Cách tổ chức đó gọi là **set-associative**.

Điều quyết định không phải số mục mà là **tầm với** (reach):

$$\text{tầm với} = \text{số mục} \times \text{cỡ trang}.$$

Lấy ví dụ một TLB 2 048 mục. Với trang 4 KiB nó phủ 8 MiB; với **huge page** 2 MiB nó phủ 4 GiB. Con số đầu nhỏ hơn L3 của nhiều CPU: dữ liệu có thể nằm trong cache mà phép dịch của nó thì không.

Trang 2 MiB hoạt động ra sao? Mục ở tầng 2 trỏ thẳng tới một khung 2 MiB thay vì tới một bảng tầng 3. Offset thành 21 bit, walk còn ba lần đọc, và một mục TLB phủ gấp 512 lần.

:::question split-address

Để thấy giá của phép dịch, đo một chuỗi con trỏ: chọn một cache line ngẫu nhiên trong **mỗi** trang 4 KiB, nối chúng thành một vòng theo thứ tự ngẫu nhiên, rồi đi theo. Chạy hai lần, vùng nhớ xin trang 4 KiB hoặc trang 2 MiB, còn kiểu truy cập như nhau. Dữ liệu thật sự đọc chỉ là 64 byte mỗi trang.

| Số trang 4 KiB được chạm | Trang 4 KiB (ns mỗi bước) | Trang 2 MiB (ns mỗi bước) |
|---|---|---|
| 16 | 1,2–1,4 | 1,2–1,3 |
| 64 | 1,2–1,3 | 1,2–1,3 |
| 96 | 1,4 | 1,4 |
| 128 | 2,9 | 2,9 |
| 256 | 2,9–3,0 | 2,9–3,0 |
| 512 | 3,3–3,5 | 3,2–3,3 |
| 1 024 | 5,2–5,4 | 5,2–5,3 |
| 1 536 | 5,6–6,4 | 5,6–5,9 |
| 2 048 | 8,1–8,9 | 7,2–7,6 |
| 3 072 | 15–19 | 11–12 |
| 4 096 | 16–20 | 12 |
| 8 192 | 18–30 | 13 |
| 16 384 | 26–44 | 17–19 |
| 65 536 | 74–102 | 29–43 |
| 262 144 | 177–194 | 94–126 |

(Ba lần chạy chương trình; mỗi ô là khoảng của ba trung vị. Kernel xác nhận vùng thứ hai có đủ huge page ở dòng cuối; các dòng khác không được kiểm tra.)

**Phần đo được.** Tới 1 024 trang, hai cột như nhau; từ 2 048 trang chúng tách ra. Ở dòng cuối (trải trên 1 GiB), trang 4 KiB tốn thêm 67–83 ns cho **mỗi** lần đọc. Nhưng cột phải không giống một TLB có tầm với gấp 512 lần. Từ 96 lên 128 trang, cả hai cột cùng tăng gấp đôi, khớp với tầng đầu 96 mục, dù 128 trang chỉ trải trên 512 KiB. Từ 2 048 lên 3 072 trang, cột phải lại tăng, dù chỉ đọc 192 KiB dữ liệu.

**Phần suy ra, chưa kiểm chứng.** Phép đo chạy trong máy ảo: mỗi địa chỉ trong page table của máy ảo còn phải dịch thêm một lần sang địa chỉ của máy thật, nên một walk cần tới $5 \cdot 4 + 4 = 24$ lần đọc. Theo tài liệu Linux, TLB chỉ giữ được mục cỡ lớn khi **cả hai** bên dùng huge page; một bên dùng thì mỗi lần trượt vẫn rẻ hơn. Bảng trên khớp với trường hợp thứ hai: lợi khi đó đến từ walk rẻ hơn, không từ tầm với 4 GiB. Bài chưa đọc cỡ trang của máy thật nên không khẳng định. Muốn dựa vào tầm với đó, hãy đo trước.

Đọc **tuần tự** thì TLB hầu như không đáng kể: một trang 4 KiB có 64 cache line, nên một lần trượt chia cho 64 lần đọc. TLB chỉ đáng lo khi truy cập nhảy trên vùng lớn: bảng băm hàng GB, chỉ mục vector HNSW (mục 10.1, bài 2), tra embedding trên CPU.

Khi hệ điều hành gỡ một ánh xạ, mục cũ trong TLB phải bị xóa trên **mọi** lõi đang chạy tiến trình đó. Vì vậy nên giữ bộ nhớ mà dùng lại, thay vì cấp và trả liên tục.

:::question tlb-reach

:::question lru-output

## Page fault: bộ nhớ được cấp khi chạm

`malloc(1 GiB)` trả về gần như tức thì, vì nó chỉ nhận một khoảng địa chỉ. Page table chưa có mục nào cho khoảng đó. Lần đầu chương trình ghi vào một trang, walk gặp mục trống, CPU báo **page fault**, và kernel tìm một khung trống, xóa nó về 0 (để không lộ dữ liệu của tiến trình khác), ghi mục, rồi cho lệnh chạy lại. Cách này gọi là cấp phát **theo nhu cầu**.

Ba sự kiện dễ bị gọi lẫn:

| Sự kiện | Ai xử lý | Giá điển hình |
|---|---|---|
| TLB trượt | Phần cứng, tự walk | Vài lần đọc bộ nhớ |
| Minor fault | Kernel: khung có sẵn hoặc chỉ cần khung trống | 1 tới 2 µs (đo ở dưới) |
| Major fault | Kernel, và phải đọc đĩa | Ít nhất một lần đọc SSD, cỡ 100 µs |

Page fault không phải lỗi; chỉ khi địa chỉ không thuộc vùng hợp lệ hoặc sai quyền thì kernel mới gửi SIGSEGV. Major fault là trường hợp của trang đã bị đưa ra swap, hay của tệp `mmap` chưa nằm trong page cache (mục 3.1, bài 3).

Đo bằng cách ghi một byte vào mỗi 4 KiB của một vùng 1 GiB mới xin:

| Cỡ trang | Số fault | Chạm lần đầu | Chạm lần hai |
|---|---|---|---|
| 4 KiB | 262 144 | 438–448 ms | 6–7 ms |
| 2 MiB | 512 | 139–161 ms | 4–5 ms |

(Khoảng của ba trung vị, mỗi trung vị từ 7 phép đo; một buổi đo khác cho 268–396 ms và 78–94 ms, tỉ lệ vẫn khoảng 3 tới 4 lần.) Mỗi fault 4 KiB tốn 1,0 tới 1,7 µs. Số fault giảm 512 lần nhưng thời gian chỉ giảm khoảng 3 lần: cả hai trường hợp đều phải xóa 1 GiB về 0, việc mà huge page không bớt được.

Một vùng RAM 16 GB để nhận trọng số của Llama 3 8B là 3,9 triệu trang 4 KiB. Chỉ riêng chạm lần đầu bằng một luồng đã mất khoảng 4 tới 7 giây, lâu hơn cả việc chép 16 GB đó sang GPU ở bài 2. Vì vậy server xin và chạm bộ nhớ lúc khởi động, không phải lúc phục vụ request; và phép đo hiệu năng nào không bỏ lượt chạy đầu thì đang đo cả page fault.

Linux thường cho xin nhiều hơn số RAM đang trống, và chương trình bị OOM kill lúc **chạm**, có khi rất xa dòng `malloc`.

### Khi nào dùng huge page

Trên Linux, cơ chế tự động gọi là **transparent huge page** (THP), chỉnh ở `/sys/kernel/mm/transparent_hugepage/enabled`: `always`, `never`, hoặc `madvise`, tức chỉ những vùng chương trình tự xin bằng `madvise(..., MADV_HUGEPAGE)`.

Huge page không miễn phí. Chạm một byte cũng mất trọn 2 MiB, nên hàng nghìn vùng nhỏ thưa thớt làm tăng RAM dùng thật. Kernel cần 2 MiB **liền nhau** trong RAM vật lý, khó tìm trên máy chạy lâu ngày. Và mỗi fault xóa 2 MiB một lúc: ở phép đo trên là khoảng 0,3 ms, thành một gai độ trễ nếu rơi vào giữa một request. Huge page hợp với các vùng lớn, sống lâu, được chạm hết: trọng số, chỉ mục, vùng trung chuyển sang GPU.

:::question fault-or-miss

## Cùng một ý ở KV cache

Ba kỹ thuật ở trên (cấp theo khối cố định, một bảng ánh xạ, cấp khi cần) giải bài toán chung: nhiều người dùng, mỗi người cần một vùng liền nhau mà không biết trước dài bao nhiêu. KV cache của một bộ phục vụ là đúng bài toán đó, và PagedAttention mượn lời giải:

| Bộ nhớ ảo | KV cache chia khối |
|---|---|
| Tiến trình | Chuỗi (sequence) |
| Địa chỉ ảo | Vị trí token trong chuỗi |
| Trang, khung | Khối (block) logic, khối vật lý trên GPU |
| Page table | Bảng khối (block table) |
| Cấp khung khi chạm lần đầu | Cấp khối khi chuỗi dài thêm |
| Hai tiến trình chung khung, copy-on-write sau `fork` (mục 0.1, bài 1) | Hai chuỗi chung khối tiền tố |

Chỗ khác nhau cũng quan trọng. Bảng khối do phần mềm đọc, không có TLB, và một khối thiếu không gây fault: engine phải cấp **trước** khi chạy bước đó. Bảng khối cũng chỉ cần một tầng, vì một chuỗi dùng các vị trí liên tục từ 0. Mục 18.1, bài 1 suy ra cỡ khối nên chọn.

## Bài tập

Viết phần lõi của `mmu.hpp`: tách địa chỉ, page table bốn tầng với hai cỡ trang, một TLB set-associative thay thế theo LRU, và `Mmu` cấp trang khi chạm. Chương trình Run đi qua 64 MiB với một TLB 256 mục và in:

```text
pattern (64 MiB)       page   accesses  TLB miss PTE reads  faults  tables
every 64 B, 1 pass     4 KiB   1048576     16384    131038   16384      35
every 4 KiB, 4 passes  4 KiB     65536     65536    327646   16384      35
every 64 B, 1 pass     2 MiB   1048576        32       190      32       3
every 4 KiB, 4 passes  2 MiB     65536        32       190      32       3
```

`PTE reads` là số mục page table đã đọc. Dòng hai đáng để ý: 16 384 trang đi vòng qua một TLB 256 mục với LRU thì **không trúng lần nào**, kể cả ở lượt thứ tư, vì mỗi trang bị đẩy ra ngay trước khi được dùng lại.

Test kiểm tra các chỉ số của địa chỉ và hai đầu của vùng người dùng; số lần đọc khi walk thành công và khi dừng ở từng tầng; số bảng với địa chỉ dày và thưa; ánh xạ sai căn lề hay chồng nhau bị từ chối mà không đổi gì; LRU trong từng set với cả hai cỡ trang, đối chiếu một cài đặt khác trên 20 000 truy cập; và mọi bộ đếm của `Mmu`, kể cả vòng lặp vừa đúng và vừa quá số mục của TLB.

:::exercise tlb-simulator

## Tóm tắt

- Pipeline tăng thông lượng, không giảm độ trễ của một lệnh. Số chu kỳ ít nhất là max của chuỗi phụ thuộc dài nhất nhân độ trễ, và số phép chia cho số đơn vị.
- Nhánh tốn $r \cdot t_\text{sai}$: chỉ nhánh khó đoán trong vòng lặp nóng mới đáng sửa.
- Page table là cây bốn tầng, một walk là bốn lần đọc phụ thuộc nhau. TLB che chi phí đó trong tầm với = số mục × cỡ trang; huge page nhân tầm với lên 512 lần, trong máy ảo thì chỉ khi máy thật cũng dùng huge page.
- Bộ nhớ có thật từ lần chạm đầu, với giá 1 tới 2 µs mỗi trang 4 KiB: chạm trước, giữ lại, dùng lại. Bài 2 cần điều này để hiểu bộ nhớ pinned.
- KV cache chia khối (mục 18.1) là cùng một ý, do phần mềm quản lý.
