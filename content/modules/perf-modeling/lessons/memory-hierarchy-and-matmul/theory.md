# Nhân ma trận theo tầng bộ nhớ

Mục 1.1, bài 2 đã đổi thứ tự vòng lặp của phép nhân ma trận từ $i, j, p$ sang $i, p, j$ và được nhanh gấp nhiều lần, chỉ vì bộ nhớ được đọc tuần tự. Mục 2.1, bài 2 giới thiệu ý **chia tile** và nhắc rằng thư viện BLAS còn có một "micro-kernel" giữ một khối nhỏ của $C$ trong thanh ghi. Bài này đi hết con đường đó trên CPU, bắt đầu từ đúng lời giải của mục 1.1. Câu hỏi là: thứ tự vòng lặp đã đúng, vì sao code vẫn chậm hơn BLAS vài lần, và sửa theo thứ tự nào?

Mục đích không phải là tự viết BLAS. Ba câu hỏi, dữ liệu nằm ở tầng nào, mỗi lần nạp dùng được bao nhiêu phép tính, tầng nào là nút cổ chai, sẽ quay lại với GPU (mục 15 và 16), với một bước decode (bài 3) và với một profile (bài 4). CPU là nơi dễ đo nhất.

Mọi thời gian trong bài đo trên máy của Lab, một lõi P (lõi hiệu năng) của i5-14400F, trong container Lab (WSL2, GCC 13). Lõi này có 48 KB L1 dữ liệu và 1,25 MB L2 riêng; 20 MB L3 dùng chung. Số trong bảng là lần nhanh nhất trong 4 hoặc 5 lần, các bản chạy xen kẽ nhau trên cùng dữ liệu `float`, một luồng.

## Đếm byte của thứ tự i-p-j

Nhắc lại lời giải của mục 1.1:

```cpp
for (int i = 0; i < n; ++i)
    for (int p = 0; p < n; ++p) {
        const float a = A[i * n + p];
        for (int j = 0; j < n; ++j) C[i * n + j] += a * B[p * n + j];
    }
```

Mỗi hàng $i$ của $A$ đi qua **toàn bộ** $B$. Gọi $Z$ là số phần tử mà một tầng cache chứa được. Nếu $n^2 > Z$, khi hàng $i + 1$ bắt đầu thì phần đầu của $B$ đã bị đẩy khỏi tầng đó, nên $B$ được nạp lại $n$ lần: khoảng $n^3$ phần tử, bằng đúng số phép nhân. Vòng trong còn đọc và ghi một hàng $C$ cho mỗi $p$, nhưng hàng đó ngắn và nằm yên trong L1.

Có thể kiểm tra phép đếm này mà không cần đồng hồ. `valgrind --tool=cachegrind` mô phỏng cache và đếm số lần trượt. Với $n = 512$, $B$ có 262 144 `float` (1 MB), lớn hơn hẳn L1 48 KB. Mỗi cache line 64 byte chứa 16 `float`, nên dự đoán là $512^3 / 16 = 8{,}39$ triệu lần trượt khi đọc. Cachegrind đếm được 8,48 triệu. Phép đếm bằng tay đúng tới khoảng 1 %.

Bây giờ đổi sang băng thông. Mỗi phép nhân-cộng (2 FLOP) cần một phần tử 4 byte của $B$, tức **cường độ tính toán**, số FLOP trên mỗi byte phải nạp (mục 2.1, bài 2), chỉ là 0,5 FLOP/byte ở tầng nào không chứa nổi $B$. Bản i-p-j chạy 21,6 GFLOP/s ở $n = 1\,024$ (bảng cuối bài) phải kéo $B$ từ L3 lên với tốc độ $21{,}6 / 0{,}5 = 43$ GB/s, không nghỉ. Prefetcher (mục 1.1) giấu được **độ trễ** của mẫu đọc tuần tự này, nhưng không tạo ra thêm băng thông.

## Cận dưới: chia khối giảm được bao nhiêu

Chia ma trận thành tile $t \times t$ và nhân từng cặp tile. Có $(n/t)^3$ tích tile; mỗi tích nạp một tile của $A$ và một tile của $B$, tức $2t^2$ phần tử, trong khi tile của $C$ nằm lại trong cache suốt vòng $p$. Bỏ qua việc nạp và ghi $C$, tổng số phần tử phải chuyển là

$$\left(\frac{n}{t}\right)^3 \cdot 2t^2 = \frac{2n^3}{t}.$$

Tile càng lớn càng tốt, miễn ba tile còn vừa cache: $3t^2 \le Z$, tức $t = \sqrt{Z/3}$ và số phần tử chuyển khoảng $3{,}5\, n^3/\sqrt{Z}$. So với i-p-j ($n^3$), ta giảm được cỡ $\sqrt{Z}/3{,}5$ lần.

Ví dụ với L2 của máy này: 1,25 MB là $Z = 327\,680$ `float`, $\sqrt{Z/3} = 330$. Lấy $t = 256$ cho gọn, và $n = 1\,536$: số phần tử là $2 \cdot 1\,536^3 / 256 = 28{,}3$ triệu, tức 113 MB, so với $1\,536^3$ phần tử hay 14,5 GB của i-p-j. Ít hơn 128 lần.

:::question element-transfers

Có cách chia nào giỏi hơn nữa không? Về bậc thì **không**. Hong và Kung chứng minh năm 1981 rằng mọi thuật toán làm đủ $n^3$ phép nhân đều phải chuyển $\Omega(n^3/\sqrt{Z})$ phần tử.

**Bước 1: ít lần chuyển thì chạm ít phần tử.** Cắt quá trình chạy thành các đoạn, mỗi đoạn chuyển đúng $Z$ phần tử, tính cả nạp vào lẫn ghi ra. Phần tử của $A$ hay $B$ được dùng trong đoạn thì hoặc có sẵn trong cache, hoặc vừa nạp; của $C$ thì hoặc còn trong cache ở cuối đoạn, hoặc đã ghi ra. Mỗi trường hợp không quá $Z$, nên mỗi ma trận góp không quá $2Z$.

**Bước 2: ít phần tử thì làm được ít phép nhân.** Coi phép nhân $A_{ip}B_{pj}$, cộng vào $C_{ij}$, là điểm $(i, p, j)$; ba phần tử nó dùng là ba hình chiếu của điểm. Theo bất đẳng thức Loomis–Whitney, tập điểm có ba hình chiếu không quá $2Z$ điểm thì có không quá $(2Z)^{3/2}$ điểm, như hộp có ba mặt cỡ $2Z$. Vậy cần ít nhất $n^3/(2Z)^{3/2}$ đoạn, mỗi đoạn $Z$ lần chuyển: bậc $n^3/\sqrt{Z}$.

Smith và cộng sự (2019) siết hằng số lại: với $C \mathrel{+}= AB$, số lần đọc ít nhất là $2n^3/\sqrt{Z} - 2Z$. Cách chia khối ở trên chỉ kém hằng số đó $\sqrt{3}$ lần, nên phần còn lại để tối ưu không phải là "một cách chia thông minh hơn".

## Chia khối thôi chưa đủ

Đây là thời gian thật với $n = 512$, `-O3`, cạnh số lần trượt L1 mà cachegrind đếm. Hai dòng cuối dùng thêm hai kỹ thuật của các phần sau: cộng dồn một tile nhỏ của $C$ trong biến cục bộ, và **đóng gói**, tức chép một khối ra vùng nhớ liền nhau theo đúng thứ tự sẽ đọc.

| Bản | Trượt L1 dữ liệu | Thời gian | So với i-p-j |
|---|---|---|---|
| i-p-j | 8,60 triệu | 15,9 ms | 1,00× |
| tile $p$: 256, $j$: 512 | 8,62 triệu | 17,0 ms | 0,94× |
| tile $p$: 64, $j$: 64 | 11,00 triệu | 12,5 ms | 1,28× |
| giữ tile $4 \times 8$ của $C$ trong biến cục bộ, chỉ đóng gói $B$ | 1,44 triệu | 38,6 ms | 0,41× |
| đóng gói cả $A$ và $B$, cùng tile $4 \times 8$ | 1,50 triệu | 10,1 ms | 1,58× |

Ba điều trong bảng này ngược với trực giác, và mỗi điều dạy một thứ.

**Tile $64 \times 64$ trượt nhiều hơn i-p-j, không phải ít hơn.** Ba tile như vậy là 48 KB, bằng đúng L1, nhưng "vừa về dung lượng" chưa phải là vừa. L1 này chia thành 64 set, mỗi set có 12 chỗ (way), và địa chỉ của một line quyết định nó phải vào set nào, giống TLB ở mục 13.1, bài 1.

Hai hàng liền nhau của một tile $B$ cách nhau $512 \cdot 4 = 2\,048$ byte, tức 32 cache line, nên các hàng của tile chỉ rơi vào hai vị trí khác nhau trong 64 set. Mỗi hàng dài 4 line, vậy cả tile chen vào $2 \cdot 4 = 8$ set, chỉ chứa được $8 \cdot 12 = 96$ line trong khi tile cần $64 \cdot 4 = 256$. Tile vì vậy được nạp lại cho mỗi hàng $i$, như i-p-j.

Trượt vì set đầy trong khi cache còn chỗ gọi là **conflict miss**; mục 2.1, bài 2 đã gặp nó với các địa chỉ cách nhau một lũy thừa của 2. Phần trượt nhiều hơn i-p-j khớp với việc mảng không bắt đầu ở đầu cache line, nên mỗi hàng của tile chạm 5 line thay vì 4.

Để tách riêng nguyên nhân, ta mô phỏng cùng vòng lặp trên một L1 như vậy, thay thế theo LRU, và chỉ đổi cách đặt $B$. Khi các hàng cách nhau 512 số: 10,8 triệu lần trượt, hay 8,65 triệu nếu mảng bắt đầu ở đầu line. Khi chúng cách nhau 528 số, hoặc khi tile được chép ra vùng liền nhau: 0,3 triệu. Cột thời gian của dòng này thì đừng dựa vào: với `-march=native`, cùng tile đó chậm hơn i-p-j, 0,85×.

**Tile $256 \times 512$ không giảm trượt L1**, vì khối của $B$ khi đó là 512 KB: nó vừa L2, không vừa L1. Một mức tile chỉ phục vụ một tầng. Ở $n = 512$ cả $B$ (1 MB) vốn đã gần vừa L2, nên cũng không có gì để giảm ở đó.

**Bản trượt ít nhất lại chậm nhất.** Tốc độ của nó là 7 GFLOP/s, khoảng 1,5 FLOP mỗi chu kỳ, ngang mức của mã xử lý từng số một. Bản cuối dùng cùng tile $4 \times 8$, trượt nhiều như nhau mà nhanh gấp gần 4 lần. Khác biệt hợp lý nhất là GCC đã vector hóa vòng trong của bản này mà không vector hóa được bản kia, nơi $A$ được đọc tại chỗ qua bốn con trỏ hàng; đây là suy đoán từ tốc độ, chưa phải từ assembly.

Dù sao kết luận vẫn đứng: **giảm trượt cache chỉ gỡ một giới hạn**. Khi giới hạn đó không phải thứ đang chặn, thời gian không đổi, và một thay đổi làm hỏng SIMD có thể nuốt hết phần thắng.

:::question why-tiling-alone

Với ma trận lớn hơn, chia theo $p$ (khối 128 hàng của $B$) bắt đầu có ích, vì $B$ không còn vừa L2: nhanh hơn i-p-j khoảng 1,5 lần ở $n = 1\,024$ và 1,7 lần ở $n = 1\,536$ (bảng cuối bài). Nhưng vòng trong cùng của nó vẫn là vòng của i-p-j: **đọc và ghi $C$ ở mỗi phép tính**. Mỗi lệnh nhân-cộng kéo theo một lần đọc $B$, một lần đọc $C$ và một lần ghi $C$. Muốn nhanh hơn, phải bớt cả lưu lượng giữa cache và thanh ghi.

## Micro-kernel: tầng cao nhất là thanh ghi

Thanh ghi cũng là một tầng bộ nhớ, chỉ rất nhỏ, và ý chia khối áp dụng y hệt. **Micro-kernel** giữ một tile $m_r \times n_r$ của $C$ trong thanh ghi suốt $k_c$ bước của vòng $p$ (vòng $p$ được chia thành khối $k_c$ bước; phần sau chọn $k_c$):

$$C_{0:m_r,\;0:n_r} \mathrel{+}= \sum_{p=0}^{k_c - 1} a_p\, b_p^\top$$

với $a_p$ là $m_r$ số của cột $p$ và $b_p$ là $n_r$ số của hàng $p$. Mỗi bước đọc $m_r + n_r$ số và làm $2 m_r n_r$ FLOP; $C$ chỉ được đọc và ghi **một lần** sau $k_c$ bước, thay vì $k_c$ lần. Với $6 \times 8$: 14 số cho 96 FLOP, tức mỗi số đọc từ L1 được dùng cho gần 7 FLOP, trong khi i-p-j đọc hai số và ghi một số cho mỗi 2 FLOP.

Kích thước tile bị chặn từ hai phía.

- **Phía trên là số thanh ghi.** Với lệnh SSE (mặc định của `x86-64`), có 16 thanh ghi, mỗi cái 4 `float`. Tile $6 \times 8$ cần $6 \cdot 8 / 4 = 12$, hàng $b_p$ cần 2, một phần tử của $a_p$ được nhân bản ra cần 1: tổng 15, gần khít. Tile lớn hơn làm trình biên dịch phải cất bớt ra bộ nhớ (register spilling), mất đúng cái lợi ta tìm.
- **Phía dưới là độ trễ.** Mỗi bước cộng dồn vào cùng một thanh ghi phải chờ bước trước, nên đây là chuỗi phụ thuộc như ở mục 13.1, bài 1. Trên lõi P, lệnh nhân-cộng gộp (FMA) có độ trễ 4 chu kỳ và chạy được 2 lệnh mỗi chu kỳ (số đo của uops.info), nên cần ít nhất $4 \cdot 2 = 8$ chuỗi độc lập để các đơn vị không ngồi chờ.

Với AVX2 (`-march=native`), thanh ghi rộng 8 `float`, tile $6 \times 8$ chỉ là 6 thanh ghi, tức 6 chuỗi: tối đa $6/8 = 75\,\%$ đỉnh. Đỉnh là $2 \cdot 8 \cdot 2 = 32$ FLOP mỗi chu kỳ, ở 4,7 GHz là 150 GFLOP/s, vậy cận của kernel này là 113 GFLOP/s. Đo được 95,5 ở $n = 1\,024$, tức 85 % của cận.

Vậy sao không dùng $6 \times 16$, 12 chuỗi, như các kernel AVX2 của BLIS? Viết bằng ba vòng `for` như trong bài tập, bản đó chỉ đạt 7,7 GFLOP/s với GCC 13, kém hơn cả i-p-j. Đó là mức của mã không được vector hóa, nhưng ta mới suy ra từ tốc độ, chưa xem assembly. Thư viện BLAS viết micro-kernel bằng intrinsics hoặc assembly để không phụ thuộc trình biên dịch ở chỗ này. Bài tập giữ C++ thường và $6 \times 8$, và bài học thực tế là: đổi hằng số xong phải **đo lại**.

Tile nên là mảng **cục bộ**. Nếu cộng thẳng vào `C`, trình biên dịch phải tính tới khả năng `C` chồng lên `a` hay `b` (mục 1.1). Không con trỏ nào khác trỏ tới được một mảng cục bộ, nên không cần `__restrict`.

## Đóng gói

Micro-kernel cần $a_p$ và $b_p$ theo thứ tự rất cụ thể, trong khi trong ma trận gốc, $m_r$ phần tử của một cột $A$ nằm trên $m_r$ hàng cách xa nhau. **Đóng gói** (packing) chép từng khối của $A$ và $B$ ra vùng nhớ riêng, đúng theo thứ tự sẽ được đọc:

- Khối $k_c \times n$ của $B$ thành các **dải** rộng $n_r$ cột; trong một dải, hàng $p = 0$ (đủ $n_r$ số), rồi hàng $p = 1$, …
- Khối $m_c \times k_c$ của $A$ ($m_c$ là số hàng lấy mỗi lần) thành các dải cao $m_r$ hàng; trong một dải, cột $p = 0$ (đủ $m_r$ số), rồi cột $p = 1$, …
- Dải cuối thiếu hàng hay cột thì chêm số 0, để micro-kernel luôn làm việc với tile đủ cỡ.

Ví dụ với $m_r = 2$ cho dễ nhìn, khối $A$ cỡ $3 \times 2$:

$$\begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{pmatrix} \;\longrightarrow\; \underbrace{1,\, 3,\, 2,\, 4}_{\text{dải } 0},\; \underbrace{5,\, 0,\, 6,\, 0}_{\text{dải } 1}$$

:::question padding-output

Đóng gói đem lại ba thứ. Thứ nhất, micro-kernel đọc hai luồng địa chỉ liền mạch, thứ mà prefetcher và SIMD phục vụ tốt nhất. Thứ hai, khối nằm liền nhau trải đều trên mọi set, nên conflict miss biến mất, như mô phỏng ở trên cho thấy.

Thứ ba, khối chạm ít **trang** nhớ hơn. Khối $126 \times 256$ của $A$ trong ma trận rộng 1 536 trải trên 126 hàng cách nhau 6 KB, mỗi hàng ít nhất một trang 4 KiB; đóng gói xong nó là 126 KB liền nhau, khoảng 32 trang. Goto và van de Geijn (2008) coi TLB (mục 13.1, bài 1) là lý do chính của đóng gói, vì prefetch che được một lần trượt cache nhưng không che được một lần trượt TLB.

Giá phải trả là chép. Mỗi phần tử của $A$ được chép một lần cho cả phép nhân, của $B$ cũng vậy: $2n^2$ phần tử so với $2n^3$ FLOP. Với $n = 1\,024$ là không đáng kể; với $n = 8$ thì đóng gói tốn ngang phép tính, nên thư viện thường có đường đi riêng cho ma trận nhỏ.

:::question packing-reasons

## Chọn kích thước khối cho từng tầng

Ghép các mảnh lại, thuật toán của Goto và van de Geijn gán cho mỗi tầng bộ nhớ một thứ để giữ:

| Tầng | Giữ gì | Ràng buộc | Trong bài |
|---|---|---|---|
| Thanh ghi | tile $m_r \times n_r$ của $C$ | vừa số thanh ghi, đủ chuỗi độc lập | $6 \times 8$ |
| L1 (48 KB) | một dải của $B$: $k_c \times n_r$ | nhỏ hơn hẳn L1 | $256 \cdot 8 \cdot 4 = 8$ KB |
| L2 (1,25 MB) | khối đã đóng gói của $A$: $m_c \times k_c$ | nhỏ hơn hẳn L2 | $126 \cdot 256 \cdot 4 = 126$ KB |
| L3 (20 MB) | tấm của $B$: $k_c \times n$ | nhỏ hơn L3 | 1,5 MB khi $n = 1\,536$ |

Vì sao dải của $B$ ở L1 mà khối của $A$ ở L2? Với một dải $B$ cố định, micro-kernel chạy qua **mọi** dải của khối $A$, nên dải $B$ được dùng lại $m_c/m_r = 21$ lần liên tiếp: thứ dùng lại dày nhất ở gần nhất. Mỗi dải của $A$ chỉ được đọc lại khi sang dải $B$ kế tiếp, sau khi cả khối đã đi qua, nên nó cần tầng lớn hơn. L1 còn phải chứa dải của $A$ đang dùng (6 KB) và tile của $C$, nên $k_c$ không thể đẩy tới mức dải $B$ chiếm hết 48 KB.

$k_c$ lớn thì tile $C$ được nạp và cất ít lần hơn (cứ $k_c$ bước một lần); $k_c$ quá lớn thì tràn L1. $m_c$ phải là bội của $m_r$ để chỉ khối cuối cùng có dải chêm. Bài tập bỏ vòng ngoài cùng chia $n$ thành khối $n_c$; nó chỉ cần khi $k_c \times n$ vượt L3, tức $1\,024 n$ byte vượt 20 MB: $n$ cỡ 20 000 trở lên ở đây.

:::question level-to-parameter

:::question block-size-l1

Thứ tự các vòng cho $A$ cỡ $m \times k$ và $B$ cỡ $k \times n$, từ ngoài vào: chia $k$ thành khối $k_c$ và đóng gói $B$; chia $m$ thành khối $m_c$ và đóng gói $A$; đi qua các dải của $B$; đi qua các dải của $A$; gọi micro-kernel. Đi từ trong ra, dữ liệu mỗi vòng giữ cố định lớn dần, đúng theo thứ tự các tầng bộ nhớ.

:::question loop-nest-order

## Kết quả đo

GFLOP/s, lần nhanh nhất trong 4 lần xen kẽ, một luồng:

| Cờ biên dịch | $n$ | i-p-j | chia $p$ theo 128 | đóng gói, kernel $6 \times 8$ | so với i-p-j | so với bản chia $p$ |
|---|---|---|---|---|---|---|
| `-O3` | 768 | 18,7 | 26,0 | 38,2 | 2,05× | 1,47× |
| `-O3` | 1 024 | 17,9 | 26,5 | 37,9 | 2,12× | 1,43× |
| `-O3` | 1 536 | 15,7 | 26,9 | 37,5 | 2,39× | 1,39× |
| `-O3 -march=native` | 768 | 22,0 | 33,3 | 96,7 | 4,39× | 2,89× |
| `-O3 -march=native` | 1 024 | 21,6 | 33,3 | 95,5 | 4,41× | 2,87× |
| `-O3 -march=native` | 1 536 | 19,5 | 32,7 | 95,4 | 4,90× | 2,92× |

`-march=native` cho phép dùng mọi lệnh của CPU đang biên dịch, ở đây là AVX2 và FMA. Vector rộng gấp đôi, và nhân với cộng gộp vào một lệnh. Bản đóng gói nhận được 2,5 lần từ đó; i-p-j chỉ được 1,2 lần. Đây là dấu hiệu rõ nhất rằng i-p-j **bị giới hạn bởi bộ nhớ**: cho nó đơn vị tính nhanh hơn thì phần lớn thời gian nó vẫn chờ dữ liệu. Bài 2 biến nhận xét này thành một mô hình. Đổi lại, chương trình có thể không chạy trên CPU khác, nên thư viện biên dịch sẵn nhiều kernel và chọn lúc chạy.

Bản i-p-j chậm dần khi $n$ tăng, còn bản đóng gói đi ngang. Tốc độ không phụ thuộc $n$ là dấu hiệu của một phép nhân ma trận chia khối đúng. i-p-j cũng là bản **nhạy với máy bận**: trong một lần đo khác, có lẽ khi việc khác cùng dùng L3 và RAM, nó tụt từ 15 xuống 2,4 GFLOP/s ở $n = 1\,536$, còn bản chia $p$ và bản đóng gói chỉ giảm khoảng một nửa. Một phép so sánh lấy i-p-j làm mốc vì vậy cho tỉ số rất đẹp và rất không đáng tin.

## Nhiều luồng: chia gì, và khi nào hết lợi

Mỗi luồng nhận một nhóm hàng của $C$ và hàng tương ứng của $A$; không ai ghi chung chỗ nên không cần khóa, và chỉ những cache line ở ranh giới mới có thể false sharing (mục 1.1, bài 2). Phần tính chia hết cho số luồng, nhưng L3 và RAM là của chung. Dùng lại phép đếm byte để đoán: i-p-j với `-march=native` đòi 43 GB/s cho mỗi luồng, nên bốn luồng đòi 172 GB/s, hơn khả năng của RAM hai kênh trên máy bàn; nó sẽ ngừng tăng tốc rất sớm khi $B$ không vừa L3.

Bản đóng gói thì khác. Với mỗi khối $k_c$, thứ phải đi qua tầng ngoài gồm $C$ (đọc rồi ghi, $8 n^2$ byte) và việc đóng gói $A$, $B$ (nhỏ hơn cỡ $n/k_c$ lần). FLOP của khối đó là $2 k_c n^2$, nên cường độ khoảng $2 k_c / 8 = 64$ FLOP/byte. Ở 95 GFLOP/s mỗi luồng chỉ cần khoảng 1,5 GB/s cho $C$. Đó là tính toán, chưa phải phép đo; nó khớp với mục 2.1: OpenBLAS nhanh hơn 3,8 lần với 4 luồng.

## Bài tập

Viết `pack_a`, `pack_b`, `micro_kernel` và `matmul_blocked` trong `matmul.hpp`. Bản khởi đầu của `matmul_blocked` đã đúng: đó là i-p-j của mục 1.1 với $p$ chia thành khối 128, cách chia nhanh nhất ở cỡ này trong các cách chỉ chia khối mà bài đã đo. `main.cpp` in GFLOP/s của i-p-j, bản chia $p$ và bản của bạn. Hãy viết từng hàm và nộp thử sau mỗi hàm: test của chúng độc lập nhau.

Test kiểm tra thứ tự từng phần tử của hai hàm đóng gói, kể cả số 0 chêm vào; micro-kernel cộng thêm vào $C$ và không chạm ra ngoài $m_r' \times n_r'$ ô được phép ở mép; kết quả với ma trận chữ nhật có cỡ đúng bằng, thiếu và thừa một so với các khối; $C$ bị ghi đè hoàn toàn, $A$ và $B$ giữ nguyên.

Cuối cùng là tốc độ: nhanh hơn bản chia $p$ ít nhất **1,5 lần** ở $n = 1\,024$, đo xen kẽ trong cùng một lần chạy. Mốc là bản chia $p$ chứ không phải i-p-j vì lý do vừa nêu: tỉ số so với i-p-j thay đổi theo mức bận của máy, nên có thể cho qua một lời giải chỉ chia khối. Test tốc độ không biết bạn dùng cách nào: gộp vài hàng của $A$ và $B$ vào một vòng trong, không đóng gói, cũng có thể vượt mốc. Vì vậy ba hàm kia được kiểm tra riêng, còn việc `matmul_blocked` gọi chúng là yêu cầu của đề.

:::exercise benchmark-blocked-matmul

## Tóm tắt

- i-p-j nạp lại $B$ cho mỗi hàng của $A$: $n^3$ phần tử. Chia khối giảm xuống $2n^3/t$, và không thuật toán nào thấp hơn bậc $n^3/\sqrt{Z}$.
- Giảm trượt cache chỉ có ích khi cache là thứ đang chặn. Chia khối mà vẫn đọc và ghi $C$ ở mỗi phép tính thì chỉ được 1,5 lần; phần còn lại đến từ việc giữ một tile của $C$ trong thanh ghi.
- Mỗi tầng giữ một thứ: thanh ghi giữ tile của $C$, L1 giữ dải của $B$, L2 giữ khối của $A$, L3 giữ tấm của $B$. Đóng gói biến chúng thành vùng nhớ liền mạch, hết conflict miss và ít trang hơn.
- Bản đóng gói nhanh hơn i-p-j 4,4 lần ở $n = 1\,024$ với AVX2; i-p-j gần như không hưởng lợi từ vector rộng hơn vì nó bị giới hạn bởi bộ nhớ. Bài 2 định lượng điều đó.
- Liên hệ: thứ tự vòng lặp và prefetcher ở mục 1.1, bài 2; set của cache ở mục 2.1, bài 2; TLB và chuỗi phụ thuộc ở mục 13.1, bài 1; cùng ý trên GPU ở mục 15 và 16.
