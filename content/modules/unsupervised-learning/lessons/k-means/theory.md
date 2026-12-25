# k-means và lượng tử hóa vector

Mọi mô hình ở mục 4.1 tới 4.3 học từ cặp (đặc trưng, nhãn). Rất nhiều dữ liệu của một hệ LLM không có nhãn: hàng trăm triệu embedding của tài liệu, các vector key trong KV cache, các hàng của ma trận trọng số. **Học không giám sát** (unsupervised learning) tìm cấu trúc trong chính dữ liệu đó. Bài này dạy phương pháp đơn giản và được dùng nhiều nhất: **k-means**, gom $n$ điểm thành $k$ cụm, mỗi cụm đại diện bằng một **tâm cụm** (centroid).

Trong hệ LLM, k-means ít khi được dùng để "khám phá nhóm" mà để **lượng tử hóa vector** (vector quantization): thay mỗi vector bằng chỉ số của tâm gần nhất. Đó là lõi của chỉ mục IVF và product quantization trong các thư viện tìm kiếm vector như FAISS, của các **codebook** (bảng mã) lượng tử hóa trọng số, và của các pipeline khử trùng lặp dữ liệu huấn luyện.

## Bài toán: tổng bình phương trong cụm

Cho $n$ điểm $x_1, \dots, x_n \in \mathbb{R}^d$ và số cụm $k$. Một lời giải gồm phép gán $c(i) \in \{1, \dots, k\}$ cho mỗi điểm và $k$ tâm $\mu_1, \dots, \mu_k$. k-means cực tiểu **tổng bình phương trong cụm** (within-cluster sum of squares, thư viện gọi là **inertia**):

$$J(c, \mu) = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2.$$

Hai bài toán con của $J$ đều có nghiệm đóng:

- **Cố định tâm, chọn phép gán**: mỗi số hạng chỉ phụ thuộc vào $c(i)$ của chính nó, nên gán mỗi điểm vào tâm gần nhất là tối ưu.
- **Cố định phép gán, chọn tâm**: với cụm $C_j$, đạo hàm của $\sum_{i \in C_j} \lVert x_i - \mu_j \rVert^2$ theo $\mu_j$ là $-2\sum_{i \in C_j}(x_i - \mu_j)$, bằng 0 khi $\mu_j$ là **trung bình** của cụm. Đây là cùng phép tính "trung bình cực tiểu tổng bình phương" như hệ số chặn của bình phương tối thiểu (mục 4.1, bài 1).

Bài toán chung thì khó: tìm cực tiểu toàn cục của $J$ là NP-khó, kể cả khi $k = 2$ nếu số chiều tùy ý. Mọi thuật toán dùng trong thực tế đều chỉ tìm một nghiệm tốt, không chứng minh được là tốt nhất.

Một đẳng thức giúp đọc $J$: tổng bình phương quanh trung bình chung (không đổi với dữ liệu đã cho) bằng tổng bình phương **trong** cụm cộng tổng bình phương **giữa** các cụm, $\sum_j |C_j| \lVert \mu_j - \bar x \rVert^2$. Cực tiểu phần trong cụm cũng là cực đại phần giữa các cụm: các cụm vừa chặt vừa xa nhau.

## Thuật toán Lloyd

**Thuật toán Lloyd** (hầu hết thư viện gọi nó là "k-means") luân phiên hai bài toán con: gán mỗi điểm vào tâm gần nhất, rồi đặt mỗi tâm vào trung bình cụm của nó, lặp tới khi phép gán không đổi.

**Ví dụ tính tay.** Sáu điểm một chiều $1, 2, 3, 10, 11, 12$, $k = 2$, khởi tạo tâm $\mu = (1, 2)$.

1. Gán: điểm 1 vào tâm 1; điểm 2, 3, 10, 11, 12 gần tâm 2 hơn. $J = 0 + 0 + 1 + 64 + 81 + 100 = 246$. Cập nhật: $\mu_1 = 1$, $\mu_2 = (2 + 3 + 10 + 11 + 12)/5 = 7{,}6$.
2. Gán: 1, 2, 3 vào tâm 1 (điểm 3 cách tâm 1 là 2, cách tâm 2 là 4,6); 10, 11, 12 vào tâm 2. $J = 0 + 1 + 4 + 5{,}76 + 11{,}56 + 19{,}36 = 41{,}68$. Cập nhật: $\mu = (2, 11)$.
3. Gán: không đổi, $J = 1 + 0 + 1 + 1 + 0 + 1 = 4$. Dừng.

**Vì sao $J$ không bao giờ tăng.** Bước gán giữ tâm cố định và chọn phép gán tối ưu cho các tâm đó, nên $J$ không tăng. Bước cập nhật giữ phép gán cố định và chọn tâm tối ưu cho phép gán đó, nên $J$ cũng không tăng.

Với một quy tắc hòa cố định (như chọn tâm có chỉ số nhỏ nhất), một vòng không làm $J$ giảm ngặt thì cũng không đổi tâm (trung bình là tâm tối ưu duy nhất của một cụm), nên vòng sau giữ nguyên phép gán và thuật toán dừng. Vì vậy trước khi dừng, $J$ giảm ngặt sau mỗi vòng, không phép gán nào lặp lại, và có hữu hạn cách chia $n$ điểm thành $k$ nhóm: thuật toán dừng sau hữu hạn bước.

Nhưng điểm dừng chỉ là một **điểm bất động**: mỗi điểm đã ở tâm gần nhất và mỗi tâm đã là trung bình cụm. Đó là một cực tiểu địa phương, không nhất thiết là cực tiểu toàn cục. Khởi tạo $\mu = (1, 12)$ ở ví dụ trên chỉ cần hai bước ($J$: 10 rồi 4); một khởi tạo tệ trên dữ liệu nhiều cụm có thể dừng ở một nghiệm tệ gấp đôi, như phần sau đo.

**Chi phí và cách tính khoảng cách.** Mỗi vòng tốn $O(nkd)$, gần như toàn bộ nằm ở ma trận khoảng cách $n \times k$. Đừng tính nó bằng broadcasting $(n, k, d)$: với $n = 10^5$, $k = 1\,024$, $d = 384$ đó là 315 GB float64. Khai triển

$$\lVert x - \mu \rVert^2 = \lVert x \rVert^2 - 2\, x^\top \mu + \lVert \mu \rVert^2$$

biến phần chính thành một phép nhân ma trận $X M^\top$ (mục 2.1, bài 2), chạy bằng BLAS; đây là cách đã gặp ở mục 2.1, bài 3. Cái giá là **sai số do triệt tiêu** khi $x$ gần $\mu$ và cả hai có chuẩn lớn: hiệu của hai số lớn gần bằng nhau có thể ra số âm cỡ $-10^{-9}$, nên luôn chặn dưới bằng 0 trước khi lấy căn hay so sánh với 0.

Hai quy ước nhỏ cần cố định để kết quả tái lập được: khi hòa khoảng cách, chọn tâm có chỉ số nhỏ nhất (`argmin` của NumPy làm đúng vậy); và xử lý **cụm rỗng**.

**Cụm rỗng.** Nếu không điểm nào gần tâm $j$ nhất, trung bình cụm $j$ không xác định. Bỏ cụm đi thì mất một tâm; giữ nguyên tâm cũ thì nó thường rỗng mãi. Cách của scikit-learn và của bài tập: đặt tâm rỗng vào điểm đang xa tâm của nó nhất, tức điểm đóng góp nhiều nhất vào $J$. Ở bước gán sau, điểm đó có khoảng cách 0 tới tâm mới, nên $J$ vẫn không tăng.

:::question lloyd-trace

:::question lloyd-properties

## Cực tiểu địa phương và k-means++

Có thể đo trực tiếp một cực tiểu địa phương tệ tới đâu. Dữ liệu: 15 cụm Gauss hai chiều, mỗi cụm 100 điểm (độ lệch chuẩn 0,5, tâm rải đều trong hình vuông $20 \times 20$, có vài cặp cụm chồng lên nhau). Chạy Lloyd 200 lần với mỗi cách khởi tạo, và so $J$ cuối với nghiệm tốt nhất tìm được trong mọi lần chạy:

| khởi tạo | $J$ / tốt nhất (trung vị) | phân vị 90 % | tệ nhất | số vòng Lloyd trung bình |
|---|---|---|---|---|
| $k$ điểm ngẫu nhiên, rồi Lloyd | 1,86 | 2,99 | 6,35 | 14,3 |
| k-means++, chưa chạy Lloyd | 2,36 | 3,31 | 5,31 | 0 |
| k-means++, rồi Lloyd | **1,12** | 1,46 | 2,63 | 11,8 |

Chia 200 lần chạy thành 20 nhóm 10 lần và giữ nghiệm tốt nhất mỗi nhóm: với k-means++, nhóm tệ nhất chỉ cao hơn nghiệm tốt nhất 8 %; với khởi tạo ngẫu nhiên, nhóm tệ nhất vẫn cao gấp 2,07 lần.

Khởi tạo ngẫu nhiên hay đặt hai tâm vào cùng một cụm thật và để một cụm khác không có tâm nào; Lloyd không sửa được việc đặt sai đó, vì một tâm không "nhảy" qua vùng trống giữa hai cụm.

**k-means++** (Arthur và Vassilvitskii, 2007) chọn tâm sao cho chúng trải ra:

1. Chọn tâm đầu tiên là một điểm ngẫu nhiên đều.
2. Với mỗi điểm, tính $D(x)^2$: bình phương khoảng cách tới tâm **gần nhất** đã chọn.
3. Chọn tâm tiếp theo là điểm $x$ với xác suất $D(x)^2 / \sum_y D(y)^2$. Lặp bước 2 và 3 tới khi đủ $k$ tâm.

Điểm đã là tâm có $D = 0$ nên không bao giờ bị chọn lại; điểm ở một cụm chưa có tâm thì có $D^2$ lớn và gần như chắc chắn được chọn. Ví dụ: bốn điểm $0, 1, 3, 10$ và tâm đầu ở 0. $D^2 = (0, 1, 9, 100)$, nên điểm 10 được chọn với xác suất $100/110 \approx 0{,}91$, điểm 1 chỉ với $1/110$.

**Bảo đảm lý thuyết**: kỳ vọng của $J$ ngay sau bước khởi tạo (chưa chạy Lloyd) không vượt quá $8(\ln k + 2)$ lần $J$ tối ưu. Đó là một bảo đảm $O(\log k)$ **theo kỳ vọng**, cho riêng bước khởi tạo; một lần chạy cụ thể có thể tệ hơn (cột tệ nhất ở bảng trên), và Lloyd sau đó chỉ làm $J$ giảm thêm. Trong thực tế, con số đo được quan trọng hơn bảo đảm này: trên bảng, k-means++ cộng Lloyd có trung vị 1,12 so với 1,86, và còn hội tụ nhanh hơn.

Ba chi tiết khi dùng thư viện:

- **`n_init`**: chạy nhiều lần từ các khởi tạo khác nhau và giữ nghiệm có $J$ nhỏ nhất. Vì Lloyd rẻ, đây là cách rẻ nhất để giảm rủi ro cực tiểu địa phương xấu.
- **Greedy k-means++**: scikit-learn thử $2 + \lfloor \ln k \rfloor$ ứng viên ở mỗi bước và giữ ứng viên làm $J$ giảm nhiều nhất. Bài tập dùng bản gốc một ứng viên, với thứ tự rút số ngẫu nhiên cố định để test tái lập được.
- **Chi phí**: k-means++ cần $k$ lượt tuần tự qua dữ liệu. Với $k$ hàng nghìn trên hàng trăm triệu vector, người ta dùng k-means‖ (chọn nhiều tâm mỗi lượt) hoặc chỉ khởi tạo và huấn luyện trên một mẫu con.

:::question kmeanspp-probability

## Chọn $k$

$J$ giảm khi $k$ tăng (với nghiệm tối ưu, thêm một tâm không bao giờ làm $J$ tăng) và bằng 0 khi $k = n$, nên không chọn $k$ bằng cách cực tiểu $J$. Hai công cụ phổ biến:

- **Phương pháp khuỷu tay** (elbow): vẽ $J$ theo $k$ và tìm điểm mà thêm cụm không còn giảm $J$ nhiều.
- **Silhouette**: với điểm $i$, $a(i)$ là khoảng cách trung bình tới các điểm cùng cụm, $b(i)$ là khoảng cách trung bình nhỏ nhất tới các điểm của một cụm khác; $s(i) = (b(i) - a(i)) / \max(a(i), b(i)) \in [-1, 1]$. Trung bình $s$ gần 1 nghĩa là cụm chặt và tách rời. Chi phí $O(n^2 d)$, nên thường tính trên một mẫu.

Hai bộ dữ liệu hai chiều, mỗi bộ 1 000 điểm: bộ A có 5 cụm Gauss thật, bộ B là phân phối đều trên một hình vuông (không có cụm nào). Với mỗi $k$, giữ nghiệm tốt nhất trong 10 lần k-means++.

| $k$ | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| A: $J_k / J_{k-1}$ | | 0,64 | 0,48 | **0,45** | 0,92 | 0,92 | 0,92 |
| A: silhouette | 0,389 | 0,456 | 0,575 | **0,647** | 0,576 | 0,515 | 0,469 |
| B: $J_k / J_{k-1}$ | | 0,62 | 0,64 | 0,84 | 0,83 | 0,84 | 0,85 |
| B: silhouette | 0,357 | 0,387 | 0,409 | 0,381 | 0,373 | 0,387 | 0,372 |

Với A, cả hai công cụ chỉ đúng $k = 5$: từ 3 tới 5, mỗi cụm thêm vào cắt $J$ từ 36 % tới 55 %, sau đó chỉ 8 %. Với B, không có khuỷu tay rõ, và silhouette vẫn quanh 0,4 dù dữ liệu **không có cụm**. k-means luôn trả về $k$ cụm, có cấu trúc hay không; một silhouette dương không chứng minh cụm tồn tại.

Trong hệ LLM, $k$ hiếm khi được chọn bằng các tiêu chí này. Số danh sách của chỉ mục IVF được chọn theo đánh đổi recall và độ trễ; số tâm của một codebook được chọn theo số bit (256 tâm là đúng một byte). $k$ là một siêu tham số được chọn bằng chỉ số của bài toán phía sau, trên dữ liệu không dùng để fit, như $\lambda$ ở mục 4.1, bài 3, chọn trên validation như mục 4.2, bài 1.

:::question choosing-k

## Thang đo, khoảng cách và hình dạng cụm

k-means đo mọi thứ bằng khoảng cách Euclid, nên nó kế thừa mọi giả định của khoảng cách đó.

**Thang đo.** Hai đặc trưng của một log đánh giá: độ dài câu trả lời (trung bình 800 token, độ lệch chuẩn 300, không liên quan tới nhóm nào) và một điểm số tách rõ hai nhóm (hai nhóm cách nhau 4, độ lệch chuẩn 1). Trên dữ liệu gốc, k-means với $k = 2$ chia theo độ dài vì đó là trục có phương sai lớn nhất, và chỉ khớp với hai nhóm thật ở 51 % số điểm, không hơn đoán ngẫu nhiên.

Chuẩn hóa từng cột về độ lệch chuẩn 1 trước, kết quả khớp 97 %. Như ở mục 4.1, bài 1, thống kê chuẩn hóa chỉ tính trên dữ liệu dùng để fit; tính trên toàn bộ dữ liệu là một dạng rò rỉ (mục 4.2, bài 1).

**Hình dạng.** Mỗi điểm thuộc tâm gần nhất, nên biên giữa hai cụm là mặt phẳng trung trực của hai tâm, và mọi cụm là một ô lồi (ô Voronoi). k-means hợp với các cụm gần tròn và cỡ tương đương; nó cắt sai các cụm dài, cong hay lồng nhau, và kéo tâm về phía ngoại lai vì dùng trung bình. Khi cần cụm có hình dạng khác, người ta dùng mô hình hỗn hợp Gauss, DBSCAN hay phân cụm phân cấp, đổi lại chi phí cao hơn nhiều.

Mô hình hỗn hợp Gauss fit bằng thuật toán EM có thể xem là một k-means "mềm": thay vì gán mỗi điểm vào đúng một tâm, nó gán cho mỗi cụm một xác suất, và mỗi cụm có ma trận hiệp phương sai riêng nên cụm có thể dài hay nghiêng.

**Embedding và khoảng cách cosine.** Mô hình embedding văn bản được huấn luyện sao cho **hướng** của vector mang nghĩa (mục 2.1, bài 1); độ dài vector thường phản ánh những thứ khác.

Thí nghiệm: 3 000 vector 64 chiều thuộc 10 chủ đề (cosine trung bình 0,41 trong cùng chủ đề, 0,00 giữa hai chủ đề), rồi nhân mỗi vector với một độ dài ngẫu nhiên (phân vị 5 % là 0,29, phân vị 95 % là 3,75). k-means Euclid trên vector gốc cho **độ thuần khiết** (purity: tỉ lệ điểm thuộc nhãn chiếm đa số trong cụm của nó) 0,42: nó gom các vector ngắn lại với nhau, bất kể chủ đề. Chuẩn hóa mọi vector về độ dài 1 trước, độ thuần khiết là 1,00.

Với vector đơn vị, $\lVert x - \mu \rVert^2 = \lVert \mu \rVert^2 + 1 - 2x^\top \mu$, nên khoảng cách Euclid xếp hạng gần như cosine. **Spherical k-means** đi thêm một bước: chuẩn hóa cả tâm về độ dài 1 sau mỗi lần cập nhật, để phép gán đúng là cosine lớn nhất.

**Dữ liệu lớn: mini-batch k-means.** Mỗi vòng Lloyd đọc toàn bộ dữ liệu. Mini-batch k-means (Sculley, 2010) mỗi bước lấy một lô ngẫu nhiên, gán lô vào tâm gần nhất, và kéo mỗi tâm về phía các điểm của nó với learning rate $1/(\text{số điểm tâm đó đã nhận})$, tức mỗi tâm là trung bình cộng dồn (running mean) của mọi điểm nó từng nhận.

So sánh trên 200 000 điểm 32 chiều, $k = 64$, cùng một khởi tạo k-means++: Lloyd đầy đủ 5 vòng mất 1,8 s và cho $J/n = 48{,}93$ (20 vòng: 48,92); mini-batch 200 bước với lô 1 024 điểm, tức nhìn khoảng một lượt dữ liệu, mất 0,39 s và cho $J/n = 53{,}49$, tệ hơn 9 %. Đó là đánh đổi điển hình: nhanh hơn nhiều lần, $J$ cao hơn vài phần trăm.

:::question embedding-distance

## k-means trong hệ thống LLM

Các con số dưới đây đo trên dữ liệu thật: ma trận embedding token của mô hình `paraphrase-multilingual-MiniLM-L12-v2` (250 037 hàng, 384 chiều), mỗi hàng chuẩn hóa về độ dài 1. Lấy ngẫu nhiên 100 000 hàng làm cơ sở dữ liệu và 1 000 hàng khác làm câu hỏi; "đúng" là 10 láng giềng gần nhất theo tìm kiếm chính xác (mục 2.1, bài 1); **recall@10** là tỉ lệ trong 10 láng giềng đúng mà chỉ mục trả về. Các codebook được huấn luyện bằng 15 vòng Lloyd trên 30 000 vector.

**IVF: k-means làm bộ lượng tử hóa thô.** Chỉ mục **IVF** (inverted file) chạy k-means với $n_\text{list}$ tâm trên cơ sở dữ liệu, rồi xếp mỗi vector vào danh sách của tâm gần nhất. Khi tìm kiếm, chỉ quét các vector trong $n_\text{probe}$ danh sách có tâm gần câu hỏi nhất. Láng giềng thật nằm ở danh sách khác thì bị bỏ lỡ: đó là nguồn sai số duy nhất của IVF khi các vector trong danh sách được lưu nguyên (`IndexIVFFlat` trong FAISS). Với $n_\text{list} = 1\,024$:

| $n_\text{probe}$ | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| recall@10 | 0,450 | 0,636 | 0,776 | 0,893 |
| tỉ lệ cơ sở dữ liệu phải quét | 0,17 % | 0,67 % | 2,63 % | 10,05 % |

$n_\text{probe}$ là tham số chính điều chỉnh đánh đổi giữa recall và độ trễ, đổi được lúc truy vấn mà không xây lại chỉ mục. Hướng dẫn của FAISS gợi ý $n_\text{list}$ cỡ $4\sqrt{N}$ tới $16\sqrt{N}$ khi $N$ dưới một triệu vector; với $N = 100\,000$, mức dưới là $4\sqrt{N} \approx 1\,265$, nên $n_\text{list} = 1\,024$ ở đây hơi thấp hơn khuyến nghị.

**Product quantization: nén vector.** Một vector float32 384 chiều chiếm 1 536 byte; một tỉ vector như vậy là 1,5 TB, không vừa RAM. **Product quantization** (PQ, Jégou và cộng sự, 2011) chia mỗi vector thành $m$ đoạn con $d/m$ chiều, chạy k-means riêng trên từng không gian con với $k_s = 256$ tâm, và lưu mỗi vector bằng $m$ chỉ số, mỗi chỉ số một byte. Số vector tái tạo được là $256^m$, trong khi chỉ phải lưu $m \cdot 256$ tâm con: đó là lý do chia nhỏ, vì một k-means duy nhất với $256^m$ tâm là không thể huấn luyện.

Tìm kiếm trên mã PQ dùng **tính khoảng cách bất đối xứng** (asymmetric distance computation, ADC): câu hỏi giữ nguyên dạng float, chỉ cơ sở dữ liệu bị nén. Với mỗi câu hỏi, tính trước bảng $T_j[c] = \lVert q^{(j)} - \mu^{(j)}_c \rVert^2$ cho mọi đoạn $j$ và mọi tâm $c$ ($m \times 256$ số); khoảng cách tới vector có mã $(c_1, \dots, c_m)$ là $\sum_j T_j[c_j]$, tức $m$ phép tra bảng và cộng, không giải nén gì. Tổng đó đúng bằng khoảng cách tới vector tái tạo. Kết quả đo:

| $m$ | byte mỗi vector | tỉ lệ nén | sai số tái tạo tương đối | recall@10 | recall@10 sau khi xếp lại top-100 |
|---|---|---|---|---|---|
| 8 | 8 | 192 | 0,73 | 0,242 | 0,543 |
| 16 | 16 | 96 | 0,62 | 0,375 | 0,704 |
| 32 | 32 | 48 | 0,43 | 0,531 | 0,869 |
| 64 | 64 | 24 | 0,20 | 0,651 | 0,971 |

Mã càng ngắn, khoảng cách xấp xỉ càng thô: với 8 byte, sai số tái tạo bằng 73 % năng lượng của vector và chỉ một phần tư số láng giềng đúng lọt vào top-10. Ma trận embedding token là trường hợp khó, vì phương sai của nó trải đều trên nhiều chiều (bài 2 đo phổ của nó); recall phụ thuộc mạnh vào dữ liệu, nên luôn đo trên dữ liệu của chính mình với tìm kiếm chính xác làm chuẩn.

Cột cuối là cách các hệ thống thật dùng PQ: lấy vài trăm ứng viên bằng ADC, rồi tính lại khoảng cách chính xác cho chúng từ bản gốc (trên đĩa hay trên một máy khác). Với 32 byte mỗi vector, xếp lại top-100 nâng recall@10 từ 0,531 lên 0,869. FAISS ghép hai ý tưởng thành chỉ mục IVF-PQ (`IndexIVFPQ`): IVF chọn danh sách, PQ nén **phần dư** của mỗi vector so với tâm danh sách của nó. Mục 10.1, bài 2 quay lại các chỉ mục này cùng đồ thị HNSW.

**Codebook cho trọng số và KV cache.** Lượng tử hóa 4 bit đều (int4) đặt 16 mức cách đều trên mỗi hàng: bản đối xứng trải chúng đều trên $[-\max|w|, \max|w|]$, bản bất đối xứng (min–max) trải chúng từ giá trị nhỏ nhất tới lớn nhất của hàng. Trọng số thật tập trung quanh 0 và có đuôi dài, nên phần lớn mức đều bị phí cho vùng thưa. Chạy k-means một chiều với 16 tâm trên mỗi hàng là đặt 16 mức theo đúng phân phối của hàng đó (đây là thuật toán Lloyd–Max cho lượng tử hóa vô hướng).

Sai số bình phương tương đối $\lVert W - \hat W \rVert^2 / \lVert W \rVert^2$ trên hai ma trận của cùng mô hình MiniLM, cả ba cách đều 16 mức theo hàng:

| ma trận | int4 đối xứng | int4 min–max | codebook k-means |
|---|---|---|---|
| FFN lớp 0 ($1\,536 \times 384$) | 0,0175 | 0,0141 | 0,0116 |
| query lớp 6 ($384 \times 384$) | 0,0185 | 0,0151 | 0,0125 |

Với cùng 4 bit mỗi trọng số, codebook k-means giảm sai số khoảng 1,5 lần so với int4 đối xứng và 1,2 lần so với int4 min–max. Cái giá là codebook 16 số fp16 mỗi hàng (thêm 0,67 bit mỗi trọng số với hàng dài 384, so với 0,04 bit cho một thang fp16) và một phép tra bảng khi giải nén. SqueezeLLM dùng k-means có trọng số theo độ nhạy cho trọng số, KVQuant dùng mức không đều cho KV cache, AQLM cộng nhiều codebook vector để xuống khoảng 2 bit; NF4 của QLoRA là codebook cố định đặt theo phân vị của phân phối chuẩn. Mục 21.1 bàn về lượng tử hóa trọng số và KV cache.

**Khử trùng lặp dữ liệu huấn luyện.** Tìm các cặp gần trùng trong $n$ embedding bằng cách so mọi cặp tốn $n^2/2$ phép so. SemDeDup (Abbas và cộng sự, 2023) chạy k-means trên embedding trước, rồi chỉ so các cặp trong cùng cụm.

Thí nghiệm: 20 000 embedding token thật (đã chuẩn hóa về độ dài 1) cộng 500 bản gần trùng (cosine với bản gốc từ 0,967 trở lên). Với $k = 50$, số cặp phải so còn 2,08 % và 98,6 % cặp gần trùng nằm cùng cụm; với $k = 200$, còn 0,56 % số cặp và 99,8 % cặp được giữ. Cặp nằm sát biên giữa hai ô Voronoi có thể bị tách: đó là phần recall đổi lấy tốc độ.

:::question pq-memory

:::question ivfpq-query

## Bài tập

Bài tập cài đặt k-means và product quantization bằng NumPy:

- `squared_distances`: ma trận khoảng cách bằng khai triển và một phép nhân ma trận, chặn dưới ở 0.
- `kmeans_plusplus`: khởi tạo với thứ tự rút số ngẫu nhiên cố định.
- `update_centers` và `lloyd`: trung bình cụm, quy tắc cụm rỗng, dừng khi phép gán không đổi.
- `inertia` và `kmeans`: nhiều lần khởi tạo, giữ nghiệm tốt nhất.
- `pq_train`, `pq_encode`, `pq_decode`, `adc_distances`: product quantization và tính khoảng cách bất đối xứng.

Test kiểm tra thứ tự rút số ngẫu nhiên của k-means++ đúng hợp đồng, kiểm rằng $J$ không bao giờ tăng qua các bước Lloyd và nghiệm cuối là một điểm bất động, rằng khoảng cách ADC đúng bằng khoảng cách tới vector giải nén mà không cần giải nén, và rằng xếp hạng theo ADC tìm lại phần lớn láng giềng thật.

:::exercise kmeans-pq

## Tóm tắt

- Mỗi bước Lloyd không làm $J$ tăng, nhưng thuật toán chỉ tới cực tiểu địa phương: khởi tạo bằng k-means++, chạy nhiều lần và giữ nghiệm tốt nhất.
- k-means luôn trả về $k$ cụm, dù dữ liệu có cấu trúc hay không. Trong hệ LLM, chọn $k$ theo recall, độ trễ hay số bit.
- Khoảng cách Euclid phụ thuộc thang đo: chuẩn hóa các cột khác đơn vị, và đưa embedding về độ dài 1.
- IVF bỏ lỡ láng giềng nằm ở danh sách không quét; PQ làm khoảng cách thô đi. Xếp lại ứng viên bằng vector gốc nâng recall lên rõ rệt.
- Mục 10.1, bài 2 quay lại các chỉ mục này cùng HNSW; mục 21.1 bàn về lượng tử hóa trọng số.
