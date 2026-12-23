# Vector và độ tương đồng

Mọi thứ một mô hình ngôn ngữ "biết" đều nằm trong các vector: mỗi token được tra thành một vector embedding vài nghìn chiều, mỗi lớp biến vector này thành vector khác, và attention quyết định token nào nhìn vào token nào bằng **tích vô hướng** giữa các vector. Một hệ RAG tìm tài liệu liên quan bằng cách so **cosine similarity** giữa embedding của câu hỏi và của hàng triệu đoạn văn. Bài này dạy các phép toán trên vector, các loại chuẩn (norm), tích vô hướng và ý nghĩa hình học của nó, phép chiếu, một hiện tượng kỳ lạ của không gian nhiều chiều mà mọi kỹ sư LLM cần biết, và cách tìm kiếm theo độ tương đồng trên một ma trận embedding cho nhanh. Bài tập là phần lõi của bộ tìm kiếm chính xác trong một hệ RAG.

## Vector là gì

Một vector $x \in \mathbb{R}^d$ là một danh sách $d$ số thực $x = (x_1, \dots, x_d)$. Có ba cách nhìn, đều hữu ích:

- **Một điểm** trong không gian $d$ chiều. Hai embedding gần nhau là hai điểm gần nhau.
- **Một mũi tên** từ gốc tọa độ: có hướng và độ dài. Cosine similarity chỉ quan tâm tới hướng.
- **Một hàng trong bộ nhớ**: $d$ số liền nhau, mỗi số 4 byte (float32) hay 2 byte (bfloat16). Embedding của Llama 3 8B có $d = 4096$: một vector là 16 KB ở float32. Một triệu đoạn văn với embedding 384 chiều là 1,5 GB.

Hai phép toán cơ bản làm theo từng thành phần: **cộng** $(x + y)_i = x_i + y_i$ và **nhân với một số** $(c\,x)_i = c\,x_i$. Kết hợp chúng được một **tổ hợp tuyến tính** $c_1 v_1 + c_2 v_2 + \dots + c_k v_k$, khái niệm trung tâm của cả module: đầu ra của attention là một tổ hợp tuyến tính của các vector value, với hệ số là trọng số softmax.

Trong NumPy, một vector là một mảng một chiều, và mọi phép toán chạy trên cả mảng cùng lúc bằng code C (đã vector hóa). Đo trong container Lab, tích vô hướng của hai vector một triệu phần tử mất 29 ms với vòng lặp Python trên hai `list`, và 0,09 ms với `a @ b`: nhanh hơn khoảng 300 lần. Mỗi bước của vòng lặp Python phải giải mã bytecode, kiểm tra kiểu và cấp phát một đối tượng `float` mới (mục 1.1, "mảng và cache"); `a @ b` chạy một vòng lặp C trên bộ nhớ liền kề, dùng lệnh SIMD. Quy tắc cho cả module: **không lặp Python qua các phần tử**, hãy diễn đạt phép tính thành phép toán trên cả mảng.

## Tích vô hướng

**Tích vô hướng** (dot product) của hai vector cùng số chiều:

$$x \cdot y = \sum_{i=1}^{d} x_i y_i$$

Ví dụ tính tay: $x = (1, 2, 2)$, $y = (2, 0, 1)$ cho $x \cdot y = 1 \cdot 2 + 2 \cdot 0 + 2 \cdot 1 = 4$.

Tích vô hướng có một ý nghĩa hình học:

$$x \cdot y = \|x\|\,\|y\| \cos\theta$$

trong đó $\theta$ là góc giữa hai vector và $\|x\|$ là độ dài (chuẩn L2) của $x$. Vì vậy:

- $x \cdot y > 0$: hai vector cùng phía (góc nhọn); $< 0$: ngược phía; $= 0$: **trực giao** (vuông góc).
- Độ lớn phụ thuộc cả **độ dài** lẫn **góc**. Hai vector cùng hướng nhưng một cái dài gấp đôi cho tích gấp đôi.

Chi phí: $d$ phép nhân và $d$ phép cộng, tức $2d$ FLOP (phép toán số thực), đọc $2d$ số. Một phép nhân ma trận chỉ là rất nhiều tích vô hướng (bài sau).

:::question dot-by-hand

## Chuẩn: đo độ dài

Một **chuẩn** (norm) gán cho mỗi vector một độ dài không âm. Ba chuẩn hay gặp:

| Chuẩn | Công thức | $(3, -4)$ | Dùng ở đâu |
|---|---|---|---|
| L2 (Euclid) | $\|x\|_2 = \sqrt{\sum x_i^2}$ | 5 | khoảng cách, cosine, RMSNorm, gradient clipping |
| L1 | $\|x\|_1 = \sum \lvert x_i \rvert$ | 7 | regularization tạo nghiệm thưa (Lasso) |
| L∞ | $\|x\|_\infty = \max \lvert x_i \rvert$ | 4 | scale khi lượng tử hóa (mục 2.6: scale = max\|x\| / 448 cho E4M3) |

Mặc định "chuẩn" là L2, và $\|x\|_2^2 = x \cdot x$. **Chuẩn hóa** (normalize) một vector là chia nó cho chuẩn của nó để được **vector đơn vị** (độ dài 1) cùng hướng: $(3, 4) / 5 = (0{,}6;\ 0{,}8)$. Vector 0 không chuẩn hóa được (chia 0 cho 0 ra `nan`), và code thật phải xử lý trường hợp này, ví dụ một đoạn văn rỗng có embedding toàn 0.

Tính chuẩn của float16 cần cẩn thận: bình phương của một thành phần 300 đã là 90 000, vượt số lớn nhất của float16 (65 504, mục 2.6). Vì vậy RMSNorm và LayerNorm tính trong float32 kể cả khi mô hình chạy float16.

:::question norms

## Cosine similarity và khoảng cách

**Cosine similarity** bỏ độ dài, chỉ giữ góc:

$$\cos(x, y) = \frac{x \cdot y}{\|x\|\,\|y\|} \in [-1, 1]$$

Với ví dụ trên, $\|x\| = 3$, $\|y\| = \sqrt{5}$, nên $\cos = 4 / (3\sqrt{5}) \approx 0{,}596$. Giá trị 1 là cùng hướng, $-1$ là ngược hướng, 0 là trực giao.

Embedding của văn bản được dùng với cosine vì **hướng** mang nghĩa, còn độ dài thường phản ánh những thứ không liên quan (độ dài văn bản, tần suất từ). Trong thực tế, ta chuẩn hóa mọi embedding **một lần** lúc lưu, rồi cosine chỉ còn là tích vô hướng.

Ba thước đo phổ biến liên hệ chặt với nhau. Với hai vector **đơn vị**:

$$\|x - y\|^2 = \|x\|^2 + \|y\|^2 - 2\,x \cdot y = 2 - 2\cos(x, y)$$

Vậy khoảng cách L2 nhỏ nhất, tích vô hướng lớn nhất và cosine lớn nhất cho **cùng một thứ hạng** khi các vector đã chuẩn hóa. Khi chúng **chưa** chuẩn hóa, tích vô hướng ưu tiên các vector dài: một tài liệu có embedding dài gấp đôi được điểm gấp đôi. Bài toán "tìm tích vô hướng lớn nhất" (maximum inner product search, MIPS) là bài toán khác với tìm cosine lớn nhất, và các thư viện như FAISS tách riêng hai loại chỉ mục cho chúng.

:::question similarity-measures

## Phép chiếu và trực giao

**Phép chiếu** của $x$ lên hướng của $u$ là phần của $x$ nằm dọc theo $u$:

$$\mathrm{proj}_u(x) = \frac{x \cdot u}{u \cdot u}\, u$$

Phần còn lại, $x - \mathrm{proj}_u(x)$, **trực giao** với $u$. Ví dụ: chiếu $(3, 4)$ lên trục $y$, tức $u = (0, 2)$, được $\frac{8}{4}(0, 2) = (0, 4)$; phần còn lại là $(3, 0)$, và $(3, 0) \cdot (0, 2) = 0$.

Mọi vector đều tách được thành "phần theo $u$" cộng "phần vuông góc với $u$". Phép tách này xuất hiện nhiều nơi:

- **Bỏ một hướng khỏi embedding**: nếu một hướng mã hóa một thuộc tính không mong muốn (ví dụ một hướng "ngôn ngữ" làm truy vấn tiếng Việt chỉ khớp tài liệu tiếng Việt), chiếu bỏ hướng đó khỏi mọi embedding. Đây là kỹ thuật của các phương pháp gỡ thiên lệch embedding và "activation steering".
- **Gram–Schmidt**: lần lượt trừ khỏi mỗi vector phần chiếu lên các vector trước đó, để được một tập vector **trực chuẩn** (đơn vị và đôi một trực giao). `np.linalg.qr` làm đúng việc này, ổn định số hơn.
- **Hệ tọa độ trực chuẩn**: với một tập vector trực chuẩn $q_1, \dots, q_k$, tọa độ của $x$ theo $q_i$ chỉ là $x \cdot q_i$. Bài 4 dùng điều này cho SVD.

Với nhiều vector cùng lúc (các hàng của ma trận $X$) và một vector đơn vị $u$, các hệ số chiếu là $X u$ (một vector) và phần chiếu là `np.outer(X @ u, u)`: không cần vòng lặp.

:::question projection

## Nhiều chiều: hầu như mọi thứ đều trực giao

Trực giác hình học của ta đến từ 2 và 3 chiều, và nó sai ở 1000 chiều. Lấy ngẫu nhiên hai vector đơn vị (mỗi thành phần từ phân phối chuẩn, rồi chuẩn hóa) và tính cosine. Đo trong container Lab trên 2000 vector, tức khoảng 2 triệu cặp khác nhau:

| Số chiều $d$ | Trung bình cosine | Độ lệch chuẩn | Lớn nhất | $1/\sqrt{d}$ |
|---|---|---|---|---|
| 3 | 0,000 | 0,577 | 1,000 | 0,577 |
| 64 | 0,000 | 0,125 | 0,589 | 0,125 |
| 768 | 0,000 | 0,036 | 0,203 | 0,036 |
| 4096 | 0,000 | 0,016 | 0,087 | 0,016 |

Cosine của hai vector ngẫu nhiên tập trung quanh 0 với độ lệch chuẩn đúng bằng $1/\sqrt{d}$: ở 768 chiều, hai vector "không liên quan" gần như luôn **gần trực giao**. Lý do: cosine là trung bình của $d$ tích $x_i y_i$ độc lập, mỗi tích có trung bình 0, nên theo luật số lớn nó co về 0, với độ lệch giảm như $1/\sqrt{d}$.

Ba hệ quả thực tế:

- **Cosine 0,3 là nhiều.** Với embedding 768 chiều, 0,3 là hơn 8 lần độ lệch chuẩn của nhiễu. Ngưỡng "giống nhau" phải được hiệu chỉnh trên dữ liệu, không đoán theo trực giác 2D.
- **Rất nhiều hướng gần trực giao cùng tồn tại.** Không gian $d$ chiều chỉ có $d$ hướng trực giao tuyệt đối, nhưng chứa được số mũ (theo $d$) các hướng **gần** trực giao. Đây là một giả thuyết giải thích vì sao mô hình biểu diễn được nhiều khái niệm hơn số chiều (superposition).
- **Vì sao attention chia cho $\sqrt{d_k}$.** Nếu mỗi thành phần của $q$ và $k$ có phương sai 1, thì $q \cdot k$ là tổng của $d_k$ số hạng phương sai 1, nên có độ lệch chuẩn $\sqrt{d_k}$: với $d_k = 128$ là khoảng 11. Đưa điểm cỡ đó vào softmax làm nó gần như one-hot và gradient gần 0. Chia cho $\sqrt{d_k}$ đưa độ lệch chuẩn về 1 (module `attention-kv-cache` dùng đúng phép chia này).

:::question high-dimensional

## Tìm kiếm theo độ tương đồng

Bài toán của bộ tìm kiếm trong RAG: có $m$ tài liệu với embedding đã chuẩn hóa xếp thành các hàng của ma trận $D$ kích thước $(m, d)$, và $n$ câu hỏi xếp thành $Q$ kích thước $(n, d)$. Cần $k$ tài liệu có cosine cao nhất cho mỗi câu hỏi.

**Bước 1: mọi điểm số bằng một phép nhân ma trận.** Phần tử $(i, j)$ của $Q D^\top$ là $q_i \cdot d_j$: cả ma trận điểm $(n, m)$ là **một** lời gọi `Q @ D.T`, chạy trên thư viện BLAS tối ưu (bài sau). Đo trong container Lab với $n = 32$, $m = 100\,000$, $d = 384$ (float32, ma trận tài liệu 154 MB): 10 ms. Cùng việc đó bằng vòng lặp Python qua các tài liệu, gọi `np.dot` cho từng cặp, mất khoảng 90 ms **cho mỗi câu hỏi**, tức gần 3 giây cho 32 câu.

**Bước 2: chọn k lớn nhất mà không sắp xếp cả hàng.** Sắp xếp mỗi hàng 100 000 điểm tốn $O(m \log m)$, nhưng ta chỉ cần 10 phần tử. `np.argpartition(-s, k - 1, axis=1)` đưa $k$ phần tử lớn nhất lên đầu mỗi hàng, theo thứ tự bất kỳ, trong $O(m)$ (thuật toán introselect, họ hàng của quickselect ở mục 1.2). Sau đó chỉ cần sắp xếp $k$ phần tử đó. Đo trên ma trận điểm $(32, 100\,000)$: `argsort` cả hàng mất 216 ms, `argpartition` mất 24 ms, gần 9 lần nhanh hơn. Đây cũng là ý tưởng của bài top-k ở mục 1.4: chỉ trả giá cho phần bạn cần.

**Chính xác so với xấp xỉ.** Cách trên là tìm kiếm **chính xác** (brute force): chi phí tỉ lệ với $m \cdot d$ cho mỗi câu hỏi. Tới khoảng vài triệu tài liệu nó vẫn chạy tốt trên một GPU; quá mức đó, các hệ thống dùng chỉ mục **xấp xỉ** (approximate nearest neighbor: đồ thị HNSW, phân cụm IVF, lượng tử hóa vector PQ), đổi một chút độ chính xác (recall) lấy tốc độ. Mục 10.1, bài 2 quay lại các chỉ mục này. Bộ tìm kiếm chính xác bạn viết trong bài tập là **chuẩn để đo recall** của mọi chỉ mục xấp xỉ.

:::question top-k-selection

## Bài tập

Bạn sẽ viết bốn hàm của bộ tìm kiếm chính xác: chuẩn hóa từng hàng (hàng 0 phải ra 0, không ra `nan`), ma trận cosine bằng một phép nhân ma trận, chọn top-k bằng `argpartition`, và chiếu bỏ một hướng. Test kiểm tra các giá trị tính tay ở trên, so với vòng lặp tham chiếu trên dữ liệu ngẫu nhiên, và so thời gian `top_k` với một lần `argsort` toàn bộ hàng đo trong cùng lần chạy.

:::exercise similarity-search

## Tóm tắt

- Vector là điểm, mũi tên, và một dãy số liền nhau trong bộ nhớ; tổ hợp tuyến tính là phép toán trung tâm. Vector hóa bằng NumPy nhanh hơn vòng lặp Python hàng trăm lần.
- $x \cdot y = \|x\|\|y\|\cos\theta$: dấu cho biết cùng hay ngược hướng, 0 là trực giao. Một tích vô hướng tốn $2d$ FLOP.
- Chuẩn L2, L1, L∞ đo độ dài theo các cách khác nhau; chuẩn hóa xong, cosine là tích vô hướng, và cùng thứ hạng với khoảng cách L2.
- Phép chiếu tách một vector thành phần theo một hướng và phần trực giao với nó.
- Ở nhiều chiều, vector ngẫu nhiên gần trực giao, cosine dao động cỡ $1/\sqrt{d}$; đó là lý do attention chia cho $\sqrt{d_k}$.
- Tìm kiếm theo độ tương đồng là một phép nhân ma trận cộng một phép chọn top-k bằng `argpartition`.
