# Ma trận và phép nhân ma trận

Gần như toàn bộ thời gian tính của một LLM là phép nhân ma trận: các phép chiếu Q, K, V, phép chiếu đầu ra của attention, hai hoặc ba ma trận của khối MLP, và lớp đầu ra trên cả vocab. Hiểu phép nhân ma trận theo ba cách nhìn, biết đếm số FLOP và số byte của nó, và biết vì sao thư viện BLAS nhanh hơn vòng lặp tự viết hàng nghìn lần là nền móng cho mọi mục về hiệu năng phía sau (GPU, roofline, CUDA, Triton). Bài này dạy ma trận như một phép biến đổi tuyến tính, quy ước của lớp linear, chi phí và arithmetic intensity, kỹ thuật chia tile, phép nhân theo batch, và vì sao gần như không bao giờ nên tính ma trận nghịch đảo. Bài tập là một lớp linear, một hàm đếm chi phí, và phép nhân ma trận theo tile.

## Ma trận là một phép biến đổi tuyến tính

Một ma trận $A$ kích thước $m \times k$ là một bảng số $m$ hàng, $k$ cột. Nhân nó với một vector $x \in \mathbb{R}^k$ cho một vector $y = Ax \in \mathbb{R}^m$ với $y_i = \sum_j A_{ij} x_j$: mỗi thành phần của $y$ là **tích vô hướng** của một hàng của $A$ với $x$ (bài trước).

Cách nhìn quan trọng hơn: $A$ là một **hàm** biến vector $k$ chiều thành vector $m$ chiều, và hàm đó **tuyến tính**: $A(x + y) = Ax + Ay$ và $A(cx) = c\,Ax$. Ngược lại, mọi hàm tuyến tính từ $\mathbb{R}^k$ sang $\mathbb{R}^m$ đều là một ma trận: cột $j$ của $A$ chính là ảnh của vector đơn vị thứ $j$. Quay, co giãn, chiếu, hoán vị các thành phần đều là ma trận. Một lớp linear của mạng nơ-ron học một phép biến đổi như vậy; hàm kích hoạt phi tuyến (GELU, SiLU) giữa các lớp là thứ làm cả mạng không sụp về một ma trận duy nhất, vì tích của các ma trận vẫn là một ma trận.

## Ba cách nhìn phép nhân ma trận

Tích của $A$ ($m \times k$) và $B$ ($k \times n$) là $C = AB$ ($m \times n$), chỉ xác định khi **chiều trong** bằng nhau ($k$):

$$C_{ij} = \sum_{p=1}^{k} A_{ip} B_{pj}$$

Ví dụ tính tay:

$$\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix} \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix} = \begin{pmatrix} 1 \cdot 5 + 2 \cdot 7 & 1 \cdot 6 + 2 \cdot 8 \\ 3 \cdot 5 + 4 \cdot 7 & 3 \cdot 6 + 4 \cdot 8 \end{pmatrix} = \begin{pmatrix} 19 & 22 \\ 43 & 50 \end{pmatrix}$$

Cùng một phép tính, ba cách nhìn, mỗi cách dẫn tới một cách cài đặt khác:

1. **Tích vô hướng**: $C_{ij}$ là tích vô hướng của hàng $i$ của $A$ với cột $j$ của $B$. Đây là định nghĩa ở trên, và là cách vòng lặp ba tầng ngây thơ làm.
2. **Tổ hợp tuyến tính của các cột**: cột $j$ của $C$ là $A$ nhân với cột $j$ của $B$, tức một tổ hợp tuyến tính của các cột của $A$ với hệ số lấy từ cột $j$ của $B$. Trong ví dụ, cột đầu của $C$ là $5 \cdot (1, 3) + 7 \cdot (2, 4) = (19, 43)$. Attention dùng đúng cách nhìn này theo hàng: đầu ra của mỗi token là tổ hợp tuyến tính của các vector value.
3. **Tổng các tích ngoài**: $C = \sum_{p} a_p b_p^\top$, với $a_p$ là cột $p$ của $A$ và $b_p^\top$ là hàng $p$ của $B$. Mỗi số hạng là một ma trận hạng 1 (bài 4). Cách nhìn này là nền của kỹ thuật chia tile và của split-K (mục 2.6): tách tổng theo $p$ thành nhiều phần, tính riêng, rồi cộng lại.

Các tính chất cần nhớ: phép nhân **kết hợp** $(AB)C = A(BC)$ (về toán học; trên số thực dấu phẩy động chỉ gần đúng, mục 2.6), **không giao hoán** ($AB \ne BA$ nói chung, thậm chí $BA$ có thể không xác định), có ma trận đơn vị $I$ với $AI = IA = A$, và **chuyển vị** đảo thứ tự: $(AB)^\top = B^\top A^\top$.

:::question matmul-by-hand

## Lớp linear và quy ước của PyTorch

Một lớp linear với $k$ đặc trưng vào và $m$ đặc trưng ra tính $y = Wx + b$. PyTorch lưu `weight` với shape `(out, in)` = $(m, k)$, nhưng đầu vào là một **batch** các vector xếp thành hàng, shape `(..., in)`. Vì vậy `nn.Linear` tính

$$Y = X W^\top + b$$

với $X$ shape $(\text{batch}, k)$ và kết quả $(\text{batch}, m)$. Với một batch 8 chuỗi, mỗi chuỗi 2048 token, ở chiều ẩn 4096, mọi token đi qua cùng một ma trận, nên phép tính là một phép nhân $(16\,384, 4096) \times (4096, d_\text{out})$: batch và độ dài chuỗi gộp lại thành **số hàng** của phép nhân ma trận, ở đây 16 384. Toán tử `@` của NumPy và PyTorch tự broadcast qua mọi chiều đứng trước (bài 3), nên `x @ weight.T` đúng cho `x` shape `(8, 2048, 4096)`.

Cộng bias $b$ (shape $(m,)$) vào kết quả $(\dots, m)$ cũng là broadcast: cùng một bias cho mọi token. Nhiều LLM hiện đại (Llama, Mistral) bỏ hẳn bias trong các lớp linear.

**Chuyển vị không tốn gì.** `weight.T` trong NumPy chỉ là một **view** với strides đảo ngược, không chép dữ liệu, và BLAS nhận cờ "chuyển vị" trực tiếp. Đo trong container Lab với hai ma trận float32 $2048 \times 2048$: `A @ B` và `A @ B.T` đều 47 ms; còn chép `B.T` thành mảng liền kề trước (`np.ascontiguousarray`) lại làm tổng thời gian lên 59 ms.

:::question linear-shapes

## Chi phí: FLOP, byte và arithmetic intensity

Phép nhân $(m, k) \times (k, n)$ có $mn$ phần tử kết quả, mỗi phần tử là một tích vô hướng độ dài $k$: $k$ phép nhân và $k$ phép cộng. Tổng cộng

$$\text{FLOP} = 2mkn$$

Đây là công thức đáng thuộc nhất của cả lộ trình. Hệ quả: một forward pass của một LLM tốn khoảng **2 × số tham số FLOP cho mỗi token** (mỗi trọng số tham gia đúng một phép nhân và một phép cộng), chưa tính attention. Một mô hình 8 tỉ tham số tốn khoảng 16 GFLOP mỗi token; huấn luyện (forward + backward) tốn khoảng 3 lần thế, tức quy tắc "6 × tham số × token" khi ước lượng chi phí huấn luyện.

Nhưng FLOP không phải toàn bộ câu chuyện: dữ liệu phải được đọc từ bộ nhớ. Tối thiểu, $A$, $B$ được đọc một lần và $C$ được ghi một lần: $(mk + kn + mn)$ phần tử. Tỉ số

$$\text{arithmetic intensity} = \frac{\text{FLOP}}{\text{byte di chuyển}}$$

(cường độ tính toán, mục 1.1, bài 2) cho biết mỗi byte được dùng cho bao nhiêu phép tính. Với ma trận vuông $n \times n$ ở bf16 (2 byte): $2n^3 / (3n^2 \cdot 2) = n/3$ FLOP mỗi byte, tức với $n = 4096$ là khoảng 1365. Với **matvec** $(n, n) \times (n, 1)$: khoảng $2n^2 / (2n^2) = 1$ FLOP mỗi byte, bất kể $n$.

Một máy có một tốc độ tính tối đa (FLOP/s) và một băng thông bộ nhớ tối đa (byte/s). Khi intensity thấp, máy chờ dữ liệu: phép tính **bị giới hạn bởi bộ nhớ** (memory-bound). Đo trong container Lab, float32:

| Phép tính | Thời gian | Tốc độ |
|---|---|---|
| matvec $4096 \times 4096$ | 0,84 ms | 40 GFLOP/s (80 GB/s đọc ma trận) |
| $(4096, 4096) \times (4096, 64)$ | 7,7 ms | 280 GFLOP/s |
| $(4096, 4096) \times (4096, 4096)$ | 377 ms | 365 GFLOP/s |

Matvec chỉ đạt hơn một phần mười tốc độ của phép nhân ma trận vuông, vì nó không thể dùng mỗi trọng số quá một lần. Đây là điều quyết định hiệu năng suy luận LLM: **decode** sinh từng token một, nên mỗi lớp là một matvec (hay một phép nhân với rất ít hàng, bằng kích thước batch), bị giới hạn bởi tốc độ đọc trọng số; **prefill** xử lý cả prompt cùng lúc, là phép nhân ma trận lớn, bị giới hạn bởi tốc độ tính. Gom nhiều request thành một batch (bài hàng đợi ở mục 1.4) chính là cách tăng intensity của decode. Mục 14 (roofline) biến nhận xét này thành một mô hình định lượng.

**Thứ tự nhân quan trọng.** Vì phép nhân kết hợp, $(AB)x = A(Bx)$, nhưng chi phí khác hẳn: với $A, B$ là $4096 \times 4096$, vế trái là một phép nhân ma trận ($2n^3$ FLOP) rồi một matvec, vế phải là hai matvec ($4n^2$ FLOP). Đo được 388 ms so với 1,3 ms. Bài 3 gặp lại vấn đề này với `einsum`, và LoRA (bài 4) dựa vào nó.

:::question flops-per-token

:::question intensity

## Vì sao BLAS nhanh: chia tile

Cùng một phép tính $2n^3$ FLOP, đo trong container Lab:

| Cài đặt | Tốc độ |
|---|---|
| vòng lặp Python ba tầng, $n = 128$ | 0,06 GFLOP/s |
| `np.dot` cho từng phần tử, $n = 128$ | 0,22 GFLOP/s |
| OpenBLAS, float64, 4 luồng, $n = 4096$ | 181 GFLOP/s |
| OpenBLAS, float32, 1 luồng, $n = 2048$ | 94 GFLOP/s |
| OpenBLAS, float32, 4 luồng, $n = 4096$ | 365 GFLOP/s |

Khoảng cách giữa vòng lặp Python và BLAS là **6000 lần**. Một phần đến từ việc bỏ trình thông dịch, một phần từ SIMD (một lệnh xử lý 4 tới 16 số float) và đa luồng (với float32, 1 luồng đạt 94 GFLOP/s ở $n = 2048$, 4 luồng đạt 357 tới 365 GFLOP/s ở $n = 1024$ tới $4096$, tức khoảng 3,8 lần). Phần còn lại, và là phần quan trọng nhất về mặt thuật toán, đến từ việc **dùng lại dữ liệu trong cache**.

Vòng lặp ngây thơ tính $C_{ij}$ bằng cách đi dọc một hàng của $A$ và một cột của $B$. Với $n = 4096$, một cột của $B$ (lưu theo hàng) có các phần tử cách nhau 16 KB: mỗi phần tử nằm trên một cache line riêng (mục 1.1), và khi chuyển sang $C_{i,j+1}$, những cache line đó đã bị đẩy ra. Tệ hơn, các địa chỉ cách nhau đúng một lũy thừa của 2 rơi vào cùng một nhóm (set) của cache, nên chúng đẩy nhau ra kể cả khi cache còn chỗ. Hàng của $A$ còn nằm lại trong cache, nhưng gần như mỗi phần tử của $B$ phải đọc từ RAM.

**Chia tile** (blocking) sửa điều đó bằng cách nhìn ma trận như một ma trận của các khối. Với khối kích thước $t \times t$:

$$C_{IJ} = \sum_{P} A_{IP}\, B_{PJ}$$

trong đó $C_{IJ}$, $A_{IP}$, $B_{PJ}$ là các khối $t \times t$, và mỗi tích khối là một phép nhân ma trận nhỏ. Công thức y hệt phép nhân thường, chỉ thay số bằng khối. Khi ba khối vừa trong cache, mỗi phần tử được nạp vào cache **một lần** rồi dùng $t$ lần: lượng đọc từ bộ nhớ chậm giảm khoảng $t$ lần, intensity thực tế tăng tương ứng. Các thư viện BLAS chia nhiều tầng: khối cỡ L2, khối cỡ L1, và một "micro-kernel" giữ một khối nhỏ của $C$ hoàn toàn trong thanh ghi.

GPU làm đúng việc này ở quy mô lớn hơn: mỗi khối luồng nạp một tile của $A$ và $B$ vào shared memory, và mỗi luồng giữ một phần của tile $C$ trong thanh ghi (mục 15 viết kernel như vậy bằng CUDA, mục 16 bằng Triton, với tham số `BLOCK_M`, `BLOCK_N`, `BLOCK_K` chính là $t$). Tile ở mép ma trận có thể nhỏ hơn $t$ khi kích thước không chia hết; xử lý đúng mép là nguồn lỗi kinh điển của kernel tự viết, và cũng là thứ bài tập kiểm tra.

:::question tiling

## Phép nhân theo batch

Toán tử `@` trên mảng nhiều hơn 2 chiều coi hai chiều cuối là ma trận và các chiều đứng trước là **batch**, broadcast theo quy tắc của bài 3. Điểm attention của mọi đầu, mọi chuỗi trong batch là một lời gọi:

```python
q = ...  # (batch, heads, seq, head_dim) = (8, 32, 512, 128)
k = ...
scores = q @ k.swapaxes(-1, -2)  # (8, 32, 512, 512): 256 matrix products in one call
```

Đo trong container Lab: 70 ms, khoảng 245 GFLOP/s, thấp hơn một phép nhân lớn vì mỗi ma trận con chỉ $512 \times 128$ nhân $128 \times 512$, với chiều chung $k = 128$ ngắn. Trên GPU, cùng phép tính này là một kernel "batched GEMM" duy nhất.

## Giải hệ phương trình: đừng tính nghịch đảo

Ma trận vuông $A$ **khả nghịch** nếu có $A^{-1}$ với $A^{-1}A = I$, và khi đó hệ $Ax = b$ có nghiệm duy nhất $x = A^{-1}b$. Công thức đó tiện trên giấy, nhưng trong code gần như luôn sai lựa chọn:

- **Chậm hơn**: `np.linalg.solve(A, b)` phân tích $A$ một lần (phân tích LU) rồi giải, còn `np.linalg.inv(A) @ b` phải dựng cả ma trận nghịch đảo. Đo với $n = 1000$: 7,2 ms so với 21,5 ms.
- **Kém chính xác hơn**, nhất là khi $A$ gần suy biến. Ma trận Hilbert $H_{ij} = 1/(i + j - 1)$ là ví dụ kinh điển. Với $n = 10$, nghiệm đúng toàn số 1:

| | Sai số lớn nhất của $x$ | Phần dư $\lVert Hx - b \rVert_\infty$ |
|---|---|---|
| `solve` | $4{,}2 \times 10^{-4}$ | $2 \times 10^{-16}$ |
| `inv(H) @ b` | $6{,}0 \times 10^{-3}$ | $5 \times 10^{-5}$ |

Độ nhạy của bài toán được đo bằng **số điều kiện** (condition number) $\kappa(A)$; ở đây $\kappa(H) \approx 1{,}6 \times 10^{13}$. Quy tắc ngón tay cái: giải hệ mất khoảng $\log_{10}\kappa$ chữ số chính xác, nên với float64 (khoảng 16 chữ số) chỉ còn khoảng 3 chữ số, đúng như sai số $10^{-4}$ ở trên. `solve` cho phần dư nhỏ cỡ sai số làm tròn, còn đi qua `inv` thì không. Bài 4 định nghĩa $\kappa$ qua các giá trị kỳ dị, và giải thích vì sao một ma trận có $\kappa$ lớn là ma trận "gần suy biến": gần một ma trận có hạng thấp hơn nó một bậc.

Trong học máy, hệ phương trình xuất hiện ở hồi quy tuyến tính (bình phương tối thiểu, dùng `np.linalg.lstsq`), ở các phương pháp bậc hai, và trong Shampoo hay K-FAC; còn phần lớn mạng nơ-ron chỉ cần phép nhân.

:::question solve-vs-inverse

## Bài tập

Bạn sẽ viết lớp linear theo quy ước `(out, in)` của PyTorch, hàm đếm FLOP, byte và arithmetic intensity của một phép nhân ma trận, và phép nhân ma trận theo tile mà mọi phép `@` chỉ chạy giữa hai khối không quá `tile × tile`. Test so kết quả với `a @ b` trên các kích thước không chia hết cho tile, và dùng một lớp con của `np.ndarray` ghi lại shape của mọi phép nhân để kiểm tra rằng bạn thật sự chia tile.

:::exercise tiled-matmul

## Tóm tắt

- Ma trận là một phép biến đổi tuyến tính; phép nhân ma trận là hợp của hai phép biến đổi, xác định khi chiều trong bằng nhau, kết hợp nhưng không giao hoán.
- Ba cách nhìn: tích vô hướng, tổ hợp tuyến tính các cột, tổng các tích ngoài.
- PyTorch lưu `weight` shape `(out, in)` và tính `x @ W.T + b`; chuyển vị là một view, không tốn gì.
- $(m, k) \times (k, n)$ tốn $2mkn$ FLOP; LLM tốn khoảng 2 × tham số FLOP mỗi token. Arithmetic intensity quyết định phép tính bị giới hạn bởi tính toán hay bộ nhớ: matvec (decode) bị giới hạn bởi bộ nhớ.
- BLAS nhanh hơn vòng lặp tự viết hàng nghìn lần nhờ SIMD, đa luồng, và chia tile để dùng lại dữ liệu trong cache; GPU dùng cùng ý tưởng với shared memory.
- Giải hệ bằng `solve`, không bằng `inv`; số điều kiện cho biết mất bao nhiêu chữ số.
