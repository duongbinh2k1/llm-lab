# Chỉ mục tìm kiếm xấp xỉ

Bài 1 biến mỗi tài liệu thành một vector và mỗi query thành một phép tìm vector gần nhất. Mục 2.1, bài 1 giải bài toán đó bằng **quét chính xác**: tính tích vô hướng với mọi vector rồi chọn top-k. Cách này không bao giờ sai, và với vài chục nghìn đoạn văn thì không cần gì hơn.

Chi phí của nó là số byte phải đọc. Một kho 100 triệu vector FP32 1 024 chiều là $10^8 \cdot 1\,024 \cdot 4 \approx 4{,}1 \cdot 10^{11}$ byte, tức 381 GiB, và **mỗi query đọc hết** chừng đó. Nếu bộ nhớ đọc được 100 GB/s ($10^{11}$ byte mỗi giây) thì một query mất hơn 4 giây, dù phép nhân có nhanh tới đâu. Gộp nhiều query vào một batch chỉ chia đều lượt đọc, không làm một query đơn lẻ nhanh hơn.

Có hai lối ra: đọc **ít byte hơn mỗi vector** (nén: chiếu ngẫu nhiên, LSH, PQ), hay đọc **ít vector hơn** (IVF, HNSW). Cả hai bỏ sự bảo đảm chính xác, nên gọi chung là tìm kiếm láng giềng xấp xỉ (approximate nearest neighbor, **ANN**), và chất lượng được đo bằng recall@k so với quét chính xác, như ở mục 4.4, bài 1.

Ký hiệu của riêng bài này: $n$ là số vector, $d$ là số chiều, và $M$ là số láng giềng trong đồ thị HNSW, theo bài báo gốc (ở bài 1, $M$ là số tài liệu). Khoảng cách là $\lVert x - y \rVert^2$; với vector đơn vị nó xếp hạng giống cosine, và cũng quy về tích vô hướng qua phép khai triển của mục 3.1, bài 2. Trừ khi nói khác, số đo lấy trên ma trận embedding token của mục 4.4, bài 1 (384 chiều, chuẩn hóa về độ dài 1): 100 000 hàng ngẫu nhiên làm kho, 1 000 hàng khác làm query, và chi phí đếm bằng **số khoảng cách mỗi query**, một con số không phụ thuộc máy.

## Nén mà không nhìn dữ liệu: chiếu ngẫu nhiên

PCA (mục 4.4, bài 2) giảm chiều bằng cách học các hướng có phương sai lớn. **Chiếu ngẫu nhiên** không học gì: rút $R \in \mathbb{R}^{d \times k}$ với các phần tử $\mathcal{N}(0, 1)$ độc lập, rồi thay $x$ bằng $f(x) = xR/\sqrt k$. Vì sao một ma trận ngẫu nhiên lại giữ được khoảng cách?

Lấy một vector $v$ bất kỳ, chẳng hạn hiệu của hai điểm. Mỗi tọa độ của $vR$ là một tổng các biến chuẩn độc lập có trọng số $v_i$, nên là $\mathcal{N}(0, \lVert v \rVert^2)$, và $k$ tọa độ độc lập với nhau. Do đó

$$\frac{\lVert f(v) \rVert^2}{\lVert v \rVert^2} = \frac{1}{k}\sum_{j=1}^{k} Z_j^2, \qquad Z_j \sim \mathcal{N}(0, 1).$$

Tổng $\sum_j Z_j^2$ có phân phối **chi bình phương** $\chi^2_k$: kỳ vọng $k$, phương sai $2k$. Tỉ số trên có trung bình 1 và độ lệch chuẩn $\sqrt{2/k}$, **không phụ thuộc $d$ hay $v$**. Điều còn lại là chặn xác suất nó rời xa 1.

**Markov.** Với $X \ge 0$ và $a > 0$: $P(X \ge a) \le \mathbb{E}[X]/a$, vì $X \ge a \cdot \mathbf{1}[X \ge a]$ rồi lấy kỳ vọng hai vế.

**Chernoff.** Áp Markov cho $e^{tX}$ với $t > 0$: $P(X \ge a) = P(e^{tX} \ge e^{ta}) \le e^{-ta}\,\mathbb{E}[e^{tX}]$, rồi chọn $t$ tốt nhất. Hàm mũ biến tổng các biến độc lập thành tích các kỳ vọng, nên cận giảm theo hàm mũ của $k$, trong khi phương sai một mình (qua bất đẳng thức Chebyshev, tức Markov áp cho bình phương độ chênh so với kỳ vọng: xác suất không quá $2/(k\epsilon^2)$) chỉ cho $1/k$.

Với chi bình phương, tích phân Gauss cho $\mathbb{E}[e^{tZ^2}] = (1 - 2t)^{-1/2}$ khi $t < 1/2$. Vậy

$$P\big(\chi^2_k \ge (1 + \epsilon)k\big) \le e^{-t(1+\epsilon)k}(1 - 2t)^{-k/2}.$$

Đạo hàm theo $t$ bằng 0 tại $t = \epsilon / (2(1 + \epsilon))$, khi đó $1 - 2t = 1/(1 + \epsilon)$ và vế phải thành $\big[(1 + \epsilon)e^{-\epsilon}\big]^{k/2}$. Dùng $\ln(1 + \epsilon) \le \epsilon - \epsilon^2/2 + \epsilon^3/3$, nó không vượt quá $\exp\!\big(-\tfrac{k}{2}(\tfrac{\epsilon^2}{2} - \tfrac{\epsilon^3}{3})\big)$. Phía dưới làm tương tự với $t < 0$ và $\ln(1 - \epsilon) \le -\epsilon - \epsilon^2/2$, được $e^{-k\epsilon^2/4}$, còn nhỏ hơn. Cộng hai phía:

$$P\Big(\Big|\tfrac{\lVert f(v) \rVert^2}{\lVert v \rVert^2} - 1\Big| > \epsilon\Big) \le 2\exp\!\Big(-\frac{k}{2}\Big(\frac{\epsilon^2}{2} - \frac{\epsilon^3}{3}\Big)\Big).$$

Với $\epsilon = 0{,}2$, so cận này với xác suất tính đúng từ phân phối chi bình phương:

| $k$ | Xác suất đúng | Cận |
|---|---|---|
| 128 | 0,108 | 0,660 |
| 512 | 0,00154 | 0,0237 |
| 1 024 | $1{,}0 \times 10^{-5}$ | $2{,}8 \times 10^{-4}$ |
| 2 048 | $8{,}4 \times 10^{-10}$ | $3{,}9 \times 10^{-8}$ |

Cận lớn hơn xác suất thật từ 6 lần ($k = 128$) tới 47 lần ($k = 2\,048$), nhưng cả hai cùng giảm theo hàm mũ của $k$. Riêng cận thì gấp đôi $k$ là bình phương nó rồi chia cho 2, vì có thừa số 2 đứng trước.

### Bổ đề Johnson–Lindenstrauss

Kho có $n$ điểm thì có $n(n-1)/2$ cặp. Xác suất **có ít nhất một** cặp sai quá $\epsilon$ không vượt quá tổng các xác suất (cận hợp, union bound): $n(n-1)\exp(-\tfrac{k}{2}(\tfrac{\epsilon^2}{2} - \tfrac{\epsilon^3}{3}))$. Muốn nó không vượt $\delta$:

$$k \ge \frac{2\ln\big(n(n-1)/\delta\big)}{\epsilon^2/2 - \epsilon^3/3}.$$

Đó là **bổ đề Johnson–Lindenstrauss** với hằng số tường minh; chứng minh sơ cấp này theo tinh thần của Dasgupta và Gupta (2003), những người phát biểu nó với $k \ge 4\ln n / (\epsilon^2/2 - \epsilon^3/3)$. Hai điều đáng chú ý: $d$ không xuất hiện, và $n$ chỉ xuất hiện trong $\ln$. Với $\delta = 0{,}01$:

| $n$ | $\epsilon = 0{,}5$ | $\epsilon = 0{,}2$ | $\epsilon = 0{,}1$ |
|---|---|---|---|
| 1 000 | 443 | 2 126 | 7 895 |
| 1 000 000 | 774 | 3 720 | 13 816 |
| 1 000 000 000 | 1 106 | 5 314 | 19 737 |

Từ một nghìn lên một tỉ điểm, số chiều chỉ tăng 2,5 lần. Nhưng con số tuyệt đối thì lớn: ở $\epsilon = 0{,}1$ nó vượt số chiều của mọi embedding thường dùng. Hệ số $1/\epsilon^2$ là thật, không phải do chứng minh lỏng: Larsen và Nelson (2017) chứng minh có những bộ $n$ điểm mà mọi phép nhúng, kể cả phi tuyến, đều cần cỡ $\epsilon^{-2}\log n$ chiều.

:::question jl-dimension

### Bổ đề không nói gì về thứ hạng

Đo trên 500 vector của kho (124 750 cặp), mười ma trận $R$ cho mỗi $k$: sai số tương đối của bình phương khoảng cách.

| $k$ | Căn trung bình bình phương (RMS) | $\sqrt{2/k}$ | Sai số của cặp tệ nhất: trung bình (thấp nhất–cao nhất) qua 10 lần rút |
|---|---|---|---|
| 64 | 0,175 | 0,177 | 0,94 (0,80–1,03) |
| 256 | 0,089 | 0,088 | 0,46 (0,38–0,55) |
| 1 024 | 0,044 | 0,044 | 0,21 (0,20–0,23) |
| 2 048 | 0,031 | 0,031 | 0,14 (0,13–0,16) |

Sai số điển hình theo đúng $\sqrt{2/k}$. Với $n = 500$, $\epsilon = 0{,}2$, $\delta = 0{,}01$, cận đòi 1 966 chiều. Rút 1 000 ma trận ở mỗi $k$ rồi đếm số lần **mọi** cặp nằm trong $\epsilon$: 60 % ở $k = 1\,100$, 98,7 % ở 1 500, 99,2 % ở 1 600. Vậy khoảng 1 600 chiều đã cho mức 99 % mà cận hứa: bổ đề cho điều kiện **đủ**, không phải điều kiện cần.

Điều quan trọng hơn là cái nó không hứa. Trên kho này, láng giềng thứ 100 chỉ xa hơn láng giềng thứ 10 trung bình 16 % (bình phương khoảng cách). Một sai số 9 % ở mỗi khoảng cách, đúng như $k = 256$, đủ để xáo thứ hạng trong nhóm đó. Recall@10 của quét chính xác trong không gian đã chiếu (chiếu ngẫu nhiên: trung bình 3 lần rút, các lần chênh nhau không quá 0,01):

| $k$ | Byte (FP32) | Chiếu ngẫu nhiên | + xếp lại top-100 | PCA | + xếp lại top-100 |
|---|---|---|---|---|---|
| 128 | 512 | 0,295 | 0,554 | 0,515 | 0,850 |
| 256 | 1 024 | 0,450 | 0,763 | 0,733 | 0,991 |

PCA thắng ở mọi dòng vì nó nhìn dữ liệu, dù phổ của ma trận này khá phẳng (mục 4.4, bài 2). Phổ dốc hơn thì lợi thế lớn hơn: trên 2 648 embedding đoạn văn của bài 1, 128 chiều đầu giữ 94 % phương sai, và recall@10 không xếp lại là 0,905 với PCA, 0,492 với chiếu ngẫu nhiên.

Vậy chiếu ngẫu nhiên có ích khi nào? Khi chưa có dữ liệu, dữ liệu đổi liên tục, hay $d$ quá lớn để tính hiệp phương sai. Nó cũng là nền lý thuyết cho các phương pháp khác: nó giải thích vì sao một mã có độ dài không phụ thuộc $d$ vẫn giữ được khoảng cách. LSH dưới đây là chiếu ngẫu nhiên chỉ giữ dấu.

:::question jl-meaning

## LSH siêu phẳng cho cosine

Mục 9.1, bài 1 định nghĩa LSH: một họ hàm băm mà hai vật càng giống nhau càng dễ trùng giá trị. Ở đó vật là tập hợp và độ giống là Jaccard. Với vector và cosine, Charikar (2002) dùng **siêu phẳng ngẫu nhiên**: rút $r \sim \mathcal{N}(0, I_d)$ và lấy một bit $h_r(x) = \mathbf{1}[r \cdot x \ge 0]$.

**Xác suất trùng bit.** Chỉ hình chiếu của $r$ lên mặt phẳng chứa $x$ và $y$ quyết định hai dấu. Phân phối chuẩn đối xứng theo mọi hướng, nên hình chiếu đó có hướng đều trên đường tròn. Hai dấu khác nhau khi đường thẳng vuông góc với $r$ cắt giữa $x$ và $y$, tức khi hướng của $r$ rơi vào hai cung đối nhau, mỗi cung rộng $\theta$. Tổng là $2\theta$ trên $2\pi$:

$$P[h_r(x) = h_r(y)] = 1 - \frac{\theta}{\pi}.$$

Rút 100 000 siêu phẳng trong 384 chiều: với góc 10°, 30°, 60°, 90°, 120°, tỉ lệ trùng đo được là 0,945; 0,833; 0,667; 0,503; 0,335, còn công thức cho 0,944; 0,833; 0,667; 0,500; 0,333.

Dùng $b$ siêu phẳng thì mỗi vector thành **chữ ký** $b$ bit. Khoảng cách Hamming $H$ giữa hai chữ ký ước lượng góc: $\hat\theta = \pi H/b$, $\widehat{\cos} = \cos(\pi H / b)$. Mỗi bit là một phép thử Bernoulli độc lập, nên sai số chuẩn của $\hat\theta$ là $\sqrt{\theta(\pi - \theta)/b}$: với $b = 256$ và $\theta = 60°$ là 5,3°. So hai chữ ký chỉ là XOR và đếm bit.

:::question expected-hamming

Quét chữ ký, giữ $n_\text{cand}$ ứng viên có Hamming nhỏ nhất, rồi xếp lại bằng vector gốc (trung bình 3 lần rút siêu phẳng, các lần chênh nhau không quá 0,02):

| Bit | Byte mỗi vector | recall@10, $n_\text{cand} = 10$ | $n_\text{cand} = 100$ | $n_\text{cand} = 1\,000$ |
|---|---|---|---|---|
| 256 | 32 | 0,242 | 0,489 | 0,750 |
| 512 | 64 | 0,395 | 0,708 | 0,909 |
| 1 024 | 128 | 0,538 | 0,871 | 0,980 |

Trên cùng ma trận embedding (mẫu khác), PQ của mục 4.4, bài 1 đạt recall@10 là 0,531 chỉ với 32 byte, và 0,869 sau khi xếp lại top-100: bằng LSH 128 byte. Cùng số byte, mã **học từ dữ liệu** giữ được nhiều hơn mã ngẫu nhiên, như PCA so với chiếu ngẫu nhiên. Đổi lại, LSH không cần huấn luyện, có xác suất tính được, và không cũ đi khi phân phối dữ liệu thay đổi.

Chữ ký cũng dùng được như bảng băm: chia bit thành các dải và chỉ xét vector trùng nguyên một dải, theo đường cong chữ S của mục 9.1, bài 1, với $s = 1 - \theta/\pi$.

## IVF và PQ, nhắc lại

Mục 4.4, bài 1 đã dựng và đo hai kỹ thuật này; bảng cuối bài so chúng với HNSW.

- **IVF** chia kho thành $n_\text{list}$ danh sách bằng k-means và chỉ quét $n_\text{probe}$ danh sách có tâm gần query nhất. Nó sai khi láng giềng nằm ở danh sách không được quét.
- **PQ** thay mỗi vector bằng $m$ chỉ số một byte và quét mọi mã. Nó sai vì khoảng cách chỉ là xấp xỉ, nên cần xếp lại bằng vector gốc.
- **IVF-PQ** ghép cả hai: PQ trên phần dư, trong các danh sách được quét.

IVF cắt không gian bằng các biên cứng. Một query nằm sát biên có láng giềng ở vài ô bên cạnh, nên để có recall cao phải quét nhiều ô, dù phần lớn vector trong đó ở xa. HNSW bỏ hẳn các ô: nó đi thẳng tới vùng quanh query theo các cạnh nối những vector gần nhau.

## Đồ thị láng giềng và tìm kiếm tham lam

Nối mỗi vector với một số láng giềng gần. Bắt đầu ở một nút bất kỳ, nhìn các láng giềng của nó, chuyển sang nút gần query nhất, lặp lại. Mỗi bước chỉ tính vài chục khoảng cách. Hai việc có thể hỏng:

- **Cực tiểu địa phương**: không láng giềng nào gần query hơn nút hiện tại, nhưng nút gần nhất thật ở chỗ khác.
- **Đường dài**: nếu chỉ có cạnh ngắn, đi từ đầu này sang đầu kia của kho cần rất nhiều bước.

**HNSW** (Hierarchical Navigable Small World, Malkov và Yashunin, 2018) xử lý cả hai: một **beam** (tập ứng viên) thay cho một nút duy nhất, và nhiều lớp đồ thị thưa dần. Các chi tiết dưới đây theo bài báo; chỗ nào hai cài đặt phổ biến, hnswlib 0.8.0 và FAISS 1.15.1, làm khác thì có ghi.

### Tìm trong một lớp

`search_layer` là best-first search với hai heap (heap ở mục 1.1, bài 4; vòng lặp lấy nút gần nhất ra trước giống Dijkstra ở mục 1.2, bài 3). Tìm kiếm bắt đầu từ một hay vài **điểm vào** (entry point). `frontier` chứa các nút đã tính khoảng cách nhưng chưa **mở** (chưa xét các láng giềng của nó), gần nhất ra trước. `results` giữ tối đa $ef$ nút tốt nhất, tệ nhất ở đỉnh.

```text
đánh dấu các điểm vào là đã thăm; đưa vào frontier và results
lặp khi frontier còn nút:
    u = nút gần query nhất trong frontier
    nếu đã đủ ef kết quả và u xa hơn kết quả tệ nhất: dừng
    với mỗi láng giềng e của u chưa thăm: đánh dấu, tính khoảng cách
        nếu chưa đủ ef kết quả, hoặc e gần hơn kết quả tệ nhất:
            đưa e vào frontier và results; thừa thì bỏ kết quả tệ nhất
```

Với $ef = 1$ đó là đi tham lam. Với $ef$ lớn hơn, thuật toán được phép mở những nút **xa hơn** nút tốt nhất hiện có, miễn là còn gần hơn kết quả thứ $ef$, nên nó leo ra khỏi được cực tiểu địa phương nông. Ví dụ trên một trục số: query ở 0, các nút ở 5, 3, 4, 1 nối thành chuỗi 5–3–4–1. Với $ef = 1$, đi từ 5 tới 3 rồi dừng, vì 4 xa hơn 3. Với $ef = 2$, nút 4 vẫn được giữ và mở, dẫn tới 1. Bài tập có đúng ví dụ này.

### Nhiều lớp

Mỗi nút được rút một **mức** $l = \lfloor -\ln(U) \cdot m_L \rfloor$ với $U$ đều trên $(0, 1]$ và $m_L = 1/\ln M$, rồi có mặt ở mọi lớp từ 0 tới $l$. Xác suất để mức ít nhất là $l$:

$$P(-\ln U \ge l \ln M) = P(U \le M^{-l}) = M^{-l}.$$

Mỗi lớp thưa hơn lớp dưới $M$ lần, giống skip list (danh sách liên kết nhiều tầng, tầng trên bỏ qua nhiều phần tử hơn). Với 20 000 vector và $M = 16$, một lần dựng cho 20 000, 1 235, 91, 5 và 1 nút từ lớp 0 lên (kỳ vọng ba lớp giữa: 1 250, 78 và 5). Tìm kiếm vào từ nút trên cùng, đi tham lam với $ef = 1$ tới cực tiểu địa phương của từng lớp, rồi dùng nó làm điểm vào của lớp dưới. Chỉ ở lớp 0 mới dùng $ef$ thật, gọi là $ef_\text{search}$ (ít nhất bằng $k$).

:::question hnsw-search-order

### Thêm một vector

Chỉ mục được dựng bằng cách thêm từng vector một. Theo bài báo, $q$ trong phần này và phần sau là **vector đang được thêm**, không phải query:

1. Rút mức $l$. Đi tham lam từ lớp trên cùng xuống lớp $l + 1$.
2. Từ lớp $l$ (hay lớp cao nhất đang có) xuống 0: chạy `search_layer` với beam $ef_\text{construction}$, chọn $M$ láng giềng trong kết quả, nối hai chiều. Toàn bộ kết quả là điểm vào của lớp dưới.
3. Láng giềng nào vượt số cạnh tối đa, $M$ ở các lớp trên và $M_0 = 2M$ ở lớp 0, thì chọn lại danh sách của nó.
4. Nếu $l$ cao hơn mọi lớp cũ, $q$ thành điểm vào của chỉ mục.

Bước 3 làm cạnh thành **một chiều**: nếu $e$ bỏ $q$ thì $q$ vẫn trỏ tới $e$. Dựng tốn hơn truy vấn nhiều: 3 436 khoảng cách cho mỗi lần thêm ($n = 20\,000$, $M = 16$, $ef_\text{construction} = 100$), trong khi một query với $ef_\text{search} = 80$ tốn 1 687.

### Chọn láng giềng nào

Chọn $M$ ứng viên **gần nhất** là cách hiển nhiên, và là cách sai với dữ liệu có cụm. Hàm chọn của bài báo (thuật toán 4) duyệt ứng viên từ gần tới xa, và bỏ ứng viên $e$ khi đã có một láng giềng được giữ $r$ gần $e$ hơn $q$: từ $q$ có thể tới $e$ qua $r$, nên cạnh $q$–$e$ thừa.

Tính tay: $q = (0, 0)$, ứng viên $e_1 = (1, 0)$, $e_2 = (1{,}2;\ 0)$, $e_3 = (0, 2)$, $M = 2$. Giữ $e_1$ (bình phương khoảng cách 1). $e_2$ cách $e_1$ 0,04 và cách $q$ 1,44: bỏ. $e_3$ cách $e_1$ 5 và cách $q$ 4: giữ. Chọn theo khoảng cách sẽ được $e_1$ và $e_2$, hai cạnh cùng hướng, và không có đường sang phía $e_3$.

:::question heuristic-trace

Đo trên 10 000 điểm trong $[-1, 1]^8$, $M = 8$, $ef_\text{construction} = 64$, $ef_\text{search} = 80$, năm seed (dữ liệu và chỉ mục), 200 query mỗi seed; "tới được" là tỉ lệ nút đi tới được từ điểm vào bằng các cạnh lớp 0. Các điểm trong một cụm có độ lệch chuẩn 0,02 mỗi chiều:

| Dữ liệu | Hàm chọn | Cạnh mỗi nút, lớp 0 | Tới được | recall@10 |
|---|---|---|---|---|
| 200 cụm, mỗi cụm 50 điểm | gần nhất | 12,7 | 0,90 (0,87–0,94) | 0,727 (0,664–0,796) |
| 200 cụm, mỗi cụm 50 điểm | đa dạng (thuật toán 4) | 7,3 | 1,00 | 1,000 |
| 50 cụm, mỗi cụm 200 điểm | gần nhất | 12,4 | 0,43 (0,06–0,65) | 0,716 (0,698–0,740) |
| 50 cụm, mỗi cụm 200 điểm | đa dạng (thuật toán 4) | 8,7 | 1,00 | 0,999 (0,994–1,000) |
| phân phối đều | gần nhất | 12,8 | 1,00 | 1,000 |
| phân phối đều | đa dạng (thuật toán 4) | 10,8 | 1,00 | 1,000 |

Với cụm, "gần nhất" tiêu hết cạnh vào trong cụm: đồ thị tách thành các đảo, và tìm kiếm vào nhầm đảo thì không ra được. Hàm chọn đa dạng giữ một láng giềng cùng cụm, bỏ những điểm bị nó che, nên còn chỗ cho cạnh sang cụm khác, và dùng **ít** cạnh hơn. Khi không có cụm, hai cách như nhau.

Bài báo báo cáo cùng hiện tượng. Trên dữ liệu thật tác động nhỏ hơn nhiều và mất dần khi $M$ tăng. Với 2 648 embedding đoạn văn của bài 1 ($ef_\text{search} = 40$, năm thứ tự thêm), đa dạng so với gần nhất cho recall@10 là 0,790 và 0,681 ở $M = 4$; 0,926 và 0,874 ở $M = 8$; 0,956 và 0,954 ở $M = 16$.

Lớp 0 cần nhiều cạnh hơn vì mọi lượt tìm kết thúc ở đó: đặt $M_0 = M$ thay vì $2M$ trên dữ liệu đều hạ recall@10 ở $ef_\text{search} = 20$ từ 0,984 xuống 0,960, đổi lại số khoảng cách giảm từ 199 xuống 158 mỗi query.

**Hai cài đặt khác bài báo ở đâu.** Cả hai bỏ $e$ khi $\lVert e - r \rVert < \lVert e - q \rVert$, tức giữ khi bằng nhau; bài tập theo quy tắc đó, còn lại theo bài báo. Cả hai giữ nguyên mọi ứng viên khi có ít hơn số cần chọn. Khi thêm một nút, hnswlib chỉ chuyển láng giềng gần nhất vừa chọn xuống làm điểm vào của lớp dưới; FAISS dùng lại điểm tìm được lúc đi xuống tham lam cho mọi lớp. FAISS cho nút mới tới $2M$ cạnh ở lớp 0, thay vì $M$.

## Đo: recall và số khoảng cách

`HNSW` dưới đây là `IndexHNSWFlat` của FAISS, IVF là `IndexIVFFlat` với $n_\text{list} = 1\,024$, trên 100 000 vector. Số khoảng cách của IVF gồm cả 1 024 tâm; $ef_c$ là $ef_\text{construction}$. Mẫu 100 000 hàng và các tâm k-means khác lần đo của mục 4.4, bài 1, nên số của IVF chênh nhẹ so với bảng ở đó (0,793 so với 0,776 ở $n_\text{probe} = 16$).

| Chỉ mục | Núm chỉnh | recall@10 | Khoảng cách mỗi query |
|---|---|---|---|
| Quét chính xác | | 1 | 100 000 |
| IVF | $n_\text{probe} = 16$ | 0,793 | 3 396 |
| IVF | $n_\text{probe} = 64$ | 0,893 | 10 149 |
| IVF | $n_\text{probe} = 256$ | 0,971 | 33 665 |
| HNSW $M = 16$, $ef_c = 100$ | $ef_\text{search} = 20$ | 0,801 | 630 |
| HNSW $M = 16$, $ef_c = 100$ | $ef_\text{search} = 80$ | 0,917 | 1 755 |
| HNSW $M = 16$, $ef_c = 100$ | $ef_\text{search} = 320$ | 0,972 | 5 813 |
| HNSW $M = 8$, $ef_c = 100$ | $ef_\text{search} = 320$ | 0,927 | 3 096 |
| HNSW $M = 16$, $ef_c = 40$ | $ef_\text{search} = 320$ | 0,947 | 4 361 |
| HNSW $M = 16$, $ef_c = 200$ | $ef_\text{search} = 320$ | 0,977 | 6 364 |

Ở recall 0,97, HNSW tính ít khoảng cách hơn IVF gần sáu lần. Số khoảng cách không phải là thời gian: IVF đọc các vector liền nhau trong bộ nhớ, HNSW nhảy tới một địa chỉ ngẫu nhiên ở mỗi nút (cache line và prefetcher: mục 1.1, bài 2), nên tỉ lệ thời gian nhỏ hơn. Hãy đo độ trễ trên máy sẽ chạy.

Mặc định của FAISS là $ef_\text{construction} = 40$ và $ef_\text{search} = 16$: trên dữ liệu này, với $M = 16$, recall@10 chỉ nằm giữa 0,643 ($ef_\text{search} = 10$) và 0,754 ($ef_\text{search} = 20$). Dùng mặc định mà không đo recall là một lỗi phổ biến.

**Theo cỡ kho.** Với $M = 16$, $ef_\text{construction} = 100$, chỉnh $ef_\text{search}$ cho recall@10 vừa đạt 0,90 trên 500 query:

| $n$ | 2 000 | 6 000 | 20 000 | 60 000 | 200 000 |
|---|---|---|---|---|---|
| Khoảng cách mỗi query | 721 | 1 116 | 1 518 | 1 537 | 1 307 |
| Phần của kho | 36 % | 19 % | 7,6 % | 2,6 % | 0,65 % |

Kho lớn gấp 100 lần, số khoảng cách tăng chưa tới 2,2 lần (một lần dựng cho mỗi $n$, chưa đủ để kết luận về dạng của đường này). Ngược lại, ở kho 2 000 vector chỉ mục vẫn phải xem hơn một phần ba: kho nhỏ thì quét.

**Theo số chiều.** Cùng cấu hình với $ef_\text{search} = 40$, 20 000 điểm $\mathcal{N}(0, I_d)$ (ba seed): recall@10 là 1,000 ở $d = 4$, 0,859 ở $d = 32$, 0,593 ở $d = 128$. Embedding token 384 chiều với cùng cỡ kho đạt khoảng 0,85. Độ khó nằm ở phân phối chứ không chỉ ở $d$, nên đừng đánh giá một chỉ mục bằng vector ngẫu nhiên.

### Chọn $M$, $ef_\text{construction}$, $ef_\text{search}$

- **$ef_\text{search}$** đổi được từng query và không tốn bộ nhớ: chỉnh đầu tiên, tới khi đạt recall cần có trên một tập query thật với kết quả quét chính xác làm chuẩn.
- **$ef_\text{construction}$** chỉ tốn thời gian dựng. Tăng tới khi recall ở cùng $ef_\text{search}$ không tăng thêm: ở bảng trên, 40 lên 100 đáng, 100 lên 200 thêm ít.
- **$M$** tốn bộ nhớ và số khoảng cách mỗi bước. Bài báo khuyên từ 5 tới 48, lớn hơn khi số chiều cao hay cần recall cao.

**Bộ nhớ.** hnswlib lưu ở lớp 0 mỗi vector $4d$ byte tọa độ, $2M$ id và độ dài danh sách (mỗi số 4 byte), và một nhãn 8 byte. Mỗi lớp trên thêm $4(M + 1)$ byte, và một nút có mặt trung bình ở $\sum_{l \ge 1} M^{-l} = 1/(M - 1)$ lớp trên:

$$4d + 4(2M + 1) + 8 + \frac{4(M + 1)}{M - 1}.$$

Với $d = 384$, $M = 16$: $1\,536 + 132 + 8 + 4{,}5 = 1\,680{,}5$ byte, đồ thị và nhãn chỉ thêm 9 %, chưa kể con trỏ, mức, khóa và bảng tra nhãn mà hnswlib giữ cho mỗi phần tử. Vector chiếm gần hết, nên khi thiếu RAM phải nén vector (PQ hay giảm số bit mỗi tọa độ), rồi xếp hạng lại bằng bản gốc. Ngược lại với mã 32 byte, riêng 132 byte cạnh đã gấp bốn lần mã.

:::question hnsw-memory

## Xóa và lọc

**Xóa.** Bỏ hẳn một nút khỏi đồ thị thì mất luôn các đường đi qua nó. `markDelete` của hnswlib chỉ gắn cờ: nút vẫn được đi qua, nhưng không vào kết quả. Bộ nhớ và số khoảng cách vì vậy không giảm, và một kho cập nhật nhiều tích dần các nút chết. hnswlib 0.8.0 có thể ghi đè nút đã xóa bằng vector mới (`allow_replace_deleted`); cách chữa chung là dựng lại chỉ mục định kỳ.

**Lọc** ("chỉ tài liệu của người dùng này", "chỉ năm nay") có cùng cơ chế với xóa. Hai cách làm trên 20 000 vector, $M = 16$, $ef = 80$, 500 query, một bộ lọc ngẫu nhiên cho mỗi tỉ lệ, so với top-10 đúng **trong tập được phép**:

| Tỉ lệ được phép | Lọc trong lúc tìm: recall | khoảng cách mỗi query | Lọc sau (lấy 80, bỏ bớt): recall | số kết quả còn lại | Quét tập được phép: khoảng cách mỗi query |
|---|---|---|---|---|---|
| 50 % | 0,936 | 2 968 | 0,876 | 10,0 | 10 077 |
| 10 % | 0,984 | 9 756 | 0,647 | 7,4 | 1 991 |
| 2 % | 1,000 | 18 756 | 0,159 | 1,6 | 378 |

**Lọc sau** trả về thiếu kết quả mà không báo lỗi. **Lọc trong lúc tìm** giữ được recall, nhưng phải đi cho tới khi gom đủ $ef$ nút được phép, nên bộ lọc càng chặt nó càng đắt: ở 10 % nó đã tính nhiều khoảng cách gấp năm lần việc quét thẳng tập được phép. Quy tắc thực dụng: ước lượng kích thước tập được phép trước, nhỏ thì quét chính xác, lớn thì dùng đồ thị.

Bộ lọc ở đây ngẫu nhiên. Bộ lọc thật thường liên quan tới nội dung, và khi vùng được phép nằm xa query thì lọc sau có thể không trả về gì. Hãy đo với bộ lọc thật.

## Chọn chỉ mục

| | Bộ nhớ mỗi vector | Khoảng cách mỗi query ở recall 0,97 | Huấn luyện | Thêm vector | Hợp khi |
|---|---|---|---|---|---|
| Quét chính xác | $4d$ | $n$ | không | ghi vào cuối | kho nhỏ (tới vài triệu vector nếu có GPU, mục 2.1, bài 1), hay làm chuẩn đo recall |
| IVF | $4d$ + id | 33 665 của 100 000 | k-means | gán vào một danh sách, rẻ | quét theo lô, thêm nhiều |
| IVF-PQ | $m$ byte + id | không đo ở đây; chỉ đạt recall cao khi xếp lại | k-means và codebook | mã hóa, rẻ | kho không vừa RAM |
| HNSW | $4d + 8M + \dots$ | khoảng 5 800 của 100 000 | không | một lần tìm và nối, đắt | vừa RAM, cần ít việc nhất mỗi query |

Bắt đầu bằng quét chính xác; nó còn là chuẩn để đo mọi thứ khác. Khi nó quá chậm và kho vừa RAM thì dùng HNSW. Khi RAM là giới hạn thì IVF-PQ có xếp hạng lại. Và luôn tách hai loại lỗi: recall của chỉ mục (so với quét chính xác) và chất lượng của embedding (so với tài liệu liên quan thật, bài 1). Chỉ mục có recall 0,99 trên một embedding tồi vẫn trả về tài liệu sai.

:::question index-choice

## Bài tập

Phần cần viết trong `hnsw.py`:

- `recall_at_k`, `jl_dimension`, `random_projection`: đo recall, tính cận và chiếu.
- `hyperplane_signatures`, `hamming_distances`, `estimate_cosine`, `lsh_search`: LSH siêu phẳng có xếp hạng lại.
- `sample_level`, `select_diverse`, `search_layer`: ba mảnh của HNSW.
- `HNSWIndex`: `add`, `search` và hai hàm phụ `_descend`, `_connect`.
- `bytes_per_vector`: bộ nhớ theo công thức ở trên.

Test kiểm tra hai phần. Phần nén: cận Johnson–Lindenstrauss là số nguyên nhỏ nhất và giữ được mọi cặp trên dữ liệu thử, chữ ký so với từng bit tính riêng, ước lượng cosine, và việc xếp hạng lại chỉ trong các ứng viên.

Phần HNSW: đồ thị sau 150 và 200 lần thêm trùng từng cạnh với một bản viết độc lập từ bài báo, số khoảng cách bằng đúng số nút đã thăm, số cạnh tối đa $M$ và $2M$, việc cắt bớt cạnh bằng chính hàm chọn của chỉ mục, hàm chọn đa dạng thắng hàm chọn gần nhất trên dữ liệu có cụm, tìm kiếm có lọc không dừng trước khi đủ $ef$ kết quả, vector bị từ chối không làm đổi chỉ mục, chỉ mục rỗng, các trường hợp `ValueError`, và bộ nhớ tính tay.

:::exercise hnsw-index

## Tóm tắt

- Quét chính xác là điểm bắt đầu và là chuẩn đo recall. ANN đọc ít byte hơn mỗi vector hoặc đọc ít vector hơn, và có thể sai.
- Johnson–Lindenstrauss giữ khoảng cách trong một sai số, với số chiều chỉ tăng theo $\ln n$, nhưng không hứa giữ thứ hạng. Trên kho của bài, mã học từ dữ liệu hơn mã ngẫu nhiên cùng cỡ.
- HNSW cần ít khoảng cách hơn IVF ở cùng recall, đổi lại giữ cả vector lẫn đồ thị trong RAM. Chỉnh $ef_\text{search}$ trước, và đừng dùng mặc định mà không đo.
- Lọc sau có thể trả về thiếu kết quả mà không báo lỗi; tập được phép nhỏ thì quét thẳng.
- Tách recall của chỉ mục khỏi chất lượng của embedding (bài 1).
