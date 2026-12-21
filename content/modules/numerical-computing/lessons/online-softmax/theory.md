# Online softmax

Softmax ổn định ở bài trước đọc dữ liệu ba lần: một lần tìm max, một lần tính tổng các $e^{x_i - m}$, một lần chia. Với một vector nằm sẵn trong bộ nhớ thì không sao. Nhưng trong attention, các logit là điểm $q \cdot k_j$, được tính dần theo từng khối key. Với ngữ cảnh dài, toàn bộ chúng không vừa trong bộ nhớ nhanh của GPU, và ghi chúng ra bộ nhớ chính rồi đọc lại tốn nhiều thời gian hơn chính phép tính.

Bài này chỉ cách tính softmax khi dữ liệu đến dần, trong **một lượt**, rồi dùng đúng ý tưởng đó để hiểu ba thứ:

- **FlashAttention**: attention không bao giờ ghi ma trận $N \times N$ ra bộ nhớ chính.
- **Bản lưu cho backward**: FlashAttention lưu gì để lượt backward tính lại được.
- **Flash-Decoding**: decode với ngữ cảnh dài chia việc cho nhiều khối song song rồi gộp kết quả.

## Vấn đề: chưa biết max

Muốn tính $e^{x_i - m}$ thì phải biết $m = \max_j x_j$ trước. Đọc tới phần tử thứ $i$ mới chỉ biết max của các phần tử đã qua. Ý tưởng: cứ dùng max tạm thời, và khi gặp max mới thì **sửa lại** tổng cũ.

Giữ hai đại lượng sau khi đã đọc $x_1, \ldots, x_i$:

$$m_i = \max_{j \le i} x_j, \qquad d_i = \sum_{j \le i} e^{x_j - m_i}$$

Khi gặp $x_{i+1}$:

$$m_{i+1} = \max(m_i, x_{i+1}), \qquad d_{i+1} = d_i \, e^{m_i - m_{i+1}} + e^{x_{i+1} - m_{i+1}}$$

Khởi đầu với $m_0 = -\infty$, $d_0 = 0$.

### Vì sao công thức đúng

Ta cần chứng minh rằng sau mỗi bước, $d_i$ thật sự bằng $\sum_{j \le i} e^{x_j - m_i}$. Đây là một **bất biến**, chứng minh bằng quy nạp:

- Sau bước đầu tiên, $m_1 = x_1$ và $d_1 = 0 \cdot e^{-\infty} + e^{0} = 1 = e^{x_1 - m_1}$. Đúng.
- Giả sử đúng ở bước $i$. Khi đó

$$d_i \, e^{m_i - m_{i+1}} = \sum_{j \le i} e^{x_j - m_i} \, e^{m_i - m_{i+1}} = \sum_{j \le i} e^{x_j - m_{i+1}}$$

nên cộng thêm số hạng mới $e^{x_{i+1} - m_{i+1}}$ cho đúng $\sum_{j \le i+1} e^{x_j - m_{i+1}}$.

Thừa số $e^{m_i - m_{i+1}}$ đổi "đơn vị" của tổng cũ từ $e^{-m_i}$ sang $e^{-m_{i+1}}$. Nếu max không đổi thì thừa số bằng 1. Nếu max tăng thì thừa số nhỏ hơn 1 và kéo tổng cũ xuống. Mọi số mũ luôn $\le 0$, nên không có gì tràn, và $d_i \ge 1$ vì phần tử đạt max đóng góp đúng $e^0 = 1$.

Cuối cùng, $\mathrm{softmax}(x)_i = e^{x_i - m_n} / d_n$, và $m_n + \log d_n$ chính là log-sum-exp của bài trước.

:::question online-steps

:::question online-value

## Gộp hai khối

Công thức trên xử lý từng phần tử. Tổng quát hơn: nếu khối $A$ có thống kê $(m_A, d_A)$ và khối $B$ có $(m_B, d_B)$, thì hợp của chúng có

$$m = \max(m_A, m_B), \qquad d = d_A \, e^{m_A - m} + d_B \, e^{m_B - m}$$

Chứng minh giống hệt ở trên: $d_A e^{m_A - m} = \sum_{j \in A} e^{x_j - m}$, tương tự với $B$, cộng lại là tổng trên $A \cup B$.

- Một phần tử đơn lẻ là một khối có thống kê $(x, 1)$, nên công thức từng phần tử chỉ là trường hợp riêng.
- Khối rỗng có $(-\infty, 0)$ và là **phần tử trung hòa**: gộp nó với bất cứ khối nào không đổi gì, miễn là code không tính $-\infty - (-\infty)$.
- Phép gộp **kết hợp và giao hoán** (trên số thực). Vì thế các khối có thể được xử lý song song bởi nhiều warp hay nhiều block, rồi gộp theo cây, đúng kiểu reduction trên GPU. Với float thì các thứ tự gộp khác nhau cho kết quả lệch nhau ở vài bit cuối, như bài trước đã chỉ ra.

:::question merge-properties

## Áp dụng vào attention

Với một query $q$, attention tính

$$o = \sum_j \mathrm{softmax}(s)_j \, v_j, \qquad s_j = \frac{q \cdot k_j}{\sqrt{d_k}}$$

Ta giữ thêm một vector đầu ra **chưa chuẩn hóa** $\tilde{o}$, với bất biến

$$\tilde{o} = \sum_{j \text{ đã đọc}} e^{s_j - m} \, v_j$$

Mỗi khi đọc một khối key/value:

1. Tính điểm $s$ của khối, và max mới $m' = \max(m, \max s)$.
2. Co giãn phần cũ bằng cùng một thừa số: $\tilde{o} \leftarrow \tilde{o} \, e^{m - m'}$, $d \leftarrow d \, e^{m - m'}$.
3. Cộng phần mới: $\tilde{o} \leftarrow \tilde{o} + \sum_j e^{s_j - m'} v_j$, $d \leftarrow d + \sum_j e^{s_j - m'}$.
4. Gán $m \leftarrow m'$.

Đọc hết các khối thì $o = \tilde{o} / d$. Lý do đúng giống hệt với $d$: $\tilde{o}$ chỉ là một tổng có trọng số $e^{s_j - m}$, nên đổi max thì nhân cùng thừa số.

### Ví dụ tính tay

Bốn key với điểm $s = (1, 3, 2, 5)$ và value 2 chiều $v_1 = (1, 0)$, $v_2 = (0, 1)$, $v_3 = (1, 1)$, $v_4 = (2, 0)$, đọc theo hai khối:

| | $m$ | $d$ | $\tilde{o}$ |
|---|---|---|---|
| Khối A ($s = 1, 3$) | 3 | $e^{-2} + 1 = 1{,}1353$ | $e^{-2}(1, 0) + (0, 1) = (0{,}1353;\ 1)$ |
| Khối B ($s = 2, 5$) riêng | 5 | $e^{-3} + 1 = 1{,}0498$ | $e^{-3}(1, 1) + (2, 0) = (2{,}0498;\ 0{,}0498)$ |
| Sau khi gộp | 5 | $1{,}1353 \cdot e^{-2} + 1{,}0498 = 1{,}2034$ | $(0{,}1353;\ 1) \cdot e^{-2} + (2{,}0498;\ 0{,}0498) = (2{,}0681;\ 0{,}1851)$ |

Kết quả $o = \tilde{o} / d = (1{,}7185;\ 0{,}1538)$. Tính softmax trên cả bốn điểm cùng lúc cho trọng số $(0{,}0152;\ 0{,}1125;\ 0{,}0414;\ 0{,}8310)$ và đúng cùng đầu ra.

:::question flash-loop-order

:::question flash-output-value

## Bộ nhớ và lưu lượng

Cách ngây thơ dựng cả ma trận điểm $S = QK^\top$ kích thước $N \times N$ cho mỗi head, softmax từng hàng thành $P$, rồi nhân $PV$. Ma trận đó lớn rất nhanh theo độ dài ngữ cảnh.

:::question score-matrix-memory

Dung lượng chưa phải vấn đề duy nhất. Trên GPU, $S$ và $P$ không vừa bộ nhớ trên chip (SRAM: trên H100, shared memory tối đa 228 KB mỗi SM cộng 256 KB thanh ghi, tổng cả chip chỉ vài chục MB, so với 80 GB HBM), nên phải nằm ở HBM, bộ nhớ chính. Cách ngây thơ vì thế:

1. ghi $S$ ra HBM;
2. đọc $S$ để tính softmax;
3. ghi $P$ ra HBM;
4. đọc $P$ để nhân với $V$.

Đó là bốn lượt di chuyển $N^2$ phần tử, cho mỗi head của mỗi layer.

:::question attention-traffic

FlashAttention (Dao và cộng sự, 2022) dùng đúng vòng lặp ở mục trước. Bản mô tả dưới đây là thứ tự vòng lặp của FlashAttention-2 (2023); bản đầu đảo hai vòng (khối K, V ở ngoài), phải đọc và ghi lại $O$, $m$, $d$ mỗi lượt, nhưng có cùng chặn lưu lượng. Chia query thành các khối vài chục tới vài trăm hàng. Mỗi khối query được nạp vào SRAM một lần, rồi lần lượt nạp các khối K, V, tính khối điểm, co giãn, cộng dồn, tất cả trong SRAM. Chỉ đầu ra $O$ (dạng $N \times d$) được ghi ra HBM. $S$ và $P$ không bao giờ tồn tại trọn vẹn ở đâu cả.

Phép tính vẫn là $O(N^2 d)$: FlashAttention không bớt FLOP nào. Cái giảm là lưu lượng HBM. Bài báo phân tích lưu lượng của cách ngây thơ là $\Theta(Nd + N^2)$, còn của FlashAttention là $\Theta(N^2 d^2 / M)$, với $M$ là dung lượng SRAM. K và V vẫn bị đọc lại một lần cho mỗi khối query, nhưng với $d$ cỡ 64-128 thì $d^2$ nhỏ hơn $M$ nhiều lần. Attention bị giới hạn bởi băng thông bộ nhớ chứ không bởi tính toán, nên bớt lưu lượng là nhanh hơn, dù số FLOP không đổi.

:::question flash-why

### Lưu gì cho backward

Lượt backward của attention cần $P$. FlashAttention không lưu $P$ (đó chính là thứ nó tránh), mà lưu **một số cho mỗi hàng**: log-sum-exp $L_i = m_i + \log d_i$. Khi cần, nó tính lại từng khối $P = e^{S - L}$ trong SRAM: mỗi phần tử chỉ tốn một phép trừ và một $e^x$, không cần tìm max hay tính tổng lại. Lưu $N$ số thay vì $N^2$, đổi lại phải tính lại $S$ một lần nữa ở backward. Vì GPU thừa khả năng tính toán nhưng thiếu băng thông, đây là một trao đổi có lợi.

## Flash-Decoding: chia theo key

Khi decode, mỗi chuỗi chỉ có **một** query mỗi bước, và FlashAttention song song hóa theo batch, head và khối query. Với batch nhỏ và ngữ cảnh dài, số khối việc ít hơn số SM của GPU: phần lớn GPU ngồi chờ trong khi một vài SM đọc lần lượt hàng chục nghìn key.

Flash-Decoding (Dao và cộng sự, 2023) chia trục **key** thay vì trục query. Các key/value của một query được chia thành nhiều đoạn, mỗi đoạn giao cho một khối luồng riêng. Mỗi đoạn $i$ trả về hai thứ:

- đầu ra **đã chuẩn hóa** của đoạn, $o_i = \tilde{o}_i / d_i$;
- log-sum-exp của đoạn, $\ell_i = m_i + \log d_i$.

Một bước gộp cuối cùng dựng lại kết quả của cả hàng:

$$\ell = \log \sum_i e^{\ell_i}, \qquad o = \sum_i e^{\ell_i - \ell} \, o_i$$

Trọng số $e^{\ell_i - \ell}$ chính là phần khối lượng xác suất mà đoạn $i$ nắm giữ: $e^{\ell_i} = \sum_{j \in i} e^{s_j}$ và $e^{\ell} = \sum_j e^{s_j}$, nên các trọng số cộng lại bằng 1. Chuẩn hóa sẵn từng phần rồi lấy trung bình có trọng số theo khối lượng: đó là cùng phép gộp $(m, d)$ ở trên, chỉ viết bằng log.

Với ví dụ ở trên:

- khối A có $o_A = (0{,}1192;\ 0{,}8808)$ và $\ell_A = 3{,}1269$;
- khối B có $o_B = (1{,}9526;\ 0{,}0474)$ và $\ell_B = 5{,}0486$;
- vậy $\ell = 5{,}1852$, trọng số $(0{,}1277;\ 0{,}8723)$, và $o = (1{,}7185;\ 0{,}1538)$, đúng như trước.

Một đoạn bị mask toàn bộ có $\ell = -\infty$, trọng số $e^{-\infty} = 0$, nhưng đầu ra $o_i$ của nó là $0/0$, và $0 \cdot \text{NaN}$ vẫn là NaN: phải bỏ hẳn đoạn đó (hoặc quy ước $o_i = 0$). Nếu **mọi** đoạn bị mask thì max của các $\ell_i$ là $-\infty$, và kết quả phải được trả về riêng (toàn 0). Cùng kiểu gộp này xuất hiện ở nhiều nơi: cascade attention (prefix chung tính một lần cho nhiều chuỗi, phần riêng tính riêng, rồi gộp), ring attention (mỗi GPU giữ một đoạn của ngữ cảnh), và các kernel attention trong vLLM, SGLang.

:::question lse-merge-value

:::question split-why

:::note
Trong causal attention, một khối key có thể bị mask toàn bộ: mọi điểm là $-\infty$. Khi đó max của khối là $-\infty$ và $e^{s - m} = e^{-\infty - (-\infty)}$ là NaN. Code thật phải coi khối toàn $-\infty$ là "không đóng góp gì": $(m, d) = (-\infty, 0)$, và không trừ max khi max là $-\infty$. Kernel thật thường làm tốt hơn: bỏ hẳn các khối nằm trọn phía trên đường chéo (toàn bị mask), nên causal attention chỉ tốn khoảng một nửa FLOP.
:::

## Sai số: một lượt có kém chính xác hơn không?

Online softmax làm thêm vài phép nhân $e^{m - m'}$, mỗi phép có làm tròn, nên có thể lo rằng nó kém chính xác hơn bản ba lượt. Trong thực tế, sai số của hai cách cùng cỡ. Thừa số co giãn chỉ áp dụng mỗi khi **max tăng**, và chỉ một lần cho cả khối chứ không cho từng phần tử. Phần lớn sai số của cả hai cách đến từ phép $e^x$ và phép cộng dồn, như nhau ở cả hai.

Một thí nghiệm nhỏ: 200 vector 4096 logit ngẫu nhiên, tính bằng FP32, so với bản FP64 làm chuẩn. Sai số tương đối lớn nhất của bản ba lượt là khoảng $38u$, của bản online với khối 64 phần tử là khoảng $39u$ ($u = 2^{-24}$). Trong kernel thật, điểm và phép cộng dồn chạy ở FP32 dù đầu vào là BF16, vì cùng lý do của bài trước.

## Bài tập

Bài thứ nhất: cài cả ba mảnh (thống kê một lượt, softmax theo khối, tổng có trọng số kiểu FlashAttention), rồi so với bản ổn định.

:::exercise implement-online-softmax

Bài thứ hai: phép gộp của Flash-Decoding. Mỗi đoạn chỉ trả về đầu ra đã chuẩn hóa và log-sum-exp; bạn gộp chúng mà không có điểm gốc, theo thứ tự hay theo cây nào cũng được.

:::exercise merge-attention-partials

## Tóm tắt

- Giữ $(m, d)$; khi max tăng từ $m$ lên $m'$, nhân $d$ với $e^{m - m'}$ trước khi cộng phần mới. Bất biến $d = \sum e^{x_j - m}$ chứng minh bằng quy nạp.
- Hai khối gộp bằng $m = \max(m_A, m_B)$, $d = d_A e^{m_A - m} + d_B e^{m_B - m}$. Phép gộp kết hợp, $(-\infty, 0)$ là phần tử trung hòa, nên chạy song song được.
- Thêm đầu ra chưa chuẩn hóa $\tilde{o}$ được co giãn cùng cách, ta có attention một lượt: FlashAttention giữ mọi khối trong SRAM, không ghi $S$, $P$ ra HBM. FLOP không đổi; lưu lượng bộ nhớ giảm.
- Backward chỉ cần log-sum-exp của mỗi hàng để tính lại $P$.
- Flash-Decoding chia theo key; mỗi đoạn trả $(o_i, \ell_i)$, gộp bằng $o = \sum e^{\ell_i - \ell} o_i$.
- Khối hay đoạn bị mask toàn bộ phải được bỏ qua (đầu ra của nó là 0/0), và trường hợp mọi đoạn bị mask phải trả về riêng, để không sinh NaN.

Module này kết thúc ở đây. Các module về attention và KV cache dùng lại online softmax như một viên gạch có sẵn.
