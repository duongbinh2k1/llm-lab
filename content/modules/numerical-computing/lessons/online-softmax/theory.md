# Online softmax

Softmax ổn định ở bài trước đọc dữ liệu ba lần: một lần tìm max, một lần tính tổng các $e^{x_i - m}$, một lần chia. Với một vector nằm sẵn trong bộ nhớ thì không sao. Nhưng trong attention, các logit là điểm $q \cdot k_j$, được tính dần theo từng khối key, và với ngữ cảnh dài thì toàn bộ chúng không vừa trong bộ nhớ nhanh của GPU. Bài này chỉ cách tính softmax khi dữ liệu đến dần, trong **một lượt**.

## Vấn đề: chưa biết max

Muốn tính $e^{x_i - m}$ thì phải biết $m = \max_j x_j$ trước. Đọc tới phần tử thứ $i$ mới chỉ biết max của các phần tử đã qua. Ý tưởng: cứ dùng max tạm thời, và khi gặp max mới thì **sửa lại** tổng cũ.

Giữ hai đại lượng sau khi đã đọc $x_1, \ldots, x_i$:

$$m_i = \max_{j \le i} x_j, \qquad d_i = \sum_{j \le i} e^{x_j - m_i}$$

Khi gặp $x_{i+1}$:

$$m_{i+1} = \max(m_i, x_{i+1}), \qquad d_{i+1} = d_i \, e^{m_i - m_{i+1}} + e^{x_{i+1} - m_{i+1}}$$

Thừa số $e^{m_i - m_{i+1}}$ chuyển các số hạng cũ từ "đơn vị" $e^{-m_i}$ sang $e^{-m_{i+1}}$. Nếu max không đổi thì thừa số bằng 1; nếu max tăng thì nó nhỏ hơn 1 và kéo tổng cũ xuống. Mọi số mũ vẫn $\le 0$, nên không có gì tràn. Khởi đầu với $m_0 = -\infty$, $d_0 = 0$.

Cuối cùng $\mathrm{softmax}(x)_i = e^{x_i - m_n} / d_n$, và $\log d_n + m_n$ chính là log-sum-exp.

:::question online-steps

:::question online-value

## Gộp hai khối

Công thức trên xử lý từng phần tử. Tổng quát hơn: nếu khối $A$ có thống kê $(m_A, d_A)$ và khối $B$ có $(m_B, d_B)$, thì hợp của chúng có

$$m = \max(m_A, m_B), \qquad d = d_A \, e^{m_A - m} + d_B \, e^{m_B - m}$$

Một phần tử đơn lẻ là một khối có $(x, 1)$, nên công thức từng phần tử chỉ là trường hợp riêng. Phép gộp này có tính kết hợp và giao hoán (về mặt toán học; với float thì chỉ gần đúng, như bài trước đã chỉ ra). Vì thế các khối có thể được xử lý song song bởi nhiều warp hay nhiều block, rồi gộp theo cây, đúng kiểu reduction trên GPU.

:::question merge-properties

## Áp dụng vào attention

Với một query $q$, attention tính:

$$o = \sum_j \mathrm{softmax}(s)_j \, v_j, \qquad s_j = \frac{q \cdot k_j}{\sqrt{d_k}}$$

Cách ngây thơ dựng cả ma trận điểm $S = QK^\top$ kích thước $N \times N$ cho mỗi head, rồi softmax từng hàng, rồi nhân với $V$. Ma trận đó lớn rất nhanh theo độ dài ngữ cảnh.

:::question score-matrix-memory

Online softmax cho phép làm khác: giữ thêm một vector đầu ra chưa chuẩn hóa $\tilde{o}$, và mỗi khi đọc một khối key/value:

1. Tính điểm $s$ của khối, và max mới $m' = \max(m, \max s)$.
2. Co giãn phần cũ: $\tilde{o} \leftarrow \tilde{o} \, e^{m - m'}$, $d \leftarrow d \, e^{m - m'}$.
3. Cộng phần mới: $\tilde{o} \leftarrow \tilde{o} + \sum_j e^{s_j - m'} v_j$, $d \leftarrow d + \sum_j e^{s_j - m'}$.
4. Cuối cùng $o = \tilde{o} / d$.

Với mỗi khối query, mỗi khối key/value chỉ được đọc một lần, và chỉ một khối điểm $s$ cần nằm trong bộ nhớ tại một thời điểm. Đây chính là vòng lặp trong của **FlashAttention**: các khối được giữ trong SRAM (shared memory) của GPU, ma trận $N \times N$ không bao giờ được ghi ra HBM. Phép tính vẫn là $O(N^2)$, nhưng lưu lượng bộ nhớ giảm hẳn, và với attention thì băng thông bộ nhớ mới là nút cổ chai.

:::question flash-why

:::note
Trong causal attention, một khối key có thể bị mask toàn bộ: mọi điểm là $-\infty$. Khi đó max của khối là $-\infty$ và $e^{s - m} = e^{-\infty - (-\infty)}$ là NaN. Code thật phải coi khối toàn $-\infty$ là "không đóng góp gì": $(m, d) = (-\infty, 0)$, và không trừ max khi max là $-\infty$.
:::

Bài tập cuối module: cài cả ba mảnh, thống kê một lượt, softmax theo khối, và tổng có trọng số kiểu FlashAttention, rồi so với bản ổn định.

:::exercise implement-online-softmax

## Tóm tắt

- Giữ $(m, d)$; khi max tăng từ $m$ lên $m'$, nhân $d$ với $e^{m - m'}$ trước khi cộng phần mới.
- Hai khối gộp bằng $m = \max(m_A, m_B)$, $d = d_A e^{m_A - m} + d_B e^{m_B - m}$; phép gộp kết hợp nên chạy song song được.
- Thêm một đầu ra chưa chuẩn hóa được co giãn cùng cách, ta có attention một lượt: không cần ma trận $N \times N$. Đó là FlashAttention.
- Khối bị mask toàn bộ đóng góp $(-\infty, 0)$, và phải xử lý riêng để không sinh NaN.

Module này kết thúc ở đây. Các module về attention và KV cache dùng lại online softmax như một viên gạch có sẵn.
