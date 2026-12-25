# Vị trí tuyệt đối và tương đối

Mục 8.3–8.6, bài 1 đã dựng scaled dot-product attention: token ở vị trí $i$ có query $q_i = x_i W_Q$, mọi token $j$ có key $k_j = x_j W_K$ và value $v_j = x_j W_V$, điểm $s_{ij} = q_i \cdot k_j / \sqrt{d_k}$ đi qua softmax theo $j$, và đầu ra là trung bình có trọng số của các $v_j$. Mục đó mang số lớn hơn nhưng cần học trước mục này. Bài đó cũng ghi lại một tính chất: attention coi đầu vào như một tập hợp, không phải một chuỗi. Module này đi theo hướng ngược lại: đưa thứ tự vào mô hình. Ta học các cách đó theo thứ tự lịch sử, vì mỗi cách sửa một khuyết điểm của cách trước.

Bài này đi qua các cách **mã hóa vị trí** (positional encoding). Đầu tiên là vị trí **tuyệt đối** (absolute: mỗi token mang số hiệu vị trí của chính nó) theo hai cách, bảng sinusoidal cố định và embedding học được. Tiếp theo là vị trí **tương đối** (relative: điểm attention phụ thuộc khoảng cách giữa query và key) của Shaw và cộng sự, T5 và ALiBi (Attention with Linear Biases). Cuối cùng là một thí nghiệm nhỏ đo xem mỗi cách chạy thế nào trên chuỗi dài hơn chuỗi lúc huấn luyện. Bài 2 dạy RoPE (rotary position embedding), cách mà Llama, Mistral và Qwen dùng, xây trực tiếp trên phép xoay ở phần sinusoidal của bài này.

## Attention không biết thứ tự: kiểm tra bằng số

Gọi $P$ là một ma trận hoán vị $n \times n$ (mỗi hàng và mỗi cột có đúng một số 1). Hoán vị các token là nhân $X$ với $P$ từ bên trái. Khi đó $Q' = PXW_Q = PQ$, $K' = PK$, $V' = PV$, và ma trận điểm thành $Q'K'^\top = P\,QK^\top P^\top$: hàng và cột hoán vị cùng một cách. Softmax áp theo từng hàng nên cũng hoán vị theo, và

$$\text{Attn}(PX) = P\,\text{softmax}(QK^\top/\sqrt{d_k})\,P^\top P V = P\,\text{Attn}(X)$$

vì $P^\top P = I$. Đầu ra hoán vị đúng như đầu vào: attention **đẳng biến với hoán vị** (permutation equivariant). Câu "chó cắn người" và "người cắn chó" cho cùng một tập vector đầu ra, chỉ khác thứ tự.

Đo với $n = 6$ token, $d = 8$, trọng số ngẫu nhiên và hoán vị $(5, 3, 2, 0, 1, 4)$: chênh lớn nhất giữa $\text{Attn}(PX)$ và $P\,\text{Attn}(X)$ là $3{,}6 \times 10^{-15}$. Không phải đúng 0, vì softmax cộng các số hạng theo thứ tự khác và phép cộng float không có tính kết hợp (mục 2.6, bài 2), nhưng là sai số làm tròn. Bài tập có một hàm `permutation_gap` đo đúng con số này.

**Mask nhân quả phá tính chất đó.** Với mask nhân quả (mục 8.3–8.6, bài 2), query $i$ chỉ nhìn key $j \le i$, và ma trận mask không hoán vị theo token: token đứng đầu luôn chỉ thấy chính nó. Cùng thí nghiệm trên với mask cho chênh 15,6, cỡ độ lớn của chính các đầu ra. Một decoder vì vậy đã có một chút thông tin vị trí: token thứ $i$ trung bình trên đúng $i + 1$ value. Phần NoPE (No Positional Encoding: không mã hóa vị trí nào) ở cuối bài cho thấy điều đó đủ để mô hình tự học vị trí. Nhưng nó yếu và gián tiếp, nên các LLM đều thêm thông tin vị trí tường minh.

:::question permutation-equivariance

## Positional encoding sinusoidal

Transformer gốc (Vaswani và cộng sự, 2017) cộng vào embedding của token ở vị trí $p$ một vector cố định $\text{PE}(p) \in \mathbb{R}^{d}$, cùng số chiều với mô hình:

$$\text{PE}(p)_{2i} = \sin(p\,\omega_i), \qquad \text{PE}(p)_{2i+1} = \cos(p\,\omega_i), \qquad \omega_i = 10\,000^{-2i/d}, \quad i = 0, \dots, d/2 - 1.$$

Mỗi cặp chiều $(2i, 2i+1)$ là một điểm trên đường tròn đơn vị, xoay với **tần số góc** $\omega_i$ radian mỗi token. Module này gọi là **phép xoay** (chính là phép quay của mục 2.1, bài 4), như mục 8.3–8.6. **Bước sóng** (wavelength) $\lambda_i = 2\pi/\omega_i$ là số token để cặp đó xoay đủ một vòng. Các tần số giảm theo cấp số nhân, nên bước sóng tăng theo cấp số nhân từ $2\pi$; bài báo viết là "từ $2\pi$ tới $10\,000 \cdot 2\pi$", con số sau là giới hạn mà cặp cuối tiến gần chứ không đạt.

Với $d = 512$ như trong bài báo, đo được: $\lambda_0 = 6{,}28$ token, $\lambda_{64} = 62{,}8$, $\lambda_{128} = 628$, $\lambda_{192} = 6\,283$ và $\lambda_{255} = 60\,611$. Bốn số đầu của $\text{PE}(1)$ là $\sin 1 = 0{,}8415$, $\cos 1 = 0{,}5403$, $\sin(10^{-1/64}) = 0{,}8219$, $\cos(10^{-1/64}) = 0{,}5697$; cặp cuối gần như đứng yên ở $(0{,}0001;\ 1)$.

Có thể hình dung như một chiếc đồng hồ nhiều kim: kim nhanh nhất phân biệt hai token liền nhau nhưng lặp lại sau khoảng 6,3 token, kim chậm nhất gần như không nhúc nhích trong một chuỗi vài nghìn token nhưng không bao giờ lặp trong phạm vi đó. Cùng nhau, các kim cho mỗi vị trí một vector riêng: trong 1 024 vị trí đầu với $d = 512$, hai vector gần nhau nhất (hai vị trí liền nhau) vẫn cách nhau 3,71 theo chuẩn Euclid, trong khi mỗi vector có chuẩn $\sqrt{256} = 16$.

:::question sinusoid-wavelength

### Dịch vị trí là một phép xoay

Bài báo chọn sin và cos vì một lý do cụ thể: với mỗi khoảng dịch $k$ cố định, $\text{PE}(p + k)$ là một hàm **tuyến tính** của $\text{PE}(p)$. Công thức cộng góc cho từng cặp:

$$\begin{pmatrix} \sin((p+k)\omega_i) \\ \cos((p+k)\omega_i) \end{pmatrix} = \begin{pmatrix} \cos k\omega_i & \sin k\omega_i \\ -\sin k\omega_i & \cos k\omega_i \end{pmatrix} \begin{pmatrix} \sin p\omega_i \\ \cos p\omega_i \end{pmatrix}.$$

Ghép $d/2$ khối $2 \times 2$ này thành ma trận đường chéo khối $M_k$, ta có $\text{PE}(p + k) = M_k\,\text{PE}(p)$ với **mọi** $p$. Mỗi khối là một phép xoay, nên $M_k$ là ma trận trực giao (mục 2.1, bài 4): $M_k^\top M_k = I$, $M_a M_b = M_{a+b}$ và $M_{-k} = M_k^\top$. Kiểm tra trên 2 048 vị trí với $d = 512$, sai số lớn nhất của $M_k\,\text{PE}(p) - \text{PE}(p+k)$ là $2{,}2 \times 10^{-13}$ với $k = 1$, 7 và 300.

Hệ quả trực tiếp: tích vô hướng giữa hai vector vị trí chỉ phụ thuộc khoảng cách,

$$\text{PE}(p) \cdot \text{PE}(p + k) = \sum_{i} \big(\sin p\omega_i \sin(p+k)\omega_i + \cos p\omega_i \cos(p+k)\omega_i\big) = \sum_{i=0}^{d/2-1} \cos(k\,\omega_i).$$

Ở $d = 512$, đo tại $p = 0$ và $p = 700$ cho cùng các số: 256 khi $k = 0$, rồi 249,10 ($k = 1$), 231,73 (2), 189,60 (5), 173,79 (10), 131,09 (50), 111,95 (100), 67,23 (500) và 44,97 (1 000). Đường cong giảm dần nhưng không đơn điệu: lần đầu nó tăng lại từ $k = 43$ sang $k = 44$, và trong 2 048 khoảng dịch đầu nó chạm đáy 14,48 ở $k = 1\,984$.

Đây mới là thông tin vị trí tương đối **có sẵn** trong đầu vào, chưa phải thứ attention dùng. Embedding token được cộng với $\text{PE}$ rồi mới nhân với $W_Q$, $W_K$, nên điểm $q_i \cdot k_j$ có bốn số hạng: nội dung với nội dung, hai số hạng chéo nội dung với vị trí, và vị trí với vị trí qua ma trận $W_Q W_K^\top$. Chỉ số hạng cuối có thể có dạng của công thức trên, và chỉ khi $W_Q W_K^\top$ có cấu trúc phù hợp, chẳng hạn giao hoán với các phép xoay $M_k$; mô hình phải tự học điều đó. RoPE ở bài 2 sửa đúng điểm này: thay vì cộng vị trí vào $x$, nó xoay thẳng $q$ và $k$.

:::question offset-rotation

## Embedding vị trí học được

Cách thứ hai đơn giản hơn: một bảng tham số $E_\text{pos} \in \mathbb{R}^{L_\text{max} \times d}$, hàng $p$ cộng vào embedding của token ở vị trí $p$, học bằng gradient như mọi tham số khác (embedding như phép tra bảng, mục 7.2, bài 3). Vaswani và cộng sự thử cả hai cách trên bài toán dịch và thấy kết quả "gần như giống hệt"; họ chọn sinusoidal vì hy vọng nó ngoại suy được tới chuỗi dài hơn chuỗi lúc huấn luyện. GPT-2 và BERT dùng bảng học được.

GPT-2 bản nhỏ có `n_positions: 1024` và `n_embd: 768` trong `config.json`, nên bảng `wpe` có $1\,024 \cdot 768 = 786\,432$ tham số, khoảng 0,6 % của 124 439 808 tham số mà mục 5.3, bài 1 đã đếm. Tham số không phải vấn đề. Vấn đề là bảng có đúng 1 024 hàng: token thứ 1 025 không có vector vị trí nào. Trong code, `wpe(position_ids)` với chỉ số 1 024 là một lỗi chỉ số ra ngoài bảng. Một bảng lớn hơn mà chỉ huấn luyện trên chuỗi ngắn thì có các hàng cuối chưa từng nhận gradient, vẫn ở giá trị khởi tạo ngẫu nhiên.

Khi sinh văn bản có KV cache còn một lỗi im lặng liên quan, đã nêu ở mục 8.3–8.6, bài 4: token mới phải lấy vector của vị trí tuyệt đối bằng độ dài cache, không phải vị trí 0. Lỗi đó đúng với cả bảng học được lẫn sinusoidal.

:::question learned-positions

## Vượt quá độ dài đã huấn luyện

Một bảng sinusoidal định nghĩa được ở mọi vị trí, nhưng "định nghĩa được" khác với "mô hình dùng được". Press, Smith và Lewis (2022), tác giả của ALiBi, huấn luyện cùng một mô hình ngôn ngữ 16 lớp trên WikiText-103 với chuỗi $L = 512$ token (trong module này $L$ là độ dài chuỗi lúc huấn luyện, như trong bài báo ALiBi; mục 8.2 và 8.3–8.6 dùng $L$ cho số lớp) và đo perplexity trên chuỗi dài hơn $L$.

Với sinusoidal, perplexity chỉ còn cải thiện tới khoảng 20 token sau $L$ (nhờ có thêm ngữ cảnh), đứng yên tới khoảng 50 token rồi tăng nhanh. Lý do: các cặp chiều chậm ở vị trí $> L$ rơi vào những góc mà mô hình chưa từng thấy, và tổ hợp các góc ở vị trí mới là một vector "lạ" với mọi lớp phía sau.

Bài toán ngoại suy độ dài (length extrapolation) có giá trị thực tế: chi phí attention khi huấn luyện tăng theo bình phương độ dài chuỗi (mục 8.3–8.6, bài 1), nên huấn luyện ngắn rồi chạy dài rẻ hơn nhiều so với huấn luyện dài ngay từ đầu. Các cách mã hóa tương đối dưới đây ra đời phần lớn vì lý do này.

## Vị trí tương đối

**Shaw, Uszkoreit và Vaswani (2018)** thêm vào điểm attention một vector học được theo khoảng cách: $e_{ij} = x_i W_Q (x_j W_K + a_{ij})^\top / \sqrt{d_z}$ với $a_{ij} = w_{\text{clip}(j - i,\, k_{\max})}$ và $\text{clip}(x, k_{\max}) = \max(-k_{\max}, \min(k_{\max}, x))$. Mọi khoảng cách lớn hơn $k_{\max}$ dùng chung một vector, nên chỉ có $2k_{\max} + 1$ vector và mô hình chạy được trên chuỗi dài bao nhiêu cũng được. Trên WMT 2014 Anh–Đức (một bộ dữ liệu dịch máy chuẩn), bản base với $k_{\max} = 16$ tăng BLEU (điểm dịch máy dựa trên n-gram trùng với bản dịch tham chiếu) từ 26,5 lên 26,8 và bản big với $k_{\max} = 8$ từ 27,9 lên 29,2 so với vị trí tuyệt đối.

Bảng thay đổi $k_{\max}$ của bài báo cho thấy $k_{\max} = 0$ (không có thông tin vị trí) chỉ được 12,5 BLEU, còn mọi $k_{\max} \ge 2$ cho kết quả gần như nhau.

**T5** (Raffel và cộng sự, 2020) đơn giản hóa còn một **số vô hướng** học được cho mỗi khoảng cách, cộng thẳng vào điểm trước softmax, dùng chung cho mọi lớp, và gom khoảng cách vào **bucket**. Theo code Hugging Face (`_relative_position_bucket`, mặc định 32 bucket và `max_distance` 128), ở decoder, nơi chỉ có khoảng cách về quá khứ, khoảng cách 0 tới 15 mỗi số một bucket; từ 16 trở đi bucket tăng theo logarit: bucket 16 bắt đầu ở khoảng cách 16, bucket 17 ở 19, bucket 20 ở 27, bucket 30 ở 99; mọi khoảng cách từ 113 trở lên rơi vào bucket 31.

Ở encoder, nơi key có thể ở trước hoặc sau query, 32 bucket chia đôi cho hai chiều. Mô hình phân biệt chính xác các khoảng cách gần và chỉ biết đại khái "xa".

:::question t5-buckets

**ALiBi** (Press, Smith và Lewis, 2022) bỏ cả tham số học được. Không cộng gì vào embedding; mỗi head $h$ cộng vào điểm một bias tỉ lệ với khoảng cách:

$$\text{softmax}\big(q_i K^\top/\sqrt{d_k} + m_h \cdot [-i, \dots, -2, -1, 0]\big),$$

với vị trí đếm từ 0 như ở mọi chỗ khác trong module (bài báo đếm từ 1) và $m_h$ là một hằng số cố định của head. Với 8 head, các slope là $1/2, 1/4, \dots, 1/256$; tổng quát với $H$ head ($H$ là lũy thừa của 2), dãy cấp số nhân bắt đầu từ $2^{-8/H}$ và có cùng công bội đó. Khi $H$ không là lũy thừa của 2, code tham chiếu lấy $c$ slope của lũy thừa 2 gần nhất bên dưới, rồi bổ sung bằng các slope ở vị trí chẵn của dãy cho $2c$ head; với 12 head là $2^{-1}, \dots, 2^{-8}$ rồi $2^{-0{,}5}, 2^{-1{,}5}, 2^{-2{,}5}, 2^{-3{,}5}$. Bias không nhân với $1/\sqrt{d_k}$ và không đi vào value.

Mỗi head vì vậy có một "tầm nhìn" riêng. Với điểm nội dung bằng nhau, 99 % khối lượng softmax nằm trong 10 token gần nhất (khoảng cách 0 tới 9) khi slope là $1/2$, trong 74 token khi slope là $1/16$, và trong 1 179 token khi slope là $1/256$. Đây là một **thiên lệch về gần** (recency bias) cài sẵn: tốt cho mô hình ngôn ngữ, nơi token gần thường quan trọng hơn, và là lý do ALiBi ngoại suy được, vì ở khoảng cách chưa từng thấy bias chỉ càng âm hơn, không tạo ra giá trị lạ.

Mô hình 1,3 tỉ tham số huấn luyện trên $L = 1\,024$ với ALiBi đạt cùng perplexity trên chuỗi 2 048 như mô hình sinusoidal huấn luyện trên $L = 2\,048$, trong khi huấn luyện nhanh hơn 11 % và tốn ít hơn 11 % bộ nhớ. BLOOM của BigScience dùng ALiBi.

Trong thí nghiệm với $L = 512$ trên WikiText-103, bài báo so bốn cách: sinusoidal chỉ cải thiện tới khoảng 20 token sau $L$; rotary (bài 2) tới khoảng 200 token; bias của T5 tới khoảng 600 token, nhưng huấn luyện chậm ít nhất gấp đôi sinusoidal; còn ALiBi tiếp tục cải thiện tới ít nhất khoảng $3L$ và vẫn cải thiện khi chuỗi kiểm tra dài hơn 12 000 token. Trên các thí nghiệm khác (tập CC100 cộng dữ liệu của RoBERTa), bài báo ghi rằng ALiBi tốt nhất ở khoảng $2L$ và vẫn giữ perplexity tốt ở 10 000 token.

Khi cài đặt, bias kết hợp với mask nhân quả và với trường hợp query là các vị trí **cuối** của chuỗi key (prefill theo khúc và decode có cache, mục 8.3–8.6, bài 2): query thứ $r$ của khúc ở vị trí tuyệt đối $i = r + n_k - n_q$, bias với key $j$ là $m_h (j - i)$ khi $j \le i$ và $-\infty$ khi $j > i$. Bias ALiBi tính lại được từ vị trí nên không cần lưu, và key trong KV cache không mang thông tin vị trí nào.

:::question alibi-bias

**NoPE.** Haviv và cộng sự (2022) huấn luyện mô hình ngôn ngữ nhân quả **không có** mã hóa vị trí nào và thấy chúng vẫn cạnh tranh được với mô hình chuẩn. Probing (huấn luyện một bộ phân loại nhỏ đọc vị trí từ hidden state) cho thấy chúng tự học được vị trí tuyệt đối, nhờ mask nhân quả cho mỗi token biết nó có bao nhiêu token đứng trước. Kazemnejad và cộng sự (2023) thấy NoPE tổng quát hóa theo độ dài tốt hơn các cách tường minh trên một tập bài toán suy luận tổng hợp. Cả hai kết quả là về decoder nhân quả; encoder không mask thì đúng là không biết thứ tự.

## Thí nghiệm: ngoại suy độ dài trên bài toán chép

Hai bài toán chỉ giải được nhờ vị trí tương đối: chuỗi token ngẫu nhiên từ từ vựng 16 token, và ở mỗi vị trí $t \ge \ell$ mô hình phải dự đoán lại token ở vị trí $t - \ell$. Độ trễ $\ell = 1$ là chép token ngay trước, việc của head "token trước" (previous-token head); $\ell = 4$ đòi chọn đúng một khoảng cách xa hơn.

Mô hình: embedding 64 chiều, một lớp attention nhân quả 4 head có residual, rồi lớp đầu ra; AdamW, learning rate $3 \times 10^{-3}$, 1 500 bước batch 64, chuỗi huấn luyện dài 32. Độ chính xác đo trên các vị trí $t \ge \ell$, ở chuỗi dài 32, 64, 128 và 512; mỗi ô là trung vị của 3 seed, trong ngoặc là thấp nhất và cao nhất. Đoán ngẫu nhiên được 6,25 %.

| $\ell = 1$, độ chính xác (%) | dài 32 (huấn luyện) | dài 64 | dài 128 | dài 512 |
|---|---|---|---|---|
| Học được (bảng 32 hàng) | 100 (100–100) | không chạy được | không chạy được | không chạy được |
| Sinusoidal | 100 (100–100) | 54,3 (53,9–54,3) | 30,0 (29,8–30,0) | 12,2 (12,1–12,3) |
| ALiBi | 93,4 (93,3–93,6) | 89,8 (89,4–90,1) | 84,9 (83,7–86,0) | 78,0 (75,7–80,1) |
| Không có (NoPE) | 24,4 (24,3–24,5) | 18,6 (18,6–18,7) | 14,8 (14,8–14,8) | 10,0 (10,0–10,0) |

| $\ell = 4$, độ chính xác (%) | dài 32 (huấn luyện) | dài 64 | dài 128 | dài 512 |
|---|---|---|---|---|
| Học được (bảng 32 hàng) | 100 (100–100) | không chạy được | không chạy được | không chạy được |
| Sinusoidal | 100 (100–100) | 73,3 (62,4–73,9) | 47,9 (47,7–51,5) | 25,0 (23,7–27,2) |
| ALiBi | 22,6 (22,6–22,8) | 21,8 (21,7–22,0) | 21,5 (21,2–21,6) | 21,1 (21,0–21,1) |
| Không có (NoPE) | 20,0 (19,8–20,1) | 16,3 (16,2–16,5) | 13,6 (13,6–13,7) | 9,7 (9,7–9,8) |

Thứ nhất, hai cách tuyệt đối học hoàn hảo cả hai bài toán ở độ dài đã huấn luyện. Nhưng bảng học được không có vector cho vị trí 32 trở đi, còn sinusoidal tụt nhanh khi chuỗi dài ra, xuống 12,2 % và 25,0 % ở độ dài 512: ở các vị trí mới, những cặp chiều chậm cho những góc chưa từng gặp, đúng hiện tượng mà bài báo ALiBi đo trên mô hình ngôn ngữ.

Thứ hai, với $\ell = 1$ ALiBi kém sinusoidal ở độ dài 32 (93,4 % so với 100 %) nhưng giữ được 78,0 % ở độ dài 512, gấp hơn sáu lần sinusoidal. Một lớp ALiBi biểu diễn được lời giải này: head có slope lớn nhất chỉ nhìn vài token gần nhất, và nếu điểm nội dung của token với chính nó âm thì trọng số dồn sang khoảng cách 1. Ở khoảng cách chưa từng thấy, bias chỉ càng âm hơn nên head này không đổi. Phần còn mất đi có lẽ nằm ở các head có slope nhỏ, nơi trọng số trải ra xa hơn độ dài huấn luyện (thí nghiệm không đo riêng từng head).

Thứ ba, với $\ell = 4$ ALiBi một lớp **không học được** bài toán, và hàng của nó gần như không đổi theo độ dài chỉ vì nó đứng ở mức sàn ngay từ đầu; đó không phải bằng chứng ngoại suy. Bias giảm đơn điệu theo khoảng cách, và nội dung ngẫu nhiên không cho query biết nên ưu tiên key nào. Đầu ra vì vậy là một tổ hợp cố định của vài hàm mũ theo khoảng cách, không tách được riêng khoảng cách 4 khỏi 0 tới 3.

Đây là giới hạn của một lớp có thiên lệch về gần cài sẵn, không phải của ALiBi nói chung. Cùng script với 4 lớp và 3 000 bước, ALiBi đạt 96,7 % (91,1–99,4) ở độ dài 32 và còn 63,3 % (53,0–90,3) ở độ dài 512; các cách khác chưa được chạy với cấu hình này nên con số đó không dùng để so.

NoPE một lớp không giải được bài toán nào. "Ngoại suy được" và "giải được bài toán" là hai câu hỏi khác nhau, và một cách mã hóa vị trí cần cả hai. Bài 2 thêm RoPE vào cùng thí nghiệm.

:::question extrapolation-order

## Bài tập

Bài tập cài đặt bằng NumPy các công cụ của bài:

- `sinusoidal_frequencies` và `sinusoidal_table`: bảng của Vaswani và cộng sự; `offset_matrix`: ma trận $M_k$ với $\text{PE}(p + k) = M_k\,\text{PE}(p)$.
- `attention`: attention một head với mask nhân quả và bias tùy chọn, báo lỗi khi một query không nhìn được key nào; `permutation_gap`: chênh giữa $\text{Attn}(PX)$ và $P\,\text{Attn}(X)$.
- `_slopes_power_of_two`, `alibi_slopes` và `alibi_bias`: slope như code tham chiếu (kể cả số head không là lũy thừa của 2) và bias với mask nhân quả cho các query cuối.
- `t5_relative_bucket`: bucket vị trí tương đối của T5, cả hai chiều và một chiều.

Test kiểm tra bảng với một vòng lặp tính độc lập, các tính chất của $M_k$, attention so với một bản tham chiếu viết bằng vòng lặp, slope so với code của ALiBi và bucket so với giá trị tính sẵn từ code của Hugging Face.

:::exercise position-encodings

## Tóm tắt

- Attention không mask đẳng biến với hoán vị, nên thứ tự phải được đưa vào từ ngoài. Mask nhân quả chỉ cho một tín hiệu yếu.
- Với bảng sinusoidal, dịch $k$ vị trí là một phép xoay, nên $\text{PE}(p) \cdot \text{PE}(p+k)$ chỉ phụ thuộc $k$. Attention chỉ nhận tính chất đó gián tiếp.
- Bảng học được hết hàng ở độ dài tối đa; sinusoidal tính được ở mọi vị trí, nhưng mô hình gặp góc chưa từng thấy.
- ALiBi giữ được nhiều hơn khi chuỗi dài ra vì bias chỉ càng âm hơn, đổi lại một lớp không chọn riêng được một khoảng cách xa. Ngoại suy được và giải được bài toán là hai câu hỏi khác nhau.
- Bài 2 đặt phép xoay thẳng vào $q$ và $k$.
