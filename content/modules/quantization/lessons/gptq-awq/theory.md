# GPTQ và AWQ: làm tròn trọng số theo đầu ra

Bài 1 dừng ở phép làm tròn tới mức gần nhất: mỗi trọng số tự chọn mức gần nó nhất, không cần biết gì khác. Ở 3 bit theo hàng, cách đó làm loss của mô hình nhỏ tăng 0,140 bit mỗi byte, và ở 2 bit thì mô hình hỏng.

Nhưng không ai dùng trọng số một mình. Thứ đi tiếp vào mạng là **đầu ra của lớp**, và đầu ra còn phụ thuộc đầu vào. Bài này hỏi: nếu biết đầu vào của lớp trông ra sao, nên làm tròn thế nào để đầu ra ít đổi nhất? Hai câu trả lời đang được dùng nhiều nhất là **GPTQ**, sửa các trọng số còn lại để bù sai số vừa gây ra, và **AWQ**, chọn thang cho từng chiều đầu vào trước khi làm tròn. Cả hai chỉ cần vài phút đến vài giờ trên một GPU và vài trăm đoạn văn bản, không cần huấn luyện lại.

Cách đo giống bài 1: ba mô hình byte của mục 8.7, bài 2, toàn bộ tập kiểm tra, loss tăng thêm so với FP32, trung bình ba seed (thấp nhất…cao nhất). Mọi lưới trong bài là bất đối xứng.

## Sai số của đầu ra, không phải của trọng số

Gọi $X$ là ma trận đầu vào của lớp trên $n_\text{cal}$ token hiệu chỉnh, mỗi hàng một token, và $\delta = \hat w - w$ là sai số của **một** hàng trọng số, tức của một đầu ra. Đầu ra đó đổi $X\delta$, và sai số bình phương trung bình trên mỗi token là

$$\frac{1}{n_\text{cal}}\|X\delta\|^2 = \delta^\top \Big(\frac{1}{n_\text{cal}}X^\top X\Big)\,\delta = \delta^\top H \delta.$$

$H$ là ma trận Gram của đầu vào, cỡ $d_\text{in} \times d_\text{in}$. (Tên $H$ là vì $2H$ chính là Hessian của sai số này theo $\delta$; nó không liên quan gì tới số head $H_{kv}$.) Hai điều rút ra ngay:

- Các đầu ra **độc lập** với nhau, mỗi hàng trọng số là một bài toán riêng. Nhưng tất cả dùng **chung** một $H$, vì chúng cùng đọc một đầu vào.
- $H$ chỉ cần cộng dồn $x x^\top$ qua từng batch, không phải giữ lại đầu vào.

**Tính tay.** Hai đầu vào tương quan mạnh, $H = \begin{pmatrix}1 & 0{,}9\\ 0{,}9 & 1\end{pmatrix}$, trọng số $(0{,}4;\ 1{,}4)$, lưới là các số nguyên. Làm tròn gần nhất cho $(0;\ 1)$, sai số $\delta = (-0{,}4;\ -0{,}4)$, và

$$\delta^\top H\delta = 0{,}16 + 0{,}16 + 2 \cdot 0{,}9 \cdot 0{,}16 = 0{,}608.$$

Thử $(0;\ 2)$, tức làm tròn trọng số thứ hai **sai hướng**: $\delta = (-0{,}4;\ 0{,}6)$, và sai số đầu ra là $0{,}16 + 0{,}36 - 2\cdot 0{,}9 \cdot 0{,}24 = 0{,}088$, nhỏ hơn gần bảy lần. Trọng số thì xa bản gốc hơn; đầu ra thì gần hơn. Vì hai đầu vào thường cùng dấu, một sai số âm ở trọng số này được một sai số dương ở trọng số kia bù lại.

Nếu $H$ là ma trận chéo thì không có số hạng chéo nào để bù, tổng tách thành từng trọng số riêng, và làm tròn gần nhất **là** tối ưu. Toàn bộ lợi thế của GPTQ nằm ở các phần tử ngoài đường chéo.

:::question output-not-weight

## Optimal brain surgeon, từng dòng

Tìm nghiệm tốt nhất trên lưới là bài toán tổ hợp: $2^b$ mức cho mỗi trọng số, $2^{b\,d_\text{in}}$ khả năng cho một hàng. Cách làm thực tế là cố định **từng trọng số một**, và sau mỗi lần để các trọng số chưa cố định dịch chuyển tự do nhằm bù. Câu hỏi cho một bước là: ép trọng số thứ $j$ về một mức của lưới, các trọng số khác nên dịch bao nhiêu?

Gọi $e_j = w_j - \hat w_j$ là phần bị cắt đi (ngược dấu với $\delta_j$). Ta cần

$$\min_\delta\ \delta^\top H \delta \quad \text{với ràng buộc} \quad \delta_j = -e_j.$$

Đây là tối ưu có một ràng buộc đẳng thức, đúng công cụ của mục 9.3, bài 3. Gọi $u_j$ là vector có 1 ở vị trí $j$ và 0 ở chỗ khác, lấy nhân tử $\mu$:

1. Hàm Lagrange là $\delta^\top H\delta - \mu(\delta_j + e_j)$. Gradient theo $\delta$ bằng 0: $2H\delta = \mu\,u_j$.
2. Giải ra $\delta = \tfrac{\mu}{2} H^{-1}u_j = \tfrac{\mu}{2} H^{-1}_{:,j}$: hướng dịch chuyển là **cột $j$ của $H^{-1}$**.
3. Thay vào ràng buộc: $\delta_j = \tfrac{\mu}{2}[H^{-1}]_{jj} = -e_j$, nên $\tfrac{\mu}{2} = -e_j/[H^{-1}]_{jj}$.
4. Vậy

$$\boxed{\ \delta = -\frac{e_j}{[H^{-1}]_{jj}}\, H^{-1}_{:,j}, \qquad \delta^\top H\delta = \frac{\mu}{2}\,\delta^\top u_j = \frac{\mu}{2}\,\delta_j = \frac{e_j^2}{[H^{-1}]_{jj}}\ }$$

Công thức này có từ optimal brain surgeon (Hassibi và Stork, 1992), khi đó dùng để cắt trọng số về 0; OBQ (Frantar và Alistarh, 2022) dùng nó cho quantization. Tính tay: $H = \begin{pmatrix}1 & 0{,}5\\ 0{,}5 & 1\end{pmatrix}$ có $H^{-1} = \tfrac{4}{3}\begin{pmatrix}1 & -0{,}5\\ -0{,}5 & 1\end{pmatrix}$. Ép $w_1 = 0{,}4$ về 0 trong $(0{,}4;\ 1)$: trọng số kia thành $1 + 0{,}4 \cdot 0{,}5 = 1{,}2$, và cái giá là $0{,}16 \cdot 0{,}75 = 0{,}12$ thay vì $0{,}16$ nếu để yên nó.

**Bước tiếp theo vẫn dùng được công thức đó**, và đây là chỗ hay bị lướt qua. Sau bước một, $\delta$ không còn bằng 0, vậy mà ta sắp cộng thêm một dịch chuyển $d$ chỉ nằm trên tập $\mathcal{J}$ các trọng số còn tự do. Sai số mới là

$$(\delta + d)^\top H(\delta + d) = \delta^\top H\delta + 2\,d^\top H\delta + d^\top H d.$$

Số hạng giữa bằng 0: $\delta$ đang là cực tiểu theo các tọa độ tự do, nên $(H\delta)_\mathcal{J} = 0$, còn $d$ bằng 0 ngoài $\mathcal{J}$. Vậy phần tăng thêm chỉ là $d_\mathcal{J}^\top H_\mathcal{J}\, d_\mathcal{J}$, với $H_\mathcal{J}$ là $H$ giữ lại các hàng và cột tự do. Bài toán bắt đầu lại từ đầu, nhỏ hơn một chiều, và **các chi phí cộng dồn chính xác**. Không có phép xấp xỉ nào ngoài việc chọn mức gần nhất ở mỗi bước (một lựa chọn tham lam).

:::question obs-update

## Từ OBS tới GPTQ

Làm đúng như trên cho từng hàng thì mỗi bước cần $H_\mathcal{J}^{-1}$ của riêng hàng đó: chi phí tổng là $O(d_\text{out}\, d_\text{in}^3)$. GPTQ (Frantar và cộng sự, 2023) đưa nó về $O(\max\{d_\text{out}\, d_\text{in}^2,\ d_\text{in}^3\})$ bằng ba ý.

**Một thứ tự chung cho mọi hàng.** OBQ chọn trọng số rẻ nhất trước, nên mỗi hàng có một thứ tự riêng. GPTQ cố định cột 0, 1, 2, … cho mọi hàng. Khi đó tập $\mathcal{J}$, và $H_\mathcal{J}^{-1}$, giống nhau ở mọi hàng và chỉ tính một lần. Bài báo thấy thứ tự tham lam chỉ tốt hơn chút ít.

Vẫn có thể chọn một thứ tự chung khác: `llm-compressor` 0.16.0 mặc định đưa các cột có $H_{jj}$ lớn lên trước, để chúng được làm tròn khi còn nhiều cột đứng sau bù cho. Trên mô hình nhỏ của bài, 3 bit theo hàng, cách đó ngang với thứ tự có sẵn (loss tăng 0,070 so với 0,071), còn xếp ngược lại thì kém hơn (0,079).

**Bỏ một biến khỏi nghịch đảo.** Khi cột $j$ đã cố định, nghịch đảo của ma trận nhỏ hơn không cần tính lại từ đầu:

$$H_{\mathcal{J} \setminus j}^{-1} = \Big(H_\mathcal{J}^{-1} - \frac{(H_\mathcal{J}^{-1})_{:,j}\,(H_\mathcal{J}^{-1})_{j,:}}{[H_\mathcal{J}^{-1}]_{jj}}\Big)_{\text{bỏ hàng và cột } j}.$$

**Cả dãy phép bỏ đó là một phân tích Cholesky.** Viết $H^{-1} = U^\top U$ với $U$ tam giác trên. Cột đầu của $U$ chỉ có $U_{00}$ khác 0, nên hàng đầu của tích là $H^{-1}_{0,:} = U_{00}U_{0,:}$, và $U_{00}^2 = [H^{-1}]_{00}$. Phân số trong công thức bỏ biến vì vậy chính là $U_{0,:}^\top U_{0,:}$.

Trừ nó đi, phần còn lại chỉ do các hàng sau của $U$ tạo ra: cùng bài toán, nhỏ hơn một chiều. Lặp lại, hàng $j$ của $U$ chứa mọi thứ bước $j$ cần:

$$[H_\mathcal{J}^{-1}]_{jj} = U_{jj}^2, \qquad w_k \leftarrow w_k - \frac{e_j}{U_{jj}}\,U_{jk} \quad (k > j).$$

Toàn bộ thuật toán vì vậy rất ngắn. Với mỗi cột $j$: làm tròn cột trên lưới của từng hàng, tính $e_j$, rồi cập nhật các cột sau. Thử với ví dụ đầu bài, $H$ có tương quan 0,9: $w_0 = 0{,}4$ về 0, nên $e_0 = 0{,}4$; tỉ số $U_{01}/U_{00} = -0{,}9$, và $w_1 = 1{,}4 + 0{,}36 = 1{,}76$, làm tròn thành 2. GPTQ tìm ra đúng nghiệm $(0;\ 2)$ đã thử ở trên.

Bốn chi tiết khi cài đặt:

- **Damping.** Nếu đầu vào có chiều gần như phụ thuộc nhau hay ít token hơn số chiều, $H$ suy biến. Bài báo cộng 1 % trung bình đường chéo vào đường chéo; GPTQModel 7.15.0 mặc định 5 %. Nếu phép Cholesky vẫn báo lỗi thì tăng damping rồi làm lại cả lớp. Với damping, thuật toán tối thiểu sai số dưới $H$ đã cộng thêm, tức phạt nhẹ cả $\|\delta\|^2$.
- **Đầu vào luôn bằng 0** có hàng và cột 0 trong $H$. Trọng số của nó không ảnh hưởng gì, nên đặt về 0 để khỏi làm rộng lưới.
- **Lưới theo nhóm** được chọn khi nhóm bắt đầu, từ trọng số **đã cập nhật**, không phải từ trọng số gốc.
- **Cập nhật gộp.** Bài báo gộp cập nhật theo khối 128 cột để GPU nhân ma trận lớn thay vì sửa từng cột. Kết quả toán học không đổi, chỉ nhanh hơn.

:::question gptq-steps

## GPTQ được lợi bao nhiêu

Vì các chi phí cộng dồn chính xác, sai số đầu ra của một hàng là $\sum_j (e_j / U_{jj})^2$. Nếu $e_j$ phân phối đều trên $[-\Delta/2, \Delta/2]$, kỳ vọng của tổng đó là

$$\frac{\Delta^2}{12} \sum_j \frac{1}{U_{jj}^2}, \qquad \text{so với}\quad \frac{\Delta^2}{12}\sum_j H_{jj} \ \text{ của làm tròn gần nhất.}$$

$1/U_{jj}^2$ có nghĩa rõ ràng: đó là phần dư bình phương trung bình khi **hồi quy đầu vào $j$ theo các đầu vào đứng sau nó** (mục 4.1, bài 1). Đầu vào nào các đầu vào sau đoán được thì sai số của nó được chúng bù gần hết. Đầu vào nào không ai đoán được thì phần dư bằng chính $H_{jj}$, và GPTQ không làm gì hơn được.

Bảng dưới kiểm tra công thức trên một lớp tổng hợp: 64 đầu vào, 32 đầu ra, 4 bit theo hàng, hai đầu vào cách nhau $k$ vị trí có tương quan $\rho^k$. $H$ tính trên 4 096 token, sai số đo trên 4 096 token khác, trung bình 5 lần. Cột dự đoán chia công thức của GPTQ cho sai số **đo được** của làm tròn.

| $\rho$ | Sai số đầu ra GPTQ / làm tròn | Công thức dự đoán | Sai số trọng số GPTQ / làm tròn |
|---|---|---|---|
| 0 | 1,01 | 0,98 | 1,00 |
| 0,5 | 0,76 | 0,74 | 1,12 |
| 0,9 | 0,19 | 0,18 | 1,32 |
| 0,99 | 0,029 | 0,027 | 1,25 |

Không tương quan thì không lợi gì, còn thua 1 % vì $H$ ước lượng từ mẫu hữu hạn có tương quan giả. Tương quan 0,9 thì sai số đầu ra nhỏ đi năm lần **trong khi trọng số xa bản gốc hơn 32 %**. Ai chấm điểm một phương pháp quantization bằng $\|\hat W - W\|$ sẽ chọn nhầm.

GPTQ vẫn là thuật toán tham lam. Với 200 bài toán nhỏ (6 trọng số, 2 bit) có thể thử hết $4^6$ khả năng, GPTQ tìm ra nghiệm tối ưu ở 50 % số bài, làm tròn gần nhất ở 32 %. Trung vị sai số của GPTQ chỉ bằng 1,003 lần tối ưu, của làm tròn là 1,39 lần. Nhưng ở 9,5 % số bài, GPTQ lại **thua** làm tròn: mức gần nhất lúc này có thể đẩy trọng số sau vào chỗ khó, hoặc ra ngoài khoảng của lưới, nơi nó bị cắt.

:::question when-gptq-helps

## AWQ: chọn thang trước khi làm tròn

AWQ (Lin và cộng sự, 2024) bắt đầu từ một quan sát khác: các chiều đầu vào không quan trọng như nhau. Chỉ cần giữ lại ở FP16 1 % số cột trọng số có activation lớn nhất là đã cứu được phần lớn chất lượng. Nhưng lưu lẫn hai định dạng bất tiện cho phần cứng, nên họ bảo vệ các cột đó bằng cách khác: **nhân cột với $c_j > 1$ trước khi làm tròn, rồi chia lại sau**. Với OPT-6.7B ở INT3 nhóm 128, chỉ nhân 1 % số cột đó với 2 đã đưa perplexity từ 23,54 xuống 11,92 (FP16: 10,86); nhân với 4 thì lại lên 12,36.

Phép biến đổi này giống hệt SmoothQuant (bài 1): cột trọng số nhân với $c_j$, chiều đầu vào chia cho $c_j$. Chỉ mục đích khác: ở đó activation cũng bị quantize nên phải nhỏ lại, ở đây activation giữ nguyên BF16, và chỉ cần giảm sai số do làm tròn trọng số. Lúc phục vụ, phép chia cho $c_j$ được gộp vào lớp đứng trước: lớp chuẩn hóa, hay `up_proj` đối với `down_proj`. Vì vậy các lớp đọc cùng một đầu vào, như `q_proj`, `k_proj`, `v_proj`, phải dùng chung một $c$.

Vì sao nhân lên lại có ích? Sai số làm tròn của $c_j w_j$ vẫn cỡ $\Delta/\sqrt{12}$; chia cho $c_j$ thì còn $\Delta/(c_j\sqrt{12})$. Với các sai số độc lập, sai số đầu ra là

$$\frac{\Delta(c)^2}{12} \sum_j \frac{H_{jj}}{c_j^2}, \qquad \Delta(c) \propto \text{khoảng giá trị của } c_j w_j \text{ trong nhóm.}$$

Chừng nào $c_j w_j$ chưa vượt trọng số lớn nhất của nhóm, $\Delta$ không đổi và lợi ích là miễn phí. Vượt qua thì $\Delta$ tăng, và **mọi** cột khác trong nhóm trả giá.

**Tính tay.** Hai cột, activation có $H_{00} = 100$ và $H_{11} = 1$, trọng số lớn nhất của từng cột là 0,5 và 1. Đặt $c = (c_0, 1)$; $\Delta$ tỉ lệ với $\max(0{,}5\,c_0;\ 1)$. Sai số tỉ lệ với $\max(0{,}5\,c_0;\ 1)^2\,(100/c_0^2 + 1)$: bằng 101 ở $c_0 = 1$, 26 ở $c_0 = 2$, rồi 29 ở $c_0 = 4$ và 41 ở $c_0 = 8$. Điểm tốt nhất đúng là lúc cột thứ nhất vừa chạm trọng số lớn nhất của nhóm, cùng hình dạng với số đo của bài báo.

**Chọn $c$ thế nào?** AWQ tìm trên một tham số duy nhất: $c_j = m_j^{\,r}$, với $m_j$ là trung bình $|x_j|$ trên dữ liệu hiệu chỉnh, và thử 20 giá trị $r$ từ 0 tới gần 1, giữ giá trị có sai số đầu ra nhỏ nhất. $r = 0$ là làm tròn thường, nên trên chính dữ liệu hiệu chỉnh AWQ không bao giờ tệ hơn. (Bài báo gọi số mũ này là $\alpha$.)

Có thể đoán trước dạng của $c$. Gọi $x_j = \sqrt{H_{jj}}$ là độ lớn điển hình của đầu vào $j$ và $w_j$ là độ lớn của cột trọng số $j$. Trong công thức sai số ở trên, thay khoảng giá trị của $\Delta(c)$ bằng $\sqrt{\sum_j c_j^2 w_j^2}$ cho dễ tính; sai số khi đó tỉ lệ với vế trái của bất đẳng thức Cauchy–Schwarz

$$\Big(\sum_j \frac{x_j^2}{c_j^2}\Big)\Big(\sum_j c_j^2 w_j^2\Big) \ge \Big(\sum_j x_j w_j\Big)^2, \qquad \text{dấu bằng khi } \frac{x_j}{c_j} \propto c_j w_j, \text{ tức } c_j \propto \sqrt{x_j / w_j}.$$

Nghiệm này có **đúng dạng** hệ số SmoothQuant ở số mũ 0,5, và là dạng mà tùy chọn `duo_scaling` của `llm-compressor` 0.16.0 thử, cũng với nhiều số mũ. Nó chỉ là gợi ý: trong ví dụ trên nó cho $c_0/c_1 \approx 4{,}5$, trong khi tốt nhất là 2, vì $\Delta$ thật theo giá trị lớn nhất chứ không theo tổng bình phương. Đó là lý do vẫn phải tìm bằng phép thử.

:::question awq-scale-tradeoff

:::question method-traits

## Đo trên mô hình nhỏ

Các lớp được quantize lần lượt theo khối; đầu vào hiệu chỉnh của mỗi khối lấy từ mô hình đã quantize tới đó. Dữ liệu hiệu chỉnh là 64 đoạn 256 byte, lấy từ tập huấn luyện (tiếng Việt) hoặc từ mã nguồn Python của chính trang học này. Cột "bit thật" tính bước FP16 và điểm không. AWQ ở đây được chọn $c$ riêng cho từng lớp và chia lại ngay trên trọng số, tức dễ hơn điều kiện phục vụ thật.

| Lưới (bit thật) | Làm tròn | GPTQ, tiếng Việt | GPTQ, Python | AWQ, tiếng Việt | AWQ, Python |
|---|---|---|---|---|---|
| 4 bit, hàng (4,13) | +0,025 (+0,023…+0,026) | +0,014 (+0,013…+0,016) | +0,020 (+0,018…+0,021) | +0,024 (+0,022…+0,025) | +0,024 (+0,022…+0,025) |
| 3 bit, hàng (3,13) | +0,140 (+0,137…+0,143) | +0,071 (+0,068…+0,075) | +0,111 (+0,109…+0,114) | +0,138 (+0,130…+0,143) | +0,142 (+0,140…+0,143) |
| 3 bit, nhóm 8 (5,38) | +0,037 (+0,035…+0,038) | +0,021 (+0,019…+0,022) | +0,030 (+0,029…+0,031) | +0,037 (+0,033…+0,040) | +0,033 (+0,030…+0,037) |
| 2 bit, hàng (2,12) | +1,361 (+1,319…+1,389) | +0,680 (+0,658…+0,710) | +1,202 (+1,180…+1,219) | +1,324 (+1,268…+1,375) | +1,405 (+1,336…+1,500) |
| 2 bit, nhóm 8 (4,25) | +0,268 (+0,250…+0,285) | +0,142 (+0,135…+0,148) | +0,233 (+0,227…+0,242) | +0,252 (+0,242…+0,257) | +0,266 (+0,256…+0,276) |

**GPTQ bớt khoảng một nửa phần loss tăng thêm** ở mọi dòng, với cả ba seed. Đầu vào của các lớp này tương quan với nhau đủ để có cái mà bù. So theo bit thật, GPTQ 3 bit theo hàng (3,13 bit) mất 0,071, còn làm tròn 4 bit theo hàng (4,13 bit) mất 0,025: thuật toán tốt không thay được một bit.

**Dữ liệu hiệu chỉnh sai miền làm GPTQ mất 50–77 % phần lợi**, tùy lưới. Hiệu chỉnh bằng mã Python rồi đo trên tiếng Việt, GPTQ 3 bit theo hàng chỉ đưa phần loss tăng thêm từ 0,140 xuống 0,111, thay vì 0,071. Lời giải thích hợp lý là GPTQ dùng toàn bộ tương quan trong $H$, mà các chiều tương quan với nhau khi đọc mã khác với khi đọc văn xuôi; bài không kiểm tra riêng nguyên nhân này.

**AWQ gần như không giúp ở đây.** Với dữ liệu tiếng Việt, trung bình nó chỉ bớt 0,7–6 % phần loss tăng thêm, và ở 3 bit có seed còn tệ hơn làm tròn thường. Với mã Python, chênh lệch đổi dấu tùy lưới, từ bớt 12 % tới thêm 3 %. Lợi ích đã gần bằng 0 thì hai cột này không cho biết AWQ nhạy với miền dữ liệu tới đâu. Kết quả hợp với lý thuyết ở trên: sau RMSNorm, chiều lớn nhất của mô hình nhỏ chỉ gấp 1,3–2,3 lần chiều trung vị (ở đầu vào `down_proj` là 2,6–4,9 lần), nên ít cột đáng bảo vệ.

Để thử cách giải thích, dùng lại phép **dựng nhân tạo** của bài 1: nhân hai chiều với $c$ sau mỗi RMSNorm và chia cột trọng số cho $c$, hàm số không đổi. Lưới 4 bit theo hàng:

| $c$ | Làm tròn | GPTQ | AWQ | Số mũ $r$ trung bình của AWQ |
|---|---|---|---|---|
| 1 | +0,025 (+0,023…+0,026) | +0,014 (+0,013…+0,016) | +0,024 (+0,022…+0,025) | 0,27 |
| 10 | +0,046 (+0,042…+0,050) | +0,021 (+0,020…+0,022) | +0,025 (+0,024…+0,025) | 0,63 |
| 30 | +0,062 (+0,056…+0,072) | +0,029 (+0,026…+0,033) | +0,024 (+0,023…+0,024) | 0,70 |
| 100 | +0,062 (+0,056…+0,072) | +0,036 (+0,031…+0,040) | +0,024 (+0,023…+0,025) | 0,72 |

Giờ thì có việc cho AWQ. Các cột bị chia nhỏ rơi xuống dưới một bước và biến mất khi làm tròn thường (từ $c = 30$, kết quả không đổi nữa vì chúng đã là 0). AWQ chọn số mũ lớn hơn hẳn, kéo chúng về, và giữ loss ở mức ban đầu. GPTQ cũng cứu được một phần: khi một cột bị ép về 0, các cột tương quan bù thay.

**Mô hình lớn thì sao?** Đừng suy từ hai bảng trên rằng AWQ vô ích. Mô hình lớn có ngoại lai thật (bài 1), và số đo của chính bài báo AWQ cho Llama-2-7B ở INT3 nhóm 128 là: perplexity WikiText-2 5,47 ở FP16; 6,66 khi làm tròn; 6,43 với GPTQ; 6,24 với AWQ. Ở INT4 nhóm 128, cả ba cách chỉ còn 5,73, 5,69 và 5,60. Với OPT-6.7B ở INT3, khi hiệu chỉnh sai miền, perplexity của AWQ tăng 0,5–0,6, của GPTQ tăng 2,3–4,9. Mô hình nhỏ của bài xác nhận được phần nhạy với dữ liệu hiệu chỉnh của GPTQ, không xác nhận được lợi ích của AWQ.

## Chọn gì khi phục vụ

Trọng số sau GPTQ hay AWQ vẫn là mã 4 bit cộng bước, cùng định dạng, cùng kernel, cùng số byte. Hai phương pháp chỉ khác ở **giá trị** của mã, nên chi phí lúc phục vụ như nhau, và bảng của bài 1 về bước decode dùng được cho cả hai. Lựa chọn vì vậy chỉ dựa trên chất lượng:

- Bắt đầu từ INT4 nhóm 128 hay 32. Ở đó các phương pháp gần nhau, và làm tròn thường là mốc bắt buộc phải so.
- Hiệu chỉnh bằng văn bản giống thứ mô hình sẽ gặp, kể cả chat template và ngôn ngữ. Vài trăm đoạn là đủ để thử: GPTQ dùng 128 đoạn 2 048 token.
- Khi không biết trước miền sử dụng, AWQ an toàn hơn vì nó chỉ dùng độ lớn trung bình của từng chiều. Bằng chứng là số đo OPT-6.7B ở trên, không phải mô hình nhỏ của bài.
- Nếu gộp LoRA thì gộp **trước** khi quantize; gộp sau thì tổng lại phải làm tròn (mục 9.2, bài 2).

Và một mô hình đã quantize là **một mô hình mới**. Loss trung bình tăng ít không có nghĩa là mọi tác vụ đều giữ nguyên; nó phải qua cổng phát hành của mục 12.1, bài 2, đo trên từng nhóm dữ liệu, so với bản BF16 đang chạy.

:::question calibration-shift

## Bài tập

Phần cần viết trong `calibrated.py`, bằng PyTorch float64:

- `gram_matrix`, `output_error`: $H$ cộng dồn qua từng batch và sai số đầu ra.
- `fit_row_grid`, `round_to_grid`, `round_groups`: lưới bất đối xứng theo hàng và mốc làm tròn thường.
- `obs_step`: một bước optimal brain surgeon.
- `gptq`: thuật toán đầy đủ, gồm cả damping, đầu vào chết, phân tích Cholesky và lưới theo nhóm.
- `awq_search`: tìm số mũ $r$ trên dữ liệu hiệu chỉnh.

Test kiểm tra `obs_step` với nghiệm giải trực tiếp trên các trọng số tự do, `gptq` với bản làm đúng định nghĩa (nghịch đảo $H_\mathcal{J}$ ở từng bước), và sai số dự đoán $\sum_j (e_j/U_{jj})^2$ với sai số thật dưới $H$ đã cộng damping. $H$ chéo phải cho đúng làm tròn thường, và GPTQ không được tốt hơn nghiệm tìm bằng cách thử hết. AWQ được so với một phép tìm viết thẳng ra; khi hai số mũ bằng nhau, chọn số nhỏ hơn.

:::exercise gptq-awq

## Tóm tắt

- Sai số cần giảm là $\delta^\top H\delta$ của đầu ra; làm tròn gần nhất chỉ chắc chắn tối ưu khi $H$ là ma trận chéo.
- Một bước OBS dịch các trọng số tự do theo cột của $H^{-1}$ và tốn $e_j^2/[H^{-1}]_{jj}$; GPTQ là dãy các bước đó, đọc từ một phân tích Cholesky.
- GPTQ lợi khi đầu vào tương quan và dữ liệu hiệu chỉnh đúng miền; AWQ lợi khi vài chiều đầu vào lớn hơn hẳn các chiều khác.
- Trên mô hình nhỏ, GPTQ bớt khoảng nửa phần loss tăng thêm còn AWQ bớt rất ít, cho tới khi dựng chiều ngoại lai; bằng chứng cho AWQ ở mô hình lớn là của bài báo.
- Mô hình đã quantize là mô hình mới và phải qua cổng phát hành. Bài 3 chuyển sang thứ không thể hiệu chỉnh trước: KV cache.
