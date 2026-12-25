# Kiểm định giả thuyết và so sánh mô hình

Bài trước đặt thanh sai số cho một con số. Bài này trả lời câu hỏi mà mọi thí nghiệm đều dẫn tới: mô hình mới có **thật sự** tốt hơn không, hay chênh lệch chỉ là nhiễu? Kiểm định giả thuyết là một quy trình ra quyết định có kiểm soát tỉ lệ sai. Dùng đúng, nó ngăn ta công bố những cải tiến không có thật; dùng sai (nhìn trộm, so hai mươi task rồi báo task đẹp nhất, đọc p-value như xác suất), nó cho ra những kết luận nghe rất khoa học mà sai.

## Khung của một kiểm định

Bốn bước:

1. **Giả thuyết không** $H_0$: không có gì xảy ra. Ví dụ: hai mô hình có cùng accuracy trên quần thể câu hỏi.
2. **Thống kê kiểm định**: một con số đo mức lệch khỏi $H_0$, ví dụ hiệu accuracy, hay số câu chỉ một mô hình làm đúng.
3. **Phân phối dưới $H_0$**: nếu $H_0$ đúng thì thống kê đó phân phối ra sao. Có được bằng công thức (t, nhị thức, chuẩn) hay bằng mô phỏng (hoán vị).
4. **p-value**: xác suất, **giả sử $H_0$ đúng**, nhận được một thống kê ít nhất cực đoan như giá trị quan sát. Nếu $p < \alpha$ (thường 0,05), bác bỏ $H_0$.

Ví dụ trọn vẹn. Hai mô hình chạy trên cùng 100 câu: 40 câu cả hai đúng, 15 câu cả hai sai, 30 câu chỉ A đúng, 15 câu chỉ B đúng. Những câu cả hai cùng đúng hay cùng sai không nói gì về việc ai giỏi hơn; chỉ 45 câu **bất đồng** mang thông tin. Dưới $H_0$, mỗi câu bất đồng nghiêng về A hay B với xác suất như nhau, nên số câu nghiêng về B theo phân phối nhị thức $\text{Bin}(45, 1/2)$. Quan sát 15 (hay cực đoan hơn, theo cả hai phía): $p = 2 \cdot P(\text{Bin}(45, 1/2) \le 15) = 0{,}036$. Đây là **kiểm định McNemar chính xác**. Với $\alpha = 0{,}05$, bác bỏ $H_0$: A tốt hơn B trên loại câu hỏi này.

:::question mcnemar-counts

## p-value không phải là gì

p-value là một trong những con số bị hiểu sai nhiều nhất trong khoa học. Nó **không** phải:

- **Xác suất $H_0$ đúng.** $p = 0{,}036$ không có nghĩa "3,6 % khả năng hai mô hình như nhau". p-value tính **giả sử** $H_0$ đúng; muốn có xác suất của $H_0$ cần một phân phối tiên nghiệm và quy tắc Bayes.
- **Độ lớn của hiệu ứng.** Với một triệu câu hỏi mỗi bên, 70,0 % so với 70,2 % cho $z = 3{,}1$, $p = 0{,}002$: rất "có ý nghĩa", nhưng hai phần mười điểm có đáng để đổi mô hình không là câu hỏi khác. Luôn báo hiệu ứng kèm khoảng tin cậy, không chỉ p.
- **Bằng chứng cho $H_0$ khi $p > 0{,}05$.** Không bác bỏ được nghĩa là dữ liệu không đủ để phân biệt, không có nghĩa là hai mô hình như nhau. Với 200 câu hỏi, gần như mọi khác biệt dưới 10 điểm đều "không có ý nghĩa".
- **Xác suất lặp lại được kết quả.** Một kết quả $p = 0{,}04$ khi lặp lại thí nghiệm có thể dễ dàng cho $p = 0{,}3$.

Một tính chất hữu ích: khi $H_0$ đúng, p-value phân phối **đều** trên $[0, 1]$. Mô phỏng 200 000 lần hai mô hình cùng accuracy 70 %: 5,05 % số p-value dưới 0,05, 50,8 % dưới 0,5. Đó là định nghĩa của "kiểm soát lỗi loại I ở mức 5 %", và cũng là cách kiểm tra một kiểm định tự viết: chạy nó trên dữ liệu không có hiệu ứng, tỉ lệ $p < 0{,}05$ phải gần 5 %.

:::question pvalue-meaning

## Lỗi loại I, lỗi loại II và power

| | $H_0$ đúng (không có khác biệt) | $H_0$ sai (có khác biệt) |
|---|---|---|
| Bác bỏ $H_0$ | **Lỗi loại I** (dương tính giả), xác suất $\alpha$ | Đúng; xác suất này là **power** $1 - \beta$ |
| Không bác bỏ | Đúng | **Lỗi loại II** (âm tính giả), xác suất $\beta$ |

$\alpha$ do ta chọn. Power thì phụ thuộc vào bốn thứ: độ lớn hiệu ứng thật, cỡ mẫu, phương sai, và $\alpha$. Thiết kế thí nghiệm là chọn cỡ mẫu **trước** khi chạy, để power đủ lớn (thường 80 %) cho hiệu ứng nhỏ nhất mà ta quan tâm. Với hai tỉ lệ độc lập $p_1, p_2$, kiểm định z hai phía:

$$n \text{ mỗi bên} = \frac{(z_{1-\alpha/2} + z_{1-\beta})^2\,\big(p_1(1-p_1) + p_2(1-p_2)\big)}{(p_2 - p_1)^2}$$

Với $\alpha = 0{,}05$ ($z_{0{,}975} = 1{,}95996$) và power 80 % ($z_{0{,}8} = 0{,}84162$), tính bằng `stats.norm.ppf` rồi làm tròn lên (dùng 1,96 và 0,84 làm tròn sẵn thì lệch vài câu):

| Accuracy A → B | 70 % → 80 % | 70 % → 75 % | 70 % → 72 % | 70 % → 72 %, $\alpha = 0{,}01$ |
|---|---|---|---|---|
| Số câu mỗi mô hình | 291 | 1 248 | 8 077 | 12 018 |

Hiệu ứng nhỏ đi một nửa thì cỡ mẫu gấp bốn. Đọc ngược lại: với 1 000 câu mỗi bên quanh 70 %, khác biệt nhỏ nhất phát hiện được với power 80 % là khoảng 5,6 điểm; với 500 câu là 7,8 điểm. Phần lớn các "cải tiến 1–2 điểm" báo cáo trên benchmark vài trăm câu nằm dưới ngưỡng này. So sánh cặp (bài 1) giảm phương sai nên cần ít câu hơn công thức độc lập ở trên, nhưng bao nhiêu thì tùy mức tương quan giữa hai mô hình.

Thí nghiệm thiếu power không chỉ hay bỏ sót. Khi nó **có** kết quả có ý nghĩa, kết quả đó bị phóng đại: mô phỏng khác biệt thật 2 điểm với 1 000 câu mỗi bên, power chỉ 16,7 %, và trong những lần đạt $p < 0{,}05$ theo đúng chiều, hiệu ước lượng trung bình là **5,0 điểm**, gấp 2,5 lần thật. Khoảng 1 % số kết quả có ý nghĩa còn sai cả dấu. Đó là "lời nguyền người thắng" (winner's curse): lọc theo ý nghĩa thống kê là chọn những lần nhiễu tình cờ cùng chiều với hiệu ứng.

:::question sample-size-order

## Chọn kiểm định

**Kiểm định hoán vị** (permutation test) dựa trên một ý rất trực tiếp: nếu $H_0$ đúng thì nhãn "A" và "B" có thể hoán đổi mà không đổi gì. Với dữ liệu cặp, đổi nhãn trong một cặp là đổi dấu hiệu $d_i = b_i - a_i$. Đổi dấu ngẫu nhiên rất nhiều lần, đếm tỉ lệ số lần $|\bar d|$ sau khi đổi lớn hơn hay bằng $|\bar d|$ quan sát: đó là p-value. Với $n$ nhỏ có thể liệt kê đủ $2^n$ cách đổi (kiểm định chính xác); với $n$ lớn thì lấy mẫu $B$ cách và dùng

$$p = \frac{1 + \#\{\text{lần đổi cực đoan}\}}{1 + B}$$

Cộng 1 vào tử và mẫu (tính cả chính cách gán quan sát được) bảo đảm p không bao giờ bằng 0 và kiểm định giữ đúng mức $\alpha$. Kiểm định hoán vị không giả định phân phối nào, dùng được cho mọi thống kê (hiệu median, hiệu F1, hiệu BLEU), và đổi dấu trên cả ma trận $(B, n)$ là một phép nhân NumPy.

Các kiểm định có công thức, khi giả định của chúng đúng:

- **McNemar**: kết quả đúng/sai **cặp** (hai mô hình trên cùng câu hỏi). Chỉ dùng các câu bất đồng. Bản chính xác dựa trên nhị thức như ví dụ trên; bản xấp xỉ chi-bình phương $(|n_A - n_B| - 1)^2/(n_A + n_B)$, với $n_A, n_B$ là số câu chỉ A đúng và chỉ B đúng, cho thống kê 4,36 và $p = 0{,}037$ với cùng dữ liệu.
- **t-test cặp**: hiệu số liên tục trên cùng đơn vị (điểm từng câu, thời gian trên cùng input). Là khoảng t của bài 1 áp dụng cho các hiệu.
- **Welch t-test**: trung bình của hai nhóm **độc lập** có phương sai khác nhau. Student t-test cổ điển giả định hai phương sai bằng nhau và sai lệch khi giả định đó sai, nhất là khi hai nhóm khác cỡ; Welch là lựa chọn mặc định an toàn (`scipy.stats.ttest_ind(x, y, equal_var=False)`).
- **Mann–Whitney U**: hai nhóm độc lập, dựa trên thứ hạng; bền với đuôi dày và giá trị ngoại lai. Nó kiểm định một giá trị từ nhóm này có xu hướng lớn hơn giá trị từ nhóm kia hay không, **không** phải kiểm định hai median bằng nhau. Mô phỏng 5 000 thí nghiệm, mỗi nhóm 30 giá trị log-normal$(\cdot, 1)$ lệch nhau 0,4 trên thang log: Welch phát hiện được khác biệt 21 % số lần, Mann–Whitney 31 %; đuôi dày làm t-test mất power.

Nguyên tắc chung: dữ liệu ghép cặp thì dùng kiểm định cặp. Bỏ qua việc ghép cặp không sai về mức $\alpha$, nhưng bỏ phí power (bài 1: trên cùng dữ liệu, power 31 % so với 8 %).

:::question test-choice

## So sánh nhiều lần

Mô hình mới được so với mô hình cũ trên 20 task. Dù không task nào thật sự khác, xác suất có ít nhất một task đạt $p < 0{,}05$ là $1 - 0{,}95^{20} = 64\%$. Báo cáo "cải thiện có ý nghĩa trên task X" mà không nói đã thử 20 task là đang báo nhiễu.

Hai cách đặt mục tiêu:

- **FWER** (family-wise error rate): xác suất có **ít nhất một** dương tính giả trong cả họ kiểm định. **Bonferroni**: so mỗi p với $\alpha/m$, hay nhân p với $m$. Đơn giản, đúng với mọi cấu trúc phụ thuộc, nhưng bảo thủ. **Holm** (step-down) luôn bác bỏ ít nhất bằng Bonferroni và vẫn kiểm soát FWER: sắp p tăng dần, p thứ $k$ (từ 1) nhân với $m - k + 1$, rồi lấy giá trị lớn nhất tích lũy để các p hiệu chỉnh không giảm.
- **FDR** (false discovery rate): tỉ lệ kỳ vọng của dương tính giả **trong số những gì được bác bỏ**. Hợp với khi thử nhiều và chấp nhận một phần nhỏ phát hiện sai, ví dụ sàng lọc task nào đáng xem kỹ. **Benjamini–Hochberg** (BH): p thứ $k$ nhân với $m/k$, rồi lấy giá trị nhỏ nhất tích lũy từ cuối danh sách. Đúng khi các kiểm định độc lập hay phụ thuộc dương.

Tám task với p-value thô 0,001; 0,008; 0,012; 0,030; 0,041; 0,20; 0,35; 0,62:

| p thô | 0,001 | 0,008 | 0,012 | 0,030 | 0,041 | 0,20 | 0,35 | 0,62 |
|---|---|---|---|---|---|---|---|---|
| Bonferroni | 0,008 | 0,064 | 0,096 | 0,24 | 0,33 | 1 | 1 | 1 |
| Holm | 0,008 | 0,056 | 0,072 | 0,15 | 0,16 | 0,60 | 0,70 | 0,70 |
| BH | 0,008 | 0,032 | 0,032 | 0,060 | 0,066 | 0,27 | 0,40 | 0,62 |

Ở mức 0,05: không hiệu chỉnh thì 5 task "có ý nghĩa", Bonferroni và Holm còn 1, BH còn 3. `scipy.stats.false_discovery_control(p)` tính BH.

:::question family-error

## Nhìn trộm và các cách tự lừa mình

**Nhìn trộm** (peeking, optional stopping): chạy đánh giá, xem p-value sau mỗi 100 câu, dừng ngay khi $p < 0{,}05$. Mỗi lần nhìn là một cơ hội nữa để nhiễu vượt ngưỡng. Mô phỏng hai mô hình **giống hệt nhau**, nhìn 10 lần (sau 100, 200, …, 1 000 câu): **19,5 %** số thí nghiệm "tìm thấy" khác biệt, gần gấp bốn mức 5 % đã hứa. Nếu thật sự cần dừng sớm, dùng phương pháp tuần tự được thiết kế cho việc đó (phân bổ $\alpha$ qua các lần nhìn như O'Brien–Fleming, hay các kiểm định "luôn hợp lệ"; mục 12.1, bài 2 dẫn ra một luật như vậy), không dùng p-value cố định cỡ mẫu.

Những biến thể khác của cùng một lỗi, chọn sau khi đã nhìn thấy dữ liệu:

- Thử nhiều prompt, nhiều cách chấm điểm, nhiều tập con, rồi báo cách cho kết quả đẹp nhất.
- Chọn seed, checkpoint hay siêu tham số tốt nhất **trên tập test** rồi báo con số trên chính tập đó (module 2.3: lấy cái tốt nhất trong nhiều lựa chọn có nhiễu là đã chọn cả may mắn).
- Bỏ "câu hỏi lỗi" sau khi biết chúng làm mô hình mới thua.

Cách phòng: **viết kế hoạch phân tích trước** (chỉ số, tập dữ liệu, kiểm định, cỡ mẫu, hiệu ứng nhỏ nhất đáng quan tâm), giữ một tập xác nhận chỉ dùng một lần, và báo **mọi** so sánh đã thử.

:::question peeking

## Ý nghĩa thống kê và ý nghĩa thực tế

Một quyết định tốt cần cả hai. Trước thí nghiệm, quyết định khác biệt nhỏ nhất **đáng hành động** (ví dụ 2 điểm accuracy, hay 5 % độ trễ), rồi chọn cỡ mẫu để thấy được nó. Sau thí nghiệm, đọc khoảng tin cậy của hiệu chứ không chỉ p: "B − A = +3,1 điểm, 95 % CI +1,2 đến +5,0" nói được cả "có thật" lẫn "lớn tới đâu"; "+0,3 điểm, CI −0,4 đến +1,0" nói rằng nếu có khác biệt thì nó nhỏ. Lặp lại với $n$ lớn hơn có thể làm khác biệt đó thành "có ý nghĩa", nhưng nó vẫn nhỏ.

## Bài tập

Bài tập cài đặt bộ công cụ so sánh mô hình:

- `paired_permutation_test`: kiểm định đổi dấu vector hóa trên ma trận $(B, n)$. Test so với kiểm định chính xác liệt kê đủ $2^{10}$ cách đổi, kiểm tra $p$ không bao giờ bằng 0, và chạy 400 thí nghiệm không có hiệu ứng: tỉ lệ $p < 0{,}05$ phải nằm giữa 2 % và 8 %.
- `mcnemar_exact`: test so với `scipy.stats.binomtest`, và kiểm tra rằng thêm hàng trăm câu mà hai mô hình đồng ý không đổi kết quả.
- `holm` và `benjamini_hochberg`: p-value hiệu chỉnh theo đúng thứ tự đầu vào. Test dùng bảng tám task ở trên, các đầu vào ngẫu nhiên có giá trị trùng, và so BH với `scipy.stats.false_discovery_control`.
- `samples_needed`: cỡ mẫu theo công thức trên. Test mô phỏng 20 000 thí nghiệm với cỡ mẫu bạn tính: power đo được phải gần 80 %.

:::exercise model-comparison

## Tóm tắt

- p-value được tính với giả sử $H_0$ đúng, nên không cho biết $H_0$ có đúng không hay hiệu ứng lớn tới đâu. Báo hiệu ứng kèm khoảng tin cậy.
- Chọn cỡ mẫu trước khi chạy, theo hiệu ứng nhỏ nhất đáng quan tâm: hiệu ứng nhỏ đi một nửa thì cần gấp bốn số câu. Thiếu power thì vừa bỏ sót, vừa phóng đại những gì tìm thấy.
- Dữ liệu ghép cặp thì dùng kiểm định cặp; kiểm định hoán vị dùng được cho mọi thống kê.
- So nhiều task thì hiệu chỉnh: Holm khi không chấp nhận dương tính giả nào, Benjamini–Hochberg khi sàng lọc.
- p-value cỡ mẫu cố định không cho phép dừng giữa chừng; mục 12.1, bài 2 dẫn ra một luật tuần tự.
