# Metric cho phân loại, hồi quy và đánh giá LLM

Bài 1 trả lời câu hỏi đo **ở đâu**: trên dữ liệu nào để con số trung thực. Bài này trả lời câu hỏi đo **cái gì**. Một metric là một câu hỏi cụ thể về mô hình, và chọn sai metric thì trả lời đúng một câu hỏi sai: bộ lọc nội dung độc hại đạt 95 % accuracy mà không bắt được câu độc hại nào, hai mô hình cùng AUC mà một cái vô dụng trên lớp hiếm, một mô hình xếp hạng đúng nhưng xác suất sai gấp đôi.

Bài đi từ ma trận nhầm lẫn tới precision, recall và F1, chọn ngưỡng theo chi phí, ROC và PR, hiệu chuẩn, metric hồi quy, rồi những metric riêng của đánh giá LLM: exact match, pass@k và LLM-as-judge.

## Ma trận nhầm lẫn và accuracy

Với bài toán hai lớp, mọi dự đoán rơi vào một trong bốn ô của **ma trận nhầm lẫn** (confusion matrix): dương thật (TP), âm giả (FN, bỏ sót), dương giả (FP, báo nhầm), âm thật (TN). Quy ước trong bài: hàng là lớp thật, cột là lớp dự đoán. Mọi metric phân loại có ngưỡng là một hàm của bốn số này.

**Accuracy** $= (TP + TN)/n$ trả lời câu "bao nhiêu phần trăm dự đoán đúng", và hỏng ngay khi các lớp mất cân bằng. Ví dụ tính tay: 1 000 tin nhắn, 50 tin độc hại. Bộ "phân loại" luôn trả lời "không độc hại" đạt 950/1 000 = **95 %**. Một bộ phân loại thật bắt được 40 trong 50 tin độc hại và báo nhầm 60 tin bình thường (TP = 40, FN = 10, FP = 60, TN = 890) chỉ đạt 930/1 000 = **93 %**: thấp hơn bộ không làm gì, dù nó là bộ duy nhất có ích. Với lớp hiếm, accuracy chủ yếu đo tỉ lệ lớp.

## Precision, recall, F1

Hai câu hỏi đúng cho lớp dương:

- **Precision** $= TP/(TP + FP)$: trong những cái mô hình gắn cờ, bao nhiêu phần đúng. Ví dụ trên: 40/100 = 0,40.
- **Recall** $= TP/(TP + FN)$ (còn gọi là sensitivity, true positive rate): trong những cái thật sự dương, mô hình bắt được bao nhiêu. Ví dụ trên: 40/50 = 0,80.

**F1** là trung bình điều hòa của hai số: $F_1 = 2PR/(P + R) = 2 \cdot 0{,}4 \cdot 0{,}8 / 1{,}2 = 0{,}533$. Trung bình điều hòa bị kéo về số nhỏ hơn, nên F1 cao đòi hỏi cả hai cao; $F_\beta$ tổng quát hóa với $\beta > 1$ coi trọng recall hơn. Khi mẫu số bằng 0 (mô hình không gắn cờ gì), quy ước thường gặp là đặt precision bằng 0, và các thư viện cảnh báo.

**Nhiều lớp.** Tính precision, recall, F1 cho từng lớp (coi lớp đó là dương, mọi lớp khác là âm), rồi gộp theo một trong ba cách, mỗi cách trả lời một câu hỏi khác:

- **Macro**: trung bình thường của các giá trị theo lớp. Mỗi lớp nặng như nhau, nên lớp hiếm làm tệ thì macro tụt rõ. Macro-F1 là trung bình của các F1 theo lớp, **không** phải F1 của precision và recall đã lấy trung bình; hai con số khác nhau.
- **Weighted**: trung bình có trọng số theo số mẫu thật của mỗi lớp. Gần với accuracy, ít nhạy với lớp hiếm.
- **Micro**: cộng TP, FP, FN của mọi lớp rồi mới tính. Với bài toán mỗi mẫu đúng một nhãn, micro precision = micro recall = micro F1 = accuracy.

Ví dụ: ba lớp, 100 mẫu, ma trận (hàng thật, cột dự đoán) $\begin{pmatrix} 50 & 3 & 2 \\ 10 & 20 & 0 \\ 5 & 5 & 5 \end{pmatrix}$. F1 theo lớp là 0,833; 0,690; 0,455 (lớp 3 chỉ có recall 5/15). Macro-F1 = 0,659, weighted-F1 = 0,733, micro-F1 = accuracy = 0,75. Báo "F1 = 0,75" mà không nói cách gộp là che mất lớp 3.

:::question imbalance-metrics

## Chọn ngưỡng theo chi phí

Bộ phân loại xác suất cho $p = P(y = 1 \mid x)$; quyết định cần một ngưỡng $t$. Nếu báo nhầm tốn $c_{FP}$ và bỏ sót tốn $c_{FN}$, gắn cờ một mẫu có chi phí kỳ vọng $(1 - p)\,c_{FP}$, bỏ qua nó có chi phí kỳ vọng $p\,c_{FN}$. Gắn cờ khi cái đầu nhỏ hơn:

$$p > t^* = \frac{c_{FP}}{c_{FP} + c_{FN}}.$$

Với $c_{FP} = c_{FN}$, $t^* = 0{,}5$; với bỏ sót đắt gấp 10 lần, $t^* = 1/11 \approx 0{,}091$. Công thức chỉ đúng khi $p$ **được hiệu chuẩn** (mục sau); nếu đã lấy mẫu lại lớp dương $k$ lần khi huấn luyện, trừ $\log k$ khỏi hệ số chặn trước (mục 4.1, bài 2). Nếu không hiệu chuẩn được, chọn ngưỡng bằng cách quét trên validation và tính tổng chi phí. Mô phỏng 100 000 mẫu với xác suất đã hiệu chuẩn, tỉ lệ dương 13,8 %, $c_{FN} = 10$, $c_{FP} = 1$:

| ngưỡng | chi phí trên 1 000 mẫu | recall | precision | tỉ lệ bị gắn cờ |
|---|---|---|---|---|
| 0,5 | 1 097 | 21,8 % | 64,3 % | 4,7 % |
| 0,091 | 537 | 85,0 % | 26,3 % | 44,7 % |

Ngưỡng tốt nhất tìm bằng quét trên chính dữ liệu đó là 0,077, gần $t^*$. Giữ 0,5 mặc định làm chi phí gấp đôi. Đây là cách đặt ngưỡng cho bộ lọc an toàn, bộ phát hiện prompt injection, hay quyết định chuyển một câu hỏi sang người trả lời: hỏi chi phí của hai loại sai trước, rồi suy ra ngưỡng.

:::question cost-threshold

## ROC và AUC

Quét ngưỡng $t$ từ $+\infty$ xuống, mỗi ngưỡng cho một điểm (FPR, TPR) với FPR $= FP/(FP + TN)$ và TPR = recall. Nối các điểm được **đường ROC**, đi từ (0, 0) (không gắn cờ gì) tới (1, 1) (gắn cờ tất cả). Các ngưỡng cần xét là các giá trị điểm số khác nhau, và các mẫu bằng điểm nhau phải đổi phía **cùng lúc**: không có ngưỡng nào tách được chúng.

**AUC** (diện tích dưới đường ROC) có một nghĩa trực tiếp: xác suất một mẫu dương chọn ngẫu nhiên có điểm cao hơn một mẫu âm chọn ngẫu nhiên, với hòa tính nửa:

$$\text{AUC} = P(s^+ > s^-) + \tfrac{1}{2} P(s^+ = s^-).$$

Đó là thống kê Mann–Whitney, tính được trong $O(n \log n)$ bằng hạng: xếp mọi điểm số tăng dần, các giá trị bằng nhau nhận **hạng trung bình** của các vị trí chúng chiếm, rồi

$$\text{AUC} = \frac{\sum_{i:\,y_i = 1} r_i - n_1(n_1 + 1)/2}{n_1 n_0}.$$

Ví dụ tính tay: dương có điểm 0,8 và 0,4, âm có 0,4 và 0,1. Bốn cặp dương–âm: 0,8 thắng cả hai, 0,4 hòa với 0,4 và thắng 0,1, nên AUC $= (1 + 1 + 0{,}5 + 1)/4 = 0{,}875$. Qua hạng: điểm 0,1; 0,4; 0,4; 0,8 nhận hạng 1; 2,5; 2,5; 4, tổng hạng dương $4 + 2{,}5 = 6{,}5$, và $(6{,}5 - 3)/4 = 0{,}875$. Xếp hạng không có hòa (cắt hòa theo thứ tự xuất hiện) sẽ cho 0,75 hay 1 tùy thứ tự dữ liệu.

AUC chỉ phụ thuộc thứ tự, nên không đổi dưới mọi phép biến đổi đơn điệu của điểm số và không nói gì về hiệu chuẩn. Nó cũng gần như không phụ thuộc tỉ lệ lớp, và đó vừa là ưu điểm vừa là chỗ nguy hiểm.

Với nhiều lớp, AUC được gộp theo một trong hai cách: một-chọi-phần-còn-lại (one-vs-rest: mỗi lớp là dương, mọi lớp khác là âm, rồi lấy trung bình macro hay weighted) hoặc một-chọi-một (one-vs-one: trung bình AUC trên mọi cặp lớp, Hand và Till, 2001). Hai cách cho hai con số khác nhau, nên báo cáo phải ghi rõ cách nào.

:::question auc-ties

## Đường PR và average precision

Khi lớp dương hiếm, câu hỏi thực tế là "trong những cái gắn cờ, bao nhiêu cái đúng", tức precision, và precision phụ thuộc mạnh vào tỉ lệ lớp. **Đường PR** vẽ precision theo recall khi quét ngưỡng; **average precision** (AP) tóm tắt nó:

$$\text{AP} = \sum_t (R_t - R_{t-1})\, P_t,$$

tổng trên các ngưỡng (các điểm số khác nhau, giảm dần), $R_0 = 0$. Đây là định nghĩa của scikit-learn, không nội suy; diện tích hình thang dưới đường PR thì lạc quan vì precision không tuyến tính giữa hai điểm. Ví dụ tính tay: điểm 0,9 (dương), 0,8 (âm), 0,7 (dương), 0,1 (âm). Ở ngưỡng 0,9: $P = 1$, $R = 0{,}5$; ở ngưỡng 0,7: $P = 2/3$, $R = 1$. AP $= 0{,}5 \cdot 1 + 0{,}5 \cdot 2/3 = 0{,}833$. Điểm số ngẫu nhiên cho AP xấp xỉ tỉ lệ dương, không phải 0,5.

Cùng một bộ phân loại (điểm số của lớp dương dịch 1,5 độ lệch chuẩn so với lớp âm), đo trên 200 000 mẫu với tỉ lệ dương khác nhau:

| tỉ lệ dương | AUC | AP |
|---|---|---|
| 50 % | 0,855 | 0,854 |
| 10 % | 0,854 | 0,477 |
| 1 % | 0,858 | 0,114 |

AUC không đổi; AP rơi từ 0,85 xuống 0,11. Ở tỉ lệ 1 %, AUC 0,86 nghe ổn, nhưng ở ngưỡng bắt được một nửa số dương, precision chỉ khoảng 7 %: hơn 9 trong 10 lần gắn cờ là nhầm. Với lớp hiếm (phát hiện jailbreak, tài liệu chất lượng cao trong dữ liệu web, lỗi hiếm trong log), báo AP hay precision ở recall cần thiết, không chỉ AUC.

:::question ap-hand

## Hiệu chuẩn

Một mô hình **được hiệu chuẩn** (calibrated) khi trong những lần nó nói "70 %", sự kiện xảy ra khoảng 70 % số lần. Thứ tự đúng (AUC cao) không kéo theo điều này. Cần hiệu chuẩn khi xác suất được dùng như xác suất: chọn ngưỡng theo công thức chi phí ở trên, quyết định từ chối trả lời khi không chắc, kết hợp điểm của nhiều mô hình.

**Reliability diagram**: chia $[0, 1]$ thành $B$ khoảng (bin) bằng nhau, đặt mỗi dự đoán vào bin $b = \min(\lfloor pB \rfloor, B - 1)$ (để $p = 1$ rơi vào bin cuối), rồi vẽ tỉ lệ dương thật theo xác suất trung bình của từng bin. Mô hình hiệu chuẩn nằm trên đường chéo. **ECE** (expected calibration error) tóm tắt độ lệch, có trọng số theo số mẫu:

$$\text{ECE} = \sum_{b} \frac{n_b}{n} \left| \bar y_b - \bar p_b \right|.$$

Hai **quy tắc chấm điểm đúng** (proper scoring rule) không cần chia bin: **Brier** $= \frac{1}{n}\sum (p_i - y_i)^2$ và **log loss** $= -\frac{1}{n}\sum [y_i \log p_i + (1 - y_i)\log(1 - p_i)]$, chính là cross-entropy của mục 2.3, bài 3 và BCE của mục 4.1, bài 2. "Đúng" nghĩa là kỳ vọng của điểm nhỏ nhất khi báo đúng xác suất thật, nên không thể cải thiện điểm bằng cách báo tự tin hơn hay kém hơn thực tế.

So hai mô hình trên 50 000 mẫu với logit thật $z$; mô hình thứ hai báo $\sigma(2z)$ (quá tự tin, lỗi thường gặp ở mạng nơ-ron hiện đại, mục 4.1, bài 2):

| mô hình | accuracy | AUC | ECE (15 bin) | Brier | log loss |
|---|---|---|---|---|---|
| hiệu chuẩn, $\sigma(z)$ | 73,6 % | 0,813 | 0,005 | 0,176 | 0,527 |
| quá tự tin, $\sigma(2z)$ | 73,6 % | 0,813 | 0,099 | 0,188 | 0,596 |

Accuracy và AUC không thấy gì khác biệt; ECE, Brier và log loss thấy rõ. Temperature scaling (mục 4.1, bài 2) với $T = 2$ đưa mô hình thứ hai về đúng mô hình thứ nhất.

**ECE phụ thuộc cách đo.** ECE của một mô hình **hiệu chuẩn hoàn hảo** đo trên mẫu hữu hạn vẫn dương, vì $\bar y_b$ của mỗi bin là một ước lượng nhiễu. Trung bình trên 300 lần lặp:

| $n$ | 5 bin | 15 bin | 50 bin |
|---|---|---|---|
| 200 | 0,052 | 0,089 | 0,157 |
| 1 000 | 0,023 | 0,039 | 0,071 |
| 10 000 | 0,007 | 0,012 | 0,023 |

Trên 200 câu với 15 bin, một mô hình hoàn hảo có ECE 0,089, gần bằng mô hình quá tự tin ở trên. Vì vậy ECE chỉ so được khi cùng $n$, cùng số bin, và nên đi kèm Brier hay log loss; báo cáo ECE luôn ghi rõ cách chia bin.

:::question calibration-multi

## Metric hồi quy

**MAE** $= \frac{1}{n}\sum |y_i - \hat y_i|$ và **RMSE** $= \sqrt{\frac{1}{n}\sum (y_i - \hat y_i)^2}$ cùng đơn vị với $y$ nhưng đo những thứ khác nhau. Dự đoán hằng số tốt nhất theo MAE là trung vị, theo RMSE là trung bình. RMSE phạt nặng sai số lớn: năm dự đoán độ trễ sai 1, 1, 1, 1 và 16 ms có MAE = 4 ms nhưng RMSE $= \sqrt{(4 + 256)/5} = 7{,}2$ ms. Chọn theo cái giá thật của sai số: nếu một lần đoán sai 16 ms gây vi phạm SLO còn bốn lần sai 1 ms thì không sao, RMSE (hay một phân vị cao của sai số tuyệt đối) phản ánh đúng hơn.

**MAPE** $= \frac{1}{n}\sum |y_i - \hat y_i| / |y_i|$ có vẻ tiện vì không có đơn vị, nhưng có hai cái bẫy. Nó nổ khi $y_i$ gần 0: một request thật mất 0,5 ms mà đoán 1,5 ms đóng góp 200 %, lấn át mọi request lớn. Và nó không đối xứng: đoán thấp sai tối đa 100 % (với dự đoán không âm), đoán cao thì không có giới hạn, nên tối ưu theo MAPE đẩy dự đoán xuống thấp.

Với dữ liệu dương trải nhiều bậc độ lớn (độ trễ, kích thước, chi phí), sai số trên thang log thường là lựa chọn sạch hơn. $R^2$ (mục 4.1, bài 1) so với đoán trung bình và không cho biết sai bao nhiêu đơn vị.

## Metric khi đánh giá LLM

**Exact match** so câu trả lời sau khi chuẩn hóa với đáp án. Con số phụ thuộc mạnh vào bước chuẩn hóa: script đánh giá của SQuAD đưa về chữ thường, bỏ dấu câu, mạo từ và khoảng trắng thừa trước khi so; với bài toán số, "1,000", "1000" và "1000.0" phải được coi là một. Đổi bước trích đáp án (lấy số cuối cùng hay lấy phần sau "Answer:") đổi điểm số mà mô hình không đổi gì; hai bảng xếp hạng dùng hai script khác nhau không so được với nhau.

Với văn bản tự do, BLEU (dịch máy) và ROUGE (tóm tắt) đếm n-gram trùng với một hay vài câu tham chiếu. Chúng rẻ và lặp lại được, nhưng tương quan yếu với đánh giá của người, nhất là ở mức từng câu: một câu trả lời đúng diễn đạt khác tham chiếu bị điểm thấp. Vì vậy chúng hợp để theo dõi một hệ thống qua các phiên bản hơn là để so hai mô hình khác hẳn nhau, và đánh giá hội thoại hay tóm tắt dùng người chấm hoặc LLM-as-judge.

**pass@k** cho sinh code: xác suất ít nhất một trong $k$ mẫu sinh ra vượt qua test. Cách ước lượng ngây thơ là sinh đúng $k$ mẫu mỗi bài, rất nhiễu. Chen và cộng sự (2021, bài báo Codex và HumanEval) sinh $n \ge k$ mẫu, đếm $c$ mẫu đúng, và dùng ước lượng **không chệch**

$$\text{pass@}k = 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}},$$

tức xác suất một tập $k$ mẫu chọn ngẫu nhiên không hoàn lại từ $n$ mẫu chứa ít nhất một mẫu đúng; bằng 1 khi $n - c < k$. Tính trực tiếp $\binom{n}{k}$ với $n = 200$ tạo ra số rất lớn, mất ổn định số khi tính bằng float (và chậm); dạng tích $1 - \prod_{i = n - c + 1}^{n} (1 - k/i)$ thì ổn định. Ví dụ: $n = 10$, $c = 2$, $k = 5$: $1 - \binom{8}{5}/\binom{10}{5} = 1 - 56/252 = 0{,}778$.

Ước lượng cắm (plug-in), thay $\hat p = c/n$ vào $1 - (1 - \hat p)^k$, cho 0,672 trong ví dụ trên và **chệch xuống** một cách có hệ thống, vì $1 - (1 - p)^k$ là hàm lõm theo $p$. Tính chính xác kỳ vọng trên phân phối nhị thức của $c$:

| $p$ thật | $n$ | $k$ | pass@$k$ thật | kỳ vọng của ước lượng cắm | kỳ vọng của ước lượng không chệch |
|---|---|---|---|---|---|
| 0,10 | 20 | 10 | 0,651 | 0,568 | 0,651 |
| 0,05 | 20 | 10 | 0,401 | 0,337 | 0,401 |
| 0,10 | 100 | 10 | 0,651 | 0,634 | 0,651 |

Pass@$k$ của cả benchmark là trung bình trên các bài, và sai số chuẩn của nó tính trên các bài, không trên các mẫu (mục 3.3, bài 1: mẫu của cùng một bài là một cụm).

:::question passk-numeric

**LLM-as-judge.** Khi đáp án không so khớp được (tóm tắt, hội thoại, viết code theo yêu cầu mở), người ta cho một LLM chấm. Bộ chấm này là một bộ phân loại có sai số riêng, và phải được đánh giá như mọi bộ phân loại: trên một tập có nhãn của người, đo độ đồng thuận. Tỉ lệ đồng ý thô bị thổi phồng khi một nhãn chiếm đa số; **Cohen's kappa** trừ đi phần đồng ý do tình cờ:

$$\kappa = \frac{p_o - p_e}{1 - p_e}, \qquad p_e = \sum_c p^{(1)}_c\, p^{(2)}_c.$$

Ví dụ tính tay: người và bộ chấm đồng ý trên 80 % câu, và mỗi bên nói "đạt" ở 70 % câu. $p_e = 0{,}7 \cdot 0{,}7 + 0{,}3 \cdot 0{,}3 = 0{,}58$, nên $\kappa = (0{,}8 - 0{,}58)/0{,}42 = 0{,}52$: đồng thuận chỉ ở mức vừa phải dù 80 % nghe cao.

Zheng và cộng sự (2023, MT-Bench) đo được hai thiên vị có hệ thống của bộ chấm LLM: thiên vị vị trí (câu trả lời đặt trước hay sau) và thiên vị độ dài. Họ cũng xét việc bộ chấm ưu ái câu trả lời của chính mình nhưng không đủ dữ liệu để kết luận; Panickssery và cộng sự (2024) đo được trên bài toán tóm tắt: khi hai LLM cùng so hai bản tóm tắt của nhau, mức mỗi bên chọn bản của mình cộng lại hơn 1. Cách kiểm tra rẻ: chấm mỗi cặp hai lần với thứ tự đảo; một bên chỉ thắng khi được chọn ở cả hai lần, còn phán quyết không nhất quán thì tính là hòa.

Cuối cùng, mọi metric ở trên là một ước lượng từ mẫu hữu hạn và cần thanh sai số: khoảng Wilson cho tỉ lệ, bootstrap cho AUC, AP hay F1, sai số chuẩn theo cụm khi câu hỏi theo nhóm, và so cặp khi so hai mô hình trên cùng câu hỏi (mục 3.3, bài 1 và bài 2).

:::question metric-match

## Bài tập

Bài tập cài đặt chính xác các metric của bài bằng NumPy, và test so mỗi hàm với một cách tính trực tiếp (vét cạn mọi cặp cho AUC, từng ngưỡng cho AP và đường ROC, vòng lặp từng bin cho ECE, công thức tổ hợp cho pass@k):

- `confusion_matrix` và `precision_recall_f1` với bốn cách gộp.
- `average_ranks`, `roc_auc`, `roc_curve`: hạng trung bình cho các giá trị bằng nhau.
- `average_precision`, `calibration_report`, `brier_score`, `log_loss`.
- `cost_optimal_threshold` và `pass_at_k`.

:::exercise classification-metrics

## Tóm tắt

- Với lớp hiếm, accuracy chủ yếu đo tỉ lệ lớp, còn AUC che mất precision thấp: báo average precision hay precision ở recall cần thiết. Với nhiều lớp, ghi rõ cách gộp F1.
- Ngưỡng tối ưu suy ra từ chi phí của hai loại sai, nhưng chỉ đúng khi xác suất được hiệu chuẩn; nếu không thì quét trên validation.
- ECE phụ thuộc cỡ mẫu và số bin, nên đi kèm Brier hay log loss.
- pass@k dùng ước lượng không chệch, và sai số chuẩn tính trên các bài, không trên các mẫu.
- LLM-as-judge là một bộ phân loại có sai số: so với nhãn người bằng kappa và đảo thứ tự khi chấm cặp. Mục 10.2, bài 2 hiệu chỉnh con số của bộ chấm.
