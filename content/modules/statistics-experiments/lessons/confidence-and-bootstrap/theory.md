# Khoảng tin cậy và bootstrap

Mô hình A đạt 62,4 % trên 500 câu hỏi, mô hình B đạt 61,0 %. B kém hơn chăng? Chưa nói được gì: với 500 câu, khoảng tin cậy 95 % của chính con số 62,4 % đã rộng ±4,3 điểm: một tập 500 câu khác có thể cho một con số khác hẳn. Module 2.3 (Xác suất và lý thuyết thông tin) đã đưa ra sai số chuẩn $\sqrt{p(1-p)/n}$ và khoảng $\bar x \pm 1{,}96\,s/\sqrt n$. Bài này đi tiếp: khoảng tin cậy thật ra hứa gì, khi nào công thức quen thuộc cho kết quả sai (cỡ mẫu nhỏ, tỉ lệ gần 0 hay 1, câu hỏi không độc lập), bootstrap làm được gì và không làm được gì, và vì sao so hai mô hình phải nhìn vào hiệu trên từng câu.

## Một con số đánh giá là một mẫu

Một benchmark 500 câu là một mẫu lấy từ một "quần thể" câu hỏi lớn hơn nhiều: mọi câu có thể đã được viết cho cùng nhiệm vụ đó. Accuracy đo được $\hat p$ là một ước lượng của accuracy thật $p$ trên quần thể ấy. Nếu viết lại benchmark bằng 500 câu khác cùng kiểu, ta được một $\hat p$ khác. Phân phối của $\hat p$ qua mọi lần viết lại như thế gọi là **phân phối mẫu** (sampling distribution), và độ lệch chuẩn của nó là **sai số chuẩn** (standard error, SE).

Hai đại lượng hay bị nhầm:

- **Độ lệch chuẩn của dữ liệu** $\sigma$: các quan sát riêng lẻ phân tán ra sao. Với một câu hỏi đúng/sai, $\sigma = \sqrt{p(1-p)}$, khoảng 0,49 với $p = 0{,}6$. Nó không nhỏ đi khi có thêm dữ liệu.
- **Sai số chuẩn của ước lượng** $\sigma / \sqrt n$: con số tổng hợp dao động ra sao. Nó nhỏ đi theo $1/\sqrt n$.

Với $p = 0{,}62$ và $n = 500$: SE $= \sqrt{0{,}62 \cdot 0{,}38 / 500} = 0{,}0217$, nửa độ rộng khoảng 95 % là $1{,}96 \cdot 0{,}0217 = 4{,}3$ điểm. Giảm nửa độ rộng đi một nửa cần gấp bốn số câu:

| $n$ (với $p = 0{,}7$) | 100 | 500 | 1 000 | 10 000 |
|---|---|---|---|---|
| Nửa độ rộng khoảng 95 % | 9,0 điểm | 4,0 điểm | 2,8 điểm | 0,9 điểm |

Một hệ quả ít được nói ra: thanh sai số này chỉ nói về **câu hỏi**. Nếu mô hình sinh văn bản có lấy mẫu (temperature > 0), mỗi lần chạy lại trên **cùng** 500 câu cũng cho một con số khác. Đó là nguồn nhiễu thứ hai, và mục "Dữ liệu theo cụm" bên dưới chỉ cách tính cả hai.

## Khoảng tin cậy hứa gì

Một khoảng tin cậy 95 % là một **thủ tục**: áp dụng nó cho rất nhiều mẫu độc lập thì 95 % số khoảng tạo ra chứa giá trị thật. Tỉ lệ đó gọi là **độ phủ** (coverage). Câu "có 95 % xác suất giá trị thật nằm trong khoảng [58,1 %; 66,5 %] này" thì **sai** theo cách hiểu tần suất: giá trị thật là một hằng số, nó nằm trong khoảng cụ thể này hoặc không. Xác suất nằm ở thủ tục, không ở một khoảng đã tính xong.

Vì là lời hứa về thủ tục, độ phủ **đo được** bằng mô phỏng: biết trước giá trị thật, sinh nhiều mẫu, đếm số khoảng chứa nó. Mọi nhận định "khoảng này hỏng" trong bài đều được kiểm như thế (200 000 lần lặp cho tỉ lệ, 2 000 cho các phần khác). Một thủ tục có độ phủ thật 74 % mà vẫn in chữ "95 %" thì tệ hơn là không có thanh sai số, vì nó tạo ra sự tự tin giả.

:::question ci-meaning

## Khoảng t cho trung bình

Định lý giới hạn trung tâm (CLT) cho biết $\bar x$ gần phân phối chuẩn khi $n$ lớn. Nhưng công thức $\bar x \pm 1{,}96\, s/\sqrt n$ còn dùng $s$, một **ước lượng** của $\sigma$ cũng dao động theo mẫu. Với $n$ nhỏ, sự dao động này đáng kể, và thống kê $(\bar x - \mu)/(s/\sqrt n)$ theo phân phối **Student t** với $n - 1$ bậc tự do (đúng khi dữ liệu gần chuẩn), có đuôi dày hơn phân phối chuẩn:

$$\bar x \pm t_{n-1,\,0{,}975} \cdot \frac{s}{\sqrt n}, \qquad s^2 = \frac{1}{n-1}\sum_i (x_i - \bar x)^2$$

| Bậc tự do | 4 | 9 | 19 | 29 | 99 | ∞ |
|---|---|---|---|---|---|---|
| $t_{0{,}975}$ | 2,776 | 2,262 | 2,093 | 2,045 | 1,984 | 1,960 |

Với 5 lần chạy (4 bậc tự do), dùng 1,96 thay cho 2,776 làm khoảng hẹp đi 29 %. Đây là tình huống rất thường gặp: "chạy 5 seed rồi báo trung bình ± ...".

CLT là phát biểu về giới hạn; nó đến nhanh hay chậm tùy độ lệch của dữ liệu. Với độ trễ hay độ dài đầu ra (thường lệch phải, gần log-normal), $n = 20$ chưa đủ: mô phỏng trung bình của 20 giá trị log-normal$(0, 1)$, khoảng t chỉ phủ 86,8 % thay vì 95 %, khoảng 1,96 phủ 85,3 %. Dữ liệu lệch mạnh cần nhiều mẫu hơn, hay một thống kê bền hơn (median), hay một phép biến đổi (log).

`scipy.stats.t.ppf(0.975, n - 1)` cho hệ số t; `scipy.stats.t.interval(0.95, n - 1, loc=mean, scale=stats.sem(x))` cho luôn khoảng.

## Khoảng cho tỉ lệ: Wald và Wilson

Công thức $\hat p \pm 1{,}96\sqrt{\hat p(1-\hat p)/n}$ có tên là **khoảng Wald**. Nó thay $p$ thật bằng $\hat p$ trong công thức phương sai, và hỏng đúng ở những chỗ người ta hay cần nhất: $n$ nhỏ hay $p$ gần 0 hoặc 1 (tỉ lệ lỗi, tỉ lệ từ chối, tỉ lệ jailbreak thành công). Độ phủ đo được, 200 000 lần lặp mỗi ô:

| $n$, $p$ thật | 50, 0,02 | 50, 0,10 | 50, 0,50 | 200, 0,95 | 1 000, 0,90 |
|---|---|---|---|---|---|
| Wald | 63,5 % | 87,9 % | 93,5 % | 92,5 % | 95,2 % |
| Wilson | 92,3 % | 97,0 % | 93,5 % | 96,7 % | 94,9 % |

Trường hợp cực đoan: 0 lỗi trên 20 lần thử. Wald cho $\hat p = 0$, phương sai 0, khoảng $[0; 0]$: "chắc chắn không bao giờ lỗi", sau đúng 20 lần thử. Thật ra tỉ lệ lỗi 10 % vẫn cho 0/20 với xác suất $0{,}9^{20} = 12\%$.

**Khoảng Wilson** không thay $p$ bằng $\hat p$; nó giải bất phương trình $|\hat p - p| \le z\sqrt{p(1-p)/n}$ theo $p$, được

$$\frac{\hat p + \frac{z^2}{2n}}{1 + \frac{z^2}{n}} \;\pm\; \frac{z}{1 + \frac{z^2}{n}}\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}$$

Tâm khoảng bị kéo về phía 1/2, và khoảng không bao giờ sụp thành một điểm: 0/20 cho $[0; 16{,}1\%]$. (Một quy tắc nhẩm cùng tinh thần, "quy tắc ba": 0 lần xảy ra trên $n$ lần thử thì cận trên 95 % một phía khoảng $3/n$, ở đây 15 %.) Có những khoảng khác: Clopper–Pearson ("chính xác", dựa trên phân phối nhị thức) bảo đảm độ phủ ít nhất 95 % nhưng rộng hơn cần thiết; Agresti–Coull là xấp xỉ của Wilson. Wilson là lựa chọn mặc định tốt. Trong scipy: `stats.binomtest(k, n).proportion_ci(method="wilson")`.

:::question wald-failures

## Bootstrap

Công thức sai số chuẩn chỉ có cho vài thống kê đơn giản. Median của độ trễ, p95, tỉ số hai accuracy, F1, một chỉ số tính từ cả bảng: không có công thức gọn. **Bootstrap** (Efron, 1979) thay công thức bằng tính toán: coi mẫu đang có là quần thể, lấy mẫu lại **có hoàn lại** $n$ phần tử từ nó, tính thống kê trên mẫu mới, lặp $B$ lần. Độ phân tán của $B$ giá trị đó ước lượng độ phân tán của thống kê thật. **Khoảng percentile** lấy phân vị 2,5 % và 97,5 % của $B$ giá trị làm khoảng 95 %.

Viết bằng NumPy, cả $B$ lần lấy mẫu lại là một phép chọn chỉ số, không có vòng lặp Python:

```python
rng = np.random.default_rng(seed)
idx = rng.integers(0, n, size=(n_boot, n))   # mỗi hàng là một mẫu lấy lại
replicates = np.median(x[idx], axis=1)        # một median cho mỗi hàng
low, high = np.quantile(replicates, [0.025, 0.975])
```

Ma trận chỉ số có $B \cdot n$ phần tử int64: với $B = 10\,000$ và $n = 500$ là 40 MB, chấp nhận được; với $n = 100\,000$ là 8 GB, phải chia $B$ thành từng khối. Đo với $B = 10\,000$, $n = 500$: vòng lặp Python lấy từng mẫu lại chậm hơn 12 lần với trung bình (130 ms so với 11 ms), và chỉ 2 lần với median, vì phần lớn thời gian của median là sắp xếp, việc mà cả hai cách đều phải làm.

Bootstrap không phải phép màu. Nó **không** sửa được:

- **Mẫu nhỏ.** Bootstrap chỉ thấy những giá trị có trong mẫu. Với 20 giá trị log-normal, khoảng percentile cho trung bình phủ khoảng 86 %, không tốt hơn khoảng t (86,8 %).
- **Thống kê ở đuôi.** Max, p99 với ít mẫu: mẫu lấy lại không bao giờ vượt quá max của mẫu gốc. Bài 3 dùng thống kê thứ tự cho phân vị.
- **Dữ liệu phụ thuộc.** Lấy mẫu lại từng phần tử giả định chúng độc lập. Câu hỏi theo cụm cần lấy mẫu lại **cả cụm** (cluster bootstrap); chuỗi thời gian cần lấy theo khối (block bootstrap).

Các biến thể như BCa (bias-corrected and accelerated) hiệu chỉnh độ chệch và độ xiên của phân phối bootstrap, có độ phủ tốt hơn percentile; `scipy.stats.bootstrap` dùng BCa mặc định.

:::question bootstrap-pitfalls

## Dữ liệu theo cụm

Công thức $\sqrt{p(1-p)/n}$ giả định $n$ câu hỏi **độc lập**. Nhiều benchmark vi phạm điều này: một bài đọc hiểu đi kèm 10 câu hỏi, một tài liệu dài với nhiều câu hỏi về nó, một hội thoại nhiều lượt chấm từng lượt, một bài toán có nhiều biến thể. Nếu mô hình hiểu sai bài đọc, nó sai cả loạt câu. 1 000 câu hỏi trên 100 bài đọc mang ít thông tin hơn 1 000 câu độc lập.

Mức độ được đo bằng **hệ số tương quan nội cụm** $\rho$ (intra-cluster correlation): các câu trong cùng cụm giống nhau tới đâu. Với cụm cỡ $m$, phương sai thật của trung bình lớn hơn phương sai giả định độc lập một **hệ số thiết kế** (design effect)

$$\text{DE} = 1 + (m - 1)\rho$$

nên sai số chuẩn bị đánh giá thấp $\sqrt{\text{DE}}$ lần. Với $m = 10$ và $\rho = 0{,}3$: DE = 3,7, SE thật gấp 1,92 lần SE ngây thơ, và 1 000 câu chỉ đáng giá khoảng 270 câu độc lập.

**Sai số chuẩn theo cụm** (cluster-robust) không cần biết $\rho$. Nó cộng phần dư trong từng cụm trước khi bình phương:

$$\text{SE}^2_{\text{cụm}} = \frac{1}{n^2}\sum_{c} \Big(\sum_{i \in c} (x_i - \bar x)\Big)^2$$

Nếu mỗi phần tử là một cụm riêng, công thức trở về $\frac{1}{n^2}\sum_i (x_i - \bar x)^2$, đúng là $\sigma^2/n$ (với ước lượng chia cho $n$). Các thư viện thường nhân thêm $G/(G-1)$ với $G$ là số cụm (hiệu chỉnh CR1) để bớt chệch khi ít cụm; bài tập dùng dạng chưa hiệu chỉnh ở trên. Nếu các phần dư trong một cụm cùng dấu (cụm khó: sai cả loạt), tổng của chúng lớn và SE lớn theo. Mô phỏng 100 bài đọc × 10 câu, độ khó bài đọc thay đổi nhiều: SE theo cụm gấp 1,73 lần SE ngây thơ; khoảng 95 % ngây thơ chỉ phủ **73,8 %**, khoảng theo cụm phủ 94,0 %. Bài viết "Adding Error Bars to Evals" (Miller, 2024) khuyến nghị đúng điều này cho các benchmark LLM có nhiều câu hỏi trên mỗi đoạn văn.

Công thức này đòi hỏi số cụm đủ lớn (vài chục trở lên); với 5 cụm, chính SE theo cụm cũng rất nhiễu. Trong pandas, phần dư theo cụm là `groupby(cluster)` rồi `sum`; trong NumPy là `np.bincount(cluster_index, weights=x - x.mean())`.

Lấy mẫu nhiều lần trên mỗi câu hỏi (ví dụ $k$ câu trả lời ở temperature 0,7) cũng tạo ra cụm: các câu trả lời cho cùng một câu hỏi tương quan với nhau. Cách đơn giản và đúng: lấy **trung bình theo câu hỏi** trước (mỗi câu một điểm từ 0 tới 1), rồi tính sai số chuẩn trên $n$ điểm đó. Tăng $k$ chỉ giảm phần nhiễu do lấy mẫu, không giảm phần do chọn câu hỏi; vượt quá vài lần lấy mẫu thì thêm câu hỏi có lợi hơn thêm lần chạy.

:::question design-effect

## So sánh hai mô hình: hiệu cặp

Hai mô hình chạy trên **cùng** 1 000 câu. Cách sai: tính khoảng cho từng mô hình rồi xem hai khoảng có chồng nhau không. Cách này quá bảo thủ: hai khoảng 95 % có thể chồng nhau trong khi hiệu vẫn có ý nghĩa thống kê. Tệ hơn, với dữ liệu cặp nó bỏ phí thông tin quan trọng nhất là **các câu khó thì khó với cả hai mô hình**.

Phương sai của hiệu là

$$\text{Var}(\bar b - \bar a) = \frac{\text{Var}(a) + \text{Var}(b) - 2\,\text{Cov}(a, b)}{n}$$

Khi hai mô hình cùng đúng và cùng sai trên phần lớn câu hỏi, hiệp phương sai lớn và phương sai của hiệu nhỏ hơn hẳn tổng hai phương sai. Cách tính: lấy hiệu trên **từng câu** $d_i = b_i - a_i$ (mỗi $d_i$ là $-1$, 0 hay 1), rồi khoảng t cho trung bình của $d$. Đó là **khoảng cặp** (paired). Mô phỏng 1 000 câu có độ khó thay đổi, mô hình B hơn A một mức cố định 0,2 trên thang logit của từng câu:

| Độ khó giữa các câu | Hiệu accuracy thật | SE cặp / SE không cặp | Phát hiện được khác biệt (cặp) | Phát hiện được (không cặp) |
|---|---|---|---|---|
| Vừa (độ lệch chuẩn logit 1,5) | 3,2 điểm | 0,85 | 46 % | 32 % |
| Lớn (độ lệch chuẩn logit 3,0) | 2,2 điểm | 0,68 | 31 % | 8 % |

Ở hàng thứ hai, cùng mức dịch logit cho hiệu accuracy nhỏ hơn (nhiều câu quá dễ hay quá khó với cả hai mô hình), nên power của cả hai cách đều thấp hơn; nhưng chính vì độ khó trải rộng mà hai mô hình tương quan mạnh hơn, và lợi thế của cách cặp lớn hơn hẳn.

Cùng dữ liệu, cùng số câu, chỉ khác cách tính. Ghép cặp chỉ hợp lệ khi hai mô hình chạy trên đúng các câu như nhau; câu nào chỉ một mô hình có kết quả phải bỏ (module 3.2 làm đúng việc này với `pivot_table` rồi `dropna`). Với câu hỏi theo cụm, áp dụng SE theo cụm cho các hiệu $d_i$.

:::question paired-vs-overlap

## Báo cáo một con số

Một kết quả đánh giá đầy đủ nói được: ước lượng, khoảng và mức tin cậy, phương pháp, $n$ (và số cụm, số lần lấy mẫu mỗi câu nếu có). Ví dụ: "accuracy 62,4 % (95 % CI 58,1–66,5 %, Wilson, n = 500)", hay "B − A = +2,1 điểm (95 % CI +0,4 đến +3,8, cặp, SE theo cụm trên 120 bài đọc)". Đừng báo nhiều chữ số hơn độ chính xác: với nửa độ rộng 4 điểm, "62,437 %" chỉ là nhiễu được in ra.

:::question ci-width-order

:::question se-accuracy

## Bài tập

Bài tập cài đặt các thanh sai số của bài này bằng NumPy và `scipy.stats` (chỉ dùng `norm.ppf`, `t.ppf`):

- `wilson_interval`: test so với `scipy.stats.binomtest` ở nhiều $(k, n)$ và mức tin cậy, gồm cả 0/20 và 20/20, và đo độ phủ ở $n = 50$, $p = 0{,}02$, nơi Wald chỉ phủ khoảng 64 %.
- `mean_ci` và `paired_difference`: khoảng t, so với `scipy.stats.t.interval` và `ttest_rel`. Test kiểm tra rằng khoảng cặp hẹp hơn hẳn khoảng không cặp khi hai mô hình tương quan.
- `clustered_mean_ci`: SE theo cụm không có vòng lặp Python. Test mô phỏng 400 benchmark theo cụm: khoảng của bạn phải phủ trên 90 %, trong khi khoảng ngây thơ phủ dưới 82 %.
- `bootstrap_ci`: bootstrap percentile vector hóa, theo đúng quy trình lấy mẫu mô tả trong đề (để kết quả tái lập được theo `seed`). Test kiểm tra hàm thống kê được gọi một lần trên cả ma trận mẫu lấy lại.

:::exercise error-bars

## Tóm tắt

- Mức 95 % là lời hứa về thủ tục, đo được bằng mô phỏng. Muốn khoảng hẹp một nửa cần gấp bốn số câu.
- Ít lần chạy thì dùng hệ số t; tỉ lệ thì dùng Wilson, vì Wald hỏng khi $n$ nhỏ hay $p$ gần 0 hoặc 1.
- Bootstrap thay công thức cho những thống kê không có công thức gọn, nhưng không chữa được mẫu nhỏ, đuôi hay dữ liệu phụ thuộc.
- Câu hỏi theo cụm cần sai số chuẩn theo cụm; nhiều câu trả lời cho một câu hỏi thì lấy trung bình theo câu hỏi trước.
- Hai mô hình trên cùng câu hỏi: đặt khoảng cho hiệu từng câu. Bài 2 biến khoảng đó thành kiểm định, bài 3 đặt khoảng cho phân vị.
