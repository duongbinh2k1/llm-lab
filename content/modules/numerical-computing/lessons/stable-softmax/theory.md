# Softmax ổn định số

Mỗi bước decode của một LLM kết thúc bằng softmax trên hàng chục nghìn logit. Mỗi lớp attention cũng chạy softmax trên điểm số. Công thức chỉ có một dòng, nhưng cài đặt theo đúng nghĩa đen của nó sẽ trả về `NaN` ngay khi logit đủ lớn. Bài này giải thích vì sao lỗi đó xảy ra, và cách mọi thư viện thật tránh nó.

## Softmax là gì

Softmax biến một vector số thực bất kỳ thành phân phối xác suất:

$$\mathrm{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

Ví dụ nhỏ tính tay được, với $x = [1, 2, 3]$:

| | $x_1 = 1$ | $x_2 = 2$ | $x_3 = 3$ | Tổng |
|---|---|---|---|---|
| $e^{x_i}$ | 2,718 | 7,389 | 20,086 | 30,193 |
| softmax | 0,090 | 0,245 | 0,665 | 1 |

Hai tính chất cần nhớ: mọi phần tử dương, và tổng bằng 1. Phần tử lớn nhất được "khuếch đại" vì hàm mũ tăng rất nhanh.

## Vì sao bản ngây thơ hỏng

Như bài `float-formats` đã cho thấy, mỗi định dạng có một số lớn nhất: với float32 là khoảng $3{,}4 \times 10^{38}$. Hàm mũ vượt mức đó rất sớm: $e^{x}$ tràn thành `inf` khi $x > \ln(3{,}4 \times 10^{38}) \approx 88{,}72$.

Logit vài trăm hay vài nghìn không hiếm: chỉ cần một lớp chưa được chuẩn hóa tốt, hoặc một temperature nhỏ. Trước khi đọc tiếp, hãy tự đoán xem softmax ngây thơ làm gì với logit cỡ đó.

:::question naive-output

Với $x = [1000, 1001]$, cả hai $e^{x_i}$ đều là `inf`, và phép chia cho ra $\infty / \infty$, tức là `NaN`.

:::question overflow-why

:::question exp-overflow-fp32

Với float16, ngưỡng còn thấp hơn nhiều. Số lớn nhất float16 là 65504 (bài `float-formats`), nên logit chỉ hơn 11 một chút đã tràn. Đây là lý do mixed precision (ví dụ autocast của PyTorch) tính softmax trong float32 kể cả khi phần còn lại của model chạy bằng float16.

:::question exp-overflow-fp16

Chiều ngược lại cũng hỏng. Với $x = [-1000, -1001]$, mọi $e^{x_i}$ làm tròn về 0, mẫu số bằng 0, và kết quả lại là `NaN` ($0/0$).

## Mẹo trừ max

Nhân cả tử và mẫu với cùng một số $e^{-c}$ không làm đổi phân số:

$$\frac{e^{x_i}}{\sum_j e^{x_j}} = \frac{e^{-c} \, e^{x_i}}{e^{-c} \sum_j e^{x_j}} = \frac{e^{x_i - c}}{\sum_j e^{x_j - c}}$$

Vậy $\mathrm{softmax}(x) = \mathrm{softmax}(x - c)$ với **mọi** hằng số $c$. Softmax chỉ quan tâm đến *khoảng cách* giữa các logit, không quan tâm vị trí tuyệt đối của chúng.

Chọn $c = \max_j x_j$ cho ta hai bảo đảm cùng lúc:

- Số mũ lớn nhất là $0$, nên $e^{x_i - c} \le 1$: **không thể tràn**.
- Phần tử lớn nhất đóng góp đúng $e^0 = 1$ vào mẫu số, nên mẫu số $\ge 1$: **không thể chia cho 0**.

Những số hạng rất nhỏ vẫn có thể làm tròn về 0, nhưng điều đó vô hại: xác suất thật của chúng còn nhỏ hơn số float dương nhỏ nhất.

Thử tự tay: kéo thanh "Cộng c vào mọi logit" để dịch cả ba logit đi cùng một lượng. Cột "trừ max" đứng yên, đúng như phép biến đổi trên hứa. Cột "ngây thơ" hỏng ngay khi logit lớn nhất vượt khoảng 88,7 với FP32; đổi sang FP16 để thấy nó hỏng sớm hơn rất nhiều. Kéo c về phía âm để thấy kiểu hỏng thứ hai, 0 / 0.

:::widget softmax-playground {"logits": [1, 2, 3], "shift": 0, "format": "fp32"}

:::question shift-invariance

:::question stable-steps

## Log-sum-exp

Khi huấn luyện, ta hiếm khi cần xác suất; ta cần **log** xác suất (cross-entropy). Lấy log của softmax ngây thơ là tự chuốc lỗi: xác suất làm tròn về 0 cho ra $\log 0 = -\infty$.

Lấy log hai vế của công thức softmax:

$$\log \mathrm{softmax}(x)_i = x_i - \log \sum_j e^{x_j}$$

Phần $\log \sum_j e^{x_j}$ có tên riêng là **log-sum-exp** (LSE), và nó dùng cùng mẹo trừ max:

$$\mathrm{LSE}(x) = m + \log \sum_j e^{x_j - m}, \quad m = \max_j x_j$$

Ví dụ: $\mathrm{LSE}([1, 2, 3]) = 3 + \log(e^{-2} + e^{-1} + 1) \approx 3{,}408$. Để ý kết quả luôn lớn hơn hoặc bằng max (bằng khi chỉ có một phần tử): LSE là một phiên bản "mềm" của hàm max.

:::question lse-name

:::question lse-value

## Cross-entropy và gradient

Loss khi huấn luyện LLM là cross-entropy giữa phân phối dự đoán và token đúng $y$:

$$\mathcal{L} = -\log \mathrm{softmax}(x)_y = \mathrm{LSE}(x) - x_y$$

Với $x = [1, 2, 3]$ và token đúng là phần tử đầu, $\mathcal{L} = 3{,}408 - 1 = 2{,}408$. Đạo hàm theo logit gọn đến bất ngờ:

$$\frac{\partial \mathcal{L}}{\partial x_i} = \mathrm{softmax}(x)_i - [i = y]$$

tức xác suất dự đoán trừ one-hot của đáp án: ở ví dụ trên là $[0{,}090 - 1;\ 0{,}245;\ 0{,}665] = [-0{,}910;\ 0{,}245;\ 0{,}665]$. Gradient luôn nằm trong $[-1, 1]$ và tổng bằng 0, kể cả khi logit cỡ hàng nghìn.

Vì thế các framework gộp softmax với loss: `F.cross_entropy` của PyTorch nhận **logit**, không nhận xác suất, và tính $\mathrm{LSE}(x) - x_y$ trực tiếp. Tính `softmax` rồi `log` rồi `nll_loss` riêng rẽ là quay lại đúng lỗi $\log 0$ ở trên. Với vocab 150 nghìn và chuỗi dài, ma trận logit FP32 của một batch có thể lớn hơn cả activation của model, nên có các kernel tránh giữ cả ma trận: Liger gộp lớp unembedding với loss và chia theo nhóm token, còn Cut Cross-Entropy đi xa hơn, duyệt vocab theo từng khối với log-sum-exp online: cùng ý tưởng gộp theo khối của bài online softmax.

:::question ce-gradient

## Temperature và mask

Khi sinh văn bản, logit được chia cho **temperature** $T$ trước softmax: $\mathrm{softmax}(x / T)$. $T < 1$ làm phân phối nhọn hơn (khi $T \to 0$ nó tiến tới argmax), $T > 1$ làm nó phẳng hơn. Về số học, chia cho $T = 0{,}01$ nhân logit lên 100 lần: logit 5 thành 500, vượt ngưỡng 88,7 của FP32. Mẹo trừ max vẫn đúng với $x / T$, nên không có gì hỏng nếu softmax đã ổn định; còn $T = 0$ phải xử lý riêng bằng argmax, vì chia cho 0.

Attention dùng **mask** để cấm một số vị trí (token tương lai, padding): đặt điểm của chúng bằng $-\infty$ trước softmax, để $e^{-\infty} = 0$. Có hai cái bẫy:

- Thói quen từ code FP32 là thay $-\infty$ bằng $-10^9$. Với FP16 số đó không biểu diễn được (lớn nhất là 65504), và `masked_fill` của PyTorch báo lỗi tràn. Code thật dùng `torch.finfo(dtype).min` hoặc chính $-\infty$.
- Một hàng mà **mọi** vị trí bị mask có max bằng $-\infty$, và $x - m = -\infty - (-\infty)$ là NaN. Nếu dùng `finfo.min` thay cho $-\infty$ thì không có NaN, nhưng mọi phần tử bằng nhau nên softmax cho **phân phối đều trên các vị trí bị cấm**: sai mà không báo lỗi. Hàng như vậy phải được xử lý riêng (thường cho ra toàn 0). Bài online softmax và bài attention gặp lại trường hợp này.

:::question temperature-overflow

## Theo batch và theo trục

Trong code thật, $x$ hiếm khi là một vector. Logit của một batch có dạng `(batch, vocab)`, và điểm attention có dạng `(batch, heads, query, key)`. Softmax được tính **độc lập theo từng hàng** dọc một trục, nên max cũng phải lấy theo đúng trục đó, với `keepdims=True` để phép trừ broadcast đúng.

:::exercise implement-softmax

Lỗi phổ biến nhất ở đây là lấy max của *cả tensor* thay vì của *từng hàng*. Code vẫn chạy và vẫn qua mọi test chỉ có một hàng. Nhưng nếu một hàng có logit nhỏ hơn hẳn các hàng khác, mọi phần tử của hàng đó bị đẩy xuống đủ âm để làm tròn về 0, và hàng đó lại thành `NaN`.

:::exercise debug-softmax

:::note
Định dạng số quyết định ngưỡng tràn. bf16 có cùng số bit mũ với float32 (8 bit), nên ngưỡng tràn của nó gần như bằng float32, dù độ chính xác thấp hơn nhiều. Bài `float-formats` của module này đã đi sâu vào chuyện đó.
:::

:::question format-limits

## Tóm tắt

- Softmax ngây thơ tràn số khi logit lớn hơn khoảng 88,7 (float32) hoặc 11,1 (float16), và chia cho 0 khi mọi logit rất âm.
- $\mathrm{softmax}(x - c) = \mathrm{softmax}(x)$. Chọn $c = \max x$ thì không thể tràn và không thể chia cho 0.
- Cần log xác suất thì dùng $x - \mathrm{LSE}(x)$, đừng lấy log của softmax.
- Cross-entropy là $\mathrm{LSE}(x) - x_y$, gradient là $\mathrm{softmax}(x) - \text{one-hot}(y)$; framework nhận logit để tính gộp.
- Temperature nhỏ phóng to logit, mask dùng $-\infty$; hàng bị mask toàn bộ phải xử lý riêng để tránh NaN.
- Với tensor nhiều chiều, max lấy theo đúng trục của softmax, kèm `keepdims=True`.

Bài tiếp theo, **online softmax**, đi thêm một bước: tính softmax khi các logit đến dần từng khối, không biết trước max. Đó chính là ý tưởng giúp FlashAttention không bao giờ phải lưu cả ma trận attention.
