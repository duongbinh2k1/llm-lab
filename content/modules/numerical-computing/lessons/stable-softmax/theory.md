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

## Theo batch và theo trục

Trong code thật, $x$ hiếm khi là một vector. Logit của một batch có dạng `(batch, vocab)`, và điểm attention có dạng `(batch, heads, query, key)`. Softmax được tính **độc lập theo từng hàng** dọc một trục, nên max cũng phải lấy theo đúng trục đó, với `keepdims=True` để phép trừ broadcast đúng.

:::exercise implement-softmax

Lỗi phổ biến nhất ở đây là lấy max của *cả tensor* thay vì của *từng hàng*. Code vẫn chạy và vẫn qua mọi test chỉ có một hàng. Nhưng nếu một hàng có logit nhỏ hơn hẳn các hàng khác, mọi phần tử của hàng đó bị đẩy xuống đủ âm để làm tròn về 0, và hàng đó lại thành `NaN`.

:::exercise debug-softmax

:::note
Định dạng số quyết định ngưỡng tràn. bf16 có cùng số bit mũ với float32 (8 bit), nên ngưỡng tràn của nó gần như bằng float32, dù độ chính xác thấp hơn nhiều. Bài `float-formats` của module này đi sâu vào chuyện đó.
:::

:::question format-limits

## Tóm tắt

- Softmax ngây thơ tràn số khi logit lớn hơn khoảng 88,7 (float32) hoặc 11,1 (float16), và chia cho 0 khi mọi logit rất âm.
- $\mathrm{softmax}(x - c) = \mathrm{softmax}(x)$. Chọn $c = \max x$ thì không thể tràn và không thể chia cho 0.
- Cần log xác suất thì dùng $x - \mathrm{LSE}(x)$, đừng lấy log của softmax.
- Với tensor nhiều chiều, max lấy theo đúng trục của softmax, kèm `keepdims=True`.

Bài tiếp theo, **online softmax**, đi thêm một bước: tính softmax khi các logit đến dần từng khối, không biết trước max. Đó chính là ý tưởng giúp FlashAttention không bao giờ phải lưu cả ma trận attention.
