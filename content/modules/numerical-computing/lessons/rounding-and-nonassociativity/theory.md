# Làm tròn và tính không kết hợp

Chạy cùng một prompt hai lần với greedy decoding, nhiệt độ 0, trên cùng một server: nhiều người ngạc nhiên khi thấy câu trả lời khác nhau. Không có gì ngẫu nhiên ở đây cả. Nguyên nhân nằm ở một sự thật cơ bản của số float: phép cộng không có tính kết hợp. Bài này đi từ một phép làm tròn tới hệ quả đó.

## Mỗi phép toán đều làm tròn

Bài trước cho thấy mỗi định dạng chỉ giữ được một tập số rời rạc. Kết quả chính xác của $a + b$ thường rơi vào giữa hai số đó, và phần cứng làm tròn về số gần nhất. Chuẩn IEEE 754 bảo đảm:

$$\mathrm{fl}(a \circ b) = (a \circ b)(1 + \delta), \quad |\delta| \le u = \frac{\varepsilon}{2}$$

với $\circ$ là cộng, trừ, nhân hoặc chia, khi kết quả không tràn và không rơi vào vùng subnormal. $u$ gọi là **unit roundoff**: khoảng $6 \times 10^{-8}$ với FP32, $1{,}1 \times 10^{-16}$ với FP64. Mỗi phép toán đơn lẻ gần như hoàn hảo. Vấn đề là sai số tích lũy qua hàng triệu phép toán, và nó phụ thuộc thứ tự.

:::question assoc-output

Ba số $0{,}1$, $0{,}2$, $0{,}3$ đều đã bị làm tròn khi lưu. Cộng theo hai thứ tự khác nhau thì hai phép làm tròn trung gian khác nhau, và kết quả lệch nhau ở bit cuối. Vì thế trong code số học, so sánh float bằng `==` hầu như luôn sai; dùng `math.isclose` hoặc `np.allclose` với dung sai phù hợp.

## Số nhỏ bị nuốt

Khi cộng hai số chênh lệch độ lớn, số nhỏ bị dịch sang phải để cùng mũ với số lớn, và các bit vượt quá định trị bị làm tròn mất. Nếu số nhỏ bé hơn nửa khoảng cách giữa hai số liên tiếp quanh số lớn, nó biến mất hoàn toàn.

Với FP32, quanh $2^{24} = 16\,777\,216$ khoảng cách là 2. Cộng thêm 1 cho kết quả nằm đúng giữa hai số, làm tròn về số chẵn, tức là không đổi.

:::question float32-counter

Đây không phải chuyện lý thuyết. Một bộ đếm số token FP32, một biến cộng dồn loss qua cả epoch, hay tổng xác suất trên vocab 150 nghìn phần tử đều có thể dừng tăng hoặc lệch đáng kể.

## Đo sai số bằng ULP

Sai số tuyệt đối (lệch $10^{-5}$) không nói lên nhiều nếu không biết độ lớn của số. Sai số tương đối tốt hơn, nhưng cách đo tự nhiên nhất với float là **ULP** (unit in the last place): khoảng cách từ một số tới số biểu diễn được kế tiếp. Trong đoạn $[2^k, 2^{k+1})$, ULP bằng $2^{k-f}$:

| Giá trị FP32 | ULP |
|---|---|
| 1 | $2^{-23} \approx 1{,}19 \times 10^{-7}$ |
| 1000 | $2^{9-23} \approx 6{,}1 \times 10^{-5}$ |
| $10^6$ | $2^{19-23} = 0{,}0625$ |
| $2^{24} = 16\,777\,216$ | 2 |

NumPy cho sẵn `np.spacing(x)` (ULP tại $x$) và `np.nextafter(x, y)` (số kế tiếp đi về phía $y$). Một phép toán làm tròn đúng sai tối đa 0,5 ULP. Khi so sánh hai cài đặt, "lệch 1-2 ULP" nghĩa là khác ở bit cuối do thứ tự tính; "lệch hàng nghìn ULP" là dấu hiệu của lỗi thật, ví dụ triệt tiêu ở mục sau. Đó cũng là cách các bộ test của thư viện số học đặt dung sai: theo ULP hoặc theo epsilon nhân với một hệ số, chứ không phải một con số tuyệt đối tùy tiện.

:::question ulp-1000

## Sai số của một vòng cộng dồn

Cộng tuần tự $n$ số, `s = s + x[i]`, cho sai số bị chặn bởi khoảng $n \cdot u \cdot \sum |x_i|$ trong trường hợp xấu nhất: mỗi bước cộng một sai số mới vào một tổng ngày càng lớn. Cộng $10^5$ lần số $0{,}1$ bằng FP32 cho ra 9998,557 thay vì 10000: lệch 0,014% chỉ sau một trăm nghìn phép cộng.

:::question growth-rate

Có hai cách sửa phổ biến:

**Cộng theo cặp (pairwise).** Chia đôi mảng, cộng từng nửa đệ quy, rồi cộng hai kết quả. Mỗi phần tử chỉ đi qua khoảng $\log_2 n$ phép cộng, nên chặn sai số còn $O(u \log n)$. `np.sum` làm gần như vậy dọc trục liền bộ nhớ: cộng từng khối 128 phần tử, rồi gộp các khối theo cặp. Vì thế `np.sum` chính xác hơn hẳn một vòng `for`. Reduction trên GPU (cây warp, cây block) cũng có dạng này.

**Cộng Kahan (compensated summation).** Giữ thêm một biến $c$ lưu sai số làm tròn của bước trước (âm của phần bị mất), và trừ nó khỏi phần tử tiếp theo để trả lại phần đó:

```python
s = 0.0
c = 0.0                # sai số làm tròn của phép cộng trước (âm của phần bị mất)
for x in values:
    y = x - c          # bù lại phần đã mất
    t = s + y          # phép cộng có làm tròn
    c = (t - s) - y    # (t - s) là phần y thực sự được cộng vào; trừ y ra là âm của phần bị mất
    s = t
```

Sai số của Kahan gần như không phụ thuộc $n$: khoảng $2u \sum |x_i|$. Cùng ví dụ $10^5$ lần $0{,}1$ bằng FP32, Kahan cho đúng 10000.

:::question kahan-steps

:::question kahan-c

:::warning
Về đại số, `c = (t - s) - y` luôn bằng 0, và trình biên dịch C++ với `-ffast-math` (hay `-Ofast`) được phép giả định float có tính kết hợp, nên sẽ xóa sạch phần bù. Code Kahan trong C++ phải biên dịch không có các cờ đó.
:::

Bài tập dưới đây là một vòng cộng dồn FP32 như vậy, đang lệch rõ. Sửa nó mà **vẫn giữ biến cộng dồn ở FP32**: đổi sang FP64 chỉ dời vấn đề tới chỗ khác, và trên GPU không phải lúc nào cũng có chỗ cho nó.

:::exercise debug-accumulation

## Triệt tiêu khi trừ

Phép trừ hai số gần bằng nhau là phép toán **chính xác** (định lý Sterbenz: nếu $y/2 \le x \le 2y$ thì $x - y$ biểu diễn được đúng). Vấn đề là nó phơi ra sai số **đã có sẵn** trong hai số đó. Nếu $x$ và $y$ cỡ $10^8$ và mỗi số đã sai 4 đơn vị (nửa ULP của FP32 ở độ lớn đó), thì hiệu $x - y \approx 10$ có thể sai tới 8, tức 80%. Hiện tượng này gọi là **triệt tiêu** (catastrophic cancellation).

Ví dụ kinh điển trong LLM là phương sai của LayerNorm. Công thức "một lượt" $\mathrm{Var}(x) = \mathbb{E}[x^2] - \mathbb{E}[x]^2$ trừ hai số lớn gần bằng nhau. Với 4096 activation FP32 có trung bình 10 000 và phương sai thật 1,007:

| Cách tính (FP32) | Kết quả |
|---|---|
| $\mathbb{E}[x^2] - \mathbb{E}[x]^2$ | 8,0 (với dữ liệu khác: 0 hoặc $-8$) |
| Hai lượt: $\mathbb{E}[(x - \bar{x})^2]$ | 1,0074 |

$\mathbb{E}[x^2] \approx 10^8$ có ULP là 8, nên kết quả một lượt chỉ có thể là bội của 8: nó đã mất toàn bộ thông tin. Tệ hơn, nó có thể **âm**, và LayerNorm lấy căn của nó sẽ cho NaN. Cách hai lượt trừ trung bình trước, nên các số được bình phương đã nhỏ. Kernel cần tính trong một lượt dùng **thuật toán Welford**: cập nhật trung bình và tổng bình phương độ lệch theo từng phần tử, và hai khối gộp được với nhau theo một công thức giống phép gộp $(m, d)$ của online softmax ở bài cuối module. RMSNorm (Llama, Qwen) không trừ trung bình nên tránh được vấn đề này, nhưng nó vẫn cộng dồn bình phương ở FP32.

:::question cancellation

## Hệ quả với inference theo batch

Một phép nhân ma trận là hàng nghìn phép cộng dồn, và kernel trên GPU chọn **cách chia** việc cộng dồn theo kích thước bài toán:

- **Split-K**: chia trục được cộng (trục K) thành nhiều đoạn chạy song song trên nhiều SM, rồi cộng các phần lại. Khi batch nhỏ, không đủ hàng để chia cho mọi SM, nên thư viện chia K nhiều đoạn hơn.
- **Kích thước tile** và thuật toán khác nhau cho các shape khác nhau (cuBLAS có heuristic chọn kernel theo M, N, K).
- **Attention**: prefill và decode dùng kernel khác nhau; Flash-Decoding (bài online softmax) chia key thành số đoạn phụ thuộc batch và độ dài.
- **FMA** (fused multiply-add) tính $a \cdot b + c$ với một lần làm tròn thay vì hai; có dùng hay không cũng đổi bit cuối.

Đổi cách chia thì đổi thứ tự cộng, và kết quả đổi ở vài bit cuối. Một thí nghiệm nhỏ: tích vector FP32 dài 1024 với ma trận $1024 \times 2000$, tính bằng split-K với số đoạn khác nhau:

| Số đoạn K | Logit khác bản 1 đoạn (ít nhất một bit) | Lệch lớn nhất |
|---|---|---|
| 2 | 94% | $2{,}6 \times 10^{-6}$ |
| 4 | 95% | $4{,}3 \times 10^{-6}$ |
| 16 | 95% | $3{,}6 \times 10^{-6}$ |

Bản nào cũng chính xác ngang nhau (sai số so với FP64 đều cỡ $10^{-6}$, chia nhiều đoạn còn hơi tốt hơn vì nó giống một phần cộng theo cặp); chúng chỉ **khác nhau**. Làm tròn các logit đó về BF16 thì phần lớn trùng lại, nhưng trong thí nghiệm này vẫn còn khoảng 0,05-0,2% khác, tùy dữ liệu. Trong 300 lần thử, argmax không đổi lần nào. Nhưng một câu trả lời dài hàng nghìn token, và một server phục vụ hàng triệu request: chỉ cần **một** token mà hai ứng viên có logit gần như bằng nhau, một lần đảo thứ hạng là đủ để mọi token sau đó đi theo nhánh khác.

Với server dùng continuous batching, batch size thay đổi theo tải của người khác. Cùng một prompt, greedy, nhiệt độ 0, gửi lúc server vắng và lúc server đông có thể cho hai câu trả lời khác nhau. Người ta thường đổ cho "GPU không tất định" hay atomicAdd. Thực ra một forward pass của LLM thường **tất định từ lần chạy này sang lần chạy khác** với cùng batch: chạy lại đúng batch đó cho đúng từng bit. Nguyên nhân chính là kết quả của một request phụ thuộc **có bao nhiêu request (bao nhiêu token) chạy cùng nó**, vì con số đó quyết định cách kernel chia việc.

Tính chất cần có gọi là **batch invariance**: mỗi hàng của kết quả không phụ thuộc kích thước batch và các hàng khác. Cách đạt được: cố định chiến lược cộng dồn cho mọi kích thước batch, ví dụ luôn dùng cùng số đoạn split-K (hay không split), cùng kích thước tile, cùng cách chia key trong attention, cho cả matmul, RMSNorm và attention. Cái giá là bỏ lỡ cấu hình nhanh nhất ở một số kích thước batch. Một số engine inference (ví dụ vLLM, SGLang) đã có chế độ batch-invariant, chậm hơn chế độ thường, dành cho khi cần tái lập kết quả, như RL on-policy hay kiểm thử. Hiện tượng này gặp lại khi một request bị thu hồi rồi tính lại cache (mục 19.1, bài 2) và trong speculative decoding (mục 20.1, bài 1).

:::question nondeterminism-sources

:::question invariance-fix

Bài tập dưới đây mô phỏng một kernel split-K bằng NumPy, với heuristic chọn số đoạn theo batch giống thư viện thật. Bạn sẽ thấy cùng một hàng cho bit khác nhau khi đi cùng batch khác nhau, rồi sửa để nó không còn phụ thuộc.

:::exercise batch-invariant-matmul

## Tóm tắt

- Mỗi phép toán float làm tròn với sai số tương đối tối đa $u = \varepsilon/2$; thứ tự các phép toán quyết định sai số tích lũy.
- $(a + b) + c$ có thể khác $a + (b + c)$. Số nhỏ hơn nửa khoảng cách quanh số lớn bị nuốt hẳn.
- Đo sai số bằng ULP: lệch vài ULP là do thứ tự tính, lệch hàng nghìn ULP là lỗi thật.
- Cộng tuần tự có sai số $O(nu)$, theo cặp $O(u \log n)$, Kahan gần như $O(u)$.
- Trừ hai số gần bằng nhau phơi ra sai số sẵn có của chúng: tính phương sai bằng hai lượt hoặc Welford, đừng dùng $\mathbb{E}[x^2] - \mathbb{E}[x]^2$.
- Kernel chọn cách chia cộng dồn (split-K, tile) theo kích thước batch, nên cùng một prompt có thể cho logit khác nhau tùy request chạy cùng; batch invariance phải được thiết kế bằng cách cố định thứ tự cộng, không tự có.

Bài tiếp theo áp dụng các ý này vào hàm quan trọng nhất của một LLM: softmax.
