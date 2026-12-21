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

## Hệ quả với inference theo batch

Một phép nhân ma trận là hàng nghìn phép cộng dồn. Kernel trên GPU chia việc cộng dồn theo cách phụ thuộc kích thước bài toán: chia trục K thành nhiều khối song song (split-K), chọn kích thước tile khác nhau, hay dùng thuật toán attention khác nhau cho prefill và decode. Kích thước batch đổi thì cách chia đổi, thứ tự cộng đổi, và kết quả lệch ở vài bit cuối.

Vậy cùng một prompt, chạy riêng (batch 1) và chạy chung với các request khác (batch 8), có thể cho logit lệch nhau ở vài bit cuối, và với BF16 thì vài bit cuối đã là sai số tương đối cỡ $10^{-3}$. Phần lớn thời gian argmax không đổi. Nhưng khi hai token có logit gần nhau, một lần đảo thứ hạng là đủ để mọi token sau đó đi theo nhánh khác. Với server dùng continuous batching, batch size thay đổi theo tải của người khác, nên cùng một request lúc này và lúc khác có thể cho kết quả khác nhau.

Người ta gọi tính chất cần có là **batch invariance**: kết quả của một request không phụ thuộc request nào chạy cùng batch. Đạt được nó đòi hỏi kernel cố định thứ tự cộng dồn bất kể kích thước batch, thường đánh đổi một phần tốc độ. Đó là chủ đề của module về inference sau này.

:::question nondeterminism-sources

## Tóm tắt

- Mỗi phép toán float làm tròn với sai số tương đối tối đa $u = \varepsilon/2$; thứ tự các phép toán quyết định sai số tích lũy.
- $(a + b) + c$ có thể khác $a + (b + c)$. Số nhỏ hơn nửa khoảng cách quanh số lớn bị nuốt hẳn.
- Cộng tuần tự có sai số $O(nu)$, theo cặp $O(u \log n)$, Kahan gần như $O(u)$.
- Thứ tự cộng dồn trong kernel phụ thuộc batch size, nên cùng một prompt có thể cho logit khác nhau; batch invariance phải được thiết kế, không tự có.

Bài tiếp theo áp dụng các ý này vào hàm quan trọng nhất của một LLM: softmax.
