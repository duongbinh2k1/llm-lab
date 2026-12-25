# Giá của việc gửi kernel: CUDA graph và gộp kernel

Bài 1 giảm số bước. Bài này nhìn vào **bên trong** một bước, tại phần không phải phép tính cũng không phải đọc trọng số: CPU phải gửi từng kernel một, và mỗi kernel phải ghi kết quả ra bộ nhớ để kernel sau đọc lại. Hai công cụ xử lý hai phần đó: **CUDA graph** ghi cả bước rồi phát lại bằng một lần gửi, và **gộp kernel** (kernel fusion) biến nhiều phép toán nhỏ thành một kernel. Chúng độc lập với nhau, và mỗi cái chỉ có ích trong một vùng rõ ràng. Phần lớn bài là để nhận ra vùng đó trước khi bỏ công.

Mọi số đo dưới đây lấy trên RTX 5060 Ti với PyTorch 2.16.0, driver 616.92, CPU i5-14400F, trong WSL2. Giá gửi kernel phụ thuộc CPU, driver và hệ điều hành, nên trên Linux gốc hay máy chủ các con số sẽ khác; tỉ lệ giữa các vùng mới là điều nên nhớ.

## Giá của một lần gửi

Một kernel không làm gì cả vẫn tốn thời gian. CPU phải đóng gói tham số và đưa lệnh vào hàng đợi của GPU, rồi GPU phải nhận lệnh và khởi động các block. Đo 1 000 kernel rỗng liên tiếp bằng CUDA thuần: CPU mất khoảng 3 µs để gửi mỗi kernel, và cả chuỗi mất **5,6–6,0 µs mỗi kernel** từ đầu tới cuối.

PyTorch còn đắt hơn. Trước khi tới kernel, một phép `x.add_(1.0)` đi qua Python, bộ điều phối (dispatcher) chọn bản cài đặt theo thiết bị và dtype, và phần kiểm tra shape. Thời gian mỗi phép theo kích thước tensor FP32:

| Số phần tử | 1 | $2^{16}$ | $2^{20}$ | $2^{22}$ | $2^{24}$ | $2^{26}$ |
|---|---|---|---|---|---|---|
| Eager (µs mỗi phép) | 9,6 | 11,4 | 9,0 | 19,0 | 352 | 1 402 |
| Phát lại bằng graph (µs mỗi phép) | 0,83 | 0,98 | 4,8 | 16,9 | 352 | 1 402 |

Từ 1 tới khoảng một triệu phần tử, hàng eager đi ngang ở 9–12 µs, dao động giữa các lần chạy: GPU xong việc trước khi lệnh kế tiếp tới. Đường cong chỉ dốc lên khi một kernel chạy lâu hơn lần gửi nó. Bước nhảy giữa $2^{22}$ và $2^{24}$ (thời gian gấp 18 lần cho số phần tử gấp 4) là chuyện khác: 64 MiB không còn vừa cache L2 của GPU, nên mỗi phép phải đi qua bộ nhớ (mục 13.2, bài 2). Hàng graph được giải thích ở phần sau.

## Khi nào giá đó đáng kể

GPU chạy **bất đồng bộ**: lời gọi trả về ngay khi lệnh vào hàng đợi, và CPU gửi tiếp trong lúc GPU đang tính. Gọi $\ell$ là thời gian gửi một kernel và $g_i$ thời gian GPU chạy kernel thứ $i$. Gọi $e_i$ là lúc kernel thứ $i$ xong, với $e_0 = 0$. Kernel $i$ bắt đầu khi đã được gửi **và** kernel trước đã xong:

$$e_i = \max(i\,\ell,\ e_{i-1}) + g_i$$

Với $n$ kernel giống nhau (trong bài này $n$ đếm kernel hoặc bước, không đếm token), có hai trường hợp:

- $g \ge \ell$: GPU luôn có việc chờ sẵn. Cả chuỗi mất $\ell + n g$; chỉ lần gửi đầu lộ ra.
- $g < \ell$: GPU luôn phải chờ. Cả chuỗi mất $n\ell + g$, và **gần như không phụ thuộc** tốc độ GPU.

Ví dụ $n = 1\,000$, $\ell$ = 9 µs. Kernel 20 µs: 20,0 ms, giá gửi gần như vô hình. Kernel 2 µs: 9,0 ms, GPU rảnh 78 % thời gian. Vậy câu hỏi không phải "gửi kernel tốn bao nhiêu" mà là "kernel của tôi dài hơn hay ngắn hơn lần gửi nó".

Bây giờ là một bước decode thật, $B$ = 1, 400 token đã cache, trọng số ngẫu nhiên. "Cận" là số byte trọng số chia cho 448 GB/s; "gửi" là lúc hàm Python trả về. Mọi thời gian tính bằng ms, trung vị của 60 lần. Một nửa số phép toán là view, không sinh kernel:

| Mô hình ($d$, số lớp) | Trọng số | Cận | Phép toán / kernel | Eager (gửi) | Graph | Biên dịch | Cả hai |
|---|---|---|---|---|---|---|---|
| 512, 8 | 0,08 GB | 0,18 | 577 / 284 | 6,1 (6,1) | 0,66 | 1,9 | 0,51 |
| 512, 24 | 0,17 GB | 0,39 | 1 713 / 844 | 17,5 (17,4) | 2,0 | 5,3 | 1,3 |
| 512, 48 | 0,32 GB | 0,71 | 3 417 / 1 684 | 41,6 (41,5) | 3,6 | 11,6 | 2,5 |
| 1 536, 24 | 1,31 GB | 2,9 | 1 713 / 844 | 19,6 (19,4) | 4,7 | 5,8 | 4,1 |
| 4 096, 8 | 4,54 GB | 10,1 | 577 / 284 | 12,6 (6,9) | 11,3 | 11,5 | 11,1 |
| 4 096, 16 | 8,03 GB | 17,9 | 1 145 / 564 | 21,9 (11,6) | 20,0 | 20,4 | 19,7 |

Đọc cột eager: mô hình 0,17 GB **chậm hơn** mô hình 4,54 GB. Ba hàng đầu cho biết vì sao. Chúng chỉ khác nhau số lớp, và thời gian đi theo số phép toán: 10–12 µs mỗi phép, bất kể 8 hay 48 lớp. Hàng thứ tư giữ nguyên số phép toán, tăng trọng số 7,5 lần, và chỉ chậm thêm 12 %. Ở cả bốn hàng, thời gian gửi bằng thời gian cả bước: GPU đang chờ CPU.

Hai hàng cuối có ít phép toán hơn nhưng mỗi kernel dài hơn, nên việc gửi xong từ giữa bước và thời gian nằm sát cận băng thông.

Khi CPU là nút cổ chai như vậy, mô hình $t_0 + \max(\dots)$ của mục 17.1 **không áp dụng**. Số hạng $t_0$ ở đó là phần *còn lại* sau khi việc gửi đã chồng lên thời gian GPU, không phải thời gian gửi; nó nhỏ khi kernel dài và không còn nghĩa khi kernel ngắn. Cách nhận ra trên máy của bạn: đo thời gian tới lúc hàm trả về, trước `torch.cuda.synchronize()`. Nếu nó gần bằng thời gian cả bước thì bước đó bị CPU giới hạn.

Mô hình nháp ở bài 1 dễ rơi vào chế độ này, vì nó nhỏ. Khi đó nó còn đắt hơn mức $t_0$ đã tính ở bài 1.

:::question launch-bound

## CUDA graph: ghi một lần, phát lại nhiều lần

Các bước decode gửi cùng một chuỗi kernel; chỉ **nội dung** của vài tensor (token, vị trí, cache) là khác. **CUDA graph** tận dụng điều đó: đặt stream vào chế độ ghi, chạy bước đó một lần (các kernel được ghi lại chứ không chạy), rồi từ đó mỗi lần gọi `replay()` gửi cả chuỗi bằng **một** lệnh.

```python
# cache: a StaticCache that holds the prompt except its last token
static_token = prompt[:, -1:].clone()                   # (B, 1)
position = torch.tensor([prompt_length - 1], device="cuda")

graph = torch.cuda.CUDAGraph()
with torch.no_grad(), torch.cuda.graph(graph):          # recorded, not executed
    logits = model(static_token, position, cache)       # reads the whole cache, mask built from position

generated = []
for _ in range(num_tokens):
    graph.replay()                                      # one step, on what the tensors hold now
    static_token.copy_(logits[:, -1:].argmax(-1))       # same address, new contents
    generated.append(static_token.clone())              # a copy: the next step overwrites static_token
    position.add_(1)                                    # a tensor: a Python int would stay frozen
```

Hai chỗ dễ sai. Lúc ghi chưa có gì được tính, nên lần `replay()` đầu tiên phải chạy với chính token lúc ghi. Và `position` phải là tensor được tăng tại chỗ: nếu là số nguyên Python, mọi bước sẽ ghi vào cùng một ô cache, với cùng một vị trí, mà không báo lỗi. Trên RTX 5060 Ti, với một mô hình nhỏ ba lớp ở FP64, 200 token của đoạn mã này khớp cả với eager lẫn với cách tính lại từ đầu.

Đo lại các phép trên: kernel rỗng trong graph chỉ còn 0,42 µs, ít hơn khoảng 14 lần, còn `add_` trên tensor nhỏ từ khoảng 10 µs còn dưới 1 µs. Trong bảng bước decode, lần gọi `replay()` chỉ giữ CPU 0,05–0,25 ms cho 284–1 684 kernel, cỡ 0,2 µs mỗi kernel. Nhưng từ $2^{24}$ phần tử, hai hàng của bảng bằng nhau. Graph xóa giá gửi, không xóa việc của GPU.

Ghi một graph trong bảng thường mất 11–33 ms (có một lần 193 ms). Số bước để hoàn vốn là

$$n \ge \frac{t_\text{ghi}}{t_\text{eager} - t_\text{phát lại}}$$

Mô hình 512 chiều, 24 lớp: ghi 14,9 ms, mỗi lần phát lại bớt 15,5 ms, nên hoàn vốn ngay ở bước đầu. Mô hình 4 096 chiều, 8 lớp: ghi 32,8 ms, bớt 1,24 ms, hoàn vốn sau 27 bước. Cả hai đều rẻ. Với `torch.compile` thì khác: lần gọi đầu của hai mô hình đó mất 14 và 9 **giây**, nên cần khoảng 1 200 và 8 800 bước.

## Cái gì bị đóng băng

Graph không biết gì về chương trình của bạn. Nó giữ danh sách kernel và tham số của chúng, trong đó tham số con trỏ là **địa chỉ**. Từ đó suy ra mọi quy tắc:

- **Địa chỉ cố định.** Dữ liệu mới phải được chép *vào* tensor cũ bằng `copy_`. Gán `static_token = new_token` chỉ đổi một tên biến Python; graph vẫn đọc địa chỉ cũ và cho kết quả cũ mà không báo lỗi. KV cache cũng vậy: `DynamicCache` tạo tensor mới mỗi bước nên không dùng được, `StaticCache` cấp phát sẵn thì được (mục 8.3–8.6, bài 4).
- **Cái giá của cache cố định.** Độ dài đã cache tăng sau mỗi bước mà shape thì không được đổi, nên attention đọc **cả** vùng cấp sẵn và che phần chưa dùng bằng mask. Với Llama 3 8B cấp sẵn 8 192 token, đó là 1,07 GB mỗi chuỗi mỗi bước, thay vì 52 MB ở 400 token. Bảng trên phát lại đúng một bước ở 400 token nên chưa tính phần này. Đo riêng nó với một mô hình 0,38 GB, 12 lớp, 8 chuỗi, 301 token đã cache: phát lại mất 2,4 ms khi cấp sẵn 512 token, 13,2 ms khi cấp sẵn 8 192.
- **Shape cố định.** Mỗi kernel nhớ số phần tử của lúc ghi.
- **Nhánh Python cố định.** `if step > 10:` được tính một lần lúc ghi. Phát lại không chạy dòng Python nào, nên `print`, đếm số, ghi log đều biến mất.
- **Không đọc giá trị về CPU trong lúc ghi.** `.item()`, `if tensor > 0:` đòi GPU đồng bộ, và trong chế độ ghi thì chưa có giá trị nào để đọc. Loại này thường báo lỗi ngay; các loại trên thì cho kết quả sai trong im lặng.
- **Đầu ra dùng chung.** `logits` là một vùng nhớ mà lần phát lại sau sẽ ghi đè. Cần giữ kết quả thì `clone()` trước.

Trọng số cũng nằm ở địa chỉ cố định: cập nhật tại chỗ bằng `param.copy_()` thì graph thấy, thay `param` bằng tensor mới thì không.

Vì hầu hết lỗi ở đây là im lặng, hãy so graph với eager trên vài đầu vào **khác** đầu vào lúc ghi, gồm cả batch nhỏ hơn và chuỗi dài hơn. So bằng đúng đầu vào lúc ghi thì cả bản sai cũng qua.

:::question frozen-in-graph

:::question replay-trace

## Nhiều kích thước batch

Batch của continuous batching (mục 19.1) đổi theo từng bước, còn shape của graph thì không. Cách làm chung là ghi sẵn graph cho vài kích thước, gọi là **bucket**. Batch 17 chuỗi dùng graph 24: chép 17 dòng thật, đệm 7 dòng, phát lại, lấy 17 dòng đầu. Batch lớn hơn mọi bucket thì chạy eager.

Đệm có đắt không? Đo một mô hình 16 lớp, $d$ = 2 048 (1,6 GB), 400 token đã cache mỗi chuỗi, thời gian mỗi bước theo ms:

| Batch | 1 | 8 | 16 | 24 | 32 | 64 |
|---|---|---|---|---|---|---|
| Eager | 10,1 | 10,3 | 9,9 | 11,1 | 10,4 | 13,3 |
| Phát lại | 4,7 | 5,6 | 6,4 | 7,5 | 8,4 | 11,3 |

Bucket 24 thay vì 16 đắt thêm khoảng 1 ms. Vậy đệm **không** miễn phí, dù ở đây số token đi qua trọng số, nhiều nhất 64, còn dưới điểm gãy (mục 17.1, bài 1): một dòng đệm đi qua attention như dòng thật và đọc cả vùng cache của nó. Tính ở 80 % băng thông, riêng lần đọc đó chiếm khoảng hai phần ba mức tăng từ 1 tới 64 dòng. Nhưng 7,5 ms vẫn ít hơn 10–11 ms của các bước eager cỡ đó, vốn không cần dòng đệm nào. Lợi thế này hẹp dần khi batch lớn và bước do GPU quyết định.

Các dòng đệm vẫn phải **vô hại**. Trong server thật chúng cần một chỗ trong cache để ghi mà không đè lên chuỗi nào, và giá trị cũ còn lại từ batch trước không được ảnh hưởng tới dòng thật.

**Bộ nhớ của graph.** Các tensor trung gian cũng nằm ở địa chỉ cố định, nên bộ cấp phát phải giữ chúng cho riêng graph. Mỗi graph một vùng thì tốn: 11 kích thước từ 1 tới 64 của mô hình trên giữ thêm 580 MiB, dùng chung thì chỉ 72 MiB, ghi từ lớn tới nhỏ hay ngược lại đều vậy. Các graph dùng chung một **pool** được khi không bao giờ chạy đồng thời và không graph nào cần đầu ra của graph khác sau khi graph kia đã chạy. Tài liệu PyTorch 2.16 nêu đúng điều kiện này, và lấy vLLM làm ví dụ.

**Chọn bucket nào?** Mục 1.2, bài 4 (quy hoạch động) đã giải bài toán này khi biết phân bố kích thước. vLLM 0.35.0 dùng một danh sách chung: 1, 2, 4, rồi bội của 8 tới 248, rồi từ 256 bước 16. Kích thước lớn nhất mặc định là $\min(2 \cdot \texttt{max\_num\_seqs} \cdot u,\ 512)$ trên phần lớn GPU, với $u$ là số token mỗi chuỗi trong một bước: 1 khi decode thường, $K + 1$ khi dùng speculative decoding. Tới 512 là 51 kích thước. Bước kiểm tra có $B(K+1)$ token, nên bật speculation với một $K$ mới là cần thêm graph mới. Đó là chỗ $t_v(K)$ của bài 1 nhảy bậc.

:::question bucket-choice

## Gộp kernel: bớt đường đi qua bộ nhớ

Xét chuỗi tám phép toán từng phần tử (pointwise) trên hai tensor $x$, $y$:

```python
h = x * y; h = h + x; h = silu(h); h = h * 0.5
h = h - y; h = tanh(h); h = h + 1.0; out = h * x
```

Chạy từng phép, mỗi kernel đọc đầu vào từ bộ nhớ và ghi đầu ra lại đó. Đếm: bốn phép hai ngôi chuyển 3 tensor mỗi phép, bốn phép một ngôi chuyển 2, tổng $4 \cdot 3 + 4 \cdot 2 = 20$ tensor. Gộp thành một kernel, mỗi phần tử chỉ cần đọc $x_i$, $y_i$ một lần, tính cả tám phép trong **thanh ghi**, và ghi $out_i$: 3 tensor. Dự đoán khi băng thông là nút cổ chai: nhanh hơn $20/3 = 6{,}67$ lần. Số phép tính không đổi; chỉ byte giảm.

Đo trên phần cứng (µs cả chuỗi, tensor FP32):

| Số phần tử | Từng phép | Từng phép, graph | Gộp | Gộp, graph | Từng phép / gộp |
|---|---|---|---|---|---|
| $2^{16}$ | 103 | 33 | 44 | 24 | 2,3 |
| $2^{20}$ | 133 | 68 | 50 | 31 | 2,7 |
| $2^{22}$ | 571 | 563 | 139 | 119 | 4,1 |
| $2^{24}$ | 3 479 | 3 519 | 552 | 546 | 6,3 |
| $2^{26}$ | 13 886 | 13 831 | 2 132 | 2 062 | 6,5 |

Tensor lớn: 6,3–6,5 lần, sát dự đoán 6,67, và graph không giúp gì. Tensor nhỏ: mức lợi còn 2,3 lần, vì ở đó thứ được bớt là số lần gửi, không phải byte. Tám lần gửi còn một mà không nhanh gấp tám: mỗi lần gọi hàm đã biên dịch mất 30–44 µs ở mọi cỡ từ $2^{10}$ tới $2^{18}$, bằng cỡ bốn phép eager. Vì vậy ở $2^{16}$ riêng graph còn nhanh hơn bản gộp.

Bộ nhớ đỉnh cũng giảm: bản từng phép cần hai tensor tạm cùng lúc, tính cả đầu ra; bản gộp chỉ cần đầu ra.

Trong một khối transformer, chỗ gộp được là RMSNorm, phần `silu(gate) * up` của SwiGLU, RoPE, và các phép cộng residual. Nhưng tensor ở đó, khi decode, chỉ có $B \cdot d$ phần tử: vài nghìn tới vài trăm nghìn. Chúng nằm ở vùng mà **số lần gửi** quyết định, không phải số byte.

Vì vậy ở decode, gộp kernel có ích chủ yếu vì bớt kernel, và khi đã có graph thì phần lợi thêm tùy mô hình: trong bảng bước decode, bước ngắn đi thêm 12–36 % ở bốn mô hình nhỏ, dưới 2 % ở hai mô hình lớn. Ở prefill và huấn luyện, tensor lớn hơn hàng nghìn lần, và khi đó số byte mới quyết định.

:::question fusion-bytes

## Khi nào được gộp

Hai phép toán gộp được thành một vòng lặp khi có **cùng không gian lặp** và phần tử $i$ của phép sau chỉ cần phần tử $i$ của phép trước. Từ đó:

- **Phép cần cả một hàng vào thì không**, như matmul và softmax. Matmul có kernel tối ưu riêng trong cuBLAS nên đứng một mình. Trình biên dịch thật đi xa hơn quy tắc này: Inductor gộp được một phép rút gọn (tổng, trung bình) với các phép pointwise quanh nó, nhờ vậy RMSNorm thành một kernel. Bài tập chỉ gộp pointwise.
- **Kết quả giữa được dùng ở nơi khác** thì vẫn gộp được, nhưng phải ghi ra. Phần lợi giảm một tensor.
- **Không được tạo vòng.** Nếu $a \to s \to c$ và $a \to c$, với $s$ là softmax, thì không thể gộp $a$ với $c$: kernel chung phải chạy cả trước lẫn sau $s$. Cách chọn trong bài tập, luôn ghép vào kernel **cuối cùng** tạo ra đầu vào, tránh vòng một cách tự nhiên, vì một phép toán không bao giờ được đặt trước thứ nó cần.

Ví dụ $a = \tanh(x)$, $b = \text{silu}(a)$, $s = \text{softmax}(a)$, $c = b + s$. Kernel 1 gồm $a$, $b$ và phải ghi cả hai; kernel 2 là $s$; $c$ đọc $b$ từ kernel 1 và $s$ từ kernel 2, kernel cuối là softmax nên $c$ đứng riêng. Ba kernel thay vì bốn.

Gộp kernel khác với việc gộp BatchNorm vào tích chập (mục 6.1, bài 2). Ở đó hai phép affine được nhân với nhau thành **trọng số mới**, bớt hẳn phép tính, và chỉ đúng khi suy luận. Ở đây phép tính giữ nguyên, chỉ đường đi của dữ liệu đổi. Kết quả vẫn có thể khác ở bit cuối, vì trình biên dịch được phép ghép nhân và cộng thành FMA, chỉ làm tròn một lần. Trong sáu mô hình trọng số ngẫu nhiên ở bảng bước decode, có một mô hình mà bản biên dịch chọn token khác bản eager.

:::question fuse-or-not

## torch.compile khi suy luận

`torch.compile` (mục 5.3, bài 2) làm cả hai bước: Dynamo bắt đồ thị từ bytecode Python, Inductor gộp các phép pointwise và sinh kernel Triton. Khi phục vụ, ba điều cần biết:

- **Lần gọi đầu rất lâu.** Sáu mô hình trong bảng mất từ 9 tới 29 giây, phần lớn để sinh và biên dịch kernel. Phải làm nóng server trước khi nhận request.
- **Guard và biên dịch lại.** Mã đã biên dịch kèm các điều kiện về shape, dtype và giá trị Python. Điều kiện sai thì biên dịch lại, giữa lúc đang phục vụ. Inductor có thể sinh mã cho shape động; CUDA graph thì luôn cần một bản cho mỗi shape.
- **Graph break** (`print`, `.item()`) cắt đồ thị, và phần ở giữa chạy eager.

Hai cột của bảng bước decode cho thấy graph và biên dịch là hai phần lợi riêng. Biên dịch bớt kernel (844 còn 363 với 24 lớp), nhưng vẫn gửi từng kernel; graph bớt giá mỗi lần gửi nhưng giữ nguyên số kernel. `mode="reduce-overhead"` của `torch.compile` làm cả hai.

vLLM 0.35.0 ghép chúng như sau. Chế độ mặc định của phiên bản này, `FULL_AND_PIECEWISE`, ghi một graph trọn bước cho batch chỉ có decode, và **từng mảnh** cho prefill cùng batch trộn, để attention, với độ dài đổi mỗi lần, chạy ngoài graph. `FULL_DECODE_ONLY` bỏ phần từng mảnh để tiết kiệm bộ nhớ, hợp với máy chỉ làm decode (mục 22.1). Ngoài Inductor, vLLM có các lượt gộp viết tay cho những cặp nó biết trước, chẳng hạn chuẩn hóa Q/K với RoPE, hay RMSNorm với lượng tử hóa (mục 21.1).

**Thứ tự nên thử** khi một bước chậm hơn cận của nó. Đo thời gian gửi so với thời gian cả bước. Nếu gần bằng nhau, dùng graph: ghi nhanh, chỉ cần để ý phần cache cấp sẵn phải đọc thêm. Nếu GPU bận suốt mà vẫn chậm, xem kernel nào chiếm thời gian (mục 14, bài 4): pointwise trên tensor lớn thì gộp; matmul và attention thì không công cụ nào trong bài này giúp, vì phần đó thuộc về lượng tử hóa (mục 21.1) hay batching (mục 19.1).

:::question compile-or-capture

## Bài tập

Bạn dựng cả hai công cụ trên một "GPU" bằng NumPy, trong đó thời gian do hàm chi phí tính ra: `fuse` chia chương trình thành kernel và khai đúng những gì phải qua bộ nhớ, `step_time` tính dòng thời gian của CPU và GPU, `Device` ghi và phát lại, `BucketRunner` phục vụ batch mọi kích thước. Các kernel ở đây là hàm NumPy thật, nên gộp sai hay quên ghi một kết quả giữa là thấy ngay ở giá trị.

Test kiểm tra: 200 chương trình ngẫu nhiên cho cùng kết quả trước và sau khi gộp, với đúng `reads` và `writes`; dòng thời gian ở cả hai chế độ và khi kernel dài ngắn xen kẽ; phát lại thấy nội dung mới ở địa chỉ cũ nhưng không thấy mảng mới hay nhánh mới; thiết bị thoát chế độ ghi cả khi bước báo lỗi; dòng đệm không rò vào kết quả; và mỗi kích thước chỉ được ghi một lần.

:::exercise graph-executor

## Tóm tắt

- Gọi một phép toán PyTorch tốn cỡ 10 µs CPU trên máy đo. Chỉ khi kernel ngắn hơn mức đó thì giá này mới lộ ra; khi ấy bước bị CPU giới hạn và mô hình chi phí của mục 17.1 không áp dụng.
- CUDA graph gửi cả bước bằng một lệnh, đổi lại đóng băng địa chỉ, shape và mọi nhánh Python. Lỗi thường là im lặng, nên phải so với eager trên đầu vào khác lúc ghi.
- Batch đổi kích thước thì dùng bucket; dòng đệm vẫn tốn lần đọc cache của nó, nhưng thường ít hơn giá của một bước eager. Speculation nhân số token mỗi chuỗi lên $K+1$ và cần thêm graph.
- Gộp kernel giảm byte qua bộ nhớ: đếm tensor vào ra trước và sau là dự đoán được mức lợi ở tensor lớn. Ở decode, tensor nhỏ, và phần lợi chính là bớt số kernel.
- Chọn công cụ theo số đo: thời gian gửi gần bằng cả bước thì dùng graph; GPU bận với pointwise trên tensor lớn thì gộp. `torch.compile` gộp kernel, và với `mode="reduce-overhead"` thì ghi cả graph; đổi lại lần gọi đầu mất 9–29 giây.
