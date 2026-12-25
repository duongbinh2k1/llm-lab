# Đồ thị tính toán: tape, bộ nhớ và các quy tắc của autograd

Mục 2.2, bài 1 đã dựng một engine autograd trên số vô hướng: mỗi `Value` nhớ các nút cha và một closure backward, `backward()` duyệt đồ thị theo thứ tự tô pô không đệ quy, và gradient được kiểm tra bằng sai phân trung tâm. Bài đó trả lời câu hỏi "tính gradient thế nào".

Bài này trả lời các câu hỏi mà một kỹ sư gặp khi chạy autograd thật: framework ghi lại **cái gì** trong lượt forward, giữ nó **bao lâu**, tốn **bao nhiêu bộ nhớ**, và những quy tắc nào (lá và nút trung gian, `requires_grad`, `no_grad`, `detach`, phép toán in-place) quyết định gradient nào được tính. Phần lớn lỗi hết bộ nhớ (out of memory, OOM) và lỗi "modified by an inplace operation" khi huấn luyện đến từ đúng những chỗ này. Mọi con số trong bài đo bằng PyTorch 2.16 trên CPU, float32.

## Define-by-run và đồ thị tĩnh

Có hai cách để một framework biết đồ thị tính toán. Cách thứ nhất, **đồ thị tĩnh** (define-and-run): người dùng mô tả cả đồ thị trước, framework phân tích, tối ưu rồi mới chạy. TensorFlow 1.x làm vậy; XLA (trình biên dịch mà JAX dùng khi gọi `jax.jit`) cũng làm việc trên một đồ thị đã biết trước. Ưu điểm là framework thấy toàn bộ phép tính, nên gộp được các phép toán, lên kế hoạch bộ nhớ, và chạy không cần Python.

Cách thứ hai, **define-by-run** (đồ thị động, eager): chương trình Python chạy bình thường, và mỗi phép toán vừa tính kết quả vừa **ghi** một nút vào đồ thị. Chainer (2015) và PyTorch đi theo cách này; TensorFlow 2 cũng chuyển sang eager làm mặc định. Bản ghi tuần tự các phép toán đã chạy gọi là **tape** (còn gọi là danh sách Wengert, theo bài báo về forward mode của Wengert, 1964); lượt backward đọc tape theo chiều ngược.

Hệ quả trực tiếp: điều khiển luồng bằng Python (`if`, vòng lặp có số lần phụ thuộc dữ liệu, đệ quy) không cần cú pháp đặc biệt, vì đồ thị chỉ là dấu vết của những gì **đã thực sự chạy**. Một vòng lặp sinh token chạy 7 lần cho chuỗi này và 12 lần cho chuỗi kia tạo hai đồ thị khác nhau, và mỗi lần gọi forward dựng một đồ thị **mới**.

Cái giá là framework không thấy trước phép tính: mỗi phép toán là một lời gọi Python riêng, và không có chỗ để gộp các phép toán. `torch.compile` lấy lại phần lợi của đồ thị tĩnh bằng cách bắt (capture) đồ thị từ chính bytecode Python lúc chạy, rồi biên dịch cả forward lẫn backward; khi gặp đoạn không bắt được, nó cắt đồ thị và quay về chạy eager.

## Tape ghi gì

Mỗi tensor sinh ra từ một phép toán có `grad_fn`, nút đã tạo ra nó. Nút đó trỏ về các nút của đầu vào qua `next_functions`:

```python
import torch

a = torch.tensor([1.0, 2.0], requires_grad=True)
b = a * 3
c = (b * b).sum()
print(c.grad_fn)                 # <SumBackward0 object at 0x...>
print(c.grad_fn.next_functions)  # ((<MulBackward0 object at 0x...>, 0),)
```

Đi tiếp vài bước sẽ gặp `AccumulateGrad`: nút đặc biệt gắn với một tensor **lá** (leaf, phần sau), có việc duy nhất là cộng gradient vào `.grad` của tensor đó. Khác với engine của mục 2.2, bài 1, đồ thị của PyTorch nối các **nút backward** với nhau, không nối các tensor: một tensor trung gian có thể bị giải phóng sau forward mà đồ thị vẫn còn, miễn là nút của nó giữ những gì backward cần.

Những gì nút giữ gọi là **saved tensors**: các giá trị lượt forward để lại cho lượt backward. Mỗi phép toán chỉ giữ đúng cái nó cần, và có thể đếm chính xác bằng `torch.autograd.graph.saved_tensors_hooks`. Đo trên tensor $1024 \times 1024$ float32 (4 MiB):

| Phép toán | Giữ lại | Lý do |
|---|---|---|
| `x + w`, `x * 2`, `x.sum()` | không gì | đạo hàm cục bộ là hằng số |
| `x * w` | cả `x` và `w` (8 MiB) | gradient theo `x` cần `w` và ngược lại |
| `x @ w` | cả `x` và `w` (8 MiB) | $\bar X = \bar Y W^\top$, $\bar W = X^\top \bar Y$ |
| `x.exp()`, `x.sigmoid()`, `x.tanh()`, `x.relu()` | **đầu ra** (4 MiB) | đạo hàm viết được qua đầu ra (mục 2.2, bài 1) |
| `x ** 2`, `gelu(x)` | **đầu vào** (4 MiB) | đạo hàm cần $x$ |
| `x.softmax(-1)`, `x.log_softmax(-1)` | đầu ra (4 MiB) | |

Việc giữ đầu vào hay đầu ra quyết định bộ nhớ, như phần sau cho thấy. Phép nhân còn có một tối ưu nữa: nếu `w` không cần gradient (trọng số đóng băng), `x @ w` chỉ cần giữ `w` để tính gradient theo `x`, không cần giữ `x`; đo được 4 MiB thay vì 8 MiB.

:::question saved-tensors

## Activation memory của một MLP

Tổng các saved tensors chính là **activation memory** mà mục 2.2, bài 1 nhắc tới. Thí nghiệm: 8 lớp `Linear(1024, 1024)` nối tiếp, mỗi lớp theo sau bởi một hàm kích hoạt, batch $B$ hàng, loss là trung bình bình phương đầu ra. Đếm các vùng nhớ **khác nhau** được giữ lại, không tính tham số (32 MiB):

| Hàm kích hoạt | $B = 512$ | $B = 2048$ |
|---|---|---|
| ReLU | 18 MiB (9 vùng nhớ) | 72 MiB |
| GELU | 34 MiB (17 vùng nhớ) | 136 MiB |

Mỗi vùng nhớ là một ma trận $B \times 1024$ float32, tức 2 MiB khi $B = 512$. Với ReLU, mỗi lớp chỉ thêm một vùng nhớ: đầu ra của ReLU vừa là thứ ReLU giữ, vừa là đầu vào mà lớp `Linear` tiếp theo giữ, và hai nút cùng trỏ vào **một** vùng nhớ. Cộng đầu vào của lớp đầu tiên là 9 vùng nhớ. GELU giữ đầu vào của nó (đầu ra của `Linear`), khác với đầu ra GELU mà lớp sau giữ, nên mỗi lớp tốn hai vùng nhớ: 17.

Hai quan sát quan trọng cho LLM. Thứ nhất, activation memory tỉ lệ với **số token trong batch** (ở đây $B$), còn tham số thì không: với $B = 2048$, activation (72 hay 136 MiB) đã vượt cả tham số. Trong một transformer, số token là batch nhân độ dài chuỗi, và mỗi lớp giữ hàng chục tensor cỡ (số token, $d$), cộng các ma trận attention nếu kernel attention không phải loại FlashAttention (mục 2.6, bài 4).

Korthikanti và cộng sự (2022) đếm chính xác cho một lớp GPT ở 16-bit, không song song hóa: mỗi token tốn $34d + 5\,n_\text{head} T$ byte, với $n_\text{head}$ head và độ dài chuỗi $T$ (bài báo viết $sbh(34 + 5as/h)$ cho cả batch). Phần $34d$ tương đương 17 tensor 16-bit cỡ (số token, $d$), tính cả các mặt nạ dropout 1 byte; phần $5\,n_\text{head} T$ là ma trận điểm số, softmax và mặt nạ dropout của attention, tăng theo độ dài chuỗi.

Thứ hai, lựa chọn kiến trúc ảnh hưởng tới bộ nhớ chứ không chỉ độ chính xác: đổi ReLU sang GELU gần gấp đôi activation memory của MLP này. Bài 2 trình bày cách đổi bộ nhớ lấy tính toán lại (gradient checkpointing).

Cơ chế hook dùng để đếm ở trên còn cho phép chuyển saved tensors đi chỗ khác. `torch.autograd.graph.save_on_cpu(pin_memory=True)` chép mỗi saved tensor sang RAM của CPU khi lưu, và chép lại lên GPU khi backward cần. Đó là **activation offloading**: đổi bộ nhớ GPU lấy băng thông PCIe, thay vì đổi lấy tính toán như gradient checkpointing.

:::question activation-memory

## Vòng đời của đồ thị

Đồ thị sống chừng nào còn một tham chiếu tới đầu ra (thường là biến `loss`), và giữ mọi saved tensors của nó. `loss.backward()` mặc định **giải phóng** saved tensors của mọi nút nó đi qua ngay khi dùng xong, để bộ nhớ của batch này trả lại trước batch sau. Sau đó, gọi `backward()` lần hai, hay đọc một saved tensor như `y.grad_fn._saved_result`, đều báo `RuntimeError: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed)`.

Truyền `retain_graph=True` thì đồ thị được giữ lại, cần khi phải chạy backward nhiều lần qua cùng một phần đồ thị (ví dụ hai loss dùng chung một encoder rồi gọi backward riêng từng loss).

Lỗi rò rỉ bộ nhớ hay gặp nhất đến từ đây, thường trong vòng lặp đánh giá:

```python
val_loss = 0
for batch in val_loader:                # forgot torch.no_grad()
    val_loss += model(batch)            # bug: val_loss is a tensor whose graph links every batch's graph
    # val_loss += model(batch).item()   # fine: a Python float, no graph
```

Không có `backward()` nào giải phóng gì, và `val_loss += ...` tạo một nút cộng mới mỗi vòng, nối đồ thị của mọi batch vào một chuỗi. Toàn bộ activation của mọi batch validation bị giữ cho tới khi `val_loss` bị xóa: bộ nhớ tăng tuyến tính theo số batch cho tới OOM.

Trong vòng lặp huấn luyện, cùng lỗi (`total_loss += loss`) giữ ít hơn vì backward đã giải phóng saved tensors trên đường nó đi qua, nhưng vẫn giữ các nút, và mọi nhánh không nằm trên đường backward (một metric tính từ activation chẳng hạn) giữ nguyên bộ nhớ của nó. Bài tập đo đúng hiện tượng này: cộng dồn bốn loss chưa backward giữ lại saved tensors của cả bốn đồ thị, cộng dồn bản `detach()` thì không giữ gì. Quy tắc: đánh giá luôn chạy trong `torch.no_grad()`, và mọi giá trị chỉ dùng để ghi log đi qua `.item()` hay `.detach()`.

:::question retain-graph

:::question leak-pattern

## Lá, nút trung gian và cộng dồn gradient

Một tensor là **lá** khi nó không có `grad_fn`: tham số và dữ liệu đầu vào do người dùng tạo ra. `.grad` chỉ được điền cho lá có `requires_grad=True`; tensor trung gian có `.grad` là `None` sau backward (PyTorch cảnh báo khi đọc nó), trừ khi đã gọi `retain_grad()` trên nó trước. Lý do là bộ nhớ: giữ gradient của mọi activation sẽ tốn thêm một lượng bằng activation memory. Với ví dụ ở trên, `a.grad` là `[18, 36]` ($c = 9\sum a_i^2$, nên $\partial c/\partial a_i = 18 a_i$) còn `b.grad` là `None`.

Gradient **cộng dồn** vào `.grad` qua các lần gọi backward (mục 2.2, bài 1 đã dùng điều này cho gradient accumulation). `optimizer.zero_grad()` từ PyTorch 2.0 mặc định đặt `.grad = None` thay vì ghi số 0: tiết kiệm một lần ghi cả bộ nhớ gradient, và lần backward sau gán thẳng thay vì cộng. Đo trên PyTorch 2.16: sau `zero_grad()`, `.grad` là `None`.

`requires_grad` lan truyền theo một quy tắc duy nhất: đầu ra của một phép toán cần gradient khi và chỉ khi **có ít nhất một** đầu vào cần gradient (và chế độ ghi gradient, grad mode, đang bật). Phép toán chỉ trên dữ liệu không dựng nút nào, không giữ gì. Đây là cách các tham số **đóng băng** tiết kiệm bộ nhớ và tính toán: với LoRA, trọng số gốc có `requires_grad=False`, nên autograd không tính $\bar W$ cho chúng (bỏ một trong hai phép nhân ma trận của backward, mục 2.2, bài 2) và các phép nhân chỉ giữ những gì cần cho gradient theo đầu vào.

Bốn công cụ để cắt đồ thị, dễ nhầm với nhau:

- `torch.no_grad()`: trong khối này không phép toán nào được ghi; đầu ra có `requires_grad=False`. Dùng cho đánh giá và cho bước cập nhật tham số.
- `torch.inference_mode()`: như `no_grad`, thêm việc bỏ cả bộ đếm phiên bản (phần sau) nên nhanh hơn một chút; đổi lại, tensor tạo trong đó không được giữ lại cho backward: dùng nó trong một phép tính có ghi đồ thị mà phép đó cần lưu nó (như `inf_t * w`) báo `RuntimeError: Inference tensors cannot be saved for backward`; phép không lưu gì (như `inf_t + w`) vẫn chạy.
- `x.detach()`: một tensor mới **dùng chung bộ nhớ** với `x` nhưng nằm ngoài đồ thị. Gradient không đi qua nó; dùng khi muốn một giá trị là hằng số với autograd (target của một loss, giá trị ghi log).
- `p.requires_grad_(False)`: đóng băng một lá vĩnh viễn, cho mọi lượt forward về sau.

:::question grad-modes

## Phép toán in-place và bộ đếm phiên bản

Phép toán in-place (`x.add_(1)`, `x.mul_(2)`, `x[0] = 5`, `relu(inplace=True)`) ghi đè lên bộ nhớ có sẵn: không cấp phát, nên tiết kiệm bộ nhớ. Nguy hiểm là ghi đè đúng một saved tensor mà backward sẽ cần. Autograd không chép saved tensors để phòng ngừa (sẽ gấp đôi activation memory); thay vào đó, mỗi vùng nhớ có một **bộ đếm phiên bản** (version counter, `x._version`) tăng 1 sau mỗi lần sửa in-place. Lúc lưu, nút ghi lại phiên bản hiện tại; lúc backward lấy ra, nó so sánh và báo lỗi nếu phiên bản đã đổi.

```python
z = torch.tensor([1.0, 2.0], requires_grad=True)
s = z.sigmoid()     # sigmoid saves its output s (version 0)
s.mul_(2)           # s._version becomes 1
s.sum().backward()  # RuntimeError: ... output 0 of Sigmoid, is at version 1; expected version 0 instead
```

Nếu thay `sigmoid` bằng `z + 1` thì không có lỗi: phép cộng không giữ gì, nên sửa đầu ra của nó không phá gradient nào; đo được `z.grad = [2, 2]`, đúng vì gradient của `mul_` cũng được ghi lại. Bộ đếm phiên bản là chung giữa một tensor và các view của nó, kể cả bản `detach()`: `s.detach().mul_(2)` cũng làm `s._version` tăng và gây cùng lỗi. Đây là cái bẫy khi sửa một tensor qua `detach()` hay `.data` để tránh autograd.

Hai quy tắc khác đến từ cùng cơ chế. Sửa in-place một **lá cần gradient** bị cấm hẳn khi đang ghi đồ thị (`a leaf Variable that requires grad is being used in an in-place operation`), vì phép đó phải được ghi vào đồ thị, biến lá thành một nút trung gian, và giá trị gốc mà gradient được tính theo bị ghi đè.

Cập nhật tham số của optimizer vì vậy chạy trong `no_grad`, và nó cũng tăng phiên bản: trong một mạng nhiều lớp, nếu gọi `optimizer.step()` **giữa** forward và backward (một lỗi thứ tự hay gặp khi viết vòng lặp gradient accumulation bằng tay), backward sẽ báo lỗi phiên bản cho chính các trọng số đã được giữ, thay vì âm thầm tính gradient tại giá trị cũ trộn giá trị mới. Riêng lớp đầu tiên nhận dữ liệu thô không giữ trọng số của nó (chỉ giữ đầu vào để tính $\bar W$), nên một mạng chỉ có lớp đó không báo gì.

:::question inplace-version

## Bài tập

Bài tập dựng một tape nhỏ bằng NumPy với đúng các quy tắc của bài:

- `Tensor` với `requires_grad`, `grad_fn`, `is_leaf` và `retain_grad`.
- `add`, `mul`, `exp`, `sigmoid`, `sum_all`, mỗi phép giữ đúng những gì bảng ở trên ghi.
- `backward` với `retain_graph`, giải phóng saved values; `saved_nbytes` đếm bộ nhớ đồ thị đang giữ.
- `no_grad`, `detach` dùng chung bộ nhớ và bộ đếm phiên bản; `add_`, `mul_` tăng phiên bản, và `RuntimeError` khi backward gặp một saved value đã bị sửa.

Engine không broadcast; bài 3 thêm broadcast, nhân ma trận và các phép toán khác.

Test kiểm tra gradient bằng sai phân trung tâm, số byte giữ lại của từng phép toán và của cả đồ thị trước và sau backward, rò rỉ khi cộng dồn loss, và từng kịch bản lỗi in-place của bài.

:::exercise tape-engine

## Tóm tắt

- Tape chỉ ghi những phép toán đã thực sự chạy, và mỗi nút chỉ giữ thứ backward của nó cần. Tổng các saved tensors là activation memory, tỉ lệ với số token trong batch; tham số thì không.
- Đồ thị sống chừng nào còn tham chiếu tới đầu ra. Giá trị chỉ để ghi log phải đi qua `.item()` hay `.detach()`, và đánh giá phải chạy trong `no_grad`.
- `.grad` chỉ được điền cho lá có `requires_grad=True`, và cộng dồn qua các lần backward.
- Sửa in-place một tensor trung gian an toàn khi không nút nào đã giữ tensor đó; bộ đếm phiên bản, chung với mọi view và bản `detach()`, biến gradient sai thành một lỗi.
- Bài 2 đổi activation memory lấy tính toán bằng gradient checkpointing.
