# Tensor và nn.Module

Mục 5.1 dựng một engine autograd cho tensor bằng NumPy, mục 5.2 dùng NumPy và backward viết tay để hiểu MLP, khởi tạo và optimizer. Từ bài này trở đi ta làm việc với PyTorch, công cụ mà mọi mục sau (tokenizer ở mục 7.1, transformer ở mục 8.2, GPT nhỏ ở mục 8.7) dùng. Phần autograd của PyTorch dựa trên cùng nguyên lý với engine đã viết ở mục 5.1 (đồ thị dựng khi chạy, saved tensors, backward theo thứ tự tô pô), nên bài này tập trung vào những thứ engine đó không có: cách một tensor PyTorch khác mảng NumPy, và cách `nn.Module` tổ chức tham số, buffer, trạng thái lưu trữ, chế độ train/eval và hook.

Phần lớn lỗi khó tìm khi huấn luyện LLM nằm ở đúng những chỗ này: một tham số không được đăng ký nên không được huấn luyện, một ma trận dùng chung bị đếm hai lần, một checkpoint nạp thiếu khóa mà không ai báo.

## Tensor của PyTorch so với mảng NumPy

Về cấu trúc, một tensor giống một `ndarray` (mục 3.1, bài 1): một vùng nhớ (storage) cộng với shape, stride và offset; `t.stride()` đếm theo phần tử thay vì byte, `view`, `transpose`, `expand` là view, còn `contiguous()` chép khi cần. Bảng đối chiếu ở cuối mục 3.1, bài 1 vẫn đúng. Khác biệt nằm ở bốn chỗ.

**dtype mặc định là float32.** `torch.tensor([0.1])` cho `float32`, còn `np.array([0.1])` cho `float64`. Số nguyên thì cả hai đều mặc định `int64`. Mạng nơ-ron không cần 16 chữ số thập phân, và float32 chỉ tốn một nửa bộ nhớ so với float64 (mục 2.6, bài 1); trong bài tập của module này ta vẫn dùng float64 ở test để so sánh tới $10^{-12}$.

**Quy tắc ép kiểu khác NumPy.** Một tensor nguyên cộng với số Python `0.5` cho `float32` (dtype mặc định), còn NumPy cho `float64`. Một tensor 0 chiều không kéo dtype của tensor nhiều chiều cùng loại lên: `torch.ones(2) + torch.tensor(1.0, dtype=torch.float64)` vẫn là `float32`, nhưng cộng với `torch.ones(1, dtype=torch.float64)` (một chiều, một phần tử) thì thành `float64`. Quy tắc này để một hằng số float64 lỡ tay không biến cả mô hình float32 thành float64.

**Chia sẻ bộ nhớ với NumPy.** `torch.from_numpy(a)` và `t.numpy()` (trên CPU) dùng chung storage: ghi vào tensor thì mảng đổi theo. `torch.tensor(a)` luôn chép. `from_numpy` giữ dtype của mảng, nên một mảng float64 từ NumPy đi vào mô hình float32 sẽ báo lỗi dtype ở lớp `Linear` đầu tiên.

**Thiết bị (device).** Mỗi tensor nằm trên một thiết bị (`cpu`, `cuda:0`...), và mọi phép toán đòi các toán hạng cùng thiết bị. `t.to("cuda")` chép sang GPU và trả về tensor mới; tensor cũ không đổi. Các phép toán trên GPU chạy bất đồng bộ, nên đo thời gian phải gọi `torch.cuda.synchronize()` (mục 3.3, bài 3 đã nói về cách đo đúng). Toàn bộ module này chạy trên CPU, nhưng mọi đoạn code đều chạy được trên GPU chỉ bằng cách đổi thiết bị.

:::question dtype-defaults

## nn.Module: đăng ký tham số và module con

Một `nn.Module` là một đối tượng Python có ghi đè `__setattr__`. Gán một `nn.Parameter` (một tensor có `requires_grad=True` được đánh dấu là tham số) làm thuộc tính thì nó được **đăng ký** vào `_parameters`; gán một `nn.Module` thì nó được đăng ký thành module con. Mọi thao tác trên cả cây đều dựa vào sổ đăng ký này: `parameters()`, `named_parameters()`, `to()`, `state_dict()`, `train()`, `zero_grad()`. Tên đầy đủ ghép từ đường đi trong cây, như `layers.0.weight`, và thứ tự là thứ tự đăng ký.

Hệ quả trực tiếp: một danh sách Python thường **không** được đăng ký. Thí nghiệm với ba lớp `nn.Linear(4, 4)`: để trong `self.layers = [ ... ]` thì `parameters()` đếm được 0 tham số; để trong `nn.ModuleList` thì đếm được 60. Bản dùng list vẫn chạy forward bình thường, nhưng optimizer không thấy các lớp đó, `to("cuda")` không chuyển chúng và `state_dict()` không lưu chúng. Dùng `nn.ModuleList` hay `nn.ModuleDict` cho mọi tập hợp module con.

**Khởi tạo mặc định.** `nn.Linear(d_in, d_out)` khởi tạo cả weight lẫn bias theo phân phối đều trên $[-1/\sqrt{d_\text{in}},\ 1/\sqrt{d_\text{in}}]$ (đo với $d_\text{in} = 1024$: phần tử lớn nhất 0,031246, cận 0,03125), còn `nn.Embedding` khởi tạo $\mathcal{N}(0, 1)$. Mục 5.2, bài 2 giải thích cách chọn phương sai khởi tạo; ở đây chỉ cần biết rằng mặc định của PyTorch không phải lựa chọn của các mô hình ngôn ngữ, và cấu hình như GPT-2 tự khởi tạo lại với độ lệch chuẩn 0,02.

Khoảng cách đó không nhỏ. Với mô hình `TinyLM` của bài tập (embedding dùng chung với lớp đầu ra, phần sau), từ vựng 1 000 token, đo loss ban đầu trên token đích ngẫu nhiên:

| $d_\text{model}$ | độ lệch chuẩn logit, $\mathcal{N}(0,1)$ | loss, $\mathcal{N}(0,1)$ | loss, độ lệch chuẩn 0,02 |
|---|---|---|---|
| 64 | 11,5 | 62,4 | 6,907 |
| 256 | 24,3 | 255,7 | 6,905 |
| 768 | 46,3 | 767,2 | 6,919 |

Một mô hình chưa học gì nên có loss gần $\ln V = \ln 1000 \approx 6{,}908$ (dự đoán đều, mục 2.3, bài 3). Với $\mathcal{N}(0, 1)$, logit của chính token đầu vào bằng $\lVert e \rVert^2 \approx d_\text{model}$, nên mô hình gần như chắc chắn rằng token tiếp theo lặp lại token hiện tại, và loss xấp xỉ $d_\text{model}$. Kiểm tra loss ở bước 0 so với $\ln V$ là kiểm tra rẻ nhất có thể làm trước một lần huấn luyện.

:::question init-loss

## Parameter, buffer và state_dict

Không phải trạng thái nào của module cũng là tham số. **Buffer** (tensor trạng thái của module) là tensor thuộc về module nhưng không được optimizer cập nhật: thống kê chạy của BatchNorm (mục 5.2, bài 2), bảng vị trí, mask nhân quả (causal mask) của attention, bảng cos/sin của RoPE (mục 8.1, bài 2). Đăng ký bằng `self.register_buffer("name", tensor)`. Buffer đi theo module khi gọi `to()` và mặc định có mặt trong `state_dict()`; với `persistent=False` thì không được lưu, hợp với những gì tính lại được từ cấu hình như bảng vị trí hay mask.

Ba cách giữ một tensor hành xử khác nhau. Thí nghiệm với một module có `lin = nn.Linear(2, 2)`, một buffer `scale` và một thuộc tính tensor thường `plain`, rồi gọi `.double()`: weight và buffer thành float64, còn `plain` vẫn float32; `state_dict()` chỉ có `scale`, `lin.weight`, `lin.bias`. Tensor thường bị bỏ quên ở thiết bị cũ là nguồn quen thuộc của lỗi "expected all tensors to be on the same device". Lưu ý thêm: `.double()` hay `.half()` chỉ đổi tensor **dấu phẩy động**; một buffer nguyên như `torch.arange(max_len)` vẫn là `int64`.

**state_dict** là một từ điển phẳng từ tên đầy đủ tới tensor, gồm tham số và buffer persistent. Đây là định dạng của mọi checkpoint. `load_state_dict(sd)` mặc định `strict=True`: thiếu khóa (missing) hay thừa khóa (unexpected) đều báo lỗi, và khác shape luôn báo lỗi, kể cả khi số phần tử bằng nhau (ma trận $3 \times 2$ nạp vào chỗ $2 \times 3$). Với `strict=False`, hàm trả về danh sách khóa thiếu và thừa thay vì báo lỗi, và **không** nạp gì cho các khóa đó: một checkpoint có tiền tố `module.` (do `DistributedDataParallel` bọc mô hình, mục 23.1, bài 2) nạp với `strict=False` không nạp được tham số nào mà không báo gì. Luôn kiểm tra hai danh sách trả về.

**Weight tying.** Nhiều mô hình ngôn ngữ dùng chung ma trận embedding $E \in \mathbb{R}^{V \times d}$ làm ma trận của lớp đầu ra (`lm_head.weight = embed.weight`): cùng một `Parameter`, nhận gradient từ cả hai chỗ dùng (gradient của nó là tổng hai đóng góp, như mọi nút có nhiều nhánh trong đồ thị, mục 5.1, bài 3). `parameters()` và `named_parameters()` bỏ trùng theo danh tính đối tượng, nên tham số dùng chung xuất hiện một lần dưới tên đăng ký đầu tiên; `state_dict()` thì có **cả hai** khóa, trỏ tới cùng storage. Đếm tham số bằng cách cộng `numel()` trên `state_dict()` sẽ đếm $E$ hai lần.

Với GPT-2 bản nhỏ ($V = 50\,257$, $d = 768$, ngữ cảnh 1 024, 12 lớp), mỗi lớp transformer có $4d^2 + 4d$ tham số attention, $8d^2 + 5d$ tham số MLP và $4d$ của hai LayerNorm, tổng 7 087 872; cộng embedding token $Vd = 38\,597\,376$, embedding vị trí $1024 \cdot 768$ và LayerNorm cuối, ra **124 439 808**, con số 124M quen thuộc. Không dùng chung thì thêm $Vd$ nữa, thành 163 037 184: embedding chiếm 31 % tham số của mô hình nhỏ này. Với mô hình lớn, tỉ lệ đó nhỏ đi, và nhiều mô hình lớn không dùng chung.

:::question registration

:::question tied-count

## Chế độ train và eval

Mỗi module có cờ `training`. `model.train()` và `model.eval()` đặt cờ này cho **cả cây** module con. Chỉ một số lớp đọc nó: `Dropout` (tắt khi eval), `BatchNorm` (khi train dùng thống kê của batch và cập nhật thống kê chạy; khi eval dùng thống kê chạy). LayerNorm và RMSNorm không phụ thuộc chế độ.

Chế độ và autograd là hai công tắc độc lập. Một mạng ở chế độ eval vẫn cho đầu ra có `requires_grad=True`, tức vẫn dựng đồ thị và giữ activation. Ngược lại, trong `torch.no_grad()`, một `Dropout` ở chế độ train vẫn đặt ngẫu nhiên các phần tử về 0 và nhân phần còn lại với $1/(1-p) = 2$ (với $p$ mặc định 0,5). Đánh giá mô hình cần **cả hai**: `eval()` để kết quả tất định, và `no_grad()` hay `inference_mode()` để không tốn bộ nhớ cho đồ thị (bài 2). Quên `eval()` thì loss validation dao động theo dropout; quên `train()` sau khi đánh giá thì phần huấn luyện còn lại chạy không có dropout.

:::question train-eval

## Hook

Hook là hàm được module hay tensor gọi tại một thời điểm cố định, cho phép quan sát hay sửa giá trị mà không đổi code của mô hình:

- `module.register_forward_pre_hook(fn)`: gọi trước `forward`, với đầu vào.
- `module.register_forward_hook(fn)`: gọi sau `forward`, với đầu vào và đầu ra; trả về giá trị khác `None` thì giá trị đó thay đầu ra.
- `tensor.register_hook(fn)`: gọi khi gradient theo tensor đó được tính trong backward; trả về tensor khác thì thay gradient.
- `module.register_full_backward_hook(fn)`: gọi với gradient theo đầu vào và đầu ra của module.

Ứng dụng thực tế: ghi lại thống kê activation theo từng lớp để phát hiện activation phình to trước một loss spike, tìm lớp đầu tiên sinh NaN, lấy đặc trưng ở một lớp giữa, đo chuẩn gradient theo lớp. Mỗi hàm `register_*` trả về một handle; `handle.remove()` gỡ hook. Hook quên gỡ sẽ chạy ở mọi bước sau đó, giữ tham chiếu tới tensor (rò rỉ bộ nhớ) và làm chậm mô hình, nên code đăng ký hook tạm thời luôn gỡ trong `finally`. Thống kê nên tính trên `detach()` và ở float64: trung bình của bốn số float32 $[2^{24}, 1, 1, 1]$ là $4\,194\,304{,}75$, nhưng cộng trong float32 thì các số 1 bị nuốt (mục 2.6, bài 2).

:::question hook-kinds

:::question hook-order

## Nhóm tham số cho optimizer

Mục 4.1, bài 3 và mục 2.2, bài 3 đã giải thích vì sao bias và hệ số khuếch đại $\gamma$ của LayerNorm thường không bị weight decay. Trong PyTorch, điều đó thành **nhóm tham số** (param groups): optimizer nhận một danh sách từ điển, mỗi từ điển có `"params"` và các siêu tham số riêng cho nhóm đó. Quy tắc đơn giản mà nanoGPT của Karpathy dùng là theo số chiều: tham số có `ndim >= 2` (ma trận của lớp tuyến tính, embedding) có decay, tham số một chiều (bias, $\gamma$ và $\beta$ của chuẩn hóa) thì không. Quy tắc theo số chiều không phụ thuộc vào cách đặt tên, nên không cần sửa khi đổi kiến trúc.

Hai lỗi hay gặp. Một tham số xuất hiện trong hai nhóm làm `torch.optim` báo `ValueError` ("some parameters appear in more than one parameter group"); dựng nhóm từ `named_parameters()` thì tham số dùng chung chỉ xuất hiện một lần. Và tham số bị đóng băng (`requires_grad=False`, ví dụ khi fine-tune chỉ một phần mô hình) nên bị loại khỏi optimizer, để không tốn bộ nhớ trạng thái Adam cho chúng (mục 5.2, bài 3).

Thứ tự dựng cũng quan trọng: optimizer giữ tham chiếu tới các đối tượng `Parameter`, nên mọi thao tác tạo tham số mới (nối dây weight tying, thay một lớp) phải xong trước khi tạo optimizer.

## Bài tập

Bài tập dựng một mô hình ngôn ngữ nhỏ và các công cụ quanh `nn.Module`:

- `TinyLM`: embedding token và vị trí, một khối MLP có LayerNorm và residual, lớp đầu ra dùng chung ma trận với embedding, bảng vị trí là buffer không persistent.
- `count_parameters`: đếm tham số, tham số dùng chung đếm một lần.
- `split_decay` và `decay_groups`: chia tham số theo số chiều thành hai nhóm cho AdamW.
- `activation_stats`: thống kê đầu ra của từng lớp bằng forward hook, gỡ hook kể cả khi forward báo lỗi.
- `state_dict_report`: liệt kê khóa thiếu, khóa thừa và khóa khác shape giữa một state_dict và mô hình.

Test kiểm tra tên và thứ tự tham số, weight tying (cả gradient), so forward với một bản tính độc lập từ các tensor thô, kiểm tra AdamW chỉ decay nhóm đầu, và kiểm tra hook được gỡ.

:::exercise module-anatomy

## Tóm tắt

- `nn.Module` chỉ thấy những gì đã đăng ký. Lớp nằm trong list Python thường vẫn chạy forward, nhưng không được huấn luyện, không được chuyển thiết bị và không được lưu.
- Với `strict=False`, `load_state_dict` bỏ qua khóa không khớp mà không báo lỗi: luôn đọc danh sách khóa thiếu và thừa.
- Loss ở bước 0 nên gần $\ln V$. Lớn hơn hẳn nghĩa là logit khởi tạo quá lớn, như khi embedding $\mathcal{N}(0, 1)$ dùng chung với lớp đầu ra.
- `eval()` và `no_grad()` là hai công tắc độc lập; đánh giá cần cả hai.
- Nối weight tying và thay lớp xong rồi mới tạo optimizer, vì nó giữ tham chiếu tới các `Parameter`. Bài 2 dựng vòng lặp huấn luyện quanh mô hình.
