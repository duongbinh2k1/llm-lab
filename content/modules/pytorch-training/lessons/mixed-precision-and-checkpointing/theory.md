# Mixed precision, checkpoint và activation checkpointing

Bài 2 có một vòng lặp huấn luyện đúng. Bài này làm cho nó chạy được ở quy mô thật: **mixed precision** để tính nhanh hơn và tốn ít bộ nhớ hơn mà không mất độ chính xác cần thiết, **checkpoint** để một lần huấn luyện kéo dài nhiều ngày sống sót qua sự cố và chạy tiếp như chưa từng dừng, và **activation checkpointing** để đổi một phần tính toán lấy bộ nhớ activation. Cả ba đều là chuyện bắt buộc khi huấn luyện LLM, và cả ba đều có những lỗi không báo gì: mô hình vẫn chạy, loss vẫn giảm, nhưng kết quả không còn là thứ ta tưởng.

## Vì sao mixed precision

Mục 2.6, bài 1 đã so sánh ba định dạng: FP32 (8 bit mũ, 23 bit định trị), FP16 (5 và 10, số lớn nhất 65 504, subnormal nhỏ nhất $2^{-24} \approx 6 \times 10^{-8}$) và BF16 (8 và 7, phạm vi như FP32 nhưng chỉ khoảng 2–3 chữ số thập phân). Tensor core của GPU nhân ma trận 16 bit nhanh hơn FP32 nhiều lần, và activation 16 bit tốn một nửa bộ nhớ và băng thông. Nhưng huấn luyện **toàn bộ** ở 16 bit thì hỏng. Công thức mixed precision (Micikevicius và cộng sự, 2018) giữ phần cần độ chính xác ở FP32:

- **Bản chính (master weights) của trọng số ở FP32**; mỗi forward dùng bản sao 16 bit của chúng.
- **Phép nhân ma trận ở 16 bit**, cộng dồn bên trong kernel ở FP32.
- **Các phép nhạy cảm ở FP32**: softmax, log, exp, chuẩn hóa, loss, các phép tổng lớn.
- **Loss scaling** khi dùng FP16, để gradient nhỏ không rơi xuống dưới phạm vi của FP16.

## Vì sao bản chính của trọng số phải ở FP32

Mục 5.2, bài 3 đã đo vì sao trọng số không thể chỉ lưu ở BF16: quanh 1 các số BF16 cách nhau $2^{-7}$, nên một cập nhật nhỏ hơn $2^{-8}$ bị làm tròn mất, và với learning rate $10^{-4}$ phần lớn trọng số không đổi sau mỗi bước. Hệ quả cụ thể với Adam, nơi mỗi tham số đi một bước cỡ learning rate $\eta$ (mục 2.2, bài 3): hệ số khuếch đại $\gamma$ của RMSNorm (mục 5.2, bài 2), khởi tạo bằng 1, không bao giờ học được với $\eta = 3 \times 10^{-4}$ nếu lưu ở BF16, trong khi trọng số của ma trận, cỡ 0,02, nhận bước tương đối $3 \times 10^{-4}/0{,}02 = 1{,}5\,\%$ và vẫn học.

Autocast tránh vấn đề này bằng cách không đụng tới kiểu của tham số: trọng số, gradient và trạng thái optimizer đều ở FP32, chỉ bản sao dùng cho phép nhân là 16 bit. Vì vậy autocast **không** giảm bộ nhớ của tham số và gradient: với AdamW vẫn là $4 + 4 + 8 = 16$ byte mỗi tham số (cùng tổng với cách trọng số BF16 cộng bản chính FP32 của mục 5.2, bài 3, nhưng chia khác), cộng các bản sao BF16 tạm thời. Thứ autocast tiết kiệm là activation lưu cho backward và băng thông.

:::question autocast-memory

## autocast

`torch.autocast(device_type, dtype)` là một context manager: bên trong nó, mỗi phép toán đã được đăng ký sẽ tự ép đầu vào sang dtype quy định cho phép đó. Tham số vẫn là FP32; autocast tạo bản sao 16 bit (và giữ lại trong suốt context) khi một lớp `Linear` cần. Theo tài liệu PyTorch 2.16:

- **CUDA, chạy ở 16 bit**: `linear`, `matmul`, `mm`, `bmm`, `addmm`, các phép tích chập và vài lớp RNN.
- **CUDA, chạy ở FP32**: `softmax`, `log_softmax`, `layer_norm`, `group_norm`, `exp`, `log`, `pow`, `sum`, `cumsum`, `prod`, `norm`, và các loss như `cross_entropy`, `nll_loss`, `mse_loss`.
- **CPU, chạy ở BF16**: `linear`, `matmul`, `mm`, `bmm`, `addmm`, tích chập, `scaled_dot_product_attention`.
- **CPU, chạy ở FP32**: các loss (`nll_loss`, `cross_entropy_loss`, `mse_loss`...), các phép đại số tuyến tính (`linalg_*`, `svd`, `inverse`), FFT. Danh sách này **không** có `softmax` hay `layer_norm`.
- Phép không có trong danh sách nào chạy ở dtype rộng nhất của các đầu vào (quy tắc ép kiểu thường).

Chạy thử trên CPU với BF16: đầu ra của `Linear` là `bfloat16`; `softmax`, `log_softmax`, `layer_norm` và `exp` trên đầu vào BF16 cho BF16 (khác CUDA, nơi chúng chạy ở FP32); `cross_entropy` và `mse_loss` cho FP32; cộng một tensor BF16 với một tensor FP32 cho FP32. Gradient của tham số là FP32, vì tham số là FP32. Backward phải gọi **ngoài** context; mỗi phép backward tự chạy ở dtype của phép forward tương ứng.

**Sai số.** Nhân một ma trận $256 \times 1024$ với một ma trận $1024 \times 256$: trong autocast BF16, sai số tương đối của kết quả so với FP64 là $2{,}9 \times 10^{-3}$; ở FP32 là $5{,}7 \times 10^{-7}$. Chỉ làm tròn hai đầu vào xuống BF16 rồi nhân ở FP64 đã cho $2{,}3 \times 10^{-3}$; phần còn lại đến từ việc làm tròn kết quả về BF16 (đầu ra của autocast là BF16), còn phép cộng dồn ở FP32 gần như không thêm sai số. Mạng nơ-ron chịu được sai số cỡ $10^{-3}$ ở mỗi lớp; các phép nhạy cảm (softmax trên hàng nghìn logit, tổng của loss) thì không, nên chúng được để ở FP32.

**TF32.** Trên GPU NVIDIA từ thế hệ Ampere, phép nhân ma trận FP32 có thể chạy trên tensor core (mục 13.2, bài 3) ở định dạng TF32: đầu vào được làm tròn còn 10 bit định trị như FP16, giữ 8 bit mũ của FP32, và cộng dồn ở FP32.

Trong PyTorch 2.16, phép nhân ma trận FP32 mặc định **không** dùng TF32 (`torch.get_float32_matmul_precision()` trả về `"highest"`, `torch.backends.cuda.matmul.allow_tf32` là `False` từ PyTorch 1.12), còn tích chập qua cuDNN thì có (`torch.backends.cudnn.allow_tf32` là `True`). `torch.set_float32_matmul_precision("high")` cho phép TF32 cho phép nhân ma trận. Vì vậy cùng một code "FP32" có thể cho sai số khác nhau giữa hai cấu hình; khi so với một bản tham chiếu FP32 trên GPU, kiểm tra các cờ này trước.

:::question autocast-dtypes

Một lưu ý cho CPU: đường tính BF16 tối ưu của PyTorch trên CPU cần CPU có lệnh BF16. Khi container Lab chạy trên một máy Mac (ARM, qua Podman) không có lệnh đó, PyTorch cảnh báo "mkldnn_matmul bf16 path needs a cpu with bf16 support" rồi chuyển sang đường tính BLAS thông thường. Kết quả vẫn đúng, nên bài tập dùng autocast trên CPU để kiểm tra tính đúng, không để đo tốc độ.

## FP16 và loss scaling

Với FP16, vấn đề ở đầu bên kia của phạm vi: gradient nhỏ. Số normal nhỏ nhất của FP16 là $2^{-14} \approx 6{,}1 \times 10^{-5}$; dưới đó là vùng subnormal, nơi độ chính xác tương đối giảm dần (mục 2.6, bài 1), và từ $2^{-25}$ trở xuống thì thành 0. Với một MLP 3 lớp tuyến tính ($64 \to 256 \to 256 \to 10$, GELU) và 4 096 ví dụ có nhãn ngẫu nhiên, huấn luyện bằng AdamW, khi chuyển gradient FP32 sang FP16:

| | trung vị $\lvert g \rvert$ | rơi vào subnormal | thành 0 |
|---|---|---|---|
| bước 0, không scale | $6{,}5 \times 10^{-5}$ | 47 % | 0,02 % |
| bước 300, không scale | $2{,}7 \times 10^{-6}$ | 98,8 % | 0,66 % |
| bước 300, scale $2^{16}$ | | 0,02 % | 0 |

Khi mô hình khớp dần dữ liệu huấn luyện (ở đây nó học thuộc nhãn ngẫu nhiên, loss khoảng 0,003 ở bước 300), gradient nhỏ đi và gần như toàn bộ rơi xuống vùng subnormal. **Loss scaling** nhân loss với $S$ trước backward: theo quy tắc chuỗi, mọi gradient cũng được nhân với $S$ và được đẩy lên vùng normal. Trước khi dùng, gradient được chia lại cho $S$ (unscale) ở FP32. Với $S = 2^{16}$, gradient lớn nhất ở bước 300 là $1{,}1 \times 10^{-4} \times 65\,536 \approx 7{,}3$, còn xa 65 504.

**Loss scaling động.** $S$ quá lớn thì gradient tràn thành `inf`; quá nhỏ thì không đủ. `torch.amp.GradScaler` dò $S$ bằng một máy trạng thái đơn giản, với mặc định `init_scale` 65 536, `growth_factor` 2, `backoff_factor` 0,5, `growth_interval` 2 000:

- Có `inf` hay `NaN` trong gradient: **bỏ qua** bước optimizer, $S \leftarrow S/2$, đặt lại bộ đếm.
- Không có: tăng bộ đếm; sau 2 000 bước sạch liên tiếp, $S \leftarrow 2S$ và đặt lại bộ đếm.

Một bước bị bỏ qua chỉ mất một batch, và ở trạng thái ổn định thường chỉ khoảng một bước trên mỗi 2 000 bị bỏ qua, khi scaler thử tăng gấp đôi $S$ và bị tràn. Thứ tự trong một bước rất quan trọng: backward trên loss đã nhân $S$, **unscale** gradient, rồi mới clip (ngưỡng clip áp lên gradient thật, không phải gradient đã nhân $S$), rồi step nếu không có `inf`, cuối cùng cập nhật $S$.

Với BF16 thì không cần loss scaling: phạm vi của nó như FP32, nên gradient nhỏ không rơi xuống 0. Đó là lý do huấn luyện LLM hiện nay gần như luôn dùng BF16, và các ví dụ BF16 trong tài liệu PyTorch chỉ dùng autocast, không GradScaler.

:::question scaler-trace

:::question amp-order

## Lưu và chạy tiếp từ checkpoint

Một lần huấn luyện dài sẽ bị ngắt: máy hỏng, bị giành tài nguyên, hết thời gian đặt chỗ. Mục tiêu là chạy tiếp sao cho kết quả **giống từng bit** với lần chạy không bị ngắt; khi đó mọi khác biệt sau này đều có nguyên nhân thật, không phải do checkpoint. Trạng thái cần lưu:

- **Mô hình**: `model.state_dict()`.
- **Optimizer**: $m$, $v$ và số bước của Adam. Với mô hình 814 848 tham số, state_dict của mô hình khi lưu bằng `torch.save` chiếm 3,11 MiB, của AdamW 6,22 MiB, gấp đôi, đúng hai tensor FP32 mỗi tham số.
- **Scheduler** (bước hiện tại của lịch learning rate) và **loss scaler**.
- **Trạng thái các bộ sinh ngẫu nhiên**: PyTorch CPU (`torch.get_rng_state()`), mỗi GPU (`torch.cuda.get_rng_state_all()`), Python và NumPy. Dropout và các biến đổi dữ liệu dùng chúng.
- **Vị trí trong dữ liệu**: epoch và bước trong epoch. Cách đơn giản nhất là làm cho thứ tự dữ liệu chỉ phụ thuộc vào seed và epoch, như `DistributedSampler` (xáo bằng một bộ sinh đặt seed `seed + epoch`); khi đó số bước toàn cục là đủ để biết batch tiếp theo.

Thí nghiệm với mô hình có dropout, AdamW, lịch warmup, autocast BF16 và loss scaler, chạy 12 bước liền rồi so với chạy 6 bước, lưu, tạo đối tượng mới từ seed khác, nạp và chạy tiếp 6 bước: nạp đủ mọi thứ thì loss và tham số khớp từng bit. Chỉ nạp mô hình thì loss khác bản chạy liền tới 0,105 và tham số khác tới 0,048; nạp mô hình, optimizer, scheduler và scaler nhưng không nạp trạng thái ngẫu nhiên thì loss vẫn khác tới 0,097, vì dropout rút mặt nạ khác.

**Định dạng và an toàn.** `torch.save` dùng pickle, và pickle có thể chạy code tùy ý khi nạp. Từ PyTorch 2.6, `torch.load` mặc định `weights_only=True`: chỉ chấp nhận tensor, số, chuỗi và các list, tuple, dict của chúng. Mảng NumPy không nằm trong danh sách đó, nên trạng thái NumPy (một mảng `uint32` 624 phần tử) phải chuyển thành tensor trước khi lưu. Để phân phối trọng số, định dạng safetensors chỉ chứa tensor và header, không có code, và có thể memory-map (mục 3.1, bài 3); mục 12.1, bài 2 cho thấy pickle chạy code bằng cách nào và safetensors không bảo đảm gì.

**Ghi nguyên tử.** Ghi vào tệp tạm cùng thư mục, `flush` và `os.fsync` tệp đó, rồi `os.replace` lên tên đích và `os.fsync` thư mục (mục 3.1, bài 3). Đổi tên nguyên tử bảo đảm người đọc thấy tệp cũ hoặc tệp mới đầy đủ, không bao giờ một tệp hỏng đè lên checkpoint tốt duy nhất; hai lần `fsync` bảo đảm sau khi mất điện tệp mới thật sự nằm trên đĩa chứ không chỉ trong page cache của hệ điều hành (bài tập bỏ qua hai lần `fsync` cho gọn). Giữ vài checkpoint gần nhất, không chỉ một, và chỉ xóa checkpoint cũ sau khi checkpoint mới đã nạp lại được.

**Lưu bao lâu một lần.** Lưu quá thưa thì mất nhiều công khi hỏng; quá dày thì tốn thời gian lưu. Xấp xỉ bậc một của Young (1974) cho khoảng cách tối ưu $\sqrt{2\,C\,M}$, với $C$ là thời gian lưu một checkpoint và $M$ là thời gian trung bình giữa hai sự cố. Với $C = 60$ s và $M = 24$ giờ $= 86\,400$ s: $\sqrt{2 \cdot 60 \cdot 86\,400} \approx 3\,220$ s, khoảng 54 phút.

:::question resume-state

:::question checkpoint-interval

## Activation checkpointing

Activation checkpointing chính là gradient checkpointing mà mục 5.1, bài 2 đã phân tích và đo (hai tên chỉ cùng một kỹ thuật): với $n$ lớp chia thành các đoạn $s$ lớp, bộ nhớ đỉnh là $\lceil n/s \rceil + s$ activation, nhỏ nhất ở $s \approx \sqrt n$, và mỗi bước chậm thêm khoảng một lượt forward. Ở đây ta dùng nó trong vòng lặp huấn luyện của PyTorch: `torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` bọc một đoạn, forward của `fn` chỉ giữ lại đầu vào $x$, và khi backward tới đoạn đó `fn` được chạy lại để dựng đồ thị rồi backward qua nó.

Với `preserve_rng_state=True` (mặc định), trạng thái bộ sinh được lưu và phát lại, nên dropout trong lần tính lại rút đúng mặt nạ cũ và gradient giống hệt bản không checkpoint. Bản `use_reentrant=False` là bản được khuyến nghị. Với bản cũ (reentrant), khi không đầu vào nào của đoạn cần gradient, PyTorch cảnh báo "Gradients will be None" và tham số bên trong đoạn không nhận gradient; nếu loss chỉ đi qua đoạn đó thì backward báo lỗi. Tình huống này xảy ra khi đầu vào của khối đầu tiên là embedding đóng băng hay tính trong `no_grad`.

Thí nghiệm: 16 khối `Linear(1024, 1024)` + GELU, batch 512, FP32; mỗi khối giữ hai tensor 2 MiB (đầu vào của `Linear` và đầu vào của GELU). Đo tổng byte autograd giữ lại cho backward bằng `saved_tensors_hooks`, không tính trọng số:

| | không checkpoint | 1 đoạn | 2 | 4 | 8 | 16 đoạn |
|---|---|---|---|---|---|---|
| byte giữ lại sau forward | 64 MiB | 2 MiB | 4 MiB | 8 MiB | 16 MiB | 32 MiB |

Với $k$ đoạn ($s = 16/k$ khối mỗi đoạn theo ký hiệu của mục 5.1, bài 2), chỉ còn $k$ đầu vào 2 MiB. Nhưng khi backward tới một đoạn, đoạn đó được tính lại và toàn bộ activation của nó ($16/k$ khối, mỗi khối 4 MiB) tồn tại cùng lúc với các điểm checkpoint. Bộ nhớ đỉnh xấp xỉ $2k + 64/k$ MiB: 66 MiB với $k = 1$, 36 với $k = 2$, **24** với $k = 4$ hay $8$, 36 với $k = 16$. Cực tiểu ở $k = \sqrt{32} \approx 5{,}7$ đoạn, tức $s \approx 2{,}8$ khối mỗi đoạn chứ không phải $\sqrt{16} = 4$ như công thức của mục 5.1, bài 2: ở đây mỗi khối tính lại giữ hai tensor còn mỗi checkpoint chỉ một, nên đoạn tối ưu ngắn hơn $\sqrt 2$ lần.

Về thời gian, mỗi khối được tính forward thêm một lần. Đếm phép nhân ma trận của mô hình này: forward có 16, backward có 32 (gradient theo đầu vào và theo trọng số của mỗi lớp, mục 2.2, bài 1), nên một bước là 48 phép, và activation checkpointing thêm 16: khoảng $4/3$ lần, tức chậm thêm khoảng 33 %, cùng ước lượng với mục 5.1, bài 2. Đồng hồ trên CPU còn cộng thêm các phép từng phần tử (GELU và backward của nó) và dao động theo tải của máy, nên bài này đo activation checkpointing bằng byte, không bằng thời gian.

Selective recomputation (tính lại có chọn lọc; Korthikanti và cộng sự, 2022) và API `create_selective_checkpoint_contexts` đã nói ở mục 5.1, bài 2. Khi huấn luyện transformer, đơn vị activation checkpointing tự nhiên là một khối (mục 8.2, bài 3): giữ đầu vào của mỗi khối, tính lại phần bên trong.

:::question checkpoint-api

## Bài tập

Bài tập cài các phần của bài:

- `DynamicLossScaler`: máy trạng thái của `GradScaler` (scale, unscale, update, state_dict tương thích với `GradScaler`).
- `amp_step`: một bước với autocast trên CPU, loss scaling, unscale trước clip, bỏ qua bước khi có `inf`.
- `batch_indices`: thứ tự dữ liệu chỉ phụ thuộc seed và epoch, nên vị trí dữ liệu xác định bởi số bước.
- `save_checkpoint` và `load_checkpoint`: mô hình, optimizer, scheduler, scaler, ba trạng thái ngẫu nhiên, ghi nguyên tử, nạp với `weights_only=True`.
- `saved_activation_bytes` và `checkpointed_sequential`: đo byte autograd giữ lại, và chạy một dãy khối qua `torch.utils.checkpoint` theo $k$ đoạn.

Test kiểm tra `DynamicLossScaler` và `amp_step` so với `torch.amp.GradScaler` qua nhiều bước, rằng chạy 3 bước, lưu, nạp vào đối tượng mới rồi chạy tiếp cho loss và tham số giống từng bit với 6 bước liền, và rằng checkpointing chỉ giữ $k$ tensor và không đổi gradient (kể cả khi có dropout).

:::exercise amp-and-resume

## Tóm tắt

- Autocast chạy phép nhân ma trận ở 16 bit nhưng giữ tham số ở FP32: nó tiết kiệm activation và băng thông, không giảm bộ nhớ tham số.
- FP16 cần loss scaling để gradient nhỏ không rơi khỏi phạm vi, và phải unscale trước khi clip. BF16 có phạm vi như FP32 nên không cần.
- Chạy tiếp giống từng bit cần cả optimizer, scheduler, scaler, trạng thái ngẫu nhiên và vị trí dữ liệu. Ghi checkpoint bằng tệp tạm rồi đổi tên nguyên tử.
- Activation checkpointing đổi khoảng một lượt forward lấy bộ nhớ activation. Cỡ đoạn tối ưu phụ thuộc mỗi khối giữ bao nhiêu tensor.
- Với transformer, đơn vị tự nhiên để bọc là một khối (mục 8.2, bài 3).
