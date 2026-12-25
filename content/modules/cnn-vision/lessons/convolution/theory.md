# Tích chập

Một ảnh RGB 224 × 224 có $224 \cdot 224 \cdot 3 = 150\,528$ giá trị. Một lớp tuyến tính (mục 5.2, bài 1) đưa nó tới 4 096 đặc trưng cần $150\,528 \cdot 4\,096 + 4\,096 = 616\,566\,784$ tham số, nhiều hơn cả GPT-2 bản nhỏ, và nó không biết rằng một con mèo ở góc trái và ở góc phải là cùng một thứ. **Tích chập** (convolution) giải quyết cả hai: mỗi đầu ra chỉ nhìn một vùng nhỏ, và cùng một bộ trọng số được dùng lại ở mọi vị trí. Lớp tích chập 3 × 3 từ 3 lên 64 kênh, lớp đầu của VGG, chỉ có $64 \cdot 27 + 64 = 1\,792$ tham số.

Bài này đi từ định nghĩa tới cách tích chập thực sự được tính: kích thước đầu ra, trường tiếp nhận, số tham số và số phép tính, tích chập như một phép nhân ma trận qua **im2col**, backward của nó, và pooling. Mục 6.1 được đánh dấu OPTIONAL, nhưng các mảnh này vẫn nằm trong hệ thống LLM: patch embedding (lớp cắt ảnh thành chuỗi token) của CLIP, bộ mã hóa ảnh–văn bản của OpenAI, là một tích chập; Whisper (mô hình nhận dạng giọng nói) và Mamba (kiến trúc mô hình chuỗi không dùng attention) có lớp `Conv1d`; bài 2 quay lại chúng.

## Tích chập là một tích vô hướng trượt

Với đầu vào $x$ có $C_\text{in}$ kênh và trọng số $W$ dạng $(C_\text{out}, C_\text{in}, k_h, k_w)$, lớp `Conv2d` của PyTorch tính

$$y[o, u, v] = b[o] + \sum_{c=1}^{C_\text{in}} \sum_{i=0}^{k_h - 1} \sum_{j=0}^{k_w - 1} W[o, c, i, j]\; x[c,\; u s + i d,\; v s + j d]$$

với $s$ là stride, $d$ là dilation, chỉ số tính trên ảnh đã đệm (padding, phần sau). Mỗi đầu ra là **tích vô hướng** giữa một bộ lọc (filter, kernel) $W[o]$ và một mảnh của ảnh; trượt mảnh đó trên khắp ảnh cho một **bản đồ đặc trưng** (feature map) $y[o]$. Có $C_\text{out}$ bộ lọc, nên có $C_\text{out}$ bản đồ đặc trưng, gọi là các **kênh** (channel) đầu ra.

Theo đúng nghĩa toán học, tích chập lật kernel: $(x * w)[t] = \sum_i x[t - i]\, w[i]$. Công thức trên không lật, nên thực ra là **tương quan chéo** (cross-correlation). Học sâu vẫn gọi nó là tích chập vì kernel được học: lật hay không chỉ đổi chỗ các trọng số đã học. Sự khác biệt quay lại ở hai chỗ: khi so với code xử lý tín hiệu (`np.convolve`, `scipy.signal.convolve`), và trong backward, nơi kernel lật xuất hiện thật (phần backward).

Ví dụ một chiều, $x = (1, 2, 0, -1, 3)$, $w = (1, 0, -1)$, không đệm, stride 1: $y_0 = 1 \cdot 1 + 2 \cdot 0 + 0 \cdot (-1) = 1$, $y_1 = 2 - (-1) = 3$, $y_2 = 0 - 3 = -3$. Kernel $(1, 0, -1)$ đo hiệu giữa hai bên của mỗi vị trí, một bộ phát hiện cạnh một chiều.

:::question corr-vs-conv

## Padding, stride, dilation và kích thước đầu ra

Ba tham số quyết định một đầu ra nhìn vào đâu:

- **Padding** $p$: thêm $p$ hàng và cột số 0 quanh ảnh, để các vị trí ở biên cũng có đủ hàng xóm.
- **Stride** $s$: bước nhảy giữa hai vị trí liên tiếp của kernel; $s = 2$ giảm mỗi chiều đi khoảng một nửa.
- **Dilation** $d$: khoảng cách giữa hai phần tử của kernel; kernel $k$ với dilation $d$ phủ $d(k - 1) + 1$ ô mà vẫn chỉ có $k$ trọng số.

Kích thước đầu ra theo mỗi chiều là

$$H_\text{out} = \left\lfloor \frac{H + 2p - d(k - 1) - 1}{s} \right\rfloor + 1$$

đúng công thức trong tài liệu của `torch.nn.Conv2d`. Ba ví dụ: lớp đầu của ResNet, $H = 224$, $k = 7$, $s = 2$, $p = 3$, cho $\lfloor 223/2 \rfloor + 1 = 111 + 1 = 112$. Với $k$ lẻ, stride 1 và $p = (k - 1)/2$, đầu ra giữ nguyên kích thước ("same" padding). Với $H = 10$, $k = 3$, $s = 2$, $p = 2$, $d = 2$: $\lfloor (10 + 4 - 4 - 1)/2 \rfloor + 1 = 5$.

Phép chia lấy phần nguyên làm mất thông tin: với stride 2, đầu vào cao 9 và 10 có thể cho cùng đầu ra. Phần backward cho thấy hệ quả của điều này.

Trong mô hình chuỗi, tích chập phải **nhân quả** (causal): đầu ra ở vị trí $t$ chỉ được nhìn $x_{t-k+1}, \dots, x_t$, giống mask nhân quả của attention (mục 8.3–8.6). Cách làm là đệm $k - 1$ số 0 **bên trái** và không đệm bên phải. Lớp Mamba (Gu và Dao, 2023) trong mã nguồn chính thức dùng `nn.Conv1d(..., kernel_size=d_conv, groups=d_inner, padding=d_conv - 1)` với `d_conv = 4` mặc định, rồi cắt lấy `seqlen` vị trí đầu của đầu ra: đệm cả hai bên rồi bỏ phần thừa bên phải, kết quả như đệm trái.

:::question output-size

## Kênh, tham số và MAC

Một lớp `Conv2d` có

$$\text{tham số} = C_\text{out} \cdot C_\text{in} \cdot k_h k_w + C_\text{out}, \qquad \text{MAC} = H_\text{out} W_\text{out} \cdot C_\text{out} \cdot C_\text{in} k_h k_w$$

với **MAC** (multiply-accumulate) là một phép nhân cộng, tức 2 FLOP. Bài báo ResNet ghi "FLOPs (multiply-adds)", tức MAC, cho chính nó và cho các mạng VGG mà nó so sánh (15,3 và 19,6 tỉ cho VGG-16 và VGG-19); bài báo VGG chỉ đếm tham số. Khi đọc một con số FLOP của mạng thị giác, kiểm tra quy ước trước khi so sánh.

Ví dụ một lớp của ResNet: $C_\text{in} = 64$, $C_\text{out} = 128$, kernel 3 × 3, đầu ra 56 × 56. Số tham số là $128 \cdot 64 \cdot 9 + 128 = 73\,856$; số MAC cho một ảnh là $3\,136 \cdot 128 \cdot 576 = 231\,211\,008$, khoảng 0,46 GFLOP. Mỗi trọng số được dùng $56 \cdot 56 = 3\,136$ lần cho một ảnh: đó là **chia sẻ tham số** (parameter sharing). Số tham số không phụ thuộc kích thước ảnh, còn số phép tính tỉ lệ với $H_\text{out} W_\text{out}$.

Cùng hiện tượng xuất hiện ở transformer: một lớp tuyến tính áp cho từng token dùng cùng ma trận cho mọi vị trí, và số FLOP tỉ lệ với số token (mục 5.2, bài 1). Một tích chập **1 × 1** chính là một lớp tuyến tính áp riêng cho từng pixel: nó trộn các kênh mà không trộn vị trí, như FFN trộn chiều ẩn của một token mà không nhìn token khác.

:::question conv-macs

## Chia sẻ tham số và tính đẳng biến tịnh tiến

Vì cùng kernel được áp ở mọi vị trí, dịch ảnh vào thì bản đồ đặc trưng dịch theo: $\text{conv}(\text{shift}(x)) = \text{shift}(\text{conv}(x))$. Tính chất này gọi là **đẳng biến tịnh tiến** (translation equivariance). Với stride 1 nó đúng cho mọi phép dịch, trừ vùng biên, nơi phần đệm số 0 không dịch theo ảnh.

Thí nghiệm trên ảnh ngẫu nhiên 16 × 16, kernel 3 × 3, padding 1. Dịch ảnh sang phải 1 pixel với stride 1: đầu ra dịch đúng 1 cột, sai số tuyệt đối lớn nhất ở vùng trong (bỏ biên) là 0,0. Với stride 2, dịch 1 pixel không còn là một phép dịch của đầu ra: chuẩn của hiệu giữa đầu ra mới và đầu ra cũ dịch đi một cột bằng 1,53 lần chuẩn của chính đầu ra. Dịch 2 pixel thì đầu ra dịch đúng 1 cột trở lại. Stride lấy mẫu thưa, nên mạng chỉ đẳng biến với các phép dịch là bội của tích các stride.

Max pooling (phần cuối) cũng vậy. Với cửa sổ 2 × 2, stride 2, dịch ảnh 1 pixel thì một đầu ra giữ nguyên khi giá trị lớn nhất cũ nằm ở cột mà cửa sổ cũ và mới cùng phủ, và lớn hơn hai giá trị mới vào: giá trị lớn nhất trong 6 giá trị phải rơi vào 2 giá trị chung, xác suất $2/6 = 1/3$ với dữ liệu ngẫu nhiên liên tục. Đo trên 64 kênh 32 × 32: 32,9 % đầu ra không đổi.

Đẳng biến là điều kiện để có **bất biến** (invariance): lấy trung bình một bản đồ đặc trưng đẳng biến trên mọi vị trí (global average pooling, bài 2) cho một số không phụ thuộc vị trí của đối tượng. Một MLP không có tính chất này; bài 2 đo hệ quả: cùng một tác vụ, mạng tích chập giữ độ chính xác khi đối tượng dời sang vùng chưa thấy lúc huấn luyện, MLP về mức đoán ngẫu nhiên.

:::question equivariance

## Trường tiếp nhận

**Trường tiếp nhận** (receptive field) của một đầu ra là vùng ảnh vào ảnh hưởng tới nó. Gọi $r_l$ là cạnh của vùng đó sau lớp $l$ và $j_l$ là **jump**: khoảng cách, tính bằng pixel ảnh vào, giữa hai đầu ra cạnh nhau (tích các stride tới lớp $l$). Bắt đầu với $r_0 = 1$, $j_0 = 1$:

$$r_l = r_{l-1} + d_l (k_l - 1)\, j_{l-1}, \qquad j_l = j_{l-1}\, s_l$$

Mỗi lớp nới trường tiếp nhận thêm $d_l(k_l - 1)$ bước của lớp trước, và stride làm mỗi bước của các lớp sau dài hơn. Ba lớp 3 × 3 stride 1 cho $r = 3, 5, 7$. Dilation $1, 2, 4$ cho $r = 3, 7, 15$: trường tiếp nhận tăng theo hàm mũ với số lớp; đây là cách WaveNet (van den Oord và cộng sự, 2016) nhìn được ngữ cảnh dài của tín hiệu âm thanh.

Áp công thức cho cả mạng (pooling cũng là một lớp với $k$ và $s$ của nó): VGG-16 sau lớp pooling cuối có $r = 212$, $j = 32$; ResNet-50 (bố cục của torchvision, bài 2) sau tích chập cuối có $r = 427$, $j = 32$ (483 nếu stride đặt ở tích chập 1 × 1 như bản gốc), lớn hơn cả ảnh 224 × 224. Đó là trường tiếp nhận lý thuyết. Luo và cộng sự (2016) đo **trường tiếp nhận hiệu dụng** (effective receptive field): ảnh hưởng của các pixel giảm dần từ tâm ra biên, nên vùng có ảnh hưởng đáng kể nhỏ hơn nhiều.

Với một chồng tích chập nhân quả kernel 4 như lớp Mamba, bốn lớp chỉ nhìn được $1 + 4 \cdot 3 = 13$ token. Phần tích chập không phải là cơ chế mang ngữ cảnh dài của Mamba; nó trộn vài token liền kề trước khi tới phần mô hình không gian trạng thái (state space model).

:::question receptive-field

## Tích chập thành phép nhân ma trận: im2col

Vòng lặp sáu tầng của công thức định nghĩa chạy rất chậm. Các thư viện biến tích chập thành **một phép nhân ma trận** (GEMM), phép toán đã được tối ưu nhất trên CPU và GPU. Cách trực tiếp nhất là **im2col**: chép mỗi mảnh $C_\text{in} \times k_h \times k_w$ mà kernel nhìn vào thành một cột, được ma trận cột dạng $(C_\text{in} k_h k_w,\; H_\text{out} W_\text{out})$. Khi đó

$$Y = W_\text{mat}\, X_\text{col}, \qquad W_\text{mat} = W.\text{reshape}(C_\text{out},\, C_\text{in} k_h k_w)$$

và $Y$ dạng $(C_\text{out}, H_\text{out} W_\text{out})$ chỉ cần reshape lại. Thứ tự các hàng của $X_\text{col}$ phải khớp với cách `reshape` trải $W$ (kênh, hàng, cột), không thì kết quả sai mà không báo lỗi.

Mục 3.1, bài 1 đã dựng các cửa sổ trượt bằng `sliding_window_view` mà không chép byte nào. im2col thì phải chép: view 6 chiều đó không gộp được thành một ma trận 2 chiều với một stride cho mỗi trục (đúng câu hỏi mà `reshape_strides` của mục 3.1, bài 1 trả lời), nên `reshape` sang $(C_\text{in} k_h k_w,\; H_\text{out} W_\text{out})$ tạo bản sao, trong đó mỗi pixel xuất hiện ở tối đa $k_h k_w$ cột. Với lớp ví dụ ở trên, đầu vào $(64, 56, 56)$ FP32 chiếm 0,77 MiB, còn ma trận cột $576 \times 3\,136$ chiếm 6,89 MiB, đúng 9 lần. Phép nhân ma trận khi đó có kích thước $M = 128$, $K = 576$, $N = 3\,136$.

Vì cái giá bộ nhớ đó, các thư viện như cuDNN có nhiều thuật toán và chọn theo kích thước; "implicit GEMM" tính cùng phép nhân mà không dựng $X_\text{col}$ trong bộ nhớ chính. Bố cục `channels_last` của mục 3.1, bài 1 giúp ở đây: khi kênh là trục nhanh nhất, mỗi pixel đã là một dãy $C_\text{in}$ số liền nhau.

Ngoài GEMM còn hai họ thuật toán: Winograd (Lavin và Gray, 2016) cho kernel 3 × 3 stride 1, với $F(2 \times 2, 3 \times 3)$ dùng 16 phép nhân thay vì 36 cho mỗi ô đầu ra 2 × 2 (ít hơn 2,25 lần), và FFT cho kernel lớn. Với `torch.backends.cudnn.benchmark = True`, PyTorch cho cuDNN thử các thuật toán ở lần gọi đầu với mỗi kích thước đầu vào rồi giữ cái nhanh nhất: có lợi khi kích thước cố định, tốn thêm mỗi khi kích thước đổi, và thuật toán được chọn có thể khác giữa hai lần chạy, một nguồn không tất định nữa (mục 2.3, bài 4).

Đối chiếu bản im2col bằng NumPy với `torch.nn.functional.conv2d` ở float64 trên bốn cấu hình (có padding, stride 2, dilation 2): đầu ra khớp tới sai số tuyệt đối 0,0, gradient theo trọng số tới $5{,}3 \times 10^{-15}$. Hai cách tính đều là cùng một tổng, chỉ khác thứ tự cộng.

:::question im2col-memory

## Backward là một tích chập chuyển vị

Vì forward là $Y_n = W_\text{mat} X_{\text{col},n}$ cho mỗi ảnh $n$ trong batch, backward theo đúng quy tắc của phép nhân ma trận (mục 5.1, bài 3), với $G_n = \partial \ell / \partial Y_n$:

$$\frac{\partial \ell}{\partial W_\text{mat}} = \sum_n G_n X_{\text{col},n}^\top, \qquad \frac{\partial \ell}{\partial b} = \sum_{n,\,u,\,v} G[n, :, u, v], \qquad \frac{\partial \ell}{\partial X_{\text{col},n}} = W_\text{mat}^\top G_n$$

Bước cuối cùng là đưa gradient theo các cột về ảnh: mỗi phần tử của cột đọc từ một pixel, nên gradient của nó **cộng dồn** về đúng pixel đó, và pixel được nhiều cửa sổ đọc nhận tổng của nhiều phần. Phép này gọi là **col2im**; nó là chuyển vị (adjoint) của im2col, cùng dạng scatter-add với backward của embedding ở mục 5.1, bài 3. Trên GPU, các bản cài đặt dùng phép cộng nguyên tử cho bước này có thể cho kết quả khác nhau ở bit cuối giữa hai lần chạy, một nguồn không tất định đã gặp ở mục 2.3, bài 4.

Với stride 1, không padding, $\partial \ell / \partial x$ là tích chập "full" (đệm $k - 1$ mỗi bên) của gradient đầu ra với kernel **lật** 180° và đổi vai kênh vào, kênh ra. Trường hợp tổng quát gọi là **tích chập chuyển vị** (transposed convolution): `torch.nn.functional.conv_transpose2d` chính là backward của `conv2d` theo đầu vào. Lớp `ConvTranspose2d` dùng để phóng to ảnh trong các mạng sinh ảnh cũng là phép đó.

Phép chia lấy phần nguyên ở công thức kích thước làm hướng ngược bị nhập nhằng. Ở cấu hình $H = 10$, $k = 3$, $s = 2$, $p = 2$, $d = 2$, đầu ra cao 5; `conv_transpose2d` từ 5 hàng đó, cùng tham số, cho 9 hàng, và phải thêm `output_padding=1` mới được 10.

Ở cấu hình này stride bằng dilation, nên mọi cửa sổ chỉ đọc các hàng chẵn của ảnh đã đệm: năm hàng có chỉ số lẻ 1, 3, 5, 7, 9 (đếm từ 0) không được cửa sổ nào đọc, gradient của chúng bằng 0, và hàng cuối là một trong số đó. Mọi pixel không được cửa sổ nào đọc đều có gradient 0; `output_padding` chỉ cho biết kích thước gốc, không khôi phục thông tin đã mất.

Về chi phí: $\partial \ell/\partial W$ và $\partial \ell / \partial X_\text{col}$ là hai phép nhân ma trận cùng số MAC với forward, nên backward tốn khoảng gấp đôi forward, cùng tỉ lệ với một lớp tuyến tính. Bộ nhớ cũng cần chú ý: backward cần $X_\text{col}$ (hay chính $x$ để dựng lại nó), nên lớp tích chập giữ đầu vào làm saved tensor như mục 5.1, bài 1 mô tả.

:::question conv-backward

## Pooling

**Pooling** rút gọn mỗi cửa sổ thành một số, riêng cho từng kênh và không có tham số. **Max pooling** lấy giá trị lớn nhất, **average pooling** lấy trung bình; **global average pooling** lấy trung bình trên toàn bộ bản đồ đặc trưng, biến $(C, H, W)$ thành một vector $C$ chiều. Công thức kích thước đầu ra và trường tiếp nhận giống tích chập, với stride mặc định bằng kích thước cửa sổ.

Backward của max pooling đưa toàn bộ gradient của một đầu ra về đúng pixel đạt giá trị lớn nhất, các pixel khác trong cửa sổ nhận 0. Khi nhiều pixel cùng bằng giá trị lớn nhất, bản CPU của PyTorch chọn pixel gặp đầu tiên theo thứ tự hàng; khi các cửa sổ chồng nhau (cửa sổ 3, stride 2 như lớp pooling đầu của ResNet) và chung một pixel lớn nhất, gradient từ các cửa sổ cộng dồn. Tổng gradient đi vào luôn bằng tổng gradient đi ra.

LeNet và VGG dùng pooling sau mỗi nhóm tích chập; ResNet chỉ dùng một max pooling ở đầu, còn lại giảm kích thước bằng tích chập stride 2, và một global average pooling trước lớp phân loại. Bài 2 đi qua các kiến trúc đó.

## Bài tập

Bài tập cài đặt bằng NumPy:

- `conv_output_size` và `receptive_fields`: hai công thức của bài.
- `im2col` và `col2im`: dựng ma trận cột bằng `sliding_window_view` với padding, stride và dilation, và phép cộng dồn ngược lại.
- `conv2d_forward` và `conv2d_backward`: tích chập như một phép nhân ma trận cho mỗi ảnh, và ba gradient của nó.
- `max_pool2d_forward` và `max_pool2d_backward`: pooling với chỉ số của giá trị lớn nhất và quy tắc chọn khi bằng nhau.

Test kiểm tra kết quả so với giá trị tính bằng PyTorch nhúng sẵn, với định nghĩa trực tiếp bằng vòng lặp và với sai phân trung tâm, cùng các tính chất của bài: col2im là chuyển vị của im2col, đẳng biến tịnh tiến với stride 1, gradient theo đầu vào là tích chập với kernel lật, và pixel không được đọc có gradient 0.

:::exercise conv2d-im2col

## Tóm tắt

- Tích chập dùng lại một bộ trọng số ở mọi vị trí: số tham số không phụ thuộc kích thước ảnh, còn số MAC tỉ lệ với $H_\text{out} W_\text{out}$.
- Với stride 1, dịch ảnh thì đầu ra dịch theo, trừ vùng biên. Stride lấy mẫu thưa nên chỉ còn đúng với phép dịch là bội của stride.
- Trường tiếp nhận tăng theo kernel, dilation và tích các stride phía trước; vùng ảnh hưởng đáng kể nhỏ hơn nhiều.
- im2col biến tích chập thành một phép nhân ma trận, đổi lấy bộ nhớ gấp tới $k_h k_w$ lần đầu vào. Backward cộng dồn gradient về từng pixel; pixel không cửa sổ nào đọc nhận gradient 0.
- Bài 2 ghép các lớp này thành mạng.
