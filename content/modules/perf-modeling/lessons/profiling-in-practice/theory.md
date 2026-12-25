# Profiling: tìm phần thời gian nằm ngoài cận

Bài 3 cho một con số: bước decode này không thể ngắn hơn 18,1 ms. Đồng hồ cho một con số khác: 27,6 ms. Phần chênh 9,5 ms nằm ở đâu? Nó có thể ở trong một kernel chạy chậm hơn mái, ở giữa hai kernel khi GPU ngồi chờ CPU, hoặc ở một xung nhịp thấp hơn ta tưởng. Mỗi chỗ có cách sửa khác hẳn nhau, và đoán sai thì mất một tuần tối ưu thứ chỉ chiếm 1 % thời gian.

Bài này nói cách tìm câu trả lời bằng **trace**: bản ghi giờ bắt đầu và giờ kết thúc của mọi kernel và mọi lời gọi từ CPU. Ta đi qua những công cụ chạy được trong Lab, rồi đọc một trace thật của mô hình 16 lớp ở bài 3: batch $B = 4$ chuỗi, mỗi chuỗi khoảng 260 token trong cache.

Mỗi bước đọc 8,03 GB trọng số và 0,07 GB cache. RTX 5060 Ti đọc nhiều nhất 448 GB/s, nên cận là $8{,}10 / 448$ s = 18,1 ms. Trace gồm hai bước cuối trong sáu bước, ghi sau vỏn vẹn ba bước làm nóng, và điều đó sẽ lộ ra. Đó cũng là file đi kèm bài tập, nên mọi con số ở đây bạn sẽ tự tính lại được.

## Quy trình

1. **Tính cận** (bài 2 và 3). Không có nó thì không biết 27,6 ms là tốt hay tệ.
2. **Đo cả bước**, nhiều lần, không bật profiler. Đây là con số phải giảm.
3. **Ghi trace** vài bước sau khi đã làm nóng, và kiểm tra rằng bật profiler không làm bước dài ra.
4. **Tách** bước đo được thành ba phần: cận, phần kernel chậm hơn cận, phần GPU rảnh.
5. **Sửa phần lớn nhất**, rồi quay lại 2.

Bước 5 có một cận riêng. Nếu một phần chiếm tỉ lệ $f$ của bước và được làm nhanh gấp $g$ lần, bước còn $1 - f + f/g$ thời gian cũ (định luật Amdahl). Với $f = 0{,}05$, ngay cả $g = \infty$ cũng chỉ bớt được 5 % thời gian. Đó là lý do phải xếp các phần theo độ lớn trước khi chọn việc để làm, không phải theo việc nào ta biết cách làm.

:::question profiling-steps

## Công cụ nào chạy được ở đây

Profiler của GPU cần driver cho phép đọc bộ đếm phần cứng, và profiler của CPU cần nhân hệ điều hành cho phép lấy mẫu. Trong container trên WSL2 không phải quyền nào cũng có. Kết quả thử từng công cụ trong Lab:

| Công cụ | Trả lời câu hỏi | Trong Lab |
|---|---|---|
| PyTorch Profiler 2.16 | Phép PyTorch nào gọi kernel nào, khi nào | Đầy đủ |
| Nsight Systems (`nsys`) 2026.1.1 | Dòng thời gian của CUDA cho mọi chương trình | CUDA và NVTX chạy; lấy mẫu CPU thì không |
| Nsight Compute (`ncu`) 2026.1.1 | Vì sao **một** kernel chậm: cache, băng thông, lệnh | Bị từ chối: `ERR_NVGPUCTRPERM` |
| `perf` | Bộ đếm phần cứng của CPU | Chưa cài, và máy ảo không đưa bộ đếm ra |
| `valgrind --tool=cachegrind` | Số lần trượt cache mô phỏng | Chạy (bài 1) |

Thiếu `ncu` nghĩa là ta không đọc được "kernel này đã chuyển bao nhiêu byte". Roofline bù được một phần lớn: FLOP và byte tối thiểu tính trên giấy, thời gian lấy từ trace, và tỉ lệ giữa hai bên cho biết kernel nào đáng nghi. Thông báo lỗi kèm đường dẫn tới hướng dẫn mở quyền. Với WSL2, driver nằm ở phía Windows, nên quyền cũng mở ở đó, bằng tài khoản quản trị: NVIDIA App, mục Developer, "Manage GPU Performance Counters". Ta chưa thử cách này trong Lab. Nó cho mọi chương trình trên máy đọc bộ đếm, nên đo xong hãy tắt lại.

`nsys` hữu ích khi chương trình không phải Python, hoặc khi cần thấy nhiều tiến trình trên cùng một trục thời gian:

```bash
nsys profile -t cuda,nvtx -o run python job.py
nsys stats run.nsys-rep
```

`torch.cuda.nvtx.range_push("decode")` và `range_pop()` đặt nhãn cho nó, giống `record_function` của PyTorch Profiler.

:::question tool-for-question

## Ghi một trace

```python
import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=5, warmup=2, active=2),
    on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
) as prof:
    for _ in range(9):
        with record_function("decode_step"):
            token = model.step()
        with record_function("sample"):
            handle(token.tolist())
        prof.step()
```

`schedule` chia các bước thành ba giai đoạn: `wait` không ghi gì, `warmup` bật bộ ghi nhưng bỏ kết quả (lúc mới bật nó có chi phí riêng), `active` ghi thật. Ghi hai hay ba bước là đủ; một trace dài vừa nặng vừa khó đọc. File JSON mở được ở `ui.perfetto.dev`, chạy ngay trong trình duyệt.

`record_function` đặt nhãn lên phần CPU. Hãy đặt ít nhãn, theo **việc** chứ không theo hàm: "chuẩn bị batch", "một bước", "lấy mẫu". Nhãn là thứ sau này cho biết ai để GPU chờ.

**Profiler có làm sai số đo không?** Phải thử, không được tin. Đo 40 bước bằng `torch.cuda.Event`, có và không có profiler: trung vị 21,0 và 20,9 ms. Ở đây gần như không ảnh hưởng, vì mỗi bước có nhiều kernel dài. Với hàng nghìn kernel vài micro giây thì khác, và các tùy chọn `record_shapes`, `with_stack` tốn thêm nữa; tài liệu của PyTorch cảnh báo điều đó. Vì vậy con số để báo cáo luôn là số đo lúc **tắt** profiler.

## Trong trace có gì

Mỗi dòng JSON là một sự kiện với giờ bắt đầu `ts`, độ dài `dur` (micro giây) và loại `cat`:

```json
{"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "ts": 864.201, "dur": 7.343,
 "args": {"correlation": 6}}
{"ph": "X", "cat": "kernel", "name": "at::direct_copy_kernel", "ts": 895.086, "dur": 1.374,
 "args": {"stream": 7, "correlation": 6}}
```

Hai dòng này là **một** việc nhìn từ hai phía. Dòng đầu: CPU gọi `cudaLaunchKernel`, mất 7,3 µs. Dòng sau: GPU chạy kernel đó, bắt đầu 23,5 µs sau khi lời gọi trả về, và chạy 1,4 µs. `correlation` nối hai phía. Có bốn nhóm cần phân biệt:

- `kernel`, `gpu_memcpy`, `gpu_memset`: việc **của GPU**. Chỉ nhóm này làm GPU bận.
- `cuda_runtime`, `cuda_driver`: lời gọi từ CPU. Độ dài của `cudaLaunchKernel` là thời gian CPU **gửi** kernel (launch), không phải thời gian kernel chạy.
- `cpu_op`: phép PyTorch như `aten::linear`. Độ dài của nó là thời gian CPU đi qua phép đó.
- `user_annotation`: nhãn của `record_function`.

:::question event-kinds

Nhầm hai phía là lỗi đọc trace phổ biến nhất, vì CUDA là **bất đồng bộ**: lời gọi chỉ xếp kernel vào hàng đợi của stream rồi trả về ngay. Trace của ta cho thấy rõ. Trong bước đầu, CPU đi hết `decode_step` sau 18,1 ms (trùng ngẫu nhiên với cận), trong khi các kernel của bước đó giữ GPU bận 38,8 ms. Các kernel của bước này chờ trong hàng đợi trung vị 9,4 ms, cái chờ lâu nhất 22 ms; tính cả hai bước thì trung vị là 3,6 ms.

Hệ quả: đo bằng `time.perf_counter()` quanh bước này mà không đồng bộ sẽ báo 18,1 ms, chưa bằng một nửa sự thật. Tệ hơn, thời gian thiếu không biến mất. Nó hiện ra ở lời gọi đầu tiên **phải** chờ GPU: `.tolist()`, `.item()`, `print(tensor)`, `.cpu()`. Nhãn `sample` dài 26,4 ms, trong đó hơn 22 ms chỉ là chờ các kernel của bước decode. Đọc bảng theo thời gian CPU, bạn sẽ đi tối ưu `.tolist()`. Cách đo đúng là `torch.cuda.synchronize()` trước khi bấm giờ **và** trước khi dừng (mục 3.3, bài 3), hoặc cặp `torch.cuda.Event` ở hai đầu.

Hàng đợi dài không phải điều xấu. Ngược lại, nó nghĩa là CPU chạy **trước** GPU, nên GPU không phải chờ lệnh. Nguy hiểm là khi hàng đợi cạn: độ trễ từ lời gọi tới lúc chạy tụt về vài micro giây ở mọi kernel, và giữa các kernel xuất hiện khoảng trống.

:::question missing-sync

## GPU rảnh bao lâu

Định nghĩa trước: trong một cửa sổ thời gian, GPU **bận** khi có ít nhất một việc đang chạy trên bất kỳ stream nào. Thời gian rảnh là độ dài cửa sổ trừ đi độ dài của **hợp** các khoảng thời gian, không phải trừ tổng độ dài. Hai kernel ở hai stream chạy đè lên nhau 3 ms chỉ làm GPU bận 3 ms.

Dùng tổng độ dài thay cho hợp sẽ cho kết quả đẹp hơn sự thật, và đôi khi vô lý: hai stream cùng bận suốt cửa sổ cho "thời gian rảnh" âm.

Ví dụ: cửa sổ $[0, 20)$ ms, các kernel $[1, 6)$, $[4, 9)$ (stream khác), $[9, 12)$, $[15, 18)$. Tổng độ dài là 16 ms, nhưng hợp của chúng là $[1, 12) \cup [15, 18)$, dài 14 ms. GPU rảnh 6 ms, ở ba chỗ: $[0, 1)$, $[12, 15)$, $[18, 20)$.

Thuật toán: sắp các khoảng theo giờ bắt đầu, đi từ trái sang phải và giữ khoảng đang mở. Khoảng tiếp theo bắt đầu không muộn hơn điểm cuối đang có thì kéo dài điểm cuối tới **số lớn hơn** của hai điểm cuối; nếu muộn hơn thì đóng khoảng cũ và mở khoảng mới. Quên chữ "lớn hơn" là lỗi kinh điển: một kernel ngắn nằm trọn trong kernel dài sẽ kéo điểm cuối lùi lại. Độ phức tạp $O(k \log k)$ với $k$ sự kiện, do bước sắp xếp.

:::question idle-by-hand

:::question union-output

**Ai để GPU chờ?** Biết các khoảng trống rồi, giao chúng với các nhãn trên CPU: trong lúc GPU rảnh, CPU đang ở trong đoạn code nào? Với trace mẫu, cửa sổ 72,3 ms gồm hai bước:

| | Thời gian (ms) | Phần của cửa sổ |
|---|---|---|
| GPU bận | 60,6 | 83,9 % |
| Rảnh khi CPU ở trong `sample` | 9,16 | 12,7 % |
| Rảnh khi CPU ở trong `decode_step` | 2,39 | 3,3 % |
| Rảnh ngoài mọi nhãn | 0,06 | 0,1 % |

Thủ phạm chính là `sample`: chương trình ngủ 4 ms sau mỗi bước để giả làm phần detokenize, kiểm tra điều kiện dừng và lập lịch của một server viết vụng. Hai khoảng trống lớn nhất trong trace dài 4,66 và 4,34 ms, đúng hai lần ngủ đó cộng thêm chút chi phí quanh nó. 
Trong 2,39 ms của `decode_step`, 1,5 ms nằm ở khoảng một mili giây đầu của mỗi bước: hàng đợi vừa cạn, và những kernel đầu tiên (chuẩn hóa, ba phép nhân Q, K, V, hai phép chép) đều ngắn, GPU làm xong trước khi CPU kịp gửi việc kế tiếp. Rồi các phép nhân ma trận dài tới và CPU vượt lên. Còn lại 0,9 ms là 340 khe 1–5 µs giữa hai kernel liền nhau. Chúng có cả khi hàng đợi đầy, nên không phải do CPU gửi chậm.

Cách sửa suy ra thẳng từ bảng: việc của CPU sau bước này phải làm **trong lúc** GPU chạy bước sau, thay vì chen vào giữa. Làm được, vì bước sau chỉ cần token vừa chọn, và token đó đang nằm sẵn trên GPU. Chương trình gửi ngay bước sau, rồi mới xử lý bản chép của token trên CPU. Cái giá là điều kiện dừng được phát hiện muộn một bước, nên mỗi chuỗi kết thúc có thể phí một token.

Một điều cần cẩn thận khi giao: tương quan không phải nhân quả. CPU đang ở trong nhãn X khi GPU rảnh không có nghĩa X là nguyên nhân; có thể X cũng đang chờ một khóa hay chờ mạng. Nhãn chỉ nơi cần nhìn tiếp.

## Kernel nào chậm hơn mái

Phần bận 60,6 ms gồm những gì?

| Kernel | Số lần | Phần của thời gian kernel |
|---|---|---|
| `cutlass::gemm_bf16_128x2` | 128 | 49,3 % |
| `cutlass::gemm_bf16_128x1` | 98 | 48,3 % |
| `flash::fwd_splitkv_kernel` | 32 | 1,2 % |
| `at::vectorized_layer_norm_kernel` | 64 | 0,6 % |

97,5 % là nhân ma trận với trọng số. Tên thật của kernel dài hàng trăm ký tự vì là template C++; file mẫu đã rút gọn. Hai kernel nhân ma trận khác nhau ở cách cuBLAS chia tile, và ta không điều khiển được chúng. Chuẩn hóa chiếm 0,6 %: viết lại nó nhanh gấp mười cũng không ai nhận ra.

Giờ so với cận, từng bước một:

| (ms) | Bước 1 | Bước 2 |
|---|---|---|
| Độ dài | 44,6 | 27,6 |
| Cận từ config (bài 3) | 18,1 | 18,1 |
| Kernel chậm hơn cận | 20,7 | 3,8 |
| GPU rảnh | 5,9 | 5,8 |

Hai bước chạy cùng mã, cùng kích thước, cùng 275 việc trên GPU, vậy mà khác nhau 17 ms, và gần như toàn bộ khác biệt nằm trong kernel. Nhìn từng kernel cho câu trả lời. Phép nhân với một ma trận MLP $4\,096 \times 14\,336$ (117 MB, cận 262 µs) mất khoảng 552 µs trong cả bước 1 và ở đầu bước 2. Từ giữa lớp thứ hai của bước 2, nó đột ngột chỉ còn 284 µs.

Không phải kernel thay đổi: tên vẫn thế, số byte vẫn thế. Thứ phù hợp với một tỉ lệ gần 2 xảy ra đột ngột giữa chừng là **xung nhịp bộ nhớ**, cái bẫy ở bài 3: sau một lúc nghỉ, card có thể còn ở nửa xung rồi mới nhảy lên. Trace không ghi xung nhịp, và phép thử ở bài 3 đổi cả xung SM, nên đây là giả thuyết khớp với số liệu chứ không phải điều đọc được từ file.

Bài học thực hành có hai. Đừng lấy trung bình các bước trong trace trước khi xem chúng có giống nhau không. Và luôn ghi xung nhịp kèm theo: `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw --format=csv -l 1` ở một terminal khác.

Gác sự thay đổi đột ngột đó sang một bên, bước 2 cho thứ tự việc cần làm: phần rảnh 5,8 ms lớn hơn phần kernel 3,8 ms, mà một phần của 3,8 đó lại do lớp đầu còn chạy chậm. Đóng khoảng trống trước. Thay kernel attention, dù nhanh gấp đôi, chỉ được 0,6 % thời gian kernel.

Ước lượng lợi ích trước khi làm: bỏ hết phần rảnh thì bước 2 còn 21,9 ms, nhanh gấp $27{,}6 / 21{,}9 = 1{,}26$ lần. Đưa mọi kernel lên đúng mái nhưng giữ nguyên phần rảnh thì còn 23,8 ms, nhanh gấp 1,16 lần, và thực tế không ai đạt được mái. Hai con số này là trần của hai hướng làm việc; công sức bỏ ra cho mỗi hướng nên được cân theo chúng.

## CPU có theo kịp không

Trace còn trả lời một câu hỏi mà bảng trên chưa nói tới: CPU cần bao lâu để **gửi** một bước? Trong bước 1, nhãn `decode_step` dài 18,1 ms và chứa 274 lời gọi gửi việc, tức 66 µs cho mỗi việc gửi đi. Bản thân các lời gọi `cudaLaunchKernel` và `cuLaunchKernel` chỉ chiếm 4,8 ms, trung vị 14,5 µs mỗi lần trong bước này. Phần còn lại, gần ba phần tư, là Python và bộ điều phối của PyTorch: kiểm tra kiểu và kích thước, chọn kernel, cấp phát tensor đầu ra. (Các số này đo lúc profiler đang ghi cả phía CPU, nên cao hơn lúc chạy thường. Mục 20.1, bài 2 đo không có profiler một mô hình cùng cỡ, viết khác: 11,6 ms để gửi 564 kernel.)

Đặt cạnh nhau: GPU cần khoảng 21 ms cho một bước, CPU cần 16–18 ms để gửi nó khi profiler đang ghi. CPU vẫn đi trước, nhưng sít sao. Hai suy luận từ đó:

- **Trên GPU nhanh hơn thì CPU thành giới hạn.** Cận của cùng bước này trên H100 chỉ là $8{,}10 / 3{,}35 = 2{,}4$ ms. Một chương trình gửi bước trong 16 ms sẽ để H100 rảnh phần lớn thời gian, và card có băng thông gấp bảy chỉ rút bước từ 21 xuống khoảng 16 ms. Cận trên giấy không thấy điều này, vì nó chỉ tính GPU.
- **Chi phí gửi không phụ thuộc $B$.** Số kernel của một bước là số lớp nhân với số phép mỗi lớp, dù batch là 1 hay 64. Batch lớn làm kernel dài ra và chia chi phí này cho nhiều token hơn, thêm một lý do để gom batch.

Dấu hiệu trên trace là thời gian chờ trong hàng đợi. Nếu trung vị của nó cỡ mili giây như ở đây, CPU đang đi trước. Nếu nó gần 0 và khe giữa các kernel dài hơn hẳn vài micro giây vốn có ở trên, hãy giảm số lần gửi hoặc làm mỗi lần rẻ hơn: gộp kernel bằng `torch.compile`, ghi lại cả chuỗi lệnh bằng CUDA graph (mục 20.1, bài 2).

## Ba con số dễ đọc sai

**"GPU utilisation 100 %".** Hướng dẫn của `nvidia-smi` định nghĩa cột này là phần trăm thời gian của kỳ lấy mẫu vừa qua mà có **ít nhất một kernel** đang chạy. Nó đo thứ ta gọi là "bận", không đo bao nhiêu SM có việc hay tensor core làm được bao nhiêu phép. Bước decode $B = 1$ của mô hình 16 lớp mất 20,45 ms cho $2 \cdot 4{,}015 \cdot 10^9$ FLOP: 0,39 TFLOP/s, tức 0,8 % của đỉnh 47,4 TFLOP/s. Kernel chạy nối nhau nên theo định nghĩa, utilisation gần 100 %; ta suy ra điều này, chưa đo cột đó trong Lab.

Con số thấp là tin xấu chắc chắn (GPU đang chờ), con số cao thì không nói gì. Muốn biết còn bao nhiêu để lấy, hãy so với cận.

:::question utilisation-100

**Tổng thời gian trong `key_averages()`.** Bảng của PyTorch Profiler ghi một dòng cho phép PyTorch và một dòng cho kernel mà nó gọi, và cả hai cùng mang thời gian GPU đó. Cộng cột `self_device_time_total` của mọi dòng cho 40,1 ms mỗi bước trên một bước dài 21,0 ms. Một kernel không thể dài hơn bước chứa nó, nên khi chỉ có một stream mà tổng dài hơn bước thì bạn đang đếm hai lần. Lọc lấy sự kiện `cat = kernel` trong trace là cách chắc chắn.

**Self và total.** Cột "total" của một phép gồm cả những phép nó gọi; "self" thì không. Cộng "total" cũng là đếm đôi, theo chiều dọc. Muốn tìm phép tốn nhất, sắp theo self. Muốn biết một khối như `decoder_layer` tốn bao nhiêu, đọc total của nó.

## Đi tới đâu thì dừng

Profiling không có điểm kết thúc tự nhiên; cận cho nó một điểm. Khi bước đo được nằm trong khoảng 1,1–1,3 lần cận, phần kỹ thuật đã gần hết (bài 3 đo đúng cỡ đó trên một chương trình đơn giản). Muốn nhanh hơn phải đổi **bài toán**: ít byte trọng số hơn, cache nhỏ hơn, batch lớn hơn, hay speculative decoding (mục 20.1, bài 1) để một lần đọc trọng số cho nhiều token. Quay lại bước 1, tính cận của phương án mới, và so hai cận với nhau trước khi viết dòng code nào.

Ngược lại, khi tỉ số là 3 hay 5, đừng nghĩ tới kernel mới. Hầu như luôn có một khoảng trống, một lần đồng bộ thừa hay một phép chép không ai để ý, và trace chỉ ra nó trong vài phút.

## Bài tập

`trace_analysis.py` đọc trace ở định dạng JSON của PyTorch Profiler. File `decode_trace.json` đi kèm là trace của bài: hai bước decode, 550 việc trên GPU, tên kernel rút gọn, giờ tính từ 0. Phần cần viết:

- `gpu_events`: lọc và sắp các việc của GPU.
- `merge_intervals`, `idle_report`: hợp các khoảng, thời gian bận, các khoảng trống trong một cửa sổ.
- `top_kernels`: tổng thời gian, số lần và phần của mỗi kernel.
- `annotated_ranges`, `attribute_idle`: nhãn của CPU và phần thời gian rảnh ứng với mỗi nhãn.
- `queue_delays`: mỗi kernel chờ bao lâu giữa lời gọi và lúc chạy.

Test kiểm tra các trường hợp nhỏ tính tay (chạm nhau, lồng nhau, nhiều stream, sự kiện vượt ra ngoài cửa sổ, nhãn chồng nhau, kernel không có lời gọi), so hợp các khoảng với cách đếm từng micro giây trên dữ liệu ngẫu nhiên, và kiểm tra lại các con số của trace mẫu.

:::exercise trace-analysis

## Tóm tắt

- Tính cận, đo, ghi trace, tách thành cận, kernel chậm hơn cận và GPU rảnh; sửa phần lớn nhất trước.
- Thời gian rảnh là cửa sổ trừ **hợp** các khoảng của GPU. Giao các khoảng trống với nhãn CPU cho biết cần nhìn vào đâu.
- CUDA bất đồng bộ: thời gian CPU quanh một bước là thời gian gửi lệnh. Không đồng bộ thì bước 38,8 ms trông như 18,1 ms.
- CPU phải gửi một bước nhanh hơn GPU chạy nó. Ở đây là 16–18 ms (lúc profiler đang ghi) so với 21 ms; trên GPU nhanh hơn nhiều, CPU sẽ là giới hạn.
- Utilisation 100 % chỉ nói có kernel đang chạy. Một bước decode batch 1 có thể đạt nó với dưới 1 % FLOP/s của đỉnh.
- Mục 17.1, bài 1 dùng cách đo này cho cả một lần sinh; mục 20.1, bài 2 giảm chi phí gửi kernel.
