# Tensor core và con số FLOP/s

Tờ thông số của RTX 5060 Ti ghi 759 "AI TOPS" (TOPS: nghìn tỉ phép tính mỗi giây). Phép nhân ma trận BF16 nhanh nhất mà PyTorch chạy được trên nó đạt 48 TFLOP/s. Không bên nào nói dối, nhưng chúng cách nhau 16 lần. Bài này nối hai con số đó lại: bạn sẽ tính được đỉnh thật của một GPU chỉ từ số SM và xung nhịp, biết điều gì trong quảng cáo phải bỏ đi, và biết phép nhân ma trận của mình chạm được bao nhiêu phần của đỉnh.

Quy ước như mục 9.1, bài 2: một phép nhân hay một phép cộng là một FLOP, một phép nhân-cộng là hai, và nhân ma trận $(m, k)$ với $(k, n)$ tốn $2mkn$ FLOP.

## Tensor core làm gì

128 bộ FP32 của một SM (bài 1) làm mỗi chu kỳ 128 phép nhân-cộng rời rạc. **Tensor core** là một khối phần cứng khác, bốn khối mỗi SM, chỉ biết làm một việc: nhân hai ma trận nhỏ rồi **cộng dồn** vào ma trận thứ ba, $C \leftarrow C + AB$.

Chuyên môn hóa có lợi vì ba lý do. Mỗi số của $A$ và $B$ được nạp vào một lần nhưng dùng cho nhiều phép nhân, nên bớt được lượt đọc thanh ghi. Các tích được cộng trong một cây cộng, chỉ làm tròn ở cuối thay vì sau từng phép. Và đầu vào chỉ có 16 bit hay 8 bit, mà diện tích của bộ nhân tăng gần theo bình phương số bit định trị (BF16 có 8 bit kể cả bit ẩn, FP32 có 24), nên cùng diện tích chứa được nhiều bộ nhân hơn hẳn.

**Kiểu cộng dồn** là phần hay bị bỏ qua. Đầu vào BF16 nhưng tổng được giữ ở FP32, vì cộng hàng nghìn tích trong 8 bit định trị sẽ làm mất hầu hết các số hạng nhỏ (mục 2.6, bài 2). PyTorch luôn dùng cách này. Vài GPU có chế độ cộng dồn ngay ở FP16, nhanh gấp đôi trên giấy, và con số đó thỉnh thoảng xuất hiện trong bảng thông số.

Tensor core chỉ tăng tốc phép nhân ma trận và tích chập. Softmax, SiLU, RMSNorm và cộng residual vẫn chạy trên các bộ FP32 thường. Với transformer điều đó chấp nhận được, vì gần như mọi FLOP nằm trong phép nhân ma trận.

## Đỉnh từ số SM và xung nhịp

Đỉnh là một phép nhân ba thừa số:

$$F = \text{số SM} \times \text{FLOP mỗi chu kỳ mỗi SM} \times \text{xung nhịp}.$$

Với các bộ FP32 thường, FLOP mỗi chu kỳ là $128 \times 2 = 256$. Với tensor core, nó phụ thuộc thế hệ và kiểu dữ liệu. Bảng dưới ghi số cho ma trận **dense**, tức ma trận thường, mọi phần tử đều được tính. TF32 là FP32 làm tròn còn 10 bit định trị (mục 5.3, bài 3; bài này có phần riêng ở dưới), FP8 là số thực 8 bit (mục 2.6, bài 1); phần sau còn nhắc FP4, 4 bit:

| FLOP mỗi chu kỳ mỗi SM (dense) | H100 | RTX 5060 Ti |
|---|---|---|
| FP32, bộ thường | 256 | 256 |
| TF32 | 2 048 | 256 |
| BF16, FP16 (cộng dồn FP32) | 4 096 | 512 |
| FP8 (cộng dồn FP32) | 8 192 | 1 024 |

Cột RTX 5060 Ti suy ra từ bảng của RTX 5080 trong whitepaper Blackwell của NVIDIA, vì hai GPU dùng cùng loại SM. Cột H100 suy ra từ tờ thông số.

**H100, bộ FP32.** Xung nhịp tối đa driver báo là 1 980 MHz: $132 \cdot 256 \cdot 1{,}98 \cdot 10^9 = 66{,}9$ TFLOP/s, và NVIDIA in 67. Khớp.

**H100, BF16.** Dùng cùng xung nhịp thì được $132 \cdot 4\,096 \cdot 1{,}98 \cdot 10^9 = 1\,071$ TFLOP/s, nhưng tờ thông số cho 989,5 (một nửa của 1 979, xem mục sau). Đi ngược lại: $989{,}5 \cdot 10^{12} / (132 \cdot 4\,096) = 1{,}83$ GHz. Vậy con số được in tương ứng với xung nhịp 1 830 MHz khi tensor core chạy. Hãy nhớ đây là số **tính ngược**, không phải số đọc từ tài liệu: bài chưa tìm được tài liệu nào của NVIDIA ghi rõ xung nhịp đó. Vì vậy khi bài tập dùng 1 830 MHz và ra 989,4, đó không phải một lần kiểm chứng.

**RTX 5060 Ti, BF16.** $36 \cdot 512 \cdot 2{,}572 \cdot 10^9 = 47{,}4$ TFLOP/s.

:::question peak-from-clock

## Hai bẫy trong quảng cáo

**Bẫy thứ nhất: "with sparsity".** Từ thế hệ Ampere, tensor core bỏ qua được các số 0 nếu trọng số tuân theo mẫu 2:4: trong mỗi nhóm 4 số liên tiếp có ít nhất 2 số 0. Khi đó nó làm xong phép nhân trong nửa thời gian, và quảng cáo đếm cả các phép nhân với 0 mà nó không làm. Mô hình thông thường không có mẫu này, và cắt trọng số theo mẫu đó là một thay đổi mô hình cần huấn luyện lại. Vì vậy chia đôi mọi con số "with sparsity". Mục 9.1, bài 2 đã làm việc này với 1 979.

**Bẫy thứ hai: kiểu dữ liệu và kiểu cộng dồn.** "AI TOPS" không nói là kiểu nào. Giải mã 759 của RTX 5060 Ti:

$$\frac{759 \cdot 10^{12}}{36 \cdot 2{,}572 \cdot 10^9} = 8\,197 \approx 8\,192 \text{ mỗi chu kỳ mỗi SM}.$$

Bảng ở trên cho FP8 1 024; FP8 cộng dồn FP16 là 2 048; FP4 gấp đôi thành 4 096; with sparsity gấp đôi nữa thành 8 192. Vậy 759 là FP4, có sparsity. Đi ngược về BF16 dense phải chia 16, và được 47,4.

Quy tắc thực hành: tính đỉnh từ công thức cho đúng kiểu dữ liệu bạn chạy, rồi chỉ dùng con số quảng cáo để kiểm tra bằng cách chia ngược như trên. Kết quả phải ra một lũy thừa của 2.

:::question sparse-or-dense

:::question rate-by-dtype

**Đo thử.** Nhân hai ma trận $8\,192 \times 8\,192$ bằng `torch.matmul` với `out=`, gọi thư viện **cuBLAS** (đại số tuyến tính của NVIDIA) ở bên dưới, đo bằng CUDA event trong 0,8 giây sau khi khởi động, trung vị của ba tiến trình (chênh nhau dưới 2 %). Xung nhịp và công suất đọc trong lúc đo:

| Kiểu | TFLOP/s | Xung nhịp (MHz) | Công suất (W) | So với đỉnh ở xung nhịp đó |
|---|---|---|---|---|
| BF16 | 47,9 | 2 647 | 180 | 98 % |
| FP16 | 47,5 | 2 655 | 159 | 97 % |
| FP32, mặc định | 15,8 | 2 295 | 171 | 75 % |
| FP32, cho phép TF32 | 24,3 | 2 692 | 150 | 98 % |

BF16 đạt 47,9, **cao hơn** đỉnh 47,4. Không có gì sai: 2 572 MHz là xung nhịp boost NVIDIA ghi trên tờ thông số, còn card chạy nhanh hơn khi đủ mát và đủ điện. Do đó báo cáo hiệu suất nên ghi kèm xung nhịp lúc đo.

## TF32

Bảng cho thấy một điều lạ: FP32 và TF32 có **cùng đỉnh** trên RTX 5060 Ti (256 FLOP mỗi chu kỳ), nhưng TF32 nhanh gấp 1,54 lần. Trước hết, TF32 là gì?

TF32 không phải một kiểu lưu trữ. Tensor vẫn là FP32 trong bộ nhớ. Khi đưa vào tensor core, mỗi số được làm tròn: giữ bit dấu, giữ đủ 8 bit số mũ của FP32, và rút phần định trị từ 23 xuống **10** bit. Vậy nó có tầm giá trị của FP32 và độ chính xác của FP16.

Phép làm tròn là về số gần nhất, đúng giữa thì về số có định trị chẵn: đo trên hàng triệu số bằng cách nhân với ma trận đơn vị, kết quả khớp quy tắc này từng bit, còn cách cắt bỏ 13 bit thấp chỉ khớp một nửa. Sai số tương đối mỗi đầu vào nhiều nhất là $2^{-11} \approx 4{,}9 \cdot 10^{-4}$.

Làm tròn bằng số nguyên rất gọn. Đọc 32 bit của số FP32 như một số nguyên $b$, cộng $2^{12} - 1$ và bit 13 của $b$ (đếm từ 0, tức bit thấp nhất được giữ), rồi xóa 13 bit thấp. Nếu phần bị bỏ lớn hơn nửa đơn vị, phép cộng nhớ lên; nếu đúng bằng nửa, nó chỉ nhớ lên khi bit thấp nhất được giữ là 1, tức về số chẵn. Phép nhớ tự lan sang số mũ khi phần định trị tràn, và tới vô cực với số quá lớn. Đó là `round_to_tf32` của bài tập.

:::question tf32-bits

Sai số của cả phép nhân $1\,024 \times 1\,024$ với số ngẫu nhiên chuẩn, so với FP64 (chuẩn Frobenius):

| Cách tính | Sai số tương đối |
|---|---|
| FP32 | $3{,}3 \cdot 10^{-7}$ |
| TF32 | $2{,}9 \cdot 10^{-4}$ |
| BF16, kết quả cũng làm tròn về BF16 | $2{,}9 \cdot 10^{-3}$ |

TF32 kém FP32 gần 1 000 lần nhưng tốt hơn BF16 10 lần. Với huấn luyện và inference của mạng nơ-ron, điều này gần như luôn đủ. Với phép giải hệ phương trình, tính hiệp phương sai hay kiểm tra gradient thì không. Vì vậy PyTorch để nó **tắt** cho phép nhân ma trận; bật bằng `torch.set_float32_matmul_precision("high")` (mục 5.3, bài 3).

**Vì sao nhanh hơn khi đỉnh bằng nhau?** FP32 đầy đủ chạy trên 128 bộ thường. Trong phép đo, nó kéo card sát giới hạn 180 W và xung nhịp rơi xuống 2 295 MHz, thấp hơn TF32 15 %. Nhưng ngay cả ở xung nhịp đó nó chỉ đạt 75 % đỉnh, nên phần lớn khoảng cách **không** giải thích được bằng xung nhịp. Mỗi bộ thường nhận lệnh, đọc ba thanh ghi và ghi một thanh ghi cho mỗi phép, trong khi tensor core nhận cả khối; việc các bước nạp dữ liệu tranh chỗ phát lệnh với phép tính là một giả thuyết hợp lý cho phần còn lại, chưa được kiểm chứng ở đây.

Trên H100 câu chuyện khác hẳn: đỉnh TF32 là $132 \cdot 2\,048 \cdot 1{,}83 \cdot 10^9 = 495$ TFLOP/s, gấp 7,4 lần FP32. Lời khuyên "bật TF32 để nhanh gấp nhiều lần" đúng với GPU trung tâm dữ liệu, và chỉ đúng 1,5 lần trên GPU này.

:::question tf32-claims

## Kích thước, căn lề và tile

Tensor core nhân các khối nhỏ, nên một ma trận bất kỳ phải được chia thành **tile**. Nếu kích thước không chia hết, tile ở mép được đệm số 0 và phần đệm vẫn tốn thời gian. Với tile $t$ theo cả ba chiều, chi phí tương đối là

$$\frac{\lceil m/t \rceil\, t \cdot \lceil k/t \rceil\, t \cdot \lceil n/t \rceil\, t}{m\,k\,n}.$$

Với $n = 4\,097$ và tile 64: $4\,160^3 / 4\,097^3 = 1{,}047$, tức chỉ phí 4,7 %. Với $n = 65$: $(128/65)^3 = 7{,}6$ lần. Mô hình này nói phần đệm chỉ quan trọng khi ma trận nhỏ. Đo có đúng vậy không?

:::question tile-padding

**Kích thước lớn.** BF16 trên RTX 5060 Ti, cách đo như trên:

| Phép nhân | TFLOP/s |
|---|---|
| $n = 4\,096$ | 48,0 |
| $n = 4\,094$ | 46,0 |
| $n = 4\,098$ | 43,1 |
| $n = 4\,095$ | 23,9 |
| $n = 4\,097$ | 23,1 |

Hai số chẵn mất 4 % và 10 %, nhiều hơn mô hình đoán (0,1 % và 4,6 %) nhưng vẫn cùng cỡ vài phần trăm. Các số **lẻ** thì mô hình hụt hẳn: chúng mất một nửa. Thủ phạm không thể là phần đệm, vì 4 095 cần ít đệm hơn 4 094. Tách nguyên nhân bằng cách đổi từng thứ một:

| Thay đổi | TFLOP/s |
|---|---|
| $n = 4\,095$, hàng của cả ba ma trận cách nhau 4 096 số | 23,7 |
| $n = 4\,096$, hàng cách nhau 4 098 số | 46,0 |
| $n = 4\,096$, hàng cách nhau 4 097 số | 23,9 |
| $n = 4\,096$, ma trận $A$ bắt đầu dời một số (2 byte) | 23,8 |

Với phép nhân hai ma trận lớn, một số lẻ trong kích thước, trong khoảng cách giữa hai hàng, hay trong địa chỉ đầu đều đủ để mất một nửa. Căn lại hàng cho $n = 4\,095$ không cứu được. Một số BF16 dài 2 byte, nên "chẵn" nghĩa là căn theo 4 byte. Giả thuyết khớp với cả bốn dòng: kernel nhanh của cuBLAS nạp BF16 theo cặp 4 byte, và khi cặp bị cắt ở đâu đó thì thư viện chọn một kernel khác chậm hơn. Mã nguồn cuBLAS không công khai nên đây vẫn là giả thuyết; hiện tượng thì đo được.

Số lẻ xuất hiện ở đâu trong thực tế? Ví dụ quen nhất là từ vựng của GPT-2: 50 257 token, nên `lm_head` có một chiều lẻ. nanoGPT đệm nó lên 50 304, bội của 64 gần nhất, bằng cách thêm 47 hàng không bao giờ dùng. Nếu phép nhân đủ lớn để giống phép đo trên, chỉ cần tránh số lẻ là đã lấy lại phần lớn.

Một chỗ khác là lát cắt theo chiều cuối như `x[:, 1:]` trên tensor BF16: nó không chép dữ liệu, chỉ dời địa chỉ đầu đi 2 byte, đúng trường hợp ở dòng cuối của bảng. Khi một lớp chậm gấp đôi mà không rõ lý do, hãy in `x.shape`, `x.stride()` và `x.data_ptr() % 4` trước khi mở profiler.

**Độ rộng MLP.** Mục 5.2, bài 1 làm tròn $d_\text{ff}$ lên bội của 256 hay 1 024 để tránh các kích thước chạy chậm. Để xem làm tròn đáng bao nhiêu, nhân $(4\,096, 4\,096)$ với $(4\,096, d_\text{ff})$:

| $d_\text{ff}$ | TFLOP/s | Thời gian (ms) |
|---|---|---|
| 10 922 (chưa làm tròn, Llama 2 7B) | 46,6 | 7,86 |
| 11 008 (bội của 256) | 47,4 | 7,80 |
| 14 198 (chưa làm tròn, Llama 3 8B) | 47,0 | 10,14 |
| 14 336 (bội của 1 024) | 47,5 | 10,13 |
| 14 335 | 24,2 | 19,85 |

Làm tròn lên 11 008 không làm chậm đi và cho thêm 0,8 % tham số gần như miễn phí, nhưng cũng chỉ lợi 1–2 % FLOP/s. Với phép nhân cỡ này trên GPU này, điều cần tránh là số lẻ, không phải số không chia hết cho 256. Bội lớn vẫn có lý do khác: chia đều cho nhiều GPU (mục 23.1, bài 2), và các phiên bản thư viện hay GPU khác có thể nhạy hơn.

**$d_\text{head}$.** Quy ước 64 hay 128 thường được giải thích là "vừa với tensor core"; mục 8.3–8.6, bài 2 đã nói lời giải thích đó chỉ đúng một phần. Đây là phép đo đằng sau câu ấy. Tính điểm attention của 32 head, $(32, 2\,048, d) \times (32, d, 2\,048)$:

| $d_\text{head}$, bội của 8 | 48 | 56 | 64 | 72 | 80 | 96 | 112 | 120 | 128 | 136 | 160 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Thời gian (ms) | 1,29 | 1,34 | 1,35 | 1,71 | 1,72 | 1,75 | 2,15 | 2,21 | 2,19 | 2,57 | 2,57 |

| $d_\text{head}$ khác | 60 | 62 | 63 | 65 | 66 | 68 | 127 | 129 |
|---|---|---|---|---|---|---|---|---|
| Thời gian (ms) | 0,73 | 0,74 | 0,98 | 1,23 | 0,89 | 0,89 | 1,70 | 1,98 |

Ở bảng đầu, thời gian đi theo bậc 32: 48–64, 72–96, 112–128, 136–160. Đó là điều mô hình tile đoán với tile 32 ở chiều giữa, và 64, 96, 128 nằm cuối bậc nên dùng trọn tile. Nhưng các kích thước ở bảng sau lại nhanh hơn các bội của 8 gần chúng, kể cả số lẻ, có lẽ vì cuBLAS chọn cho chúng một kernel khác. Vậy "vừa với tile" chỉ đúng một phần, **bên trong một kernel**; kernel nào được chọn ảnh hưởng nhiều hơn.

Đừng đổi $d_\text{head}$ thành 60 vì bảng này. Nó đo **một** lời gọi, với một hình dạng, một phiên bản thư viện, trên một GPU. Phép nhân ở đây còn ghi 268 MB điểm ra bộ nhớ, riêng việc đó mất 0,63 ms ở 424 GB/s, gần hết 0,73 ms của $d_\text{head} = 60$. Kernel attention thật (mục 2.6, bài 4) không ghi ma trận này, nên bảng không cho biết $d_\text{head}$ nào tốt cho nó.

**Ma trận nhỏ.** Đây mới là chỗ mất nhiều nhất:

| $n$ | 128 | 256 | 512 | 1 024 | 2 048 | 8 192 |
|---|---|---|---|---|---|---|
| TFLOP/s | 0,33 | 2,7 | 17,8 | 38,8 | 46,5 | 48,3 |
| Thời gian (µs) | 12,6 | 12,4 | 15,1 | 55 | 370 | 22 777 |

Từ $n = 128$ lên 256, số phép tính gấp 8 mà thời gian không đổi: khoảng 12 µs là sàn. Cỡ đó ngang thời gian PyTorch cần để gửi một phép nhỏ (9–12 µs, mục 20.1, bài 2), nên phép đo này không tách được GPU chờ lệnh với kernel có quá ít luồng để lấp đầy 36 SM (bài 1). Hãy gộp nhiều phép nhân nhỏ thành một phép lớn hoặc một phép theo batch.

## Gộp hai phép nhân

Mục 8.2, bài 2 kể rằng vLLM gộp `gate_proj` và `up_proj` của SwiGLU thành một phép nhân rộng 28 672 thay vì hai phép 14 336. Đo hai cách trên RTX 5060 Ti với $P$ token vào, đầu vào rộng 4 096, BF16, cách đo như các bảng trên:

| $P$ | Một phép (ms) | Hai phép (ms) |
|---|---|---|
| 1 | 0,619 | 0,602 |
| 8 | 0,589 | 0,701 |
| 64 | 0,617 | 0,621 |
| 512 | 2,514 | 2,545 |
| 4 096 | 20,247 | 20,266 |

Lợi 16 % ở $P = 8$, nhưng thua 3 % ở $P = 1$ và chỉ lợi quanh 1 % hoặc ít hơn ở các cỡ còn lại. Từng phép đã đủ lớn, nên gộp thêm không giúp tensor core. Bớt một lần gọi kernel cũng không giải thích được 0,11 ms ở $P = 8$, vì khi đó mọi dòng phải lợi gần như nhau; bài chưa tìm ra nguyên nhân.

## Cân bằng máy

Bảng trên giấu một điều quan trọng hơn. Từ 1 lên 64 token, số phép tính gấp 64 mà thời gian đứng yên ở 0,6 ms. Vì sao? Ở $P$ nhỏ, việc tốn thời gian là đọc ma trận trọng số: $4\,096 \cdot 28\,672 \cdot 2$ byte = 235 MB, ở 426 GB/s mất 0,55 ms, dù nhân với một hay 64 token.

Tỉ số quyết định là **cân bằng máy**

$$R = \frac{F}{W} \quad \text{(FLOP mỗi byte)},$$

số phép tính GPU làm được trong thời gian đọc một byte. Với BF16:

| | $F$ (TFLOP/s) | $W$ | $R$ (FLOP/byte) |
|---|---|---|---|
| H100 SXM | 989,5 | 3,35 TB/s | 295 |
| RTX 5060 Ti | 47,4 | 448 GB/s | 106 |

Nhân $P$ token với trọng số BF16 làm 2 FLOP cho mỗi trọng số mỗi token, trên 2 byte mỗi trọng số: $P$ FLOP mỗi byte. Vậy $P < R$ thì GPU chờ bộ nhớ, $P > R$ thì chờ tensor core. Trên RTX 5060 Ti ranh giới là khoảng 106 token, và bảng khớp: 64 token còn miễn phí, 512 token đã tính bằng FLOP (47,8 TFLOP/s). Decode một chuỗi có $P = 1$, dùng chưa tới 1 % tensor core. Đây là lý do của batching, và mục 14, bài 2 dựng mô hình đầy đủ từ $R$.

:::question machine-balance

## Bài tập

Bạn sẽ viết `peak_flops.py`:

- `peak_flops`, `machine_balance`, `share_of_peak`: đỉnh, $R$ và phần của đỉnh đạt được, ở xung nhịp ghi trên giấy hoặc xung nhịp lúc đo.
- `flop_per_clock`: giải mã một con số quảng cáo.
- `round_to_tf32`: làm tròn TF32 đúng từng bit.
- `matmul_flops`, `tiled_matmul_flops`: chi phí của phần đệm.

Test kiểm tra hai GPU của bài, bảng của RTX 5080 trong whitepaper, xung nhịp riêng cho từng kiểu, TF32 so với một bản tham chiếu tính bằng số nguyên Python trên 8 000 giá trị, các trường hợp đúng giữa, tràn sang số mũ, vô cực và NaN, và phần đệm khi mỗi chiều có tile khác nhau.

:::exercise tensor-core-peak

## Tóm tắt

- Đỉnh $F$ là số SM × FLOP mỗi chu kỳ × xung nhịp: 989 TFLOP/s cho H100 và 47,4 cho RTX 5060 Ti ở BF16 dense. Chia đôi mọi con số "with sparsity" và hỏi kiểu dữ liệu nào.
- TF32 làm tròn đầu vào FP32 còn 10 bit định trị ngay trước tensor core: gấp 7,4 lần đỉnh FP32 trên H100, nhanh 1,5 lần trên RTX 5060 Ti.
- Ma trận BF16 lớn đạt 98 % đỉnh. Ma trận nhỏ thì không, và ma trận lớn mất một nửa khi kích thước, khoảng cách hàng hay địa chỉ là số lẻ; bội của 256 chỉ lợi 1–2 % trong phép đo này.
- $R$ là 295 và 106 FLOP/byte. Dưới $R$ token mỗi lượt đọc trọng số, bộ nhớ (bài 2) quyết định tốc độ chứ không phải tensor core; mục 14 tiếp tục từ đây.
