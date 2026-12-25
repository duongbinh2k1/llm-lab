# Vòng lặp prefill và decode, và thời gian của một bước

Giữa lúc bấm Enter và lúc câu trả lời xong, GPU chạy một lần prefill và vài trăm bước decode. Mục 14, bài 3 đã cho **cận dưới** của mỗi bước từ thông số phần cứng. Bài này hỏi tiếp: thời gian thật đi đâu, và có dự đoán được một lần sinh chưa từng đo không?

Mọi số "đo được" dưới đây lấy trên một RTX 5060 Ti (torch 2.16.0, WSL2, BF16, chế độ eager), với một mô hình có hình dạng của Llama 3.2 3B và trọng số ngẫu nhiên. Trọng số không ảnh hưởng tới thời gian; hình dạng thì có. Mỗi con số là trung vị của nhiều lần lặp sau khi làm nóng; vòng đo bị nhiễu được đo lại.

## Một lần sinh trên trục thời gian

Cho prompt dài $P$ token và cần sinh $T$ token (mục 8.7, bài 1 gọi số này là $G$). Vòng lặp có hai pha:

1. **Prefill**: cả $P$ token đi qua mô hình trong một bước, K và V của chúng được ghi vào cache. Logits ở vị trí cuối cho token sinh ra **đầu tiên**.
2. **Decode**: token vừa sinh đi qua mô hình, đọc cache, ghi thêm một vị trí, cho token kế tiếp. Lặp lại $T - 1$ lần.

Prefill đã cho một token, nên chỉ cần $T - 1$ bước. Token cuối cùng không bao giờ đi qua mô hình. Bước decode thứ nhất đọc $P$ token trong cache, bước cuối đọc $P + T - 2$.

Hai pha khác hẳn về hình dạng. Prefill nhân $P$ hàng (mỗi token một hàng) với ma trận trọng số trong một lần. Decode đọc lại toàn bộ trọng số để nhân **một** hàng cho mỗi request. Với $P = 1\,024$, prefill mất 142 ms cho 1 024 token, còn một bước decode mất 19,4 ms cho một token: tính trên mỗi token, decode đắt gấp 140 lần.

:::question loop-order

## Đồng hồ nói dối thế nào

Đoạn code này trông hợp lý nhưng đo sai:

```python
t0 = time.perf_counter()
logits = model(ids, cache)          # forward
t1 = time.perf_counter()
token = logits.argmax(-1)           # sample
t2 = time.perf_counter()
token_id = token.item()             # read the token on the CPU
t3 = time.perf_counter()
```

Kết quả với $P = 1\,024$, tính bằng ms, so với cùng vòng lặp có `torch.cuda.synchronize()` trước mỗi lần đọc đồng hồ:

| | Forward | Chọn token | Đọc token | Tổng |
|---|---|---|---|---|
| Prefill, không đồng bộ | 18,1 | 0,03 | **124** | 142 |
| Prefill, có đồng bộ | **142** | 0,21 | 0,12 | 143 |
| Decode, không đồng bộ | 13,6 | 0,03 | 6,3 | 19,9 |
| Decode, có đồng bộ | 19,5 | 0,10 | 0,06 | 19,6 |

Tổng giống nhau, cách chia thì trái ngược. Mục 3.3, bài 3 đã nói lý do: lệnh CUDA bất đồng bộ, nên `model(...)` trả về khi kernel mới chỉ nằm trong hàng đợi. Dòng nào đầu tiên cần kết quả trên CPU thì dòng đó đợi hộ mọi dòng trước. Ở đây là `.item()`, như thể chép một số nguyên từ GPU mất 124 ms.

Trong một bảng profile chỉ có thời gian CPU, dòng chậm nhất thường là dòng **đợi**. Muốn biết từng phần thì đồng bộ ở hai đầu, hoặc dùng CUDA event. Cả bước thì đo từ token tới token.

:::question naive-timer

## CPU chạy trước, GPU chạy sau

Ở bước decode, CPU mất khoảng 13 ms chỉ để **gửi lệnh** (launch): chạy code Python của từng lớp và xếp hàng trăm kernel vào hàng đợi. Nhưng cả bước chỉ mất 19,4 ms, không phải $13 + 19$: GPU bắt đầu kernel đầu tiên gần như ngay và chạy **song song** với việc CPU gửi các kernel sau:

```
CPU  |== launch 13 ms ==|.... wait ....|sample|read|
GPU    |========= kernels 19 ms ==========|
```

Khi GPU luôn có việc trong hàng đợi, thời gian gửi lệnh bị che và một bước dài xấp xỉ $\max(\text{gửi}, \text{GPU})$. Vì vậy có hai chế độ:

- **GPU quyết định**: kernel dài hơn việc gửi chúng. Mô hình chi phí của bài này áp dụng.
- **CPU quyết định**: kernel ngắn hơn, GPU ngồi đợi lệnh kế tiếp. GPU nhanh hơn không giúp gì.

Mô hình cỡ 1B trên cùng máy đứng sát ranh giới: gửi 7,0 ms, cả bước 8,6 ms. Để biết mình đang ở chế độ nào, so thời gian forward không đồng bộ với thời gian cả bước.

Phần còn lại của vòng lặp là chọn token. Với một request, argmax mất 0,10 ms và top-p bằng cách sắp xếp cả vocab mất 0,44 ms. Ở batch 16, top-p mất 1,2 ms. Chép **toàn bộ** logits về CPU để chọn ở đó mất 1,1 ms, còn chỉ chép 16 token đã chọn mất 0,04 ms. Những phần này nằm **sau** kernel cuối nên cộng thẳng vào thời gian bước, và chỉ nhỏ khi việc chọn nằm trên GPU.

:::question hidden-launch

## Đếm việc của một bước cho đúng

Để dự đoán phần GPU, cần đếm FLOP và byte. Mục 14, bài 3 đã đếm chính xác; dạng làm tròn $2N$ FLOP cho mỗi token, với $N$ là số tham số, chỉ đủ cho **ước lượng**. Nhắc lại hai chỗ khác nhau, với $V$ là cỡ vocab và $d$ là $d_\text{model}$:

- **Bảng embedding là phép tra**, không tốn FLOP. Nếu lớp ra dùng bảng **riêng** (untied), phần embedding cũng gần như không được đọc: chỉ vài dòng trong 128 256.
- **Prefill chỉ cần logits ở vị trí cuối.** Lớp ra tốn $2Vd$ FLOP cho mỗi hàng logits, và prefill tính một hàng chứ không phải $P$ hàng.

Gọi $N_\text{body}$ là số tham số còn lại sau khi bỏ embedding và lớp ra: $N - Vd$ khi hai bảng dùng chung (tied), $N - 2Vd$ khi riêng. Một bước đưa $x$ token qua mô hình và tính $r$ hàng logits cần, với $b$ byte mỗi phần tử,

$$\text{FLOP} = 2 N_\text{body}\, x + 2 V d\, r, \qquad \text{byte trọng số} = b\,(N_\text{body} + V d).$$

**Ví dụ tính tay.** Llama 3 8B có $N = 8{,}0303$ tỉ và hai bảng riêng, mỗi bảng $Vd = 128\,256 \cdot 4\,096 = 0{,}5253$ tỉ. Vậy $N_\text{body} = 8{,}0303 - 2 \cdot 0{,}5253 \approx 6{,}980$ tỉ. Prefill 2 000 token tốn $2 \cdot 6{,}980 \cdot 10^9 \cdot 2\,000 = 27{,}9$ TFLOP; dạng làm tròn $2NP$ cho 32,1, cao hơn 15 %. Một bước decode đọc $2 \cdot (6{,}980 + 0{,}525) = 15{,}0$ GB thay vì 16,1. Vì vậy $2NP$ chia cho tốc độ tính không phải cận dưới của prefill.

Hai thứ vẫn bị bỏ qua. FLOP của attention: với $L$ lớp và $H$ head, prefill thêm $2 L H d_\text{head} P(P+1)$ (mục 14, bài 3), bằng 12 % FLOP của trọng số ở $P = 4\,096$ với mô hình 3B này, và tăng theo $P$. Byte của cache đang được ghi: không đáng kể.

:::question prefill-flops

## Mô hình thời gian của một bước

Các phép nhân với trọng số vừa phải đọc trọng số vừa phải tính, và phần chậm hơn quyết định. Sau đó attention đọc cache. Hai việc nằm ở những kernel khác nhau, chạy lần lượt, nên cộng lại:

$$t_\text{step} = t_0 + \max\!\left(\frac{\text{FLOP}}{\eta_F F},\ \frac{\text{byte trọng số}}{\eta_W W}\right) + \frac{\kappa\, n_\text{read}}{\eta_W W}.$$

Ở đây $F$ là tốc độ tính và $W$ là băng thông bộ nhớ ghi trên giấy ($W$ không phải cửa sổ attention của mục 8.3–8.6); $\kappa$ là số byte cache của một token; $n_\text{read}$ là số token được đọc từ cache, cộng trên mọi request. Decode $B$ request, mỗi request có $n$ token trong cache, thì $x = B$ và $n_\text{read} = Bn$. Với $t_0 = 0$ và $\eta = 1$, đó là cận của mục 14, bài 3 khi bỏ FLOP của attention; lúc decode, tính attention nhanh hơn nhiều so với đọc cache của nó. Ba hằng số phải đo:

- $\eta_F$ và $\eta_W$: phần đạt được của $F$ và $W$. $\eta_W$ gộp cả trọng số lẫn cache; mục 14, bài 3 đo riêng cache: 69–77 %.
- $t_0$: phần cố định của mỗi bước, gồm các kernel nhỏ, khoảng trống giữa chúng và phần đuôi gửi lệnh không được che. Nó **không** phải thời gian gửi: $t_0 \approx 4$ ms, gửi mất 13 ms.

**Ví dụ tính tay**, dùng hằng số sẽ khớp ở phần sau: $\eta_F F = 0{,}806 \cdot 47{,}4 = 38{,}2$ TFLOP/s, $\eta_W W = 0{,}853 \cdot 448 = 382$ GB/s, $t_0 = 3{,}8$ ms. Mô hình 3B có hai bảng dùng chung, trọng số 6,43 GB, $N_\text{body} = 2{,}819$ tỉ, $\kappa = 114\,688$ byte.

- Decode một request có 2 048 token trong cache: tính mất $6{,}43 \cdot 10^9 / (38{,}2 \cdot 10^{12})$ s = 0,2 ms, đọc trọng số mất $6{,}43 / 382$ s = 16,8 ms, nên lấy 16,8. Cache: $114\,688 \cdot 2\,048 / (382 \cdot 10^9)$ s = 0,6 ms. Tổng $3{,}8 + 16{,}8 + 0{,}6 = 21{,}2$ ms. Đo được 20,3.
- Prefill 512 token: tính mất $2 \cdot 2{,}819 \cdot 10^9 \cdot 512 / (38{,}2 \cdot 10^{12})$ s = 75,6 ms, lớn hơn 16,8. Tổng $3{,}8 + 75{,}6 = 79{,}4$ ms. Đo được 74,0.

Bước chuyển từ giới hạn bởi băng thông sang giới hạn bởi tính toán khi hai vế của $\max$ bằng nhau, gọi là **điểm gãy** (knee). Khi decode ở BF16, đó là ở $x = \eta_F F / (\eta_W W)$, tức $38{,}2 / 0{,}382 = 100$ token trên máy này. Dưới mức đó, thêm request vào batch chỉ làm bước dài hơn chút ít: 64 request ($n = 64$) mất 24,1 ms, một request mất 19,7.

## Khớp ba hằng số

Nếu biết mỗi bước thuộc chế độ nào, công thức là **tuyến tính** theo ba ẩn $t_0$, $1/(\eta_F F)$ và $1/(\eta_W W)$, và đây là bình phương tối thiểu thường (mục 4.1, bài 1). Nhưng ta không biết, và 20 phép đo có $2^{20}$ cách gán chế độ. May là bước $i$ giới hạn bởi tính toán khi

$$\frac{\text{FLOP}_i}{\eta_F F} \ge \frac{\text{byte}_i}{\eta_W W} \iff \frac{\text{FLOP}_i}{\text{byte}_i} \ge \frac{\eta_F F}{\eta_W W}.$$

Vế phải là một hằng số chung. Vậy sau khi sắp xếp theo cường độ tính toán, chế độ đổi đúng **một** lần. Với $m$ phép đo chỉ có tối đa $m$ ngưỡng: thử hết, mỗi ngưỡng giải một bài bình phương tối thiểu, tính sai số bằng chính công thức có $\max$, giữ ngưỡng tốt nhất.

Thêm một quyết định: tối thiểu hóa sai số **tương đối** $\hat{t}_i / t_i - 1$, bằng cách chia mỗi dòng cho $t_i$. Prefill 4 096 token mất 623 ms, còn một bước decode mất 20 ms. Với sai số tuyệt đối, phép khớp sẽ chỉ lo cho prefill và bỏ mặc decode.

Kết quả trên lưới đo ($P$ từ 16 tới 4 096; $B$ từ 1 tới 512, $n$ từ 64 tới 8 000):

| Dữ liệu dùng để khớp | $t_0$ (ms) | $\eta_F$ | $\eta_W$ | Sai số rms | Sai số lớn nhất |
|---|---|---|---|---|---|
| Decode | 1,1 | 0,72 | 0,75 | 4 % | 10 % |
| Prefill | 6,3 | 0,86 | 0,98 | 4 % | 8 % |
| Cả hai | 3,8 | 0,81 | 0,85 | 5 % | 11 % |

Một bộ hằng số phục vụ được cả hai pha. Nhưng ba dòng của bảng khác nhau nhiều, và đó là một cảnh báo.

:::question fit-by-hand

**Hằng số nào thật sự được dữ liệu xác định?** Nhìn dòng prefill. $\eta_W = 0{,}98$ nghĩa là đạt 98 % băng thông trên giấy, trong khi phép đọc bộ nhớ thuần trên cùng card chỉ đạt 93–95 % (mục 14, bài 2 và mục 13.2, bài 2). Thêm FLOP của attention vào mô hình, phép khớp prefill còn cho $\eta_W = 1{,}09$, tức là nhanh hơn phần cứng.

Lý do: mọi prefill ngắn đều tốn $t_0$ cộng thời gian đọc trọng số, và cả hai không đổi theo $P$, nên chúng chỉ cho biết **tổng**. Để tách, phép khớp phải lấy $t_0$ từ các prefill dài: kẻ đường thẳng qua chúng và đọc giá trị tại $P = 0$. Các điểm đó dài hàng trăm ms, nên sai 1 % ở chúng đã dời $t_0$ vài ms, và $\eta_W$ phải bù lại.

Muốn tách được $\eta_W$ thì phải có thứ gì làm số byte thay đổi trong khi $t_0$ đứng yên. Đó là cache: các bước decode với $n$ khác nhau. $\eta_F$ thì cần những bước giới hạn bởi tính toán với số token khác nhau. Về mặt đại số, ma trận của bài toán phải có hạng 3; hạng nhỏ hơn thì vô số bộ hằng số khớp như nhau, và hàm khớp nên báo lỗi.

Hạng 3 là điều kiện cần, chưa phải đủ. Lấy bốn prefill từ 512 tới 4 096 token, sinh thời gian từ công thức với $\eta_W W = 400$ GB/s, không nhiễu, rồi khớp lại: kết quả là 89 GB/s với sai số bằng 0. Prefill ngắn nhất bị coi là giới hạn bởi băng thông, và một điểm đứng một mình ở phía của nó luôn khớp hoàn hảo. **Sai số nhỏ không chứng minh hằng số đúng**; hãy có ít nhất vài bước ở mỗi phía.

Vì vậy đừng đọc $\eta_F = 0{,}86$ như một tính chất của GPU. Nó là tham số của một mô hình đơn giản, dùng được trong vùng đã đo. Cùng một lưới, chỉ lấy 19 trong 44 phép đo như file của bài tập, cho $t_0$ = 5,3 ms và $\eta_W$ = 0,89 thay vì 3,8 và 0,85. Bỏ thêm một điểm bất kỳ, $t_0$ chạy từ 4,0 tới 5,8 ms. Dự đoán cả lần sinh $P = 3\,000$, $T = 100$ thì chỉ đổi 2 %: $t_0$ và $\eta_W$ bù nhau.

:::question identifiable

## Dự đoán những lần sinh chưa đo

Phép thử thật là dữ liệu không dùng để khớp. Với $P = 3\,000$, $T = 100$: prefill $3{,}8 + 443 = 447$ ms; bước decode trung bình đọc 3 049 token, mất $3{,}8 + 16{,}8 + 0{,}9 = 21{,}5$ ms; tổng $0{,}447 + 99 \cdot 0{,}0215 = 2{,}58$ s.

Sáu lần sinh dưới đây dùng bộ hằng số chung. Với $B > 1$, các prompt được prefill lần lượt, rồi decode cùng nhau. Cột cuối là cận dưới ($t_0 = 0$, $\eta = 1$) chia cho thời gian đo.

| $B$ | $P$ | $T$ | Đo: prefill + decode (s) | Dự đoán (s) | Sai số tổng | Cận / đo |
|---|---|---|---|---|---|---|
| 1 | 300 | 200 | 0,05 + 4,08 | 0,05 + 4,13 | +1 % | 0,71 |
| 1 | 3 000 | 100 | 0,44 + 2,08 | 0,45 + 2,13 | +3 % | 0,74 |
| 1 | 6 000 | 100 | 0,96 + 2,17 | 0,89 + 2,22 | −1 % | 0,73 |
| 8 | 1 500 | 100 | 1,72 + 2,43 | 1,80 + 2,41 | +2 % | 0,76 |
| 32 | 700 | 100 | 3,19 + 2,96 | 3,43 + 2,75 | +1 % | 0,76 |
| 24 | 200 | 300 | 0,93 + 7,26 | 0,80 + 6,92 | −6 % | 0,67 |

Tổng sai không quá 6 %, nhưng từng phần sai tới 14 %: có dòng hai phần bù nhau. Prefill 6 000 token bị đoán thấp 8 %, có lẽ vì mô hình bỏ FLOP của attention, bằng 18 % FLOP của trọng số ở độ dài đó. Cận dưới bằng 67–76 % thời gian thật.

## Mô hình sai ở đâu: bước trộn

Engine hiện đại hay ghép vào một bước vừa các request đang decode, vừa một **khúc** (chunk) $c$ token của một prompt mới (mục 19.1, bài 3). Theo mô hình, $x = B + c$ token cùng đi qua trọng số, và nếu $x$ còn dưới 100 thì khúc prompt gần như **miễn phí**. Đo với $B = 32$, mỗi request có 512 token trong cache. Mỗi dòng có mốc riêng: bước chỉ có 32 decode, đo xen kẽ với bước trộn đó (ms).

| Khúc $c$ | Phần trước của prompt trong cache | Chỉ decode | Bước trộn | Thêm | Mô hình cho bước trộn |
|---|---|---|---|---|---|
| 32 | 0 | 27,85 | 30,97 | 3,12 | 25,6 (−18 %) |
| 96 | 0 | 27,82 | 34,51 | 6,69 | 28,3 (−18 %) |
| 128 | 0 | 27,87 | 40,18 | 12,31 | 33,0 (−18 %) |
| 224 | 0 | 27,93 | 49,46 | 21,53 | 47,2 (−5 %) |
| 256 | 0 | 28,03 | 57,26 | 29,23 | 51,9 (−9 %) |
| 1 024 | 0 | 28,61 | 161,81 | 133,20 | 165,2 (+2 %) |
| 128 | 2 048 | 28,13 | 51,11 | 22,98 | 33,6 (**−34 %**) |
| 512 | 2 048 | 28,62 | 122,29 | 93,67 | 90,3 (**−26 %**) |

Khúc nhỏ **không** miễn phí. Chi phí còn tăng giật cục: từ 96 lên 128 token thêm 5,6 ms, trong khi từ 32 lên 96, một khoảng dài gấp đôi, chỉ thêm 3,6. Để tìm lý do, ta đo riêng các phép nhân với trọng số, bỏ attention, theo số token $x$:

| $x$ | 64 | 65 | 128 | 129 | 192 | 193 | 256 | 257 | 320 |
|---|---|---|---|---|---|---|---|---|---|
| ms | 18,4 | 20,5 | 21,3 | 27,0 | 27,5 | 35,2 | 36,1 | 43,1 | 43,9 |

Đây là một **cầu thang**: thời gian gần như phẳng trong mỗi bậc 64 token và nhảy ngay sau bội của 64. Hình dạng đó gợi ý rằng thư viện nhân ma trận xử lý các hàng theo khối 64, nhưng bài chỉ thấy thời gian, chưa kiểm chứng nguyên nhân. Với $B = 32$, khúc 96 token cho $x = 128$, nằm trọn trong bậc; khúc 128 token cho $x = 160$, đã sang bậc sau. Prefill 200 token bị đoán thấp 14 % ở phần trước cũng khớp với hình này: 200 vừa qua 192.

Phần còn lại là việc riêng của khúc prompt ngoài các phép nhân đó: attention, RoPE, ghi cache. Đo gộp, chúng tốn 3–5 ms cho $c \le 256$ bất kể $B$, khi chưa có gì trong cache. Gọi $t_\text{lin}(x)$ là cầu thang ở trên:

$$t_\text{trộn} \approx t_\text{decode} + t_\text{chunk} - t_\text{lin}(B) - t_\text{lin}(c) + t_\text{lin}(B + c).$$

Tức là thay hai lần nhân trọng số bằng một lần chung. Với $B = 32$, $c = 128$: $27{,}9 + 25{,}0 - 18{,}3 - 21{,}3 + 27{,}2 = 40{,}5$ ms, đo được 40,2. Trên cả 29 phép đo của 21 tổ hợp, sai số rms là 2 %, lớn nhất 7 %. Công thức cho biết các phần **cộng lại đúng**, không giải thích vì sao từng phần đắt như vậy.

**Từ khúc thứ hai trở đi còn đắt hơn.** Đó là hai dòng cuối của bảng, khi phần trước của prompt đã nằm trong cache. Mô hình thấp 34 % và 26 %, dù $x = 544$ đã xa điểm gãy. Phần thiếu nằm ngoài các phép nhân với trọng số: 14 ms ở khúc 128 token, thay vì 4 ms khi cache trống. Có lẽ nó ở attention của khúc với cache và mask, nhưng bài chưa tách ra được.

**Dùng mô hình ở đâu.**

- **Dùng được** cho prefill cả prompt và cho decode một token mỗi request: sai tối đa 11 % trên lưới đo, 14 % ở prefill 200 token ngoài lưới.
- **Bước trộn với khúc đầu của prompt**: thấp 2–27 % khi $c$ từ 32 tới 256, sai 1–4 % khi $c = 1\,024$. (Không tính bốn phép đo ở $B = 64$ mà riêng bước decode đã chậm bất thường, 41–291 ms thay vì 35, có lẽ vì bộ nhớ của card gần đầy.)
- **Không dùng** cho các khúc sau của một prompt dài mà không cộng thêm phần thiếu: thấp 26 và 34 % ở hai điểm đã đo. Mô phỏng prefill theo khúc như vậy là **lạc quan**; hãy thử lại kết luận với khúc đắt hơn chừng đó.

Một kết luận giữ được ở mọi tổ hợp đã đo: bước trộn **rẻ hơn** hai bước riêng 10–18 ms, vì trọng số chỉ đọc một lần.

**Vài token cho mỗi request**, như khi kiểm tra token đoán trước của speculative decoding (mục 20.1, bài 1), là trường hợp khác. Đo ở $n = 512$ (ms; hàng dưới chắc tới 10 %):

| Token mỗi request | 1 | 2 | 8 | Mô hình |
|---|---|---|---|---|
| $B = 8$ | 22,6 | 27,6 | 28,4 | 21,9; 21,9; 21,9 |
| $B = 32$ | 31 | 40 | 60 | 25,6; 25,6; 51,8 |

Ở $B = 8$, token thứ hai thêm 5 ms: đắt hơn gần một phần tư, chứ không miễn phí như mô hình nói. Phần này nằm ngoài phép nhân với trọng số, chưa rõ nguyên nhân. Sau đó thời gian gần như phẳng, vì $x$ chưa vượt 64.

:::warning
Các con số của bài này thuộc về một card và một phiên bản PyTorch. Khi mô phỏng H100, khóa học dùng $t_0$ = 2 ms, $\eta_F$ = 0,7, $\eta_W$ = 0,8 và luôn ghi rõ đó là **giả định**. Cái mang đi được là phương pháp.
:::

:::question symptom-to-cause

## Bài tập

`step_cost.py` có sẵn các dataclass và 19 phép đo thật trên RTX 5060 Ti, nên chương trình in ra $t_0$ = 5,3 ms như vừa nói. Phần cần viết:

- `step_work`, `prefill_work`, `decode_work`, `mixed_work`: đếm FLOP và byte, với bảng embedding dùng chung hay riêng.
- `step_time`, `knee_batch`: công thức thời gian và batch nhỏ nhất giới hạn bởi tính toán.
- `fit_constants`: khớp ba hằng số bằng cách thử mọi ngưỡng, và báo lỗi khi không ngưỡng nào cho hạng 3.
- `predict_generation`: thời gian tới token đầu và từng khoảng cách sau đó.

Test kiểm tra số đếm tính tay trên một mô hình nhỏ và trên Llama 3 8B, hai vế của $\max$, batch tại điểm gãy so với định nghĩa, hằng số khôi phục từ dữ liệu không nhiễu, kết quả khớp so với một bộ tối ưu tổng quát trên dữ liệu có nhiễu, các tập đo không đủ hạng hay chỉ cho tốc độ âm, và dự đoán ba lần sinh đã đo thật mà phép khớp không được thấy.

:::exercise step-cost-model

## Tóm tắt

- Một lần sinh là một prefill và $T - 1$ bước decode. Đồng hồ trên CPU gán thời gian cho dòng **đợi**; đồng bộ ở hai đầu, hoặc đo từ token tới token.
- Gửi lệnh chạy song song với GPU nên bị che, cho tới khi kernel ngắn hơn nó; giảm nó là việc của mục 20.1, bài 2.
- $t_0 + \max(\cdot) + $ thời gian đọc cache, với ba hằng số khớp được, đoán đúng cả lần sinh trong khoảng 6 % ở đây. Cận dưới ($t_0 = 0$, $\eta = 1$) chỉ bằng 67–76 % thời gian đo.
- Chỉ tin hằng số mà dữ liệu xác định: $\eta_F$ cần các bước giới hạn bởi tính toán với số token khác nhau, $\eta_W$ cần cache dài ngắn khác nhau.
- Mô hình đoán thấp bước trộn: khúc nhỏ không miễn phí, và khúc có cache phía trước bị đoán thấp 26–34 %; mục 19.1, bài 3 chọn cỡ khúc với điều này trong đầu. Bài 2 đi từ thời gian một bước tới độ trễ mà người dùng thấy.
