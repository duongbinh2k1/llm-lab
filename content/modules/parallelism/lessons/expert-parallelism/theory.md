# Chia chuyên gia

Trong một lớp MoE, mỗi token chỉ dùng $k$ trong $E$ chuyên gia, nhưng mọi chuyên gia phải nằm sẵn đâu đó: trọng số của DeepSeek-V3 ở BF16 là 1 249,9 GiB (mục 8.10, bài 2). Bài 2 đã chia một ma trận cho nhiều GPU. Với MoE có một cách tự nhiên hơn: đặt **nguyên** từng chuyên gia lên một GPU, rồi đưa token tới. Đó là **expert parallelism**.

Cách này khác mọi cách chia trước ở một điểm: router quyết định token đi đâu, nên lượng dữ liệu gửi và khối lượng việc của từng GPU **phụ thuộc dữ liệu**, và không GPU nào biết trước. Bài này theo một token qua một lớp, đếm byte của nó, rồi hỏi câu quyết định thời gian của cả lớp: GPU nào xong cuối cùng?

Ký hiệu như ở mục 8.10: $E$ chuyên gia, $k$ chuyên gia mỗi token, $d$ độ rộng, $D(B)$ số chuyên gia được chạm bởi $B$ token. $p$ là số rank, và ở đây **$B$ đếm token trên mỗi rank**. Các router trong bảng số của bài là router giả lập, có phân phối cho trước; chỗ nào nói về mô hình thật đều ghi nguồn.

## Ai giữ gì

Cách bố trí thường gặp gồm hai phần:

- **Attention chạy data parallel.** Mỗi rank giữ cả attention, các chuẩn hóa, router và shared expert, và có phần token của riêng nó. Những phần này nhỏ so với chuyên gia: với DeepSeek-V3, chuyên gia định tuyến chiếm 97,5 % tham số.
- **Chuyên gia định tuyến được chia.** Mỗi chuyên gia nằm trên một rank. Một mảng `owner`, với `owner[e]` là rank giữ chuyên gia $e$, là toàn bộ thông tin về cách đặt, và mọi rank có cùng bản của mảng này.

So với tensor parallel, mỗi chuyên gia vẫn là một ma trận nguyên, nên không cần cộng tổng riêng **bên trong** chuyên gia. Đổi lại, tensor parallel gửi cùng một lượng cho mọi token, còn ở đây số byte tùy router.

vLLM 0.35.0 có cả hai: mặc định các lớp MoE đi theo tensor parallel; bật `--enable-expert-parallel` thì chuyên gia được chia cho $p_\text{TP} \cdot p_\text{DP}$ rank.

## Dispatch, tính, combine

Một lớp chạy theo năm bước:

1. Mỗi rank chạy router trên token của mình, được chỉ số chuyên gia và giá trị cổng, đều cỡ (số token, $k$).
2. Với mỗi rank đích, chọn những token có ít nhất một chuyên gia ở đó. Token chỉ được gửi **một bản** cho mỗi rank đích, dù nó cần bao nhiêu chuyên gia ở đó.
3. **Dispatch**: một all-to-all (bài 1) gửi các hàng của $x$, kèm chỉ số chuyên gia và cổng. Phần cho chính mình không ra mạng. Mạng giả lập cho biết shape của tin nhận được; trên GPU thật, các rank phải trao đổi **số hàng** trước, hoặc cấp chỗ cố định cho trường hợp lớn nhất.
4. Mỗi rank gom token từ mọi nguồn, chạy mỗi chuyên gia **một lần** trên mọi hàng của nó.
5. **Combine**: all-to-all thứ hai đưa kết quả về rank gốc, và rank gốc cộng lại theo token.

Ví dụ với hai rank và bốn chuyên gia, `owner = [0, 0, 1, 1]`, $k = 2$. Rank 0 có token $a$ chọn chuyên gia (1, 2) với cổng (0,7; 0,3), và token $b$ chọn (2, 3) với cổng (0,6; 0,4). $a$ cần cả hai rank: một bản ở lại, một bản sang rank 1. $b$ chỉ cần rank 1, và được gửi một bản dù hai chuyên gia của nó đều ở đó. Rank 1 tính $0{,}3 f_2(a)$ và $0{,}6 f_2(b) + 0{,}4 f_3(b)$, gửi về đúng hai hàng. Rank 0 cộng: $y_a = 0{,}7 f_1(a) + 0{,}3 f_2(a)$.

Rank đích đã nhân cổng và cộng các chuyên gia của nó, nên trả về một hàng cho mỗi cặp (token, rank). Đây là quy tắc của bài tập, và cũng là khuôn của hàm `dispatch`/`combine` thông thường trong DeepEP 1.2.1: mỗi hàng đi kèm chỉ số chuyên gia (−1 cho chuyên gia không ở đó) và cổng, còn combine chỉ cộng. Các kernel độ trễ thấp của cùng thư viện chọn khác: gửi một hàng cho mỗi cặp (token, chuyên gia), và nhân cổng ở rank gốc. Cách đó nhiều byte hơn nhưng mỗi tin có chỗ cố định, bớt được bước gom hàng.

Phần khó viết đúng là **thứ tự hàng**. Combine không cần gửi kèm chỉ số token, nếu hai bên thỏa thuận: các hàng gửi tới rank $q$ xếp theo số token tăng dần, và kết quả trả về đúng thứ tự đó. Rank gốc tính lại được danh sách từ `experts` và `owner` của chính nó. Nếu một bên xếp theo thứ tự khác, mọi shape vẫn khớp và token nhận kết quả của nhau.

Backward dùng lại quy tắc của bài 1. Dispatch chép một hàng cho nhiều đích, nên backward của nó cộng gradient từ các đích đó: chính là combine. Combine cộng, nên backward của nó chép: chính là dispatch.

Sau backward, gradient của một chuyên gia đã gồm phần của token từ mọi rank và nằm trọn ở rank giữ nó, nên **không** all-reduce nữa; chỉ attention, router và các phần nhân bản khác mới cần. Bọc cả mô hình trong DDP là sai mà không có lỗi nào được báo: DDP chép trọng số của rank 0 cho mọi rank rồi lấy trung bình gradient, trộn những chuyên gia khác nhau có cùng shape.

Trong bài tập, lớp này được so với cách tính từng token trên một rank: ba kiểu đặt chuyên gia (rải đều, ngẫu nhiên, dồn hết vào một rank), số token mỗi rank khác nhau và có rank không có token nào. Sai số dưới $10^{-12}$ ở FP64. Trường hợp cuối không phải chuyện lạ: khi phục vụ, một rank có thể hết request. Nó vẫn phải gọi đủ các all-to-all, vì rank khác cần chuyên gia của nó và sẽ chờ mãi nếu nó không gọi.

:::question ep-step-order

## Bao nhiêu byte cho mỗi token

Mục 8.10, bài 2 đã cho một cận trên với Mixtral: hai chuyên gia ở hai GPU khác, mỗi token gửi 2 bản đi và 2 bản về, 32 KiB mỗi lớp. Con số thật nhỏ hơn vì hai lý do: hai chuyên gia có thể ở cùng rank, và một chuyên gia có thể ở ngay rank của token.

Giả sử router đều: mọi tập $k$ chuyên gia có xác suất như nhau. Mỗi rank giữ $E/p$ chuyên gia. Một rank **không** được chạm khi cả $k$ chuyên gia nằm trong $E - E/p$ chuyên gia còn lại, nên số rank trung bình một token chạm tới là

$$
n_\text{đích} = p\left(1 - \frac{\binom{E - E/p}{k}}{\binom{E}{k}}\right).
$$

Với Mixtral ($E = 8$, $k = 2$) trên bốn rank: $\binom{6}{2}/\binom{8}{2} = 15/28$, nên $n_\text{đích} = 4 \cdot 13/28 = 1{,}857$. Vì $1/p$ trong số đó là rank của chính token, số bản qua mạng là $n_\text{đích}(p-1)/p$:

| $p$ | Rank đích | Bản qua mạng | Dispatch + combine mỗi token mỗi lớp, BF16 |
|---|---|---|---|
| 2 | 1,571 | 0,786 | 12,6 KiB |
| 4 | 1,857 | 1,393 | 22,3 KiB |
| 8 | 2,000 | 1,750 | 28,0 KiB |

Đếm trên 4 000 token mỗi rank với router giả lập cho 0,779, 1,392 và 1,750 bản, khớp công thức. Khi $p$ tăng, số này tiến tới $k$ rồi dừng: **byte mỗi token bị chặn bởi $k$, không tăng mãi theo $p$**. Chỉ số và cổng thêm vài byte cho mỗi chuyên gia, không đáng kể cạnh $2d$ byte.

:::question mixtral-destinations

## Giới hạn số máy

Với DeepSeek-V3, $k = 8$, và 256 chuyên gia trải trên 8 máy lúc huấn luyện. Trong một máy có NVLink, giữa các máy chỉ có InfiniBand chậm hơn nhiều lần. Vì vậy DeepSeek-V3 gửi **hai chặng**: token qua InfiniBand một lần tới mỗi máy đích, vào GPU cùng vị trí, rồi GPU đó chuyển tiếp qua NVLink tới các GPU giữ chuyên gia. Combine đi ngược lại: GPU trung chuyển cộng các phần của máy mình, rồi gửi về đúng một hàng cho mỗi token.

Thứ đáng đếm khi đó là số **máy** mỗi token chạm tới. Công thức trên với 8 máy, mỗi máy 32 chuyên gia, cho 5,29 máy; 83 % số token chạm hơn 4 máy, và có token chạm cả 8.

DeepSeek-V3 đặt giới hạn ngay trong router: mỗi token tới **tối đa 4 máy**. Đây là phần chọn theo nhóm của mục 8.10, bài 1, với mỗi nhóm chuyên gia là một máy. Mỗi máy được chấm điểm bằng tổng $k/4 = 2$ điểm chuyên gia cao nhất của nó; giữ 4 máy điểm cao nhất, rồi lấy top-8 trong các máy đó. Chấm bằng 2 điểm cao nhất vì trung bình một máy được chọn sẽ góp 2 chuyên gia: tổng cả 32 điểm thì thưởng cho máy có nhiều chuyên gia điểm trung bình, còn chỉ một điểm cao nhất thì bỏ qua chuyên gia thứ hai.

Với điểm ngẫu nhiên đều, trung bình mỗi token trên 40 000 token và 5 seed:

| | Không giới hạn | Tối đa 4 máy |
|---|---|---|
| Máy chạm tới | 5,30 | 3,96 |
| Bản gửi sang máy khác, hai chặng | 4,64 | 3,46 |
| Bản gửi sang máy khác, thẳng tới từng GPU đích | 6,72 | 6,56 |
| Chuyên gia giữ lại so với top-8 tự do | 8 | 6,5 |

Số bản qua mạng chậm giảm 25 %, nhờ có hai chặng. Nếu gửi thẳng tới từng GPU đích như ở phần trước, với 64 GPU giới hạn này gần như vô ích: tám chuyên gia vẫn nằm trên gần tám GPU khác nhau. Quan trọng không kém, trường hợp xấu nhất có chặn: 4 bản thay vì 8. Tính ra thời gian: với 4 096 token mỗi GPU, $d = 7\,168$, dispatch FP8 và combine BF16 (kiểu số DeepSeek công bố cho hệ thống phục vụ của họ), một lớp tốn $2{,}0 + 4{,}1$ ms trên link 50 GB/s thay vì $2{,}7 + 5{,}4$ ms (mô hình, bỏ $\alpha$).

Cái giá nằm ở dòng cuối: khoảng 1,5 trong 8 chuyên gia bị thay. Vì vậy giới hạn này là **một phần của mô hình**, phải có từ lúc huấn luyện và phải tính y hệt lúc phục vụ, kể cả khi phục vụ trên một máy. Bật nó cho một mô hình không được huấn luyện như thế là đổi mô hình. Router thật không ngẫu nhiên, nên các con số trong bảng chỉ cho thấy cơ chế, không phải số đo trên DeepSeek-V3.

:::question node-limit

## Chồng giao tiếp lên tính toán

Báo cáo của DeepSeek-V3 nói tỉ lệ thời gian tính trên thời gian giao tiếp khi huấn luyện là khoảng 1:1. Nếu GPU chờ mỗi all-to-all, một nửa thời gian của nó bỏ phí.

Trong một micro-batch, giao tiếp không chồng lên được: chuyên gia cần dữ liệu từ dispatch, và attention của lớp sau cần kết quả của combine. Nhưng **hai** micro-batch thì độc lập nhau. Chia batch làm đôi, trong lúc $A$ đang gửi thì GPU tính $B$, rồi đổi vai. Gọi $t_c$ là thời gian tính và $t_x$ là thời gian gửi của một micro-batch ở một lớp (như mục 22.1, bài 1). GPU và link là hai tài nguyên, mỗi cái phục vụ một micro-batch mỗi lúc. Khi lịch đã ổn định, ở mỗi lớp GPU bận $2t_c$ và link bận $2t_x$, nên hai micro-batch mất khoảng

$$
2\max(t_c, t_x) \quad\text{mỗi lớp, thay vì}\quad 2(t_c + t_x).
$$

Lịch tính tay với $t_c = 2$, $t_x = 1$, hai lớp:

| | $A$ tính | $A$ gửi | $B$ tính | $B$ gửi |
|---|---|---|---|---|
| Lớp 1 | 0–2 | 2–3 | 2–4 | 4–5 |
| Lớp 2 | 4–6 | 6–7 | 6–8 | 8–9 |

Xong ở 9, thay vì 12. Trong lớp 2, $A$ có dữ liệu từ lúc 3 nhưng phải chờ GPU tới lúc 4. Với 58 lớp (số lớp MoE của DeepSeek-V3), hàm của bài tập cho các thời gian sau, với đơn vị là $t_c$ (tức $t_c = 1$, còn $t_x$ là 0,5, 1 hoặc 2):

| $t_c : t_x$ | Nối tiếp | Chồng nhau | Nhanh hơn |
|---|---|---|---|
| 2 : 1 | 174 | 116,5 | 1,49× |
| 1 : 1 | 232 | 117 | 1,98× |
| 1 : 2 | 348 | 233 | 1,49× |

Lợi nhất khi hai thời gian bằng nhau, và không bao giờ quá 2 lần. **DualPipe**, lịch huấn luyện của DeepSeek-V3, làm việc này giữa forward của một micro-batch và backward của một micro-batch khác; hệ thống phục vụ của họ chia batch prefill làm đôi.

Đừng đọc bảng thành "độ trễ giảm một nửa". $A$ một mình, không ai chen, qua 58 lớp ở tỉ lệ 1:1 mất 116; chạy cùng $B$ thì cả hai xong ở 117. Nửa batch không nhanh hơn, chỉ là trong cùng thời gian xong được hai nửa. Lợi ích là **thông lượng**, và batch phải đủ lớn để chia đôi mà mỗi nửa vẫn hiệu quả.

:::question overlap-time

## GPU chậm nhất quyết định

Combine phải chờ phần tính của **mọi** rank. Nếu rank $r$ nhận $w_r$ cặp (token, chuyên gia), thời gian tính của lớp tỉ lệ với $\max_r w_r$, trong khi khối lượng việc tỉ lệ với trung bình. Gọi

$$
\text{độ không đều} = \frac{\max_r w_r}{\frac{1}{p}\sum_r w_r} \ge 1 .
$$

Độ không đều bằng 2 nghĩa là GPU trung bình ngồi không nửa thời gian của phần chuyên gia. Rank nặng nhất thường cũng nhận nhiều hàng nhất, nên all-to-all cũng chờ link của nó. Mục 8.10, bài 1 cân bằng tải bằng cách sửa **router** lúc huấn luyện. Lúc phục vụ, router đã cố định và văn bản thật có chủ đề, nên phải sửa **cách đặt**. Có hai công cụ:

**Xếp chỗ.** Đo tải của mỗi chuyên gia trên lưu lượng gần đây, rồi xếp tham lam: lấy chuyên gia theo tải giảm dần, đặt vào rank đang nhẹ nhất mà còn chỗ. Mọi rank có cùng số chỗ, vì mỗi chỗ là một bộ trọng số chiếm bộ nhớ như nhau. Với tải 9, 7, 6, 5, 4, 1 trên hai rank, mỗi rank ba chỗ: 9 vào rank 0; 7 vào rank 1; 6 vào rank 1 (13); 5 vào rank 0 (14); 4 vào rank 1 (17, hết chỗ); 1 vào rank 0. Kết quả 15 và 17, trung bình 16.

**Nhân bản.** Xếp chỗ không chia nhỏ được một chuyên gia. Nếu một chuyên gia có tải lớn hơn tải trung bình của một rank, rank giữ nó luôn quá tải. Thêm vài chỗ thừa, đặt vào đó bản chép của chuyên gia nóng, và chia token của nó cho các bản. Mỗi bản thêm được trao cho chuyên gia có **tải trên mỗi bản** lớn nhất lúc đó, rồi mới xếp chỗ. EPLB, công cụ DeepSeek công bố, làm hai bước này; hệ thống phục vụ của họ dùng 32 chuyên gia dư.

Mô phỏng: 256 chuyên gia, $k = 8$, 32 rank, router có độ phổ biến theo luật Zipf với số mũ $z$ ($z = 0$ là đều). Cách đặt dựa trên 262 144 token cũ, rồi đo trên token **mới**. Trung bình của 20 seed, trong ngoặc là khoảng:

| Router, số token mỗi bước của cả hệ | Đặt ngẫu nhiên | Xếp theo tải | Thêm 32 bản và xếp | Chuyên gia nóng nhất / tải trung bình một rank |
|---|---|---|---|---|
| $z = 0$; 4 096 | 1,07 | 1,07 | 1,06 | 0,16 |
| $z = 0$; 256 | 1,27 | 1,26 | 1,25 | 0,27 |
| $z = 0{,}5$; 4 096 | 1,95 (1,67–2,44) | 1,42 | 1,06 | 0,95 |
| $z = 1$; 4 096 | 4,19 (3,41–5,48) | 3,31 | 1,05 | 3,14 |
| $z = 1$; 256 | 4,22 (3,34–5,69) | 3,32 | 1,21 | 3,14 |
| $z = 1$; 4 096, số liệu của lưu lượng khác | 4,13 (3,39–6,57) | 3,94 | 3,99 (2,74–6,14) | 3,15 |

Bốn điều đọc được từ bảng:

- Cột cuối giải thích cột "xếp theo tải". Ở $z = 1$, chuyên gia nóng nhất nặng gấp 25 lần mức đều (bảng Zipf ở mục 8.10, bài 2), mà mỗi rank chỉ có 8 chuyên gia, nên một mình nó đã gấp 3,14 lần phần của một rank: không cách xếp nào xuống dưới đó. Nhân bản thì xuống được 1,05.
- Ở $z = 0{,}5$ xếp tham lam chỉ đạt 1,42, vì mọi rank phải nhận đủ 8 chỗ: rank giữ chuyên gia nóng nhất vẫn phải giữ thêm bảy chuyên gia khác.
- Ở $z = 0$ và 256 token, độ không đều 1,27 hoàn toàn do ngẫu nhiên: mỗi rank trung bình chỉ nhận 64 cặp. Không cách đặt nào sửa được, chỉ có batch lớn hơn.
- Dòng cuối là cái bẫy: khi độ phổ biến đổi, cách đặt tối ưu cho hôm qua không hơn gì đặt ngẫu nhiên. Vì vậy phải đo lại và xếp lại định kỳ. Báo cáo DeepSeek-V3 lấy ví dụ mỗi 10 phút; vLLM 0.35.0, khi bật `--enable-eplb`, mặc định xếp lại mỗi 3 000 bước, theo tải của 1 000 bước gần nhất.

Khi xếp lại, chép trọng số tới chỗ mới trước, rồi mọi rank đổi `owner` ở **cùng một bước**; nếu có rank chép chưa xong thì tất cả giữ bản cũ. Hai rank dùng hai bản `owner` khác nhau sẽ gửi token tới nơi không có chuyên gia.

:::question placement-output

:::question replica-need

## $D(B)$ trên từng GPU

Mục 8.10, bài 2 cho thấy MoE mất lợi thế ở batch nhỏ: đọc cả một chuyên gia từ bộ nhớ chỉ để phục vụ một token. Expert parallelism đổi phép tính này. Chuyên gia ở một rank nhận token từ **mọi** rank, nên với $B$ token mỗi rank và router đều, xác suất nó được chạm là

$$
1 - \left(1 - \frac{k}{E}\right)^{pB},
$$

và một rank đọc trung bình $\frac{E}{p}$ lần xác suất đó. Với DeepSeek-V3, $B = 32$, mỗi chuyên gia $3 \cdot 7\,168 \cdot 2\,048 \cdot 2 = 88{,}1$ MB ở BF16:

| $p$ | Chuyên gia mỗi rank | Được đọc mỗi bước | GB mỗi lớp mỗi rank | Token cho mỗi chuyên gia được đọc |
|---|---|---|---|---|
| 1 | 256 | 163,3 | 14,39 | 1,6 |
| 8 | 32 | 32,0 | 2,82 | 8 |
| 32 | 8 | 8,0 | 0,70 | 32 |
| 128 | 2 | 2,0 | 0,18 | 128 |

Khối lượng tính của mỗi rank không đổi, luôn $kB = 256$ cặp; chỉ số byte phải đọc giảm, và số token chia nhau một lần đọc tăng từ 1,6 lên 128. Trên H100 (băng thông bộ nhớ $W = 3{,}35$ TB/s), riêng việc đọc chuyên gia qua 58 lớp tốn ít nhất 12,2 ms mỗi bước với $p = 32$, và 3,0 ms với $p = 128$ (cận dưới, đạt 100 % băng thông). Hai dòng đầu của bảng chỉ để làm mốc: với $p = 8$, chuyên gia của mỗi GPU đã nặng 163 GB ở BF16, không vừa một H100.

Nhưng thời gian không biến mất, nó chuyển sang mạng. Với $p = 128$ gần như mọi bản đều ra khỏi rank, nhiều nhất 8 bản mỗi token: $32 \cdot 8 \cdot 3 \cdot 7\,168 = 5{,}5$ MB mỗi lớp (FP8 đi, BF16 về). Nếu tất cả qua InfiniBand 50 GB/s thì là 110 µs mỗi lớp, 6,4 ms mỗi bước: lớn hơn cả thời gian đọc. Đó là lúc chồng giao tiếp, giới hạn số máy và $\alpha$ nhỏ trở nên cần thiết.

Hệ thống phục vụ mà DeepSeek mô tả đi theo đúng logic này. Prefill có nhiều token mỗi rank nên chia chuyên gia cho 32 GPU là đủ. Decode mỗi chuỗi chỉ góp một token, nên chia cho 144 GPU: 256 chuyên gia cộng 32 bản dư là 288 chỗ, mỗi GPU chỉ giữ 2 chỗ và shared expert (báo cáo kỹ thuật trước đó ghi 320 GPU), để mỗi lần đọc phục vụ đủ nhiều token.

:::question ep-claims

## Bài tập

Phần cần viết trong `expert_parallel.py`, với mạng giả lập và các phép gộp chung của bài 1:

- `node_limited_topk`: chọn chuyên gia với giới hạn số máy.
- `destination_rows`, `dispatch`, `run_local_experts`, `combine`, `expert_parallel_moe`: một lớp MoE chia cho nhiều rank.
- `replicate_experts`, `pack_slots`: nhân bản và xếp chỗ.
- `overlapped_makespan`: hai tài nguyên, nhiều micro-batch.

Test kiểm tra lớp chia khớp cách tính từng token với mọi kiểu đặt và số token không đều, kể cả bằng 0; mỗi token chỉ đi một bản tới mỗi rank đích và đúng số byte; kết quả khi mạng làm mất mọi tin; mỗi chuyên gia chạy một lần trên mọi hàng của nó; giới hạn máy khớp phép tìm từng token; các trường hợp bằng điểm; xếp chỗ khi hết chỗ trống; lịch chồng nhau tính tay; và các trường hợp `ValueError`.

:::exercise expert-parallel-moe

## Tóm tắt

- Mỗi lớp MoE có hai all-to-all. Token đi một bản tới mỗi rank đích, nên byte mỗi token bị chặn bởi $k$, và backward đổi vai hai phép.
- Giới hạn số máy, cùng với cách gửi hai chặng, bớt byte qua mạng chậm và chặn trường hợp xấu nhất, nhưng là một phần của mô hình.
- Chồng hai micro-batch đưa thời gian mỗi lớp của cả hai từ $2(t_c + t_x)$ về khoảng $2\max(t_c, t_x)$: tăng thông lượng, không giảm độ trễ.
- Rank nặng nhất quyết định. Chuyên gia nóng hơn phần của một rank thì chỉ nhân bản mới sửa được, và số liệu tải phải còn mới.
- Nhiều rank hơn thì mỗi lần đọc chuyên gia phục vụ nhiều token hơn, và chi phí chuyển sang mạng: router và $D(B)$ ở mục 8.10, đường truyền ở mục 22.1, bài 1.
