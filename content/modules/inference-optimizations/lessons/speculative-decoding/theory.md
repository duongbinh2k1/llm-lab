# Speculative decoding: đoán trước rồi kiểm tra

Một bước decode đọc toàn bộ trọng số để cho ra **một** token mỗi chuỗi, và khi batch nhỏ, gần như cả thời gian của nó là lần đọc đó (mục 8.3–8.6, bài 5). Vậy nếu trong cùng một lần đọc ta kiểm tra được vài token đoán trước, mỗi token đoán đúng bớt được gần một bước. **Speculative decoding** làm đúng việc này: một nguồn rẻ đoán trước vài token, mỗi token đoán là một **bản nháp** (draft); mô hình lớn, gọi là **mô hình đích** (target), kiểm tra cả loạt trong một lượt forward và giữ phần đầu đúng.

Mục 2.3, bài 4 đã chứng minh quy tắc giữ hay bỏ một bản nháp không đổi phân phối của đầu ra. Bài này dựng phần còn lại: vòng lặp, KV cache của hai mô hình, và khi nào đoán trước làm hệ thống **chậm đi**.

Ký hiệu: $p$ và $q$ là phân phối của mô hình đích và mô hình nháp như ở mục 2.3. Tỉ lệ chấp nhận $\beta$ và độ dài nháp $k$ ở đó là tỉ lệ nhận $a$ và $K$ ở đây.

## Kiểm tra rẻ hơn sinh

Mục 17.1, bài 1 viết thời gian một bước là

$$t_\text{step} = t_0 + \max\!\left(\frac{2 N x}{\eta_F F},\ \frac{S}{\eta_W W}\right) + \frac{\kappa\, n_\text{read}}{\eta_W W}$$

với $x$ là số token đi qua trọng số và $n_\text{read}$ là số token đọc từ cache. $N$ là số tham số, $S$ là số byte trọng số đọc trong một bước, $\kappa$ là số byte cache của một token. $F$ và $W$ là tốc độ tính và băng thông bộ nhớ trên giấy, $\eta_F$ và $\eta_W$ là phần đạt được, $t_0$ là phần cố định của mỗi bước.

Sinh một token cho $B$ chuỗi có $x = B$. Kiểm tra $K$ bản nháp cho mỗi chuỗi có $x = B(K+1)$: token mới nhất, mà mô hình đích chưa đọc, cộng $K$ bản nháp. Trọng số và cache vẫn chỉ đọc **một lần** cho cả $K+1$ token.

Theo mô hình, kiểm tra tốn bằng sinh chừng nào $B(K+1)$ còn dưới **điểm gãy**, tức số token mà ở đó phần tính lâu bằng lần đọc trọng số. Với BF16, điểm gãy là $x = R\,\eta_F/\eta_W$, trong đó $R = F/W$: khoảng 258 token với các hằng số giả định cho H100 của mục 17.1.

Đo trên RTX 5060 Ti: hình dạng Llama 3.2 3B như mục 17.1 (6,4 GB, trọng số ngẫu nhiên, eager), 512 token đã cache mỗi chuỗi. Cột $K = 0$ là thời gian bước decode, các cột sau là bước kiểm tra chia cho nó; hai lần chạy chênh nhau không quá 0,1:

| $B$ | $K = 0$ | $K = 1$ | $K = 4$ | $K = 16$ |
|---|---|---|---|---|
| 1 | 22,4 ms | 1,12 | 1,14 | 1,29 |
| 8 | 22,7 ms | 1,14 | 1,20 | 1,56 |
| 16 | 24,4 ms | 1,23 | 1,27 | 2,33 |
| 32 | 29,9 ms | 1,12 | 1,46 | 3,29 |
| 64 | 35,8 ms | 1,29 | 2,01 | 5,17 |

Kiểm tra 17 token chỉ lâu hơn 29 % với một chuỗi, nhưng gấp năm lần với 64 chuỗi: điểm gãy của card này nằm quanh $x = 100$, và từ $x = 272$ trở lên phép đo khớp công thức (hằng số khớp trên các bước decode) trong khoảng 15 %.

Nhưng kiểm tra không miễn phí. Đi từ $K = 0$ lên $K = 1$ đã tốn thêm 12–29 %, rồi ở batch nhỏ thời gian gần như không tăng nữa. Mục 17.1, bài 1 đo lại bậc này: 12 % ở $B = 8$, 17 % ở $B = 32$. Phần thêm nằm ngoài các phép nhân với trọng số, nguyên nhân chưa rõ. Trong bảng, mọi bước kiểm tra có $x \le 160$ lâu hơn dự đoán 15–42 %.

Mức tăng tốc tùy vào **tỉ số** giữa bước kiểm tra và bước decode. Tỉ số đo được cao hơn công thức tới 29 % khi $x \le 160$, nhưng thấp hơn 3–27 % khi $x \ge 192$, một phần vì bước decode ở $B$ = 32 và 64 lâu hơn công thức 14–16 %.

:::question verify-cost

## Một bước speculative

Trạng thái giữa hai bước: văn bản đã có $n$ token, và mô hình đích đã đọc $n - 1$ token đầu. Một bước gồm:

1. Nguồn nháp viết $K$ token $x_1, \dots, x_K$ (khác $x$ ở trên), kèm phân phối $q_1, \dots, q_K$ mà mỗi token được lấy ra.
2. Mô hình đích đọc token mới nhất và $K$ bản nháp trong một lượt. Logit tại một token chấm token **đứng sau** nó, nên $K + 1$ dòng logit cho $p_1, \dots, p_{K+1}$: $p_1$ chấm $x_1$, và $p_{K+1}$ là phân phối của token sau $x_K$.
3. Đi từ trái sang phải, giữ $x_i$ với xác suất $\min(1, p_i(x_i)/q_i(x_i))$. Dừng ở lần loại đầu tiên và thay token đó bằng một mẫu của phần dư $\max(0, p_i - q_i)$ đã chuẩn hóa. Nếu cả $K$ được giữ, lấy thêm một **token thưởng** từ $p_{K+1}$.

Các bản nháp sau chỗ bị loại phải bỏ, vì $p_{i+1}$ được tính với $x_i$ nằm trong ngữ cảnh. Mỗi bước cho ra $j + 1$ token, với $j$ là số bản nháp được giữ: tệ nhất vẫn được một token. Gộp cả ba trường hợp nháp, thay thế và thưởng, token viết ra ở mỗi vị trí có phân phối $p$ khi biết các token trước nó, nên **cả văn bản** đúng phân phối của đích.

Với greedy, $p_i$ là one-hot tại argmax. Khi đó bản nháp được giữ chừng nào nó trùng argmax của đích, và token thay thế chính là argmax.

Ba điều kiện để đầu ra vẫn đúng phân phối của đích:

- **$p$ là phân phối thật sự được lấy mẫu**, tức là sau temperature, top-p và penalty (mục 8.8, bài 1). Penalty tùy văn bản đứng trước, nên $p_{i+1}$ phải được phạt như thể $x_1, \dots, x_i$ đã được viết.
- **$q$ là phân phối thật sự đã sinh ra bản nháp.** Nháp bằng argmax thì $q$ là one-hot, không phải softmax của mô hình nháp, và tỉ lệ nhận bằng $p(\arg\max q)$.
- **"Không mất mát" là nói về phân phối, chính xác tới sai số làm tròn.** Lượt kiểm tra có kích thước ma trận khác lượt decode, nên logit có thể khác ở các bit cuối, và argmax có thể đổi khi hai token gần hòa nhau. Cùng seed cũng không cho cùng mẫu.

## Quay lui KV cache

Mô hình đích đã ghi key và value của cả $K$ bản nháp vào cache. Bản nháp bị loại để lại các mục sai mà lượt sau sẽ chú ý tới. Vì cache là mảng cấp phát trước kèm một độ dài, xóa chỉ là **giảm độ dài** (`truncate`; phiên bản theo khối nằm ở mục 18.1, bài 1). Bất biến: *sau mỗi bước, cache của đích giữ mọi token trừ token mới nhất*.

Ví dụ $K = 3$, văn bản có 10 token, cả hai cache giữ 9:

| | Mô hình nháp đọc | Cache nháp | Cache đích | Được giữ | Văn bản | Sau khi quay lui |
|---|---|---|---|---|---|---|
| Bước 1 | $t_{10}, x_1, x_2$ | 12 | 13 | cả 3, thêm token thưởng | 14 | đích 13, nháp **12** |
| Bước 2 | $x_3$, token thưởng, 2 bản nháp mới | 16 | 17 | 0, thêm token thay thế | 15 | đích 14, nháp 14 |

Chỗ dễ sai là bước 1: mô hình nháp **sinh ra** $x_3$ nhưng chưa bao giờ **đọc** nó, nên bước sau nó phải đọc hai token. Luôn đưa cho nó đúng một token sẽ để lại một lỗ trong cache. Đầu ra vẫn đúng phân phối, vì đích kiểm tra mọi thứ; chỉ có tỉ lệ nhận giảm. Vì vậy phải kiểm tra riêng những gì nó đã đọc.

:::question step-order

Mỗi bước còn cần **chỗ tạm** cho $K + 1$ token mỗi chuỗi, dù chỉ giữ lại $j + 1$. Bộ cấp phát khối (mục 18.1, bài 1) và bộ lập lịch (mục 19.1, bài 3) đều phải tính $K+1$, không phải 1.

:::question cache-rollback

## Bao nhiêu token mỗi bước

Gọi $Y$ là số token trung bình một bước cho ra. Token cuối luôn có; bản nháp thứ $i$ chỉ được tính khi cả $i$ bản nháp đầu được giữ:

$$Y = 1 + \sum_{i=1}^{K} P(\text{giữ cả } i \text{ bản nháp đầu}) = 1 + a + \dots + a^K = \frac{1 - a^{K+1}}{1 - a}$$

Dấu bằng thứ hai cần giả thiết mỗi bản nháp được giữ độc lập với cùng xác suất $a$. Với $a = 0{,}7$ và $K = 4$: $Y = 1 + 0{,}7 + 0{,}49 + 0{,}343 + 0{,}240 = 2{,}77$. $K$ lớn mấy thì $Y$ cũng dưới $1/(1-a) = 3{,}33$.

Giả thiết đó thường sai theo một hướng: có chỗ dễ đoán (đuôi của một từ, đoạn chép lại) và chỗ khó, tức là $a$ thay đổi theo ngữ cảnh. Hàm $1 + a + \dots + a^K$ lồi theo $a$, nên theo bất đẳng thức Jensen, trung bình của $Y$ **lớn hơn hoặc bằng** $Y$ tính từ $a$ trung bình. Ví dụ: nửa số ngữ cảnh có $a = 0{,}95$, nửa kia 0,45. Với $K = 8$, $Y$ thật là 4,61, còn công thức với $a = 0{,}7$ cho 3,20.

Đo trên một cặp GPT rất nhỏ, huấn luyện trên corpus byte của mục 8.7, bài 2 (đích 759 000 tham số, 1,82 bit mỗi byte; nháp 62 000, 2,23 bit), sinh 64 đoạn 128 byte. Trung bình 3 seed, trong ngoặc là thấp nhất và cao nhất; $a_1$ là tỉ lệ nhận của bản nháp **đầu tiên**:

| Lấy mẫu | $a_1$ khi $K = 8$ | $Y$, $K = 4$ | $Y$, $K = 8$ | Công thức với $a_1$, $K = 8$ |
|---|---|---|---|---|
| Greedy | 0,72 | 2,99 (2,81–3,13) | 3,61 (3,30–3,91) | 3,44 |
| $T = 1$ | 0,70 | 2,89 (2,82–2,95) | 3,44 (3,39–3,49) | 3,16 |
| $T = 1$, nháp bằng argmax | 0,52 | 2,12 (2,10–2,14) | 2,21 (2,18–2,23) | 2,08 |

Công thức thấp hơn số đo, đúng chiều Jensen dự đoán: 8 % ở $T = 1$. Tỉ lệ nhận có điều kiện tăng từ 0,70 ở vị trí đầu lên 0,78 ở vị trí 7–8, vì tới đó thường là đoạn dễ. Với greedy thì chưa chắc: một trong ba seed cho $Y$ = 3,61, thấp hơn 3,72 của công thức.

:::question expected-tokens

## Mô hình chi phí và $K$ tốt nhất

Gọi $t_1$ là thời gian một bước decode của đích, $t_d$ một bước của mô hình nháp, $t_v(K)$ bước kiểm tra $K$ bản nháp. Một bước speculative mất $K t_d + t_v(K)$ và cho $Y$ token, còn decode thường mất $Y t_1$ cho cùng số token đó:

$$\text{tăng tốc} = \frac{Y\, t_1}{K t_d + t_v(K)}$$

Coi $t_v(K) \approx t_1$ khi còn dưới điểm gãy. Đặt $c = t_d/t_1$, công thức thành $Y/(1 + cK)$, đúng dạng của Leviathan và cộng sự (2023). Khi $a > c$, riêng $K = 1$ đã làm nhanh lên: $(1+a)/(1+c) > 1$. Trên card đã đo, $t_v(1)$ dài hơn $t_1$ 12–29 %, nên $a$ phải vượt $c$ thêm 0,12–0,29.

Tăng $K$ thêm một thì tử số thêm $a^{K+1}$, mẫu số thêm $c$: còn lợi khi $a^{K+1}/c$ lớn hơn $Y/(1+cK)$. Vế trái giảm dần, nên với chi phí cố định chỉ có một đỉnh. Lấy $a = 0{,}7$, $c = 0{,}2$: $K = 2$ cho $2{,}19/1{,}4 = 1{,}564$; $K = 3$ cho $2{,}533/1{,}6 = 1{,}583$; $K = 4$ cho $2{,}773/1{,}8 = 1{,}541$.

Hai chỗ dễ quên:

- **$t_d$ không tỉ lệ với kích thước mô hình nháp**, vì $t_0$ không nhỏ đi theo trọng số. Với hằng số giả định cho H100 ($t_0$ = 2 ms, $\eta_F$ = 0,7, $\eta_W$ = 0,8; không đo trên H100), $B = 1$ và 1 000 token đã cache, mô hình 8B mất 8,0 ms mỗi bước, còn mô hình nháp nhỏ hơn 8 lần mất 2,8 ms: $c = 0{,}34$, không phải 0,125. Giả định này quyết định: nếu $t_0$ của mô hình nháp chỉ là 0,5 ms thì $c = 0{,}16$, và ô đầu tiên của bảng dưới đổi từ 0,82 thành 1,19.
- **$t_v$ có thể nhảy bậc.** Nếu graph chỉ được ghi sẵn cho vài kích thước (bài 2), $K = 1$ có thể tốn bằng $K = 4$. Khi đó phải so mọi $K$.

:::question best-k

## Khi tải cao: batch và ngữ cảnh cùng quyết định

Trên một server có $B$ chuỗi cùng chạy, phần tính của bước kiểm tra lớn gấp $K + 1$ lần. Mức tăng tốc theo mô hình trên: Llama 3 8B trên H100 với các hằng số giả định, $n$ = 1 000 token đã cache mỗi chuỗi, mô hình nháp nhỏ hơn 8 lần (cùng $t_0$, cache bằng 1/4). "Nháp miễn phí" là $t_d = 0$, như prompt lookup. Ba cột cuối dùng $K$ tốt nhất từ 0 tới 16, ghi trong ngoặc.

| $a$ | Nháp | $K$=4, $B$=1 | $K$=4, $B$=64 | $K$=4, $B$=256 | Tốt nhất, $B$=1 | Tốt nhất, $B$=64 | Tốt nhất, $B$=256 |
|---|---|---|---|---|---|---|---|
| 0,5 | mô hình | 0,82 | 0,81 | 0,59 | 1,12 (1) | 1,14 (1) | 1 (0) |
| 0,7 | mô hình | 1,17 | 1,16 | 0,84 | 1,30 (2) | 1,34 (2) | 1,08 (1) |
| 0,9 | mô hình | 1,72 | 1,71 | 1,24 | 1,72 (4) | 1,76 (3) | 1,26 (3) |
| 0,5 | miễn phí | 1,94 | 1,72 | 0,90 | 2,00 (16) | 1,88 (3) | 1,17 (1) |
| 0,7 | miễn phí | 2,77 | 2,46 | 1,29 | 3,33 (16) | 2,53 (3) | 1,39 (2) |

Tính tay một ô, $a = 0{,}7$, mô hình nháp, $B = 1$: $2{,}773 \cdot 8{,}02 / (4 \cdot 2{,}76 + 8{,}02) = 1{,}17$.

Ở ngữ cảnh này, $K$ tốt nhất ở $B = 256$ nhỏ hơn ở $B = 1$. Khi máy rảnh, thứ giữ $K$ thấp là giá của mô hình nháp.

### Ngữ cảnh dài đổi kết luận

"Tải cao thì thua" không phải luật chung. Giả sử $B$ rất lớn (nên bỏ qua $t_0$), nháp miễn phí và $K$ cố định. Mỗi chuỗi trong một bước decode tốn $f = 2N/(\eta_F F)$ để tính và $g\,n$ để đọc cache, với $g = \kappa/(\eta_W W)$. Bước kiểm tra tốn $(K+1)f + g\,n$: phần tính nhân lên, phần đọc cache thì không. Speculation có lợi khi $Y(f + g n) > (K+1) f + g n$, tức là

$$n > \frac{K + 1 - Y}{Y - 1} \cdot \frac{f}{g} = \frac{K+1-Y}{Y-1} \cdot \frac{\eta_W}{\eta_F}\, n^*, \qquad n^* = \frac{2N}{R\,\kappa}$$

Theo dạng làm tròn, $n^*$ là khoảng 415 token cho Llama 3 8B trên H100 (mục 14, bài 3; đếm chính xác là 388). Với các hằng số giả định và $B$ rất lớn, $K = 4$ có lợi khi $n$ vượt (token):

| Nguồn nháp | $a = 0{,}5$ | $a = 0{,}7$ | $a = 0{,}9$ |
|---|---|---|---|
| Miễn phí | 1 550 | 600 | 140 |
| Mô hình nháp ở trên | không bao giờ | 1 670 | 320 |

Lý do: mỗi bước bớt được là bớt một lần đọc cả cache. (Bỏ qua FLOP của attention, thêm khoảng 13 % ở $n$ = 4 000.)

Mô hình nháp cũng phải tính và đọc cache của nó, nên cần ngữ cảnh dài hơn. Vì vậy ở bảng trên nữa, $a = 0{,}7$, $K = 4$ với mô hình nháp thua ở $B = 256$ (0,84): 1 000 token chưa tới 1 670. Dưới ngưỡng thì thử giảm $K$ trước khi tắt hẳn: nháp miễn phí với $a = 0{,}5$, $K = 1$ chỉ cần 470 token.

Đổi hằng số: lấy $K = 4$ miễn phí, $a = 0{,}5$, cho $\eta_F$ chạy từ 0,5 tới 0,9 và $\eta_W$ từ 0,6 tới 0,9. Speculation bắt đầu thua từ batch:

- $n$ = 200: giữa 80 và 223;
- $n$ = 1 000: giữa 101 và 319, trừ $\eta_F$ = 0,9, $\eta_W$ = 0,6 thì không thua;
- $n$ = 4 000: không thua ở đâu cả.

Trường hợp xấu: $t_v$ lâu hơn 42 %, mức chênh lớn nhất đã đo, ở **mọi** $x$. Khi đó ($\eta_F$ = 0,7, $\eta_W$ = 0,8) $a = 0{,}5$, $n$ = 4 000 cũng thua, từ $B$ = 201; $a = 0{,}7$, $n$ = 1 000 từ $B$ = 197. Đây là cận xấu, không phải dự đoán: trên RTX 5060 Ti phần chậm thêm không có ở $x$ lớn.

Vậy hãy nhớ **điều kiện**, đừng nhớ câu "tải cao thì tắt speculation": *batch lớn làm hại speculation khi ngữ cảnh ngắn hơn một ngưỡng, và ngưỡng tăng khi $a$ thấp, $K$ lớn, nháp tốn thời gian hay bước kiểm tra đắt hơn mô hình*.

:::question load-effect

## Lấy bản nháp từ đâu

Mỗi nguồn đòi thêm thứ khác nhau:

| Nguồn | Bộ nhớ thêm | Huấn luyện thêm | Cách có $K$ bản nháp |
|---|---|---|---|
| Mô hình nháp riêng, cùng tokenizer | trọng số và một KV cache | không, nếu đã có sẵn | $K$ lượt forward tuần tự |
| Prompt lookup (mục 7.2, bài 1) | không | không | chép phần đứng sau chỗ gần nhất mà vài token cuối đã xuất hiện |
| Medusa (Cai và cộng sự, 2024) | vài head trên trạng thái ẩn cuối của đích | các head | cùng một lúc: head thứ $i$ đoán token cách $i$ vị trí |
| EAGLE (Li và cộng sự, 2024) | một mạng nhỏ; LM head dùng lại của đích | mạng nhỏ đó | tuần tự, từ **đặc trưng** ngay trước LM head và token vừa chọn |

**MTP** (multi-token prediction), các đầu ra nhiều token huấn luyện sẵn cùng mô hình, cùng ý tưởng với EAGLE. Văn bản có đúng phân phối của đích hay không là do quy tắc nhận, không do nguồn nháp. Bài báo Medusa đề xuất thêm **typical acceptance**, giữ bản nháp khi $p$ của nó vượt một ngưỡng; quy tắc đó **cố ý không** giữ đúng phân phối.

**Mô hình nháp, số đo.** Chen và cộng sự (2023) ghép Chinchilla 70B với một mô hình 4B: từ 14,1 ms mỗi token xuống 7,52 ms trên XSum (1,9 lần; ô này đáng ngờ, mục 28–30, bài 1) và 5,73 ms trên HumanEval (2,5 lần). Hai kết quả khác nhau vì $a$ tùy loại văn bản.

**Prompt lookup, số đo.** Cách này chỉ có ích khi văn bản lặp lại. Phát lại văn bản có sẵn, coi như đích viết đúng nó: "sửa bài" là 53 lần sửa bài học trong lịch sử git của khóa này, bản cũ là prompt; "viết mới" là 113 bài học, 200 token đầu là prompt. Token là từ, dấu câu hoặc khoảng trắng; $n$-gram dài nhất là 3. Trung vị của $Y$:

| $K$ | 4 | 8 | 16 |
|---|---|---|---|
| Sửa bài | 3,30 | 5,26 | 9,03 |
| Viết mới | 1,64 | 1,66 | 1,67 |

Đừng mang hàng "viết mới" sang tokenizer của LLM: khoảng trắng sau mỗi từ rất dễ đoán nên $Y$ cao hơn thật. Hàng "sửa bài" cho thấy giả thiết độc lập sai tới đâu: từ $Y$ = 3,30 tại $K = 4$ suy ra $a = 0{,}79$, công thức đoán 4,7 tại $K = 16$, thực tế gần gấp đôi, vì đoạn chép lại dài và liền nhau. Ở $B = 64$, $n$ = 1 000, $K = 16$, mô hình chi phí cho 3,3 lần khi sửa bài và 0,61 lần khi viết mới (0,81 nếu chỉ tính khoảng 11 bản nháp thật sự tìm được mỗi bước).

:::question draft-kinds

## Cây bản nháp

Nguồn nháp có thể đưa ra vài lựa chọn ở mỗi vị trí, mỗi lựa chọn có nhánh tiếp theo. Mô hình đích kiểm tra cả **cây** trong một lượt: position của mỗi nút là độ sâu của nó, và mask chỉ cho nút nhìn thấy văn bản cùng **tổ tiên** của mình. Cây hai tầng, mỗi nút hai con, có 6 nút: $x = 7$ token mỗi chuỗi thay vì 3. Sau đó cache phải bỏ các nút ngoài đường được chọn, và cắt đuôi là không đủ, vì các nút giữ lại không nằm liền nhau.

Khi lấy mẫu, phải thử lần lượt các nút anh em. Lấy $p = (0{,}5; 0{,}3; 0{,}2)$ và $q = (0{,}2; 0{,}3; 0{,}5)$ của mục 2.3. Nút thứ nhất được giữ với xác suất 0,7. Nếu bị loại, phần dư là $(1; 0; 0)$, và nút thứ hai, cũng lấy từ $q$, phải được kiểm tra **với phần dư này**: chỉ token đầu được nhận, xác suất 0,2. Tổng cộng $0{,}7 + 0{,}3 \cdot 0{,}2 = 0{,}76$. Dùng lại $p$ cho nút thứ hai thì đầu ra thành $(0{,}35; 0{,}39; 0{,}26)$, sai phân phối.

SpecInfer (Miao và cộng sự, 2024) chứng minh cách dùng phần dư đúng với số nút anh em bất kỳ, miễn là chúng được **lấy mẫu** từ $q$, không phải chọn top-k. Cây tốn thêm phép tính nên hợp với batch nhỏ.

## Trong vLLM và transformers

Theo mã nguồn vLLM 0.35.0 và transformers 5.27.1:

- vLLM mặc định `draft_sample_method="greedy"`: nháp bằng argmax, nên không phải lưu phân phối của mô hình nháp. Ở cặp mô hình đo trên, việc đó hạ $Y$ từ 2,89 xuống 2,12 ($T = 1$, $K = 4$), nên khi temperature cao hãy đo cả `"probabilistic"`.
- `num_speculative_tokens_per_batch_size` nhận danh sách (batch nhỏ nhất, batch lớn nhất, $K$), và $K$ được phép bằng 0.
- transformers đặt mặc định 20 bản nháp cho mô hình nháp, nhưng dừng sớm khi xác suất của token vừa nháp dưới 0,4.

Hãy đo cùng lúc: $Y$, thời gian một bước, và thông lượng (token ra/s) ở đúng mức tải thật.

## Bài tập

Bạn viết vòng lặp bằng NumPy: quy tắc nhận, prompt lookup, mô hình nháp có cache riêng, `generate_speculative` và hàm chọn $K$.

Test kiểm tra: greedy cho đúng văn bản của decode thường với mọi $K$ và mọi nguồn nháp; văn bản lấy mẫu theo đúng xác suất liệt kê được (kiểm định chi bình phương); mỗi lượt forward của cả hai mô hình chỉ đọc phần chưa có trong cache, kể cả sau bước giữ hết bản nháp; không sinh quá `max_new_tokens` hay sau EOS; và $K$ tốt nhất đúng cả khi thời gian kiểm tra nhảy bậc.

:::exercise speculative-loop

## Tóm tắt

- Kiểm tra $K$ bản nháp là một bước với $x = B(K+1)$ token: trọng số và cache vẫn chỉ đọc một lần, nên rẻ khi $x$ còn dưới điểm gãy, nhưng không miễn phí: trên RTX 5060 Ti, bản nháp đầu tiên đã thêm 12–29 %.
- Đầu ra giữ đúng phân phối của đích nếu $p$ và $q$ là các phân phối thật sự đã dùng, và cache của **cả hai** mô hình được quay lui đúng.
- Tăng tốc là $Y t_1/(K t_d + t_v(K))$. $t_0$ làm mô hình nháp đắt hơn tỉ lệ kích thước của nó, và khi ngữ cảnh ngắn, $K$ tốt nhất giảm khi batch lớn lên.
- Với batch rất lớn, nháp miễn phí và $K$ cố định, speculation có lợi khi $n > \frac{K+1-Y}{Y-1}\cdot\frac{\eta_W}{\eta_F}n^*$, vì bớt được số lần đọc cache. Dưới ngưỡng thì giảm $K$ hoặc tắt; mô hình nháp cần ngữ cảnh dài hơn nữa.
