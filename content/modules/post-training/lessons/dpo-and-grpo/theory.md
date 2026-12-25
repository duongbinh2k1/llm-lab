# DPO và GRPO

PPO của bài 2 cần tới bốn mô hình và một vòng sinh văn bản bên trong vòng huấn luyện. Bài này trình bày hai cách bỏ bớt, đi theo hai hướng ngược nhau. **DPO** (Direct Preference Optimization) nhận ra bài toán có hạng KL có nghiệm viết được bằng công thức, và nghiệm đó cho phép học thẳng từ các cặp sở thích: không mô hình phần thưởng, không sinh văn bản. **GRPO** (Group Relative Policy Optimization) giữ việc sinh văn bản nhưng bỏ mô hình giá trị, và thường dùng phần thưởng **kiểm tra được** thay cho phần thưởng học được.

Bài bắt đầu từ công cụ toán cần để suy ra DPO, nhân tử Lagrange, rồi dùng nghiệm đóng làm thước đo chung cho mọi phương pháp.

## Tối ưu có ràng buộc và nhân tử Lagrange

Tìm $a, b$ làm nhỏ nhất $f = a^2 + 2b^2$ với điều kiện $a + b = 3$. Mục 9.1, bài 3 đã giải một bài như vậy bằng phép thế. Phép thế không còn gọn khi có hàng nghìn biến, nên cần cách khác.

Tại điểm tốt nhất, đi một bước nhỏ **dọc theo** ràng buộc không được làm $f$ giảm. Các bước cho phép ở đây là $(1, -1)$ và ngược lại, nên $\nabla f$ phải vuông góc với $(1, -1)$, tức song song với $\nabla(a + b) = (1, 1)$: có một số $\mu$ sao cho $\nabla f = \mu\, \nabla(a + b)$. Đó là **nhân tử Lagrange**. Viết gọn, điểm cần tìm là điểm dừng của

$$f(a, b) - \mu\,(a + b - 3).$$

Đạo hàm bằng 0 cho $2a = \mu$, $4b = \mu$, và $a + b = 3$: $a = 2$, $b = 1$, $\mu = 4$, $f = 6$.

$\mu$ có nghĩa cụ thể: nó là **giá của ràng buộc**. Thay 3 bằng $c$ thì cực tiểu là $\tfrac23 c^2$, có đạo hàm $\tfrac43 c$, tại $c = 3$ đúng bằng 4. Nới ràng buộc thêm 0,01 thì $f$ đổi khoảng 0,04. Hệ số $\beta$ của hạng KL là một con số như vậy: cực đại $E[r]$ với ràng buộc KL không vượt một ngưỡng có cùng lời giải với cực đại $E[r] - \beta\,\text{KL}$ với một $\beta$ tương ứng, và $\beta$ là phần thưởng kiếm thêm được cho mỗi nat KL nới ra.

:::question lagrange-price

## Nghiệm đóng của RL có hạng KL

Cố định một prompt và coi xác suất $\pi(y)$ của từng phản hồi là một biến. Cần cực đại

$$J(\pi) = \sum_y \pi(y)\, r(y) - \beta \sum_y \pi(y) \log\frac{\pi(y)}{\pi_\text{ref}(y)} \quad \text{với} \quad \sum_y \pi(y) = 1.$$

Trừ $\mu(\sum_y \pi(y) - 1)$ rồi đạo hàm theo từng $\pi(y)$ (đạo hàm của $\pi\log\pi$ là $\log\pi + 1$): $r(y) - \beta\big(\log\frac{\pi(y)}{\pi_\text{ref}(y)} + 1\big) - \mu = 0$. Chuyển vế, $\log\frac{\pi(y)}{\pi_\text{ref}(y)} = \frac{r(y)}{\beta} - 1 - \frac{\mu}{\beta}$. Hai số hạng cuối không phụ thuộc $y$, nên $\pi(y)$ tỉ lệ với $\pi_\text{ref}(y)\, e^{r(y)/\beta}$, và ràng buộc tổng bằng 1 quyết định hằng số:

$$\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_\text{ref}(y \mid x)\, e^{r(x, y)/\beta}, \qquad Z(x) = \sum_y \pi_\text{ref}(y \mid x)\, e^{r(x, y)/\beta}.$$

Mọi xác suất tự động không âm. Để chắc đây là cực đại chứ không chỉ là điểm dừng, thế $r = \beta\log(\pi^*/\pi_\text{ref}) + \beta\log Z$ vào $J$:

$$J(\pi) = \sum_y \pi(y)\Big[\beta\log\frac{\pi^*(y)}{\pi_\text{ref}(y)} + \beta\log Z - \beta\log\frac{\pi(y)}{\pi_\text{ref}(y)}\Big] = \beta\log Z - \beta\,\text{KL}(\pi \,\|\, \pi^*).$$

KL không âm và chỉ bằng 0 khi $\pi = \pi^*$. Vậy $\pi^*$ là nghiệm tốt nhất duy nhất, $J^* = \beta \log Z$, và cực đại phần thưởng có hạng KL **chính là** kéo $\pi$ về $\pi^*$ theo KL ngược.

**Tính tay.** $\pi_\text{ref} = (0{,}5; 0{,}3; 0{,}2)$, $r = (0; 1; 2)$, $\beta = 1$. Trọng số: $0{,}5$; $0{,}3e = 0{,}815$; $0{,}2e^2 = 1{,}478$; tổng $Z = 2{,}793$.

| $\beta$ | $\pi^*$ | $E[r]$ | KL | $J^* = \beta\log Z$ |
|---|---|---|---|---|
| 4 | (0,412; 0,317; 0,271) | 0,860 | 0,020 | 0,779 |
| 1 | (0,179; 0,292; 0,529) | 1,350 | 0,323 | 1,027 |
| 0,25 | (0,001; 0,027; 0,972) | 1,972 | 1,468 | 1,605 |

$\beta$ lớn thì $\pi^*$ dính vào $\pi_\text{ref}$; $\beta$ nhỏ thì dồn vào phản hồi có $r$ cao nhất. Hai điều nữa đọc được từ công thức: phản hồi mà $\pi_\text{ref}$ cho xác suất 0 thì **mãi mãi** là 0, và $\pi^*$ chỉ thay đổi các tỉ số theo $e^{\Delta r / \beta}$. Với LLM, $Z(x)$ là một tổng trên mọi chuỗi token, không tính được. DPO dùng được chính là nhờ tránh phải tính nó.

:::question tilted-ratio

## Từ nghiệm đóng tới DPO

Lật ngược công thức: nếu một chính sách $\pi$ là tối ưu, thì phần thưởng mà nó tối ưu là

$$r(x, y) = \beta\log\frac{\pi(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta\log Z(x).$$

Bradley–Terry chỉ cần **hiệu** phần thưởng của hai phản hồi cho cùng prompt, và $Z(x)$ giống nhau ở cả hai nên triệt tiêu. Thế vào loss của mô hình phần thưởng (bài 2), Rafailov và cộng sự (2023) được

$$\mathcal{L}_\text{DPO} = -\log\sigma\Big(\beta\Big[\log\frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \log\frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\Big]\Big).$$

Chính sách **là** mô hình phần thưởng: phần thưởng ngầm của nó là $\beta$ lần log-tỉ số với mô hình tham chiếu. Huấn luyện là bài toán phân loại nhị phân bình thường, trên dữ liệu có sẵn. $\log\pi(y \mid x)$ là **tổng** log-xác suất các token của phản hồi, không phải trung bình; lấy trung bình là đổi sang một phần thưởng khác, chuẩn hóa theo độ dài.

Gọi $u$ là số trong $\sigma$. Đạo hàm của $-\log\sigma(u)$ theo $u$ là $-\sigma(-u)$, và trong $u$ chỉ $\pi_\theta$ phụ thuộc $\theta$, nên

$$\nabla\mathcal{L}_\text{DPO} = -\beta\,\sigma(-u)\,\big[\nabla\log\pi_\theta(y_w \mid x) - \nabla\log\pi_\theta(y_l \mid x)\big].$$

Một bước SFT trên $y_w$ và một bước SFT **ngược** trên $y_l$, cùng trọng số $\beta\sigma(-u)$. Trọng số bằng $\beta/2$ lúc đầu (khi $\pi_\theta = \pi_\text{ref}$, loss là $\ln 2 = 0{,}693$) và về 0 khi cặp đã xếp đúng rõ ràng.

:::question dpo-loss-value

**Kiểm tra bằng số.** Lấy 6 phản hồi, chính sách là 6 logit tự do. Tối ưu trực tiếp $J(\pi)$ từ phần thưởng, rồi độc lập tối ưu loss DPO với vô hạn nhãn (thay mỗi cặp bằng đúng xác suất Bradley–Terry của nó). Bài tập làm cả hai và so với công thức: ba phân phối khớp nhau tới $10^{-4}$. DPO và RL có hạng KL vì vậy không phải hai thuật toán gần giống nhau; chúng có cùng lời giải, **nếu** nhãn theo Bradley–Terry, dữ liệu phủ mọi cặp, và chính sách đủ linh hoạt.

## Với dữ liệu hữu hạn

Cả ba điều kiện đó đều không giữ được trong thực tế. Dùng lại thế giới 55 987 phản hồi của bài 2, $\beta = 0{,}5$, cặp lấy từ chính $\pi_\text{ref}$, và tính chính xác $J$ (theo gold reward) của chính sách sau DPO. $\pi_\text{ref}$ có $J = 0{,}90$, nghiệm tối ưu có $J^* \approx 2{,}73$. Learning rate $10^{-3}$, batch 64. Mỗi số trong các bảng của bài là trung bình 3 seed; hai số nối bằng gạch ngang trong ngoặc là thấp nhất và cao nhất. Số bước ghi sau dấu @:

| Số cặp | $J$ ở số bước tốt nhất đã thử | $J$ khi chạy lâu hơn | Mô hình phần thưởng rồi tối ưu chính xác |
|---|---|---|---|
| 300 | 1,22 (1,13–1,26) @ 10 | 0,25 (0,00–0,43) @ 300 | 1,38 (1,33–1,48) @ 200 |
| 1 000 | 1,50 (1,31–1,61) @ 100 | 1,16 (1,08–1,24) @ 300 | 1,50 (1,47–1,56) @ 300 |
| 3 000 | 1,74 (1,66–1,83) @ 300 | 0,42 (0,30–0,61) @ 3 000 | 1,68 (1,63–1,72) @ 1 500 |
| 10 000 | 1,92 (1,80–2,05) @ 1 000 | 1,88 (1,75–2,08) @ 3 000 | 1,89 (1,82–1,93) @ 3 000 |
| 100 000 | 2,35 (2,32–2,38) @ 6 000 | không đo | 2,23 (2,14–2,35) @ 6 000 |

Cột cuối dùng cùng số cặp để huấn luyện mô hình phần thưởng như bài 2 rồi áp thẳng nghiệm đóng lên điểm của nó. Số bước của cả hai cột được chọn bằng chính $J$, nên cùng hơi lạc quan; learning rate thì không dò.

Mô hình phần thưởng nhỉnh hơn ở 300 cặp, DPO nhỉnh hơn ở 100 000 (nơi cả hai còn tăng ở số bước lớn nhất đã thử), và ở giữa hai con đường ngang nhau: chúng học cùng một thứ từ cùng dữ liệu. Cả hai tiến về $J^*$ chậm, vì các phản hồi có gold 5 hay 6 hiếm khi xuất hiện trong cặp nào. Với ít cặp, DPO chạy quá lâu còn tệ hơn không làm gì.

**Hạ $\beta$ không thay được dữ liệu.** Với 10 000 cặp và 1 000 bước, so gold đạt được với gold của nghiệm đóng ở cùng $\beta$:

| $\beta$ | 2 | 1 | 0,5 | 0,25 | 0,1 |
|---|---|---|---|---|---|
| Gold của DPO | 1,61 | 2,30 | 3,18 | 3,54 | 3,55 |
| Gold của $\pi^*$ | 1,64 | 2,68 | 4,73 | 5,91 | 6,00 |
| KL của DPO | 0,27 | 0,91 | 2,51 | 4,12 | 5,53 |

$\beta$ lớn thì DPO bám sát nghiệm. $\beta$ nhỏ đòi đi tới những phản hồi mà dữ liệu hầu như không có, và phần KL tăng thêm từ $\beta = 0{,}25$ xuống 0,1 không đổi được chút gold nào (giữa các seed, gold ở $\beta = 0{,}1$ dao động 3,18–3,80). Với 1 000 cặp, gold đạt đỉnh ngay ở $\beta = 0{,}5$ (2,59) rồi giảm, còn 2,38 ở 0,1. Rafailov và cộng sự dùng $\beta = 0{,}1$ cho phần lớn thí nghiệm và 0,5 cho tóm tắt; log-xác suất của phản hồi dài hàng trăm token có thang khác hẳn ở đây, nên đừng chép giá trị sang.

**Cả hai log-xác suất cùng giảm.** Loss chỉ nhìn **hiệu** của hai log-tỉ số, nên không gì buộc phản hồi được chọn phải tăng. Theo dõi trên 1 000 cặp với $\beta = 0{,}1$, trung bình trên các cặp huấn luyện:

| Bước | Loss | Log-tỉ số, được chọn | Log-tỉ số, bị loại | Xác suất còn nằm trên các phản hồi có trong dữ liệu |
|---|---|---|---|---|
| 0 | 0,693 | 0 | 0 | 0,81 |
| 25 | 0,655 | −0,9 | −1,8 | 0,46 |
| 100 | 0,614 | −2,2 | −4,2 | 0,60 |
| 400 | 0,514 | −9,7 | −15,9 | 0,44 |
| 800 | 0,451 | −20,1 | −30,6 | 0,19 (0,13–0,26) |

Loss giảm đều, và sau 800 bước hơn bốn phần năm xác suất nằm ở những phản hồi **không ai từng chấm**. Trong thế giới này chúng tình cờ tốt (gold 2,43 so với 0,90 lúc đầu), nhưng $J$ đã giảm từ 2,13 ở bước 400 xuống 1,80. Với LLM thì không được trông vào may mắn: Razin và cộng sự (2024) cho một ví dụ mà huấn luyện Llama-3-8B-Instruct để **từ chối** yêu cầu độc hại lại làm tỉ lệ từ chối giảm từ 74,4 xuống 33,4 %, vì xác suất rời câu từ chối được chọn sang các câu đồng ý. Phải ghi riêng hai log-tỉ số, không chỉ loss.

**Cặp lấy từ đâu.** Dữ liệu sở thích có sẵn thường do mô hình khác viết. Giữ 10 000 cặp, 1 000 bước, $\beta = 0{,}5$, chỉ đổi nguồn phản hồi:

| Nguồn của các cặp | Gold trung bình của nguồn | $J$ sau DPO |
|---|---|---|
| $\pi_\text{ref}$, chỉ phản hồi tối đa 2 chữ (73 % xác suất) | 0,61 | 1,42 (1,37–1,46) |
| $\pi_\text{ref}$, chỉ phản hồi từ 3 chữ (27 % xác suất) | 1,66 | 1,84 (1,72–1,97) |
| Chính $\pi_\text{ref}$ | 0,90 | 1,92 (1,80–2,05) |
| Người viết khác: chọn chữ đều, viết dài hơn | 1,56 | 2,29 (2,21–2,34) |

Trong thế giới này, cặp của một người viết khác không tự động là xấu: nguồn cuối khác $\pi_\text{ref}$ (KL khoảng 1,0) mà cho $J$ cao nhất, cả khi chỉ có 3 000 cặp và dừng ở 300 bước (1,91 so với 1,74), còn nguồn chỉ có phản hồi ngắn cho $J$ thấp nhất. Thứ tự của hai nguồn ở giữa thì tùy số bước: chỉ giữ phản hồi từ 3 chữ, nơi có 96–97 % xác suất của $\pi^*$, kém giữ mọi phản hồi ở 1 000 bước, nhưng hơn ở cả ba seed khi chạy 3 000 bước (2,05 so với 1,88). Nguồn cuối khác các nguồn kia cả về chữ, độ dài lẫn gold, nên bảng không tách được nguyên nhân.

Ở mô hình thật, rủi ro ngược lại được ghi nhận rõ hơn. Xu và cộng sự (2024) thấy DPO nhạy với khoảng cách giữa phản hồi của mô hình và dữ liệu sở thích: SFT trước trên các phản hồi an toàn của chính tập đó nâng tỉ lệ an toàn sau DPO từ 55,4 lên 71,8 %, và lấy cặp mới từ chính mô hình qua vài vòng còn nâng cao hơn. Rafailov và cộng sự cũng khuyên chạy SFT trên các phản hồi được chọn trước, rồi lấy mô hình thu được làm cả điểm xuất phát lẫn $\pi_\text{ref}$.

:::question dpo-both-fall

**Hai biến thể.** Khi nhãn gần như tất định (người chấm luôn chọn cùng một phía), Bradley–Terry đòi hiệu phần thưởng vô hạn, và DPO tiếp tục đẩy $u$ lên mãi, làm mất tác dụng của $\beta$. **IPO** (Azar và cộng sự, 2023) thay loss logistic bằng bình phương khoảng cách tới một mức cố định, $\big(\Delta - \tfrac{1}{2\beta}\big)^2$ với $\Delta$ là hiệu hai log-tỉ số (bài báo ký hiệu $\beta$ là $\tau$), nên có điểm dừng. **KTO** (Ethayarajh và cộng sự, 2024) không cần cặp: mỗi phản hồi chỉ có nhãn "được" hoặc "không được", loại dữ liệu dễ thu từ nút thích và không thích của sản phẩm.

## GRPO: để mỗi nhóm tự làm baseline

DPO không sinh văn bản, nên không biết được một câu trả lời ngoài dữ liệu là tốt hay xấu. Với toán, code hay trích xuất có cấu trúc, thường không ai có cặp sở thích, nhưng một chương trình **kiểm tra** được câu trả lời. Khi đó RL là lựa chọn tự nhiên, và phần bỏ được của PPO là mô hình giá trị.

GRPO (Shao và cộng sự, 2024, trong DeepSeekMath) sinh $G$ phản hồi cho **mỗi** prompt và so chúng với nhau:

$$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}.$$

std là độ lệch chuẩn mẫu (chia cho $G - 1$); code cộng thêm một hằng số nhỏ vào mẫu số để nhóm có phần thưởng bằng nhau không thành 0/0. Trung bình của nhóm ước lượng giá trị $V(x)$ của prompt đó, không cần mạng nào. Nó có chứa $r_i$, nhưng $r_i - \text{mean} = \frac{G-1}{G}(r_i - \text{trung bình của các phản hồi khác})$, nên chỉ thu nhỏ gradient chứ không đổi hướng kỳ vọng; phép chia cho std thì đổi trọng số giữa các prompt.

Mọi token của phản hồi $i$ dùng chung $A_i$: GRPO không cố nói token nào đáng khen, và bảng nhiễu của bài 2 cho thấy trừ trung bình đã lấy lại phần lớn lợi ích. Loss mỗi token là clip của PPO cộng hạng KL:

$$-\min\big(\rho_t A_i,\ \text{clamp}(\rho_t, 1 - \epsilon, 1 + \epsilon)A_i\big) + \beta\,(e^{\ell_t} - \ell_t - 1), \qquad \ell_t = \log\frac{\pi_\text{ref}(y_t \mid \cdot)}{\pi_\theta(y_t \mid \cdot)},$$

lấy trung bình trên token của mỗi phản hồi, rồi trên các phản hồi.

**Hạng KL này giữ chính sách gần $\pi_\text{ref}$, nhưng không phải bằng KL của bài.** Xét một vị trí. **Giá trị** trung bình của $e^{\ell} - \ell - 1$ trên mẫu của $\pi_\theta$ đúng bằng $\text{KL}(\pi_\theta \,\|\, \pi_\text{ref})$, vì $E[e^{\ell}] = \sum_{y_t} \pi_\text{ref}(y_t \mid \cdot) = 1$, và nó không bao giờ âm. **Gradient** thì khác, vì ở đây hạng KL nằm trong loss và được đạo hàm trên mẫu **cố định**. Từ $\nabla \ell = -\nabla\log\pi_\theta$, tại $\pi_\theta = \pi_\text{old}$:

$$E_{\pi_\theta}\big[\nabla(e^{\ell} - \ell - 1)\big] = -\sum_{y_t} \pi_\theta \frac{\pi_\text{ref}}{\pi_\theta} \nabla\log\pi_\theta + E_{\pi_\theta}[\nabla\log\pi_\theta] = -\sum_{y_t} \pi_\text{ref} \nabla\log\pi_\theta = \nabla\,\text{KL}(\pi_\text{ref} \,\|\, \pi_\theta).$$

Số hạng $-\ell$, thứ mang giá trị của KL, cho gradient bằng 0 (như baseline); lực kéo đến từ $e^{\ell}$, và nó là của KL **chiều kia** (Tang và Munos, 2025). Vậy với $\beta > 0$, GRPO không hội tụ về $\pi^*$. Khi mỗi phản hồi chỉ là một lựa chọn, như ví dụ ba phản hồi, và bỏ phép chia cho std, điểm dừng của nó là nghiệm cực đại $E[r] - \beta\,\text{KL}(\pi_\text{ref} \,\|\, \pi)$: ở ví dụ ba phản hồi với $\beta = 1$ là (0,212; 0,222; 0,566), so với $\pi^* = $ (0,179; 0,292; 0,529). Chia cho std thì hệ số thật là $\beta \cdot \text{std}$, khác nhau ở từng prompt: (0,172; 0,186; 0,642). Muốn đúng mục tiêu của bài thì trừ KL vào phần thưởng như PPO.

Tính tay với $G = 8$. Hai phản hồi đúng ($r = 1$), sáu sai: đúng nhận $+1{,}62$, sai nhận $-0{,}54$. Chỉ một đúng: nó nhận $+2{,}47$, bảy cái sai mỗi cái $-0{,}35$. Câu đúng hiếm được đẩy mạnh hơn.

**Cả tám cùng đúng hoặc cùng sai** thì mọi $A_i = 0$, và prompt đó không dạy gì: một **nhóm chết** (`dead_groups` trong bài tập). Với xác suất đúng $p$, điều đó xảy ra với xác suất $p^G + (1 - p)^G$: ở $p = 0{,}5$ là 0,8 %, ở $p = 0{,}05$ hay $0{,}95$ là 66 %. Bài quá khó và bài quá dễ đều tốn GPU vô ích, nên chọn độ khó của prompt, hay tăng $G$, quan trọng không kém siêu tham số.

:::question group-advantage

:::question grpo-properties

## GRPO trên bài toán của bài 1

Lấy các mô hình SFT 64 hội thoại của bài 1 (exact 0,317), và 512 yêu cầu mới chỉ có hàm kiểm tra: phần thưởng 1 nếu phản hồi đúng từng ký tự và đã dừng, 0 nếu không (ở đây hàm kiểm tra so với đáp án, nên phép thử mô phỏng tình huống chỉ có hàm kiểm tra). Mỗi vòng 16 prompt, $G = 8$, $\beta = 0$.

So với **rejection sampling**: sinh phản hồi từ mô hình xuất phát, giữ những câu qua được hàm kiểm tra, rồi SFT trên chúng. Mọi cách được dò learning rate, và SFT được dò cả số bước (300, 900, 1 800), trên 200 yêu cầu khác; exact và mức quên (bit trên tài liệu, như bài 1) đo trên bộ đánh giá của bài 1:

| Cách dùng 512 yêu cầu | Số phản hồi phải sinh | exact | Bit trên tài liệu |
|---|---|---|---|
| Không dùng (mô hình xuất phát) | 0 | 0,317 (0,230–0,370) | 3,03 |
| GRPO, 150 vòng | 19 200 | 0,525 (0,430–0,630) | 3,27 |
| Rejection sampling, SFT 300 bước | 19 456 | 0,592 (0,520–0,690) | 3,41 |
| Rejection sampling, SFT 900 bước | 19 456 | 0,633 (0,565–0,740) | 4,31 |
| Rejection sampling, SFT 1 800 bước | 19 456 | 0,645 (0,585–0,750) | 5,77 |
| GRPO, 450 vòng | 57 600 | 0,705 (0,650–0,800) | 3,43 |
| Rejection sampling, SFT 300 bước | 57 856 | 0,625 (0,560–0,700) | 3,43 |
| Rejection sampling, SFT 900 bước | 57 856 | 0,685 (0,630–0,795) | 4,10 |
| Rejection sampling, SFT 1 800 bước | 57 856 | 0,690 (0,605–0,820) | 5,74 |
| SFT với đáp án đúng, 300 bước | 0 | 0,810 (0,760–0,870) | 3,46 |
| SFT với đáp án đúng, 900 bước | 0 | 0,850 (0,805–0,920) | 3,92 |
| SFT với đáp án đúng, 1 800 bước | 0 | 0,860 (0,785–0,945) | 5,21 |

Learning rate được chọn là $10^{-4}$ cho GRPO (trong $3 \times 10^{-5}$, $10^{-4}$, và ở 150 vòng cả $3 \times 10^{-4}$) và $3 \times 10^{-4}$ cho SFT (trong $10^{-4}$, $3 \times 10^{-4}$); các giá trị kia cho exact thấp hơn ở mọi dòng. Số bước SFT được chọn là 1 800, cũng là giá trị lớn nhất đã thử.

Có đáp án thì SFT tốt hơn và rẻ hơn hẳn. Không có, rejection sampling, đơn giản hơn nhiều, **thắng** GRPO ở cả ba seed khi có ít mẫu, và **ngang** nó khi có nhiều (GRPO trừ rejection sampling 1 800 bước, từng seed: từ −0,020 tới +0,045): đó là phép so sánh nên chạy trước khi dựng cả một hệ RL.

Cái giá của rejection sampling chạy lâu là quên. Ở cùng mức quên, kết quả còn tùy số mẫu. Với khoảng 19 000 mẫu, hai cách ngang nhau (0,525 ở 3,27 và 3,28 bit; nhánh SFT dùng learning rate $10^{-4}$, 300 bước). Với khoảng 57 000 mẫu, GRPO hơn ở cả ba seed (0,705 so với 0,625, cùng 3,43 bit). Bài chưa thử thêm rehearsal cho nhánh SFT. Một vòng rejection sampling cũng chỉ dùng được những yêu cầu mà mô hình **xuất phát** giải được (244–327 trong 512; sinh gấp ba số mẫu chỉ nâng lên 270–358). GRPO về nguyên tắc không có giới hạn đó, nhưng thí nghiệm này chưa đủ lớn để cho thấy lợi ích.

Khoảng hai phần ba số nhóm là nhóm chết ngay từ đầu, và tới 80 % ở cuối lần chạy dài. Giữ nguyên 128 phản hồi mỗi vòng và chia lại, $64 \times 2$ cho 0,545, $16 \times 8$ cho 0,525, $4 \times 32$ cho 0,472: nhóm lớn bớt chết nhưng ít prompt hơn, và ở đây khoảng chênh nhỏ hơn mức khác nhau giữa các seed.

**Phần thưởng là đặc tả.** Đổi hàm kiểm tra thành "phản hồi **bắt đầu** bằng đáp án đúng", một sơ suất dễ mắc. Sau 150 vòng, phần thưởng tăng từ 0,50 lên 0,77, và tỉ lệ prefix trên yêu cầu mới tăng từ 0,373 lên 0,633. Nhưng exact **rơi** từ 0,317 xuống 0,063 (0,005–0,125): mô hình học viết thêm chữ sau đáp án, vì viết thừa không bị phạt, và tỉ lệ dừng giảm từ 1,00 còn 0,80. Không có mô hình phần thưởng nào ở đây để lách; chính hàm kiểm tra thiếu một điều kiện. Cách phát hiện rẻ nhất là đọc vài chục phản hồi có phần thưởng cao.

**Các con số công bố.** DeepSeekMath dùng $G = 64$, $\beta = 0{,}04$, một bước cập nhật mỗi rollout, trên khoảng 144 000 câu hỏi toán; mô hình 7B đã qua SFT tăng từ 82,9 lên 88,2 % trên GSM8K và từ 46,8 lên 51,7 % trên MATH.

DeepSeek-R1-Zero (DeepSeek-AI, 2025) áp dụng GRPO thẳng lên mô hình gốc DeepSeek-V3-Base, chỉ với phần thưởng theo luật cho đáp án đúng và cho định dạng, và tăng độ đúng trên AIME 2024 từ 15,6 lên 77,9 % (bản arXiv v2, tháng 1/2026; bản đầu ghi 71,0 %). Nhóm tác giả nói rõ họ không dùng mô hình phần thưởng nơ-ron cho các tác vụ **suy luận**, vì nó dễ bị lách. DeepSeek-R1 thêm một bước SFT nhỏ trước RL để đầu ra dễ đọc, rồi một vòng SFT lớn và một vòng RL nữa, trong đó dữ liệu tổng quát được chấm bằng mô hình phần thưởng về độ hữu ích và an toàn.

**Mặc định của thư viện không phải bài báo.** `GRPOConfig` của TRL 1.20.0 có $G = 8$, $\beta = 0$ (bỏ hẳn KL và mô hình tham chiếu) và `loss_type="dapo"`, lấy trung bình trên **mọi** token của batch thay vì trong từng phản hồi trước. Khác biệt đó có nghĩa: chia cho độ dài của từng phản hồi thì một phản hồi sai mà **dài** bị phạt nhẹ hơn trên mỗi token, và Liu và cộng sự (2025) chỉ ra nó đẩy các phản hồi sai dài ra. Bài tập cài đúng công thức của DeepSeekMath.

## Chọn phương pháp nào

| | SFT | DPO | GRPO |
|---|---|---|---|
| Cần gì cho mỗi prompt | một câu trả lời tốt | một cặp tốt hơn/kém hơn | một hàm chấm được |
| Sinh văn bản khi huấn luyện | không | không | có, $G$ phản hồi |
| Mô hình trong bộ nhớ | 1 | 2 (hoặc tính trước tham chiếu) | 1, thêm tham chiếu nếu $\beta > 0$ |
| Tìm được câu tốt hơn dữ liệu | không | chỉ bằng cách đổi tỉ lệ những gì có xác suất | có, nếu $\pi_\theta$ thỉnh thoảng sinh ra nó |
| Hỏng kiểu gì | bắt chước cả lỗi, quên | cả hai log-xác suất cùng giảm, trôi khỏi dữ liệu | nhóm chết, lách phần thưởng |

Từ bảng đó suy ra thứ tự thường dùng. Luôn bắt đầu bằng SFT: nó dạy khuôn dạng và chỗ dừng, và mọi phương pháp sau cần một $\pi_\text{ref}$ đã đặt xác suất đáng kể vào câu trả lời hợp lệ. Có hàm kiểm tra đáng tin thì chạy rejection sampling rồi SFT làm mốc trước, và dùng GRPO khi cần vượt mốc đó hay cần quên ít hơn. Chất lượng chỉ phán xét được bằng so sánh (giọng văn, độ hữu ích, an toàn) thì DPO, với các cặp gần phân phối của mô hình (SFT trên phản hồi được chọn trước, hoặc lấy cặp từ chính mô hình) và có đủ ví dụ của loại câu trả lời ta muốn tiến tới.

PPO với mô hình phần thưởng còn lý do tồn tại khi cần điểm số cho phản hồi mới mà không có hàm kiểm tra. Và khi thiếu câu trả lời mẫu, một mô hình lớn hơn có thể sinh sẵn dữ liệu SFT cho mô hình nhỏ (distillation).

Dù chọn cách nào, đo như bài 1: trên văn bản sinh ra, với thước đo **không** nằm trong mục tiêu huấn luyện, cùng tỉ lệ dừng, độ dài và mức quên.

:::question choose-method

## Bài tập

Phần cần viết trong `preference.py`:

- `tilted_log_probs`, `regularised_reward`, `expected_dpo_loss`: nghiệm đóng, mục tiêu chính xác, và DPO với vô hạn nhãn trên một bài toán đếm hết được.
- `dpo_loss`, `sequence_logprobs`, `train_dpo`: DPO trên chuỗi token, theo dõi riêng log-tỉ số của hai phía.
- `group_advantages`, `per_token_kl`, `grpo_loss`, `train_grpo`: GRPO với một hàm phần thưởng tùy ý.

Test kiểm tra ví dụ tính tay của bài, không phân phối nào trong 200 phân phối thử vượt nghiệm đóng, và hai phép tối ưu độc lập, từ phần thưởng và từ sở thích, cùng tới nghiệm đó. Loss DPO được so với công thức gradient, giá trị và gradient của hạng KL với hai chiều KL tính chính xác, loss GRPO với vòng lặp từng token, và cả hai vòng huấn luyện với bản tham chiếu. Cuối cùng, một chính sách đúng khoảng một phần ba số lần phải đạt phần thưởng trên 0,8 sau 30 vòng GRPO, và nhóm có phần thưởng bằng nhau không được đổi trọng số nào.

:::exercise dpo-grpo

## Tóm tắt

- RL có hạng KL có nghiệm $\pi^* \propto \pi_\text{ref}\, e^{r/\beta}$. DPO tới cùng nghiệm đó từ các cặp sở thích, nếu nhãn theo Bradley–Terry, dữ liệu phủ mọi cặp và chính sách đủ linh hoạt.
- Với dữ liệu hữu hạn, hạ $\beta$ không thay được dữ liệu, và chạy quá lâu có thể tệ đi. Ghi riêng log-tỉ số của hai phía.
- GRPO lấy trung bình nhóm làm baseline; nhóm có phần thưởng bằng nhau không dạy gì.
- Phần thưởng là đặc tả: hàm kiểm tra thiếu một điều kiện thì mô hình lách đúng chỗ đó.
- Có hàm kiểm tra thì chạy rejection sampling rồi SFT làm mốc trước. Mục 10.3, bài 2 dùng lại các cách này cho lần chạy của agent.
