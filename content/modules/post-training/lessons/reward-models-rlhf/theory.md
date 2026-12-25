# Mô hình phần thưởng và RLHF

SFT học từ câu trả lời mẫu, nên cần ai đó viết được câu trả lời tốt. Với nhiều yêu cầu, viết thì khó mà **so sánh** thì dễ: hai bản tóm tắt đặt cạnh nhau, người đọc chỉ ra ngay bản nào hơn. **RLHF** (reinforcement learning from human feedback) khai thác điều đó theo hai bước: học một **mô hình phần thưởng (reward model)** từ các phép so sánh, rồi dùng học tăng cường để chính sách sinh ra những phản hồi mà mô hình phần thưởng chấm cao, trong khi không đi quá xa mô hình SFT.

Bài này suy ra và đo từng mảnh: loss của mô hình phần thưởng, định lý policy gradient cho một chuỗi token, vì sao phải trừ baseline, hạng KL, rồi PPO. Nó cũng đo điều hỏng quan trọng nhất của cả phương pháp: khi chính sách tối ưu một phần thưởng **học được**, phần thưởng thật có thể đi xuống. Ký hiệu: prompt $x$, phản hồi $y = (y_1, \dots, y_T)$, chính sách $\pi_\theta(y \mid x)$ là chính mô hình ngôn ngữ, phần thưởng $r(x, y)$ là một số cho cả phản hồi.

## Một thế giới đếm hết được

Với LLM thật không ai biết phần thưởng "thật", và không tính được một kỳ vọng nào chính xác. Bài dùng một thế giới nhỏ để có cả hai. Phản hồi là chuỗi tối đa 6 chữ cái trong bảng 6 chữ; có đúng $\sum_{k=0}^{6} 6^k = 55\,987$ phản hồi, nên mọi kỳ vọng và mọi KL dưới đây là **tổng trên mọi phản hồi**, không phải ước lượng. Chỉ độ chính xác trên các cặp và bảng nhiễu của gradient là đo bằng mẫu.

Phần thưởng thật (**gold reward**) của một phản hồi là hai lần số chữ **khác nhau** trừ đi số chữ: thưởng nội dung mới, phạt lặp. Cao nhất là 6, khi dùng cả sáu chữ mỗi chữ một lần. Mô hình SFT $\pi_\text{ref}$ (một GPT nhỏ học bắt chước một người viết hay dừng sớm) có gold trung bình 0,90 và viết trung bình 1,69 chữ; phản hồi hoàn hảo có tổng xác suất dưới 0,1 %. Mỗi số trong bài là trung bình 5 seed nếu không nói khác; số trong ngoặc, nếu có, là thấp nhất và cao nhất.

## Dữ liệu sở thích và nhiễu của người chấm

Một mẫu sở thích là $(x, y_w, y_l)$: cùng prompt, $y_w$ được chọn hơn $y_l$. Mô hình Bradley–Terry (mục 4.1, bài 2) giả định

$$P(y_w \succ y_l \mid x) = \sigma\big(r(x, y_w) - r(x, y_l)\big).$$

Hai hệ quả. Chỉ **hiệu** phần thưởng có nghĩa: cộng vào $r$ một hàm bất kỳ của $x$ không đổi xác suất nào, nên không so được điểm của hai prompt khác nhau, và điểm 0 là tùy ý. Và người chấm có nhiễu: khi hai phản hồi gần ngang nhau, nhãn gần như ngẫu nhiên.

Nhiễu đó đặt một **trần** cho mọi mô hình phần thưởng. Trong thế giới nhỏ, người chấm theo đúng Bradley–Terry trên gold reward, và ngay cả gold reward cũng chỉ đoán trúng 71,4 % số nhãn; hai người chấm độc lập đồng ý với nhau 64,3 %. Số thật cùng cỡ: ở InstructGPT (Ouyang và cộng sự, 2022), những người gán nhãn đồng ý với nhau 72,6 ± 1,5 %. Một mô hình phần thưởng đúng 70 % trên cặp giữ riêng vì vậy có thể đã gần hết mức, và con số đó không đọc được nếu thiếu mức đồng thuận của người chấm.

:::question bt-probability

## Mô hình phần thưởng

Lấy thân của mô hình ngôn ngữ, bỏ `lm_head`, thay bằng một đầu tuyến tính ra **một** số, và đọc nó ở token thật cuối cùng, vị trí duy nhất đã nhìn thấy toàn bộ phản hồi. Loss là $-\log\sigma(r_w - r_l)$, trung bình trên các cặp. Gradient theo $r_w$ là $-\sigma(r_l - r_w)$: đúng bằng xác suất mà mô hình còn gán cho thứ tự sai, nên cặp đã xếp đúng rõ ràng gần như không đóng góp.

Chi tiết dễ hỏng là "token cuối cùng". `GenericForSequenceClassification` của transformers 5.27.1, lớp cơ sở của các `...ForSequenceClassification`, tìm token ngoài cùng bên phải **khác** `pad_token_id`. Nhiều tokenizer đặt pad bằng token kết thúc; khi đó mô hình bỏ qua luôn token kết thúc thật và đọc điểm ở token đứng trước nó. Điểm vẫn ra, chỉ là huấn luyện và phục vụ có thể đọc ở hai vị trí khác nhau nếu một bên đệm còn bên kia không. Bài tập nhận mask tường minh thay vì đoán từ id.

:::question rm-last-token

Huấn luyện trên số cặp tăng dần, chấm trên 20 000 cặp mới:

| Số cặp | Đúng trên tập huấn luyện | Đúng trên cặp mới | Loss trên cặp mới | Xếp đúng theo gold |
|---|---|---|---|---|
| 300 | 0,712 | 0,650 (0,639–0,663) | 0,642 | 0,832 (0,798–0,853) |
| 1 000 | 0,696 | 0,671 (0,668–0,675) | 0,607 | 0,887 (0,880–0,896) |
| 3 000 | 0,692 | 0,683 (0,676–0,690) | 0,591 | 0,914 (0,903–0,928) |
| 10 000 | 0,702 | 0,695 (0,690–0,699) | 0,570 | 0,947 (0,932–0,954) |
| Gold reward | | 0,714 | 0,528 | 1,000 |

Cột cuối bỏ các cặp có gold bằng nhau. Từ 300 lên 10 000 cặp, độ chính xác đo được chỉ tăng 4,5 điểm, trong khi khả năng xếp đúng theo gold tăng 11,5 điểm. Nhiễu của nhãn **che** phần lớn tiến bộ, nên hai mô hình phần thưởng chênh nhau 2 điểm độ chính xác có thể khác nhau nhiều khi đem ra dùng.

**Hiệu chỉnh** (calibration) ở đây quan trọng hơn so với ở một bộ phân loại thường, vì độ lớn của $r$, chứ không chỉ thứ tự, sẽ được cộng trừ với hạng KL. Trong các cặp mà mô hình tin 85 %, mô hình 300 cặp đúng 74 %, mô hình 10 000 cặp đúng 84 %. Ít dữ liệu thì mô hình phần thưởng quá tự tin, và chính sách sẽ tin theo.

Hai quy tắc chia dữ liệu. Các cặp của **cùng một prompt** phải nằm cùng một phía (mục 4.2, bài 1), nếu không mô hình được chấm trên những phản hồi nó đã thấy. Và khi một prompt có $K$ phản hồi xếp hạng, cho ra $K(K-1)/2$ cặp, InstructGPT đưa mọi cặp đó vào cùng một batch: mỗi phản hồi chỉ cần một forward, và họ thấy trộn rời các cặp làm mô hình quá khớp ngay trong một epoch, vì mỗi phản hồi khi đó góp vào $K - 1$ lần cập nhật.

**Thiên vị độ dài.** Trong 5 mô hình SFT, độ dài và gold tương quan 0,51: phản hồi ngắn ít nội dung. Mô hình phần thưởng học một phần "dài là tốt" như lối tắt: giữa các phản hồi **cùng** gold, mỗi chữ thêm vào được cộng trung bình 0,14–0,18 điểm ở các mô hình 300 tới 3 000 cặp, và 0,08 ở mô hình 10 000 cặp (3 seed). Người chấm thật cũng hay thiên vị như vậy. Singhal và cộng sự (2023) thấy tối ưu một phần thưởng **chỉ** gồm độ dài đã tái tạo được phần lớn mức cải thiện của RLHF trên các tập họ xét. Hậu quả khi chính người chấm cũng thiên vị được đo ở phần sau.

## Policy gradient cho một chuỗi

Cần cực đại $J(\theta) = E_{y \sim \pi_\theta}[r(y)] = \sum_y \pi_\theta(y)\, r(y)$ (bỏ $x$ cho gọn). Không đạo hàm qua mẫu được, vì lấy một token là một phép chọn rời rạc. Nhưng đạo hàm được **xác suất**: từ $\nabla \log \pi = \nabla\pi / \pi$ có $\nabla \pi = \pi\, \nabla \log \pi$. Xác suất của chuỗi là tích các xác suất từng token, nên $\log \pi_\theta(y) = \sum_t \log \pi_\theta(y_t \mid y_{<t})$. Thay cả hai vào:

$$\nabla J = \sum_y \pi_\theta(y)\, r(y)\, \nabla \log \pi_\theta(y) = E_{y \sim \pi_\theta}\Big[ r(y) \sum_{t=1}^{T} \nabla \log \pi_\theta(y_t \mid y_{<t}) \Big].$$

Đây là **REINFORCE**: sinh phản hồi, rồi làm đúng bước cross-entropy của SFT trên chính phản hồi đó, nhân với phần thưởng của nó. $r$ không cần khả vi; nó có thể là một mạng nơ-ron, một bộ test, hay một con người.

**Baseline.** Vì $\sum_y \pi_\theta(y) = 1$ với mọi $\theta$, ta có $E[\nabla \log \pi_\theta(y)] = \sum_y \pi_\theta\, \nabla\log\pi_\theta = \sum_y \nabla \pi_\theta(y) = \nabla 1 = 0$. Do đó thay $r(y)$ bằng $r(y) - b$ không đổi kỳ vọng của gradient, miễn $b$ không phụ thuộc $y$.

Lập luận này đúng ở từng vị trí. Cố định tiền tố $y_{<t}$: tổng của $\pi_\theta(y_t \mid y_{<t})\, \nabla \log \pi_\theta(y_t \mid y_{<t})$ trên mọi token $y_t$ có thể cũng bằng $\nabla 1 = 0$. Vậy nhân $\nabla\log\pi_\theta(y_t \mid y_{<t})$ với bất cứ thứ gì đã xác định **trước** khi có $y_t$ đều cho kỳ vọng 0, và ở vị trí $t$ baseline được phép phụ thuộc cả tiền tố. Lựa chọn tự nhiên là **giá trị** $V(y_{<t})$, viết gọn $V_t$: phần thưởng kỳ vọng còn lại khi đã viết tới $y_{<t}$ (ở đây $V$ là hàm giá trị, không phải cỡ từ vựng). Hiệu còn lại, "token này tốt hơn mức mong đợi bao nhiêu", là **advantage** $A_t$.

Khi phần thưởng đến theo từng token, $r(y) = \sum_t r_t$ (hạng KL ở phần sau có dạng này), các $r_s$ với $s < t$ cũng đã xác định trước $y_t$. Bỏ chúng khỏi trọng số của $\nabla \log \pi_\theta(y_t \mid y_{<t})$ vì vậy không đổi kỳ vọng, và chỉ còn phần thưởng từ $t$ trở đi (**reward-to-go**). Nếu cả phần thưởng chỉ đến ở token cuối thì reward-to-go chính là tổng.

Các trọng số đó đều đúng về kỳ vọng nhưng khác xa về nhiễu. Bảng đo gradient trên batch 64 phản hồi, lặp 400 lần, so với gradient **chính xác** $\nabla J$ tính bằng tổng trên 55 987 phản hồi, ở một chính sách đã qua 10 vòng PPO với phần thưởng có hạng KL (phần sau). "Nhiễu" là $E\lVert g - E g\rVert^2 / \lVert \nabla J \rVert^2$ với $g$ là gradient của một batch; 3 seed. Hai dòng cuối dùng GAE, một cách ước lượng $A_t$ từ $V$ được định nghĩa ở phần PPO: $\lambda = 1$ chính là dòng "Reward-to-go trừ $V$", còn $\lambda$ càng nhỏ thì càng tin $V$, và gradient chệch khi $V$ sai.

| Trọng số của $\nabla\log\pi(y_t \mid \cdot)$ | Nhiễu | thấp nhất–cao nhất |
|---|---|---|
| Tổng phần thưởng, cộng thêm hằng số 5 | 707 | 120–1 277 |
| Tổng phần thưởng | 16,8 | 1,5–33,4 |
| Tổng, trừ trung bình của các phản hồi khác | 1,64 | 0,40–3,45 |
| Reward-to-go | 27,9 | 2,3–54,4 |
| Reward-to-go trừ $V$ | 1,47 | 0,31–3,04 |
| GAE, $\lambda = 0{,}95$ | 1,34 | 0,29–2,76 |
| GAE, $\lambda = 0$ | 0,78 | 0,21–1,49 |

Cộng 5 vào mọi phần thưởng không đổi bài toán chút nào mà làm nhiễu tăng hơn 40 lần: đó là lý do phải có baseline. Chỉ trừ trung bình của batch đã lấy lại hầu hết, và GRPO (bài 3) dừng ở đó. Reward-to-go **không** có baseline ở đây còn nhiễu hơn tổng, ở cả ba seed; định lý chỉ hứa kỳ vọng không đổi, không hứa phương sai giảm.

:::question baseline-properties

## Hạng KL

Nếu để chính sách chạy tự do theo $r$, nó sẽ tìm ra những phản hồi mà mô hình phần thưởng chấm sai. Mục tiêu của RLHF vì vậy có thêm một hạng:

$$J(\theta) = E_{y \sim \pi_\theta}[r(x, y)] - \beta\, \text{KL}(\pi_\theta \,\|\, \pi_\text{ref}), \qquad \text{KL}(\pi_\theta \,\|\, \pi_\text{ref}) = E_{y \sim \pi_\theta}\Big[\sum_t \log\frac{\pi_\theta(y_t \mid y_{<t})}{\pi_\text{ref}(y_t \mid y_{<t})}\Big].$$

Đây là KL **ngược** (mục 2.3, bài 3): chính sách được bỏ bớt kiểu trả lời, nhưng bị phạt nặng khi viết điều $\pi_\text{ref}$ cho là gần như không thể. Vì KL là một kỳ vọng dưới $\pi_\theta$, nó gộp thẳng vào phần thưởng: mỗi token nhận $-\beta(\log\pi_\theta - \log\pi_\text{ref})$, và token cuối nhận thêm $r(x, y)$. Phần thưởng này phụ thuộc $\theta$, nhưng khi lấy gradient vẫn coi nó là hằng số được: số hạng dư là $-\beta\, E_{y \sim \pi_\theta}[\nabla \log \pi_\theta(y)]$, bằng 0 như ở phần baseline. Hạng này còn làm bài toán có nghiệm duy nhất, viết được bằng công thức, là khởi điểm của bài 3.

## Tối ưu quá mức một phần thưởng học được

Ở đây thế giới đếm hết được phát huy tác dụng. **Best-of-$n$** sinh $n$ phản hồi từ $\pi_\text{ref}$ và giữ phản hồi có điểm cao nhất; nó là cách tối ưu đơn giản nhất, và với $n$ lớn nó đi xa $\pi_\text{ref}$ một khoảng $\text{KL} \approx \ln n - (n-1)/n$ (đúng khi không có điểm trùng). Phân phối của nó tính được chính xác. Ba cột giữa là gold reward trung bình khi chọn theo ba điểm số khác nhau; cột cuối là điểm của chính mô hình phần thưởng, dịch để $\pi_\text{ref}$ có điểm 0:

| $n$ | KL | Chọn theo gold | Theo mô hình 10 000 cặp | Theo mô hình 1 000 cặp | Điểm mà mô hình 1 000 cặp tự chấm |
|---|---|---|---|---|---|
| 1 | 0 | 0,90 | 0,90 | 0,90 | 0,00 |
| 4 | 0,62 | 2,06 | 1,94 | 1,77 (1,68–1,81) | 0,88 |
| 16 | 1,8 | 3,11 | 2,72 | 2,18 (1,88–2,39) | 1,28 |
| 64 | 3,2 | 3,97 | 3,21 | **2,25** (1,76–2,58) | 1,37 |
| 256 | 4,5 | 4,60 | 3,48 | 2,17 (1,36–2,77) | 1,40 |
| 4 096 | 7,2–7,3 | 5,88 | 3,59 | 2,22 (1,00–3,78) | 1,42 |

Với mô hình 1 000 cặp, gold đứng lại từ $n = 64$, trong khi điểm tự chấm không bao giờ giảm. Ba trong năm seed có gold đạt đỉnh rồi **giảm** hẳn (seed xấu nhất: từ 2,05 về 1,00). Chỉ nhìn cột cuối, thứ duy nhất một hệ thống thật có, thì hai tình huống giống hệt nhau. Mô hình 300 cặp cũng vậy: gold 2,36 ở $n = 1\,024$, 2,06 ở $n = 4\,096$.

Gao, Schulman và Hilton (2023) đo cùng hiện tượng ở quy mô thật, với một mô hình phần thưởng 6B đóng vai gold và các mô hình nhỏ hơn học từ nhãn của nó. Với $k = \sqrt{\text{KL}}$, gold của best-of-$n$ khớp $k(\alpha_1 - \alpha_2 k)$ và của RL khớp $k(\alpha_3 - \alpha_4 \log k)$, các $\alpha_i$ tìm bằng khớp đường cong: tăng rồi giảm. Mô hình phần thưởng lớn hơn đẩy đỉnh ra xa; nhiều dữ liệu hơn nhìn chung cũng giúp, nhưng quy luật kém gọn hơn. Trong thiết lập của họ, hạng KL hoạt động giống dừng sớm: nó giữ chính sách ở gần, chứ không cho gold cao hơn ở **cùng** một KL.

**Người chấm thích phản hồi dài.** Lặp lại với 10 000 cặp do người chấm theo gold cộng 0,5 mỗi chữ. Mô hình phần thưởng thu được vẫn đúng 67,5 % trên các cặp **không** thiên vị, chỉ kém mô hình sạch (69,5 %) 2 điểm. Nhưng ở $n = 16$ nó chọn phản hồi dài 5,0 chữ thay vì 3,8, với gold 2,31 thay vì 2,72; ở $n = 4\,096$ gold còn 1,96 so với 3,59. Độ chính xác trên cặp ngẫu nhiên gần như không thấy lỗi này. Nên theo dõi độ dài phản hồi song song với phần thưởng, ở mọi lần chạy.

:::question over-optimisation

## PPO

REINFORCE lãng phí: mỗi rollout (việc sinh văn bản, phần đắt nhất) chỉ dùng cho một bước gradient. Dùng lại nó nhiều bước thì các bước sau tối ưu $\pi_\theta$ bằng mẫu của chính sách cũ, nên phải nhân trọng số quan trọng $\rho_t = \pi_\theta(y_t \mid \cdot) / \pi_\text{old}(y_t \mid \cdot)$, và trọng số đó bùng nổ khi hai chính sách xa nhau (mục 2.3, bài 4). **PPO** (proximal policy optimization; Schulman và cộng sự, 2017) cắt nó:

$$L_t = -\min\big(\rho_t A_t,\ \text{clamp}(\rho_t, 1 - \epsilon, 1 + \epsilon)\, A_t\big).$$

Phép $\min$ làm nên sự bất đối xứng, với $\epsilon = 0{,}2$:

| $A_t$ | $\rho_t$ | $L_t$ | Gradient | Nghĩa |
|---|---|---|---|---|
| $+1$ | 1,5 | $-1{,}2$ | 0 | token tốt đã được tăng đủ, thôi đẩy |
| $+1$ | 0,5 | $-0{,}5$ | khác 0 | token tốt mà bị giảm: kéo lại |
| $-1$ | 1,5 | $1{,}5$ | khác 0 | token xấu mà được tăng: kéo lại |
| $-1$ | 0,5 | $0{,}8$ | 0 | token xấu đã giảm đủ |

Clip chỉ xóa gradient ở phía "đã đi đủ xa theo hướng có lợi". Nó không cấm $\rho$ ra khỏi khoảng: một token không có gradient riêng vẫn bị kéo theo khi các token khác làm thay đổi trọng số mà chúng dùng chung. Ở $\rho = 1$, tức ở bước cập nhật đầu tiên của mỗi rollout, gradient đúng là policy gradient.

:::question clip-gradient

**GAE** (generalized advantage estimation). $V$ là một mô hình thứ hai (cùng kiến trúc, đầu ra vô hướng ở **mọi** vị trí), hồi quy về tổng phần thưởng còn lại. Gọi $r_t$ là phần thưởng của token $t$, $\gamma \in [0, 1]$ là **hệ số chiết khấu** (phần thưởng đến muộn một bước bị nhân $\gamma$), và $\lambda \in [0, 1]$ chọn mức tin vào $V$. Từ $V$ có sai số một bước $\delta_t = r_t + \gamma V_{t+1} - V_t$: phần thưởng vừa nhận cộng giá trị mới, trừ giá trị cũ. GAE cộng dồn các sai số đó từ cuối về đầu:

$$A_t = \delta_t + \gamma\lambda\, A_{t+1}, \qquad R_t = A_t + V_t,$$

với $V$ và $A$ bằng 0 sau token cuối (Schulman và cộng sự, 2016). Khai triển ra, $A_t = \delta_t + \gamma\lambda\,\delta_{t+1} + (\gamma\lambda)^2 \delta_{t+2} + \dots$ Với $\lambda = \gamma = 1$, tổng là

$$(r_t + V_{t+1} - V_t) + (r_{t+1} + V_{t+2} - V_{t+1}) + \dots = (r_t + r_{t+1} + \dots) - V_t,$$

vì các $V$ ở giữa triệt tiêu từng cặp: đúng là reward-to-go trừ $V_t$, và nó không chệch dù $V$ sai. Với $\lambda = 0$, $A_t = \delta_t$ chỉ tin $V$: bảng ở trên cho thấy nó ít nhiễu nhất, nhưng trung bình 400 gradient của nó cách $\nabla J$ 13–52 %, còn các dòng khác chỉ cách ở mức nhiễu của phép lấy trung bình. Trong cả vòng PPO (60 vòng, 3 seed) thì $\lambda = 0$; 0,5; 1 tới 94, 95 và 96 % của $J^*$, chênh nhau ít hơn giữa các seed. $\gamma$ thường đặt bằng 1, vì phản hồi hữu hạn và phần thưởng đến ở token cuối.

Tính tay với $\gamma = 1$, $\lambda = 0{,}5$, phần thưởng $(0, 0, 1)$, $V = (0{,}5;\ 0{,}4;\ 0{,}7)$: $\delta = (-0{,}1;\ 0{,}3;\ 0{,}3)$, nên $A_3 = 0{,}3$, $A_2 = 0{,}3 + 0{,}15 = 0{,}45$, $A_1 = -0{,}1 + 0{,}225 = 0{,}125$. Token đầu có $\delta$ âm, tức $V$ giảm ngay sau nó, nhưng vẫn được khen vì những gì đến sau.

:::question gae-code

**Cả vòng lặp.** Mỗi vòng: sinh rollout bằng $\pi_\theta$ và **lưu** log-xác suất (logprob) lúc lấy mẫu; chấm điểm; trừ KL từng token; tính $A$ và $R$ một lần, chuẩn hóa $A$; rồi vài epoch trên $L_t$ cộng $\tfrac12 (V - R)^2$. Trong bộ nhớ có tới bốn mô hình: chính sách, tham chiếu, phần thưởng, giá trị. InstructGPT dùng $\epsilon = 0{,}2$, $\beta = 0{,}02$, không chiết khấu, một epoch mỗi rollout chia thành 8 minibatch, và khởi tạo mô hình giá trị từ mô hình phần thưởng.

PPO tới được đâu? Tối ưu mô hình phần thưởng 1 000 cặp với 256 phản hồi mỗi vòng, 200 vòng, rồi tính chính xác $J$ của chính sách thu được, so với giá trị cao nhất có thể $J^*$ (công thức ở bài 3). 3 seed:

| $\beta$ | $J^*$ | $J$ của PPO | $J / J^*$ | KL của PPO | Gold của PPO |
|---|---|---|---|---|---|
| 1 | 0,339 | 0,314 | 89–94 % | 0,31 (0,25–0,39) | 1,54 (1,46–1,64) |
| 0,25 | 0,885 | 0,860 | 97–98 % | 1,42 (1,17–1,55) | 2,13 (1,99–2,31) |
| 0,0625 | 1,230 | 1,214 | 98–99 % | 2,74 (2,04–3,38) | 2,24 (1,80–2,74) |
| 0,03 | 1,327 | 1,317 | 99–99,7 % | 3,99 (2,63–4,69) | 2,16 (1,30–2,96) |

PPO làm đúng việc của nó: nó tới sát điểm tối ưu của **mục tiêu được giao**. Vì vậy khi $\beta$ nhỏ dần, gold không tăng theo mà chỉ phân tán ra giữa các seed. Bỏ hẳn hạng KL ($\beta = 0$) thì sau 100 vòng điểm tự chấm đạt 95–100 % mức cao nhất có thể ở cả ba seed, còn gold là 1,00, 0,00 và 2,00, với KL 6,8–16,8: chính sách gần như chỉ còn viết một phản hồi, một chuỗi mà mô hình phần thưởng chấm nhầm. Chạy tiếp tới 300 vòng, seed thứ ba có gold xuống $-2{,}00$ ở vòng 150–200 rồi về lại 2,00, trong khi điểm tự chấm chỉ nằm trong khoảng 1,01–1,17.

**Clip có cần không?** Còn tùy số epoch mỗi rollout. $J/J^*$ sau 60 vòng ở $\beta = 0{,}25$, trung bình 3 seed, theo ba learning rate (rộng nhất giữa các seed: 64–88 % ở 16 epoch, $10^{-3}$, không clip):

| Epoch mỗi rollout | Có clip: $3\times10^{-4}$ / $10^{-3}$ / $3\times10^{-3}$ | Không clip |
|---|---|---|
| 1 | 82 / 93 / 94 % | 82 / 93 / 94 % |
| 4 | 95 / 95 / 94 % | 95 / 94 / 91 % |
| 16 | **96** / 95 / 94 % | 90 / 77 / 71 % |

Một epoch trên cả rollout thì mọi $\rho = 1$ và clip không làm gì, hai cột trùng nhau tới từng chữ số. Nếu chia rollout thành minibatch, như InstructGPT, thì $\rho$ đã khác 1 từ minibatch thứ hai. Càng dùng lại nhiều, $\pi_\theta$ càng xa $\pi_\text{old}$, và không clip thì hỏng, nhất là ở learning rate lớn. Vậy clip là thứ cho phép dùng lại rollout đắt tiền, không phải thứ giữ chính sách gần $\pi_\text{ref}$; việc sau thuộc về hạng KL.

**Logprob nào đi vào $\rho$.** $\pi_\text{old}$ phải là phân phối đã **thật sự** sinh ra token (mục 8.8, bài 1). Lấy $p = (0{,}5; 0{,}3; 0{,}2)$ và lấy mẫu ở temperature 0,5: phân phối thật là $p^2$ chuẩn hóa, token có $p = 0{,}5$ được lấy với xác suất $0{,}25/0{,}38 = 0{,}658$. Nếu server trả về logprob thô (0,5) còn vòng huấn luyện tính $\pi_\theta$ ở temperature 0,5, thì $\rho = 1{,}316$ ngay khi chưa cập nhật gì, đã nằm ngoài khoảng clip.

Cách tránh: hoặc lấy mẫu ở temperature 1 và không cắt đuôi (top-k, top-p) như bài tập, hoặc lưu và tính lại logprob với đúng cùng bộ xử lý. Phép thử một dòng: ở **bước cập nhật đầu tiên**, trước khi trọng số đổi, mọi $\rho$ phải bằng 1 tới sai số làm tròn.

:::question processed-ratio

Trong thực tế việc sinh chiếm phần lớn thời gian, nên nó thường do một engine phục vụ riêng (mục 17.1 trở đi) đảm nhiệm, và trọng số mới phải được gửi sang engine sau mỗi vòng. PPO cũng không còn là mặc định: TRL đã bỏ hẳn trainer PPO trong năm 2026; bản 1.20.0 có DPO, KTO, RLOO, GRPO. Bài 3 cho thấy hai cách bỏ bớt mô hình: DPO bỏ cả mô hình phần thưởng lẫn việc sinh, GRPO bỏ mô hình giá trị.

## Bài tập

Phần cần viết trong `ppo.py`:

- `ScalarHead.forward`, `last_token_index`, `reward_scores`, `preference_loss`, `preference_accuracy`, `train_reward_model`: mô hình phần thưởng.
- `response_logprobs`, `sample_responses`: sinh phản hồi kèm mask và log-xác suất lúc lấy mẫu.
- `penalised_rewards`, `gae`, `standardise`: từ điểm số tới advantage.
- `clipped_policy_loss`, `response_values`, `ppo_update`, `train_ppo`: PPO.

Test kiểm tra điểm không đổi khi đệm thêm, gradient của loss sở thích theo công thức, mô hình phần thưởng khái quát sang cặp mới, rollout so với một vòng lặp từng token, GAE so với tổng kép của định nghĩa với phần đệm chứa số vô nghĩa, bảng bất đối xứng của phép clip, và một lần cập nhật PPO so với bản tham chiếu độc lập. Cuối cùng, trên một bài toán đếm hết được, chính sách sau PPO phải đạt ít nhất ba phần tư quãng đường từ điểm xuất phát tới giá trị tối ưu chính xác, và không bao giờ vượt nó.

:::exercise reward-and-ppo

## Tóm tắt

- Mô hình phần thưởng chỉ học được **hiệu** điểm trong cùng một prompt, và nhiễu của người chấm đặt trần cho độ chính xác.
- Baseline không phụ thuộc token đang xét thì giữ nguyên kỳ vọng của policy gradient và có thể giảm nhiễu rất nhiều.
- Tối ưu một phần thưởng học được thì điểm tự chấm vẫn tăng trong khi chất lượng thật có thể giảm: theo dõi thêm KL, độ dài và một thước đo độc lập.
- Clip của PPO cho phép dùng lại rollout nhiều epoch; giữ chính sách gần $\pi_\text{ref}$ là việc của hạng KL. Ở bước cập nhật đầu tiên mọi $\rho$ phải bằng 1.
- Bài 3 dùng nghiệm đóng của mục tiêu có hạng KL để bỏ bớt mô hình.
