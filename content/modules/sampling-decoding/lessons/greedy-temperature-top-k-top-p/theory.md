# Greedy, temperature, top-k, top-p và các penalty

Ở mỗi bước sinh, mô hình trả về một vector logit $z \in \mathbb{R}^V$ cho token tiếp theo, và **giải mã** (decoding) là quy tắc biến vector đó thành một token. Mục 2.3, bài 4 đã dạy cách **lấy mẫu** (sampling) một token từ phân phối categorical bằng nghịch đảo CDF và mẹo Gumbel-max, cùng cách dùng seed; mục 2.6, bài 3 đã dạy softmax ổn định, công thức $\mathrm{softmax}(z/T)$ và mask bằng $-\infty$. Vòng sinh của mục 8.7, bài 1 nhận đúng một hàm như vậy và chỉ cài hai bản, greedy và lấy mẫu với temperature; mục 8.7, bài 2 cho thấy greedy lặp ở mọi checkpoint. Bài này nói về phần nằm giữa: các phép **biến đổi** logit trước khi chọn (temperature, top-k, top-p, min-p, các penalty, logit bias), thứ tự mà các thư viện thật áp dụng chúng, và những chỗ một bản cài đặt hay sai.

Mọi con số trong bài đo trên một mô hình nhỏ mà ta biết hết: **bigram mức từ** dựng từ 87 file `theory.md` của khóa học ở commit `062b70b`, gồm 8 360 câu, 218 247 token và $V = 5\,079$ (kể cả `<s>` và `</s>`). Xác suất là nội suy $p(w \mid v) = 0{,}9\, p_\text{MLE}(w \mid v) + 0{,}1\, p_\text{uni}(w)$ và logit là $z = \log p$. Phần unigram rải 10 % xác suất lên mọi từ, tức đúng cái đuôi dài mà mục 2.3, bài 3 nói một mô hình huấn luyện bằng MLE luôn có.

Cách dựng, đủ để làm lại: với mỗi file, xóa khối code ba dấu backtick, công thức `$$…$$` và `$…$`, code trong backtick, giữ chữ của liên kết Markdown, xóa mọi dấu `*`, bỏ các dòng bắt đầu bằng `:::`, `|` hoặc `#`. Tách đoạn ở dòng trống, tách câu sau `.`, `!`, `?` theo sau là khoảng trắng, tách token bằng regex `\w+|[^\w\s]` (Unicode, giữ hoa thường), bỏ câu dưới 3 token. Mỗi câu thành `<s> w1 … wn </s>`; bigram đếm mọi cặp liền nhau, unigram đếm mọi token trừ `<s>`. Các bảng lấy trung bình theo ngữ cảnh có trọng số bằng số lần ngữ cảnh đó xuất hiện trong kho.

Bài tập cài đặt toàn bộ các bước xử lý logit và một bộ lấy mẫu (bias, penalty và temperature theo thứ tự của vLLM, ba bộ lọc top-k, top-p, min-p theo thứ tự của Hugging Face), kiểm tra với bản tham chiếu và bằng kiểm định chi bình phương.

## Greedy và vòng lặp

**Giải mã tham lam** (greedy decoding) chọn $\arg\max_i z_i$ ở mỗi bước. Nó tất định, rẻ, và là thứ mà các bộ đánh giá dùng khi cần một câu trả lời duy nhất cho mỗi câu hỏi (mã nguồn, toán, trích xuất). Với hòa, `np.argmax` và `torch.argmax` trả về chỉ số nhỏ nhất; một bản cài đặt khác lấy chỉ số lớn nhất sẽ cho văn bản khác trên cùng logit.

Với bigram, token tiếp theo chỉ phụ thuộc token trước, nên greedy là một hàm $f$ từ tập $V$ từ vào chính nó: mọi lần chạy phải rơi vào một chu trình của $f$ hoặc gặp `</s>`. Chạy greedy từ cả 5 077 từ bắt đầu: 1 742 lần gặp `</s>`, **3 139** lần rơi vào cùng một chu trình độ dài 4, `, và cộng sự`, 186 lần vào `có thể có thể…`, và vài lần vào chu trình một từ (`+`, `song`, `|`). Từ "Mô hình":

```text
Mô hình , và cộng sự , và cộng sự , và cộng sự , và cộng sự , và cộng sự , và …
```

Một transformer nhìn cả tiền tố chứ không chỉ một token, nhưng hiện tượng vẫn còn: Holtzman và cộng sự (2020) cho thấy văn bản mở sinh bằng greedy hay beam search lặp lại một cụm từ ngày càng nhiều, vì mỗi lần lặp làm chính cụm đó có xác suất cao hơn ở lần sau. Cách sửa là bỏ argmax (lấy mẫu) hoặc phạt token đã xuất hiện (phần penalty bên dưới).

:::question greedy-cycle

## Temperature

Chia logit cho $T > 0$: $p_i \propto \exp(z_i / T)$, nên tỉ lệ giữa hai token là $p_i / p_j = \exp\big((z_i - z_j)/T\big)$. Với $z = (2, 1, 0)$: ở $T = 1$ phân phối là $(0{,}665; 0{,}245; 0{,}090)$, ở $T = 0{,}5$ là $(0{,}867; 0{,}117; 0{,}016)$, ở $T = 2$ là $(0{,}507; 0{,}307; 0{,}186)$. Khi $T \to 0$ phân phối dồn về argmax; khi $T \to \infty$ nó tiến tới đều trên các token có logit hữu hạn (token $-\infty$ vẫn là 0). vLLM coi `temperature = 0` là greedy; với Hugging Face greedy là `do_sample=False`, còn khi `do_sample=True` thì `temperature=0` bị báo lỗi.

Đo trên bigram, lấy trung bình theo tần suất của ngữ cảnh trong kho:

| $T$ | Entropy (bit) | Trung bình $2^H$ | Xác suất của token đầu |
|---|---|---|---|
| 0,25 | 1,13 | 2,7 | 0,741 |
| 0,5 | 2,80 | 11,3 | 0,498 |
| 0,7 | 4,17 | 33,4 | 0,352 |
| 1,0 | 5,95 | 119,8 | 0,214 |
| 1,5 | 8,89 | 527,7 | 0,071 |
| 2,0 | 10,56 | 1 525,5 | 0,023 |

$2^H$ là số token "hiệu dụng" (perplexity của chính phân phối đó). Giới hạn trên là $\log_2 5\,078 = 12{,}31$ bit (mọi từ trừ `<s>`, thứ không bao giờ là token tiếp theo). Entropy không tuyến tính theo $T$: từ 1,0 lên 1,5 nó tăng gần 3 bit, vì temperature nâng cả cái đuôi 5 000 từ mà mô hình chỉ gán xác suất do làm trơn. Phần xác suất rơi vào các từ **chưa từng** đứng sau ngữ cảnh trong kho là 6,4 % ở $T = 1$, 32,8 % ở $T = 1{,}5$ và 54,8 % ở $T = 2$. Đó là lý do temperature cao gần như luôn đi kèm một bước cắt đuôi.

:::question temperature-top-prob

## Top-k

Giữ $k$ logit lớn nhất, đặt phần còn lại về $-\infty$, rồi softmax trên phần giữ lại. Fan và cộng sự (2018) dùng nó cho sinh truyện; Hugging Face mặc định `top_k = 50` khi lấy mẫu (trong `_get_default_generation_params` của `transformers` 5.27.1), nên gọi `generate(do_sample=True)` mà không truyền `top_k`, khi `generation_config.json` của mô hình cũng không đặt nó, **không** lấy mẫu từ toàn bộ phân phối mà chỉ từ 50 token đầu. vLLM có `top_k = 0` (tắt) trong `SamplingParams`, nhưng server mặc định `--generation-config auto` lấy temperature, top-p, top-k, min-p và repetition penalty từ `generation_config.json` của mô hình làm giá trị mặc định cho request (`--generation-config vllm` để bỏ). Muốn biết một request thật sự dùng tham số nào, đọc file đó, không đọc giá trị mặc định của thư viện.

Hugging Face cài đặt top-k bằng "giữ mọi logit $\ge$ logit lớn thứ $k$" (`scores < torch.topk(scores, top_k)[0][..., -1, None]` bị loại), nên các token **hòa** với token thứ $k$ đều được giữ và có thể có hơn $k$ token; bản PyTorch dự phòng của vLLM (`apply_top_k_only`) cũng vậy. Kernel Triton mà vLLM 0.35.0 dùng trên GPU (`topk_topp_triton.py`) thì giữ **đúng** $k$ token và bỏ phần hòa thừa theo vị trí, nên cùng logit, hai thư viện có thể giữ hai tập token khác nhau. `top_k` của mục 1.4, bài 2 cũng giữ đúng $k$ token, hòa theo chỉ số nhỏ. Bài tập theo cách của Hugging Face. Tìm logit thứ $k$ không cần sắp xếp cả $V$: `np.partition` hay `torch.topk` chạy $O(V)$ (mục 3.1, bài 2; `nth_element` ở mục 1.4, bài 2).

Điểm yếu của top-k là $k$ cố định trong khi hình dạng phân phối thay đổi từng bước. Ở $T = 1$, 40 token đầu giữ bao nhiêu xác suất, tính theo phân vị qua các ngữ cảnh:

| | Phân vị 10 % | Trung vị | Phân vị 90 % |
|---|---|---|---|
| $k = 1$ | 0,052 | 0,115 | 0,613 |
| $k = 40$ | 0,480 | 0,733 | 0,938 |

Sau một từ như "của", 40 token chỉ chứa khoảng một nửa xác suất, và top-k cắt bỏ những phần tiếp nối hợp lý; sau một từ gần như chắc chắn được nối bằng một từ, 40 token đó gồm từ đúng và 39 token chỉ có xác suất nhờ làm trơn.

## Top-p (nucleus)

Holtzman và cộng sự (2020) đề xuất **top-p**, hay **nucleus sampling**: giữ tập token nhỏ nhất có tổng xác suất ít nhất $p_{\text{top}}$. Cách viết dễ cài đặt: sắp xếp giảm dần, giữ token $i$ khi tổng xác suất của các token **đứng trước** nó nhỏ hơn $p_{\text{top}}$. Token đầu luôn được giữ, vì phần đứng trước nó bằng 0.

Kích thước nucleus tự co giãn. Với $p_{\text{top}} = 0{,}9$:

| $T$ | Phân vị 10 % | Trung vị | Phân vị 90 % |
|---|---|---|---|
| 0,7 | 2 | 43 | 129 |
| 1,0 | 8 | 95 | 608 |
| 1,5 | 770 | 1 028 | 1 573 |

Nó giữ vài token khi mô hình chắc chắn và hàng trăm token khi mô hình phân vân. Nhưng ở $T = 1{,}5$, 90 % xác suất đã nằm rải trên hơn một nghìn token, và top-p giữ lại gần hết đuôi: phần xác suất của các từ chưa từng gặp sau ngữ cảnh chỉ giảm từ 32,8 % xuống 25,6 %.

**Hòa.** Hugging Face (`TopPLogitsWarper`) sắp xếp **tăng dần**, tính tổng dồn và loại các token có tổng dồn $\le 1 - p_{\text{top}}$; vLLM làm tương tự trong bản PyTorch `apply_top_k_top_p_pytorch`; trên GPU nó dùng kernel Triton `topk_topp_triton.py`. Với các token có xác suất bằng nhau, thứ tự sau khi sắp xếp quyết định token nào bị loại, nên hai token hòa có thể một bị giữ một bị bỏ. Bài tập dùng một định nghĩa không phụ thuộc thứ tự: token $i$ được giữ khi tổng xác suất của các token có logit **lớn hơn hẳn** $z_i$ nhỏ hơn $p_{\text{top}}$, nên cả nhóm hòa được giữ hoặc bỏ cùng nhau. Hai định nghĩa trùng nhau khi không có hòa.

:::question hf-top-p-ties

`top_p = 1` phải là "không làm gì", và nên được kiểm tra riêng: với logit $(0, -40)$, token thứ hai có xác suất $4{,}2 \times 10^{-18}$, nhưng xác suất của token đầu làm tròn thành đúng 1,0 trong FP64, và quy tắc "< 1" sẽ loại một token mà người dùng không hề yêu cầu loại. Hugging Face bỏ qua bước này khi `top_p >= 1.0`.

## Min-p

Nguyen và cộng sự (2024) đề xuất **min-p**: giữ token $i$ khi $p_i \ge p_{\text{min}} \cdot \max_j p_j$. Ngưỡng tỉ lệ với xác suất của token đầu, nên nó cao khi mô hình chắc chắn và thấp khi mô hình phân vân. Vì $p_i / p_{\max} = \exp(z_i - z_{\max})$, điều kiện tính thẳng từ logit mà không cần softmax. Số token được giữ, theo phân vị 10 %, trung vị, 90 %:

| $T$ | min-p 0,1 | top-p 0,9 |
|---|---|---|
| 1,0 | 2 / 13 / 43 | 8 / 95 / 608 |
| 1,5 | 3 / 43 / 120 | 770 / 1 028 / 1 573 |
| 2,0 | 5 / 93 / 275 | 1 979 / 2 575 / 3 092 |
| 3,0 | 26 / 252 / 895 | 3 332 / 3 842 / 3 979 |

Ở $T = 2$, min-p 0,1 để lại 1,5 % xác suất cho các từ chưa từng gặp sau ngữ cảnh, top-p 0,9 để lại 49,8 %. Điều này giải thích vì sao min-p được dùng với temperature cao cho văn bản sáng tạo: temperature làm phẳng phần đầu của phân phối, min-p vẫn cắt cái đuôi.

Lấy mẫu 2 000 token với mỗi cấu hình (5 lần, `np.random.default_rng(seed)` với seed 0–4, bắt đầu từ `<s>` và quay lại `<s>` sau mỗi `</s>`, lấy mẫu bằng nghịch đảo CDF như bài tập) và đếm hai thứ: tỉ lệ bước chọn một từ chưa từng đứng sau từ trước trong kho (một thước đo thô của "câu vô nghĩa"), và distinct-2, số cặp từ liền nhau phân biệt chia cho tổng số cặp (thấp nghĩa là lặp lại nhiều):

| Cấu hình | Chọn từ chưa gặp | distinct-2 |
|---|---|---|
| $T = 0{,}3$ | 0,000 | 0,163 |
| $T = 0{,}7$ | 0,007 | 0,682 |
| $T = 1$ | 0,063 | 0,862 |
| $T = 1$, top-k 40 | 0,007 | 0,659 |
| $T = 1$, top-p 0,9 | 0,006 | 0,829 |
| $T = 1$, min-p 0,1 | 0,000 | 0,544 |
| $T = 1{,}5$, top-p 0,9 | 0,284 | 0,970 |
| $T = 1{,}5$, min-p 0,1 | 0,006 | 0,792 |

Không cấu hình nào thắng cả hai cột: cắt đuôi mạnh làm văn bản đúng ngữ pháp hơn và lặp lại nhiều hơn. Trên một LLM thật, chọn tham số bằng chỉ số của tác vụ, không bằng một bảng như thế này.

:::question min-p-vs-top-p

## Repetition, frequency và presence penalty

**Repetition penalty** của CTRL (Keskar và cộng sự, 2019) chia logit của mọi token đã sinh cho $\theta > 1$ (bài báo đề xuất $\theta \approx 1{,}2$). Công thức gốc không xét dấu: chia một logit âm cho $\theta$ sẽ **kéo nó lên**, tức thưởng cho token lặp lại. Bản trong Hugging Face (`RepetitionPenaltyLogitsProcessor`) và vLLM (`penalties.py`) sửa chỗ này: logit dương **chia** cho $\theta$, logit âm **nhân** với $\theta$, để cả hai trường hợp đều đẩy logit xuống. Cả hai cũng mở rộng tập token bị phạt ra cả **prompt** (Hugging Face có `prompt_ignore_length` để bỏ prompt), và mỗi token chỉ bị phạt một lần dù xuất hiện bao nhiêu lần.

Phép phạt này đổi kết quả khi dịch mọi logit đi cùng một hằng số: softmax không đổi khi cộng cùng một hằng số vào mọi logit, nhưng $z/\theta$ và $z \cdot \theta$ thì đổi. Với bigram, logit là $\log p \le 0$ nên mọi token chỉ bị nhân; cộng thêm 10 vào mọi logit (cùng một phân phối) làm token có xác suất cao bị chia. Greedy với $\theta = 1{,}2$ từ "Mô hình" cho hai văn bản khác nhau:

```text
logit = log p:       Mô hình , và cộng sự , và một lần . </s> , và không có thể là …
logit = log p + 10:  Mô hình , và cộng sự ( mục 2 . </s> một lần chạy trên dữ liệu …
```

Cả hai thoát khỏi vòng lặp, nhưng tác dụng của cùng một $\theta$ phụ thuộc vào mức tuyệt đối của logit, thứ mà huấn luyện không cố định. Hugging Face áp các processor của beam search lên **log-softmax** chứ không lên logit (trong `_beam_search`), nên với beam search mọi giá trị đều âm và chỉ có phép nhân.

**Frequency** và **presence penalty** theo API của OpenAI là phép trừ trên logit (cộng tính, không nhân), chỉ tính trên phần đã sinh:

$$z_i \leftarrow z_i - \alpha_\text{freq}\, c_i - \alpha_\text{pres}\, [c_i > 0]$$

với $c_i$ là số lần token $i$ đã được sinh. Frequency tăng theo số lần lặp, presence là một lần phạt cố định. Giá trị âm khuyến khích lặp lại; API OpenAI cho phép cả hai trong khoảng $[-2, 2]$. vLLM áp cả ba trong một kernel theo thứ tự repetition (prompt và phần sinh), rồi frequency, rồi presence (phần sinh).

**Logit bias** cộng một hằng số cố định cho từng token id: một giá trị rất âm cấm token đó (vLLM cắt bias vào khoảng $[-100, 100]$ như API OpenAI, trong `SamplingParams.from_optional`), một giá trị dương đẩy mô hình về phía nó. Vì bias là phép cộng còn repetition penalty là phép nhân, hai bước không giao hoán: vLLM ghi rõ trong `sampler.py` rằng danh sách processor theo đúng thứ tự pipeline, bias trước, penalty sau.

:::question penalty-semantics

## Thứ tự trong Hugging Face và vLLM

Thứ tự đọc từ mã nguồn, `transformers` 5.27.1 (`generation/utils.py`, `_get_logits_processor`) và vLLM 0.35.0 (`vllm/v1/worker/gpu/sample/sampler.py`, `apply_sampling_params`):

| Bước | Hugging Face `generate` | vLLM |
|---|---|---|
| 1 | `sequence_bias` | logit bias |
| 2 | repetition penalty, các processor khác, processor của người dùng | repetition, frequency, presence penalty, bad words, processor của người dùng |
| 3 | temperature | temperature |
| 4 | top-k | min-p |
| 5 | top-p | top-k rồi top-p |
| 6 | min-p | Gumbel-max với nhiễu băm (hoặc kernel FlashInfer gộp top-k/top-p khi không request nào đặt seed, greedy hay xin logprob sau xử lý) |

Các bước không giao hoán ở ba chỗ. **Penalty trước temperature**: chia cho $T$ sau khi trừ frequency penalty làm lượng phạt thực tế thành $\alpha/T$. **Temperature trước top-p và min-p**: hai bước này đo xác suất, nên chúng thấy phân phối đã làm phẳng; top-k chỉ dựa vào thứ hạng nên không đổi theo $T$. **Top-k trước top-p**: với $p = (0{,}4; 0{,}3; 0{,}2; 0{,}1)$, $k = 2$, $p_{\text{top}} = 0{,}5$, top-k trước chuẩn hóa lại thành $(0{,}571; 0{,}429)$, và token thứ hai bị loại vì phần đứng trước nó là $0{,}571 \ge 0{,}5$, còn lại 1 token; top-p trước giữ hai token (phần đứng trước token thứ hai là $0{,}4 < 0{,}5$) rồi top-k giữ cả hai.

Min-p giao hoán với top-k (cả hai giữ token đầu và min-p chỉ xét tỉ lệ với nó), nhưng **không** giao hoán với top-p: min-p trước cắt bớt đuôi, top-p sau chuẩn hóa lại trên tập nhỏ hơn và giữ ít token hơn. Với $p = (0{,}4; 0{,}3; 0{,}2; 0{,}1)$, $p_{\text{top}} = 0{,}75$ và $p_{\text{min}} = 0{,}3$: top-p rồi min-p (Hugging Face) giữ 3 token, min-p rồi top-p (vLLM) giữ 2. Cùng một bộ tham số, hai thư viện cho hai phân phối khác nhau. Bài tập theo thứ tự của Hugging Face cho ba bộ lọc (top-k, top-p, min-p) và của vLLM cho phần còn lại.

:::question vllm-order

## Hòa, $-\infty$ và luật giữ ít nhất một token

Một bộ lọc không bao giờ được trả về một hàng toàn $-\infty$: softmax của nó là $0/0$ = NaN, và mọi bước sau hỏng theo. Top-p và min-p tự giữ token đầu. Hugging Face có thêm `min_tokens_to_keep`, đặt bằng 1 khi lấy mẫu thường và bằng (số token EOS + 1) khi lấy mẫu trong beam search, để luôn còn một nhánh không kết thúc. Logit bias và penalty thì có thể cấm hết mọi token; bài tập báo `ValueError` khi điều đó xảy ra thay vì trả NaN.

Khi lấy mẫu bằng nghịch đảo CDF trên một phân phối có token $-\infty$ ở cuối, phải bảo đảm không bao giờ trả về chúng, kể cả khi tổng dồn làm tròn dưới 1 (mục 2.3, bài 4 đã gặp đúng trường hợp này với mười xác suất 0,1).

## Seed và tính tái lập

Mục 2.3, bài 4 đã nói phải truyền generator thay vì dùng trạng thái toàn cục. Một server phục vụ nhiều request trong một batch có thêm vấn đề: nếu mọi request dùng chung một luồng số ngẫu nhiên, token của request A phụ thuộc vào việc request nào khác nằm cùng batch. vLLM 0.35.0 tránh việc đó bằng cách sinh nhiễu Gumbel từ một hàm băm (murmur3) của (seed của request, vị trí, token id) trong `gumbel.py`: cùng seed cho cùng token bất kể batch. Hàm `sample` của mục 8.7, bài 1 thì rút cả batch từ một `torch.Generator`: cùng seed, cùng một prompt cho token khác khi đứng ở hàng khác hay đi cùng prompt khác. Khi có request đặt seed tường minh, sampler không dùng kernel FlashInfer gộp (`any_explicit_seed` trong `sampler.py`).

Số ngẫu nhiên giống nhau vẫn chưa đủ: logit có thể khác ở bit cuối giữa hai kích thước batch (mục 2.6, bài 2), và một chênh nhỏ ở logit đủ để đổi token khi hai token gần hòa.

## Logprob trước hay sau xử lý

API thường trả về logprob của token đã chọn. Có hai con số khác nhau: $\log \mathrm{softmax}(z)_i$ của logit **thô**, và logprob dưới phân phối **đã xử lý** mà token thật sự được lấy từ đó. Với $p = (0{,}5; 0{,}3; 0{,}2)$ và top-k 1, token 0 có logprob thô $\ln 0{,}5 = -0{,}693$ và logprob sau xử lý 0.

vLLM mặc định `logprobs_mode = "raw_logprobs"` (`vllm/config/model.py`), có thêm `processed_logprobs`; Hugging Face trả logit thô qua `output_logits` và điểm đã xử lý qua `output_scores`. Logprob thô là thứ cần cho perplexity, cho xếp hạng câu trả lời hay cho chấm điểm một lựa chọn: nó không phụ thuộc vào tham số lấy mẫu. Logprob sau xử lý là xác suất thật của hành động đã thực hiện, đúng thứ mà các phương pháp học tăng cường dựa trên tỉ số xác suất (mục 9.3, bài 2) cần; dùng nhầm loại này cho loại kia là một lỗi khó thấy, vì cả hai đều là số âm hợp lý.

:::question logprob-mode

## Bài tập

Bài tập dùng NumPy. `processors.py` có sẵn `SamplingConfig` (tham số và kiểm tra miền giá trị như `SamplingParams` của vLLM), `Sample`, `log_softmax` và các hàm kiểm tra đầu vào. Cần viết:

- `apply_logit_bias`, `apply_repetition_penalty` (prompt và phần sinh, mỗi token một lần, xử lý dấu) và `apply_frequency_presence` (chỉ phần sinh).
- `apply_temperature`, `top_k_filter` (giữ hòa), `top_p_filter` (nhóm hòa đi cùng nhau, `top_p = 1` không làm gì) và `min_p_filter`, chạy theo từng hàng trên mảng `(..., V)`.
- `process_logits`: toàn bộ pipeline theo thứ tự của bài; `sample_token`: greedy hoặc nghịch đảo CDF với đúng một số ngẫu nhiên, trả về token, logprob sau xử lý và logprob thô.

Test kiểm tra từng bộ lọc so với bản tham chiếu viết từng token trong test, trên batch và với $-\infty$, các ví dụ của bài (hai thứ tự top-k/top-p, top-p trước min-p, hòa ở biên top-p), rằng không sửa dữ liệu vào, thủ tục lấy mẫu chính xác với seed cố định, và phân phối của token bằng kiểm định chi bình phương.

:::exercise logits-processors

## Tóm tắt

- Greedy tất định nhưng dễ lặp. Temperature cao nâng cả cái đuôi, nên thường đi kèm bước cắt đuôi.
- Top-k giữ một số token cố định, top-p theo tổng xác suất, min-p theo tỉ lệ với token đầu. Ở temperature cao trên mô hình của bài, top-p để lại nhiều đuôi, min-p rất ít; cắt mạnh thì lặp nhiều hơn.
- Repetition penalty phụ thuộc dấu và mức tuyệt đối của logit; frequency và presence penalty là phép trừ.
- Các bước không giao hoán, và mỗi thư viện có thứ tự và mặc định riêng: cùng tham số có thể cho hai phân phối khác nhau.
- Logprob thô đo mô hình; logprob sau xử lý là xác suất của hành động đã lấy mẫu (cần ở mục 9.3, bài 2).
