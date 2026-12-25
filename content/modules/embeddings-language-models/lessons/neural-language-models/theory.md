# Mô hình ngôn ngữ nơ-ron

Bài 1 dựng mô hình ngôn ngữ bằng cách đếm; bài 2 học vector cho từ. Bài này ghép hai ý: một **mô hình ngôn ngữ nơ-ron** tính phân phối token kế tiếp từ embedding của ngữ cảnh, với tham số dùng chung cho mọi ngữ cảnh thay vì một ô đếm cho mỗi ngữ cảnh.

Bài đi theo mô hình MLP của Bengio và cộng sự (2003): kiến trúc và số tham số, embedding như một phép nhân với vector one-hot, chi phí của lớp đầu ra, weight tying. Rồi đo nó với Kneser–Ney của bài 1 trên cùng tập kiểm tra theo byte, và trên một nguồn tổng hợp mà ở đó việc dùng chung tham số tạo khác biệt lớn. Cuối bài là RNN, và lý do attention thay thế nó.

## Mô hình MLP của Bengio và cộng sự (2003)

Mô hình n-gram bậc $n$ là một **bảng tra**: mỗi ngữ cảnh $n - 1$ token có một hàng xác suất riêng, học độc lập với mọi hàng khác. Bengio và cộng sự đề xuất tính hàng đó bằng một hàm có tham số dùng chung. Với ngữ cảnh $c$ token $x_{t-c}, \dots, x_{t-1}$ (ở bài này $c$ là độ dài ngữ cảnh, không phải số đếm $c(\cdot)$ của bài 1):

1. Tra embedding của từng token trong ma trận $E$ cỡ $V \times d$ và nối lại: $\mathbf{e} = [E_{x_{t-c}}; \dots; E_{x_{t-1}}] \in \mathbb{R}^{c\,d}$.
2. Một lớp ẩn: $\mathbf{h} = \tanh(H\mathbf{e} + \mathbf{b}_h)$, $H$ cỡ $d_h \times c\,d$.
3. Lớp đầu ra và softmax: $p(\cdot \mid \text{ngữ cảnh}) = \text{softmax}(U\mathbf{h} + \mathbf{b})$, $U$ cỡ $V \times d_h$.

Bài báo gốc còn có các kết nối thẳng từ $\mathbf{e}$ tới đầu ra (một số hạng tuyến tính của $\mathbf{e}$ cộng thẳng vào logit, không qua lớp ẩn); bài này bỏ chúng. Huấn luyện là MLE như mọi mô hình ngôn ngữ: cực tiểu cross-entropy của token kế tiếp (mục 2.3, bài 2), bằng AdamW trong một vòng lặp như mục 5.3, bài 2.

Hai token giống nhau theo nghĩa phân bố có embedding gần nhau (bài 2), nên ngữ cảnh "rất nhanh" và "rất chậm" cho lớp ẩn gần nhau, và những gì học được từ ngữ cảnh này áp dụng sang ngữ cảnh kia, kể cả khi ngữ cảnh kia **chưa từng xuất hiện**. Mô hình n-gram không làm được điều đó: một ngữ cảnh chưa gặp chỉ có thể lùi về ngữ cảnh ngắn hơn.

**Số tham số.** Với đầu vào ngữ cảnh ngắn hơn $c$ ở đầu văn bản, ta pad bên trái bằng một token BOS (beginning of sequence, mục 7.1, bài 3) riêng, nên $E$ có $V + 1$ hàng. Tổng tham số:

$$(V + 1)\,d \;+\; c\,d\,d_h + d_h \;+\; d_h V + V.$$

Mô hình byte ($V = 256$) với $c = 8$, $d = 32$, $d_h = 256$: $257 \cdot 32 + 8 \cdot 32 \cdot 256 + 256 + 256 \cdot 256 + 256 = 139\,808$ tham số. Kneser–Ney bậc 8 trên cùng tập huấn luyện lưu 1 024 271 mục (bài 1), và bảng đó lớn lên theo dữ liệu; số tham số của MLP thì cố định. Bengio và cộng sự báo perplexity của mô hình n-gram tốt nhất cao hơn mạng của họ khoảng 24 % trên Brown corpus (khoảng 1,2 triệu từ) và 8 % trên AP News (khoảng 14 triệu từ huấn luyện). Mạng tốt nhất trên Brown là mạng đã trộn với một mô hình trigram (perplexity 252, so với 312 của n-gram tốt nhất, một mô hình theo lớp từ), và trộn như vậy luôn giảm perplexity thêm.

:::question mlp-parameters

## Embedding là phép nhân với vector one-hot

Tra hàng $E_{x}$ chính là nhân vector **one-hot** $\mathbf{o}_x$ (một số 1 ở vị trí $x$, còn lại là 0) với ma trận: $E_x = \mathbf{o}_x^\top E$. Lớp embedding vì vậy là một lớp tuyến tính không bias trên đầu vào one-hot, và mọi điều về gradient của lớp tuyến tính áp dụng cho nó: $\partial L/\partial E = \sum_t \mathbf{o}_{x_t}\, \bar{\mathbf{e}}_t^\top$, tức gradient của mỗi lần dùng được cộng vào đúng hàng của token đó, cộng dồn khi một token xuất hiện nhiều lần. Đó là scatter-add của mục 5.1, bài 3, và là cùng phép cộng dồn mà gradient của SGNS cần ở bài 2.

Không ai tính embedding bằng phép nhân thật: với $V = 128\,000$ và $d = 4\,096$, nhân một vector one-hot tốn $2 V d \approx 1{,}05 \times 10^9$ FLOP để lấy ra 4 096 số mà một phép chép bộ nhớ làm được. `nn.Embedding` là phép gather; tương đương one-hot chỉ là công cụ để suy luận về gradient và về weight tying.

:::question one-hot-lookup

## Lớp đầu ra và weight tying

Ngược với lớp embedding, lớp đầu ra **phải** tính đủ: softmax cần logit của cả $V$ token. Chi phí mỗi token là $2\,d_h V$ FLOP, cùng con số $1{,}05 \times 10^9$ với $d_h = 4\,096$ và $V = 128\,000$, gần đúng LM head của Llama 3 8B mà mục 7.1, bài 1 đã tính. Với mô hình byte của bài này, lớp đầu ra ($256 \times 256$) tốn ngang lớp ẩn ($256 \times 256$, vì $c\,d = 8 \cdot 32 = 256$).

Mô hình word2vec tránh cái giá đó bằng negative sampling (bài 2) vì nó chỉ cần vector, không cần xác suất chuẩn hóa; mô hình ngôn ngữ thì cần. Đã có nhiều cách rẻ hơn: hierarchical softmax (Morin và Bengio, 2005) xếp từ vựng thành cây nhị phân để mỗi token chỉ tốn cỡ $\log_2 V$ phép phân loại nhị phân (mã word2vec cũng có tùy chọn này), sampled softmax (Jean và cộng sự, 2015) và adaptive softmax (Grave và cộng sự, 2017). Các LLM ngày nay vẫn tính softmax đầy đủ khi huấn luyện: đó là một phép nhân ma trận dày, hợp với GPU, và cho đúng gradient của cross-entropy.

Mỗi hàng $U_w$ của lớp đầu ra là một vector cho token $w$: logit của $w$ là $U_w^\top \mathbf{h}$, đúng vai trò của vector ngữ cảnh $\mathbf{c}$ trong SGNS. **Weight tying** dùng cùng một ma trận cho cả hai vai: $U = E$ (cần $d_h = d$), nên token được nhập và xuất bằng cùng một vector. Press và Wolf (2017) và Inan và cộng sự (2017) báo rằng trên các mô hình theo từ, ràng buộc này vừa giảm tham số vừa giảm perplexity. Mục 5.3, bài 1 đã đếm phần tiết kiệm trên GPT-2 bản nhỏ (38,6 triệu tham số, 31 % mô hình) và cách PyTorch xử lý một `Parameter` dùng hai chỗ.

Lợi ích đó không tự động. Trên mô hình byte của bài này ($c = 8$, $d = d_h = 64$, huấn luyện như bảng ở phần sau, ba seed 0, 1, 2), bản dùng chung có 49 536 tham số và đạt trung bình 2,51 bit mỗi byte trên tập kiểm tra (2,506 tới 2,512), bản tách rời có 65 920 tham số và đạt 2,34 (2,334 tới 2,345). Phần lớn khoảng cách 0,17 bit đó đến từ khởi tạo, không từ việc dùng chung. `nn.Embedding` khởi tạo $\mathcal{N}(0, 1)$, nên khi nó làm ma trận đầu ra, logit ban đầu có độ lệch chuẩn khoảng 3,7, gấp khoảng 13 lần 0,28 của lớp `nn.Linear` tách rời (hiện tượng mục 5.3, bài 1 đã đo).

Khởi tạo lại embedding của cả hai bản với độ lệch chuẩn $1/\sqrt{d} = 0{,}125$ thì bản dùng chung đạt 2,36 (2,354 tới 2,363), bản tách rời 2,30 (2,295 tới 2,304). Dùng chung vẫn kém, nhưng chỉ 0,06 bit, ở cả ba seed. Vậy khi dùng chung, phải chọn thang khởi tạo cho vai trò lớp đầu ra; và với 256 ký hiệu, ma trận đầu ra nhỏ, nên phần tham số tiết kiệm được không bù được ràng buộc.

Weight tying có ý nghĩa khi $V d$ là phần lớn của mô hình và nhiều token hiếm: lớp đầu ra của chúng nhận gradient ở mọi bước (softmax chạm mọi hàng), còn embedding đầu vào chỉ được cập nhật khi token xuất hiện.

:::question output-flops

:::question tying-effect

## Đo trên cùng tập kiểm tra

So một mô hình nơ-ron với một mô hình đếm chỉ có nghĩa khi mọi thứ trừ mô hình đều giống nhau, đúng các quy tắc của bài 1:

- **Cùng văn bản, cùng cách chia.** Đúng tập huấn luyện (698 614 byte), validation và kiểm tra của bài 1, chia theo file.
- **Cùng đơn vị.** Bits per byte; cả hai mô hình làm việc trên byte, nên không có `<unk>` và không phụ thuộc tokenizer.
- **Cùng tập vị trí.** Mọi byte của tập kiểm tra đều được tính, kể cả các byte đầu văn bản: MLP nhận ngữ cảnh pad bằng BOS, Kneser–Ney dùng ngữ cảnh ngắn hơn.
- **Siêu tham số chọn trên validation**: bậc của Kneser–Ney và hệ số trộn ở cuối bảng; tập kiểm tra chỉ đọc một lần. Các MLP không được tinh chỉnh: mỗi cấu hình chạy một lần với một seed.

Các MLP được huấn luyện bằng AdamW với learning rate $3 \times 10^{-3}$, batch 256, 8 000 bước (khoảng 2,9 epoch; mô hình $c = 1$ chạy 4 000 bước), không dropout, không weight decay. Cột "huấn luyện" đo trên 100 000 vị trí đầu của tập huấn luyện:

| mô hình | tham số | huấn luyện | validation | kiểm tra |
|---|---|---|---|---|
| MLP $c = 1$, $d = 32$, $d_h = 128$ | 45 472 | 3,46 | 3,52 | 3,51 |
| MLP $c = 3$, $d = 32$, $d_h = 256$ | 98 848 | 2,29 | 2,51 | 2,46 |
| MLP $c = 8$, $d = 32$, $d_h = 256$ | 139 808 | 1,97 | 2,35 | 2,28 |
| MLP $c = 16$, $d = 32$, $d_h = 512$ | 402 208 | 1,97 | 2,63 | 2,55 |
| Kneser–Ney bậc 2 / 4 / 8 (bài 1) | | | 3,46 / 2,24 / 1,90 | 3,44 / 2,20 / 1,84 |
| trộn $0{,}3 \cdot$ MLP $c = 8$ + $0{,}7 \cdot$ KN bậc 8 | | | 1,86 | 1,81 |

Ba điều đọc được. Thứ nhất, với một byte ngữ cảnh, MLP (3,51) gần như bằng Kneser–Ney bậc 2 (3,44): với 256 ngữ cảnh và gần 700 000 ví dụ, bảng đếm đã đủ dữ liệu, dùng chung tham số không thêm gì.

Thứ hai, trên kho nhỏ này Kneser–Ney thắng: MLP $c = 8$ đạt 2,28, kém cả Kneser–Ney bậc 4. Mô hình đã quá khớp (1,97 trên tập huấn luyện); $c = 16$ quá khớp nặng hơn, nhưng nó cũng có lớp ẩn gấp đôi, nên không tách được ảnh hưởng của $c$. Với các cấu hình đơn giản này, không điều chuẩn và không dừng sớm, mạng nơ-ron chưa vượt được một mô hình đếm làm trơn tốt trên chưa tới 700 000 byte. Weight decay (mục 2.2, bài 3), dropout (mục 5.3, bài 1) và early stopping (mục 4.1, bài 3) có thể thu hẹp khoảng cách (bài này không đo); Bengio và cộng sự dùng hàng triệu từ, và các LLM hàng nghìn tỉ token.

Thứ ba, trộn hai mô hình, $p = \lambda\, p_\text{MLP} + (1 - \lambda)\, p_\text{KN}$ với $\lambda = 0{,}3$ chọn trên validation trong các giá trị 0; 0,3; 0,5; 0,7; 1, cho 1,81, tốt hơn cả hai. Đó đúng là quan sát của Bengio và cộng sự: hai loại mô hình sai theo những cách khác nhau. Trộn tuyến tính các xác suất cho kết quả vẫn là một phân phối; lấy trung bình log-xác suất thì phải chuẩn hóa lại trên cả $V$ token mới có tổng bằng 1.

:::question mixture-bits

## Khi nào dùng chung tham số thắng

Một nguồn tổng hợp cho thấy điều mà kho nhỏ của Lab che mất. Từ vựng 16 token; với xác suất 0,9, $x_t = (x_{t-1} + x_{t-4}) \bmod 16$, còn lại $x_t$ đều ngẫu nhiên. Entropy rate của nguồn (entropy của token kế tiếp khi biết đủ ngữ cảnh, bài 1) tính được chính xác: token đúng có xác suất $0{,}9 + 0{,}1/16 = 0{,}906$, mỗi token khác $0{,}00625$, cho 0,815 bit mỗi token (phân phối đều là 4 bit). Đo trên 5 000 token validation:

| dữ liệu huấn luyện | KN bậc 2 | KN bậc 3 | KN bậc 5 | MLP $c = 4$ |
|---|---|---|---|---|
| 20 000 token | 4,01 | 4,20 | 3,91 | 1,26 |
| 100 000 token | 4,00 | 4,04 | 2,06 | 0,93 |

Kneser–Ney bậc dưới 5 không thấy $x_{t-4}$, nên không biết gì (khoảng 4 bit). Bậc 5 thấy, nhưng phải gặp đúng ngữ cảnh 4 token: có $16^4 = 65\,536$ ngữ cảnh, nhiều hơn 20 000 token huấn luyện, nên khoảng 73 % ngữ cảnh của tập validation chưa từng gặp; với 100 000 token, khoảng 22 % chưa từng gặp và 55 % gặp không quá một lần (trung bình của 60 lần sinh dữ liệu). MLP ($d = 16$, $d_h = 128$, 3 000 bước, một seed) học rằng chỉ hai vị trí quan trọng và quan hệ giữa chúng là như nhau bất kể hai token ở giữa, nên khái quát sang mọi ngữ cảnh: 1,26 bit với 20 000 token, 0,93 với 100 000, tiến về 0,815.

Văn bản thật có rất nhiều cấu trúc kiểu này (một từ phụ thuộc một từ ở xa, các từ ở giữa thay đổi tùy ý), và đó là lý do mô hình nơ-ron thắng khi dữ liệu đủ lớn.

:::question parameter-sharing

## RNN, và vì sao attention thay thế nó

MLP chỉ nhìn một cửa sổ cố định $c$ token, và tham số của lớp ẩn tăng theo $c$. **Mô hình ngôn ngữ RNN** (Mikolov và cộng sự, 2010) bỏ giới hạn đó bằng một trạng thái ẩn cập nhật qua từng token:

$$\mathbf{h}_t = \tanh(W\mathbf{h}_{t-1} + A\,E_{x_t} + \mathbf{b}), \qquad p(x_{t+1} \mid x_{\le t}) = \text{softmax}(U\mathbf{h}_t + \mathbf{b}_o).$$

Tham số không phụ thuộc độ dài ngữ cảnh, và về nguyên tắc $\mathbf{h}_t$ mang thông tin của mọi token trước đó. Hai vấn đề:

- **Tuần tự theo thời gian.** $\mathbf{h}_t$ cần $\mathbf{h}_{t-1}$, nên một chuỗi $T$ token cần $T$ bước nối tiếp, cả khi huấn luyện: không song song hóa được theo trục thời gian, chỉ theo batch (mục 3.1, bài 2 gặp đúng giới hạn này khi vector hóa một phép đệ quy).
- **Gradient qua nhiều bước.** Backward qua $T$ bước nhân $T$ ma trận Jacobian; tích đó tắt dần hay bùng nổ theo cấp số nhân (vanishing và exploding gradient), nên thông tin ở xa khó học được (mục 5.2, bài 2 phân tích cùng hiện tượng theo chiều sâu). LSTM (Hochreiter và Schmidhuber, 1997) thêm các cổng và một đường cộng cho trạng thái để giảm vấn đề này, và là kiến trúc mô hình ngôn ngữ chủ đạo trước transformer.

Attention (mục 8.3–8.6) đi ngược lại: mỗi vị trí đọc **trực tiếp** mọi vị trí trước nó qua mask nhân quả, nên khi huấn luyện mọi vị trí của chuỗi được tính song song trong vài phép nhân ma trận lớn, và gradient từ token $t$ tới token $t - 1000$ đi qua một bước attention thay vì 1 000 bước đệ quy.

Cái giá chuyển sang suy luận: RNN mang một trạng thái kích thước cố định ($d$ số, với $d = 4\,096$ ở FP16 là 8 KiB mỗi chuỗi, 16 KiB với LSTM vì nó mang thêm trạng thái ô, cell state, cùng cỡ; bất kể ngữ cảnh dài bao nhiêu), còn transformer phải giữ key và value của mọi token trước đó, KV cache tăng tuyến tính theo ngữ cảnh (mục 8.3–8.6, bài 5 tính kích thước của nó). Các mô hình không gian trạng thái như Mamba (Gu và Dao, 2023) là một cố gắng lấy lại trạng thái cố định mà vẫn huấn luyện song song được.

Embedding, lớp đầu ra và loss của bài này đi nguyên vẹn vào transformer: chỉ phần giữa (cách trộn ngữ cảnh) thay đổi. Mục 8.7 ghép chúng thành một GPT nhỏ.

:::question rnn-vs-attention

## Bài tập

Bài tập cài mô hình MLP bằng PyTorch (chỉ CPU): `make_windows` tạo một ví dụ cho **mọi** vị trí với pad BOS bên trái, `one_hot_lookup` viết embedding thành phép nhân để kiểm tra rằng giá trị và gradient trùng với `F.embedding`, `parameter_count` theo công thức ở trên, `MLPLanguageModel` có hoặc không weight tying (với tying, đầu vào và đầu ra dùng đúng một `Parameter`), `train_lm` với bộ sinh riêng cho thứ tự lấy mẫu, và `evaluate_bits` gộp cross-entropy theo ví dụ trong `inference_mode` rồi khôi phục chế độ của mô hình.

Test kiểm tra rằng vòng huấn luyện cho dãy loss và tham số khớp từng bit với một vòng lặp tham chiếu, và không phụ thuộc bộ sinh toàn cục. Chúng huấn luyện trên dữ liệu sinh từ một chuỗi Markov bậc hai đã biết: với hai token ngữ cảnh, mô hình phải tiến gần entropy rate của nguồn; với một token, không mô hình nào xuống dưới được entropy có điều kiện của token khi chỉ biết một token trước (mục 2.3, bài 3), tính chính xác trong test.

:::exercise mlp-language-model

## Tóm tắt

- Bảng n-gram học từng ngữ cảnh riêng; mạng nơ-ron dùng chung tham số nên khái quát được sang ngữ cảnh chưa gặp.
- Lợi thế đó cần đủ dữ liệu: trên kho nhỏ của Lab, MLP không điều chuẩn thua Kneser–Ney bậc 8 (2,28 so với 1,84 bit mỗi byte); trộn hai mô hình thì tốt hơn cả hai.
- Tra embedding là phép chép bộ nhớ, còn lớp đầu ra phải tính đủ $V$ logit. Weight tying cần thang khởi tạo hợp với lớp đầu ra, và có ý nghĩa khi $Vd$ là phần lớn của mô hình.
- RNN giữ trạng thái cố định nhưng chạy tuần tự; attention huấn luyện song song và trả giá bằng KV cache. Mục 8.7 ghép các phần này thành một GPT nhỏ.
