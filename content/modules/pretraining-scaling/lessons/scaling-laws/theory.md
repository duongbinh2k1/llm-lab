# Scaling laws

Bài 2 trả lời một lần huấn luyện tốn bao nhiêu khi đã biết $N$ và $D$. Bài này trả lời câu ngược: với ngân sách $C$, chọn $N$ và $D$ thế nào. Không ai thử được nhiều mô hình 400 tỉ tham số; câu trả lời đến từ hàng trăm lần chạy nhỏ, một luật được khớp trên chúng, và một phép ngoại suy qua bốn hay năm bậc độ lớn. Bài này dựng cả ba phần và đo xem phép ngoại suy đáng tin tới đâu.

Ký hiệu như bài 2: $N$ tham số, $D$ token, $C = 6ND$ FLOP. Loss viết là $\mathcal{L}$ để khỏi trùng với số lớp $L$. Hằng số $B$ trong luật dưới đây là hằng số của bài báo, không phải batch.

## Kaplan: ba luật lũy thừa

Kaplan và cộng sự (2020) huấn luyện các transformer từ 768 tới 1,5 tỉ tham số không tính embedding trên WebText2, và thấy loss trên tập kiểm tra theo lũy thừa của từng đại lượng khi hai đại lượng kia không giới hạn: $\mathcal{L}(N) \propto N^{-0{,}076}$, $\mathcal{L}(D) \propto D^{-0{,}095}$, $\mathcal{L}(C) \propto C^{-0{,}050}$. Kết luận về phân bổ: $N^* \propto C^{0{,}73}$, nghĩa là ngân sách gấp 10 thì mô hình gấp 5,4 và số token chỉ gấp 1,9. GPT-3 (175 tỉ tham số, 300 tỉ token, khoảng 1,7 token mỗi tham số) được chọn kích thước theo hướng đó.

Luật lũy thừa thuần không thể đúng mãi: loss không giảm về 0, vì văn bản có entropy riêng của nó. Mục 2.3, bài 3 đã gọi tên hằng số đó: phần loss không giảm được là entropy của chính phân phối văn bản.

## Chinchilla: một luật hai biến

Hoffmann và cộng sự (2022) huấn luyện hơn 400 mô hình từ 70 triệu tới 16 tỉ tham số trên 5–400 tỉ token và khớp

$$
\mathcal{L}(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},
$$

với $E = 1{,}69$, $A = 406{,}4$, $B = 410{,}7$, $\alpha = 0{,}34$, $\beta = 0{,}28$ (cách tiếp cận 3 của họ). $E$ là entropy không giảm được; $A/N^\alpha$ là phần một mô hình hữu hạn không biểu diễn được dù có vô hạn dữ liệu; $B/D^\beta$ là phần do dữ liệu hữu hạn.

Mục 4.2, bài 3 đọc ba số hạng này là phần nhiễu, phần do sức chứa hữu hạn và phần do số token hữu hạn: một cách đọc gần đúng, trong đó số hạng cuối không phải phương sai theo nghĩa thống kê. Mục 4.1, bài 1 dùng đúng $E$, $A$, $\alpha$ này để cho thấy một luật lũy thừa không có sàn ngoại suy sai thế nào.

## Phân bổ tối ưu bằng phép thế

Cực tiểu hóa $\mathcal{L}(N, D)$ dưới ràng buộc $6ND = C$. Ràng buộc có một biến tự do, nên thế $D = C/(6N)$ là đủ (nhân tử Lagrange cho cùng kết quả và là chủ đề của mục 9.3, bài 3):

$$
\mathcal{L}(N) = E + A N^{-\alpha} + B \left(\frac{6N}{C}\right)^{\beta}, \qquad
\frac{d\mathcal{L}}{dN} = -\alpha A N^{-\alpha-1} + \beta B \left(\frac{6}{C}\right)^{\beta} N^{\beta - 1} = 0.
$$

Nhân hai vế với $N$: $\alpha A N^{-\alpha} = \beta B D^{-\beta}$, tức ở tối ưu, hai số hạng có thể giảm được tỉ lệ $\beta : \alpha$. Giải theo $N$:

$$
N^* = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \quad
D^* = \frac{1}{G}\left(\frac{C}{6}\right)^{\frac{\alpha}{\alpha + \beta}}, \quad
G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}.
$$

Số mũ của $N^*$ là $a = \beta/(\alpha + \beta)$, của $D^*$ là $1 - a$. Với $\alpha = 0{,}34$, $\beta = 0{,}28$: $a = 0{,}28/0{,}62 = 0{,}452$. Theo $\log N$, $\mathcal{L}$ là hằng số cộng hai hàm mũ nên lồi, và tiến tới vô cực ở hai đầu, nên điểm dừng duy nhất này là cực tiểu.

:::question chinchilla-exponent

## Vì sao Kaplan và Chinchilla khác nhau

Ba cách tiếp cận của Chinchilla (cực tiểu của đường loss theo thời gian, các đường isoFLOP, khớp luật trên) cho $a = 0{,}50$, $0{,}49$ và $0{,}46$, so với $0{,}73$ của Kaplan. Một đường isoFLOP nối các mô hình khác kích thước có cùng ngân sách FLOP; cực tiểu của nó cho kích thước tối ưu ở ngân sách đó.

Với ngân sách $10^{21}$ FLOP, họ huấn luyện cả hai lựa chọn: 4,74 tỉ tham số theo Kaplan và 2,80 tỉ theo cách tiếp cận 1, và mô hình nhỏ hơn có loss thấp hơn. Mô hình Chinchilla 70 tỉ trên 1,4 nghìn tỉ token, ngân sách cùng cỡ với Gopher 280 tỉ trên 300 tỉ token, tốt hơn Gopher trên gần như mọi benchmark.

Lý do họ nêu: Kaplan dùng cùng một số token và cùng một lịch learning rate cho mọi lần chạy, nên các lần chạy ngắn bị dừng giữa lịch cosine và bị đánh giá thấp, và phần lớn mô hình của Kaplan nhỏ.

Các bài sau quy nguyên nhân khác đi. Pearce và Song (2024) cho rằng phần lớn chênh lệch đến từ việc đếm tham số không tính embedding, kết hợp với quy mô nhỏ. Porian và cộng sự (2024) tái hiện luật của Kaplan và quy chênh lệch cho chi phí của lớp cuối, độ dài warmup và việc chỉnh optimizer theo quy mô; họ thấy lịch giảm learning rate **không** phải yếu tố quyết định, trái với giả thuyết của Hoffmann. Bài học: số mũ của một scaling law phụ thuộc cách chạy thí nghiệm, không chỉ phụ thuộc mô hình.

:::question kaplan-vs-chinchilla

## Hằng số được làm tròn

Besiroglu và cộng sự (2024) dựng lại dữ liệu từ hình của Chinchilla và thấy ba vấn đề. Thứ nhất, hằng số trong bài báo đã làm tròn; bản đầy đủ là $E = 1{,}6934$, $\alpha = 0{,}3392$, $\beta = 0{,}2849$ ($A$, $B$ như trên), và việc làm tròn dời điểm tối ưu đáng kể. Thứ hai, bộ tối ưu của bản gốc dừng quá sớm; nhóm Chinchilla xác nhận nguyên nhân là họ lấy trung bình giá trị Huber trên các lần chạy thay vì lấy tổng.

Thứ ba, khoảng tin cậy họ báo cho $a$ (0,454–0,455) hẹp tới mức cần khoảng 600 nghìn lần chạy; đó cũng là hệ quả của việc dừng sớm, vì trong bootstrap các tham số gần như không rời điểm khởi đầu.

Khớp lại cho $E = 1{,}8172$, $A = 482{,}01$, $B = 2\,085{,}43$, $\alpha = 0{,}3478$, $\beta = 0{,}3658$, tức $a = 0{,}513$, phù hợp với hai cách tiếp cận kia.

Hệ quả cho phân bổ, tính bằng nghiệm đóng:

| ngân sách | hằng số làm tròn | hằng số đầy đủ | Besiroglu |
|---|---|---|---|
| $5{,}76 \times 10^{23}$ (Gopher) | 32,2 tỉ; 92,6 token/tham số | 40,3 tỉ; 59,1 | 72,3 tỉ; 18,4 |
| $1{,}71 \times 10^{24}$ | 52,6 tỉ; 102,9 | 66,2 tỉ; 64,9 | 126 tỉ; 17,9 |
| $3{,}8 \times 10^{25}$ (Llama 3 405B) | 213 tỉ; 139 | 273 tỉ; 85,1 | 619 tỉ; 16,5 |

Ngân sách của Gopher trong bảng là con số Hoffmann dùng; $6ND$ với 280 tỉ tham số và 300 tỉ token cho $5{,}04 \times 10^{23}$. Ở $1{,}71 \times 10^{24}$, hằng số đầy đủ cho 66,2 tỉ tham số và 4,30 nghìn tỉ token, gần 67 tỉ và 4,1 nghìn tỉ trong bảng A3 của Hoffmann; bản làm tròn cho 52,6 tỉ, nhỏ hơn 21 %. Quy tắc "khoảng 20 token mỗi tham số" mà mọi người nhớ khớp với bản của Besiroglu.

Llama 3 gặp cùng hiện tượng. Họ viết số token tối ưu là $D^*(C) = c\, C^{p}$ (họ gọi hai hằng số là $A$ và $\alpha$, không phải $A$ và $\alpha$ của luật trên). Với $p = 0{,}53$, $c = 0{,}29$ như trong văn bản, $3{,}8 \times 10^{25}$ FLOP cho 10,5 nghìn tỉ token; với $p = 0{,}537$, $c = 0{,}299$ ghi trên hình là 16,3 nghìn tỉ, gần 16,55 nghìn tỉ mà họ công bố.

:::question budget-scaling

## Khớp luật: variable projection

Luật có năm tham số, nhưng với $\alpha$ và $\beta$ cố định nó **tuyến tính** theo $(E, A, B)$: mỗi lần chạy cho một hàng $[1,\ N^{-\alpha},\ D^{-\beta}]$ và giá trị $\mathcal{L}$. Ba hệ số phải không âm, nên đó là bài toán bình phương tối thiểu không âm (NNLS). Với ba cột, NNLS giải chính xác bằng cách thử mọi tập con các cột: bình phương tối thiểu thường trên tập con, giữ những nghiệm không âm, chọn nghiệm có tổng bình phương sai số (SSE) nhỏ nhất.

Lý do là điều kiện KKT, điều kiện tối ưu của bài toán có ràng buộc: ở nghiệm, đạo hàm theo mỗi hệ số dương bằng 0, nên các hệ số dương chính là nghiệm bình phương tối thiểu thường trên tập cột của chúng.

**Variable projection** chiếu ba tham số tuyến tính ra: với mỗi $(\alpha, \beta)$ trên một lưới, giải NNLS và ghi SSE; chọn ô có SSE nhỏ nhất. Không có điểm khởi đầu, không có tối ưu cục bộ trong ba tham số tuyến tính, và kết quả là cực tiểu toàn cục trên lưới. Hoffmann khớp $\log \mathcal{L}$ bằng hàm Huber ($\delta = 10^{-3}$) và L-BFGS (một phương pháp tựa Newton) từ một lưới điểm khởi đầu: bền hơn với điểm ngoại lai, nhưng bản khớp của họ đã dừng sớm như nêu ở trên.

Thí nghiệm: lấy luật của Besiroglu làm luật thật, 5 ngân sách $10^{18}$–$10^{20}$, mỗi ngân sách 7 mô hình từ $N^*/4$ tới $4N^*$ (35 lần chạy, $N$ từ $2{,}0 \times 10^7$ tới $3{,}4 \times 10^9$), nhân loss với nhiễu log-chuẩn độ lệch chuẩn 0,5 %, lưới $\alpha, \beta \in \{0{,}20; 0{,}21; \dots; 0{,}60\}$, rồi dự đoán ở $C = 10^{24}$, bốn bậc độ lớn xa hơn:

| | giá trị thật | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| $E$ | 1,817 | 1,887 | 1,860 | 1,814 |
| $A$ | 482 | 689 | 591 | 498 |
| $B$ | 2 085 | 3 347 | 2 727 | 1 865 |
| $\alpha$, $\beta$ | 0,348; 0,366 | 0,37; 0,39 | 0,36; 0,38 | 0,35; 0,36 |
| $a$ | 0,513 | 0,513 | 0,514 | 0,507 |
| $N^*(10^{24})$ | 95,9 tỉ | 96,2 tỉ | 98,9 tỉ | 88,9 tỉ |
| token/tham số | 18,1 | 18,0 | 17,0 | 21,1 |

## Tính nhận diện và bootstrap

Từng hằng số cách xa giá trị thật ($A$ từ 498 tới 689, $B$ từ 1 865 tới 3 347) mà $a$ và $N^*$ thì gần như đúng. Lý do: trên khoảng $N$ có dữ liệu, tăng $\alpha$ và tăng $A$ cùng lúc cho gần như cùng một đường cong. Trên 200 mẫu bootstrap của seed 0, tương quan giữa $\alpha$ và $\log A$ là 0,999, giữa $\beta$ và $\log B$ là 1,000. Dữ liệu xác định rõ một **thung lũng** dài trong không gian tham số, không xác định một điểm. Đừng đọc ý nghĩa vật lý vào $A$ hay $B$ riêng lẻ; đọc những đại lượng mà thung lũng xác định.

**Bootstrap** (mục 3.3, bài 1) cho độ bất định của chính những đại lượng đó: rút lại 35 lần chạy có hoàn lại, khớp lại, lặp 200 lần, lấy phân vị. Với seed 0, các khoảng bootstrap mức 80 % là: $a$ từ 0,500 tới 0,526, $N^*(10^{24})$ từ 80,8 tới 113,6 tỉ, token mỗi tham số từ 12,9 tới 25,5, loss dự đoán từ 1,965 tới 2,011.

Khoảng của $a$ và của $N^*$ chứa giá trị thật; khoảng của loss thì **không** (giá trị thật 1,960), vì sai số của $E$ đi thẳng vào loss dự đoán: một khoảng mức 80 % vẫn có thể trượt. Cận trên của $N^*$ gấp 1,4 lần cận dưới, dù nhiễu chỉ 0,5 % và dạng của luật là đúng: đó là cái giá của việc ngoại suy bốn bậc độ lớn.

:::question fit-steps

## Ngoại suy

Bỏ hai ngân sách lớn nhất, chỉ khớp trên $10^{18}$–$10^{19}$ (21 lần chạy), cùng ba seed: $N^*(10^{24})$ trong 87,7–116,6 tỉ, token mỗi tham số 12,3–21,7; dùng cả năm ngân sách: 88,9–98,9 tỉ và 17,0–21,1. Với ba seed này, bỏ một bậc độ lớn làm khoảng của $N^*$ rộng gấp gần ba. Llama 3 chạy isoFLOP từ $6 \times 10^{18}$ tới $10^{22}$ FLOP rồi ngoại suy thêm hơn ba bậc tới $3{,}8 \times 10^{25}$; cách đáng tin duy nhất để kiểm một phép ngoại suy như thế là giữ lại vài ngân sách lớn nhất và xem luật khớp trên phần còn lại dự đoán chúng tới đâu.

Hai giới hạn khác không lộ ra trong bất kỳ khoảng tin cậy nào. Luật được khớp cho **một** công thức huấn luyện: đổi dữ liệu, tokenizer, lịch learning rate hay kiến trúc là đổi hằng số. Và loss trên tập kiểm tra không phải năng lực trên tác vụ: hai mô hình cùng loss có thể khác nhau trên benchmark.

:::question identifiability

## Huấn luyện dư cho suy luận

**Huấn luyện dư** (over-training) là huấn luyện một mô hình trên nhiều token hơn mức tối ưu compute. Chinchilla tối ưu **chi phí huấn luyện**. Một mô hình được phục vụ hàng nghìn tỉ token tốn thêm khoảng $2N$ FLOP mỗi token sinh ra (bài 2), nên tổng chi phí là $6 N D_\text{tr} + 2 N D_\text{inf}$, với $D_\text{tr}$ là số token huấn luyện và $D_\text{inf}$ là số token được phục vụ (Sardana và cộng sự, 2024). Với một loss mục tiêu, mô hình nhỏ hơn cần nhiều token hơn để đạt nó, nhưng rẻ hơn mỗi token suy luận.

Ví dụ với hằng số làm tròn của Chinchilla: mô hình 7 tỉ tham số tối ưu compute cần 467,7 tỉ token và đạt loss 2,094. Cùng loss đó, rẻ nhất về tổng FLOP là:

| token suy luận | kích thước | token huấn luyện so với tối ưu compute | tiết kiệm tổng FLOP |
|---|---|---|---|
| $10^{11}$ | 6,34 tỉ | × 1,11 | 0,3 % |
| $10^{12}$ | 4,26 tỉ | × 1,80 | 10,8 % |
| $10^{13}$ | 2,32 tỉ | × 5,36 | 49,1 % |

Llama 3 8B được huấn luyện trên khoảng 15 nghìn tỉ token, khoảng 1 870 token mỗi tham số. Meta ghi rằng tối ưu Chinchilla cho mô hình 8 tỉ là khoảng 200 tỉ token, và hiệu năng vẫn tăng log-tuyến tính tới 15 nghìn tỉ. Sardana và cộng sự huấn luyện tới 10 000 token mỗi tham số với mô hình 150 triệu (tối đa 1 000 với các mô hình lớn hơn) và không thấy loss chững lại. Một mô hình mở có thể sinh nhiều token khi phục vụ hơn hẳn số token huấn luyện nó; "tối ưu" phải tính cả chi phí đó.

:::question overtraining

## Dữ liệu có hạn, muP và emergence

**Dữ liệu có hạn.** Muennighoff và cộng sự (2023) đo giá trị của dữ liệu lặp lại: tới khoảng 4 epoch, loss gần như không khác dữ liệu mới (một mô hình 8,7 tỉ trên 44 tỉ token duy nhất lặp 4 lần chỉ kém 0,5 % so với 178 tỉ token duy nhất).

Theo luật họ khớp, $U$ token duy nhất được xem thêm $R$ lần sau lần đầu có giá trị bằng $U + U R^* \left(1 - e^{-R/R^*}\right)$ token mới, với $R^* = 15{,}4$. Bốn epoch là $R = 3$: đáng 3,73 lần dữ liệu duy nhất; 16 epoch ($R = 15$) đáng 10,6; và dù lặp bao nhiêu cũng không quá $1 + R^* = 16{,}4$ lần.

**muP.** Learning rate tối ưu thay đổi theo chiều rộng, nên một scaling law khớp với siêu tham số sai ở một đầu sẽ cong. muP (Yang và cộng sự, 2022) chỉnh cách khởi tạo và learning rate theo chiều rộng sao cho siêu tham số tối ưu không đổi: họ dò siêu tham số trên một mô hình 40 triệu tham số, chuyển sang GPT-3 6,7 tỉ, vượt kết quả đã công bố (mô hình của họ dùng relative attention, nên phép so không hoàn toàn cùng kiến trúc), với chi phí dò bằng 7 % chi phí tiền huấn luyện.

**Emergence.** Loss giảm trơn, nhưng một số năng lực trông như xuất hiện đột ngột. Schaeffer và cộng sự (2023) thấy hơn 92 % các "năng lực đột ngột" trên BIG-Bench nằm dưới hai thước đo: Multiple Choice Grade và Exact String Match. Một đáp án 10 token đúng nguyên văn cần mọi token đúng: xác suất mỗi token tăng trơn từ 0,8 lên 0,9 làm độ chính xác nhảy từ $0{,}8^{10} = 0{,}107$ lên $0{,}9^{10} = 0{,}349$. Đo bằng thước đo tuyến tính (khoảng cách sửa token) thì đường cong trơn.

:::question scaling-findings

## Những lỗi thường gặp

- **Cùng lịch learning rate cho mọi độ dài chạy.** Lần chạy ngắn bị dừng giữa lịch và có thể trông tệ hơn thật: một yếu tố mà Hoffmann nêu cho Kaplan, dù Porian và cộng sự thấy nó không quyết định.
- **Ngoại suy không kèm khoảng.** Một con số $N^*$ không có khoảng bootstrap không nói gì về độ tin cậy.
- **Đếm $N$ khác nhau giữa luật và mô hình.** Luật khớp trên tham số không tính embedding thì không áp được cho $N$ tính cả embedding.

## Bài tập

`scaling.py` có sẵn các dataclass `ScalingParams` (có kiểm tra), `ScalingFit`, `Allocation` và các hàm kiểm tra đầu vào. Cần viết:

- `predict_loss` và `optimal_allocation` (nghiệm đóng).
- `nnls` chính xác bằng liệt kê tập con, `fit_given_exponents`, và `fit_scaling_law` trên lưới.
- `bootstrap_fits` và `percentile_interval`.
- `tokens_for_loss` và `cheapest_model` khi chi phí suy luận được tính.

Test kiểm tra luật và phép broadcast, rằng phân bổ tiêu đúng ngân sách, khớp cực tiểu số và có đúng số mũ, rằng hằng số đầy đủ cho lại bảng A3 của Chinchilla, NNLS so với SciPy và điều kiện KKT, rằng khớp trên dữ liệu không nhiễu tìm lại đúng tham số đã sinh dữ liệu, khớp lưới là cực tiểu vét cạn với đúng thứ tự duyệt và quy tắc hòa, thủ tục bootstrap, khoảng phân vị, rằng mô hình rẻ nhất khớp vét cạn và nhỏ dần khi suy luận tăng, các trường hợp `ValueError`, và rằng không hàm nào sửa dữ liệu vào.

:::exercise fit-scaling-law

## Tóm tắt

- Với ngân sách $6ND = C$, luật Chinchilla cho $N^* \propto C^{\beta/(\alpha+\beta)}$. Số mũ phụ thuộc cách chạy thí nghiệm, và làm tròn hằng số đã dời điểm tối ưu đáng kể.
- Cố định $\alpha$, $\beta$ thì luật tuyến tính theo $E$, $A$, $B$, nên không cần điểm khởi đầu.
- Từng hằng số riêng lẻ khó xác định, còn số mũ phân bổ và $N^*$ ổn định hơn. Báo chúng kèm khoảng bootstrap, và thử phép ngoại suy bằng cách giữ lại vài ngân sách lớn nhất.
- Luật chỉ đúng cho một công thức huấn luyện, và loss không thay được năng lực trên tác vụ.
- Tối ưu compute chỉ tính chi phí huấn luyện; mô hình phục vụ nhiều token nên nhỏ hơn và học lâu hơn.
