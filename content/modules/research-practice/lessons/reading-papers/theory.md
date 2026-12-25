# Đọc bài báo: số liệu có ủng hộ phát biểu không

Đọc một bài báo để dùng nó là trả lời hai câu hỏi. Thứ nhất, những con số in trong bài có thật sự ủng hộ phát biểu của nó không. Thứ hai, muốn dựng lại kết quả thì phải làm chính xác những gì, và bài báo bỏ trống chỗ nào.

Bài này biến hai câu hỏi đó thành một quy trình làm được bằng tay, rồi làm trọn trên hai bài báo thật: speculative sampling của Chen và cộng sự (arXiv 2302.01318v1), mà mục 20.1, bài 1 đã dẫn số đo, và các biến thể GLU của Shazeer (arXiv 2002.05202v1), mà mục 5.2, bài 1 dùng cho SwiGLU.

Quy trình có bảy bước, mỗi bước là một mục dưới đây. Kết quả cuối cùng là một bảng đặc tả: điều bài báo cho, điều bài báo thiếu, và điều ta phải tự quyết.

## Từ tóm tắt tới bảng phát biểu

Tóm tắt của 2302.01318 nói speculative sampling (SpS) tăng tốc 2–2,5 lần so với sinh tự hồi quy thường (ArS) khi lấy mẫu từ Chinchilla 70B trong một cấu hình phân tán, mà không làm giảm chất lượng mẫu và không sửa mô hình. Câu này chứa hai phát biểu, và mỗi phát biểu chỉ kiểm tra được khi đã tách thành năm phần:

| Phần | Phát biểu 1: tốc độ | Phát biểu 2: chất lượng |
|---|---|---|
| Nói gì | nhanh hơn 2–2,5 lần | không giảm chất lượng mẫu |
| So với gì | ArS trên cùng mô hình đích | ArS trên cùng mô hình đích |
| Đại lượng và đơn vị | thời gian trung bình mỗi token, ms | ROUGE-2 (XSum), tỉ lệ đạt (HumanEval) |
| Điều kiện | 16 TPU v4, batch 1, $K = 4$, mô hình nháp 4B | như bên trái, nucleus hoặc greedy |
| Bằng chứng | Bảng 1, Hình 1 | Bảng 1, và Định lý 1 (chứng minh) |

Ở đây $K$ là số bản nháp mỗi vòng (một bước ở mục 20.1). Bảng này làm lộ ra ba điều:

- **Điều kiện "batch 1" giới hạn phát biểu.** Mục 20.1, bài 1 đã đo rằng bước kiểm tra đắt dần khi batch tăng, nên 2–2,5 lần không phải con số của một server phục vụ nhiều request cùng lúc.
- **Phát biểu về chất lượng có hai loại bằng chứng khác hẳn nhau**: một định lý, đúng với mọi tác vụ nếu giả thiết của nó đúng, và một bảng đo trên hai tác vụ.
- **"Mỗi token" là trung bình, nhưng không rõ qua cái gì**: qua các vòng, các chuỗi hay các token. Bài báo viết rằng thời gian mỗi vòng đo từ profile của TPU và số token mỗi vòng được ghi lại, không nói lấy trung bình thế nào.

:::question claim-parts

## Một con số in ra là một khoảng

Bảng 1 in thời gian ArS là 14,1 ms mỗi token, SpS trên XSum với nucleus là 7,52 ms, và mức tăng tốc là 1,92×. Ba con số này không độc lập **nếu** mức tăng tốc là tỉ số của hai thời gian in ra, cách đọc tự nhiên nhất; bài báo không viết công thức của nó. Mỗi con số đã được làm tròn ở chữ số cuối, nên giá trị thật nằm trong nửa đơn vị quanh số in, gồm cả hai đầu:

$$14{,}1 \mapsto [14{,}05;\ 14{,}15], \qquad 7{,}52 \mapsto [7{,}515;\ 7{,}525], \qquad 1{,}92 \mapsto [1{,}915;\ 1{,}925].$$

Tỉ số của hai khoảng dương có đầu dưới là đầu dưới của tử chia đầu trên của mẫu, và ngược lại: $14{,}05/7{,}525 = 1{,}867$ và $14{,}15/7{,}515 = 1{,}883$. Vậy hai thời gian in ra chỉ cho phép mức tăng tốc trong $[1{,}867;\ 1{,}883]$, và khoảng này không chạm $[1{,}915;\ 1{,}925]$. Không có cách làm tròn nào làm ba ô này cùng khớp: chúng **mâu thuẫn nếu** mức tăng tốc là tỉ số của hai thời gian. Làm lại với hai dòng kia:

| Dòng | Thời gian | Tỉ số suy ra | Mức tăng tốc in ra | Kết luận |
|---|---|---|---|---|
| XSum, nucleus | 7,52 ms | 1,867–1,883 | 1,92 | mâu thuẫn |
| XSum, greedy | 7,00 ms | 2,006–2,023 | 2,01 | khớp |
| HumanEval, nucleus | 5,73 ms | 2,450–2,472 | 2,46 | khớp |

Trước khi nói có ô sai, phải kể các cách đọc khác. Bài báo chỉ viết rằng mức tăng tốc trung bình được tính từ số token ghi lại ở mỗi vòng. Nếu baseline gần như không đổi, trung bình của các tỉ số theo từng chuỗi lớn hơn tỉ số của hai trung bình, đúng chiều của chênh lệch. Cũng có thể dòng đầu dùng một lần đo baseline khác: $1{,}92 \times 7{,}52 = 14{,}4$ ms.

Hai dòng kia nghiêng về cách đọc tỉ số. Hình 1 trái vẽ độ lệch chuẩn khoảng 140 ms quanh 733 ms cho HumanEval; theo xấp xỉ bậc hai, trung bình của các tỉ số khi đó lớn hơn tỉ số khoảng $(140/733)^2 = 3{,}6$ %, tức khoảng 2,55 thay cho 2,46 đã in. Điều được phép viết: dòng XSum nucleus không nhất quán với cách tính mà hai dòng kia ủng hộ.

Ba chi tiết hay bị làm sai. Thứ nhất, "7,00" và "7" là hai khoảng khác nhau, $[6{,}995;\ 7{,}005]$ và $[6{,}5;\ 7{,}5]$: số chữ số in ra là thông tin, nên phải đọc chuỗi ký tự chứ không đọc giá trị. Thứ hai, so bằng số thực dấu phẩy động có thể biến một trường hợp vừa chạm thành mâu thuẫn hay ngược lại; bài tập dùng phân số chính xác. Thứ ba, khi tử số có thể âm hay bằng 0, phải tính cả bốn thương của một đầu tử với một đầu mẫu, rồi lấy số nhỏ nhất và số lớn nhất.

Độ chính xác của phát biểu quyết định cái gì bác được nó: tóm tắt viết "2–2,5", và số nguyên 2 là khoảng $[1{,}5;\ 2{,}5]$, nên 1,92 không mâu thuẫn với tóm tắt. Khi chép một kết quả, chép số trong bảng, không chép số trong tóm tắt.

:::question ratio-interval

## Ô nào lạc: đối chiếu từ nhiều nguồn

Mâu thuẫn chỉ nói rằng có ô lệch, không nói ô nào. Để khoanh vùng, ta tìm thêm những cách khác để ước lượng **cùng một đại lượng**: thời gian mỗi token của SpS trên XSum với nucleus.

1. Từ ô thời gian: $[7{,}515;\ 7{,}525]$ ms.
2. Từ ô tăng tốc và thời gian ArS: $14{,}1/1{,}92$, tức $[7{,}30;\ 7{,}39]$ ms.
3. Từ Hình 1 trái: ở $K = 4$, đường XSum chỉ khoảng 943 ms cho 128 token. Với sai số đọc 5 ms: $[7{,}32;\ 7{,}41]$ ms.
4. Từ Hình 1 giữa và phải: một vòng ở $K = 4$ mất khoảng 22,8 ms, và số token được nhận chia cho $K + 1$, tức $Y/(K + 1)$ của mục 20.1 chứ không phải tỉ lệ nhận $a$, khoảng 0,618. Mỗi vòng cho $5 \times 0{,}618 = 3{,}09$ token, nên mỗi token mất $22{,}8/3{,}09 = 7{,}38$ ms; với sai số đọc 0,15 ms và 0,003, $[7{,}29;\ 7{,}46]$ ms.

Ba ước lượng sau có chung đoạn 7,33–7,39 ms, và ô 7,52 không chạm ước lượng nào trong ba. Bỏ ô 7,52 ra thì phần còn lại khớp nhau; bỏ bất kỳ ô nào khác thì không. Đó là định nghĩa **ô đáng ngờ** trong bài tập: một ước lượng mà khi bỏ đi, các ước lượng còn lại có điểm chung. Khi bỏ một ô vẫn chưa đủ, mọi ô đều đáng ngờ, và ta cần thêm nguồn.

Hai điều phải giữ khi viết kết luận này. Một: phép đối chiếu cho biết ô nào không khớp, không cho biết vì sao (lỗi chép, một lần chạy khác, một cách tính khác), và bài báo không giải thích. Ba ước lượng khớp nhau cũng không phải ba phiếu độc lập: chúng có thể cùng được tính từ thời gian vòng và số token mỗi vòng của một lần chạy. Hai: nguồn 3 và 4 là số đọc từ hình, chỉ dùng để khoanh vùng, không dùng làm số thay thế.

Làm lại cho HumanEval: Hình 1 trái cho khoảng 733 ms với 128 token, tức 5,73 ms mỗi token, và với tỉ số đó bằng 0,796, cách thứ tư cho $22{,}8/(5 \times 0{,}796) = 5{,}73$ ms; dòng này khớp. Hình 1 còn cho thấy XSum với nucleus nhanh nhất ở $K = 3$ (khoảng 934 ms), còn Bảng 1 dùng $K = 4$: không phải mâu thuẫn, mà là một điều kiện cần ghi vào bảng phát biểu.

:::question odd-cell

## Mẫu số đằng sau một tỉ lệ phần trăm

HumanEval có 164 bài (Chen và cộng sự 2021, bài báo giới thiệu tập này). Bảng 1 in 45,1 % cho ArS và 47,0 % cho SpS; phần mô tả nói tác vụ sinh 16 400 mẫu, tức 100 mẫu mỗi bài. Một tỉ lệ in ra với một chữ số thập phân là một khoảng, và nếu mẫu số là 164 thì chỉ những số đếm $k$ có $100k/164$ nằm trong khoảng đó mới có thể:

- 45,1 % là $[45{,}05;\ 45{,}15]$: chỉ $k = 74$ ($45{,}12$ %).
- 47,0 % là $[46{,}95;\ 47{,}05]$: chỉ $k = 77$ ($46{,}951$ %, hơn mép dưới khoảng $0{,}001$ điểm; làm tròn thành 46,95 trước khi so thì không biết nó nằm trong khoảng hay đúng ở mép).

Đây là kiểm tra độ hạt (granularity), có ích vì phần lớn các tỉ lệ không qua được. Hai phân số liên tiếp $k/164$ cách nhau 0,61 điểm, nên một tỉ lệ một chữ số thập phân chọn ngẫu nhiên chỉ khớp với một số đếm nào đó với xác suất 16,4 %. Xác suất cả hai cùng khớp do tình cờ là khoảng 2,7 %. Trong mọi mẫu số từ 100 tới 200, chỉ 164 cho phép cả hai con số. Vậy hai tỉ lệ này trông như số bài đạt trên 164 bài.

Nhưng bài báo không viết tỉ lệ được tính thế nào. **pass@$k$** của HumanEval (mục 4.2, bài 2) coi một bài là đạt nếu có ít nhất một trong $k$ mẫu qua test; với đúng 100 mẫu mỗi bài, pass@100 là một số bài trên 164. Cách đọc còn lại là **pass@1**, tỉ lệ mẫu đạt trên cả 16 400 mẫu; mẫu số đó khớp với mọi tỉ lệ một chữ số thập phân, nên kiểm tra độ hạt không loại được nó. Hai cách đọc dẫn tới hai kết luận ngược nhau.

**Cách đọc A, pass@100: 74 và 77 trên 164 bài.** Hai phương pháp chạy trên cùng bài, nên phép so phù hợp là McNemar chính xác của mục 3.3, bài 2, chỉ dùng các bài bất đồng. Bảng không in số bài bất đồng, nhưng hai tổng số giới hạn nó. Gọi $m$ là số bài chỉ ArS đạt; khi đó số bài chỉ SpS đạt là $m + 3$, và $m$ đi từ 0 (mọi bài ArS đạt thì SpS cũng đạt) tới 74.

Trên cả dải đó, p-value đi từ 0,25 (khi $m = 0$, ba bài bất đồng cùng nghiêng về SpS) tới 0,871: không bao giờ dưới 0,05. Bảng phù hợp với "cùng phân phối", nhưng một phép thử 164 bài cũng gần như không thấy được một khác biệt vài điểm.

**Cách đọc B, pass@1: trung bình trên 16 400 mẫu.** Khi đó 45,1 % là 7 389–7 404 mẫu đạt và 47,0 % là 7 700–7 716, cách nhau ít nhất 1,80 điểm. Nếu hai phương pháp cùng phân phối, mỗi bài có cùng xác suất đạt ở hai **nhánh** (mỗi phương pháp trong một phép so là một nhánh), và sai số chuẩn của hiệu không vượt $\sqrt{2 \cdot 0{,}46 \cdot 0{,}54/16\,400} = 0{,}55$ điểm (tính trên hiệu của từng bài, theo quy tắc cụm của mục 4.2, bài 2, chỉ làm nó nhỏ đi, vì các hiệu đó có kỳ vọng 0). Hiệu là ít nhất 3,27 lần sai số chuẩn, p-value khoảng 0,001: bảng sẽ **mâu thuẫn** với "cùng phân phối".

Bằng chứng nghiêng hẳn về A. Cả hai ô qua kiểm tra độ hạt, điều tình cờ chỉ xảy ra với xác suất 2,7 %. Bảng 1 ghi "100 Shot", và 16 400 = 164 × 100 đúng là số mẫu pass@100 cần. Còn 45 % ở pass@1 sẽ cao hơn nhiều so với Codex 12B, mô hình chuyên code trong bài báo giới thiệu HumanEval: 28,8 % ở pass@1, 72,3 % ở pass@100 (lý do này yếu hơn, vì hai mô hình khác nhau).

Vậy không được viết rằng Bảng 1 mâu thuẫn với "cùng phân phối". Điều được phép viết: bài báo không nói định nghĩa, một ô "thiếu" trong bảng đặc tả; theo cách đọc mà bằng chứng ủng hộ, cột HumanEval khớp với "cùng phân phối" nhưng là một phép thử thô. Bốn ô XSum (ROUGE-2 0,112 và 0,114 với nucleus, 0,157 và 0,156 với greedy, trên 11 305 chuỗi) không kèm độ phân tán nên không tính được khoảng. Phát biểu "không mất mát" vì thế dựa trước hết vào Định lý 1, mà mục 2.3, bài 4 đã chứng minh.

:::question grim-count

:::question denominator

## Đặt kết quả cạnh một cận dưới

Một mức tăng tốc là tỉ số với một baseline, nên phải biết baseline tốt tới đâu. Mục 14, bài 3 đã cho cận dưới của thời gian một bước decode: đọc toàn bộ trọng số một lần, $S/W$, với $S$ là số byte trọng số đọc trong một bước và $W$ là băng thông bộ nhớ. Với Chinchilla 70B, giả định 2 byte mỗi tham số (bài báo không nói), $S = 140$ GB. Trang thông số TPU v4 của Google Cloud ghi 1 200 GB/s mỗi chip, nên 16 chip cho $W = 19{,}2$ TB/s và

$$\frac{S}{W} = \frac{140 \text{ GB}}{19{,}2 \text{ TB/s}} = 7{,}29 \text{ ms}.$$

$S$ ở đây là số làm tròn, nên theo cách gọi của mục 14, bài 3, 7,29 ms là một ước lượng của cận. Giả định 2 byte kiểm tra được bằng chính bài báo: với 1 byte, cận là 3,65 ms và không dòng nào nhanh hơn nó, trái với câu của bài báo rằng hai dòng đã vượt giới hạn băng thông; với 4 byte, cận là 14,6 ms, chậm hơn cả baseline đã đo. Đặt các dòng của Bảng 1 cạnh cận:

- **Baseline ArS, 14,1 ms, gấp 1,9 lần cận.** Gần một nửa thời gian của nó nằm ngoài lần đọc trọng số (chẳng hạn giao tiếp giữa 16 chip). Một tối ưu khác nhắm vào phần đó cũng có thể cho "gần 2 lần" so với cùng baseline.
- **XSum greedy, 7,00 ms, và HumanEval, 5,73 ms, nhanh hơn cận**, đúng như bài báo viết. Sinh tự hồi quy không làm được điều đó; speculative decoding làm được vì một lần đọc trọng số cho ra nhiều hơn một token.
- **XSum nucleus, 7,52 ms, chậm hơn cận**, khớp với việc bài báo không kể dòng này.

Quy tắc chung: trước khi tin một mức tăng tốc, tính một cận vật lý bằng số byte hay FLOP của mục 14, rồi hỏi baseline cách cận đó bao xa và vì sao.

## Ablation: chỉ đọc những cặp khác nhau đúng một yếu tố

Bảng 1 của 2002.05202 so tám biến thể của lớp FFN trong T5 base, ở cùng số tham số và cùng lượng tính: lớp có hai ma trận dùng $d_{ff} = 3072$, lớp có cổng (ba ma trận) dùng $d_{ff} = 2048$. Số đo là log-perplexity (tức cross-entropy, mục 2.3, bài 3) trên một shard held-out của C4; thấp là tốt.

Cột 65 536 bước có thêm một số trong ngoặc mà bài báo không chú thích; nó chỉ nói đã huấn luyện bốn mô hình mỗi biến thể ở số bước này để đo dao động giữa các lần chạy. Ta đọc hai số là trung bình và **độ lệch chuẩn** của bốn lần chạy: cách đọc thông thường, nhưng vẫn là một giả định. Cột 524 288 bước có một lần chạy mỗi biến thể.

| Biến thể | Cổng | Hàm kích hoạt | 65 536 bước (độ lệch chuẩn) |
|---|---|---|---|
| FFN ReLU | không | ReLU | 1,997 (0,005) |
| FFN GELU | không | GELU | 1,983 (0,005) |
| FFN Swish | không | Swish (SiLU ở mục 5.2) | 1,994 (0,003) |
| GLU | có | sigmoid | 1,982 (0,006) |
| Bilinear | có | không có | 1,960 (0,005) |
| GEGLU | có | GELU | 1,942 (0,004) |
| SwiGLU | có | Swish | 1,944 (0,010) |
| ReGLU | có | ReLU | 1,953 (0,003) |

SwiGLU tốt hơn FFN ReLU 0,053. Nhưng hai dòng đó khác nhau **hai** yếu tố, cổng và hàm kích hoạt, nên 0,053 không nói yếu tố nào làm việc. Tách ra, mỗi dòng là một tổ hợp mức của các yếu tố, và một tác dụng chỉ được cô lập bởi hai dòng giống nhau ở mọi yếu tố trừ một:

- Thêm cổng, giữ hàm kích hoạt: $-0{,}044$ (ReLU), $-0{,}041$ (GELU), $-0{,}050$ (Swish).
- Đổi ReLU sang Swish, phần cổng giữ nguyên: $-0{,}003$ khi không có cổng, $-0{,}009$ khi có.
- Đổi ReLU sang GELU, phần cổng giữ nguyên: $-0{,}014$ khi không có cổng, $-0{,}011$ khi có.

Sigmoid và "không có" chỉ xuất hiện cùng cổng, nên bảng không cô lập được tác dụng của cổng với hai hàm đó. Hai cách đi từ FFN ReLU tới SwiGLU cho hai cách chia, $0{,}044 + 0{,}009$ và $0{,}003 + 0{,}050$; chênh 0,006 là tương tác giữa hai yếu tố. Nó là tổng có dấu của bốn trung bình, nên sai số chuẩn tính từ các độ lệch chuẩn là $\sqrt{(0{,}005^2 + 0{,}003^2 + 0{,}003^2 + 0{,}010^2)/4} = 0{,}006$, bằng chính nó: bảng không cho biết tương tác có thật không.

Kết luận đọc được: theo cả hai cách chia, phần lớn của 0,053 đến từ cổng, và đổi ReLU sang Swish đóng góp ít hơn một phần năm; nhưng hàm kích hoạt không phải lúc nào cũng nhỏ, như hai dòng GELU cho thấy.

Mỗi tác dụng cũng là một khoảng $\pm 0{,}001$ quanh hiệu in ra, nhưng ở đây làm tròn là nguồn bất định **nhỏ nhất**: với độ lệch chuẩn 0,003–0,010 và bốn lần chạy, một tác dụng 0,003 có thể chỉ là nhiễu (bài 2 tính các khoảng tin cậy). Bài báo cũng nói nó không giải thích vì sao các kiến trúc này tốt hơn; ta đọc nó như một phát biểu đo đạc.

:::question ablation-pair

## Từ bài báo tới bảng đặc tả

Muốn dựng lại một kết quả, mỗi chi tiết của thí nghiệm rơi vào một trong ba cột: bài báo **cho**, bài báo **thiếu**, hoặc ta **quyết** vì không thể làm giống (máy nhỏ hơn, dữ liệu không có). Với kết quả GLU và thí nghiệm nhỏ mà bài 2 sẽ chạy:

| Chi tiết | Bài báo | Thí nghiệm của bài 2 |
|---|---|---|
| FFN, tỉ lệ $d_{ff}$ 3:2, không bias | cho | giữ: $d_{ff}$ là 256 và 171, cả mô hình có 135 808 và 135 936 tham số |
| Mô hình | cho: T5 base, 12 + 12 lớp, $d_\text{model} = 768$ | quyết: GPT theo byte, 2 lớp, $d_\text{model} = 64$ |
| Tác vụ và số đo | cho: span corruption (bài báo gọi là span filling; mục 8.9, bài 2) trên C4, log-perplexity | quyết: dự đoán byte tiếp theo, nat mỗi byte |
| Optimizer và lịch LR | cho: Adafactor, inverse-sqrt, giảm tuyến tính 10 % cuối | quyết: AdamW, warmup rồi cosine |
| LR riêng cho từng biến thể | thiếu: một lịch chung, không nói có chỉnh riêng | quyết: chỉnh riêng cho từng nhánh |
| Seed, thứ tự dữ liệu, shard held-out | thiếu | quyết: ghi ra trước khi chạy |
| Số lần chạy | cho: 4 ở 65 536 bước, 1 ở 524 288 | quyết ở bài 2, từ độ lệch chuẩn |
| Số trong ngoặc: độ lệch chuẩn hay sai số chuẩn | thiếu | đọc là độ lệch chuẩn, và thử cả cách đọc kia |

Ba quy tắc cho bảng này. Ghi nó **trước** lần chạy đầu tiên, vì một chi tiết quyết sau khi thấy kết quả là thêm một cơ hội chọn kết quả đẹp (mục 12.1, bài 1 đo độ lạc quan đó). Mỗi dòng "quyết" là một chỗ mà một lần tái lập thất bại có thể là lỗi của ta chứ không phải của bài báo, nên báo cáo phải liệt kê chúng. Và mỗi dòng "thiếu" là một câu hỏi có thể gửi tác giả, hoặc một biến thể phải thử cả hai cách.

Cùng quy trình áp dụng cho bảng tốc độ của các engine phục vụ LLM: một bảng thông lượng không in batch, độ dài prompt, độ dài đầu ra và phần cứng thì thiếu dòng "điều kiện".

:::question spec-gaps

## Bài tập

Viết `claim_checker.py` bằng thư viện chuẩn và phân số chính xác: khoảng của một số in ra, thương của hai khoảng, phần chung; các dòng có mức tăng tốc mâu thuẫn với thời gian; ước lượng đáng ngờ trong nhiều ước lượng của cùng một đại lượng; các số đếm có thể đằng sau một tỉ lệ; McNemar chính xác và dải p-value mà hai tổng số cho phép; và các tác dụng cô lập được trong một bảng ablation.

Test kiểm tra khoảng của "7", "7.00" và số âm; thương khi tử số âm hay chứa 0 và khi mẫu số không dương; hai khoảng chỉ chạm nhau; ba dòng của Bảng 1 và các trường hợp vừa chạm mép; ước lượng đáng ngờ khi một, khi không, và khi mọi ước lượng đều đáng ngờ; số đếm ở mép 0 và mép tổng; McNemar so với tính tay và giá trị chặn ở 1; dải p-value so với thử hết mọi mức chồng lấn; bảng GLU, bảng thiếu cặp, bảng có hai nhánh trùng cấu hình; và không hàm nào sửa đối số.

:::exercise claim-checker

## Tóm tắt

- Tách mỗi phát biểu thành năm phần: nói gì, so với gì, đại lượng và đơn vị, điều kiện, bằng chứng; một định lý và một phép đo trên hai tác vụ là hai loại bằng chứng khác nhau.
- Một con số in ra là một khoảng nửa đơn vị quanh chữ số cuối. Ba ô không cách làm tròn nào làm cùng khớp chỉ mâu thuẫn nếu quan hệ ta giả định là đúng: kể các cách đọc khác, rồi đối chiếu nhiều ước lượng của cùng một đại lượng để biết ô nào lạc, không phải vì sao.
- Tìm mẫu số đằng sau mỗi tỉ lệ: 45,1 % và 47,0 % là "khớp" trên 164 bài, cách đọc mà bằng chứng ủng hộ, và sẽ là "bác bỏ" trên 16 400 mẫu.
- Đặt thời gian cạnh cận dưới $S/W$ của mục 14, bài 3; trong ablation, chỉ đọc những cặp khác nhau đúng một yếu tố, và so tương tác với sai số chuẩn của nó.
- Kết thúc bằng bảng cho / thiếu / quyết, ghi trước khi chạy; bài 2 dùng nó cho kết quả GLU, bài 3 dùng cùng cách đọc cho một issue.
