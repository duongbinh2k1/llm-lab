# Đánh giá RAG

Hệ thống RAG của bạn trả lời đúng 66 % bộ câu hỏi. Nên sửa cách cắt, bộ truy hồi, prompt hay mô hình? Bài này tách con số đó để chỉ ra chỗ hỏng, rồi xét chính nó: nếu do một mô hình khác chấm thì nó sai bao nhiêu?

Nhiễu, vị trí và mâu thuẫn được đo trên một GPT nhỏ do ta huấn luyện, bên cạnh kết quả của các bài báo trên mô hình thật.

## Chạy cùng mô hình với ba context

Giữ nguyên mô hình sinh và câu hỏi, chỉ đổi context:

- **Context truy hồi**, như hệ thống thật: độ chính xác $A_r$.
- **Context có bằng chứng** (gold), như trên nhưng bảo đảm có đoạn chứa đáp án (**đoạn đúng**): $A_g$.
- **Không context** (closed-book), chỉ có trí nhớ: $A_0$.

$$1 = \underbrace{A_r}_{\text{đúng}} + \underbrace{(A_g - A_r)}_{\text{mất do truy hồi}} + \underbrace{(1-A_g)}_{\text{mất do sinh}}.$$

$1 - A_g$ còn lại ngay cả khi luôn có bằng chứng. Nó gồm cả lỗi do đoạn gây nhiễu, mà một bộ truy hồi chính xác hơn vẫn giảm được; chạy thêm với **chỉ** đoạn đúng để tách hai phần. Nếu $A_0$ đã gần $A_r$ thì bộ câu hỏi không đo được RAG.

Với tỉ lệ $h$ câu mà truy hồi **trúng** (context có bằng chứng):

$$A_r = h \cdot A_{\text{trúng}} + (1-h)\, A_{\text{trượt}}.$$

$A_{\text{trượt}}$ không phải 0: mô hình có thể nhớ đáp án, hoặc đoán.

:::question miss-accuracy

### Mô hình thí nghiệm

Mỗi đoạn: `<nhãn nguồn> thực thể quan hệ giá trị`, bốn token. Câu hỏi là một cặp (thực thể, quan hệ); câu trả lời là giá trị rồi nhãn của đoạn được dẫn, hoặc `NONE` (từ chối).

- 64 thực thể **đã nhớ**: giá trị cố định, được hỏi cả khi không có context, nên mô hình thuộc lòng.
- 96 thực thể **mới**: giá trị rút lại mỗi lần. Phải đọc context.

Mô hình là một decoder hai lớp, 128 chiều, 0,47 triệu tham số, có thêm một lớp trộn embedding của ba token liền trước. Nó được huấn luyện 1 500 bước, với 1–16 đoạn mỗi context; 16 % câu hỏi có context không chứa đáp án, với đích là `NONE`. Đó là **bản gốc**; mỗi bản khác chỉ đổi một thứ. Learning rate và số bước được chọn trên bản gốc. Mọi số là trung bình của 5 seed, 2 000 câu hỏi mỗi ô mỗi seed; trong ngoặc là seed thấp nhất và cao nhất, bỏ đi khi chúng chênh không quá 0,03.

Truy hồi được giả lập: với xác suất 0,8, đoạn chứa đáp án nằm trong 8 đoạn. So bản gốc với bản **luôn có đáp án**: lúc huấn luyện, context nào của nó cũng chứa đáp án. Nó vẫn học `NONE` cho thực thể mới khi **không** có context; điều nó chưa thấy là một context không giúp được gì.

| Bản | Câu hỏi về | $A_r$ | $A_g$ | $A_0$ | Mất do truy hồi | Mất do sinh |
|---|---|---|---|---|---|---|
| Gốc | thực thể đã nhớ | 0,797 | 1,000 | 1,000 | 0,203 | 0,000 |
| Gốc | thực thể mới | 0,796 | 0,999 | 0,000 | 0,203 | 0,001 |
| Luôn có đáp án | thực thể đã nhớ | 0,999 | 1,000 | 1,000 | 0,001 | 0,000 |
| Luôn có đáp án | thực thể mới | 0,798 | 0,995 | 0,000 | 0,197 | 0,005 |

Dòng ba là cái bẫy: truy hồi trượt 20 % số câu mà "mất do truy hồi" gần 0, vì trí nhớ lấp chỗ trống. Dòng một thì ngược lại: có context thì mô hình lại **kém** đi, vì nó được dạy từ chối khi các đoạn không có đáp án, kể cả điều nó nhớ.

## Đúng khác với có căn cứ

Câu trả lời **đúng** khi khớp với sự thật. Nó **có căn cứ** (faithful, supported) khi suy ra được từ các đoạn đã đưa. Không điều nào kéo theo điều kia, nên có bốn ô, cộng với từ chối. Ở mô hình nhỏ ta dùng định nghĩa chặt hơn: đoạn **được dẫn** phải nói đúng câu trả lời, nên trả lời đúng mà dẫn nhầm đoạn cũng là không có căn cứ. Truy hồi vẫn trúng 80 %; ở hai dòng cuối, 30 % số đoạn trúng mang giá trị lỗi thời.

| Tình huống | Bản | Từ chối | Đúng, có căn cứ | Đúng, không căn cứ | Sai, có căn cứ | Sai, không căn cứ |
|---|---|---|---|---|---|---|
| Nửa đã nhớ, nửa mới | Gốc | 0,202 | 0,791 | 0,006 | 0,000 | 0,002 |
| Nửa đã nhớ, nửa mới | Luôn có đáp án | 0,002 | 0,791 | 0,106 | 0,000 | 0,100 |
| Đã nhớ, 30 % đoạn trúng lỗi thời | Gốc | 0,226 | 0,562 | 0,015 | 0,190 | 0,007 |
| Đã nhớ, 30 % đoạn trúng lỗi thời | Luôn có đáp án | 0,000 | 0,564 | 0,425 | 0,008 | 0,003 |

- Dòng hai: mô hình không từ chối khi truy hồi trượt. Độ chính xác (0,897) **cao hơn** bản gốc (0,797), dù một phần mười câu trả lời là bịa.
- Dòng ba: kho có đoạn sai thì mô hình đọc trung thành sẽ sai theo, mà vẫn "có căn cứ".
- Dòng bốn: mô hình bỏ qua đoạn lỗi thời và đúng nhờ trí nhớ. Khi trí nhớ lỗi thời, nó cho câu sai.

:::question four-cells

### Trích dẫn

Với câu trả lời dài, đo căn cứ theo từng câu. ALCE (Gao và cộng sự, 2023) định nghĩa, với "$S$ **hỗ trợ** $u$" nghĩa là tập đoạn $S$ đọc chung suy ra được câu $u$:

- **Recall trích dẫn**: tỉ lệ câu có trích dẫn và được **tất cả** các đoạn nó dẫn, đọc chung, hỗ trợ.
- **Precision trích dẫn**: tỉ lệ trích dẫn có ích. Trích dẫn $i$ của câu $u$ là thừa nếu một mình nó không hỗ trợ được $u$ **và** bỏ nó đi thì phần còn lại vẫn hỗ trợ được $u$. Câu có recall 0 thì mọi trích dẫn của nó tính 0.

Ví dụ của bài báo: câu 1 dẫn [1][2], mỗi đoạn đều đủ; câu 2 dẫn [3], không hỗ trợ được; câu 3 dẫn [2][4][5], cần đúng cặp [4][5]. Recall là 2/3. Precision là (2 + 0 + 2)/6 = 4/6. ALCE dùng một mô hình suy luận ngôn ngữ (NLI) để quyết định đoạn có hỗ trợ câu hay không, và mô hình đó cũng có sai số.

Trả lời đúng không kéo theo dẫn đúng. Với 8 đoạn, một bản chỉ huấn luyện 500 bước (bản **học non**) đúng 0,986 số câu, nhưng chỉ 0,139 dẫn đúng nguồn, gần bằng chọn bừa một trong tám. Bản gốc: 0,997.

:::question citation-count

## Khi kho không có đáp án

Bộ đánh giá phải có câu **không có đáp án** trong kho, và báo hai con số cùng nhau: tỉ lệ từ chối khi thiếu đáp án (nên cao) và khi có đáp án (nên thấp). Hệ thống luôn từ chối được điểm tuyệt đối ở con số đầu.

Với thực thể mới, bản gốc từ chối 0,987 khi thiếu đáp án và 0,001 khi có. Bản luôn có đáp án chỉ từ chối 0,023 (0,008–0,038) khi thiếu. Biết từ chối khi context trống không kéo theo từ chối khi context lạc đề. Tăng phần câu thiếu đáp án lúc huấn luyện từ 16 % lên 41 % cho 0,996.

Nếu mô hình không tự từ chối, ta chỉ trả lời khi **độ tin** (ở đây là xác suất lớn nhất trong các token giá trị) vượt ngưỡng. Ở mỗi ngưỡng, **độ phủ** (coverage, khác độ phủ của khoảng tin cậy ở mục 3.3) là tỉ lệ câu được trả lời, **rủi ro** (risk) là tỉ lệ sai trong số đó. Chọn ngưỡng trên một tập validation, theo rủi ro chấp nhận được.

Bảng là rủi ro trên thực thể mới khi khoảng một nửa câu hỏi không có đáp án (hai seed xa nhất chênh không quá 0,06). Câu vượt ngưỡng mà mô hình sinh `NONE` thì tính là sai.

Cột cuối là diện tích dưới đường rủi ro, càng thấp càng tốt. Nếu mọi câu đúng đứng trước mọi câu sai thì rủi ro là 0 tới độ phủ 0,5, rồi $(x - 0{,}5)/x$ ở độ phủ $x$: diện tích $0{,}5 - 0{,}5\ln 2 = 0{,}153$, hay 0,151 với 49,7 % câu sai như ở dòng đầu.

| Độ phủ | 0,2 | 0,4 | 0,5 | 0,6 | 1,0 | Diện tích |
|---|---|---|---|---|---|---|
| Gốc | 0,000 | 0,000 | 0,007 | 0,162 | 0,497 | 0,152 |
| Luôn có đáp án | 0,103 | 0,137 | 0,167 | 0,218 | 0,485 | 0,218 |

Bản gốc xếp gần như hoàn hảo. Bản luôn có đáp án sai một phần mười **ngay ở** 20 % câu nó tin nhất.

Joren và cộng sự (2024) thấy các LLM lớn thường trả lời sai thay vì từ chối khi context không đủ, và thêm context còn làm Claude 3.5 Sonnet từ chối ít đi, từ 84,1 % xuống 52 % số câu.

:::question risk-curve

## Nhiễu, vị trí, mâu thuẫn

**Số đoạn và đoạn gây nhiễu.** Đáp án luôn có trong context; đoạn "khó" trùng thực thể hoặc trùng quan hệ với câu hỏi. Độ chính xác trên thực thể mới:

| Bản, loại nhiễu | 2 đoạn | 4 | 8 | 16 |
|---|---|---|---|---|
| Gốc, nhiễu ngẫu nhiên | 1,000 | 1,000 | 1,000 | 0,994 (0,990–0,997) |
| Gốc, mọi đoạn khác đều khó | 1,000 | 0,999 | 0,998 | 0,983 (0,974–0,988) |
| Học non, nhiễu ngẫu nhiên | 0,997 | 0,992 | 0,986 | 0,907 (0,890–0,928) |
| Học non, mọi đoạn khác đều khó | 0,990 | 0,974 | 0,930 | 0,739 (0,705–0,780) |

Với 16 đoạn, nhiễu khó lấy đi 1,7 điểm phần trăm của bản gốc nhưng 26 điểm của bản học non (khi chỉ có đoạn đúng, cả hai đạt 1,000). Vậy nên đưa bao nhiêu đoạn là tùy mô hình đọc.

**Vị trí.** Độ chính xác trên thực thể mới theo chỗ của đoạn đúng trong 16 đoạn; mỗi đoạn khác là khó với xác suất 1/2, như ở mọi bảng còn lại của bài. Bản **hạng cao trước** được huấn luyện với xác suất đoạn đúng ở vị trí $i$ giảm một nửa sau mỗi vị trí, giống một bộ xếp hạng tốt. Các dòng 3 000 bước huấn luyện lại từ đầu, 3 seed:

| Bản, số bước | Đầu | Thứ 4 | Thứ 8 | Thứ 12 | Cuối |
|---|---|---|---|---|---|
| Học non, 500 | 0,396 (0,352–0,512) | 0,857 (0,823–0,887) | 0,893 (0,876–0,919) | 0,883 (0,851–0,913) | 0,830 (0,780–0,865) |
| Gốc, 1 500 | 0,954 (0,901–0,972) | 0,996 | 0,996 | 0,996 | 0,984 |
| Gốc, 3 000 | 0,995 | 1,000 | 0,999 | 0,998 | 0,993 |
| Hạng cao trước, 1 500 | 0,980 | 0,983 | 0,962 | 0,912 | 0,708 (0,681–0,748) |
| Hạng cao trước, 3 000 | 0,998 | 0,998 | 0,989 | 0,978 | 0,890 (0,843–0,939) |

Ở cả hai số bước, bản hạng cao trước kém ở nơi đoạn đúng hiếm khi đứng lúc huấn luyện; huấn luyện lâu hơn thu hẹp chứ không xóa khoảng cách. Còn chỗ yếu ở **đầu** của bản gốc biến mất ở 3 000 bước: thiên vị vị trí đo được có thể chỉ thuộc về một độ dài huấn luyện.

Liu và cộng sự (2023) đo trên mô hình thật: với 20 tài liệu, GPT-3.5-Turbo đúng 75,8 % khi đáp án ở đầu, 53,8 % ở vị trí 10 và 63,2 % ở cuối, tức thấp nhất ở **giữa**. Claude-1.3 gần như phẳng. Xoay vị trí đoạn đúng để đo mô hình của bạn, rồi mới chọn thứ tự trong prompt.

**Mâu thuẫn với trí nhớ.** Hỏi về thực thể đã nhớ, nhưng đoạn nói về câu hỏi mang giá trị khác với trí nhớ, 8 đoạn:

| Bản | Theo context | Theo trí nhớ | Từ chối |
|---|---|---|---|
| Gốc | 0,830 (0,778–0,856) | 0,043 (0,024–0,075) | 0,116 (0,094–0,139) |
| Luôn có đáp án | 0,040 (0,006–0,075) | 0,951 (0,914–0,993) | 0,000 |
| Huấn luyện với 10 % đoạn mâu thuẫn | 0,999 | 0,000 | 0,000 |

Cả ba đúng gần tuyệt đối khi không có mâu thuẫn, nên bộ test thông thường không phân biệt được chúng.

Trên mô hình thật, Longpre và cộng sự (2021) thấy mô hình hỏi đáp dựa quá nhiều vào trí nhớ; Xie và cộng sự (2024) thấy LLM dễ theo một đoạn mâu thuẫn viết mạch lạc, nhưng nghiêng về trí nhớ khi có bằng chứng cả hai phía.

Mô hình ở đây chỉ tra bảng: nó cho thấy cách huấn luyện **có thể** gây ra những hiện tượng này, không dự đoán con số của một LLM.

:::question small-model

## Bộ chấm tự động là một dụng cụ có sai số

Với câu trả lời tự do, thường một LLM chấm "đạt" hay "không". Mục 4.2, bài 2 đánh giá bộ chấm bằng Cohen's kappa, nhưng kappa không cho biết phải **sửa** con số ra sao.

Việc đó cần hai con số, tính trên một **mẫu hiệu chuẩn** đã có người chấm:

- **Độ nhạy** (sensitivity, tức recall) $s$: tỉ lệ được cho đạt trong các câu người cho là đúng.
- **Độ đặc hiệu** (specificity) $c$: tỉ lệ bị cho trượt trong các câu người cho là sai.

### Từ tỉ lệ đo được tới tỉ lệ thật

Gọi $\theta$ là tỉ lệ đúng thật và $p$ là xác suất bộ chấm cho đạt. Câu được cho đạt hoặc đúng và được nhận ra, hoặc sai mà lọt:

$$p = \theta s + (1-\theta)(1-c).$$

Khai triển: $p = \theta s + 1 - c - \theta + \theta c = (1-c) + \theta(s + c - 1)$. Giải ra $\theta$:

$$\theta = \frac{p + c - 1}{s + c - 1}, \qquad J = s + c - 1.$$

$J$ bằng 1 khi bộ chấm không bao giờ sai, bằng 0 khi nó cho đạt câu đúng và câu sai với cùng xác suất. Thay $p$, $s$, $c$ bằng các tỉ lệ đo được thì có ước lượng $\hat\theta = (\hat p + \hat c - 1)/\hat J$.

Nó mang tên **Rogan–Gladen** (1978), từ bài toán suy ra tỉ lệ mắc bệnh qua một xét nghiệm có sai số. Ví dụ: $s = 0{,}9$, $c = 0{,}8$, bộ chấm cho đạt 830 trên 1 000 câu. $\hat\theta = (0{,}83 + 0{,}8 - 1)/0{,}7 = 0{,}90$. Con số thô thấp hơn 7 điểm phần trăm. Sai số này **không giảm khi chấm thêm câu**, và không triệt tiêu khi so hai hệ thống: hiệu hai con số thô bằng $J$ lần hiệu thật, và chỉ khi $s$, $c$ như nhau ở cả hai.

:::question rogan-gladen

### Phương sai

$\hat p$, $\hat s$, $\hat c$ đến từ ba nhóm câu độc lập: $n$ câu được chấm, $m_1$ câu người cho là đúng, $m_0$ câu người cho là sai. **Phương pháp delta** thay hàm $\theta(p, s, c)$ bằng khai triển bậc nhất: phương sai là tổng, trên từng biến độc lập, của bình phương đạo hàm riêng nhân với phương sai biến đó. Dùng $p + c - 1 = \theta J$:

- $\partial\theta/\partial p = 1/J$.
- $\partial\theta/\partial s = -(p + c - 1)/J^2 = -\theta/J$.
- $\partial\theta/\partial c = \big(J - (p + c - 1)\big)/J^2 = (1-\theta)/J$.

Mỗi tỉ lệ có phương sai nhị thức $x(1-x)/\text{cỡ mẫu}$, nên

$$\text{Var}(\hat\theta) \approx \frac{1}{J^2}\left[\frac{p(1-p)}{n} + \theta^2\,\frac{s(1-s)}{m_1} + (1-\theta)^2\,\frac{c(1-c)}{m_0}\right].$$

Tiếp ví dụ trên với $m_1 = m_0 = 100$: ba số hạng trong ngoặc, nhân $10^4$, là 1,41, 7,29 và 0,16. Số hạng lớn nhất đến từ **mẫu hiệu chuẩn**. Tổng chia cho $0{,}49$ là $1{,}81\cdot 10^{-3}$, sai số chuẩn 0,0425, khoảng 95 %: 0,90 ± 0,083. Chấm thêm câu chỉ giảm được số hạng đầu.

### Khoảng này có phủ đúng 95 % không

Mô phỏng 20 000 lần, $n = 1\,000$, đếm số lần khoảng "95 %" chứa $\theta$ thật. Độ rộng là trung vị sau khi cắt khoảng về $[0, 1]$, nên ở dòng đầu nhỏ hơn $2 \cdot 0{,}083$. "Thô" là khoảng nhị thức quanh $\hat p$; "bỏ hiệu chuẩn" dùng $\hat\theta$ nhưng chỉ tính số hạng đầu của phương sai:

| $\theta$ | $s$; $c$ | $m_1 = m_0$ | Thô | Bỏ hiệu chuẩn | Đủ ba số hạng | Độ rộng khoảng đủ |
|---|---|---|---|---|---|---|
| 0,90 | 0,9; 0,8 | 100 | 0,000 | 0,564 | 0,944 | 0,15 |
| 0,70 | 0,9; 0,8 | 100 | 0,905 | 0,690 | 0,954 | 0,16 |
| 0,70 | 0,9; 0,8 | 1 000 | 0,905 | 0,919 | 0,951 | 0,09 |
| 0,95 | 0,95; 0,9 | 50 | 0,001 | 0,438 | 0,899 | 0,11 |
| 0,70 | 0,6; 0,6 | 100 | 0,000 | 0,549 | 0,965 | 0,65 |
| 0,70 | 0,55; 0,55 | 100 | 0,000 | 0,509 | 0,897 | 1,00 |
| 0,70 | 0,52; 0,52 | 100 | 0,000 | 0,381 | 0,679 | 1,00 |

- Khoảng thô ở dòng hai trông ổn chỉ vì $p = 0{,}69$ tình cờ sát $\theta$.
- Khoảng đầy đủ gần đúng khi $J$ xa 0 và mẫu hiệu chuẩn đủ lớn. Nó hụt khi $\theta$ sát 1 và chỉ có 50 câu mỗi loại; cộng vài quan sát giả vào mỗi số đếm rồi dời nhẹ tâm khoảng, như Lang và Reiczigel (2014) đề nghị, đưa 0,899 lên 0,973.
- Khi $J \to 0$, khoảng rộng bằng cả đoạn $[0, 1]$, và ở dòng cuối 31 % số lần mô phỏng cho $\hat J \le 0$. Khi đó công thức vô nghĩa, và code phải **báo lỗi**.

### Dùng nhãn người thế nào

Giả sử có $m = 200$ câu do người chấm, lấy ngẫu nhiên từ **chính tập đang đo**, và $n$ câu khác chỉ do bộ chấm. Có thể lấy thẳng tỉ lệ đúng của 200 nhãn, hoặc dùng chúng để đo $s$ và $c$ cho Rogan–Gladen. Cách thứ ba, **ước lượng gộp**, đo tỉ lệ đúng theo từng phán quyết, $v_1$ khi bộ chấm cho đạt và $v_0$ khi cho trượt:

$$\theta = p\,v_1 + (1-p)\,v_0,$$

với $\hat p$ tính trên cả $m + n$ câu. Độ rộng trung vị của khoảng 95 %, 40 000 lần mô phỏng, chỉ tính những lần $\hat J > 0$, $\theta = 0{,}9$:

| $s$; $c$ | Chỉ nhãn người | Rogan–Gladen, $n = 1\,000$ | $n = 100\,000$ | Gộp, $n = 1\,000$ | $n = 100\,000$ |
|---|---|---|---|---|---|
| 0,6; 0,6 | 0,083 | 0,46 | 0,43 | 0,082 | 0,082 |
| 0,9; 0,8 | 0,083 | 0,135 | 0,122 | 0,071 | 0,068 |
| 0,95; 0,9 | 0,083 | 0,090 | 0,075 | 0,060 | 0,055 |
| 0,97; 0,97 | 0,083 | 0,066 | 0,050 | 0,051 | 0,043 |

Gộp cho khoảng hẹp nhất ở mọi dòng. Rogan–Gladen chỉ hẹp hơn nhãn người khi bộ chấm rất tốt: dòng cuối, và dòng ba nếu chấm 100 000 câu.

(Ở đây có khoảng 180 câu đúng, 20 câu sai, nên độ rộng khác bảng trên. Khoảng nhãn người phủ 0,92, khoảng gộp 0,92–0,94.)

**Vì sao gộp gần như không thua nhãn người.** Phương sai của nhãn người là $\theta(1-\theta)/m$. Thêm và bớt $p v_1^2 + (1-p)v_0^2$, rồi thay $\theta = p v_1 + (1-p)v_0$:

$$\theta(1-\theta) = \underbrace{p\,v_1(1-v_1) + (1-p)\,v_0(1-v_0)}_{W} + \underbrace{p(1-p)(v_1 - v_0)^2}_{G}.$$

$W$ là phương sai **trong** mỗi phán quyết, $G$ là phần **giữa** hai phán quyết. Khi gộp, khoảng $pm$ nhãn đo $v_1$ và $(1-p)m$ nhãn đo $v_0$. Phương pháp delta, với $\partial\theta/\partial p = v_1 - v_0$, cho:

$$\text{Var} \approx \frac{p^2 v_1(1-v_1)}{pm} + \frac{(1-p)^2 v_0(1-v_0)}{(1-p)m} + \frac{(v_1 - v_0)^2 p(1-p)}{m+n} = \frac{W}{m} + \frac{G}{m+n}.$$

Nhãn người cho $W/m + G/m$, nên ở bậc nhất gộp không bao giờ kém hơn; phần bậc cao chỉ đáng kể khi một phán quyết có quá ít nhãn. Chấm thêm chỉ xóa $G$: với $s = 0{,}9$, $c = 0{,}8$ thì $W = 0{,}062$, $G = 0{,}028$; dù chấm vô hạn câu, khoảng tin cậy chỉ hẹp đi chừng 17 %.

**Khi nào Rogan–Gladen thắng nhãn người?** Đặt $m_1 = \theta m$, $m_0 = (1-\theta)m$. Với $s = c$ và $n$ rất lớn, phương sai của nó là $s(1-s)/\big((2s - 1)^2 m\big)$. Số này nhỏ hơn $\theta(1-\theta)/m$ khi $s$ vượt 0,87 nếu $\theta = 0{,}7$, nhưng phải vượt 0,93 nếu $\theta = 0{,}9$.

Đổi lại, gộp đòi nhãn lấy ngẫu nhiên từ chính tập đang đo. Rogan–Gladen chỉ cần $s$ và $c$ không đổi, nên dùng được cả khi mẫu hiệu chuẩn có tỉ lệ đúng khác (Lee và cộng sự, 2025).

### Các giả định dễ vỡ

Công thức cần $s$ và $c$ ở nơi áp dụng giống ở mẫu hiệu chuẩn. Với LLM, điều đó không hiển nhiên:

- **Vị trí.** Zheng và cộng sự (2023) đổi chỗ hai câu trả lời cần so: GPT-4 giữ nguyên phán quyết ở 65,0 % số cặp, GPT-3.5 ở 46,2 %, trên các cặp cố ý chọn rất giống nhau. Khi so cặp, chấm cả hai thứ tự.
- **Độ dài.** Ở đó, 23 câu trả lời được kéo dài bằng cách viết lại danh sách với lời lẽ khác đánh lừa GPT-3.5 và Claude-v1 ở 91,3 % số lần, GPT-4 ở 8,7 %.
- **Ưu ái chính mình.** Panickssery và cộng sự (2024) cho từng cặp LLM so bản tóm tắt của nhau: mức mỗi bên chọn bản của mình cộng lại hơn 1, tức có thiên vị dù bản nào hay hơn.

Vì vậy, hiệu chuẩn trên **chính hệ thống đang đo**, và làm lại khi đổi mô hình sinh, prompt chấm hay loại câu hỏi. Đừng dùng lại các nhãn đã dùng để chọn bộ chấm hay sửa prompt của nó: trên chính các câu đó, $s$ và $c$ trông cao hơn thật.

:::question calibration-choice

## Tóm tắt

- Chạy cùng mô hình với context truy hồi, context có bằng chứng và không context. Trí nhớ có thể che lỗi truy hồi: dùng cả câu hỏi mà mô hình không thể biết.
- Đo riêng độ đúng, độ có căn cứ và trích dẫn. Kho cũ cho câu trả lời sai mà vẫn có căn cứ.
- Đưa câu không có đáp án vào bộ đánh giá, và xem rủi ro theo độ phủ.
- Ảnh hưởng của nhiễu và vị trí đổi theo độ dài huấn luyện, của vị trí và mâu thuẫn đổi theo dữ liệu huấn luyện: đo trên mô hình của bạn.
- Con số của bộ chấm cần hiệu chỉnh, với khoảng tính cả mẫu hiệu chuẩn. Nhãn người lấy ngẫu nhiên từ chính tập đang đo thì gộp với bộ chấm.

## Bài tập

Viết `rag_evaluation.py` bằng NumPy: tách lỗi, bốn ô, trích dẫn theo ALCE với hàm `supports` cho sẵn, đường rủi ro và ngưỡng, kappa, Rogan–Gladen và mô phỏng độ phủ của khoảng. Ước lượng gộp không nằm trong bài tập.

Test kiểm tra các đẳng thức, từng ô, ví dụ của ALCE, trích dẫn chỉ đủ khi đứng chung, câu cùng độ tin, ngưỡng nằm sau một chỗ rủi ro tăng, kappa nhiều lớp, khoảng hiệu chỉnh so với phép tính tay, ước lượng ngoài đoạn [0, 1], độ phủ khi bộ chấm tốt và khi gần như tung đồng xu, và các trường hợp `ValueError`.

:::exercise rag-evaluation
