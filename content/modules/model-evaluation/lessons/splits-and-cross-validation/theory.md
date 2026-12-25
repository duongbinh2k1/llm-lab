# Chia dữ liệu và cross-validation

Mọi con số đánh giá trả lời một câu hỏi: mô hình này sẽ làm tốt tới đâu trên dữ liệu **chưa thấy**. Con số đo trên chính dữ liệu đã dùng để fit, hay trên dữ liệu đã dùng để chọn mô hình, trả lời một câu hỏi khác và luôn lạc quan hơn.

Bài này đi qua cách giữ lại dữ liệu cho đúng: vai trò của ba tập, các dạng rò rỉ dữ liệu (data leakage) làm con số tốt hơn thực tế, cross-validation và các biến thể của nó, nested CV khi phải chọn siêu tham số, và độ bất định của chính ước lượng CV. Với người làm LLM, đây là phần quyết định một kết quả benchmark có nghĩa gì hay không.

## Vì sao cần dữ liệu giữ lại

Sai số trên tập huấn luyện đo xem mô hình nhớ được dữ liệu tốt tới đâu, không đo khả năng dự đoán trên dữ liệu mới. Mục 4.1, bài 3 đã thấy điều đó bằng số: đa thức bậc 15 trên 20 điểm có MSE huấn luyện 0,0014 và MSE trên dữ liệu mới 33. Mô hình càng nhiều tham số, khoảng cách giữa hai con số càng lớn; bộ phân loại láng giềng gần nhất (1-NN: gán nhãn của điểm huấn luyện gần nhất) có sai số huấn luyện bằng 0 (trừ khi hai điểm trùng nhau mà khác nhãn) dù nó dự đoán tệ thế nào.

Dữ liệu giữ lại (held-out) cũng mất tính trung thực ngay khi ta dùng nó để **chọn**. Giả sử 20 cấu hình (learning rate, prompt, checkpoint) có cùng accuracy thật 70 %, và ta đo cả 20 trên cùng 500 câu validation rồi giữ cái cao nhất. Mô phỏng 20 000 lần: accuracy của cấu hình thắng trung bình là **73,8 %**, và trong 80,7 % số lần nó đạt từ 73 % trở lên. Không cấu hình nào tốt hơn cái nào; 3,8 điểm chênh chỉ là nhiễu được chọn lọc. Đây là "lời nguyền người thắng" (winner's curse) đã gặp ở mục 3.3, bài 2, ở đây sinh ra từ việc so sánh nhiều cấu hình trên cùng một tập.

:::question winners-curse

## Ba tập và vai trò của chúng

Quy trình chuẩn (mục 2.3, bài 2) chia dữ liệu thành ba phần với ba vai trò không chồng lên nhau:

- **Train**: học tham số (trọng số, hệ số ridge, bảng đếm).
- **Validation**: chọn những thứ không học được bằng gradient: siêu tham số, kiến trúc, checkpoint để dừng sớm, ngưỡng quyết định, prompt. Mỗi lần nhìn validation rồi sửa gì đó là một lần "huấn luyện" trên nó.
- **Test**: đo con số cuối cùng **một lần**, sau khi mọi lựa chọn đã chốt. Nếu kết quả test làm ta quay lại sửa mô hình, tập kiểm tra đã thành validation và cần một tập kiểm tra mới.

Tỉ lệ chia không có công thức cố định; điều quyết định là **số mẫu tuyệt đối** của validation và test, vì độ rộng khoảng tin cậy đi theo $1/\sqrt{n}$ (mục 3.3, bài 1). Với accuracy quanh 70 %, 500 câu cho nửa độ rộng khoảng 95 % cỡ 4 điểm; muốn phân biệt hai mô hình chênh 1 điểm thì cần hàng nghìn câu, và phải so cặp trên cùng câu.

## Rò rỉ dữ liệu

**Rò rỉ** là khi thông tin từ dữ liệu đánh giá lọt vào quá trình huấn luyện hay lựa chọn, theo một đường không tồn tại lúc triển khai. Kết quả là một con số cao hơn mức mô hình đạt được khi triển khai. Rò rỉ hiếm khi trông giống gian lận; nó thường là một bước tiền xử lý đặt sai chỗ.

**Tiền xử lý học trên toàn bộ dữ liệu.** Mọi bước có học từ dữ liệu (chuẩn hóa, điền giá trị thiếu, chọn đặc trưng, xây từ vựng, PCA) phải fit trên phần huấn luyện của từng lần chia. Với chuẩn hóa, rò rỉ thường nhỏ. Với **chọn đặc trưng theo nhãn**, nó phá hỏng hoàn toàn kết quả.

Thí nghiệm: 60 mẫu, 2 000 đặc trưng toàn nhiễu, nhãn ngẫu nhiên cân bằng, nên accuracy thật của mọi mô hình là 50 %. Chọn 20 đặc trưng tương quan mạnh nhất với nhãn **trên toàn bộ 60 mẫu**, rồi chạy 5-fold CV một bộ phân loại ridge trên 20 đặc trưng đó: CV báo **87,0 %** (trung bình 200 lần lặp). Đưa bước chọn đặc trưng vào trong mỗi fold: **49,4 %**, đúng sự thật. Trong 2 000 đặc trưng nhiễu luôn có những cái tình cờ tương quan với nhãn trên đúng 60 mẫu này; chọn chúng bằng cả các mẫu sẽ dùng để kiểm tra là đã nhìn trước đáp án.

:::question screening-leak

**Bản trùng và gần trùng giữa các tập.** Dữ liệu thu từ web và log chứa rất nhiều bản sao: cùng một câu hỏi với khác biệt khoảng trắng, cùng một đoạn code được fork nhiều lần. Chia ngẫu nhiên đặt bản sao ở cả hai phía, và mô hình nào nhớ tốt sẽ được thưởng.

Một mô phỏng với 700 mẫu gốc cộng 300 bản gần trùng (bản sao cộng nhiễu rất nhỏ, cùng nhãn), bộ phân loại 1-NN. Chia ngẫu nhiên 800/200: accuracy **82,5 %**. Chia sao cho mọi bản sao nằm cùng phía với bản gốc của nó: **67,5 %**. Đo trên 2 000 mẫu hoàn toàn mới: **68,4 %**. Cách chia thứ hai cho con số đúng; cách thứ nhất thổi phồng 14 điểm. Khử trùng lặp (chính xác bằng hash của văn bản đã chuẩn hóa, gần đúng bằng MinHash trên n-gram) phải chạy **trước** khi chia.

**Rò rỉ theo nhóm.** Khi nhiều mẫu cùng chia một nguồn (nhiều câu hỏi về cùng một tài liệu, nhiều lượt của cùng một hội thoại, nhiều prompt sinh từ cùng một template, nhiều ảnh của cùng một bệnh nhân), các mẫu trong nhóm giống nhau theo những cách mô hình học thuộc được.

Ví dụ đo được: 100 tài liệu, mỗi tài liệu 10 câu hỏi, nhãn phụ thuộc mạnh vào một đặc điểm riêng của tài liệu mà không đặc trưng nào dự đoán được cho tài liệu mới. 1-NN với 5-fold ngẫu nhiên: **73,5 %**, vì mỗi câu kiểm tra có chín mẫu cùng nhóm trong tập huấn luyện. 5-fold chia theo tài liệu: **53,8 %**. Câu hỏi đúng là "mô hình làm tốt thế nào trên tài liệu mới", và chỉ cách chia theo nhóm trả lời nó.

**Rò rỉ theo thời gian.** Khi dữ liệu có thứ tự thời gian và ta sẽ dự đoán tương lai, chia ngẫu nhiên cho mô hình nội suy giữa quá khứ và tương lai của chính điểm cần đoán. Trường hợp cực đoan: một bước đi ngẫu nhiên (random walk) 500 bước, mô hình 5-NN chỉ dùng **chỉ số thời gian** làm đặc trưng. 5-fold ngẫu nhiên: MSE **0,93**. Huấn luyện trên 400 bước đầu, kiểm tra trên 100 bước sau: MSE trung bình **51,4** (trung vị 29,5), lớn gấp hơn 50 lần.

Đặc trưng chứa thông tin tương lai (một cột "tổng số lượt mua trong tháng" tính sau thời điểm dự đoán) là cùng lỗi ở dạng kín hơn.

**Nhiễm bẩn benchmark** (contamination). Với LLM, tập huấn luyện là một phần lớn của internet, và câu hỏi benchmark công khai cùng lời giải của chúng nằm trên internet. Mô hình có thể đã thấy chính câu hỏi kiểm tra, và điểm số đo khả năng nhớ (đã nhắc ở mục 2.3, bài 2 và mục 3.2, bài 2). Các cách đối phó đang dùng:

- **Kiểm tra trùng n-gram** giữa tập đánh giá và dữ liệu huấn luyện; bài báo GPT-3 dùng trùng 13-gram để đánh dấu câu bị nhiễm và báo điểm riêng trên phần sạch.
- **Chuỗi canary**: BIG-bench nhúng một chuỗi GUID vào dữ liệu benchmark để người xây tập huấn luyện lọc ra, và để kiểm tra mô hình có thuộc chuỗi đó không.
- **Câu hỏi mới theo thời gian**: các benchmark như LiveCodeBench ghi ngày công bố của từng bài và cho phép chỉ chấm trên các bài xuất hiện sau ngày cắt dữ liệu của mô hình, đúng tinh thần chia theo thời gian.
- **Tập riêng không công bố**, viết lại câu hỏi theo cách tương đương, và so điểm trên bản gốc với bản viết lại: chênh lệch lớn là dấu hiệu nhớ.

:::question leakage-match

## Cross-validation

Một tập validation duy nhất lãng phí dữ liệu (phần đó không dùng để huấn luyện) và nhiễu (con số phụ thuộc vào những mẫu tình cờ rơi vào nó). **K-fold cross-validation** chia dữ liệu thành $k$ phần gần bằng nhau; lần thứ $i$ huấn luyện trên $k - 1$ phần và đo trên phần $i$. Ước lượng CV là trung bình của $k$ sai số:

$$\widehat{\text{Err}}_{\text{CV}} = \frac{1}{k} \sum_{i=1}^{k} \frac{1}{|F_i|} \sum_{j \in F_i} L\big(y_j, \hat f^{(-i)}(x_j)\big),$$

với $\hat f^{(-i)}$ là mô hình fit trên mọi phần trừ $F_i$. Mỗi mẫu được dùng để kiểm tra đúng một lần. Khi $n$ không chia hết cho $k$, quy ước chung (cũng là của scikit-learn) là $n \bmod k$ fold đầu có thêm một mẫu: $n = 23$, $k = 5$ cho các fold cỡ 5, 5, 5, 4, 4. Sau khi CV đã chọn xong cấu hình, mô hình cuối cùng được fit lại trên **toàn bộ** dữ liệu; CV ước lượng sai số của quy trình đó, không của một trong $k$ mô hình trung gian.

Chọn $k$ là đánh đổi. Mỗi mô hình trong CV chỉ thấy $(k-1)/k$ dữ liệu, nên với $k$ nhỏ nó kém hơn mô hình cuối và ước lượng chệch lên (bi quan). $k = n$ là **leave-one-out** (LOOCV): gần như không chệch, đắt ($n$ lần fit, trừ các mô hình có công thức đóng như ridge ở mục 4.1, bài 3), và phương sai của nó không lớn như người ta hay nghĩ: với một mô hình ổn định như ridge, nó nhỏ nhất trong bảng dưới (0,67) nhưng chỉ nhỏ hơn 10-fold một chút.

Đo trên 2 000 bộ dữ liệu (ridge với $\lambda = 1$, 100 mẫu, 10 đặc trưng, nhiễu độ lệch chuẩn 2; sai số thật của mô hình fit trên cả 100 mẫu trung bình 4,50):

| ước lượng | trung bình | độ lệch chuẩn giữa các bộ dữ liệu |
|---|---|---|
| holdout 20 % | 4,65 | 1,47 |
| 2-fold | 5,08 | 0,99 |
| 5-fold | 4,64 | 0,74 |
| 10-fold | 4,56 | 0,70 |
| LOOCV | 4,50 | 0,67 |

Holdout có độ lệch chuẩn gấp đôi 5-fold với cùng chi phí dữ liệu; 2-fold chệch rõ lên vì mỗi mô hình chỉ thấy 50 mẫu. Từ 5 tới 10 fold, cả độ chệch lẫn phương sai đều đã nhỏ và gần LOOCV; đó là lý do 5 hay 10 là mặc định. Với LLM, nơi một lần fine-tune tốn hàng giờ GPU, thường chỉ có một tập validation cố định; CV đầy đủ dành cho các mô hình rẻ (probe, bộ phân loại lọc dữ liệu, reward model nhỏ, mô hình chi phí).

:::question kfold-sizes

## K-fold phân tầng, theo nhóm và theo thời gian

**Phân tầng** (stratified k-fold) giữ tỉ lệ các lớp trong mỗi fold gần bằng tỉ lệ chung. Với lớp hiếm, điều này không phải chi tiết: 200 mẫu có 10 mẫu dương, 10-fold ngẫu nhiên tạo ra ít nhất một fold **không có mẫu dương nào** trong 99,95 % số lần chia (mô phỏng 100 000 lần), và recall hay AUC trên fold đó không xác định.

Cách làm đơn giản: liệt kê chỉ số của từng lớp nối tiếp nhau, rồi chia lần lượt vòng tròn (round-robin) vào các fold; mỗi lớp khi đó có số mẫu ở các fold chênh nhau nhiều nhất 1.

Ví dụ tính tay: 10 mẫu, lớp 0 ở các chỉ số 0 tới 6, lớp 1 ở 7, 8, 9, và $k = 3$. Danh sách nối là 0, 1, …, 9, và vị trí $i$ vào fold $i \bmod 3$: fold 0 = {0, 3, 6, 9}, fold 1 = {1, 4, 7}, fold 2 = {2, 5, 8}. Lớp 0 có 3, 2, 2 mẫu ở ba fold; lớp 1 có 1, 1, 1.

**Theo nhóm** (group k-fold): mỗi nhóm (tài liệu, người dùng, hội thoại, template) nằm trọn trong một fold. Muốn các fold có cỡ gần bằng nhau khi nhóm to nhỏ khác nhau, xếp nhóm từ lớn tới nhỏ và đặt mỗi nhóm vào fold đang ít mẫu nhất.

Với đánh giá LLM, "nhóm" thường là những thứ dễ bị bỏ qua: các biến thể của cùng một bài toán, các prompt sinh từ cùng một template, các đoạn cắt từ cùng một tài liệu dài. Mục 3.2, bài 2 chia train/validation bằng **hash ổn định của khóa**; chọn khóa là id của nhóm (không phải id của mẫu) thì cách chia bằng hash chính là chia theo nhóm, và giữ nguyên khi dữ liệu được bổ sung.

**Theo thời gian** (forward chaining): tập kiểm tra luôn đi sau tập huấn luyện. Với $n$ mẫu và $s$ lần chia, mỗi khối kiểm tra có $\lfloor n/(s+1) \rfloor$ mẫu và các khối xếp sát cuối dữ liệu, nên $n \bmod (s+1)$ mẫu dư thuộc phần huấn luyện của lần chia đầu; lần chia thứ $i$ huấn luyện trên mọi thứ trước khối của nó. Thêm một **khoảng đệm** (gap) giữa hai phần khi đặc trưng nhìn lại một cửa sổ thời gian, để mẫu cuối của tập huấn luyện không chia cửa sổ với mẫu đầu của tập kiểm tra.

:::question split-choice

:::question timeseries-train

## Chọn siêu tham số trung thực: nested CV

Dùng CV để chọn siêu tham số rồi báo **chính** điểm CV tốt nhất là lặp lại lời nguyền của người thắng ở trên. Đo trên 80 mẫu, 200 đặc trưng nhiễu, nhãn liên tục ngẫu nhiên với phương sai 1; ứng viên là 200 mô hình hồi quy một đặc trưng, chọn bằng 5-fold CV. Điểm CV của mô hình thắng trung bình **0,922**, tức "tốt hơn đoán trung bình" (MSE 1). Đo trên 4 000 mẫu mới: **1,121**, tệ hơn đoán trung bình.

**Nested CV** sửa điều đó bằng hai vòng lồng nhau. Vòng ngoài chia dữ liệu thành $k_{\text{ngoài}}$ fold. Với mỗi fold ngoài, toàn bộ quy trình chọn (CV vòng trong trên phần huấn luyện ngoài, chọn siêu tham số, fit lại trên cả phần huấn luyện ngoài) chạy như thể fold ngoài không tồn tại; rồi mô hình kết quả được đo trên fold ngoài. Vòng trong cùng bước fit lại chính là quy trình chọn $\lambda$ năm bước của mục 4.1, bài 3, với fold ngoài đóng vai tập kiểm tra.

Trong thí nghiệm trên, nested CV cho **1,149**, gần sự thật 1,121 (hơi bi quan vì mỗi lần chỉ dùng 80 % dữ liệu). Nested CV đo sai số của **cả quy trình chọn rồi fit**; siêu tham số cuối cùng vẫn chọn bằng CV thường trên toàn bộ dữ liệu.

Khi chỉ chọn giữa vài giá trị $\lambda$ của ridge, mức lạc quan thường nhỏ. Nó lớn khi không gian lựa chọn lớn: nhiều đặc trưng, nhiều kiến trúc, nhiều vòng sửa prompt nhìn vào cùng một tập. Một nhóm thử 50 biến thể prompt trên cùng 200 câu validation rồi báo điểm của biến thể tốt nhất đang làm đúng thí nghiệm trên. Mục 12.1, bài 1 ước lượng mức lạc quan đó từ số cấu hình đã thử và nhiễu giữa các seed.

:::question nested-order

## Độ bất định của ước lượng CV

Hai điểm cần biết về chính ước lượng CV. Thứ nhất, CV ước lượng sai số **kỳ vọng** của quy trình trên những bộ dữ liệu cỡ $n$, không phải sai số của mô hình cụ thể fit trên bộ dữ liệu ta đang có. Trong thí nghiệm 2 000 bộ dữ liệu ở trên, tương quan giữa ước lượng 10-fold và sai số thật của chính mô hình đó là 0,001; với mọi cách chia khác cũng dưới 0,02 về trị tuyệt đối.

Sai số thật của từng mô hình dao động ít (độ lệch chuẩn 0,22) so với nhiễu của ước lượng (0,70), nên CV không phân biệt được bộ dữ liệu nào cho mô hình tốt hơn. Bates, Hastie và Tibshirani (2023) phân tích hiện tượng này cho mô hình tuyến tính.

Thứ hai, sai số chuẩn "ngây thơ" $\text{sd}(\text{điểm từng fold})/\sqrt{k}$ đánh giá thấp độ bất định, vì các fold dùng chung dữ liệu huấn luyện nên điểm của chúng không độc lập. Với 5-fold ở trên, sai số chuẩn ngây thơ trung bình 0,60, còn độ lệch chuẩn thật của ước lượng là 0,74. Quy tắc một sai số chuẩn (mục 4.1, bài 3) dùng chính sai số chuẩn ngây thơ này, nên nó là một quy tắc kinh nghiệm, không phải một kiểm định có mức ý nghĩa xác định.

Không có ước lượng không chệch nào cho phương sai của k-fold CV (Bengio và Grandvalet, 2004). Thực tế: báo sai số chuẩn theo fold kèm ghi chú rằng nó lạc quan; lặp lại CV với nhiều cách xáo trộn để thấy phần nhiễu do cách chia; và khi so hai mô hình, dùng **cùng** các fold cho cả hai rồi so cặp (mục 3.3, bài 1), vì phần lớn nhiễu do cách chia triệt tiêu trong hiệu.

## Bài tập

Bài tập cài đặt các bộ sinh chỉ số và vòng CV bằng NumPy, trên một mô hình ridge cho sẵn:

- `kfold_splits`, `stratified_kfold_splits`, `group_kfold_splits`, `time_series_splits`: bốn cách chia với hợp đồng chính xác (cỡ fold, thứ tự xáo trộn, cách chia vòng tròn, cách xếp nhóm, khoảng đệm).
- `cross_val_mse`: sai số từng fold, trung bình và sai số chuẩn, chỉ fit trên phần huấn luyện.
- `select_lambda`: chọn $\lambda$ bằng CV.
- `nested_cv_mse`: nested CV cho quy trình "chọn $\lambda$ rồi fit".

Test kiểm tra chỉ số của từng cách chia theo đúng hợp đồng, kiểm rằng nhãn của tập kiểm tra không ảnh hưởng tới lần fit, rằng chọn đặc trưng trên toàn bộ dữ liệu làm nhiễu trông như dự đoán được, và rằng điểm CV tốt nhất của vòng trong lạc quan hơn nested CV.

:::exercise cross-validation

## Tóm tắt

- Dữ liệu đã dùng để chọn không còn cho con số trung thực: cấu hình tốt nhất thắng một phần nhờ nhiễu. Tập kiểm tra chỉ dùng một lần.
- Mọi bước học từ dữ liệu nằm trong từng fold. Khử trùng lặp trước khi chia, giữ mỗi nhóm trọn một phía, và để tập kiểm tra đi sau khi dữ liệu có thứ tự thời gian.
- 5 hay 10 fold là mặc định hợp lý. Sai số chuẩn tính từ các fold vẫn lạc quan, vì chúng dùng chung dữ liệu huấn luyện.
- Nested CV đo cả quy trình chọn rồi fit, cần nhất khi không gian lựa chọn lớn. Mục 12.1, bài 1 ước lượng mức lạc quan từ số cấu hình đã thử.
