# Cây quyết định

Mô hình tuyến tính của mục 4.1 cộng các đặc trưng lại với trọng số cố định. Nhiều quan hệ trong hệ thống thật không có dạng đó. Thời gian chạy một kernel matmul nhảy bậc khi tile không còn vừa bộ nhớ chia sẻ, một request bị timeout khi prompt dài **và** batch đã đầy, lỗi chỉ xuất hiện với một tổ hợp phiên bản driver và GPU. Đó là ngưỡng và tương tác, thứ mà một mô hình tuyến tính chỉ học được khi ta tự tạo đặc trưng cho nó. **Cây quyết định** (decision tree) học thẳng các ngưỡng đó từ dữ liệu bằng một chuỗi câu hỏi "đặc trưng $j$ có $\le t$ không?".

Một cây đơn lẻ ít khi là mô hình tốt nhất, nhưng nó là viên gạch của random forest và gradient boosting (bài 2), hai phương pháp vẫn thắng trên phần lớn dữ liệu bảng, kể cả dữ liệu mà người làm hệ thống LLM gặp hằng ngày: log request, cấu hình kernel, số đo benchmark.

## Một cây là một hàm hằng từng khúc

Cây nhị phân chia không gian đặc trưng bằng các câu hỏi lồng nhau. Mỗi **nút trong** (internal node) giữ một cặp (đặc trưng $j$, ngưỡng $t$): dòng (một mẫu, tức một hàng của bảng dữ liệu) có $x_j \le t$ đi sang trái, còn lại sang phải. Mỗi **lá** (leaf) giữ một giá trị dự đoán. Dự đoán cho một dòng là đi từ gốc xuống tới lá, mỗi nút một phép so sánh, nên tốn $O(\text{độ sâu})$ thời gian.

Các lá chia không gian thành những hình hộp có cạnh song song trục tọa độ, và trên mỗi hộp cây trả về một hằng số. Với hồi quy, hằng số tốt nhất theo bình phương sai số là trung bình của $y$ trong lá; với phân loại, đó là tỉ lệ các lớp trong lá, và nhãn dự đoán là lớp chiếm đa số.

Hai tính chất thực dụng theo ngay từ định nghĩa. Cây **bất biến với mọi phép biến đổi đơn điệu** của từng đặc trưng: lấy log của độ dài prompt hay đo thời gian bằng giây thay vì mili giây cho cùng cách chia dữ liệu huấn luyện (chỉ giá trị ngưỡng dịch theo), nên không cần chuẩn hóa đặc trưng như gradient descent ở mục 4.1, bài 1. Và cây **không ngoại suy**: ngoài vùng dữ liệu huấn luyện, dự đoán đứng yên ở giá trị của lá biên. Một cây học latency cho batch từ 1 tới 64 sẽ dự đoán batch 512 bằng đúng giá trị của batch 64.

## Độ không thuần

Cây được dựng từ trên xuống: ở mỗi nút, chọn phép chia làm hai nút con "thuần" nhất. Độ đo cho mức pha trộn trong một nút gọi là **độ không thuần** (impurity). Với tỉ lệ lớp $p_k$ trong nút:

$$\text{Gini} = 1 - \sum_k p_k^2 = \sum_k p_k(1 - p_k), \qquad H = -\sum_k p_k \log_2 p_k.$$

Gini là xác suất hai dòng lấy ngẫu nhiên (có hoàn lại) từ nút mang hai nhãn khác nhau. $H$ là entropy của mục 2.3, bài 3. Với hồi quy, độ không thuần là phương sai của $y$ trong nút, và tổng bình phương sai số quanh trung bình (sum of squared errors, SSE) là phương sai nhân số dòng.

Một phép chia nút $n$ dòng thành hai con $n_L$, $n_R$ được chấm bằng mức giảm độ không thuần có trọng số, gọi là **gain**:

$$\Delta = I(\text{cha}) - \frac{n_L}{n} I(L) - \frac{n_R}{n} I(R).$$

Với entropy, $\Delta$ là **information gain**, đúng bằng thông tin tương hỗ giữa nhãn và câu hỏi "$x_j \le t$?" trên dữ liệu của nút (mục 2.3, bài 3).

Ví dụ tính tay: nút có 10 dòng, 6 lớp A và 4 lớp B. Gini $= 1 - 0{,}36 - 0{,}16 = 0{,}48$, entropy $= 0{,}971$ bit. Phép chia tách được 4 dòng A sang trái (thuần), bên phải còn 2 A và 4 B: Gini phải $= 1 - 1/9 - 4/9 = 0{,}444$, Gini có trọng số $= 0{,}6 \cdot 0{,}444 = 0{,}267$, gain $0{,}213$. Entropy phải $= 0{,}918$ bit, information gain $= 0{,}971 - 0{,}6 \cdot 0{,}918 = 0{,}420$ bit. Hai độ đo gần như luôn chọn cùng một phép chia; Gini không cần log nên rẻ hơn, và là mặc định của CART (Classification and Regression Trees, Breiman và cộng sự, 1984).

**Một công thức cho cả ba.** Viết Gini thành $\sum_k p_k(1-p_k)$ thì thấy nó là tổng phương sai của các biến chỉ thị one-hot $[y = k]$. Vậy Gini và phương sai là cùng một thứ: phương sai của một vector mục tiêu, vô hướng $y$ cho hồi quy, one-hot cho phân loại. Nhân độ không thuần với số dòng để làm việc với tổng thay vì trung bình. Gọi $S$ là tổng các vector mục tiêu của nút, thì $n \cdot \text{Var} = \sum_i \lVert y_i \rVert^2 - \lVert S \rVert^2 / n$. Số hạng đầu không đổi khi chia, nên

$$\text{gain} = \frac{\lVert S_L \rVert^2}{n_L} + \frac{\lVert S_R \rVert^2}{n_R} - \frac{\lVert S \rVert^2}{n},$$

tính bằng đơn vị tổng (SSE với hồi quy, $n \cdot \text{Gini}$ với phân loại). Kiểm tra trên ví dụ trên, với $S$ là vector đếm lớp: $(16 + 0)/4 + (4 + 16)/6 - (36 + 16)/10 = 4 + 3{,}333 - 5{,}2 = 2{,}133$, đúng bằng $10 \times 0{,}213$. Entropy không có dạng này, nhưng vẫn tính được từ số đếm lớp ở hai bên.

:::question gini-gain

## Tìm điểm cắt tốt nhất: sắp xếp và tổng tiền tố

Với một đặc trưng có $n$ giá trị, chỉ những ngưỡng nằm giữa hai giá trị khác nhau liền kề mới cho phép chia khác nhau: có nhiều nhất $n - 1$ ứng viên. Cách ngây thơ là với mỗi ứng viên, tách dữ liệu và tính lại độ không thuần hai bên: $O(n)$ mỗi ứng viên, $O(n^2)$ mỗi đặc trưng.

Công thức gain ở trên chỉ cần $S_L$ và $n_L$, và $S_R = S - S_L$. Sắp xếp các dòng theo $x_j$ (mục 1.2, bài 1), thì $S_L$ của phép chia "$i$ dòng đầu sang trái" là **tổng tiền tố** (prefix sum) thứ $i$ của các vector mục tiêu đã sắp. Một lần `cumsum` cho gain của mọi ứng viên, nên chi phí là $O(n \log n)$ cho sắp xếp cộng $O(nk)$ cho phần còn lại, với $k$ là số chiều của vector mục tiêu. Ngưỡng thường lấy ở giữa hai giá trị liền kề; các vị trí có hai giá trị bằng nhau phải bị loại, vì không ngưỡng nào tách được chúng.

Thời gian tìm điểm cắt trên một đặc trưng (hồi quy, Python với NumPy, đo trên laptop; mỗi ô là thời gian nhỏ nhất của ít nhất 5 lần chạy sau một lần chạy làm nóng, hai lượt đo lệch nhau dưới 15 %):

| $n$ | duyệt từng ngưỡng, $O(n^2)$ | sắp xếp + tổng tiền tố | tỉ lệ |
|---|---|---|---|
| 1 000 | 30 ms | 0,12 ms | khoảng 250× |
| 4 000 | 0,6–0,7 s | 0,5 ms | khoảng 1 300× |
| 16 000 | 9,3–9,6 s | 2,4 ms | khoảng 4 000× |

Duyệt từng ngưỡng tăng xấp xỉ theo $n^2$ (gấp 13–23 lần khi $n$ gấp 4), tổng tiền tố gần tuyến tính (gấp 4–5 lần), nên tỉ lệ tăng theo $n$.

Hai cách cho cùng gain tới chữ số cuối in ra. Có hai chi tiết số học cần giữ. Trừ trung bình của $y$ trong nút trước khi cộng dồn: không trừ thì $\lVert S_L\rVert^2/n_L$ và $\lVert S\rVert^2/n$ là hai số lớn gần bằng nhau và phép trừ mất chữ số có nghĩa (triệt tiêu khi trừ, mục 2.6, bài 2). Và điểm giữa $(a + b)/2$ của hai float liền kề có thể làm tròn đúng bằng $b$; khi đó dòng mang giá trị $b$ cũng sang trái, nên phải dùng chính $a$ làm ngưỡng.

:::question prefix-gain

Các thư viện gradient boosting đi xa hơn một bước. XGBoost (với `tree_method="hist"`) và LightGBM chia mỗi đặc trưng thành một số khoảng (bin) cố định một lần trước khi huấn luyện, với biên các bin đặt gần theo phân vị của dữ liệu: tối đa 256 bin ở XGBoost và 255 ở LightGBM (tham số `max_bin`). Khi đó ở mỗi nút chỉ cần cộng số liệu vào một histogram ($O(n)$, không sắp xếp) rồi quét các bin. Tìm điểm cắt chỉ còn gần đúng tới độ rộng một bin, nhưng thường không làm kết quả kém đi.

Cả hai thư viện còn dùng **histogram subtraction**: chỉ dựng histogram cho nút con ít dòng hơn, histogram của nút con kia bằng histogram của cha trừ đi nó, nên mỗi lần chia chỉ phải đọc lại nhiều nhất một nửa số dòng của nút cha.

## Tăng trưởng tham lam và vì sao không tối ưu

Dựng cây là đệ quy: tìm phép chia có gain lớn nhất trên mọi đặc trưng, chia, làm lại với từng nút con cho tới khi gặp điều kiện dừng. Mỗi bước chỉ nhìn một tầng. Đây là thuật toán **tham lam** (greedy), và nó không tìm ra cây tốt nhất: tìm cây nhị phân tối ưu là bài toán NP-đầy đủ (Hyafil và Rivest, 1976), nên các thư viện phổ biến đều dùng cách tham lam. Cây tối ưu chỉ tìm được với độ sâu nhỏ và đặc trưng đã rời rạc hóa, bằng các thuật toán chuyên biệt như GOSDT hay MurTree.

Ví dụ kinh điển là XOR: hai đặc trưng phân phối đều trên $[-1, 1]$, nhãn bằng 1 khi $x_1$ và $x_2$ khác dấu. Cây độ sâu 2 với ngưỡng 0 ở cả hai tầng phân loại đúng hoàn toàn. Nhưng ở gốc, mỗi phép chia theo **một** đặc trưng đều để lại hai nửa có tỉ lệ lớp gần 50/50, gain bằng 0 về kỳ vọng. Trên đúng 4 điểm $(0, 0), (0, 1), (1, 0), (1, 1)$ với nhãn XOR, mọi phép chia ở gốc có gain đúng bằng 0.

Với quy tắc chỉ chia khi gain > 0, như cây trong bài tập, cây dừng ngay ở một lá. scikit-learn (mặc định `min_impurity_decrease=0`) chấp nhận cả phép chia có gain bằng 0, nên trên 4 điểm này nó vẫn chia ở gốc và tới được cây đúng ở độ sâu 2; nhưng phép chia ở gốc khi đó được chọn không dựa vào thông tin nào.

Với 400 điểm lấy ngẫu nhiên, gain ở gốc chỉ còn là nhiễu lấy mẫu. Cây tham lam chọn $x_2 \le 0{,}89$: một phép chia gần mép, chỉ cắt bỏ một dải hẹp. Kết quả đo được:

| độ sâu tối đa | số nút | accuracy trên tập huấn luyện |
|---|---|---|
| 1 | 3 | 53,0 % |
| 2 | 7 | 59,8 % |
| 3 | 11 | 93,5 % |
| 6 | 15 | 100 % |

Cây tham lam vẫn tới được 100 %, nhưng cần 8 lá thay vì 4, và ở độ sâu 2 thì kém xa cây tối ưu cùng độ sâu. Bài học thực dụng: cây tham lam không thấy **tương tác thuần túy**, tức khi không đặc trưng nào riêng lẻ mang thông tin. Tương tác thuần như XOR hiếm gặp; khi nghi có, thêm một đặc trưng tạo ra (tích, hiệu, tỉ số) thường là đủ.

:::question greedy-xor

## Khi nào dừng: độ sâu, số dòng mỗi lá, tỉa cây

Không giới hạn gì, cây chia tới khi mỗi lá thuần, thường là mỗi lá một dòng: sai số huấn luyện bằng 0, và lá đó chỉ là giá trị nhiễu của một dòng. Đo trên $y = \sin(2\pi x_1) + 0{,}5 x_2 + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, 0{,}3^2)$, 5 đặc trưng (3 đặc trưng nhiễu), 500 dòng huấn luyện và 5 000 dòng mới. Mức sàn của MSE là phương sai nhiễu 0,09:

| giới hạn | số lá | MSE huấn luyện | MSE dữ liệu mới |
|---|---|---|---|
| độ sâu 1 | 2 | 0,203 | 0,201 |
| độ sâu 2 | 4 | 0,167 | 0,164 |
| độ sâu 3 | 8 | 0,105 | 0,131 |
| độ sâu 4 | 16 | 0,082 | **0,127** |
| độ sâu 6 | 60 | 0,048 | 0,140 |
| độ sâu 8 | 161 | 0,025 | 0,161 |
| độ sâu 20 (không giới hạn) | 500 | 0,000 | 0,191 |
| ≥ 5 dòng mỗi lá | 80 | 0,040 | 0,144 |
| ≥ 20 dòng mỗi lá | 18 | 0,077 | **0,113** |

Cùng hình chữ U của mục 4.1, bài 3 (validation curve, mục 4.2, bài 3): sai số huấn luyện luôn giảm theo độ phức tạp, sai số mới giảm rồi tăng. Ràng buộc số dòng tối thiểu mỗi lá (`min_samples_leaf`) ở đây tốt hơn giới hạn độ sâu, vì nó cho phép nhánh nhiều dữ liệu đi sâu mà nhánh ít dữ liệu dừng ở nông. Mọi siêu tham số này được chọn trên validation hay cross-validation, như mục 4.2, bài 1.

**Tỉa cây theo cost-complexity.** **Dừng trước** (giới hạn độ sâu hay số dòng mỗi lá, pre-pruning) có một nhược điểm: một phép chia có gain nhỏ có thể mở đường cho những phép chia rất tốt bên dưới, như ở XOR. CART làm ngược lại: dựng cây lớn rồi tỉa. Với cây $T$ có $|T|$ lá và sai số huấn luyện $R(T)$, cực tiểu

$$R_\alpha(T) = R(T) + \alpha |T|.$$

Thay nhánh con $T_t$ gốc ở nút $t$ bằng một lá thì $R$ tăng $R(t) - R(T_t)$ và số lá giảm $|T_t| - 1$. Hai cây có $R_\alpha$ bằng nhau khi

$$\alpha_{\text{eff}}(t) = \frac{R(t) - R(T_t)}{|T_t| - 1}.$$

Thuật toán cắt mắt xích yếu nhất (**weakest link**): lần lượt cắt nút trong có $\alpha_{\text{eff}}$ nhỏ nhất, được một dãy cây lồng nhau từ cây đầy đủ tới chỉ còn gốc, mỗi cây tối ưu cho một khoảng $\alpha$. Chọn $\alpha$ trên validation. scikit-learn cài đặt đúng cách này qua tham số `ccp_alpha`.

:::question ccp-alpha

## Đặc trưng hạng mục và giá trị thiếu

**Đặc trưng hạng mục** (categorical) như tên model, loại GPU hay ngôn ngữ của prompt không có thứ tự tự nhiên. Với $q$ hạng mục có $2^{q-1} - 1$ cách chia thành hai nhóm: 511 cách với $q = 10$. Với hồi quy và phân loại nhị phân có một kết quả cổ điển (Fisher, 1958; Breiman và cộng sự, 1984): sắp các hạng mục theo trung bình của $y$ (hay tỉ lệ lớp dương) trong từng hạng mục, thì phép chia tối ưu luôn là một điểm cắt trên thứ tự đó. Chỉ còn $q - 1 = 9$ ứng viên, và lại dùng được tổng tiền tố.

Kết quả này không mở rộng cho phân loại nhiều lớp, nơi không có một thứ tự đảm bảo tối ưu và thư viện phải dùng heuristic. LightGBM sắp hạng mục theo thống kê gradient theo cùng ý tưởng.

Đổi lại, hạng mục nhiều giá trị (user id, prompt template id) dễ quá khớp: với đủ nhiều hạng mục, luôn có cách gom chúng để tách nhiễu trên tập huấn luyện. Gộp các hạng mục hiếm thành "khác", hay đặt số dòng tối thiểu mỗi lá, là cách phòng ngừa thường dùng. One-hot thì an toàn hơn nhưng mỗi phép chia chỉ tách một hạng mục khỏi phần còn lại, nên cây phải sâu hơn.

**Giá trị thiếu** có ba cách xử lý chính. CART gốc dùng **surrogate split**: khi thiếu $x_j$, dùng một đặc trưng khác có phép chia gần giống nhất. XGBoost học một **hướng mặc định** cho mỗi nút: thử đưa mọi dòng thiếu sang trái rồi sang phải, giữ hướng cho gain lớn hơn. Cách thô nhất là điền một giá trị ngoài miền (như $-1$ cho một độ dài) để cây tự tách nhóm thiếu ra. Ở cả ba cách, việc thiếu tự nó trở thành thông tin, và điều đó thường đúng: một trường log bị trống hiếm khi trống ngẫu nhiên.

:::question categorical-missing

## Độ chệch và phương sai của một cây

Cây sâu có **phương sai cao**: đổi vài dòng huấn luyện có thể đổi một phép chia gần gốc, và cả nửa cây bên dưới đổi theo. Đo trên dữ liệu của bảng trên: fit 200 cây trên 200 mẫu bootstrap của cùng 500 dòng (mục 3.3, bài 1; bootstrap xấp xỉ việc lấy tập huấn luyện mới, mục 4.2, bài 3), rồi lấy phương sai của dự đoán tại 2 000 điểm cố định. Cây không giới hạn độ sâu có phương sai dự đoán trung bình 0,095, ngang phương sai nhiễu 0,09: mỗi lá chép lại nhiễu của một dòng. Cây độ sâu 3 chỉ có 0,029, đổi lại độ chệch lớn hơn.

Đây là đánh đổi độ chệch và phương sai mà mục 4.2, bài 3 phân tích. Bài 2 tận dụng chính phương sai cao này: trung bình nhiều cây sâu giữ độ chệch thấp mà giảm phương sai.

Cây còn có một **độ chệch về hình dạng**: biên quyết định chỉ gồm các đoạn song song trục. Biên chéo $x_1 > x_2$, mà hồi quy logistic học đúng chỉ với hai hệ số, phải được xấp xỉ bằng bậc thang. Đo với 2 000 dòng huấn luyện và 20 000 dòng mới:

| độ sâu | số lá | accuracy dữ liệu mới |
|---|---|---|
| 2 | 4 | 85,6 % |
| 4 | 16 | 94,1 % |
| 6 | 38 | 97,4 % |
| 8 | 45 | 97,9 % |

Cây dùng 45 lá cho một biên mà mô hình tuyến tính mô tả bằng hai số, và vẫn sai 2 %. Khi biết biên có dạng tổ hợp tuyến tính, thêm đặc trưng $x_1 - x_2$ thì một phép chia là đủ.

## Độ quan trọng của đặc trưng

Một câu hỏi hay gặp sau khi huấn luyện: đặc trưng nào quan trọng? Có hai cách đo phổ biến, và chúng trả lời hai câu hỏi khác nhau.

**Impurity importance** (mean decrease in impurity, MDI) cộng gain của mọi phép chia dùng đặc trưng $j$ rồi chuẩn hóa cho tổng bằng 1. Nó rẻ, có sẵn sau khi dựng cây, nhưng tính **trên dữ liệu huấn luyện**. Đặc trưng nhiều giá trị khác nhau (số thực liên tục, id) có nhiều ngưỡng để thử, nên luôn tìm được phép chia tách nhiễu ở các nút sâu, và gain của những phép chia quá khớp đó đều được cộng vào độ quan trọng của nó.

**Permutation importance** đo sai số tăng bao nhiêu khi xáo ngẫu nhiên cột $j$, giữ nguyên các cột khác: xáo cột cắt đứt liên hệ giữa $x_j$ và $y$ mà giữ nguyên phân phối của $x_j$. Đo trên **dữ liệu mới**, nó trả lời câu hỏi "mô hình dựa vào $x_j$ bao nhiêu để dự đoán đúng".

Thí nghiệm: $y = 2 \cdot \text{signal} + \varepsilon$ với signal là một đặc trưng nhị phân, cộng một đặc trưng nhiễu liên tục không liên quan gì tới $y$; 1 000 dòng huấn luyện, 1 000 dòng mới. Permutation importance là mức tăng MSE, lấy trung bình 5 lần xáo:

| độ sâu | impurity (signal; nhiễu) | permutation trên tập huấn luyện | permutation trên dữ liệu mới | MSE dữ liệu mới |
|---|---|---|---|---|
| 2 | 0,986; 0,014 | 1,83; 0,03 | 1,92; 0,01 | 1,07 |
| 8 | 0,768; 0,232 | 2,17; 0,59 | 1,87; −0,01 | 1,31 |
| 20 | 0,502; **0,498** | 2,79; 1,89 | 1,95; 0,12 | 1,86 |

Cây càng sâu, impurity importance càng chia đều cho đặc trưng nhiễu, tới gần một nửa ở độ sâu 20. Permutation importance trên chính tập huấn luyện mắc cùng lỗi, vì cây đã học thuộc nhiễu đó. Chỉ permutation importance trên dữ liệu mới cho bức tranh đúng: đặc trưng nhiễu gần 0, signal khoảng 1,9.

Permutation importance cũng có bẫy riêng. Với **hai đặc trưng tương quan mạnh** (độ dài prompt tính bằng token và bằng ký tự), xáo một cột thì mô hình vẫn đọc được thông tin từ cột kia, nên cả hai cùng có vẻ không quan trọng. Xáo cột cũng tạo ra những tổ hợp không có thật trong dữ liệu (prompt 10 token nhưng 5 000 ký tự), và mô hình bị hỏi ở vùng nó chưa từng thấy. Và mọi độ đo ở đây nói về **mô hình**, không về quan hệ nhân quả trong hệ thống: "timeout phụ thuộc mạnh vào batch size" trong mô hình không có nghĩa là giảm batch size sẽ giảm timeout.

:::question importance-pitfalls

:::question tree-facts

## Bài tập

Bài tập cài đặt một cây CART cho cả hồi quy (`"mse"`) và phân loại (`"gini"`) bằng NumPy:

- `best_split_on_feature` và `best_split`: điểm cắt tốt nhất bằng sắp xếp và tổng tiền tố, với quy tắc phá hòa và cách đặt ngưỡng chính xác.
- `build_tree`: dựng cây tham lam có giới hạn độ sâu và số dòng mỗi lá, lưu thành các mảng song song theo thứ tự preorder.
- `apply` và `predict`: đưa nhiều dòng xuống cây cùng lúc.
- `impurity_importance` và `permutation_importance`.

Test so điểm cắt với cách thử từng ngưỡng một, kiểm rằng tìm điểm cắt trên một đặc trưng tốn cỡ một lần sắp xếp, rằng mỗi nút dùng đúng phép chia tốt nhất trên các dòng của nó, và rằng một đặc trưng nhiễu trông quan trọng theo impurity importance nhưng không theo permutation importance trên dữ liệu mới.

:::exercise tree-builder

## Tóm tắt

- Cây học ngưỡng và tương tác, không cần chuẩn hóa, nhưng không ngoại suy: ngoài miền dữ liệu, dự đoán đứng yên ở lá biên.
- Gain tính được từ tổng tiền tố của mục tiêu đã sắp theo đặc trưng, nên mỗi đặc trưng tốn $O(n \log n)$ thay vì $O(n^2)$.
- Cây tham lam chỉ nhìn một tầng nên không thấy tương tác thuần túy như XOR; khi nghi có, tạo thêm đặc trưng.
- Cây sâu chép lại nhiễu: giới hạn số dòng mỗi lá hay tỉa theo $\alpha$, và chọn mức đó trên validation.
- Impurity importance thổi phồng đặc trưng nhiều giá trị; đo permutation importance trên dữ liệu mới. Bài 2 lấy trung bình nhiều cây để giảm phương sai.
