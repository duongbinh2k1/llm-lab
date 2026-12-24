# Theo dõi thí nghiệm

Ba tuần sau một đợt thử, câu hỏi thường gặp nhất là: "con số 2,65 này từ đâu ra, và chạy lại có được không?" Không ai trả lời được thì đó chưa phải là kết quả. Bài này nói về hai việc: ghi đủ để **chạy lại** và **so sánh**, rồi đọc kết quả mà không tự lừa mình. Các số đo trong bài đến từ gần bốn nghìn lần huấn luyện nhỏ.

## Điều gì xác định một lần chạy

Một **lần chạy** (run) là một lần thực hiện chương trình huấn luyện. Năm thứ quyết định các con số của nó:

| Thành phần | Ghi gì | Lỗi hay gặp |
|---|---|---|
| Code | commit, cùng digest của thay đổi chưa commit | chỉ ghi commit trong khi thư mục đang sửa dở |
| Cấu hình | bản **đã phân giải**, gồm cả giá trị mặc định | chỉ ghi các cờ gõ ở dòng lệnh |
| Dữ liệu | hash của snapshot (mục 11.1, bài 2) | ghi đường dẫn, rồi tệp ở đó bị thay |
| Môi trường | digest của image hay lock file (mục 0.3) | ghi "PyTorch 2" |
| Seed | mọi seed: khởi tạo, thứ tự dữ liệu, dropout | một seed, còn bộ sinh khác thì không đặt |

Mục 0.2, bài 1 đã chỉ cách chụp cả cây mã nguồn đang sửa thành một commit. MLflow 3.19.0 tự gắn commit, nhánh và địa chỉ kho, nhưng mặc định không báo thư mục còn thay đổi chưa commit.

Vì sao phải phân giải cấu hình? Lần chạy tháng trước không ghi `weight_decay` vì dùng mặc định. Tháng này mặc định đổi từ 0,01 thành 0,1. Hai cấu hình trông y hệt mà là hai thí nghiệm khác nhau.

Đủ năm thứ vẫn chưa bảo đảm giống từng bit (điều kiện ở mục 5.3, bài 3). Mục tiêu thực tế là chạy lại cho kết quả nằm trong nhiễu giữa các seed.

### Hash của cấu hình

Để hỏi "đã chạy cấu hình này chưa", ta cần một tên không phụ thuộc cách viết. Đưa cấu hình về **dạng chuẩn** (canonical form) rồi lấy SHA-256: JSON với khóa sắp thứ tự ở mọi tầng, không khoảng trắng thừa, một cách mã hóa ký tự. Ba chi tiết:

- **Số.** `1` và `1.0` cho hai văn bản khác nhau, nên hai hash khác nhau. Bộ phân giải cấu hình phải ép kiểu trước. Nếu nhiều ngôn ngữ cùng tính hash, dùng một đặc tả như RFC 8785 (JSON Canonicalization Scheme) thay vì tin rằng các thư viện in số giống nhau.
- **Thứ JSON không giữ được** thì báo lỗi. `json.dumps` của Python lặng lẽ đổi khóa `1` thành `"1"` và viết ra `NaN`, vốn không phải JSON.
- **Cái gì đứng ngoài hash.** Tên lần chạy, thư mục đầu ra, số bước giữa hai lần ghi nhật ký không đổi kết quả. Hãy liệt kê những khóa **bị bỏ qua**, đừng liệt kê những khóa được tính: khóa mới mà quên khai báo thì cùng lắm tách hai lần chạy giống nhau; làm ngược lại thì hai lần chạy khác nhau bị gộp làm một.

Seed đứng riêng. Hash của bốn thứ còn lại là **id nhóm**; các lần chạy cùng nhóm chỉ khác seed, và nhóm là thứ ta so sánh.

:::question config-hash

## Nhật ký số đo sống sót qua sự cố

Nhật ký là một tệp **chỉ ghi thêm** (append-only), mỗi dòng một JSON: lần thử (attempt), bước, thời điểm, các số đo. Chỉ ghi thêm thì tiến trình chết giữa chừng không làm hỏng những gì đã ghi. Nó để lại nhiều nhất một thứ dở dang: **dòng cuối bị đứt**.

Quy ước: một dòng chỉ tồn tại khi có ký tự xuống dòng ở cuối. Bộ đọc bỏ phần sau ký tự xuống dòng cuối cùng, kể cả khi nó tình cờ parse được. Dòng hỏng ở **giữa** tệp thì khác: tiến trình chết không gây ra được nó, nên phải báo lỗi chứ không bỏ qua. Trước khi ghi tiếp, phải cắt phần đứt đi, nếu không dòng mới dính vào nó và cả hai cùng hỏng.

**Chạy tiếp không lặp bước.** Lần thử 1 ghi tới bước 300 rồi chết; checkpoint gần nhất ở bước 200. Lần thử 2 chạy lại từ 200 và ghi bước 210, 220… lần nữa. Vẽ thẳng tệp ra thì mỗi bước từ 210 tới 300 có hai giá trị. Vì vậy mỗi lần thử mở đầu bằng dòng "bắt đầu từ bước $s$", và bộ đọc áp một luật: gặp dòng đó thì bỏ mọi giá trị đã có ở bước lớn hơn $s$. Tệp vẫn giữ đủ lịch sử, còn đường số đo như chưa từng bị ngắt.

Luật này cần hai điều kiện mà bài tập để cho người gọi giữ:

- **Vẫn là lần chạy đó.** Ghi id nhóm và seed vào dòng bắt đầu, và từ chối chạy tiếp khi chúng khác dòng đầu tệp. Cấu hình, dữ liệu hay code đã đổi là một lần chạy mới.
- **Mỗi tệp một người ghi.** Nếu lần thử 1 tưởng đã chết mà vẫn ghi, đường số đo trộn giá trị của hai lần thử và không có gì báo lỗi. Vì vậy mỗi lần thử giữ khóa của tệp suốt lúc chạy; không lấy được khóa thì đừng chạy.

**Mất điện khác với tiến trình chết.** Dữ liệu vừa `write` có thể còn nằm trong page cache, nên mất điện có thể làm mất hay hỏng cả những dòng tưởng đã ghi. Nếu máy tắt sau khi checkpoint 200 đã xuống đĩa mà nhật ký mới tới 180, lần sau chạy tiếp từ 200 và các bước 190, 200 mất hẳn. Vì vậy `flush` rồi `fsync` nhật ký **trước** khi công bố checkpoint, và lưu vị trí của các bộ sinh cùng checkpoint (mục 5.3, bài 3).

**Bước và thời gian** trả lời hai câu hỏi. Loss theo bước so hai cách tối ưu; loss theo thời gian hay theo số token so chi phí. Thời gian giữa dòng đầu và dòng cuối tính cả lúc máy nằm chờ, nên hãy cộng thời gian của từng lần thử, kể cả phần làm lại.

:::question resume-curve

**Artifact** (checkpoint, tokenizer, mẫu sinh) lưu theo digest của nội dung, và nhật ký chỉ ghi digest. Hai lần chạy ra cùng tệp thì tốn chỗ một lần, và ghi đè `best.pt` luôn để lại dấu.

**Đừng ghi:**

- **Bí mật.** Chép cả biến môi trường hay cả dòng lệnh vào nhật ký là cách phổ biến để khóa API nằm vĩnh viễn trong một tệp nhiều người đọc được. Ghi theo danh sách cho phép. Cấu hình được ghi trọn vẹn, nên phải thay mỗi giá trị bí mật bằng **tên** của nó **trước khi** tính hash và ghi; nhờ vậy đổi khóa cũng không đổi id nhóm. Bản chụp mã nguồn cũng rò: `git add -A` lấy cả `.env` nếu `.gitignore` thiếu nó. Lỡ ghi thì đổi khóa; xóa dòng không đủ.
- **Dữ liệu cá nhân.** Mẫu sinh và ví dụ loss cao thường chứa nguyên văn prompt của người dùng. Ghi id của mẫu, để quyền đọc và yêu cầu xóa vẫn áp dụng ở kho gốc. Hash của địa chỉ email không ẩn danh được nó: ai có danh sách email đều tính lại được.

## Người thắng trông đẹp hơn sự thật

Bạn thử $k$ cấu hình, mỗi cấu hình một seed, và báo điểm của cấu hình tốt nhất. Con số đó lạc quan (mục 4.2, bài 1). Lạc quan **bao nhiêu**?

Quy ước điểm cao là tốt. Cấu hình $i$ có điểm thật (trung bình trên mọi seed) $\theta_i$, và ta đo $X_i = \theta_i + \varepsilon_i$. Giả sử độc lập và chuẩn: $\theta_i \sim \mathcal N(\mu, \tau^2)$ là chênh lệch **thật** giữa các cấu hình, $\varepsilon_i \sim \mathcal N(0, \sigma^2)$ là nhiễu giữa các seed.

**Bước 1: kỳ vọng của số lớn nhất.** Với $k$ biến chuẩn tắc độc lập $Z_i$, số lớn nhất không vượt $x$ khi cả $k$ số không vượt $x$, nên hàm phân phối của nó là $\Phi(x)^k$, với $\Phi$ và $\varphi$ là hàm phân phối và mật độ của phân phối chuẩn tắc. Lấy đạo hàm được mật độ $k\,\varphi(x)\Phi(x)^{k-1}$, và

$$e_k = \mathbb{E}\big[\max_i Z_i\big] = \int x\, k\,\varphi(x)\,\Phi(x)^{k-1}\,dx .$$

| $k$ | 2 | 4 | 8 | 16 | 32 | 100 |
|---|---|---|---|---|---|---|
| $e_k$ | 0,564 | 1,029 | 1,424 | 1,766 | 2,070 | 2,508 |

**Bước 2: điểm của người thắng.** $X_i$ là tổng hai biến chuẩn độc lập, nên $X_i \sim \mathcal N(\mu, \sigma^2 + \tau^2)$. Người thắng $j$ có $\mathbb{E}[X_j] = \mu + \sqrt{\sigma^2 + \tau^2}\;e_k$.

**Bước 3: phần nào là may mắn.** Đặt $\rho = \sigma^2/(\sigma^2 + \tau^2)$, tỉ lệ phương sai của $X_i$ do nhiễu. Hiệu $\varepsilon_i - \rho(X_i - \mu)$ có trung bình 0, và hiệp phương sai của nó với $X_i$ là $\sigma^2 - \rho(\sigma^2 + \tau^2) = 0$. Cả hai là tổ hợp tuyến tính của các biến chuẩn độc lập; với những biến như vậy, hiệp phương sai 0 nghĩa là độc lập. Nên dù biết $X_i = x$, hiệu đó vẫn có trung bình 0, tức

$$\mathbb{E}[\varepsilon_i \mid X_i = x] = \rho\,(x - \mu) = \frac{\sigma^2}{\sigma^2 + \tau^2}(x - \mu) .$$

Việc chọn $j$ chỉ dựa vào các $X_i$, nên công thức áp dụng cho người thắng. Thay bước 2 vào:

$$\text{độ lạc quan} = \mathbb{E}[X_j - \theta_j] = \rho\,\sqrt{\sigma^2 + \tau^2}\; e_k = \frac{\sigma^2}{\sqrt{\sigma^2 + \tau^2}}\; e_k .$$

Đọc hai đầu. Khi $\tau = 0$, các cấu hình như nhau và toàn bộ $\sigma e_k$ là ảo. Khi $\tau \gg \sigma$, độ lạc quan còn chừng $(\sigma/\tau)\,\sigma e_k$, gần 0: người thắng thắng thật. Ví dụ $\sigma = 0{,}02$, $\tau = 0{,}01$, $k = 20$ ($e_k = 1{,}867$): $0{,}0004/0{,}02236 \cdot 1{,}867 = 0{,}033$, gấp ba chênh lệch thật giữa các cấu hình.

:::question optimism-numeric

### Đo trên các lần huấn luyện thật

Mô hình nhỏ đoán byte tiếp theo từ 8 byte trước (embedding 16 chiều, một lớp ẩn 64), học trên các bài giảng của khóa này: 87 bài để huấn luyện, 11 bài validation, 11 bài test, không bài nào ở hai tập. 1 800 bước AdamW, batch 64, learning rate giảm theo cosine. Loss tính bằng bit mỗi byte, **thấp là tốt**, nên lạc quan nghĩa là báo thấp hơn sự thật.

Hai nhóm, mỗi nhóm 40 cấu hình × 12 seed. Nhóm **rộng** lấy learning rate đều trên thang log từ $10^{-4}$ tới $10^{-1}$, weight decay từ $10^{-3}$ tới 1, dropout 0–0,5. Nhóm **hẹp** chỉ quanh vùng tốt: learning rate 0,0056–0,018, weight decay tới 0,01, dropout tới 0,05. Rút $k$ cấu hình, mỗi cái một seed, chọn loss validation thấp nhất, rồi so với trung bình 11 seed còn lại của chính nó trên cùng tập validation (20 000 lần rút):

| Nhóm | $\sigma$ | $\tau$ | $k$ | Đo được | Công thức | Nếu $\tau = 0$ |
|---|---|---|---|---|---|---|
| rộng | 0,070 | 0,970 | 16 | 0,0014 | 0,0088 | 0,123 |
| | | | 32 | 0,0037 | 0,0103 | 0,144 |
| hẹp | 0,012 | 0,056 | 4 | 0,0040 | 0,0026 | 0,012 |
| | | | 16 | **0,0135** | 0,0044 | 0,021 |
| | | | 32 | **0,0184** | 0,0052 | 0,025 |

Bảng ủng hộ công thức ở một điểm: cùng $k$, nhóm có chênh lệch thật nhỏ thì lạc quan nhiều hơn. Còn độ lớn thì sai về cả hai phía: công thức **thấp** hơn số đo tới ba lần rưỡi ở nhóm hẹp, **cao** hơn khoảng ba tới sáu lần ở nhóm rộng.

**Nhóm hẹp: $\theta_i$ không theo phân phối chuẩn.** 13 trên 40 cấu hình nằm trong 0,02 bit của cái tốt nhất. Với $k$ lớn, người thắng gần như luôn đến từ đám đông đó, và chênh lệch thật **bên trong** nó nhỏ hơn nhiều so với $\tau = 0{,}056$ của cả nhóm. Để kiểm tra, ta mô phỏng lại với nhiễu chuẩn, $k = 16$: giữ các trung bình đo được thì độ lạc quan là 0,0125, gần số đo; thay chúng bằng các giá trị rút từ phân phối chuẩn thì về lại 0,0044.

**Nhóm rộng: thêm nhiễu không đều.** Độ lệch chuẩn giữa các seed là 0,111 ở phần tư cấu hình tệ nhất nhưng chỉ 0,012 ở phần tư tốt nhất, nên $\sigma = 0{,}070$ quá to cho những cấu hình có thể thắng. Thay bằng 0,012 thì công thức lại quá nhỏ, 0,0003 ở $k = 16$: hai sai số ngược chiều.

Vậy đừng trừ công thức khỏi kết quả: hãy **đo lại**. Cần một mức thận trọng thì lấy $\sigma e_k$, với $\sigma$ đo trên các cấu hình tốt; ở đây là 0,021 với $k = 16$, không nhóm nào vượt. Mức đó có lúc đạt tới. Chạy **một** cấu hình của nhóm hẹp với 12 seed rồi báo seed đẹp nhất, tức $\tau = 0$, thì con số đẹp hơn trung bình của chính nó 0,020 bit, khớp với $\sigma e_{12} = 0{,}0196$.

:::question which-optimism

**Đo lại thế nào.** Chỉ chọn giữa những lần chạy cùng tập đánh giá và cùng số bước. Chạy cấu hình thắng, đủ số bước đó, với vài seed **chưa dùng để chọn** và báo trung bình của chúng, không trộn điểm đã thắng vào. Tập validation dùng để chọn nhiều lần cũng bị chọn theo, nên con số cuối cùng phải lấy từ một tập test riêng. Hiệu test trừ validation không phải là thước đo lạc quan: ở đây nó là $-0{,}035$ với nhóm rộng và $+0{,}015$ với nhóm hẹp ngay cả khi không chọn gì, vì hai tập khó khác nhau.

**Nhiều cấu hình hay nhiều seed?** Với 24 lần chạy, chọn cấu hình có loss validation trung bình thấp nhất, rồi ghi loss test của nó, trung bình trên cả 12 seed:

| Cách chia 24 lần chạy | Nhóm rộng | Nhóm hẹp |
|---|---|---|
| 24 cấu hình × 1 seed | **2,774** | 2,6755 |
| 12 × 2 | 2,838 | 2,6757 |
| 6 × 4 | 2,938 | 2,6790 |
| 16 × 1, rồi 4 cái tốt nhất thêm 2 seed | 2,807 | **2,6746** |

Khi tìm trong không gian rộng, độ phủ quan trọng hơn seed: cách hai giai đoạn ở dòng cuối cũng thua, vì nó chỉ thử 16 cấu hình. Ở nhóm hẹp nó chọn tốt ngang cách đầu, và cho luôn con số từ seed mới, chỉ còn lạc quan 0,007 vì bốn ứng viên vẫn được so với nhau.

## Tìm kiếm ở cùng ngân sách

Fine-tune một LLM tốn nhiều giờ GPU, nên ngân sách thường chỉ đủ vài chục lần chạy. Ba cách tiêu một ngân sách tính bằng bước huấn luyện:

- **Grid**: mọi tổ hợp của vài mức. $3 \times 3 \times 3$ tốn 27 lần chạy nhưng chỉ thử **ba** giá trị learning rate.
- **Random**: rút mỗi siêu tham số độc lập. 27 lần chạy thử 27 giá trị learning rate. Bergstra và Bengio (2012) chỉ ra vì sao điều đó có lợi: thường chỉ vài siêu tham số thật sự quan trọng, và ta không biết trước cái nào.
- **Successive halving**: chạy nhiều cấu hình trong thời gian ngắn, giữ lại $1/\eta$ tốt nhất, cho chúng chạy tiếp tới độ dài gấp $\eta$, lặp lại. Mỗi lần dừng để chấm và loại là một **mốc** (rung). Jamieson và Talwalkar (2015) dùng nó cho siêu tham số.

Ở đây $\eta = 3$: halving bắt đầu với 104 cấu hình ở 200 bước, giữ 34 tới 600 bước, rồi 11 tới 1 800 bước. Chi phí là $104 \cdot 200 + 34 \cdot 400 + 11 \cdot 1\,200 = 47\,600$ bước, ít hơn một chút so với $27 \cdot 1\,800 = 48\,600$ của hai cách kia. Các bước đầu chỉ tính một lần vì lần chạy **đi tiếp**, không chạy lại. Ngân sách này chưa tính việc chấm validation: halving chấm 149 lần, hai cách kia 27 lần.

:::question halving-cost

Cả ba dùng cùng không gian (nhóm rộng ở trên), chọn trên validation, báo trên test. Cả **cuộc tìm kiếm** được lặp lại; các lần lặp của một cách không chung lần chạy nào, còn random và halving rút từ cùng 936 lần chạy. Mỗi grid được dịch ngẫu nhiên để không phụ thuộc cách đặt mức. Bài toán thứ hai giống hệt, chỉ khác là có 20 000 byte huấn luyện thay vì 1,5 triệu, nên mô hình đi qua dữ liệu gần sáu lần. Trung bình loss test (nhỏ nhất–lớn nhất):

| Cách tìm | Số lần lặp | Đủ dữ liệu | Ít dữ liệu |
|---|---|---|---|
| Grid, 27 lần chạy | 20 | 2,772 (2,656–2,880) | 3,087 (3,041–3,129) |
| Random, 27 lần chạy | 34 | 2,754 (2,675–2,937) | 3,087 (3,037–3,190) |
| Halving, 104 → 34 → 11 | 9 | **2,701** (2,675–2,729) | 3,089 (3,055–3,146) |
| *Chạy trọn cả 104 (đắt gấp bốn)* | 9 | 2,701 (2,675–2,729) | 3,060 (3,037–3,082) |

**Đủ dữ liệu**: halving hơn random 0,053 (sai số chuẩn 0,011 nếu coi là độc lập; so cặp trên cùng các lần chạy cho 0,055 với 0,009) và lần nào cũng chọn đúng cấu hình mà việc chạy trọn cả 104 sẽ chọn. Random hơn grid 0,018, nhưng sai số chuẩn cũng 0,018, nên phép đo này chưa phân định được hai cách. Learning rate chi phối gần như tất cả: tương quan hạng (tương quan tính trên thứ hạng thay cho giá trị) giữa khoảng cách tới learning rate tốt và loss cuối là 0,91; với dropout là 0,12, weight decay 0,02.

**Ít dữ liệu**: lợi thế biến mất. Ở 6 trên 9 lần tìm, halving đã **bỏ mất** cấu hình tốt nhất, đều ở mốc 600 bước. Trong nhóm một phần mười tốt nhất, thứ hạng ở bước 600 không nói gì về thứ hạng cuối (tương quan hạng −0,01, khoảng 95 % từ −0,22 tới 0,19; ở bài toán kia là 0,42, từ 0,24 tới 0,57), dù tính trên mọi cấu hình nó vẫn là 0,94.

Tương quan chung cao chỉ nói rằng mốc sớm loại được cấu hình **tệ**, không nói nó xếp được các cấu hình **tốt**. Bỏ mốc 600, tức 128 cấu hình ở 200 bước rồi 14 cái chạy thẳng tới cuối, cho 3,063 ở cùng ngân sách (rút lại 4 000 lần từ 936 lần chạy; random 3,092 và halving ba mốc 3,085 theo cùng cách rút). Đó là kết quả thấy sau khi đã nhìn dữ liệu, nên hãy coi nó là giả thuyết cho bài toán khác.

:::question halving-wrong

Ba điều cần quyết định trước khi dùng halving:

- **Lịch learning rate** phải theo độ dài **trọn vẹn**, như ở đây. Nếu nén cả lịch cosine vào 200 bước thì điểm ở mốc đầu là của một thí nghiệm khác, và lần chạy không đi tiếp được.
- **Mốc đầu dài bao nhiêu.** Cùng một ngân sách có thể chia cho nhiều cấu hình chạy ngắn hay ít cấu hình chạy dài. Hyperband (Li và cộng sự, 2018) chạy halving với vài mức như vậy cạnh nhau để không phải đoán.
- **Hòa và hỏng.** Hai loss bằng nhau thì ai đi tiếp? Lần chạy ra NaN có chiếm một suất không? Bài tập chọn: hòa theo thứ tự đưa vào; hỏng thì không bao giờ đi tiếp, nhưng vẫn bị tính chi phí trọn tới mốc.

**Mốc này có loại nhầm không?** Chạy trọn hai mươi cấu hình để thử thì tốn 36 000 bước, 74 % ngân sách, mà vẫn không trả lời được: tương quan hạng trong 5 cái tốt nhất trải từ −0,6 tới 0,9 ở bài toán ít dữ liệu và từ 0,3 tới 1 ở bài toán kia (80 % số lần rút nằm giữa). Dùng nhật ký cũ thì cần chừng 400 lần chạy trọn: trong 40 cái tốt nhất, hai khoảng đó mới tách nhau, −0,22 tới 0,10 và 0,26 tới 0,57.

Cách rẻ nằm ngay trong cuộc tìm: ở mốc nghi ngờ, cho cả vài lần chạy xếp **ngay sau** nhóm được giữ đi tới cuối. Rút lại như trên: với 5 lần chạy (6 000 bước, thêm 13 %), một trong số đó thắng cả nhóm được giữ ở 41 % số cuộc tìm của bài toán ít dữ liệu (mốc loại nhầm ở 72 %), 2 % của bài toán kia; với 11 lần chạy (thêm 28 %) là 65 % và 2 %. Có người thắng như vậy thì mốc đã loại nhầm. Không có thì chưa kết luận được gì.

Giới hạn: một kiến trúc nhỏ, ba siêu tham số, một độ dài huấn luyện. Phép đo cho thấy cả hai khả năng, không cho biết bài toán của bạn thuộc loại nào.

## Bảng thí nghiệm

Một bảng chỉ có nghĩa khi mọi dòng trả lời cùng một câu hỏi. Các cột cần có:

| Cột | Thiếu thì |
|---|---|
| id nhóm, số seed xong và số seed hỏng | một dòng may mắn trông như một phương pháp |
| trung bình và độ lệch chuẩn giữa các seed | không biết 0,01 là nhiều hay ít |
| digest của tập đánh giá và code chấm | hai con số đo hai thứ khác nhau |
| số bước, token hay giờ GPU | phương pháp "tốt hơn" chỉ là chạy lâu hơn |
| số cấu hình đã thử cho mỗi phương pháp | phương pháp của mình được chỉnh 100 lần, baseline một lần |

Cột cuối hay bị giấu nhất và chính là $k$ ở trên. Seed hỏng cũng phải hiện ra: một cấu hình phân kỳ ở một phần ba số seed, mà bảng chỉ lấy trung bình các seed sống sót, trông tốt hơn cấu hình ổn định. Bài tập vì vậy không cho nhóm có seed hỏng một trung bình nào.

:::question table-validity

## Bài tập

Viết `run_tracker.py` bằng thư viện chuẩn và NumPy: dạng chuẩn và hash, nhật ký, bảng so sánh, ước lượng độ lạc quan, xác nhận bằng seed mới và successive halving.

Test kiểm tra văn bản chuẩn từng ký tự, khóa bị bỏ qua và khóa lồng nhau; dòng cuối đứt, dòng hỏng ở giữa, chạy tiếp mà không đổi byte nào đã ghi, đường số đo sau vài lần thử; nhóm có seed hỏng, các lần chạy không so được; $e_k$ so với giá trị đã biết, độ lạc quan so với mô phỏng; seed bị dùng lại hay trùng nhau khi xác nhận; và halving khi hòa, khi hỏng, khi bỏ nhầm cấu hình khởi đầu chậm.

:::exercise run-tracker

## Tóm tắt

- Một lần chạy là code, cấu hình đã phân giải, dữ liệu, môi trường và seed. Bỏ seed ra, hash phần còn lại, được nhóm để so sánh.
- Nhật ký chỉ ghi thêm, một người ghi; dòng không có ký tự xuống dòng thì không tồn tại; dòng bắt đầu của mỗi lần thử nói bước nào bị làm lại.
- Lần chạy tốt nhất trong $k$ lần lạc quan $\sigma^2 e_k/\sqrt{\sigma^2 + \tau^2}$ nếu mọi thứ chuẩn; số đo chênh với công thức nhiều lần, về cả hai phía. Tìm bằng nhiều cấu hình, kết luận bằng seed mới và tập test riêng.
- Halving thắng khi mốc sớm xếp đúng các cấu hình tốt, và mất lợi thế khi không. Cho vài lần chạy vừa bị loại đi tới cuối để bắt mốc loại nhầm.
