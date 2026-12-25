# Dữ liệu tiền huấn luyện

Mô hình của mục 8.7 học trên 700 nghìn byte do chính khóa học này viết. Một lần tiền huấn luyện thật học trên 10–15 nghìn tỉ token lấy chủ yếu từ web, và phần lớn công sức nằm ở chỗ quyết định **giữ lại** token nào. Bài này đi theo một trang web từ bản lưu thô tới một hàng trong batch: trích văn bản, lọc, khử trùng lặp, khử nhiễm tập đánh giá, trộn nguồn, token hóa thành shard, đóng gói thành cửa sổ và xếp thứ tự mẫu.

Mỗi luật lọc được nêu đúng như bài báo gốc viết, và những luật áp dụng được thì được đo trên một kho thật: 74 file `theory.md` ở commit `946494a`, đúng bản chụp của mục 7.2, bài 1 (1 181 701 byte, 196 353 từ). Kho này là tiếng Việt có thuật ngữ tiếng Anh, công thức KaTeX và code, nên nó cho thấy luật lọc mang theo giả định gì về nguồn dữ liệu.

## Từ WARC tới văn bản

Common Crawl công bố mỗi đợt thu thập dưới dạng file **WARC**: bản ghi chính là một phản hồi HTTP nguyên vẹn (header và HTML), kèm bản ghi yêu cầu và metadata. Theo bài báo T5, mỗi tháng Common Crawl tạo ra khoảng 20 TB văn bản. Bước đầu tiên là **trích văn bản** (text extraction): bỏ menu, quảng cáo, chân trang, giữ phần nội dung. FineWeb dùng thư viện trafilatura trên WARC; DCLM dùng resiliparse, nhanh hơn khoảng 8 lần với chất lượng tương đương theo đo của họ.

Bước thứ hai là **nhận dạng ngôn ngữ** (language identification): một bộ phân loại fastText trên n-gram ký tự cho xác suất mỗi ngôn ngữ, và trang được giữ khi xác suất của ngôn ngữ đích vượt ngưỡng. Ngưỡng là một quyết định chứ không phải hằng số: C4 dùng langdetect với ngưỡng 0,99 cho tiếng Anh, CCNet dùng fastText với 0,5, FineWeb dùng fastText với 0,65. Ngưỡng cao làm sạch hơn nhưng bỏ những trang trộn ngôn ngữ, chẳng hạn chính các bài của khóa học này.

## Luật lọc heuristic

Các luật heuristic chạy rẻ trên từng tài liệu và bỏ những trang rõ ràng không phải văn xuôi. Hai bộ luật được dùng lại nhiều nhất:

- **C4** (Raffel và cộng sự): chỉ giữ dòng kết thúc bằng dấu câu kết (dấu chấm, chấm than, chấm hỏi, dấu ngoặc kép đóng) và có ít nhất 5 từ; bỏ trang còn ít hơn 3 câu; bỏ trang chứa từ trong danh sách từ xấu, chứa "lorem ipsum" hay dấu `{`; bỏ dòng chứa "Javascript"; khử trùng lặp mọi đoạn ba câu xuất hiện hơn một lần.
- **Gopher** (Rae và cộng sự, tập MassiveWeb): giữ trang 50–100 000 từ, độ dài từ trung bình 3–10 ký tự; bỏ trang có tỉ lệ ký hiệu `#` hay dấu ba chấm trên số từ trên 0,1, trang có trên 90 % dòng bắt đầu bằng gạch đầu dòng hay trên 30 % dòng kết thúc bằng dấu ba chấm; cần ít nhất 80 % từ có một chữ cái và ít nhất 2 trong 8 stop word (từ chức năng rất hay gặp) tiếng Anh (the, be, to, of, and, that, have, with); cộng một bảng ngưỡng lặp (ví dụ tỉ lệ dòng trùng tối đa 0,30, tỉ lệ ký tự nằm trong 2-gram phổ biến nhất tối đa 0,20).

Áp lên 74 bài của khóa học: luật số từ và độ dài từ trung bình của Gopher giữ cả 74 (độ dài từ trung bình 3,66–4,72). Nhưng luật stop word chỉ giữ **27** trang, vì văn bản là tiếng Việt. Luật dấu `{` của C4 bỏ **73** trên 74 trang, vì KaTeX và code đều dùng dấu ngoặc nhọn. Luật dòng của C4 chỉ giữ 2 438 trên 6 756 dòng không rỗng (36,1 %): công thức, danh sách và code không kết thúc bằng dấu chấm.

Bài học không phải là các luật này sai, mà là chúng mã hóa phân phối mà tác giả muốn giữ: văn xuôi tiếng Anh. Một pipeline cho dữ liệu toán, code hay tiếng Việt cần luật của riêng nó, và cách duy nhất để biết một luật bỏ gì là đo nó trên mẫu của chính nguồn đó, đọc tận mắt những trang bị bỏ.

:::question heuristic-filters

## Bộ lọc dựa trên mô hình

Heuristic bỏ rác; để chọn trang **tốt**, các pipeline hiện nay dùng một mô hình chấm điểm:

- **CCNet** (Wenzek và cộng sự) huấn luyện một mô hình 5-gram KenLM trên Wikipedia và chia mỗi ngôn ngữ thành ba phần head, middle, tail theo perplexity: perplexity thấp nghĩa là giống Wikipedia.
- **FineWeb-Edu** cho Llama-3-70B-Instruct chấm khoảng 460 nghìn trang theo thang 0–5 về giá trị giáo dục, rồi huấn luyện một hồi quy tuyến tính trên embedding của Snowflake-arctic-embed-m để chấm toàn bộ; giữ trang có điểm từ 3, còn 1,3 nghìn tỉ token. Bước chấm tốn khoảng 6 000 GPU-giờ H100.
- **DCLM** huấn luyện fastText phân biệt văn bản hướng dẫn (OpenHermes 2.5 cộng các câu hỏi ELI5) với trang web ngẫu nhiên, và giữ 10 % trang có điểm cao nhất; theo đo của họ, giữ 10 % tốt hơn giữ 15 % hay 20 %.

Một bộ lọc mô hình là một lựa chọn phân phối mạnh hơn mọi heuristic: nó kéo dữ liệu về phía những gì bộ chấm điểm thích. Điều đó làm benchmark kiến thức tăng nhanh, nhưng cũng có thể bỏ cả một kiểu văn bản (hội thoại, văn bản địa phương, code), nên các báo cáo đều so trên nhiều benchmark chứ không chỉ một.

## Khử trùng lặp chính xác

Web lặp lại rất nhiều: bản sao của cùng một trang, điều khoản sử dụng, mẫu trang. Lee và cộng sự (2021) tìm thấy một câu 61 từ lặp 61 036 lần trong tập huấn luyện của C4, và thấy khử trùng lặp giảm khoảng 10 lần số lần mô hình sinh lại nguyên văn dữ liệu huấn luyện.

**Khử trùng lặp chính xác** băm văn bản đã chuẩn hóa và giữ bản đầu tiên của mỗi giá trị băm (mục 1.1, bài 3), ở cấp tài liệu, đoạn hay dòng. CCNet băm từng đoạn (64 bit đầu của SHA-1 của đoạn đã chuẩn hóa): khử trùng lặp trong một shard còn giữ 42 % ký tự, trên 100 shard còn 28 %. Llama 3 bỏ những dòng xuất hiện hơn 6 lần trong mỗi nhóm 30 triệu tài liệu. Trên kho của khóa học: 4 264 đoạn, 4 146 đoạn khác nhau; đoạn lặp nhiều nhất là tiêu đề "Bài tập" (69 lần) và "Tóm tắt" (39 lần), đúng kiểu mẫu trang mà luật cấp dòng nhắm tới.

Khi tập giá trị băm quá lớn cho RAM, có thể thay nó bằng một **Bloom filter**, một mảng bit trả lời "đã gặp chưa" với một tỉ lệ nhỏ báo nhầm là đã gặp. DCLM-Baseline khử trùng lặp bằng một biến thể của cách này: kết quả nằm trong 0,2 điểm so với MinHash trên thước đo CORE của họ, và dễ mở rộng hơn khi dữ liệu vượt 10 TB.

Băm chính xác không thấy hai trang chỉ khác một ngày tháng hay một quảng cáo. Cho chúng cần khử trùng lặp **gần đúng**.

## MinHash

Biểu diễn mỗi tài liệu bằng tập **shingle** của nó (mục 7.2, bài 1): các n-gram từ liên tiếp sau khi chuẩn hóa (FineWeb dùng 5-gram, Gopher 13-gram). Độ giống nhau là **Jaccard** $J(S, T) = |S \cap T| / |S \cup T|$. So mọi cặp trong $M$ tài liệu là $O(M^2)$ phép so sánh tập; MinHash nén mỗi tập thành $k$ số mà vẫn ước lượng được $J$.

Lấy một hoán vị ngẫu nhiên $\pi$ của mọi shingle có thể. Phần tử có $\pi$ nhỏ nhất trong $S \cup T$ là một phần tử đều ngẫu nhiên của $S \cup T$. Nó nằm trong $S \cap T$ với xác suất $|S \cap T| / |S \cup T|$, và đó đúng là khi $\min \pi(S) = \min \pi(T)$. Vậy

$$
\Pr[\min \pi(S) = \min \pi(T)] = J(S, T).
$$

Lặp lại với $k$ hoán vị độc lập: **chữ ký** (signature) MinHash của một tập là vector $k$ giá trị nhỏ nhất, mỗi hoán vị một giá trị. Ước lượng $\hat J$ là tỉ lệ tọa độ bằng nhau của hai chữ ký, một trung bình của $k$ biến Bernoulli($J$): không chệch, phương sai $J(1-J)/k$. Với $J = 0{,}5$ và $k = 256$, độ lệch chuẩn là $\sqrt{0{,}25/256} = 0{,}031$.

Thực tế không ai lưu một hoán vị: dùng hàm băm $h(x) = (a x + b) \bmod p$ với $p = 2^{31} - 1$ và $a, b$ ngẫu nhiên ($b$ ở đây là hệ số của hàm băm, không phải số dải của phần sau), áp lên giá trị băm 64 bit của shingle. Họ này chỉ xấp xỉ "min-wise independent", nên công thức cần được đo. Trên 420 cặp gần trùng dựng từ kho (đoạn 120 từ, thay ngẫu nhiên 0,5–12 % số từ, $J$ từ 0,137 tới 1), với 20 bộ hàm băm (seed 1000–1019), mỗi dòng gộp 8 400 ước lượng:

| $k$ | sai số trung bình của $\hat J$ | độ lệch chuẩn đo | độ lệch chuẩn theo $J(1-J)/k$ |
|---|---|---|---|
| 16 | +0,0008 | 0,0981 | 0,0983 |
| 64 | +0,0007 | 0,0487 | 0,0492 |
| 256 | −0,0002 | 0,0241 | 0,0246 |

Không có chệch đo được, và độ lệch chuẩn giảm như $1/\sqrt{k}$ đúng công thức.

:::question minhash-variance

## LSH theo dải

Chữ ký vẫn phải được so theo cặp. **LSH** (locality-sensitive hashing) tránh điều đó: chia $k = b\,r$ giá trị của chữ ký thành $b$ **dải** (band), mỗi dải $r$ hàng; mỗi dải băm vào một bảng riêng, và hai tài liệu thành **ứng viên** nếu trùng toàn bộ ít nhất một dải. Một dải trùng với xác suất $s^r$ khi Jaccard là $s$, nên

$$
\Pr[\text{ứng viên}] = 1 - (1 - s^r)^b.
$$

Hàm này là một đường **chữ S**, dốc nhất quanh $s \approx (1/b)^{1/r}$. FineWeb dùng 112 hàm = 14 dải × 8 hàng: ngưỡng $(1/14)^{1/8} = 0{,}719$; ở $s = 0{,}8$ xác suất là $1 - (1 - 0{,}8^8)^{14} = 0{,}924$, ở $s = 0{,}5$ chỉ $0{,}053$. Tăng $r$ làm dốc và dời ngưỡng lên; tăng $b$ dời ngưỡng xuống.

Đo trên 420 cặp ở trên (20 bộ hàm băm, seed 5000–5019), tỉ lệ cặp thành ứng viên theo khoảng Jaccard:

| Jaccard | 0,3–0,5 | 0,5–0,6 | 0,6–0,7 | 0,7–0,75 | 0,75–0,8 | 0,8–0,9 | 0,9–1 |
|---|---|---|---|---|---|---|---|
| số cặp | 69 | 38 | 51 | 30 | 31 | 50 | 72 |
| đo, $b = 14, r = 8$ | 0,010 | 0,114 | 0,378 | 0,655 | 0,853 | 0,981 | 1,000 |
| công thức | 0,015 | 0,109 | 0,388 | 0,633 | 0,846 | 0,981 | 1,000 |

Cột "công thức" là trung bình của $1 - (1 - J^r)^b$ trên các cặp của khoảng; hai hàng chênh nhau nhiều nhất 0,022. 79 cặp có $J < 0{,}3$ không nằm trong bảng.

:::question lsh-s-curve

## Kiểm chứng và union-find

LSH cho **ứng viên**, không cho kết luận: một cặp có $J = 0{,}6$ vẫn thành ứng viên với xác suất 0,21. Bước **kiểm chứng** tính Jaccard chính xác của mỗi cặp ứng viên trên tập shingle và chỉ giữ cặp đạt ngưỡng. Số ứng viên nhỏ, nên bước này rẻ. FineWeb bỏ bước này: hai tài liệu trùng một dải được coi là trùng ngay, nên ngưỡng của nó là một xác suất chứ không phải một ranh giới.

Các cặp trùng tạo thành đồ thị; mỗi thành phần liên thông là một cụm, tìm bằng **union-find** (mục 1.2, bài 2): mỗi cạnh hợp hai gốc, gốc là chỉ số nhỏ hơn, nên nhãn của một tài liệu là chỉ số nhỏ nhất trong cụm và quy tắc "giữ tài liệu đầu tiên của mỗi cụm" là tất định. Cụm là bao đóng bắc cầu: $A \sim B$ và $B \sim C$ đưa $A$ và $C$ vào cùng cụm dù $J(A, C)$ dưới ngưỡng. Một chuỗi bản sửa dần có thể gộp những trang khá khác nhau, nên hãy đọc thử vài cụm lớn nhất trước khi xóa.

Đo trên cả pipeline: 1 636 đoạn của kho cộng 400 biến thể (thay 0–10 % số từ), 2 036 tài liệu, 2 071 630 cặp. Tính vét cạn mọi cặp cho 172 cặp có $J \ge 0{,}8$, giữ lại 1 864 tài liệu. Ba bộ hàm băm (seed 0, 1, 2):

| $b \times r$ | ngưỡng LSH $(1/b)^{1/r}$ | số ứng viên | recall | ứng viên bị kiểm chứng loại | số giữ lại |
|---|---|---|---|---|---|
| 14 × 8 | 0,719 | 235–255 | 0,988–1,000 | 65–83 | 1 864–1 866 |
| 20 × 5 | 0,549 | 324–333 | 1,000 | 152–161 | 1 864 |
| 9 × 13 | 0,845 | 166–179 | 0,895–0,936 | 12–18 | 1 875–1 882 |

Ngưỡng LSH thấp hơn ngưỡng kiểm chứng thì recall gần 1 và kiểm chứng gánh phần còn lại; ngưỡng LSH cao hơn thì bỏ sót 6–11 % cặp trùng, và không bước nào sau đó lấy lại được. Trong cả ba trường hợp, vài trăm ứng viên thay cho hai triệu cặp.

:::question union-find-labels

## Khử nhiễm tập đánh giá

Nếu đề thi nằm trong dữ liệu huấn luyện, điểm benchmark đo trí nhớ chứ không đo năng lực. Lee và cộng sự thấy 4,60 % tập validation của C4 có bản gần trùng trong tập huấn luyện. **Khử nhiễm** (decontamination) dùng lại các công cụ ở trên, lần này so dữ liệu huấn luyện với tập đánh giá. GPT-3 tìm các 13-gram trùng với tập đánh giá rồi cắt bỏ chúng cùng cửa sổ 200 ký tự quanh chúng; một lỗi trong bộ lọc khiến việc này chỉ hoàn thành một phần, và họ phải phân tích phần còn sót. Gopher dùng Jaccard trên 13-gram với ngưỡng 0,8.

Khử nhiễm phải làm trước khi huấn luyện, với **mọi** benchmark định báo cáo, và phải ghi lại ngưỡng đã dùng. N-gram quá ngắn thì bỏ cả các cụm từ thông dụng; quá dài thì bỏ sót những đề đã đổi cách viết. Mục 4.2, bài 1 nói về nhiễm bẩn benchmark từ phía người đánh giá.

:::question dedup-tools

## Trộn nguồn và epoch

Sau lọc, mỗi nguồn (web, sách, Wikipedia, code, toán) có một số token, và **tỉ lệ trộn** quyết định mỗi nguồn được thấy bao nhiêu lần. Bảng 2.2 của GPT-3: Common Crawl 410 tỉ token chiếm 60 % batch, tức được thấy 0,44 epoch trong 300 tỉ token huấn luyện; Wikipedia 3 tỉ token chiếm 3 %, tức 3,4 epoch (theo bảng; số token trong bảng đã làm tròn). Nguồn tốt được lặp lại, nguồn lớn không được xem hết.

Llama 3 công bố một hỗn hợp khoảng 50 % kiến thức chung, 25 % toán và suy luận, 17 % code, 8 % đa ngôn ngữ, chọn bằng các thí nghiệm nhỏ, và cuối quá trình **annealing** trên dữ liệu chất lượng cao với learning rate giảm về 0. Lặp lại có giới hạn: Muennighoff và cộng sự thấy tới khoảng 4 epoch thì lặp gần như tương đương dữ liệu mới, sau đó giá trị của mỗi lần lặp giảm nhanh (bài 3 lượng hóa điều này).

Toàn bộ pipeline: trích văn bản, nhận dạng ngôn ngữ, luật heuristic, khử trùng lặp, bộ lọc mô hình (tới đây là thứ tự của DCLM), rồi khử nhiễm, trộn và token hóa. Nguyên tắc chung là đặt bước rẻ trước bước đắt, nhưng thứ tự này không phải duy nhất: CCNet khử trùng lặp trước khi nhận dạng ngôn ngữ, vì các mẫu trang tiếng Anh nằm trong trang của ngôn ngữ khác làm bộ nhận dạng nhầm. FineWeb khử trùng lặp trong từng đợt thu thập riêng, vì theo đo của họ khử trên toàn bộ chỉ cải thiện ít và cho mô hình kém hơn khử từng đợt.

:::question pipeline-order

## Token hóa, shard và packing

Tokenizer (mục 7.1) chạy một lần trên toàn bộ dữ liệu, và kết quả được ghi thành **shard**: các mảng token liền nhau trên đĩa, đọc bằng memmap (mục 3.1, bài 3). `uint16` đủ khi $V \le 65\,536$; với $V = 128\,256$ của Llama 3 cần `uint32`. Giữa hai tài liệu chèn một token phân cách (EOS) để mô hình biết văn bản đã sang chuyện khác.

**Packing** (mục 5.3, bài 2) nối các tài liệu thành một dòng và cắt thành cửa sổ $n + 1$ token bắt đầu ở $0, n, 2n, \dots$ (hai cửa sổ liền nhau chung một token): đầu vào là $n$ token đầu, nhãn là $n$ token sau. Không có padding, nên không token nào lãng phí, nhưng tài liệu bị cắt ngang ranh giới hàng. Cách thứ hai (mục 1.2, bài 4) xếp nguyên từng tài liệu vào hàng bằng best-fit decreasing: không cắt tài liệu, đổi lại một ít padding.

Ví dụ với $n = 4$, EOS = 0, ba tài liệu `[1, 2, 3]`, `[4, 5]`, `[6, 7, 8, 9]`: dòng là `1 2 3 0 4 5 0 6 7 8 9 0`, hai cửa sổ đầu vào `[1, 2, 3, 0]` và `[4, 5, 0, 6]`, nhãn `[2, 3, 0, 4]` và `[5, 0, 6, 7]`, ba token cuối bị bỏ.

Mỗi vị trí cần thêm hai thông tin. **Segment id** đánh số tài liệu trong hàng, tăng sau mỗi EOS: hàng hai là `[0, 0, 0, 1]`. **Position id** đếm lại từ 0 ở đầu mỗi tài liệu: `[0, 1, 2, 0]`, để tài liệu nào cũng bắt đầu ở vị trí 0. **Mặt nạ tài liệu** cho query $i$ nhìn key $j$ khi $j \le i$ và hai vị trí cùng segment: token 6 không thấy `4 5 0`. GPT-3 đóng gói không có mặt nạ này; Llama 3 dùng nó, và báo rằng nó quan trọng khi tiền huấn luyện tiếp với ngữ cảnh rất dài.

Với RoPE và mặt nạ tài liệu, đếm lại vị trí không đổi điểm attention, vì điểm chỉ phụ thuộc khoảng cách (mục 8.1, bài 2). Với embedding vị trí tuyệt đối thì phải đếm lại để mỗi tài liệu được học như một chuỗi riêng.

## Thứ tự mẫu tất định

Một lần huấn luyện kéo dài hàng tuần và dừng hàng trăm lần (bài 2). Khi chạy lại ở bước $t$, nó phải thấy **đúng** batch mà lần chạy không bị dừng sẽ thấy, không lặp và không bỏ cửa sổ nào. Cách đơn giản nhất là làm thứ tự thành một hàm thuần của (seed, bước), như mục 5.3, bài 3 đã làm cho một tiến trình: với $W$ cửa sổ và batch toàn cục $G$, một epoch có $S_e = \lfloor W/G \rfloor$ bước, epoch $e = \lfloor t / S_e \rfloor$ dùng hoán vị `default_rng([seed, e]).permutation(W)`, và bước $t$ lấy đoạn thứ $t \bmod S_e$ của hoán vị. Mỗi epoch thứ tự khác, và không cần lưu trạng thái nào ngoài $t$.

Khi huấn luyện trên nhiều GPU, mỗi tiến trình (thường một tiến trình mỗi GPU) có một số thứ tự gọi là **rank**, từ 0 tới $R - 1$; đây không phải hạng của ma trận, và $r$ ở đoạn này không phải số hàng của LSH. Rank $r$ lấy các phần tử $r, r + R, r + 2R, \dots$ của batch toàn cục.

Các rank cùng nhau thấy đúng batch toàn cục một lần, và vì batch toàn cục không phụ thuộc $R$, đổi số máy giữa chừng không đổi dữ liệu mô hình thấy; thư viện Streaming của MosaicML gọi tính chất này là elastic determinism. Phần dư $W \bmod G$ của mỗi epoch bị bỏ, khác nhau ở mỗi epoch.

:::question sample-order

## Những lỗi thường gặp

- **Khử trùng lặp sau khi tách tập.** Nếu tách train/validation trước rồi mới khử trùng lặp trong từng tập, bản sao vắt qua hai tập vẫn còn và validation đo trí nhớ.
- **Quên chuẩn hóa trước khi băm.** `Café` viết bằng ký tự tổ hợp và ký tự dựng sẵn là hai chuỗi byte khác nhau; chuẩn hóa Unicode NFC rồi mới tách từ.
- **Đếm lại position id mà quên mặt nạ tài liệu.** Token vẫn nhìn được tài liệu trước, với những khoảng cách sai (mục 8.1, bài 2). Với embedding vị trí tuyệt đối, lỗi ngược lại cũng có hại: không đếm lại thì tài liệu thứ hai có thể được học từ vị trí 900, còn khi suy luận nó bắt đầu ở 0.
- **Thứ tự phụ thuộc trạng thái ngẫu nhiên toàn cục.** Chạy lại cho batch khác và không tái hiện được một cú tăng vọt của loss.

## Bài tập

`dedup.py` có sẵn `PRIME`, `stable_hash64` (BLAKE2b 8 byte, little-endian) và hai dataclass kết quả. Cần viết:

- Chuẩn hóa và shingle: `normalize_words`, `word_shingles`, `jaccard`.
- MinHash: `make_hash_params`, `minhash_signature`, `estimate_jaccard`.
- LSH, cụm và khử trùng lặp: `lsh_candidates`, `cluster_labels`, `deduplicate` (ứng viên, kiểm chứng Jaccard chính xác, union-find, giữ bản đầu).
- Packing: `pack_documents`, `document_mask`.
- Thứ tự mẫu: `global_batch_indices`, `rank_batch_indices`.

Test kiểm tra từng hàm theo đúng quy trình mô tả (giá trị băm, tham số, chữ ký so với tính bằng số nguyên Python), rằng MinHash không chệch và LSH theo đúng đường chữ S, rằng ứng viên và cụm khớp tính vét cạn, rằng khử trùng lặp khớp vét cạn và loại được ứng viên sai, ví dụ packing của bài và một dòng tham chiếu, mặt nạ tài liệu, rằng thứ tự mẫu không lặp cửa sổ nào trong một epoch (phần dư bị bỏ), tiếp tục được ở mọi bước và chia đúng cho các rank, các trường hợp `ValueError`, và rằng không hàm nào sửa dữ liệu vào.

:::exercise dedup-pipeline

## Tóm tắt

- Mỗi luật lọc mang theo phân phối mà tác giả muốn giữ. Đo nó trên mẫu của chính nguồn mình dùng, và đọc những trang bị bỏ.
- MinHash ước lượng Jaccard không chệch, với độ lệch chuẩn giảm như $1/\sqrt{k}$. LSH chỉ đưa ra ứng viên: đặt ngưỡng LSH thấp hơn ngưỡng kiểm chứng, vì cặp bị bỏ sót không bước nào sau đó lấy lại được.
- Khử trùng lặp trước khi tách train/validation; khử nhiễm với mọi benchmark định báo cáo.
- Packing không lãng phí token, nhưng cần mặt nạ tài liệu; đếm lại position id không thay được mặt nạ.
- Thứ tự mẫu là hàm thuần của seed và số bước thì chạy tiếp được đúng chỗ; checkpoint ở bài 2 dựa vào điều này.
