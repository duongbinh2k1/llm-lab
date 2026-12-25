# Structured output trong một batch

Một nửa số request của bạn đòi JSON đúng lược đồ, nửa kia là chat tự do, và chúng nằm chung một batch. Mục 8.8, bài 2 đã cho thấy cách buộc đầu ra: ở mỗi bước, che mọi token làm chuỗi ra ngoài ngôn ngữ. Ở đó chỉ có một chuỗi và một ngôn ngữ nhỏ. Câu hỏi của bài này là của người vận hành: **mask cho hàng chục request, mỗi request một grammar, tốn bao nhiêu, và làm sao để GPU không phải chờ nó?**

Mục tiêu là request chat không chậm đi chút nào vì người bên cạnh đòi JSON.

## Ba chi phí

Một request có ràng buộc tạo ra ba loại việc:

1. **Biên dịch**, một lần cho mỗi grammar: biến lược đồ JSON hay biểu thức chính quy thành automaton và các bảng tính trước. Trên CPU, lâu hay nhanh tùy grammar.
2. **Dựng mask**, một lần cho mỗi hàng, mỗi bước: từ trạng thái hiện tại, tìm mọi token được phép. Trên CPU.
3. **Áp mask**, một lần mỗi bước cho cả batch: đặt logit của token bị cấm thành $-\infty$. Trên GPU, rẻ.

Mỗi loại làm hại một nhóm người khác nhau. Biên dịch đáng ra chỉ làm chậm **chính request đó**, nhưng nếu chạy trên luồng của vòng lặp sinh thì làm đứng cả batch. Dựng mask làm chậm **mọi hàng**, kể cả hàng không có ràng buộc, vì cả batch lấy mẫu cùng lúc. Phần lớn bài nói về việc thứ hai.

## Bitmask

Mask của một hàng cần một bit cho mỗi token. Các engine gói 32 token vào một số nguyên 32 bit: token $i$ nằm ở từ thứ $\lfloor i/32 \rfloor$, bit thứ $i \bmod 32$ tính từ bit thấp nhất. Số từ là $\lceil V/32 \rceil$.

**Tính tay.** Với $V$ = 128 256: 4 008 từ, **16 032 byte** một hàng. Dùng một byte cho mỗi token thì tốn 8 lần, dùng thẳng một hàng FP32 các số 0 và $-\infty$ thì 32 lần. Batch 64 hàng là 1,03 MB: qua PCIe 5.0 mất 19 µs cho các byte, cộng $\alpha$ = 40 µs (bài 1), khoảng 0,06 ms. Không đáng kể so với một bước 10 ms.

Hai hàng đặc biệt:

- Hàng **không ràng buộc** là mọi bit bằng 1. Nó đi cùng đường với các hàng khác, nên GPU không cần rẽ nhánh theo hàng.
- Hàng **đã xong**: khi văn bản hoàn chỉnh và không gì được nối thêm, chỉ EOS được phép. Ngược lại, khi chưa xong thì EOS bị cấm. Quên vế thứ hai là lỗi hay gặp: mô hình dừng giữa chừng và JSON thiếu dấu đóng.

Các token đặc biệt khác, như token mở lượt trong template chat, không có văn bản và luôn bị cấm bên trong grammar.

:::question mask-bytes

:::question bitmask-print

## Grammar lồng nhau và ngăn xếp

Với biểu thức chính quy, mục 8.8 tính trước bảng trạng thái × token: mỗi trạng thái một hàng mask, lúc chạy chỉ tra bảng. JSON thì lồng nhau tùy ý. Sau `[[[` cần đúng ba dấu `]`, nên "trạng thái" phải nhớ mọi thứ đang mở. Đó là một **ngăn xếp**, và automaton có ngăn xếp gọi là **automaton đẩy xuống** (pushdown automaton, PDA).

Bài dùng một ngôn ngữ nhỏ: một giá trị là một chuỗi chữ trong ngoặc kép, hoặc một danh sách các giá trị, như `["a",["b"],[]]`. Bốn trạng thái là đủ (tên V ở đây không phải cỡ từ vựng $V$):

| Trạng thái | Đang ở đâu | Đọc được |
|---|---|---|
| V | chờ một giá trị | `"` thành Q; `[` thành F |
| Q | trong chuỗi | chữ: ở lại; `"`: **lấy ra** |
| F | ngay sau `[` | `]`: lấy ra; `"` thành C, Q; `[` thành C, F |
| C | sau một phần tử | `,` thành C, V; `]`: lấy ra |

"Thành C, Q" nghĩa là đỉnh ngăn xếp được thay bằng C với Q nằm trên. Khi Q xong và bị lấy ra, C lộ ra và biết phải chờ dấu phẩy hay dấu đóng. Văn bản hoàn chỉnh khi ngăn xếp rỗng.

**Tính tay** với `[["a`: V → F → (C, F) → (C, C, Q) → chữ `a` ở lại Q. Ngăn xếp là C, C, Q: đang trong một chuỗi, trong một danh sách, trong một danh sách.

Số ngăn xếp là vô hạn, nên không thể có một hàng mask cho mỗi ngăn xếp. Cách ngây thơ là ở mỗi bước chạy PDA trên cả 128 256 token. XGrammar (arXiv 2411.15100v3) đo cách đó: khoảng **66 ms** cho mỗi mask, dài hơn nhiều lần một bước decode.

## Đỉnh ngăn xếp nói được gần hết

Quan sát chính của XGrammar: hầu hết token chỉ chạm tới **đỉnh** ngăn xếp. Đang ở trong một chuỗi thì `abc` được phép dù bên dưới có gì. Vậy với mỗi trạng thái đỉnh, chạy từng token trên một ngăn xếp **chỉ có đỉnh đó**, và xếp nó vào một trong ba loại:

- **Bị cấm**: có một ký tự không đi được.
- **Được phép**: đọc hết token mà không cần tới thứ bên dưới đỉnh.
- **Còn tùy** (depends): đỉnh và mọi thứ đẩy lên nó đã bị lấy ra hết, mà token **còn ký tự**. Phần còn lại do thứ bên dưới quyết định.

**Vì sao hai loại đầu an toàn?** PDA chỉ nhìn đỉnh. Chừng nào phần ngăn xếp ta biết còn khác rỗng, mọi bước đi của nó giống hệt bước đi trên ngăn xếp thật, vì phần bên dưới chưa bao giờ được đọc. Nếu bước đi hỏng trong giai đoạn đó thì nó hỏng với mọi ngăn xếp; nếu đọc hết token trong giai đoạn đó thì nó thành công với mọi ngăn xếp. Trường hợp duy nhất phải nhìn xuống là khi phần biết đã rỗng mà còn ký tự.

**Tính tay** với đỉnh Q (trong chuỗi):

- `ab`: ở lại Q hai lần. Được phép.
- `"`: lấy Q ra, hết token. Được phép, dù phần biết đã rỗng: không còn ký tự nào cần tới bên dưới.
- `"]`: lấy Q ra, còn `]`. **Còn tùy**: đúng nếu bên dưới là C, sai nếu chuỗi này là cả văn bản.
- `a[`: `[` không đi được từ Q. Bị cấm.

:::question depends-why

:::question token-class

Vậy lúc chạy chỉ còn ba việc: tra hàng mask tính trước của đỉnh hiện tại, chạy PDA trên ngăn xếp thật cho các token "còn tùy", rồi bật bit của những token qua được.

**Tính tay** một hàng trọn vẹn. Văn bản đang là `[["a`, ngăn xếp C, C, Q. Xét năm token:

| Token | Chỉ biết đỉnh Q | Trên ngăn xếp thật | Kết quả |
|---|---|---|---|
| `bc` | được phép | không cần xem | cho |
| `[` | bị cấm | không cần xem | che |
| `"]` | còn tùy | Q ra, C đọc `]` | cho |
| `"]]` | còn tùy | Q ra, hai C cùng ra, ngăn xếp rỗng | cho |
| `"]]]` | còn tùy | ngăn xếp rỗng mà còn một `]` | che |

Hai dòng cuối là lý do không thể tính trước: `"]]` đúng ở đây nhưng sai khi văn bản là `["a`. Độ sâu của ngăn xếp, thứ không có giới hạn, quyết định câu trả lời.

**Còn lại bao nhiêu việc?** Đếm trên ngôn ngữ nhỏ của bài với từ vựng là mọi chuỗi dài 1 tới 3 trên bảng chữ `"[],abc`, tức 399 token và 1 134 ký tự:

| Đỉnh | Được phép | Còn tùy | Bị cấm | Ký tự phải đọc lúc chạy |
|---|---|---|---|---|
| V | 28 | 14 | 357 | 42 |
| Q | 52 | 77 | 270 | 224 |
| F | 33 | 56 | 310 | 161 |
| C | 11 | 56 | 332 | 161 |

Ngay với từ vựng toàn dấu câu này, số ký tự tối đa phải đọc giảm 5 tới 27 lần. Từ vựng thật có tỉ lệ dấu câu nhỏ hơn nhiều. Với tokenizer Llama 3.1 và grammar JSON, XGrammar đếm được 1 134 token còn tùy trong 128 nghìn, dưới 1 %. (Trùng con số 1 134 ở trên chỉ là ngẫu nhiên.)

Họ còn giảm tiếp bằng cách hỏi: sau khi rule này kết thúc, những ký tự nào **có thể** theo sau trong cả grammar? Sau một chuỗi trong JSON chỉ có thể là `,`, `]`, `}`, `:` hay khoảng trắng. Token còn tùy mà phần còn lại không bắt đầu như vậy thì bị cấm luôn, không cần chờ lúc chạy. Số còn tùy giảm từ 1 134 xuống 120.

Bảng thời gian họ công bố cho mỗi mask, thêm từng cải tiến (grammar JSON, Llama 3.1 8B):

| Cấu hình | Mỗi mask |
|---|---|
| PDA chạy trên cả từ vựng | 65,776 ms |
| + gộp nút của automaton | 38,280 ms |
| + bảng tính trước theo đỉnh | 0,154 ms |
| + đưa rule nhỏ vào trong rule cha | 0,035 ms |
| + xét ký tự có thể theo sau | 0,018 ms |

Bước nhảy lớn nhất, gần 250 lần, là của ý tưởng ở mục này.

**Bộ nhớ của bảng.** Một bitmask cho mỗi đỉnh nghe nhỏ, nhưng grammar thật có hàng nghìn vị trí: 160 MB với grammar JSON của họ. Hầu hết hàng lại nghiêng hẳn về một phía: hoặc gần như mọi token được phép (trong chuỗi), hoặc gần như không token nào (sau dấu hai chấm). Lưu danh sách của phía nhỏ hơn thay cho bitmask đưa con số xuống 0,46 MB.

:::warning
Grammar cho phép không có nghĩa là từ vựng cho phép. Nếu ở một trạng thái không token nào đọc được, cả hàng bị che và softmax là NaN. Mục 8.8, bài 2 xử lý bằng tập trạng thái sống. Với PDA, điều kiện đủ và đơn giản là từ vựng có token cho từng byte riêng lẻ, như mọi tokenizer BPE mức byte.
:::

**Token cắt giữa một ký tự.** Từ vựng mức byte cũng có token kết thúc **giữa** một ký tự UTF-8, chẳng hạn chỉ một trong hai byte của "à" (mục 7.1, bài 2). Giải mã riêng từng token rồi mới đi trên automaton sẽ biến nó thành ký tự lỗi U+FFFD và che nhầm: tiếng Việt trong một chuỗi JSON hỏng ngay. Engine thật vì thế chạy PDA trên **byte**, và trạng thái phải nhớ cả ký tự đang dở; XGrammar làm vậy. Bài tập đi theo ký tự được vì bảng chữ của nó chỉ có ASCII.

## Mask trong một batch

Giờ đặt việc này vào vòng lặp sinh. Mỗi bước gồm forward trên GPU, rồi lấy mẫu; lấy mẫu cần mask.

**Nối tiếp.** Dựng mọi mask rồi mới chạy forward. Thời gian cộng vào nhau, và phần cộng tăng theo số hàng có ràng buộc. **Tính tay**: 64 hàng, mỗi mask 0,15 ms là 9,6 ms, làm một bước 10 ms dài gần gấp đôi. Với 0,018 ms thì thêm 1,2 ms, vẫn hơn một phần mười.

**Chồng lên forward.** Mask cho token sắp sinh phụ thuộc vào trạng thái grammar sau token **vừa rồi**. Token vừa rồi đã biết **trước khi** forward bắt đầu, vì nó chính là đầu vào của forward. Vậy hai việc không phụ thuộc nhau: GPU chạy forward, cùng lúc CPU dựng mask, và cả hai gặp nhau ở bước lấy mẫu:

$$t_\text{step} = \max(t_\text{forward},\ t_\text{mask}) + t_\text{lấy mẫu}$$

Mask miễn phí chừng nào nó ngắn hơn forward. Trong vòng lặp của vLLM 0.35.0 điều này thấy rõ trong ba dòng: phát lệnh forward không chờ, dựng bitmask, rồi chờ kết quả và lấy mẫu với bitmask.

:::question step-order

**Chia cho nhiều luồng.** Các hàng độc lập, nên có thể dựng song song. vLLM làm vậy khi có trên 128 request có ràng buộc, theo nhóm 16, với tối đa 8 luồng. Dưới ngưỡng đó, chi phí giao việc cho luồng không đáng. Thời gian khi đó là của luồng bận nhất, và một hàng rất chậm vẫn chặn cả batch: chia nhỏ không cứu được một grammar tồi.

:::question serial-overlap

XGrammar đo cả hệ thống ở batch 16: TPOT 9,0 ms khi không ràng buộc và 9,2 ms khi theo lược đồ JSON. Đó là kết quả nên kỳ vọng từ một cài đặt tốt. Nếu bạn thấy structured output làm TPOT tăng vài mili giây, hãy nghi ba thứ, theo thứ tự: mask không chồng lên forward, thư viện chạy trên cả từ vựng vì grammar rơi ra ngoài phần tính trước, hoặc CPU không đủ nhân cho engine.

**Khi token vừa rồi chưa biết.** Một số engine chuẩn bị bước sau trước khi bước này xong, để GPU không phải chờ CPU giữa hai bước (vLLM gọi là async scheduling). Lúc đó CPU chưa biết token vừa sinh, nên chưa dựng được mask. vLLM 0.35.0 vẫn phát forward trước, rồi **hoãn phần lấy mẫu** của bước đó tới khi token trước về và mask dựng xong. Vì thế một hàng có ràng buộc kéo cả bước về nhịp cũ. Khi tải có nhiều structured output, hãy đo lại xem việc chuẩn bị sớm còn lợi bao nhiêu.

## Biên dịch là một hàng đợi

Giả sử một lược đồ mới mất 300 ms để biên dịch. Nếu việc đó nằm trong vòng lặp sinh, 64 người đang đọc chữ bị đứng hình trong 300 ms, bằng ba mươi bước, vì một khách mới. Vì vậy biên dịch chạy ở **pool luồng riêng**, và request nằm ở trạng thái "chờ grammar": chưa được lập lịch, trong khi request khác vượt qua nó. Chi phí rơi đúng vào TTFT của người gây ra nó.

Lược đồ lại thường lặp lại: một ứng dụng gửi cùng lược đồ cho mọi request. Cache kết quả biên dịch, với ba quyết định:

- **Khóa** là grammar **và** mọi thứ khác ảnh hưởng tới bảng: tokenizer, và các tùy chọn như có cho phép khoảng trắng tự do không. Cùng lược đồ mà khác tokenizer thì bitmask hoàn toàn khác: bit $i$ chỉ một token khác.
- **Giới hạn theo byte**, không theo số mục, vì kích thước chênh nhau hàng nghìn lần. vLLM đặt nó qua `VLLM_XGRAMMAR_CACHE_MB`. Một mục lớn hơn cả giới hạn thì dùng xong bỏ: cất nó là đuổi mọi thứ khác mà vẫn không vừa.
- **Trạng thái** của mỗi request không nằm trong cache. Bảng dùng chung và chỉ đọc; ngăn xếp là của từng request. Để chung cả hai là hai request ghi đè trạng thái của nhau.

:::question cache-identity

**Lược đồ là đầu vào không tin được.** Nó đến từ người dùng, và biên dịch là một chương trình chạy trên nó. Một biểu thức chính quy ngắn có thể nở ra số trạng thái khổng lồ. Cần giới hạn thời gian biên dịch, giới hạn kích thước, và một grammar hỏng chỉ làm hỏng request của nó. Trong vLLM, lỗi biên dịch kết thúc đúng request đó, không phải engine, và biểu thức chính quy có hạn thời gian biên dịch riêng.

## Ghép với phần còn lại của engine

**Speculative decoding** (mục 20.1, bài 1) kiểm tra $K$ token nháp trong một forward và có thể nhận tới $K + 1$ token. Mỗi vị trí có một trạng thái grammar khác, nên cần **$K + 1$ hàng mask** cho mỗi request. Cách dựng: lấy mask, giả định token nháp đầu được nhận, đi một bước, lấy mask kế tiếp, và cứ thế. Rồi khi chỉ $j < K$ token nháp được nhận, trạng thái phải **quay lui**. Với ngăn xếp bất biến, quay lui chỉ là giữ lại con trỏ cũ; đó là lý do `advance` trong bài tập trả về ngăn xếp mới thay vì sửa ngăn xếp cũ.

**Tính tay**: văn bản `["a`, $K$ = 3 token nháp là `"`, `]`, `,`. Trước token nháp thứ nhất ngăn xếp là (C, Q), và `"` được phép. Trước token thứ hai là (C), và `]` được phép. Trước token thứ ba ngăn xếp đã rỗng: văn bản `["a"]` đã xong, chỉ EOS được phép, nên `,` bị loại. Phần nháp còn hai token, và bước này cần ba hàng mask thay vì $K + 1 = 4$. Engine biết điều đó trên CPU, trước khi gửi bản nháp đi. Nếu mô hình chỉ nhận token đầu, ngăn xếp quay về (C).

**Văn bản bắt buộc.** Sau `{"na` trong một lược đồ chỉ có trường `name`, bốn ký tự `me":` không có lựa chọn nào khác. Engine có thể chèn thẳng chúng vào mà không sinh từng token (jump-forward). Lợi về tốc độ, nhưng phải tách token **lại**, và không chỉ đoạn vừa chèn. Token `na` đã sinh cộng với `me` có thể thành một token `name`, nên engine phải lùi vài token, cắt KV cache và trạng thái grammar về đó, rồi prefill các token mới. Bỏ qua bước này thì mô hình thấy một cách tách nó hiếm khi gặp (mục 7.1, bài 3), và phần sau kém đi.

**Lời gọi công cụ** (mục 10.3, bài 1) là một chỗ hay dùng structured output, nhưng với `tool_choice="auto"` thì vLLM mặc định không bật nó. Khi bật, grammar bảo đảm cú pháp: đúng tên trường, đúng kiểu. Nó không bảo đảm giá trị đúng, nên bộ kiểm tra ở phía ứng dụng vẫn cần.

**Khi hết ngân sách token.** Grammar bảo đảm mọi tiền tố đều **có thể** hoàn thành, không bảo đảm nó **được** hoàn thành. Một request dừng vì `max_tokens` trả về JSON cụt. Luôn kiểm tra lý do dừng trước khi phân tích đầu ra. Và như mục 8.8, bài 2 đã chỉ ra, che từng bước không cho phân phối có điều kiện của mô hình: hãy tả định dạng trong prompt để mô hình vốn đã muốn đi đúng đường.

## Kiểm tra một hệ thống đang chạy

Bốn phép thử nhỏ tìm ra phần lớn lỗi ở đây, và không phép nào cần một mô hình tốt:

1. **Batch trộn.** Chạy cùng các request chat hai lần với temperature 0, một lần có và một lần không có request JSON bên cạnh. TPOT của chúng gần như không được đổi. Tăng nhiều nghĩa là mask không chồng lên forward.
2. **Logit ngẫu nhiên.** Thay logit bằng nhiễu: đầu ra vô nghĩa nhưng vẫn phải đúng cú pháp mỗi khi nó dừng vì EOS. Phép thử này tách lỗi của mask khỏi chất lượng của mô hình, và bài tập có một bản nhỏ của nó.
3. **Lược đồ hỏng**, gửi giữa lúc tải cao: chỉ request đó nhận lỗi.
4. **Hai request cùng lược đồ**, chạy so le: kết quả phải như khi chạy một mình. Sai nghĩa là trạng thái bị dùng chung.

## Bài tập

Bài tập dùng NumPy và PDA nhỏ của bài, có sẵn trong `nested_lists`. Phần cần viết trong `grammar_masks.py`:

- `advance` và `classify`: đi trên ngăn xếp thật, và đi khi chỉ biết đỉnh.
- `pack_bits`, `build_entry`, `fill_row`, `batch_masks`, `apply_masks`: từ phân loại tới mask của cả batch.
- `CompileCache`: LRU theo byte.
- `fill_time`, `step_time`: thời gian của một bước.

Test kiểm tra rằng mask bằng kết quả chạy thẳng trên cả từ vựng ở mọi ngăn xếp tới độ sâu 4, rằng hai loại "được phép" và "bị cấm" đúng với mọi thứ nằm bên dưới, rằng lúc chạy chỉ các token còn tùy bị đọc lại, rằng EOS chỉ xuất hiện khi văn bản xong, và rằng một lần biên dịch hỏng hay quá lớn không làm hại cache.

:::exercise grammar-masks

## Tóm tắt

- Ba chi phí: biên dịch (một lần), dựng mask (mỗi hàng, mỗi bước), áp mask (rẻ). Chỉ người đòi ràng buộc nên trả hai cái đầu.
- Grammar lồng nhau cần ngăn xếp, nhưng đỉnh ngăn xếp đã quyết định gần hết từ vựng; chỉ các token lấy hết phần biết mà còn ký tự mới phải kiểm tra lúc chạy.
- Token vừa sinh đã biết trước forward, nên mask dựng cùng lúc với forward: $\max$ thay cho tổng.
- Biên dịch ngoài vòng lặp, cache theo grammar và tokenizer với giới hạn byte, coi lược đồ là đầu vào không tin được.
- Speculative decoding cần $K + 1$ hàng mask và quay lui (mục 20.1); cú pháp đúng không thay cho việc kiểm tra giá trị (mục 10.3, bài 1).
