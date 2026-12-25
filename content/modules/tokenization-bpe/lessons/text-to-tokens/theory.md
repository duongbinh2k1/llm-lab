# Từ văn bản tới token

Mô hình ngôn ngữ không đọc chữ. Nó nhận một dãy số nguyên, mỗi số là chỉ số một hàng của ma trận embedding (mục 5.3, bài 1), và trả về phân phối trên cùng tập chỉ số đó. **Tokenizer** là phần biến văn bản thành dãy số này và biến ngược lại. Nó chạy ở mọi nơi có văn bản: lúc chuẩn bị dữ liệu huấn luyện, lúc đếm token để tính tiền và kiểm tra cửa sổ ngữ cảnh, và ở mỗi bước sinh để trả chữ về cho người dùng.

Một tokenizer hiện đại gồm bốn tầng nối tiếp: **chuẩn hóa** (normalization) đưa văn bản về một dạng chuẩn; **tách thô** (pre-tokenization) cắt nó thành các mảnh, thường là từ kèm khoảng trắng đứng trước; **mô hình** (BPE, WordPiece hay Unigram) tách mỗi mảnh thành token trong từ vựng; **hậu xử lý** (post-processing) thêm token đặc biệt như `<s>`, `</s>`. Giải mã đi theo chiều ngược lại.

Bài này đi qua những gì nằm dưới tầng mô hình: ký tự, code point, byte UTF-8, chuẩn hóa, lựa chọn đơn vị cơ sở và tách thô, rồi cái giá của kích thước từ vựng. Bài 2 dạy BPE; bài 3 là các lỗi mà tokenizer gây ra trong một hệ thống thật.

Tiếng Việt là ví dụ xuyên suốt, vì nó đủ khác tiếng Anh để làm lộ ra mọi giả định ngầm. Các con số dưới đây đo trên **kho bài giảng của chính Lab**: lời giảng tiếng Việt trong 74 bài lý thuyết của 22 module có trong Lab lúc đo (mục 0.1–5.3 và mục 8.3–8.6; không tính mục 6.1, 7.1, 7.2), đã bỏ code, công thức, bảng và tiêu đề, tổng cộng 699 845 ký tự. Khi Lab có thêm module, chạy lại phép đo sẽ cho số khác.

## Ký tự, code point và byte UTF-8

Unicode gán cho mỗi ký tự một số gọi là **code point**, viết U+XXXX: `A` là U+0041, `đ` là U+0111, `ệ` là U+1EC7, 😀 là U+1F600. Không gian code point đi tới U+10FFFF; bảng Unicode 15.0 mà Python 3.12 dùng có 149 186 ký tự đã gán (không tính ký tự điều khiển, vùng dùng riêng và surrogate), và bản Unicode 17.0 có 159 801. `len()` của một `str` Python đếm code point, không đếm byte.

Để lưu hay gửi đi, code point được mã hóa thành byte. **UTF-8** dùng 1 tới 4 byte tùy độ lớn:

| Khoảng code point | Số byte | Dạng bit |
|---|---|---|
| U+0000–U+007F | 1 | `0xxxxxxx` |
| U+0080–U+07FF | 2 | `110xxxxx 10xxxxxx` |
| U+0800–U+FFFF | 3 | `1110xxxx 10xxxxxx 10xxxxxx` |
| U+10000–U+10FFFF | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` |

Byte đầu (lead byte) cho biết độ dài của chuỗi; các byte sau đều có dạng `10xxxxxx` (byte nối tiếp, continuation byte), nên từ một vị trí bất kỳ ta luôn tìm lại được ranh giới ký tự. Ví dụ tính tay với `ệ` = U+1EC7 = `0001 1110 1100 0111` (16 bit, cần 3 byte): bốn bit đầu `0001` vào byte đầu thành `1110 0001` = 0xE1, sáu bit tiếp `111011` thành `10111011` = 0xBB, sáu bit cuối `000111` thành `10000111` = 0x87. Vậy `ệ` là ba byte E1 BB 87 (một byte riêng lẻ viết 0xE1; một dãy byte viết hệ 16, cách nhau bằng khoảng trắng, như E1 BB 87).

Một chuỗi byte bất kỳ không phải lúc nào cũng là UTF-8 hợp lệ. Các loại lỗi cần bắt: byte không bao giờ xuất hiện trong UTF-8 (0xC0, 0xC1, 0xF5–0xFF), byte nối tiếp đứng một mình, chuỗi thiếu byte nối tiếp (bị cắt cụt hay bị chen một byte khác), dạng **dài thừa** (overlong), và code point surrogate (U+D800–U+DFFF, dành riêng cho UTF-16) hay vượt U+10FFFF. Dạng dài thừa, ví dụ C0 80 mã hóa U+0000 bằng hai byte thay vì một, bị cấm vì cho hai cách viết cùng một ký tự; nó từng là đường vòng qua bộ lọc bảo mật.

Tiếng Việt rơi vào ba nhóm độ dài. Chữ cái không dấu là ASCII, 1 byte. Các chữ trong Latin-1 và Latin Extended (`à á â ã è é ê ì í ò ó ô õ ù ú ý ă đ ĩ ũ ơ ư`) là 2 byte. Các chữ còn lại nằm trong khối U+1EA0–U+1EF9, mỗi chữ 3 byte: mọi chữ có dấu thanh chồng lên dấu mũ, dấu móc hay dấu trăng, mọi chữ có dấu nặng hay dấu hỏi, và ba chữ `ẽ`, `ỳ`, `ỹ` (`ạ ả ấ ầ ẩ ẫ ậ ắ ... ệ ộ ợ ự ỷ ỹ`). Trên kho bài giảng:

| Đại lượng | Giá trị |
|---|---|
| Ký tự (code point) | 699 845 |
| Byte UTF-8 | 896 104 |
| Byte mỗi ký tự | 1,280 |
| Ký tự 1 / 2 / 3 byte | 81,75 % / 8,46 % / 9,79 % |
| Riêng chữ cái: 1 / 2 / 3 byte | 74,78 % / 11,69 % / 13,53 % |

Cứ bốn chữ cái tiếng Việt thì có một chữ nhiều byte. Hệ quả thực tế: giới hạn độ dài tính bằng byte (cột `VARCHAR` của nhiều cơ sở dữ liệu, header HTTP, giới hạn kích thước request) và giới hạn tính bằng ký tự cho hai con số khác nhau, và cắt một chuỗi UTF-8 ở vị trí byte tùy ý có thể cắt đôi một chữ. "Tiếng Việt" có 10 ký tự nhưng 14 byte.

:::question utf8-bytes

## Chuẩn hóa: NFC, NFD và NFKC

Cùng một chữ có thể viết bằng nhiều dãy code point. `ệ` có dạng **dựng sẵn** (precomposed) U+1EC7, và dạng **tổ hợp**: `e` theo sau là dấu nặng U+0323 rồi dấu mũ U+0302. Unicode coi hai dạng là **tương đương chính tắc** (canonical equivalence): hiển thị như nhau, nghĩa như nhau. Nhưng so sánh chuỗi, băm, tìm kiếm và tokenizer làm việc trên code point, nên với chúng đây là hai chuỗi khác nhau.

Unicode định nghĩa các dạng chuẩn: **NFD** tách mọi chữ thành chữ gốc cộng các dấu tổ hợp, xếp các dấu theo một thứ tự cố định (theo lớp tổ hợp, canonical combining class: dấu nặng có lớp 220, đứng trước dấu mũ lớp 230); **NFC** tách rồi ghép lại thành dạng dựng sẵn khi có.

`ệ` ở NFC là 1 code point, 3 byte; ở NFD là 3 code point, 1 + 2 + 2 = 5 byte. `đ` không tách được (nét ngang không phải dấu tổ hợp), nên "đường" ở NFD là `đ u ◌̛ o ◌̛ ◌̀ n g`: 8 code point, 12 byte, so với 5 code point, 9 byte ở NFC. Trên cả kho bài giảng, chuyển sang NFD làm số code point tăng 1,240 lần và số byte tăng 1,168 lần.

Văn bản không ở dạng NFC xuất hiện thật trong dữ liệu. Bảng mã "Unicode tổ hợp" của bộ gõ UniKey ghi chữ cái có mũ, móc hay trăng ở dạng dựng sẵn rồi thêm một dấu thanh tổ hợp (`ế` = `ê` + U+0301), một dạng không phải NFC mà cũng không phải NFD. Tên file trên hệ thống tệp HFS+ cũ của macOS được lưu ở một biến thể của NFD, và văn bản chép từ PDF hay trang web cũ có thể trộn nhiều dạng. Một kho huấn luyện cào từ web có nhiều dạng của cùng một từ; NFC đưa tất cả về cùng một chuỗi.

**NFKC** và **NFKD** đi xa hơn: ngoài tương đương chính tắc, chúng gộp các ký tự **tương đương tương thích** (compatibility): chữ ghép `ﬁ` thành `fi`, chữ số toàn độ rộng `１２３` thành `123`, số mũ `x²` thành `x2`. Phép này làm mất thông tin: `x²` và `x2` không cùng nghĩa.

Mỗi tokenizer thật xử lý chuẩn hóa một kiểu. Lab có sẵn hai tokenizer để đo trực tiếp: của CLIP (mô hình ghép ảnh với văn bản của OpenAI, Radford và cộng sự, 2021), mà phần văn bản dùng một BPE học chủ yếu trên tiếng Anh, và của `paraphrase-multilingual-MiniLM-L12-v2`, mô hình embedding câu đa ngữ mà mục 4.4 đã dùng, mượn tokenizer của XLM-R (một mô hình kiểu BERT huấn luyện trên khoảng 100 ngôn ngữ, Conneau và cộng sự, 2020). GPT-2 đứng thêm để so sánh:

- Tokenizer của CLIP (BPE mức byte, xem phần sau) chuẩn hóa NFC, đổi chữ thường và gộp khoảng trắng: mười câu tiếng Việt ở dạng NFC hay NFD đều cho 559 token.
- Tokenizer của `paraphrase-multilingual-MiniLM-L12-v2` (SentencePiece Unigram của XLM-R) có bộ chuẩn hóa kiểu NFKC: `ﬁ １２３ x²` thành `fi 123 x2`. Với văn bản NFD nó không ghép lại đúng: "Tiếng Việt" ở NFD thành `Tiêng Viẹt`, **mất dấu thứ hai** của mỗi chữ, và mười câu tiếng Việt tăng từ 171 lên 227 token (1,33 lần).
- Tokenizer BPE mức byte của GPT-2 không chuẩn hóa gì: NFC và NFD cho hai dãy token khác hẳn nhau.

Quy tắc cho một hệ thống: chuẩn hóa về NFC **một lần, ở biên** (lúc nạp dữ liệu và lúc nhận request), giống hệt nhau khi huấn luyện và khi phục vụ. NFC không làm mất thông tin, còn NFKC thì có, nên chỉ dùng NFKC khi đã chấp nhận điều đó (ví dụ cho tìm kiếm, không cho văn bản đưa vào mô hình sinh).

:::question nfd-length

## Đơn vị cơ sở: từ, ký tự hay byte

Có ba lựa chọn hiển nhiên cho "một token". **Từ** cho dãy ngắn nhất, nhưng từ vựng không bao giờ đủ: tên riêng, lỗi chính tả, số, từ mới đều thành **ngoài từ vựng** (out-of-vocabulary, OOV) và bị thay bằng một token `<unk>` không mang thông tin gì. **Ký tự** gần như không có OOV, nhưng cần hàng chục nghìn mục để phủ chữ Hán, và dãy dài gấp nhiều lần. **Byte** chỉ cần 256 mục và không bao giờ OOV, nhưng dãy còn dài hơn: 1,28 byte mỗi ký tự với lời văn tiếng Việt, 4 byte mỗi ký tự với emoji.

Tokenizer **subword** (từ con) nằm giữa: từ phổ biến là một token, từ hiếm được ghép từ vài mảnh. Câu hỏi còn lại là đơn vị nhỏ nhất.

Tokenizer của MiniLM dùng ký tự làm đơn vị nhỏ nhất và không có byte fallback (đoạn sau): đo trên kho bài giảng, không có token `<unk>` nào trong 195 823 token, nhưng mọi ký tự không có trong 250 002 mục từ vựng của nó, như 🦜, 𓀀 hay ꙮ, đều thành `<unk>` (id 3), và giải mã bỏ luôn token đó: "🫠 xin chào" giải mã thành " xin chào". Một hệ thống dùng tokenizer như vậy để khử trùng lặp hay để tìm kiếm sẽ coi hai câu chỉ khác nhau ở một ký tự hiếm là một.

**BPE mức byte** (byte-level BPE) của GPT-2 (Radford và cộng sự, 2019) bắt đầu từ 256 byte, nên mọi chuỗi đều mã hóa được. Từ vựng GPT-2 có 50 257 mục: 256 byte, 50 000 token do ghép (bài 2) và một token đặc biệt `<|endoftext|>`. LLaMA (Touvron và cộng sự, 2023) đi đường khác tới cùng đích: BPE của SentencePiece trên ký tự, kèm **byte fallback**: ký tự không có trong từ vựng được tách thành các byte UTF-8 của nó thay vì thành `<unk>`.

Để ghi một token byte vào file từ vựng dạng văn bản, GPT-2 ánh xạ mỗi byte tới một ký tự in được: các byte `!`–`~`, `¡`–`¬` và `®`–`ÿ` giữ nguyên ký tự cùng mã, 68 byte còn lại (điều khiển, khoảng trắng, vài byte Latin-1) lần lượt thành U+0100, U+0101, ... Khoảng trắng 0x20 thành `Ġ` (U+0120), xuống dòng thành `Ċ`, và " Việt" hiện ra là `ĠViá»ĩt`. Bảng này chỉ là cách hiển thị, không ảnh hưởng tới thuật toán; nó là lý do các file `vocab.json` và `merges.txt` đầy những chữ lạ.

Tokenizer CLIP dùng đúng bảng đó; từ vựng 49 408 mục của nó gồm 256 byte, 256 byte có hậu tố kết thúc từ `</w>`, 48 894 token ghép và 2 token đặc biệt.

:::question unit-choice

## Tách thô: regex của GPT-2

Trước khi ghép, văn bản được cắt thành các mảnh, và mọi token đều nằm gọn trong một mảnh. GPT-2 cắt bằng regex sau, thử các nhánh theo thứ tự ở mỗi vị trí:

```text
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Từng nhánh: bảy dạng rút gọn tiếng Anh; một khoảng trắng tùy chọn rồi một dãy chữ cái (`\p{L}` là mọi chữ cái Unicode); tương tự với chữ số (`\p{N}`); tương tự với dãy ký hiệu không phải chữ, số hay khoảng trắng; một dãy khoảng trắng chừa lại khoảng trắng cuối nếu sau nó còn chữ (`\s+(?!\S)`); và dãy khoảng trắng còn lại. Kết quả trên `"Hello world's  123   x\n\n"` là `Hello`, ` world`, `'s`, ` `, ` 123`, `  `, ` x`, `\n\n`.

Ba hệ quả thiết kế. Khoảng trắng dính vào **đầu** từ đứng sau, nên ` world` và `world` là hai token khác nhau (bài 3 cho thấy hệ quả của việc này). Chữ, số và dấu câu không bao giờ chung một token, nên từ vựng không phí chỗ cho `dog.`, `dog!`, `dog?`. Và các dạng rút gọn chỉ khớp chữ thường: mã nguồn GPT-2 có ghi chú rằng lẽ ra nên thêm `re.IGNORECASE`, và `IT'S` bị cắt thành `IT`, `'`, `S`.

Pattern của `cl100k_base` (tokenizer của GPT-4 trong thư viện tiktoken) khác ở ba chỗ: rút gọn không phân biệt hoa thường (`'(?i:[sdmt]|ll|ve|re)`); số bị cắt thành nhóm **tối đa 3 chữ số** (`\p{N}{1,3}`) và không mang khoảng trắng đứng trước; và một dãy chữ cái có thể mang theo một ký tự đứng trước bất kỳ không phải chữ, số hay dấu xuống dòng (không chỉ khoảng trắng).

Module `re` của Python không có `\p{L}`. Có hai cách thay thế: cài gói `regex` (không có sẵn trong Lab), hoặc phân loại từng ký tự bằng `unicodedata.category`: nhóm bắt đầu bằng `L` là chữ cái, bằng `N` là số. Bài tập làm theo cách thứ hai. Với các trường hợp đơn giản, `[^\W\d_]` của `re` (ký tự "từ" nhưng không phải số hay gạch dưới) cũng xấp xỉ được `\p{L}`, nhưng nó coi cả `²`, `½` là chữ cái (`\d` của `re` chỉ khớp chữ số thập phân), nên `x²` thành một mảnh, còn GPT-2 cắt `x` và `²` ra hai mảnh.

Ở đây NFD gây lỗi lần thứ hai. Dấu tổ hợp có category `Mn`, không phải chữ cái, nên regex của GPT-2 cắt "Tiếng Việt" ở NFD thành `Tie`, `◌̂◌́`, `ng`, ` Vie`, `◌̣◌̂`, `t`: dấu thành một mảnh riêng, và không token nào học được trên văn bản NFC dùng lại được. Bài 2 đo hệ quả: cùng một văn bản, mã hóa ở NFD tốn gấp 3,2 lần số token.

:::question pretokenize-output

## Kích thước từ vựng: tham số và độ dài chuỗi

Từ vựng lớn hơn thì mỗi token chứa nhiều văn bản hơn, nhưng mô hình phải trả giá ở hai đầu: ma trận embedding $V \times d$ ở đầu vào và lớp đầu ra (LM head) $d \times V$ ở cuối. Mục 5.3, bài 1 đã đếm cho GPT-2 bản nhỏ: $Vd = 38\,597\,376$, khoảng 31 % tham số.

Với các mô hình đa ngữ nhỏ, tỉ lệ còn cao hơn: MiniLM có ma trận embedding $250\,037 \times 384 = 96\,014\,208$ tham số trên tổng 117 654 272, tức 81,6 % (đếm từ header của file `model.safetensors`; ma trận có 35 hàng nhiều hơn số mục của tokenizer). Llama 3 8B có $V = 128\,256$, $d = 4\,096$ và không dùng chung hai ma trận: $2Vd = 1\,050\,673\,152$, hơn 1 tỉ tham số chỉ để vào và ra.

Tính toán cũng tăng theo $V$. LM head tốn $2Vd$ FLOP mỗi token, khoảng 1,05 GFLOP với Llama 3 8B. Khi huấn luyện, logits là một tensor (số token) × $V$: một batch 16 384 token ở FP32 là $16\,384 \times 128\,256 \times 4$ byte $\approx 7{,}83$ GiB, chỉ cho một tensor, trước cả softmax và gradient của nó (vì thế các thư viện huấn luyện gộp log-softmax, cross-entropy và backward của chúng, mục 5.1, bài 3). Token hiếm trong một từ vựng lớn cũng nhận ít gradient, nên embedding của chúng học kém (bài 3).

Đổi lại, dãy ngắn hơn. Attention tốn chi phí bậc hai theo số token và KV cache tăng tuyến tính theo nó (mục 8.3–8.6), cửa sổ ngữ cảnh tính bằng token, và API tính tiền theo token. Llama 3 tăng từ vựng từ 32 000 của Llama 2 lên 128 256; báo cáo của Meta (Grattafiori và cộng sự, 2024) ghi tỉ lệ nén trên một mẫu tiếng Anh tăng từ 3,17 lên 3,94 ký tự mỗi token.

Với tiếng Việt, đo trên phần bài giảng của ba module mục 5.1–5.3 (95 179 ký tự). Ở đây "từ" là một dãy ký tự giữa hai khoảng trắng; với tiếng Việt đó là một âm tiết, nên "tiếng Việt" tính là hai từ:

| Tokenizer | Kích thước từ vựng | Ký tự mỗi token | Token mỗi từ |
|---|---|---|---|
| Byte thuần | 256 | 0,79 | 5,95 |
| CLIP (BPE, chủ yếu tiếng Anh) | 49 408 | 1,32 | 3,55 |
| MiniLM (Unigram, đa ngữ) | 250 002 | 3,52 | 1,33 |

Từ vựng của CLIP lớn gấp gần 200 lần byte thuần nhưng chỉ nén tiếng Việt thêm 1,7 lần: không token nào của nó chứa một chữ trong khối U+1EA0–U+1EF9, nên mọi chữ như `ế`, `ệ` đều bị tách thành từng byte. Kích thước từ vựng chỉ có ích cho những ngôn ngữ mà dữ liệu huấn luyện tokenizer chứa đủ. Bài 2 huấn luyện một BPE nhỏ trên chính kho này và cho thấy điều ngược lại: 4 256 mục học trên văn bản cùng loại đạt mức nén ngang MiniLM.

:::question vocab-params

:::question vocab-tradeoffs

## Bài tập

Bài tập viết phần dưới tầng mô hình của một tokenizer, chỉ dùng thư viện chuẩn:

- `utf8_encode` và `utf8_decode`: UTF-8 viết tay bằng phép toán bit, giải mã chặt, báo vị trí của chuỗi lỗi (dài thừa, surrogate, cắt cụt, byte không mở đầu được).
- `complete_prefix_length`: số byte đầu giải mã được ngay mà không cắt đôi một ký tự, dùng khi stream văn bản (gửi dần từng phần, bài 3).
- `bytes_to_unicode`: bảng byte sang ký tự in được của GPT-2.
- `char_class` và `pretokenize`: tách thô đúng như regex của GPT-2, với `\p{L}`, `\p{N}` và `\s` lấy từ `unicodedata`.

Test kiểm tra mã hóa và giải mã khớp codec của Python trên văn bản ngẫu nhiên và trên mọi biên độ dài, từng loại byte lỗi kèm vị trí, mọi điểm cắt của một câu tiếng Việt, các mục đã biết của bảng GPT-2, và so `pretokenize` với một regex tham chiếu dựng bằng `re` trên văn bản Unicode ngẫu nhiên.

:::exercise utf8-and-pretokenize

## Tóm tắt

- Số byte và số code point của một chuỗi khác nhau; cắt chuỗi UTF-8 ở vị trí byte tùy ý có thể cắt đôi một chữ có dấu.
- Cùng một chữ có nhiều dãy code point. Chuẩn hóa NFC một lần ở biên, giống nhau khi huấn luyện và khi phục vụ; NFKC làm mất thông tin.
- Đơn vị cơ sở là byte, hay ký tự kèm byte fallback, thì không cần `<unk>`.
- Từ vựng lớn hơn cho dãy ngắn hơn nhưng làm embedding, LM head và logits lớn theo $V$, và chỉ có ích cho ngôn ngữ mà dữ liệu huấn luyện tokenizer chứa đủ.
- Bài 2 học cách ghép byte thành token; bài 3 dùng ranh giới ký tự khi stream.
