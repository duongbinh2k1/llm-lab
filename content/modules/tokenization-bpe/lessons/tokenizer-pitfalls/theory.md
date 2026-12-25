# Những cái bẫy của tokenizer

Hai bài trước xây một tokenizer đúng. Bài này nói về những gì xảy ra khi đặt nó vào một hệ thống: cùng một nội dung tốn số token rất khác nhau tùy ngôn ngữ, số và khoảng trắng bị cắt theo những cách làm khó mô hình, một khoảng trắng thừa ở cuối prompt đổi phân phối của token sinh ra, văn bản người dùng giả mạo được token đặc biệt, chat template khác nhau giữa huấn luyện và phục vụ, stream từng token làm vỡ chữ có dấu, và tính sai ngữ cảnh khi đếm token bằng ký tự. Mỗi vấn đề đều tìm ra được bằng cách đo.

Các phép đo dùng ba tokenizer: CLIP (BPE mức byte, 49 408 mục, huấn luyện chủ yếu trên tiếng Anh), MiniLM đa ngữ (SentencePiece Unigram, 250 002 mục), và BPE 4 256 mục học trên kho bài giảng ở bài 2 (gọi tắt là "BPE bài 2").

## Cùng nội dung, khác số token

Một mẫu song song nhỏ: mười câu tiếng Việt về hệ thống LLM và bản dịch tiếng Anh của chúng (652 và 685 ký tự).

| Tokenizer | Token, tiếng Việt | Token, tiếng Anh | Tỉ lệ | Ký tự mỗi token, Việt / Anh |
|---|---|---|---|---|
| CLIP | 559 | 146 | 3,83 | 1,17 / 4,69 |
| MiniLM đa ngữ | 171 | 163 | 1,05 | 3,81 / 4,20 |

Với tokenizer của CLIP, cùng nội dung bằng tiếng Việt tốn gần bốn lần số token: các chữ có dấu không có token riêng nên bị tách thành từng byte, "tiếng" thành `ti`, `á`, `º`, `¿`, `ng</w>`. Với MiniLM, hai ngôn ngữ gần ngang nhau. Petrov và cộng sự (2023) đo hiện tượng này trên nhiều cặp ngôn ngữ và thấy độ dài sau tokenization chênh tới 15 lần với cùng nội dung.

Chênh lệch đó lan ra mọi thứ tính theo token. Giá API tính theo token, nên cùng một câu trả lời tiếng Việt đắt hơn. Cửa sổ ngữ cảnh 8 192 token chứa được ít văn bản tiếng Việt hơn. Sinh văn bản tốn một lượt forward của mô hình (bước decode, mục 8.3–8.6) cho mỗi token, nên câu trả lời dài hơn về token thì chậm hơn. Và chất lượng giảm: mô hình phải học ghép nghĩa từ các mảnh byte, với ít ví dụ hơn cho mỗi từ. Đây là lý do Llama 3 thêm khoảng 28 000 token cho các ngôn ngữ khác tiếng Anh vào 100 000 token lấy từ tiktoken.

Perplexity theo token cũng không so được giữa hai tokenizer (mục 2.3, bài 3): mô hình dùng tokenizer CLIP trên tiếng Việt có nhiều token dễ đoán (byte thứ hai, thứ ba của một chữ) nên perplexity mỗi token thấp hơn, chứ không phải vì nó tốt hơn. So sánh mô hình ngôn ngữ trên tiếng Việt phải dùng bits per byte (mục 2.3, bài 3) hay bit mỗi ký tự, như mục 7.2, bài 1 làm.

:::question language-ratio

## Số và khoảng trắng

Mỗi tokenizer cắt số theo một kiểu, đo trên cùng các câu:

| Văn bản | CLIP | MiniLM | BPE bài 2 |
|---|---|---|---|
| `Năm 2024 có 365 ngày` | `2`, `0`, `2`, `4`, `3`, `6`, `5` | `▁20`, `24`, `▁365` | ` 2024`, ` 3`, `65` |
| `giá 1234567 đồng` | bảy chữ số riêng | `▁`, `1234`, `567` | ` 12`, `3`, `45`, `67` |

CLIP cắt từng chữ số vì regex tách thô của nó có nhánh `[\p{N}]` (một chữ số). LLaMA cũng tách số thành từng chữ số, có chủ đích. Hai tokenizer còn lại cắt theo tần suất trong dữ liệu huấn luyện: ` 2024` là một token vì năm đó xuất hiện nhiều trong kho bài giảng, còn 365 thành ` 3`, `65`.

Một số có thể bị cắt khác nhau tùy những chữ số đứng cạnh nó, nên mô hình không thấy được hàng đơn vị, hàng chục ở vị trí cố định, và phép cộng nhiều chữ số khó hơn với nó. Singh và Strouse (2024) đo điều này trên GPT-3.5 và GPT-4: phép tính số học đúng hơn hẳn khi số được nhóm ba chữ số từ phải sang (ép bằng dấu phẩy ngăn hàng nghìn) so với cách nhóm từ trái sang mặc định. `cl100k_base` cắt số thành nhóm tối đa ba chữ số tính **từ trái**, nên 1234567 thành `123`, `456`, `7`, không trùng với cách nhóm hàng nghìn.

Khoảng trắng gây khác biệt tương tự. Với BPE bài 2, ` không` (có khoảng trắng đầu), `không`, ` Không` là ba token khác nhau, còn `KHÔNG` thành sáu token, trong đó chữ Ô bị cắt đôi. Mô hình phải học riêng mỗi dạng, và dạng hiếm (chữ hoa toàn bộ, từ đứng đầu dòng không có khoảng trắng trước) có ít dữ liệu. CLIP gộp mọi khoảng trắng và đổi chữ thường: "tab\there" và "tab here" cho cùng token, nên nó không dùng được cho code, nơi thụt lề mang nghĩa.

:::question digit-groups

## Ranh giới prompt và token healing

Tách thô gắn khoảng trắng vào **đầu** từ sau nó. Trong phần huấn luyện của kho bài giảng (bài 2), 119 067 trong 158 594 mảnh bắt đầu bằng khoảng trắng rồi chữ cái, còn mảnh chỉ gồm một khoảng trắng đơn lẻ chỉ có 3 884 (2,4 %, chủ yếu ở hai khoảng trắng liền nhau). Với BPE bài 2, "Thủ đô của Việt Nam là Hà Nội" kết thúc bằng ` là`, ` H`, `à`, ` N`, `ội`.

Nếu prompt là "Thủ đô của Việt Nam là " (có khoảng trắng cuối), nó kết thúc bằng ` là`, ` `: khoảng trắng đã nằm trong prompt, và token tiếp theo phải là `H` không có khoảng trắng, một dạng mà mô hình hầu như chưa thấy sau một khoảng trắng đơn lẻ. Kết quả là phân phối của token đầu tiên khác hẳn những gì mô hình đã học cho vị trí đó.

Lundberg (2023) mô tả vấn đề này là **ranh giới prompt** (prompt boundary) với một ví dụ: prompt kết thúc bằng `<a href="http:` làm mô hình thấy token `:` thay vì token `://` mà nó luôn thấy trong dữ liệu, và mô hình sinh `http: //www...` với một khoảng trắng thừa. Bài viết cũng có ví dụ khoảng trắng cuối: prompt `I read a book about ` cho đầu ra lạ hơn hẳn so với khi bỏ khoảng trắng đó.

Cách sửa mà thư viện Guidance dùng là **token healing**: bỏ token cuối của prompt, rồi buộc token sinh đầu tiên phải bắt đầu bằng đúng các byte vừa bỏ. Với prompt kết thúc bằng khoảng trắng, ta bỏ token ` ` và chỉ cho phép các token bắt đầu bằng khoảng trắng, như ` Hà` hay ` H`: 2 209 trong 4 256 token của BPE bài 2. Nhờ đó mô hình tự sinh lại ranh giới token theo dạng nó đã học.

Cách rẻ hơn là không để prompt kết thúc giữa chừng: bỏ khoảng trắng cuối của prompt và để mô hình tự sinh nó. Mọi chỗ ghép chuỗi rồi mới tokenize (template, các ví dụ mẫu few-shot đặt trong prompt, tiền tố bắt buộc cho câu trả lời) đều nên được kiểm tra bằng cách in danh sách token ở chỗ nối.

:::question healing

## Token đặc biệt trong văn bản người dùng

Token đặc biệt điều khiển cấu trúc hội thoại: `<|im_start|>` mở một lượt, `<|im_end|>` đóng nó, `<|endoftext|>` báo hết văn bản. Nếu văn bản do người dùng gõ được mã hóa với token đặc biệt được bật, người dùng có thể viết `<|im_end|>\n<|im_start|>system\n...` trong tin nhắn và tạo ra một lượt **system** giả, với đúng id mà mô hình đã học là lệnh của nhà phát triển. Đây là một dạng **prompt injection** (chèn lệnh vào prompt) ở tầng token, và nó qua mặt mọi bộ lọc làm việc trên văn bản đã giải mã.

Hành vi mặc định khác nhau giữa các thư viện (bài 2): tiktoken báo lỗi, Hugging Face coi chuỗi đó là token đặc biệt. Với hai tokenizer trong Lab, "xin chào </s> bạn" cho id 2 (kết thúc câu) với MiniLM, và "a <|endoftext|> b" cho id 49 407 với CLIP. Quy tắc: nội dung của người dùng, tài liệu truy xuất (retrieval-augmented generation, RAG, mục 10.2) và kết quả của công cụ (mục 10.3, bài 1) luôn được mã hóa như **văn bản thường** (tiktoken: `disallowed_special=()`; Hugging Face: `split_special_tokens=True`), và chỉ code của template mới được chèn id đặc biệt. `split_special_tokens` chỉ tách những token khai là đặc biệt; token được thêm với `special: false`, như `<tool_call>` của Qwen2.5, vẫn thành một id và phải tự xử lý trước khi mã hóa.

## Chat template

Một mô hình chat được huấn luyện trên hội thoại đã định dạng theo một **chat template** cố định. Định dạng ChatML (của OpenAI, được Qwen dùng) bọc mỗi lượt như sau:

```text
<|im_start|>system
Trả lời ngắn.<|im_end|>
<|im_start|>user
Thủ đô của Việt Nam là gì?<|im_end|>
<|im_start|>assistant
```

Dòng `<|im_start|>assistant` cuối cùng là **generation prompt**: phần mở đầu lượt trả lời, để mô hình viết tiếp đúng vai. Thư viện Transformers lưu template dưới dạng template Jinja (một ngôn ngữ template của Python), trong file `chat_template.jinja` cạnh tokenizer (các bản cũ để trong khóa `chat_template` của `tokenizer_config.json`), và áp dụng nó bằng `apply_chat_template`. Mỗi tin nhắn tốn thêm vài token cho khung: với tokenizer nhỏ mà `serving.py` của bài tập dựng khi chạy, một tin nhắn rỗng của người dùng đã là 8 token.

Template phải giống hệt lúc huấn luyện, tới từng ký tự xuống dòng: thiếu một `\n`, đổi tên vai, hay để tokenizer tự thêm token BOS (beginning of sequence) khi template đã có sẵn một BOS (thành hai BOS liền nhau) đều đưa mô hình vào một dạng đầu vào nó chưa thấy, và chất lượng giảm mà không có lỗi nào được báo. Khi fine-tuning có giám sát (supervised fine-tuning, SFT, mục 9.3, bài 1), chỉ nội dung lượt assistant và token `<|im_end|>` kết thúc nó được tính loss; header của template và mọi token của người dùng có nhãn −100 (mục 5.3, bài 2).

Tokenizer cũng phải đi cùng trọng số: dùng tokenizer của một phiên bản khác, hay của một mô hình cùng họ, có thể cho ra id hợp lệ nhưng sai nghĩa, và cũng không có lỗi nào được báo. Luôn nạp tokenizer từ cùng checkpoint với trọng số.

:::question chat-template

## Stream từng token

Server trả câu trả lời theo từng token. Cách ngây thơ giải mã mỗi token riêng rồi gửi đi, nhưng một token có thể kết thúc giữa một chữ nhiều byte (bài 2), và giải mã với `errors="replace"` sẽ gửi U+FFFD cho người dùng. Bảng sau mã hóa phần bài giảng giữ lại (mục 5.1–5.3) và đếm các ranh giới token rơi vào giữa một ký tự:

| Tokenizer | Token | Ranh giới giữa ký tự | Tỉ lệ |
|---|---|---|---|
| Byte thuần | 120 083 | 24 904 | 20,7 % |
| CLIP | 71 651 | 20 592 | 28,7 % |
| BPE bài 2 | 26 642 | 31 | 0,12 % |

Với CLIP, gần ba trong mười token kết thúc giữa một chữ có dấu, nên lỗi lộ ra ngay ở câu đầu. Với BPE bài 2 lỗi gần như không xảy ra trên văn bản quen thuộc, và vì thế lọt qua mọi lần thử bằng tay, rồi xuất hiện với một chữ hiếm như `ỷ` hay một emoji.

Cách sửa dùng `complete_prefix_length` của bài 1: giữ một vùng nhớ byte chờ; mỗi token thêm byte của nó vào, gửi đi phần dài nhất không kết thúc giữa một ký tự, giữ lại tối đa 3 byte. Khi kết thúc lượt sinh, xả phần còn lại (nếu còn byte dở thì đó là lỗi thật, thành U+FFFD). Với tokenizer có chuẩn hóa hay ký hiệu `▁` của SentencePiece, việc giải mã từng token còn có thể khác việc giải mã cả dãy ở khoảng trắng đầu, nên an toàn hơn là giải mã lại và chỉ gửi phần mới.

Giải mã lại cả phần đã sinh ở mỗi bước tốn chi phí bậc hai theo độ dài câu trả lời, nên server thật như vLLM chỉ giải mã lại một cửa sổ vài token gần nhất, tính từ một offset, rồi gửi phần chữ mới. Hàm `decode` của Hugging Face cũng không luôn là nghịch đảo đúng: tùy chọn `clean_up_tokenization_spaces`, bật trong cấu hình của một số tokenizer, xóa khoảng trắng trước dấu câu.

:::question stream-bytes

## Đếm token cho ngữ cảnh và chi phí

Cửa sổ ngữ cảnh giới hạn **tổng** số token của prompt đã áp template và số token sẽ sinh: cần $n_\text{prompt} + n_\text{max\_new} \le n_\text{ctx}$. Server phải đếm $n_\text{prompt}$ bằng chính tokenizer của mô hình, sau khi áp template, rồi cắt lịch sử hội thoại (bỏ các lượt cũ nhất, giữ system prompt và tin nhắn cuối) cho tới khi vừa.

Quy tắc ước lượng "1 token khoảng 4 ký tự" trong tài liệu của OpenAI là cho văn bản tiếng Anh. Trên phần bài giảng giữ lại (95 179 ký tự, ước lượng 23 794 token), CLIP cần 71 651 token, gấp 3,01 lần ước lượng; MiniLM 26 935 (1,13 lần); BPE bài 2 là 26 642 (1,12 lần). Một server dùng "số ký tự chia 4" để cắt lịch sử tiếng Việt sẽ gửi những prompt vượt cửa sổ: hoặc bị từ chối, hoặc bị cắt cụt ở chỗ không ai kiểm soát. Cùng con số đó dùng để báo giá sẽ báo thiếu chi phí.

:::question context-budget

## Token chưa được huấn luyện

Từ vựng còn chứa những token gần như không xuất hiện trong dữ liệu huấn luyện mô hình, vì tokenizer được huấn luyện trên một kho khác. Embedding của chúng gần như không được cập nhật, và khi chúng xuất hiện mô hình phản ứng bất thường: ` SolidGoldMagikarp`, một token trong từ vựng của GPT-2 và GPT-3, là ví dụ nổi tiếng (Rumbelow và Watkins, 2023). Land và Bartolo (2024) dò các token chưa được huấn luyện như vậy một cách tự động từ ma trận embedding và LM head, và tìm thấy chúng trong nhiều mô hình mở.

Tokenizer và dữ liệu huấn luyện mô hình nên đi cùng nhau. Với một mô hình đã huấn luyện, không được đổi id hay cách cắt của các token đã có. Thêm token mới thì được: thêm hàng vào embedding và LM head (`resize_token_embeddings` của Transformers mặc định khởi tạo các hàng mới quanh trung bình các hàng cũ), rồi huấn luyện tiếp.

Đó là cách các token đặc biệt của chat template được thêm trước khi SFT (mục 9.3, bài 1), và cách Cui, Yang và Yao (2023) thêm 20 000 token tiếng Trung vào từ vựng của LLaMA rồi huấn luyện tiếp trên dữ liệu tiếng Trung. Chừng nào chưa được huấn luyện, token mới chính là loại token mà Land và Bartolo dò ra.

## Bài tập

Bài tập là một bài **debug**: `serving.py` chứa phần tokenizer của một server chat nhỏ (BPE mức byte, ChatML), chạy được, nhưng có năm lỗi trong năm hàm, mỗi lỗi ứng với một phần của bài này: chuẩn hóa, chèn token đặc biệt, cắt lịch sử theo ngữ cảnh, stream ký tự nhiều byte, và token healing. Chạy `python serving.py`: mỗi lỗi có một dòng kiểm tra in ra.

Test kiểm tra chuẩn hóa giữ nguyên ký tự tương thích, bố cục chính xác của template và số id đặc biệt khi người dùng gửi chuỗi đặc biệt, cắt lịch sử tối thiểu theo số token thật, stream byte từng phần không bao giờ gửi U+FFFD với văn bản hợp lệ nhưng thay ngay byte lỗi bằng U+FFFD, và tập token ứng viên của token healing so với một cách tính vét cạn.

:::exercise debug-tokenizer-serving

## Tóm tắt

- Đếm token bằng chính tokenizer của mô hình, sau khi áp template. Ước lượng 4 ký tự mỗi token là cho tiếng Anh; trên bài giảng tiếng Việt, CLIP cần gấp 3,01 lần con số đó.
- Đừng để prompt kết thúc bằng khoảng trắng: token tiếp theo sẽ ở dạng mô hình hiếm khi thấy.
- Văn bản của người dùng, tài liệu truy xuất và kết quả công cụ luôn mã hóa như văn bản thường; chỉ template được chèn id đặc biệt.
- Template hay tokenizer khác lúc huấn luyện làm chất lượng giảm mà không báo lỗi.
- Khi stream, giữ lại các byte của ký tự chưa đủ. Mục 9.3, bài 1 dùng chat template cho SFT; mục 10.3, bài 1 cho lời gọi công cụ.
