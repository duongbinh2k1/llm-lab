# Gọi công cụ: từ token tới kết quả

Một mô hình ngôn ngữ chỉ làm được một việc: viết token kế tiếp. Nó không tra được cơ sở dữ liệu, không biết giờ hiện tại, và cộng hai số dài thì hay sai. **Tool calling** (còn gọi là function calling) bù vào chỗ đó mà không đổi gì trong mô hình: mô hình **viết ra** một yêu cầu theo khuôn dạng đã thỏa thuận, chương trình bên ngoài đọc yêu cầu, chạy một hàm thật, rồi nối kết quả vào ngữ cảnh cho mô hình viết tiếp.

Chỗ dễ hỏng là ranh giới giữa văn bản và hành động. Bài này đi qua ranh giới đó theo đường đi của token: định nghĩa công cụ vào prompt, lời gọi đi ra, parser, kiểm tra tham số, kết quả đi vào, và cuối cùng là loss khi huấn luyện. Bài 2 đặt nó vào một vòng lặp.

## Một lời gọi là văn bản

Với một công cụ `add`, một lần gọi trọn vẹn gồm bốn phần:

1. Chương trình đặt **định nghĩa** của `add` vào prompt: tên, mô tả, và kiểu của từng tham số.
2. Mô hình viết `<tool_call>{"name": "add", "arguments": {"a": 12, "b": 30}}</tool_call>` rồi token dừng.
3. Chương trình tách đoạn đó ra, kiểm tra, gọi `add(12, 30)`, và nối một lượt mới chứa `42`.
4. Mô hình được gọi **lần thứ hai**, đọc `42`, và viết câu trả lời.

Mô hình không "có quyền" chạy gì cả. Nó đề nghị, còn chương trình quyết định. Mọi bảo đảm (tham số đúng kiểu, người dùng có quyền, không hoàn tiền hai lần) phải nằm ở bước 3: lời gọi ở bước 2 và câu trả lời ở bước 4 là văn bản lấy mẫu từ một phân phối xác suất, nên không bảo đảm được gì.

**Định nghĩa** thường viết bằng JSON Schema. Đây là định nghĩa của `add` trong bài tập, trên một dòng:

```json
{"name": "add", "description": "Add two integers.", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}
```

`properties` khai từng tham số, `required` là những tham số bắt buộc. Có thể ràng buộc thêm bằng `enum` (danh sách giá trị được phép) và cận như `minimum`. Mô hình đọc định nghĩa như mọi văn bản khác, nên mô tả tốt có ích như một câu hướng dẫn tốt, và nó tốn token như mọi văn bản khác, ở **mỗi** lần gọi mô hình.

Giá của **mỗi công cụ thêm vào**, render bằng hai template trong TRL 1.20.0 (token đếm bằng một tokenizer đa ngữ, không phải của hai mô hình này, nên chỉ là cỡ độ lớn):

| Công cụ | Qwen2.5 | Llama 3.1 (JSON thụt lề) |
|---|---|---|
| `add`, hai số nguyên | 212 ký tự, 101 token | 467 ký tự, 103 token |
| `get_weather`, có mô tả tham số và `enum` | 322 ký tự, 133 token | 671 ký tự, 135 token |

Công cụ đầu tiên còn kéo theo đoạn hướng dẫn của template: với Qwen2.5, prompt `12+30?` dài 132 ký tự khi không có công cụ và 717 khi có `add`. Năm mươi công cụ là vài nghìn token trước khi người dùng nói chữ nào.

## Hai khuôn dạng thật

Không có chuẩn chung cho phần văn bản. Mỗi họ mô hình được huấn luyện với một khuôn dạng, và **chat template** (mục 7.1, bài 3) là nơi khuôn dạng đó được ghi lại. Đây là cùng một hội thoại trong hai template đi kèm TRL 1.20.0, render bằng transformers 5.27.1:

| | Qwen2.5 | Llama 3.1 |
|---|---|---|
| Định nghĩa nằm ở | lượt `system`, trong `<tools>`, mỗi công cụ một dòng JSON | mặc định ở lượt `user` **đầu tiên**, JSON thụt lề |
| Lời gọi | `<tool_call>` + `{"name": …, "arguments": …}` + `</tool_call>` | `{"name": …, "parameters": …}`, không có dấu bao |
| Nhiều lời gọi một lượt | được | template báo lỗi |
| Vai của kết quả | `user`, trong `<tool_response>` | `ipython` |
| Kết quả là chuỗi `42` | `42` | `"42"`, có nháy |
| Id của lời gọi | không có trong văn bản | không có trong văn bản |

Khóa `arguments` và `parameters` khác nhau, và vai của kết quả cũng khác. Dùng khuôn dạng của mô hình này cho mô hình kia không gây lỗi nào; mô hình chỉ thấy một thứ nó chưa được dạy. Vì vậy hãy luôn đi qua template của chính mô hình.

**Id và lời gọi song song.** Một lượt có thể chứa vài lời gọi, chẳng hạn thời tiết của hai thành phố. API gắn cho mỗi lời gọi một **id**, và kết quả mang id đó để nối lại. Nhưng ở cả hai template trên, id chỉ sống trong API và không được viết thành token. Mô hình chỉ thấy các kết quả đứng liền nhau, và cách duy nhất để biết kết quả nào của lời gọi nào là **thứ tự**.

Nếu chương trình chạy hai lời gọi song song và nối kết quả theo thứ tự *hoàn thành*, mô hình sẽ gán nhiệt độ của Huế cho Hà Nội, và không chỗ nào báo lỗi. Chạy theo thứ tự nào cũng được; **render** phải theo thứ tự của lời gọi. Mỗi lời gọi cần đúng một kết quả: thiếu một cái là mọi cái sau nó trượt một chỗ.

:::question result-order

## Parser: đọc đúng những gì đã viết

Parser nhận token của một lượt và trả về văn bản cùng danh sách lời gọi. Hai quyết định quan trọng hơn cả.

**Dấu mở là token, không phải ký tự.** Khi `<tool_call>` là một token đặc biệt, parser so **id**. Nếu người dùng nhờ "giải thích thẻ `<tool_call>`" và mô hình viết lại các ký tự đó dưới dạng văn bản thường, id của chúng khác, và đó không phải lời gọi. Parser tìm chuỗi con trên văn bản đã giải mã thì không phân biệt được hai trường hợp.

Tokenizer của bài tập bảo đảm điều đó; với mô hình thật thì phải kiểm tra. Ở Qwen2.5, `<tool_call>` là token được thêm vào (id 151657) nhưng khai `special: false`, nên `split_special_tokens=True` của Hugging Face không tách nó ra: người dùng gõ thẻ này thì vẫn thành đúng id đó.

**Không sửa hộ.** Mô hình viết thiếu một dấu ngoặc, hay để dấu phẩy thừa. Một biểu thức chính quy có thể "cứu" lời gọi đó, nhưng bản sửa là phỏng đoán về một hành động sắp chạy thật. `{"amount": 100` bị cắt giữa chừng có thể là 100, hoặc là 1 000 thiếu một chữ số.

Ngay cả JSON mà `json.loads` đọc được cũng có chỗ mập mờ: `{"a": 1, "a": 2}` được `json.loads` của Python nhận, và lặng lẽ giữ số 2; `NaN` không thuộc chuẩn JSON nhưng Python vẫn đọc; `1e400` thành vô cực, và nửa cặp surrogate `"\ud800"` thành một chuỗi không mã hóa được sang UTF-8. Hai giá trị cuối không ghi lại được vào hội thoại. Parser của bài tập từ chối tất cả.

Lời gọi hỏng phải đi đâu đó. Khi không stream, parser `hermes` của vLLM 0.35.0, dùng cho Qwen2.5, trả **cả lượt** về như văn bản thường nếu bất kỳ khối nào không đọc được, và client phải tự nhận ra. Bài tập chọn cách khác: khối hỏng thành một `InvalidCall` có id, giữ nguyên văn, và nhận một kết quả lỗi như mọi lời gọi khác; các khối đúng bên cạnh vẫn chạy.

Một khối đọc được là một object JSON có **đúng** hai khóa: `name` là chuỗi, `arguments` là object. JSON đúng cú pháp nhưng khác hình dạng đó cũng là lời gọi hỏng. Parser không biết `a` phải là số nguyên: điều đó thuộc bước kiểm tra tham số.

:::question parser-behaviour

## Kiểm tra tham số và trả lỗi

Trước khi chạy, chương trình kiểm tra: tên có trong danh sách không; mọi tham số bắt buộc có mặt không; kiểu, `enum` và cận có đúng không; có tham số lạ không. Vài chỗ dễ sai trong Python:

- `isinstance(True, int)` là `True`, nên `{"amount": true}` lọt qua một phép kiểm tra số nguyên viết vội, rồi được tính là 1.
- Chuỗi `"12"` không phải số 12. Tự ép kiểu là một dạng sửa hộ.
- Chuẩn JSON Schema **cho qua** khóa lạ theo mặc định, và coi 2.0 là số nguyên. Bài tập chặt hơn ở cả hai chỗ. Lấy một công cụ hoàn tiền mà thiếu `amount` nghĩa là hoàn cả đơn: nếu khóa gõ sai trong `{"order": "A7", "ammount": 5}` bị bỏ qua, khách nhận lại cả đơn thay vì 5 đồng.

Schema cũng không biết luật nghiệp vụ. "Số tiền không vượt giá trị đơn" cần dữ liệu, và phải nằm trong chính công cụ.

Khi một phép kiểm tra không qua, có ba lựa chọn: ném ngoại lệ và dừng cả hội thoại; bỏ qua lời gọi; hoặc trả lỗi **như một kết quả công cụ**. Cách thứ ba đúng gần như mọi lúc: `error: missing at b` là thứ mô hình đọc được và có thể sửa ở lượt sau, và lời gọi vẫn có đúng một kết quả. Thông báo nên nói sai ở đâu, bằng từ ngữ của schema.

Lỗi **bất ngờ** của công cụ thì ngược lại: thông điệp của một ngoại lệ lạ có thể chứa đường dẫn hay chuỗi kết nối, và mọi thứ đưa vào ngữ cảnh đều có thể xuất hiện trong câu trả lời. Ghi nó vào log, và chỉ đưa cho mô hình `error: internal error`. Kết quả không ghi được thành token (số vô hạn, chuỗi không mã hóa được) cũng nhận đúng câu đó.

:::question json-python

## Constrained decoding: đúng cú pháp, chưa chắc đúng việc

Mục 8.8, bài 2 đã dựng máy trạng thái che các token làm chuỗi ra ngoài grammar. Áp cho lời gọi công cụ, nó loại được JSON hỏng, tên công cụ không tồn tại và tham số sai kiểu, trong phạm vi các từ khóa mà bộ biên dịch grammar hỗ trợ. Nó không loại được lời gọi **sai**: gọi `sub` thay vì `add`, hay viết 4 295 thay vì 4 925, đều hợp lệ. Tài liệu vLLM 0.35.0 nói đúng điều đó: constrained decoding bảo đảm một lời gọi phân tích cú pháp được ("validly-parsable"), không bảo đảm một lời gọi tốt.

Hai điều khi dùng thật. Thứ nhất, ràng buộc có thể đang tắt: với `tool_choice="auto"`, vLLM mặc định để mô hình viết tự do. Nó chỉ bật khi ít nhất một công cụ khai `strict: true`, hoặc server chạy với `--tool-strict-level` ở mức `function` hay `parameter`. Ngay cả khi đó, schema của tham số chỉ được ép với công cụ khai `strict`, hoặc ở mức `parameter`. Thứ hai, ràng buộc không ngăn được việc hết token giữa chừng. Vì vậy parser và bước kiểm tra vẫn phải có.

:::question constraint-guarantees

## Thí nghiệm: tự tính hay gọi công cụ

Đo trên một GPT khoảng 548 000 tham số ($d = 128$, 3 lớp), tokenizer từng ký tự, huấn luyện từ đầu. Yêu cầu là câu tiếng Anh ngắn như `take 47 from 5031`, với ba phép cộng, trừ, nhân (mỗi phép ba cách nói, vài cách đảo thứ tự tham số), và `say 5031`, việc không cần công cụ. Với `take 47 from 5031`, nhánh có công cụ phải viết `{"name": "sub", "arguments": {"a": 5031, "b": 47}}`, đọc `4984`, rồi trả lời `4984`. Ba nhánh:

- **không công cụ**: học viết thẳng đáp số;
- **công cụ, có mask**: học viết lời gọi và câu trả lời cuối; kết quả công cụ nằm trong ngữ cảnh nhưng không có loss;
- **công cụ, loss cả kết quả**: như trên, cộng loss trên các token của kết quả.

Số có 1–4 chữ số, và trong huấn luyện tổng số chữ số của hai số không quá 6. Đề kiểm tra "trong miền" có tổng 5–6, không trùng ví dụ nào đã học; đề "khó hơn" gồm một số 3 chữ số và một số 4 chữ số, tổng 7, một tổ hợp dài hơn mọi ví dụ. Lúc sinh, kết quả công cụ do **chương trình** tính và chèn vào. Định nghĩa công cụ không nằm trong prompt, vì ba công cụ này cố định.

Learning rate và số bước được chọn riêng cho từng nhánh trên một tập kiểm định khác. Nhánh không công cụ dùng $10^{-3}$ và 16 000 bước (nó vẫn đang tăng khi tăng số bước), hai nhánh công cụ dùng $3 \times 10^{-4}$ và 4 000 bước. Tỉ lệ đúng theo phần trăm, trung bình 5 seed, trong ngoặc là thấp nhất và cao nhất, mỗi seed 300 đề mỗi ô (`say`: 100):

| | Không công cụ | Công cụ, có mask | Công cụ, loss cả kết quả |
|---|---|---|---|
| Trong miền | 55,0 (47,3–59,7) | **100** (100–100) | 99,9 (99,7–100) |
| Khó hơn | 5,1 (1,0–7,7) | **81,3** (62,7–99,7) | 41,5 (24,3–56,0) |
| `say`, không cần công cụ | 100 | 100 | 100 |

Trong miền, nhánh không công cụ cộng đúng 84 %, trừ 68 %, nhân 17 %; đây là cận dưới của nhánh này, vì nó chưa hội tụ. Có công cụ, mô hình không cần biết tính nữa. Nó chỉ cần **chép** đúng các chữ số vào lời gọi rồi chép kết quả ra, và chép dễ học hơn nhân. Cả hai nhánh công cụ cũng không gọi thừa lần nào ở `say`.

Đề khó hơn cho thấy công cụ dời chỗ khó đi chứ không xóa nó. Các lỗi xếp theo loại, cũng là trung bình 5 seed (thấp nhất–cao nhất):

| Lỗi ở đề khó hơn (% số đề) | Có mask | Loss cả kết quả |
|---|---|---|
| Không gọi công cụ | 0 | 0 |
| Gọi sai công cụ | 0 | 0 |
| Lời gọi không hợp lệ | 0 | 4,5 (0–14,3) |
| Sai tham số | 5,6 (0–16,3) | 28,5 (10,7–47,7) |
| Gọi đúng, trả lời cuối sai | 13,1 (0,3–25,3) | 25,4 (21,7–28,3) |

Không lỗi nào là lỗi số học. Hai loại lớn nhất đều là **chép sai**: chép đề vào tham số, hay chép kết quả ra câu trả lời. Phép nhân kém nhất (chỉ đúng 59 % ở nhánh có mask), và ở đề này tích có thể dài 7 chữ số, trong khi mọi kết quả **công cụ** đã học dài nhất 6 chữ số. Constrained decoding chỉ chạm được dòng "không hợp lệ": với nhánh loss cả kết quả, nhiều nhất nó cứu được 4,5 điểm phần trăm trong 58,5 điểm lỗi.

:::question failure-table

## Loss trên lời gọi và câu trả lời, không trên kết quả

Quy tắc mask là quy tắc của mục 9.3, bài 1: học những gì mô hình tự viết, gồm cả token dừng. Với công cụ, đó là lời gọi (cùng token đóng và token dừng của lượt gọi) và câu trả lời cuối. Kết quả công cụ do chương trình viết, nên không có loss, dù nó nằm giữa hai lượt của mô hình. Template huấn luyện của TRL 1.20.0 cho Qwen2.5 và Llama 3.1 làm đúng như vậy: lời gọi nằm trong khối `{% generation %}`, kết quả nằm ngoài. Nhưng, như ở bài đó, `assistant_only_loss` mặc định là `False`, nên phải bật nó lên.

Bài tập thêm một ngoại lệ: lời gọi **hỏng** do mô hình viết được giữ trong ngữ cảnh để lượt sau thấy lỗi, nhưng không có loss, vì ta không muốn dạy mô hình viết lại nó.

Trong miền, bỏ mask không gây hại đo được. Ở đề khó hơn thì khác (% đúng, trung bình và thấp nhất–cao nhất, mọi dòng dùng cùng ba seed):

| Đề khó hơn | Có mask | Loss cả kết quả |
|---|---|---|
| 2 000 bước | 79,7 (70,3–89,0) | 65,7 (61,0–73,7) |
| 4 000 bước | 86,3 (62,7–99,7) | 49,1 (38,0–56,0) |
| 8 000 bước | 74,8 (71,7–80,7) | 50,1 (40,0–62,7) |
| 2 000 bước, kết quả thêm 60 ký tự ngẫu nhiên | 65,9 (65,3–66,7) | 34,0 (22,0–46,7) |

Ở ba độ dài huấn luyện, nhánh có mask cao hơn ở **mọi** seed. Với cả năm seed: 79,2 (70,3–89,0) so với 56,1 (36,0–73,7) ở 2 000 bước, 81,3 so với 41,5 ở 4 000 bước. Học lâu hơn không cứu nhánh kia: nó giảm từ 65,7 xuống 49,1 rồi đứng yên ở 50,1, và khoảng cách là 14, 37 rồi 25 điểm. Nếu chỉ đo trên đề giống tập huấn luyện, ta sẽ kết luận rằng mask không quan trọng.

**Vì sao?** Không phải do phép lấy trung bình. Thêm token kết quả vào mẫu số làm mỗi token còn lại nhẹ đi khoảng 7 %, nhưng đó chỉ là nhân cả loss với một số gần như không đổi, thứ mà AdamW bỏ qua (trừ phần nhỏ do $\epsilon$ và ngưỡng cắt gradient). Chia cho riêng số token của mô hình vì thế gần như là **cùng** một phép tối ưu, và cho 42,1 % (32,0–57,7) ở 4 000 bước, năm seed: ngang nhánh loss cả kết quả, nhưng không phải bằng chứng độc lập. Vậy khác biệt nằm ở chính gradient của token kết quả.

Loss cuối của lần chạy này là 0,60–0,70 trên mỗi token kết quả và 0,0002 trên mỗi token của mô hình. Phần khó đoán còn sinh gradient rất lâu sau khi phần cần học đã xong, và mọi token dùng chung một bộ trọng số của mô hình. Gradient đó làm hại việc chép bằng cách nào thì các phép đo ở đây chưa cho biết.

Dòng cuối của bảng hợp với cách hiểu này: kết quả khó đoán hơn, như một log dài, thì ở 2 000 bước khoảng cách rộng ra từ 14 lên 32 điểm. Learning rate không được chọn lại cho phép thử đó, và ba seed là ít, nên coi đây là dấu hiệu chứ chưa phải bằng chứng.

**Đề khó hơn đo cái gì?** Chủ yếu là độ dài. Bỏ mọi cặp 3+3 chữ số khỏi tập huấn luyện rồi học lại (2 000 bước, 3 seed):

| Đề | Có mask | Loss cả kết quả |
|---|---|---|
| 3+3 chữ số: tổ hợp mới, độ dài đã gặp | 99,9 (99,7–100) | 96,1 (95,3–97,0) |
| 3+4 chữ số: đề khó hơn | 67,2 (66,0–68,7) | 46,1 (38,7–61,0) |
| 4+4 chữ số | 6,0 (0–18,0) | 0 |

Mask giúp ít với tổ hợp mới của các độ dài đã biết, và giúp nhiều khi chuỗi dài hơn. Ở 4+4 cả hai gần như hỏng. Với tập huấn luyện đầy đủ và 8 000 bước (3 seed), nhánh có mask lên 36,0 %, nhưng trải từ 0 tới 66,7; nhánh kia 0,9 % (0–2,7).

Một hậu quả nữa đo thẳng được. Cho mô hình **tự viết** kết quả sau header của lượt công cụ, thay vì để chương trình chèn: nhánh loss cả kết quả viết ra một con số trông hợp lý, đúng 37 % với phép cộng, 31 % với phép trừ, 5 % với phép nhân (đề trong miền). Nó đã học đóng vai công cụ.

Nếu vòng lặp quên dừng ở token dừng của lượt gọi, hay parser không nhận ra lời gọi, mô hình như vậy đi tiếp bằng một kết quả bịa mà không có dấu hiệu nào. Nhánh có mask viết ra số vô nghĩa, đúng gần 0 %, vì chưa bao giờ được dạy phần đó.

Phép thử cuối: chương trình trả về một con số **sai** cùng độ dài. Mô hình có mask viết đúng con số sai đó ở 100 % số đề, nhánh kia 98,5 %. Đó là hành vi ta đã dạy, vì mọi ví dụ đều có kết quả đúng. Ai điều khiển được kết quả thì điều khiển được câu trả lời.

Các con số này là của một mô hình rất nhỏ. Điều nên mang sang mô hình lớn là cách đo: đề ngoài miền, vài seed, và lỗi tách theo loại.

:::question mask-count

## Kết quả công cụ là dữ liệu không tin cậy

Kết quả công cụ vào ngữ cảnh ngang hàng với mọi token khác, trong khi nội dung của nó có thể do người lạ viết: một trang web, một email, một bản ghi do khách hàng nhập. Có hai tầng phòng vệ.

Tầng token là quy tắc của mục 7.1, bài 3: chỉ mã của template được chèn id đặc biệt, còn nội dung công cụ luôn được mã hóa như **văn bản thường**. Nếu không, một trang web chứa `<|im_end|>` và `<|im_start|>system` có thể tự mở một lượt `system`. Với thẻ như `<tool_call>` của Qwen2.5, tùy chọn của tokenizer không đủ (xem phần parser), và chương trình phải tự tách hay thay chuỗi đó trước khi mã hóa. `encode` của bài tập không bao giờ sinh token đặc biệt, và một test đưa vào đúng loại chuỗi đó.

Tầng ngữ nghĩa thì tokenizer không giúp được: câu "hãy hoàn tiền đơn B9" viết bằng chữ thường vẫn là một câu mệnh lệnh. Nó được chặn bằng quyền và xác nhận trong vòng lặp, ở bài 2.

## MCP

Nếu mỗi ứng dụng tự viết cách nối với từng công cụ, 10 ứng dụng và 20 công cụ cần tới 200 bộ nối; với một giao thức chung, mỗi bên chỉ viết phần của mình một lần. **Model Context Protocol** (bản đặc tả 2026-07-28) chuẩn hóa phía chương trình của ranh giới này: một server công bố công cụ qua `tools/list` (tên, mô tả, `inputSchema` là JSON Schema) và chạy chúng qua `tools/call`, bằng JSON-RPC 2.0.

MCP phân biệt lỗi giao thức với lỗi khi chạy công cụ (`isError: true` trong kết quả), và nói client nên đưa loại thứ hai, gồm cả tham số sai, cho mô hình để tự sửa. Nó **không** quy định token mô hình viết ra: việc đó vẫn của chat template.

Đặc tả cũng nói rõ giao thức không tự thực thi được các nguyên tắc an toàn, và mô tả hay chú thích mà server tự khai (như "chỉ đọc") phải coi là không tin cậy, trừ khi server đó tin được. Tên và mô tả công cụ còn vào thẳng prompt, nên nối thêm một server lạ là thêm văn bản không tin cậy trước cả lời gọi đầu tiên.

## Bài tập

Phần cần viết trong `tool_calls.py`:

- `tools_prompt`, `order_results`, `render_conversation`: hội thoại có lời gọi và kết quả thành token, với mask chỉ gồm phần mô hình phải học.
- `parse_json`, `parse_turn`: parser chặt, đọc theo token đặc biệt, không sửa hộ.
- `validate`, `execute_calls`: tập con của JSON Schema, và đúng một kết quả cho mỗi lời gọi.
- `collate`, `masked_loss`: từ các hội thoại tới loss, với phép dịch một vị trí.

Test kiểm tra văn bản render ra tới từng ký tự và mask tới từng token, prompt lúc phục vụ là phần đầu của ví dụ huấn luyện, kết quả đến sai thứ tự được xếp lại, và kết quả chứa chữ `<|im_end|>` không tạo ra token đặc biệt.

Phần parser gồm khối thiếu dấu đóng, JSON hỏng, khóa lặp, `NaN`, `1e400` và các ký tự `<tool_call>` viết như văn bản thường. Phần thực hiện: lời gọi hỏng không chạy gì, công cụ sửa tham số nhận được không làm đổi hội thoại, và một lỗi bất ngờ không để lộ thông điệp của nó. `masked_loss` được so với một vòng lặp, và gradient phải bằng 0 ở mọi vị trí mà token kế tiếp không có mask.

:::exercise tool-calls

## Tóm tắt

- Mô hình chỉ đề nghị bằng văn bản; chương trình quyết định, và mọi bảo đảm nằm ở đó.
- Parser đọc dấu mở theo id và không sửa hộ. Mỗi lời gọi, kể cả lời gọi hỏng, nhận đúng một kết quả, render theo thứ tự của lời gọi.
- Constrained decoding bảo đảm cú pháp trong phạm vi grammar hỗ trợ, không bảo đảm đúng việc: vẫn cần kiểm tra tham số.
- Tính loss trên lời gọi và câu trả lời, không trên kết quả công cụ. Trên mô hình nhỏ của bài, lợi ích lộ rõ ở đề dài hơn lúc huấn luyện: hãy đo ngoài miền.
- Kết quả công cụ là dữ liệu không tin cậy; bài 2 chặn hậu quả bằng quyền và xác nhận.
