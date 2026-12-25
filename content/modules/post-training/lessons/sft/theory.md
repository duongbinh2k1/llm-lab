# SFT: từ mô hình gốc tới mô hình biết làm theo yêu cầu

Một mô hình vừa tiền huấn luyện xong biết viết tiếp văn bản, không biết trả lời. Đưa cho nó một yêu cầu, nó có thể viết thêm một yêu cầu nữa, vì trong dữ liệu của nó các câu hỏi hay đứng cạnh nhau. **Post-training** là phần huấn luyện biến mô hình đó thành một trợ lý: nó gồm **supervised fine-tuning (SFT)** của bài này, học từ sở thích của con người (bài 2), và DPO, GRPO (bài 3).

Về mặt toán học SFT không có gì mới: vẫn là cross-entropy trên token kế tiếp (mục 8.7, bài 1). Phần khó nằm ở dữ liệu: token nào được tính loss, ví dụ được nối và cắt ra sao, và khuôn dạng lúc phục vụ có đúng là khuôn dạng lúc huấn luyện hay không. Sai ở đây không gây lỗi nào; loss vẫn giảm, và mô hình trả lời đúng rồi không chịu dừng. Bài này dựng một tập SFT có mask **chứng minh được là đúng**, rồi đo hậu quả của từng cách làm sai.

## Một mô hình gốc và bốn yêu cầu

Mọi phép đo dùng một GPT 559 488 tham số ($d = 128$, $L = 3$, 4 head, 2 head key/value) với tokenizer từng ký tự. Nó được tiền huấn luyện 3 000 bước trên các **tài liệu** về bốn phép biến đổi chuỗi, ví dụ `reverse(abc) = cba`, `the sort of cab is abc.` hay `ab -> double -> aabb`. Mô hình gốc viết tiếp đúng 99,5–100 % các dòng `op(s) = `, nên nó **biết** cả bốn phép.

Nhưng nó chưa từng thấy một hội thoại. SFT dạy đúng phần còn thiếu: khi người dùng viết `reverse abc`, trả lời `cba` rồi dừng.

Mặc định của mọi bảng: 300 bước AdamW, batch 16, warmup 10 bước rồi cosine, learning rate đỉnh $3 \times 10^{-4}$, 1 024 hội thoại một lượt. Đánh giá trên 200 yêu cầu không có trong tập huấn luyện, sinh tham lam tối đa 20 token. Số trong bảng là trung bình ba seed (ba mô hình gốc khác nhau), trong ngoặc là thấp nhất và cao nhất.

Ba con số được đo mỗi lần:

- **exact**: phản hồi đúng từng ký tự **và** mô hình đã tự dừng;
- **prefix**: phản hồi bắt đầu bằng đáp án đúng, dừng hay không cũng được;
- **stop**: tỉ lệ phản hồi kết thúc bằng token dừng trước khi hết 20 token.

Tách ba con số ra vì "không biết làm" và "biết làm mà không biết dừng" là hai lỗi có hai nguyên nhân khác nhau.

## Từ hội thoại tới token và mask

Mục 7.1, bài 3 đã giới thiệu chat template và ChatML. Bài này dùng đúng định dạng đó: mỗi lượt là `<|im_start|>`, tên vai và một dấu xuống dòng, nội dung, `<|im_end|>`, một dấu xuống dòng. Khi phục vụ, bên gọi thêm **generation prompt** `<|im_start|>assistant\n` rồi để mô hình viết tiếp.

Từ đó suy ra ngay token nào phải học. Mô hình chỉ tự sinh những gì đứng **sau** generation prompt và **tới hết** token dừng. Mọi token khác do bên gọi viết. Vậy mask của lượt assistant là nội dung **cộng** `<|im_end|>`, không gồm header (`<|im_start|>`, tên vai và dấu xuống dòng sau nó), cũng không gồm dấu xuống dòng sau `<|im_end|>` (việc sinh đã dừng trước nó).

Với hội thoại `copy ab` → `ab`, tokenizer từng ký tự cho 30 token:

| Đoạn | Số token | Ai viết | Mask |
|---|---|---|---|
| `<\|im_start\|>`, `user\n`, `copy ab`, `<\|im_end\|>`, `\n` | $1 + 5 + 7 + 1 + 1 = 15$ | bên gọi | 0 |
| `<\|im_start\|>`, `assistant\n` | $1 + 10 = 11$ | bên gọi | 0 |
| `ab`, `<\|im_end\|>` | $2 + 1 = 3$ | **mô hình** | 1 |
| `\n` | 1 | bên gọi | 0 |

Nhãn dịch một vị trí (mục 8.7, bài 1): logit tại $t$ dự đoán token $t + 1$, nên $\text{labels}[t] = \text{ids}[t+1]$ nếu token $t + 1$ có mask 1, còn lại là −100. Nhãn đầu tiên khác −100 nằm ở dấu `\n` của header `assistant`, vị trí 25: chính tại đó mô hình phải đoán chữ `a`. Trong tập huấn luyện của bài, mỗi hội thoại dài 32–49 token và chỉ 19 % số token có nhãn.

Hội thoại nhiều lượt không cần quy tắc mới: mọi lượt assistant đều có mask 1, mỗi lượt học với toàn bộ lịch sử phía trước làm ngữ cảnh. Một hội thoại $k$ lượt vì vậy cho $k$ câu trả lời để học trong một forward. Nếu các lượt đầu được sinh bởi một mô hình kém hơn, chỉ giữ mask của lượt cuối là một lựa chọn hợp lý, nhưng phải là lựa chọn có chủ ý.

:::question mask-count

**Thư viện làm gì.** TRL 1.20.0 lấy mask từ chính template: phần nằm giữa `{% generation %}` và `{% endgeneration %}` là phần của assistant, và `apply_chat_template(..., return_assistant_tokens_mask=True)` của transformers 5.27.1 trả về nó. Template huấn luyện của TRL cho Qwen2.5 đặt header ngoài khối đó, và tính cả `<|im_end|>` lẫn dấu xuống dòng sau nó. Chạy thử trên một hội thoại hai lượt, id trùng khớp với cách dựng của bài, còn mask của TRL có 8 token thay vì 6: thêm đúng một `\n` mỗi lượt. Token thừa đó vô hại, vì lúc phục vụ việc sinh đã dừng.

Điều cần nhớ hơn là giá trị mặc định: `assistant_only_loss` của `SFTTrainer` là `False`, tức dữ liệu dạng hội thoại được tính loss trên **mọi** token trừ khi người dùng bật nó. Dữ liệu dạng cặp prompt–completion thì mặc định chỉ tính loss trên completion.

## Mask sai một token

Bốn cách dựng mask, mọi thứ khác giữ nguyên, 1 024 hội thoại:

| Mask | exact | prefix | stop |
|---|---|---|---|
| Đúng: nội dung và `<\|im_end\|>` | **0,848** (0,820–0,900) | 0,858 (0,820–0,905) | 1,000 |
| Quên `<\|im_end\|>` | 0,000 | 0,880 (0,845–0,920) | **0,000** |
| Trượt một token sang trái | 0,000 | 0,870 (0,825–0,905) | **0,000** |
| Trượt một token sang phải | 0,053 (0,000–0,140) | 0,053 (0,000–0,140) | 0,963 (0,905–1,000) |

**Quên token dừng** là lỗi hay gặp nhất và khó thấy nhất. Mô hình trả lời đúng ngang mô hình tốt (prefix 0,88), nhưng không một phản hồi nào trong 600 dừng lại: nó chưa bao giờ được dạy rằng sau câu trả lời là `<|im_end|>`, nên viết tiếp tới hết ngân sách token. Loss huấn luyện không cho thấy gì, vì vị trí bị bỏ không nằm trong loss. Trong hệ thống phục vụ, triệu chứng là độ trễ và chi phí tăng vọt, vì mọi yêu cầu chạy tới `max_tokens`.

Cùng lỗi đó đến từ nhiều đường: mask chỉ lấy phần nội dung, template huấn luyện không thêm token dừng, câu trả lời bị cắt ở `max_length`, hay mô hình học dừng bằng một token còn server lại chờ token khác. `SFTTrainer` của TRL kiểm tra trường hợp đầu và in cảnh báo khi token kết thúc lượt không nằm trong mask.

**Trượt sang trái** nhìn như một lỗi khác nhưng cũng là lỗi trên: mask phủ thêm dấu `\n` của header và bỏ mất token cuối, chính là `<|im_end|>`. **Trượt sang phải** thì mất token **đầu** của câu trả lời. Mô hình học viết tiếp một câu trả lời đã có chữ đầu, nhưng khi phục vụ chữ đầu là việc của nó, và nó dùng thói quen của mô hình gốc: nhiều phản hồi mở đầu một tài liệu mới (`<|endoftext|>the …`) thay vì một câu trả lời. Sai một chữ đầu là hỏng cả phản hồi.

Từ đó có một phép kiểm tra rẻ, nên chạy trước mỗi lần huấn luyện: giải mã đúng những token có nhãn khác −100 của vài ví dụ. Kết quả phải là câu trả lời cùng token dừng, không hơn không kém. Bài tập kiểm tra một điều mạnh hơn: phần đầu của hội thoại đã render tới hết header phải **bằng từng token** với prompt lúc phục vụ, nên mask bắt đầu đúng ở nơi mô hình bắt đầu sinh.

## Có nên tính loss trên cả prompt

Tính loss trên mọi token (cả câu hỏi lẫn header) vẫn cho một mô hình dùng được. Đo với learning rate riêng cho từng cách, chọn giá trị tốt nhất trong $10^{-4}$, $3 \times 10^{-4}$, $10^{-3}$ trên chính 200 yêu cầu đánh giá, nên cả hai dòng hơi lạc quan như nhau:

| Loss trên | 64 hội thoại | 1 024 hội thoại |
|---|---|---|
| Chỉ câu trả lời và `<\|im_end\|>` | **0,317** (0,230–0,370) | 0,882 (0,845–0,905) |
| Mọi token | 0,153 (0,120–0,175) | 0,892 (0,855–0,920) |

Cả hai cách tốt nhất ở $3 \times 10^{-4}$ với 64 hội thoại và ở $10^{-3}$, giá trị lớn nhất đã thử, với 1 024. Ít dữ liệu thì tính loss trên cả prompt làm mất một nửa kết quả; đủ dữ liệu thì không còn khác biệt. (Nếu giữ cả hai ở $3 \times 10^{-4}$ thì ở 1 024 hội thoại sẽ thấy 0,848 so với 0,802, một khoảng cách do learning rate chứ không do mask.)

Một giả thuyết: khi tính trên mọi token, 81 % số nhãn thuộc phần do người dùng và template viết, trong đó có các chữ ngẫu nhiên của câu hỏi mà không mô hình nào đoán được, nên phần gradient dành cho câu trả lời nhỏ đi. Bài không tách riêng nguyên nhân này. Mask chỉ trên câu trả lời là mặc định an toàn, vì ở đây nó hơn hẳn khi ít dữ liệu và ngang bằng khi nhiều. Cách kia vẫn có chỗ dùng: khi câu hỏi mang kiến thức của miền mới, học cả câu hỏi là một phần của continued pre-training (mục 9.2, bài 1).

## Trung bình theo token hay theo ví dụ

Một batch có hai câu trả lời, một câu 3 token với loss 0,5 mỗi token, một câu 9 token với loss 0,1. Trung bình **theo token**: $(3 \cdot 0{,}5 + 9 \cdot 0{,}1) / 12 = 0{,}2$. Trung bình **theo ví dụ**: $(0{,}5 + 0{,}1) / 2 = 0{,}3$. Cách đầu cho câu dài gấp ba trọng lượng; cách sau cho mỗi câu trả lời một phiếu.

Phép `double` có câu trả lời dài gần gấp đôi các phép khác (11,1 so với 6,0–6,2 nhãn). Đo exact trên 100 yêu cầu mỗi phép:

| Trọng số | copy | reverse | sort | double |
|---|---|---|---|---|
| Theo token | 0,910 | 0,730 | 0,857 | **0,843** |
| Theo ví dụ | 0,923 | 0,757 | 0,880 | 0,813 |

Mỗi ô dao động giữa các seed tới 0,16, nhưng so từng seed thì khác biệt nhỏ mà đúng chiều dự đoán: `double` kém đi ở cả ba seed (0,02–0,04), ba phép ngắn khá lên trung bình 0,01–0,03. Với dữ liệu thật, nơi độ dài chênh nhau hàng trăm lần, đây là một lựa chọn đáng cân nhắc: theo token thì vài câu trả lời rất dài quyết định gradient, theo ví dụ thì một câu "Có." nặng bằng cả một bài luận.

Hầu hết thư viện dùng trung bình theo token. Khi đó tích lũy gradient phải chia cho tổng số nhãn của **cả** batch, không phải của từng micro-batch (mục 5.3, bài 2); với SFT lỗi này nặng hơn vì số nhãn mỗi ví dụ chênh nhau nhiều. transformers 5.27.1 truyền `num_items_in_batch` vào hàm loss vì đúng lý do này.

:::question token-vs-example

## Đệm, packing và cắt

Hội thoại dài ngắn khác nhau, mà batch là một hình chữ nhật. **Đệm** (padding) lấp phần thiếu bằng `<|pad|>` với nhãn −100; **packing** xếp nhiều hội thoại vào một hàng. Với batch 16 của bài, đệm để lại 82 % số ô là token thật; xếp vào các hàng tối đa 160 token thì được 89 %. Dữ liệu ở đây có độ dài khá đều (32–49 token); độ dài càng phân tán thì packing càng đáng.

Packing cần một thứ mà đệm không cần: hội thoại sau không được nhìn hội thoại trước. Mục 8.1, bài 2 đã giải thích mask theo tài liệu và việc đặt lại vị trí. Đo với cùng một chuỗi batch (rút khác các bảng trên, nên dòng đệm là 0,840 chứ không phải 0,848):

| Cách xếp | exact |
|---|---|
| Đệm | 0,840 (0,795–0,905) |
| Packing, mask theo hội thoại | 0,840 (0,795–0,905) |
| Packing, không có mask | 0,797 (0,775–0,835) |

Có mask, packing cho kết quả trùng khít với đệm ở từng seed, vì hai cách tính cùng một loss. Không có mask thì mất trung bình 0,04: mô hình học trong một ngữ cảnh có các hội thoại không liên quan đứng trước, điều không xảy ra lúc đánh giá. Đây là phép thử nên có cho mọi collator: loss của batch đã pack phải bằng loss của batch đệm trên cùng các ví dụ.

Để xếp, bài tập dùng **first fit**: mỗi ví dụ vào hàng đầu tiên còn chỗ. TRL dùng best-fit decreasing (`packing_strategy="bfd"`), sắp theo độ dài trước, chặt hơn nhưng phải biết trước mọi độ dài.

**Cắt** ở `max_length` có hai hệ quả. Câu trả lời bị cắt không còn `<|im_end|>`, nên ví dụ đó không dạy dừng; nếu phần lớn câu trả lời dài bị cắt, mô hình không học được cách kết thúc một câu trả lời dài. Và một prompt dài hơn `max_length` để lại ví dụ **không có nhãn nào**: phải bỏ, nếu không nó chỉ tốn chỗ, và một batch toàn ví dụ như vậy chia cho 0. `SFTTrainer` cắt giữ phần đầu, mặc định ở 1 024 token.

:::question pack-check

## Chất lượng, số lượng và những gì SFT không dạy

Cùng 300 bước, đổi số hội thoại khác nhau trong tập huấn luyện:

| Số hội thoại | 16 | 64 | 256 | 1 024 | 4 096 |
|---|---|---|---|---|---|
| exact | 0,063 | 0,317 | 0,675 | 0,848 | 0,855 |
| thấp nhất–cao nhất | 0,025–0,120 | 0,230–0,370 | 0,630–0,745 | 0,820–0,900 | 0,840–0,880 |

Từ 1 024 lên 4 096 gần như không thêm gì. Phần lớn việc đã được làm từ trước, và bằng chứng là khi bắt đầu từ trọng số **ngẫu nhiên** với 4 096 hội thoại, cùng 300 bước chỉ cho 0,012 (learning rate $10^{-3}$, tốt nhất trong bốn giá trị thử ở 1 024 hội thoại). Từ đầu vẫn tới được cùng kết quả, chỉ lâu hơn: 0,182 (0,135–0,220) sau 600 bước, 0,780 (0,745–0,825) sau 1 000 và 0,950 (0,930–0,965) sau 1 500. Vậy ở thế giới nhỏ này mô hình gốc tiết kiệm khoảng bốn lần số bước SFT, chưa kể 3 000 bước đã bỏ ra để tiền huấn luyện.

**Câu trả lời sai đắt hơn câu trả lời thiếu.** Với 1 024 hội thoại, thay một phần đáp án bằng kết quả của một phép khác:

| Tỉ lệ đáp án sai | 0 % | 10 % | 30 % | 50 % |
|---|---|---|---|---|
| exact | 0,848 | 0,692 (0,645–0,740) | 0,517 (0,460–0,555) | 0,328 (0,285–0,360) |

So hai bảng: 256 hội thoại sạch (0,675) ngang 1 024 hội thoại có 10 % sai (0,692), và hơn hẳn 1 024 hội thoại có 30 % sai, dù tập sau vẫn chứa khoảng 700 đáp án đúng. Làm sạch dữ liệu (mục 3.2, bài 2) ở đây đáng giá hơn việc gom thêm.

Bằng chứng ở quy mô thật cùng chiều. LIMA (Zhou và cộng sự, 2023) fine-tune LLaMA 65B trên đúng 1 000 ví dụ được chọn kỹ, và người chấm thấy phản hồi của nó ngang hoặc hơn GPT-4 trong 43 % trường hợp. Trong thí nghiệm riêng với LLaMA 7B, tăng số ví dụ cùng loại không cải thiện điểm, còn tăng độ đa dạng của câu hỏi và chất lượng câu trả lời thì có. Đừng đọc thành "1 000 ví dụ là đủ cho mọi việc": đó là 1 000 ví dụ cho một mô hình gốc rất mạnh, chấm trên các yêu cầu tổng quát.

:::question clean-vs-more

**Phủ đủ loại yêu cầu.** Bỏ hẳn một phép khỏi tập SFT rồi đo chính phép đó: `copy` còn 0,153, `sort` 0,063, `double` 0,017, `reverse` 0,007, trong khi ba phép còn lại vẫn ở 0,75–0,97. Mô hình gốc biết phép bị bỏ, nhưng SFT trên ba phép kia không dạy nó dùng phép thứ tư khi được yêu cầu. Mô hình lớn khái quát từ yêu cầu này sang yêu cầu khác tốt hơn nhiều; điều chuyển được là cách đo: để riêng cả một **loại** yêu cầu, không chỉ vài ví dụ của mỗi loại, mới biết mô hình khái quát hay chỉ học thuộc các loại đã thấy.

Trộn nhiều nguồn vì vậy là bài toán tỉ lệ: loại hiếm cần tăng trọng số hay lặp lại, và số đo phải tách theo từng loại, vì trung bình chung che mất loại bị thiệt.

## Learning rate và cái giá: quên

Mục 9.2, bài 1 đã nói fine-tune là đánh đổi giữa học và quên. SFT không ngoại lệ. Đo thêm loss trên **tài liệu** (bit mỗi ký tự, mô hình gốc 1,263) và tỉ lệ viết tiếp đúng `op(s) = ` (mô hình gốc 0,997):

| Learning rate đỉnh | exact | Bit trên tài liệu | Viết tiếp đúng tài liệu |
|---|---|---|---|
| $10^{-4}$ | 0,540 (0,490–0,580) | 2,53 (2,14–3,23) | 0,583 (0,520–0,615) |
| $3 \times 10^{-4}$ | 0,848 (0,820–0,900) | 3,58 (2,94–4,11) | 0,108 (0,035–0,185) |
| $10^{-3}$ | **0,882** (0,845–0,905) | 5,37 (4,60–5,88) | 0,000 |
| $3 \times 10^{-3}$ | 0,808 (0,745–0,850) | 10,79 (10,54–11,10) | 0,000 |

Chỉ nhìn exact thì $10^{-3}$ thắng, và không ai thấy mô hình đã mất hoàn toàn khả năng viết tài liệu. Bài chọn $3 \times 10^{-4}$ cho mọi bảng còn lại, trừ bảng so hai cách tính loss, vì ở 64 hội thoại nó tốt nhất (0,317 so với 0,192 của $10^{-3}$) và quên ít hơn.

Cách chữa hiệu quả nhất trong mục 9.2, bài 1 là **rehearsal**, và ở đây nó cũng có tác dụng rõ. Thêm vào mỗi batch 16 hội thoại **một** tài liệu, với trọng số loss 1/16, đưa bit trên tài liệu từ 3,58 xuống 1,84 (1,48–2,37) và tỉ lệ viết tiếp đúng từ 0,108 lên 0,825 (0,770–0,910), exact vẫn 0,840. Ouyang và cộng sự (2022) gặp cùng hiện tượng ở bước RLHF của InstructGPT và cũng chữa bằng cách trộn gradient của dữ liệu tiền huấn luyện, gọi là PPO-ptx.

:::question sft-lr-forgetting

## Khuôn dạng lúc phục vụ phải đúng khuôn dạng lúc huấn luyện

Lấy **cùng một** mô hình đã huấn luyện, chỉ đổi cách dựng prompt:

| Prompt | exact | thấp nhất–cao nhất |
|---|---|---|
| Đúng template | **0,848** | 0,820–0,900 |
| Thêm một BOS ở đầu | 0,668 | 0,605–0,715 |
| Thêm lượt system chưa từng thấy | 0,597 | 0,395–0,765 |
| Một dấu cách thừa sau câu hỏi | 0,542 | 0,440–0,705 |
| Vai `human` thay cho `user` | 0,472 | 0,255–0,635 |
| Thiếu `\n` giữa hai lượt | 0,408 | 0,075–0,785 |
| Thiếu `\n` sau `assistant` | 0,038 | 0,000–0,105 |
| Không template, chỉ câu hỏi và `\n` | 0,003 | 0,000–0,005 |
| Không có generation prompt | 0,000 | 0,000 |

Không dòng nào báo lỗi. Ba dòng cuối bảng hỏng hoàn toàn, dễ thấy. Nguy hiểm hơn là năm dòng ở giữa: mô hình vẫn trả lời, vẫn dừng (stop trung bình 0,97–1,00), chỉ mất từ một phần năm tới một nửa số câu đúng, và người ta đi tìm nguyên nhân ở dữ liệu hay ở quantization. Mức thiệt hại cũng rất khác nhau giữa ba mô hình gốc (thiếu một `\n` giữa hai lượt: 0,785 ở mô hình này, 0,075 ở mô hình khác), nên "tôi đã thử và thấy không sao" trên một mô hình không nói gì về mô hình khác.

Hai việc nên làm: lưu template cùng checkpoint và để cả huấn luyện lẫn phục vụ gọi cùng một hàm; và so **id**, không so chuỗi, giữa prompt của server và phần đầu của một ví dụ huấn luyện. Nếu muốn mô hình chịu được lượt system, phải có lượt system trong dữ liệu.

:::question mask-symptoms

**Token đặc biệt mới** cũng thuộc chuyện này. Một mô hình gốc chưa có `<|im_start|>` thì phải mở rộng từ vựng trước SFT (mục 7.1, bài 3; mục 9.2, bài 1), và các hàng embedding mới phải được huấn luyện: nếu dùng LoRA chỉ trên các lớp attention và MLP thì chúng đứng yên, và token dừng là một trong số đó.

:::question template-checks

## Đánh giá một mô hình SFT

Loss trên tập validation SFT là tín hiệu dừng kém. Ouyang và cộng sự (2022) thấy mô hình SFT quá khớp trên validation loss chỉ sau một epoch, nhưng huấn luyện 16 epoch vẫn làm tăng điểm của mô hình phần thưởng và mức ưa thích của người chấm; họ chọn checkpoint theo điểm phần thưởng. LIMA cũng thấy vậy: khi huấn luyện thêm, perplexity trên tập giữ riêng **tăng** mà chất lượng văn bản sinh ra vẫn tăng, nên họ chọn checkpoint bằng tay trên 50 ví dụ.

Bộ số đo tối thiểu vì vậy là các con số trên văn bản **sinh ra**, với đúng template và quy tắc dừng của hệ thống phục vụ: độ đúng trên các yêu cầu kiểm tra được, tách theo loại; tỉ lệ dừng và độ dài; và một phép đo quên trên những việc mô hình gốc làm được. Với yêu cầu mở, không có đáp án để so, cần người hoặc mô hình chấm, và đó là chỗ sở thích bước vào: bài 2.

## Bài tập

Phần cần viết trong `sft.py`:

- `render_chat`, `build_example`: từ hội thoại tới id, mask và nhãn đã dịch, có cắt.
- `collate`, `pack`: một ví dụ mỗi hàng, hoặc nhiều ví dụ mỗi hàng theo first fit, với số segment.
- `summed_nll`, `sft_loss`: loss theo token và theo ví dụ.
- `train_sft`: vòng huấn luyện mà kết quả không phụ thuộc cỡ micro-batch.
- `generate_reply`, `evaluate_chat`: sinh tham lam có dừng, và báo cáo exact, prefix, stop.

Test kiểm tra id và mask từng token của hội thoại nhiều lượt, phần đầu của ví dụ huấn luyện bằng đúng prompt lúc phục vụ, nhãn khi cắt giữa câu trả lời, thứ tự first fit, loss của batch đã pack bằng loss của batch đệm, hai cách lấy trung bình so với vòng lặp từng token, và vòng huấn luyện so với một bản tham chiếu, kể cả với cỡ micro-batch khác. Cuối cùng, một mô hình nhỏ huấn luyện với mask đúng phải vừa trả lời đúng vừa dừng ở ít nhất 60 % của tám yêu cầu đã học, còn cùng mô hình đó với token dừng bị cắt khỏi dữ liệu phải trả lời đúng mà hầu như không dừng.

:::exercise chat-sft

## Tóm tắt

- Chỉ tính loss trên những gì mô hình tự viết khi phục vụ: nội dung trả lời **và** token dừng. Trước mỗi lần huấn luyện, giải mã các token có nhãn để kiểm tra.
- Mask hay template sai không báo lỗi. Đo riêng độ đúng và tỉ lệ dừng, và so id của prompt giữa server và dữ liệu huấn luyện.
- Packing đúng khi loss của batch đã pack bằng loss của batch đệm.
- Trong thí nghiệm của bài, đáp án sai hại hơn thiếu ví dụ, và loại yêu cầu vắng mặt thì hầu như không được học: đo tách theo loại.
- SFT cũng làm quên; rehearsal chữa được phần lớn. Khi không viết được câu trả lời mẫu mà chỉ so sánh được, sang bài 2.
