# Byte-pair encoding

Bài 1 dừng ở các mảnh do tách thô tạo ra, mỗi mảnh là một dãy byte. Bài này trả lời câu hỏi còn lại: cắt mỗi mảnh thành token nào. **Byte-pair encoding** (BPE) ban đầu là một thuật toán nén (Gage, 1994): lặp lại việc thay cặp byte liền kề phổ biến nhất bằng một ký hiệu mới. Sennrich, Haddow và Birch (2016) dùng nó để tạo từ vựng từ con cho dịch máy, và GPT-2 chạy nó trên byte thay vì ký tự. Ngày nay phần lớn LLM dùng một biến thể của BPE: GPT-2, GPT-4 (tiktoken), Llama 3 trên byte; LLaMA và Llama 2 trên ký tự với byte fallback.

BPE có hai thuật toán riêng biệt. **Huấn luyện** chạy một lần trên một kho văn bản và cho ra danh sách các phép gộp (merges) có thứ tự. **Mã hóa** dùng danh sách đó để cắt văn bản mới. File `merges.txt` của CLIP, 48 894 dòng gộp (sau một dòng tiêu đề) mỗi dòng một cặp, chính là kết quả huấn luyện; mô hình ngôn ngữ được huấn luyện trên id do danh sách đó sinh ra, nên danh sách này phải được giữ nguyên từng dòng suốt đời mô hình.

## Huấn luyện: đếm cặp và gộp

Đầu vào là kho văn bản đã tách thô, gom lại thành bảng tần suất: mỗi mảnh khác nhau (gọi là một **từ**; trong phần huấn luyện, "từ" là một mảnh của tách thô, không phải đơn vị trong cột "Token mỗi từ" của bài 1) cùng số lần nó xuất hiện. Mỗi từ bắt đầu là dãy byte của nó, id 0..255. Mỗi bước huấn luyện:

1. Đếm mọi cặp id liền kề trong mọi từ, có trọng số theo tần suất của từ: $c(a, b) = \sum_w f(w) \cdot n_w(a, b)$ với $n_w(a, b)$ là số vị trí trong $w$ mà $a$ đứng ngay trước $b$.
2. Chọn cặp có $c$ lớn nhất. Hòa thì cần một quy tắc cố định; bài tập chọn cặp nhỏ nhất khi so như bộ (tuple) id. Các thư viện khác nhau phá hòa khác nhau, nên hai lần huấn luyện bằng hai thư viện trên cùng dữ liệu có thể cho hai danh sách khác nhau; danh sách đã lưu mới là bản chuẩn, không phải thuật toán huấn luyện.
3. Tạo id mới $256 + r$ cho phép gộp thứ $r$, và thay mọi lần xuất hiện của cặp trong mọi từ, quét từ trái sang, không chồng lên nhau.

Dừng khi đủ số phép gộp (kích thước từ vựng trừ 256, trừ số token đặc biệt) hoặc khi không còn cặp nào. Mọi phép gộp chỉ xảy ra **trong** một từ, nên tách thô quyết định những gì không bao giờ thành một token.

Ví dụ tính tay với bốn từ: `low` 5 lần, `lower` 2 lần, `newest` 6 lần, `widest` 3 lần (bỏ qua khoảng trắng). Số đếm ban đầu: `es` 9 (newest 6, widest 3), `st` 9, `we` 8 (lower 2, newest 6), `lo` 7, `ow` 7, `ne` 6, `ew` 6, `wi` 3, `id` 3, `de` 3, `er` 2.

`es` và `st` hòa ở 9; `(e, s)` = (101, 115) nhỏ hơn `(s, t)` = (115, 116), nên phép gộp 0 là `es`. Sau đó `newest` thành `n e w es t`, và cặp `(es, t)` có số đếm 9: phép gộp 1 là `est`. `we` giờ chỉ còn 2 (newest đã thành `n e w est`), nên tiếp theo là `lo` 7 (hòa với `ow`, `l` < `o`), rồi `low` 7, rồi `ew` 6 (hòa với `ne` và `(w, est)`, nhỏ nhất là (101, 119)). Năm phép gộp: `es`, `est`, `lo`, `low`, `ew`.

:::question first-merges

Một chi tiết dễ sai: cặp chồng lên nhau. Từ `aaa` có hai vị trí của cặp `(a, a)`, nên đóng góp 2 vào số đếm, nhưng gộp từ trái sang chỉ thay được một lần, cho `X a`. Số đếm là số vị trí, không phải số lần gộp được; với kho văn bản thật, chênh lệch này chỉ xảy ra ở các dãy ký tự lặp như `----` hay `    `.

:::question overlap-count

## Cập nhật số đếm tăng dần

Cài đặt ngây thơ đếm lại mọi cặp trước mỗi phép gộp. Huấn luyện trên phần bài giảng còn lại của kho (các module của kho ở bài 1 trừ mục 5.1–5.3, 604 665 ký tự): tách thô cho 158 594 mảnh nhưng chỉ 5 649 từ khác nhau, tổng cộng 27 304 vị trí cặp. Đếm lại mọi vị trí cặp của các từ hiện có trước mỗi phép gộp tốn tổng cộng 37 167 541 lần thăm cho 4 000 phép gộp (các từ ngắn dần sau mỗi phép gộp; nếu không ngắn đi thì là 27 304 × 4 000 = 109 216 000).

Gom thành từ duy nhất đã là tối ưu đầu tiên: đếm trên từng mảnh thì mỗi lượt là 617 426 vị trí, gấp 22 lần.

Tối ưu thứ hai: một phép gộp chỉ đổi những từ chứa cặp được gộp. Giữ thêm một chỉ mục từ mỗi cặp tới tập các từ chứa nó. Khi gộp cặp $p$, với mỗi từ $w$ trong chỉ mục của $p$: trừ $f(w)$ khỏi số đếm của mọi cặp trong $w$, tạo từ mới $w'$, cộng $f(w)$ vào số đếm của mọi cặp trong $w'$, và cập nhật chỉ mục.

Trên cùng lần huấn luyện, trung bình mỗi phép gộp chạm 5,6 từ (nhiều nhất 818 ở các phép gộp đầu, trung bình 1,5 ở 1 000 phép gộp cuối). Cả 4 000 phép gộp trừ đi tổng cộng 87 778 vị trí cặp của các từ cũ và cộng vào 65 148 vị trí cặp của các từ mới: 152 926 lần thăm (chưa tính lần đếm ban đầu, 27 304 vị trí), ít hơn cách đếm lại khoảng 240 lần.

Phần còn lại là chọn cặp lớn nhất. Quét cả bảng số đếm mỗi bước tốn $O(P)$ với $P$ là số cặp khác nhau; một heap với **xóa lười** (lazy deletion, mục 1.1, bài 4) đưa nó về $O(\log P)$: đẩy (số đếm mới, cặp) mỗi khi số đếm đổi, và khi lấy ra thì bỏ qua các mục có số đếm đã cũ. Bộ huấn luyện BPE của thư viện Hugging Face tokenizers (viết bằng Rust) cũng dùng một hàng đợi ưu tiên theo cách này.

:::question incremental-cost

## Mã hóa theo thứ hạng gộp

Mã hóa một mảnh mới phải cho đúng kết quả của việc áp dụng các phép gộp **theo thứ tự đã học**. Cách hiển nhiên, duyệt cả danh sách và áp dụng từng phép gộp lên mảnh, tốn một lượt quét mảnh cho mỗi phép gộp: 50 000 lượt cho mỗi mảnh với GPT-2. Cách mà `encoder.py` của GPT-2 dùng: gán mỗi cặp trong danh sách một **thứ hạng** (rank) là vị trí của nó, giữ trong một bảng băm; với mảnh hiện tại, trong các cặp liền kề tìm cặp có thứ hạng thấp nhất, gộp mọi lần xuất hiện của nó, lặp lại tới khi không còn cặp nào có thứ hạng.

Hai cách cho cùng kết quả. Gộp từ trái sang mọi lần xuất hiện của một cặp không để lại lần xuất hiện nào của chính cặp đó (kể cả `a a a` → `X a`). Phép gộp $r$ chỉ tạo ra các cặp liền kề mới có chứa token mới $256 + r$; mọi phép gộp dùng token đó đều được học sau, nên có thứ hạng lớn hơn $r$. Vì vậy sau khi áp dụng phép gộp $r$ không còn cặp nào có thứ hạng ≤ $r$, và khi cặp thấp nhất hiện có là $r$, không phép gộp nào có thứ hạng nhỏ hơn $r$ còn áp dụng được, đúng như khi đi theo thứ tự.

Với năm phép gộp của ví dụ trên, `newest` đi qua `es` (hạng 0), `est` (1), rồi `ew` (4), cho `n`, `ew`, `est`; `lowest` cho `low`, `est`.

Chi phí giờ tính theo số lần gộp thật sự xảy ra, không theo kích thước danh sách. Mã hóa phần bài giảng giữ lại (mục 5.1–5.3) với 4 000 phép gộp: 24 846 mảnh, trung bình 4,83 byte mỗi mảnh, và 3,76 lần gộp mỗi mảnh. Trong 24 846 mảnh chỉ có 1 940 mảnh khác nhau, nên một cache (bộ nhớ đệm) từ mảnh tới id (GPT-2 có sẵn một `dict` như vậy) trả lời hơn 92 % số lần tra.

Trong pipeline dữ liệu, tokenize cả kho huấn luyện là một bước tốn thời gian đáng kể, nên người ta dùng các cài đặt viết bằng Rust (thư viện Hugging Face tokenizers, tiktoken) và mã hóa theo lô trên nhiều luồng.

BPE là tham lam: nó không tìm cách cắt có ít token nhất, chỉ tái hiện thứ tự gộp. Cùng một từ có thể bị cắt khác nhau ở hai văn bản nếu các ký tự đứng sát nó (không có khoảng trắng ngăn) thuộc cùng một mảnh, và một chữ hoa hay một khoảng trắng thêm vào làm đổi cả mảnh (bài 3).

:::question encode-widest

## Giải mã, khứ hồi và token đặc biệt

Giải mã ghép byte của các token rồi giải mã UTF-8 cả chuỗi. Một token riêng lẻ không nhất thiết là UTF-8 hợp lệ: trong từ vựng CLIP, 532 trên 49 406 token thường không giải mã được khi đứng một mình (256 trong số đó là các byte từ 0x80 trở lên, có và không có `</w>`). Thư viện giải mã với `errors="replace"`, nên một byte lẻ thành U+FFFD; bài 3 cho thấy hệ quả khi stream từng token.

Với BPE mức byte không chuẩn hóa, giải mã là nghịch đảo đúng của mã hóa: `decode(encode(s)) == s` với mọi chuỗi `s`, kể cả văn bản NFD và emoji. Tokenizer có chuẩn hóa thì không: CLIP đổi chữ thường và gộp khoảng trắng, nên "KHÔNG" quay về thành "không"; MiniLM bỏ dấu của văn bản NFD như bài 1 đã đo. Khi cần đối chiếu đầu ra với văn bản gốc (trích dẫn, tô sáng, tính offset), chỉ khứ hồi đúng từng byte mới an toàn.

**Token đặc biệt** (special tokens) như `<|endoftext|>`, `<|im_start|>`, `<s>` có id nằm ngoài phần do gộp tạo ra, không bao giờ được sinh bởi các phép gộp, và được tách ra **trước** bước tách thô. Thư viện khác nhau ở cách đối xử với chuỗi `<|endoftext|>` xuất hiện trong văn bản đầu vào: `encode` của tiktoken mặc định báo lỗi (`disallowed_special="all"`) và phải chọn rõ là mã hóa nó như văn bản thường hay như token đặc biệt; tokenizer của Hugging Face mặc định coi nó là token đặc biệt (`split_special_tokens=False`). Đo với MiniLM: "xin chào </s> bạn" cho id 2, đúng là token kết thúc câu. Bài 3 giải thích vì sao đó là một lỗ hổng.

:::question special-tokens

## Huấn luyện trên tiếng Việt

Bài tập huấn luyện BPE trên kho bài giảng; đây là kết quả với 4 000 phép gộp. Phép gộp đầu tiên là cặp byte E1 BB, xuất hiện 40 436 lần trong 776 020 byte: đó là hai byte đầu của các chữ U+1EC0–U+1EFF (`ề`, `ệ`, `ộ`, `ờ`, `ữ`...), chưa phải một ký tự. Tiếp theo là E1 BA (đầu của U+1E80–U+1EBF, như `ạ`, `ấ`, `ế`), rồi ` t`, ` c`, `ng`, khoảng trắng + 0xC4 (đầu của ` đ`), C3 A0 (`à`), ` đ`. BPE mức byte không biết ranh giới ký tự; nó ghép các byte phổ biến trước, và ký tự nhiều byte thường được hoàn thành sau vài bước.

Mã hóa phần giữ lại (mục 5.1–5.3, 95 179 ký tự) với các tiền tố của cùng danh sách:

| Số phép gộp | Từ vựng | Token | Byte mỗi token | Ký tự mỗi token | Token mỗi từ |
|---|---|---|---|---|---|
| 0 | 256 | 120 083 | 1,000 | 0,79 | 5,95 |
| 250 | 506 | 50 807 | 2,364 | 1,87 | 2,52 |
| 1 000 | 1 256 | 32 935 | 3,646 | 2,89 | 1,63 |
| 2 000 | 2 256 | 28 714 | 4,182 | 3,32 | 1,42 |
| 4 000 | 4 256 | 26 642 | 4,507 | 3,57 | 1,32 |

Lợi ích giảm dần: từ 1 000 lên 2 000 phép gộp bớt 12,8 % số token, từ 2 000 lên 4 000 chỉ bớt 7,2 %, vì mỗi phép gộp sau gộp một cặp hiếm hơn. Ở 4 000 phép gộp, 1,32 token mỗi từ, ngang MiniLM (1,33) với từ vựng 250 002 mục: một từ vựng nhỏ học trên văn bản cùng loại nén tốt bằng một từ vựng đa ngữ lớn gấp 60 lần, và tốt hơn hẳn CLIP (3,55). Các âm tiết phổ biến thành một token kèm khoảng trắng: ` người`, ` được`, ` không`; "Tiếng Việt" thành `T`, `iế`, `ng`, ` Việt`.

Cùng tokenizer đó trên phần giữ lại ở dạng NFD cho 85 803 token thay vì 26 642, gấp 3,22 lần: các dấu tổ hợp bị tách thô thành mảnh riêng (bài 1), và không phép gộp nào học trên văn bản NFC dùng được cho chúng.

:::question diminishing-returns

## WordPiece và Unigram

Hai thuật toán khác cũng phổ biến. **WordPiece** (Schuster và Nakajima, 2012; tokenizer của BERT) huấn luyện giống BPE nhưng chọn cặp theo điểm $c(a, b) / (c(a)\,c(b))$ thay vì $c(a, b)$, tức ưu tiên cặp mà hai thành phần hay đi với nhau hơn là đi riêng; Google chưa công bố mã huấn luyện, nên đây là mô tả của khóa học Hugging Face. Khi mã hóa, WordPiece không dùng thứ hạng: nó tham lam lấy tiền tố dài nhất có trong từ vựng (mục 1.1, bài 5, "unaffable" thành `un ##aff ##able`), và nếu một từ không tách được thì cả từ thành `[UNK]`.

**Unigram** (Kudo, 2018) đi theo hướng ngược lại: bắt đầu từ một từ vựng lớn, gán mỗi token một xác suất, và coi xác suất của một cách cắt là tích xác suất các token. Thuật toán EM (expectation–maximization) ước lượng các xác suất, rồi bỏ dần những token mà khi bỏ đi likelihood (hàm hợp lý, mục 2.3, bài 2) của kho giảm ít nhất, tới khi đạt kích thước mong muốn.

Mã hóa chọn cách cắt có xác suất lớn nhất bằng thuật toán Viterbi (quy hoạch động) trên lưới mọi cách cắt (cần liệt kê mọi token là tiền tố tại mỗi vị trí, lại là một trie), và có thể **lấy mẫu** các cách cắt khác khi huấn luyện mô hình (subword regularization).

**SentencePiece** (Kudo và Richardson, 2018) cài cả BPE và Unigram trên văn bản thô, thay khoảng trắng bằng ký hiệu `▁` nên không cần tách thô theo khoảng trắng; XLM-R, và qua đó MiniLM, dùng SentencePiece Unigram với 250 002 mục.

| | BPE (byte) | WordPiece | Unigram |
|---|---|---|---|
| Huấn luyện | gộp cặp nhiều nhất | gộp cặp có điểm cao nhất | cắt tỉa từ vựng lớn theo likelihood |
| Mã hóa | gộp theo thứ hạng | tiền tố dài nhất | Viterbi, có thể lấy mẫu |
| Token lạ | không có (256 byte) | `[UNK]` cả từ | `<unk>` hoặc byte fallback |
| Dùng trong | GPT-2, GPT-4, Llama 3 | BERT | XLM-R, MiniLM đa ngữ |

:::question algorithm-match

## Bài tập

Bài tập cài một tokenizer BPE mức byte đầy đủ, chỉ dùng thư viện chuẩn (tách thô cho sẵn, viết bằng `re`):

- `word_counts`, `count_pairs`, `merge_word`: bảng tần suất từ, số đếm cặp có trọng số (tính cả vị trí chồng nhau), và phép gộp từ trái sang không chồng.
- `train_bpe`: huấn luyện với quy tắc phá hòa cố định và số đếm cập nhật tăng dần (`count_pairs` chỉ được gọi một lần, `merge_word` chỉ cho các từ chứa cặp vừa gộp).
- `token_bytes`, `encode_piece`, `encode`: bảng byte của mọi id, mã hóa một mảnh theo thứ hạng, mã hóa văn bản có token đặc biệt.
- `decode`: giải mã có thay thế byte lỗi và token đặc biệt.

Test kiểm tra các phép gộp của ví dụ tính tay, so kết quả huấn luyện với một bản đếm lại toàn bộ sau mỗi bước trên văn bản tiếng Việt và văn bản ngẫu nhiên, đếm số lần gọi `count_pairs` và `merge_word`, so `encode_piece` với việc áp dụng mọi phép gộp theo thứ tự, khứ hồi trên văn bản ngẫu nhiên có emoji, và cách tách token đặc biệt.

:::exercise bpe-tokenizer

## Tóm tắt

- Huấn luyện BPE lặp lại việc gộp cặp liền kề phổ biến nhất trong từng mảnh. Danh sách gộp có thứ tự phải giữ nguyên suốt đời mô hình.
- Một phép gộp chỉ đổi những từ chứa cặp đó, nên cập nhật số đếm tăng dần rẻ hơn hẳn đếm lại từ đầu.
- Mã hóa luôn gộp cặp có thứ hạng thấp nhất trước. Kết quả không nhất thiết là cách cắt ít token nhất.
- Lợi ích của từ vựng lớn giảm dần. Trên văn bản cùng loại, 4 256 mục học từ bài giảng nén ngang 250 002 mục của MiniLM.
- BPE mức byte không chuẩn hóa khứ hồi đúng từng byte, nhưng một token lẻ có thể không phải UTF-8 hợp lệ (bài 3).
