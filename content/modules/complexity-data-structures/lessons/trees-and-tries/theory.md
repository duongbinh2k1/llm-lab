# Cây tìm kiếm, B-tree và trie

Bảng băm trả lời "khóa này có không?" trong $O(1)$, nhưng không trả lời được những câu hỏi về **thứ tự**: khóa nhỏ nhất lớn hơn $x$, mọi khóa trong khoảng $[a, b]$, phần tử thứ $k$. Nó cũng không trả lời được câu hỏi về **tiền tố**: mọi từ bắt đầu bằng "pre", tiền tố dài nhất của một chuỗi có trong từ điển. Hai câu hỏi đó cần cây. Bài này đi qua cây tìm kiếm nhị phân và vì sao nó phải được cân bằng, `bisect` của Python, B-tree (cấu trúc bên dưới mọi cơ sở dữ liệu), trie và radix tree, rồi tới hai chỗ chúng xuất hiện trực tiếp trong hệ thống LLM: tokenizer tách từ bằng khớp tiền tố dài nhất, và **prefix caching**, nơi server suy luận dùng lại KV cache của các prompt có chung phần đầu.

## Cây tìm kiếm nhị phân

Một **cây tìm kiếm nhị phân** (BST) giữ mỗi khóa trong một nút, sao cho mọi khóa trong cây con trái nhỏ hơn khóa của nút, mọi khóa trong cây con phải lớn hơn. Tìm $x$: bắt đầu từ gốc, nhỏ hơn thì sang trái, lớn hơn thì sang phải. Chèn: tìm tới chỗ trống rồi đặt nút mới. Duyệt **trung thứ tự** (trái, nút, phải) cho các khóa theo thứ tự tăng dần, và các truy vấn thứ tự trở nên tự nhiên: khóa kế tiếp sau $x$ là đi xuống theo đường tìm $x$ (gặp đúng $x$ thì đi tiếp sang phải) và nhớ nút cuối cùng mà ta rẽ trái.

Mọi thao tác tốn $O(h)$ với $h$ là chiều cao cây. Nếu các khóa được chèn theo thứ tự ngẫu nhiên, $h$ trung bình là $O(\log n)$ (khoảng $2{,}99 \log_2 n$ với $n$ lớn). Nhưng chèn theo thứ tự **đã sắp xếp** (id tăng dần, timestamp, dữ liệu đã sort) thì mỗi nút mới luôn là con phải của nút trước: cây suy biến thành một danh sách liên kết, $h = n$, và mọi thao tác thành $O(n)$. Đây không phải trường hợp hiếm: dữ liệu thật thường đến theo thứ tự.

:::question bst-shape

### Cân bằng

Cây **tự cân bằng** sửa hình dạng sau mỗi lần chèn hay xóa bằng các phép **xoay** (rotation): đổi quan hệ cha con giữa hai nút mà vẫn giữ thứ tự trung thứ tự, trong $O(1)$.

- **AVL**: chiều cao hai cây con của mọi nút chênh nhau không quá 1. Cân bằng chặt, $h \le 1{,}44 \log_2 n$, tìm kiếm nhanh nhất.
- **Đỏ đen** (red-black): mỗi nút đỏ hoặc đen, mọi đường từ gốc xuống lá có cùng số nút đen, không có hai nút đỏ liền nhau. Lỏng hơn ($h \le 2 \log_2 (n+1)$), đổi lại xóa chỉ cần tối đa 3 phép xoay (AVL có thể phải xoay ở mọi tầng). `std::map` và `std::set` của C++, `TreeMap` của Java, và bộ lập lịch tiến trình của Linux (CFS, rồi EEVDF từ bản 6.6) dùng cây đỏ đen.

Bạn hiếm khi phải tự viết chúng, nhưng cần biết khi nào cần một cấu trúc có thứ tự: `std::map` cho `lower_bound` và duyệt khoảng trong $O(\log n)$; `std::unordered_map` khi chỉ cần tra đúng khóa.

### Python không có cây cân bằng có sẵn

Python không có `TreeMap`. Các lựa chọn:

- **List đã sắp xếp và `bisect`**: `bisect_left(xs, x)` trả về vị trí đầu tiên có thể chèn $x$ mà vẫn giữ thứ tự (vị trí của phần tử đầu tiên $\ge x$), `bisect_right` là vị trí sau phần tử cuối cùng $\le x$. Tìm là $O(\log n)$, nhưng `insort` (chèn) là $O(n)$ vì phải dịch các phần tử phía sau. Rất nhanh với vài trăm nghìn phần tử ít khi thay đổi, vì phép dịch là một `memmove` liên tục trên bộ nhớ.
- **`sortedcontainers.SortedList`**: một list các list con đã sắp xếp, mỗi list con khoảng một nghìn phần tử, chèn và xóa trong thực tế gần $O(\log n)$. Thường nhanh hơn một cây viết bằng Python thuần nhờ cục bộ bộ nhớ.
- **Heap** (bài trước) khi chỉ cần min hay max chứ không cần duyệt có thứ tự.

`bisect` cũng là cách đúng để tra một giá trị vào các khoảng đã sắp xếp: tìm bucket của một độ dài trong danh sách ranh giới khi gom batch theo độ dài, tìm shard chứa một khóa trong consistent hashing, hay tìm learning rate ứng với bước hiện tại trong một lịch theo mốc.

:::question bisect-bounds

## B-tree: cây cho bộ nhớ chậm

Một BST cân bằng với một tỉ khóa cao khoảng 30 tầng. Trong RAM, 30 lần nhảy con trỏ là chấp nhận được. Trên đĩa, mỗi lần nhảy có thể là một lần đọc một **trang** 4 đến 16 KB: 30 lần đọc ngẫu nhiên cho một lần tra là quá chậm. Mà mỗi lần đọc trang đã mang về cả nghìn byte, chỉ dùng một khóa thì phí.

**B-tree** đặt **nhiều** khóa trong một nút, vừa đúng một trang: một nút có tới $b - 1$ khóa đã sắp xếp và $b$ con, với **bậc** (fanout) $b$ thường vài trăm. Tìm trong một nút là tìm nhị phân trong bộ nhớ (rẻ); đi xuống một tầng là đọc một trang (đắt). Chiều cao là $\log_b n$: với $b = 500$, một tỉ khóa chỉ cần 4 tầng, và tầng gốc và tầng thứ hai thường luôn nằm sẵn trong cache. Mọi lá ở cùng độ sâu; khi một nút đầy, nó **tách** làm đôi và đẩy khóa giữa lên cha, nên cây lớn lên từ gốc và luôn cân bằng.

**B+ tree**, biến thể được dùng nhiều nhất, chỉ lưu dữ liệu ở lá và nối các lá thành danh sách: tầng trong chỉ để định hướng (nên fanout lớn hơn nữa), và truy vấn khoảng là tìm điểm đầu rồi đi tuần tự dọc các lá. Bảng của SQLite và MySQL InnoDB, chỉ mục B-tree của PostgreSQL (bảng của PostgreSQL thì là heap file, không phải cây), và các hệ thống file như btrfs, NTFS, APFS đều dựa trên B-tree hay B+ tree. Ở chiều ngược lại, các kho key-value thiên về ghi như RocksDB, LevelDB dùng **LSM-tree**: ghi tuần tự vào các file đã sắp xếp rồi gộp dần, đổi lấy việc đọc phải tra nhiều file. Đây là cùng nguyên tắc với bài về cache: khi đi một tầng xuống bộ nhớ chậm là đắt, hãy làm mỗi lần đi đó mang về càng nhiều việc có ích càng tốt.

:::question btree-height

## Trie: cây theo từng ký tự

Một **trie** (cây tiền tố) lưu một tập chuỗi bằng cách chia sẻ tiền tố: mỗi cạnh mang một ký tự (hay một token), mỗi đường từ gốc tới một nút là một tiền tố, và nút được đánh dấu nếu tiền tố đó là một khóa hoàn chỉnh. "car", "cart", "care" dùng chung đường c-a-r.

```python
class TrieNode:
    def __init__(self) -> None:
        self.children: dict[str, TrieNode] = {}
        self.is_word = False
```

Tra một chuỗi độ dài $L$ tốn $O(L)$, **không phụ thuộc** số khóa trong cây. Thế mạnh thật sự là các câu hỏi về tiền tố mà bảng băm không làm được:

- **Mọi khóa có tiền tố $p$**: đi tới nút của $p$ rồi duyệt cây con (autocomplete, tìm lệnh).
- **Tiền tố dài nhất của $s$ có trong tập**: đi dọc $s$, nhớ nút đánh dấu cuối cùng đã qua. Bộ định tuyến IP chọn route bằng đúng phép này (longest prefix match), và tokenizer cũng vậy.
- Đếm số khóa có tiền tố $p$, nếu mỗi nút giữ một bộ đếm.

Nhược điểm là bộ nhớ: mỗi nút là một đối tượng với một dict con, và một chuỗi dài không chia sẻ với ai tốn một nút cho mỗi ký tự.

### Tokenizer và khớp tiền tố dài nhất

WordPiece (tokenizer của BERT) tách một từ bằng cách **tham lam** lấy tiền tố dài nhất có trong từ vựng, rồi lặp lại với phần còn lại (các mảnh không ở đầu từ có tiền tố `##`). Ví dụ kinh điển trong bài báo BERT: "unaffable" thành `un ##aff ##able`. Cài đặt nhanh (Fast WordPiece) dùng một trie trên từ vựng, kèm các liên kết thất bại kiểu Aho-Corasick, để tìm tiền tố dài nhất trong một lượt duyệt, thay vì thử từng độ dài với một bảng băm.

Tham lam không phải lúc nào cũng tối ưu. Câu hỏi sau cho thấy một từ vựng mà lấy tiền tố dài nhất ở đầu làm số mảnh nhiều hơn mức cần. Các tokenizer BPE (GPT, Llama) làm khác: tách thô văn bản bằng một regex, rồi trong mỗi đoạn áp dụng các luật **gộp** đã học theo thứ tự ưu tiên, tra thứ hạng của mỗi cặp trong một bảng băm (tiktoken, Hugging Face tokenizers). Trie quay lại ở SentencePiece Unigram, nơi cần liệt kê mọi token là tiền tố của vị trí hiện tại.

:::question greedy-wordpiece

## Radix tree: nén các đường đơn

**Radix tree** (hay Patricia trie, cây tiền tố nén) gộp mọi chuỗi nút chỉ có một con thành một cạnh mang **cả đoạn**. "romane", "romanus", "romulus" thành gốc → `rom` → {`an` → {`e`, `us`}, `ulus`}. Số nút không còn phụ thuộc độ dài chuỗi mà phụ thuộc số **điểm rẽ nhánh**: với $n$ chuỗi, tối đa $2n$ nút. Một dãy 10 000 phần tử không chia sẻ với ai là **một** nút.

Chèn một chuỗi rẽ nhánh giữa một cạnh thì **tách** cạnh đó: nếu cây chỉ có "romanus" (một cạnh `romanus`), chèn "romulus" tách nó thành `rom` với hai con `anus` và `ulus`. Mỗi nút giữ các con trong một dict theo phần tử **đầu tiên** của nhãn, vì hai con của cùng một nút không bao giờ bắt đầu bằng cùng một phần tử (nếu không, chúng đã được gộp).

:::question radix-split

## Prefix caching trong server suy luận

Để sinh token tiếp theo, mô hình cần hai vector, key và value, của **mọi** token trước đó. Server tính chúng một lần rồi giữ lại trong **KV cache** (mục 8.3–8.6, bài 4). Tính chúng cho cả prompt (giai đoạn **prefill**) là việc phải xong trước khi có token đầu tiên, nên prompt càng dài, người dùng càng phải chờ. Nhưng rất nhiều request có chung **phần đầu**: cùng một system prompt vài nghìn token, cùng các ví dụ few-shot, cùng một tài liệu dài được hỏi nhiều câu, cùng lịch sử hội thoại ở mỗi lượt chat mới. KV của một token chỉ phụ thuộc vào token đó và các token **trước** nó, nên KV của một tiền tố chung có thể tính một lần và dùng lại cho mọi request bắt đầu bằng tiền tố đó.

Hai thiết kế phổ biến:

- **SGLang, RadixAttention**: giữ KV cache của mọi request đã chạy trong một **radix tree theo token**. Request mới đi xuống cây để tìm tiền tố dài nhất đã có (đúng phép `match` của bài tập), chỉ prefill phần còn lại, rồi chèn dãy của nó vào cây. Khi bộ nhớ GPU đầy, đuổi **lá** ít được dùng gần đây nhất (LRU): một tiền tố chung chỉ bị đuổi sau mọi nhánh của nó, vì nó chỉ thành lá khi các nhánh đã đi hết. Các nút đang được một request đang chạy dùng thì bị khóa (đếm tham chiếu) để không bị đuổi.
- **vLLM, automatic prefix caching**: KV cache đã được chia thành các **khối** cố định (PagedAttention, ví dụ 16 token mỗi khối). Mỗi khối đầy được nhận diện bằng **giá trị băm** của các token trong khối **cộng với** giá trị băm của khối trước nó, nên giá trị băm của khối thứ $i$ đại diện cho cả tiền tố tới đó (cùng vài khóa phụ như adapter LoRA, ảnh đầu vào, hay một "salt" để tách cache giữa người dùng). Một bảng băm từ giá trị băm tới khối vật lý cho phép tìm khối dùng lại được trong $O(1)$ mỗi khối; khối không còn ai dùng vào hàng đợi đuổi LRU. Đây là một trie "ẩn" trong một bảng băm, với độ mịn là một khối thay vì một token.

Chi phí của tiền tố dùng lại gần như bằng 0 (không prefill), nên đặt phần cố định của prompt (system prompt, tài liệu, ví dụ) **lên đầu** và phần thay đổi (câu hỏi) ở cuối là một tối ưu đáng kể khi gọi các server này, và cũng là lý do API của nhiều nhà cung cấp tính giá thấp hơn cho token "cached".

:::question prefix-caching

## Bài tập

Bạn sẽ viết radix tree theo token của một prefix cache: `match` tìm tiền tố dài nhất đã có, `insert` thêm một dãy và tách cạnh khi cần, `evict` đuổi lá ít được dùng gần đây nhất bằng một heap. Test so với cách tính vét cạn trên hàng trăm dãy ngẫu nhiên, kiểm tra cấu trúc cây, thứ tự đuổi, và đuổi 100 000 lá trong thời gian giới hạn. Run mô phỏng các lượt chat có chung system prompt và in tỉ lệ token lấy được từ cache.

:::exercise prefix-cache

## Tóm tắt

- BST cho các truy vấn có thứ tự trong $O(h)$; chèn dữ liệu đã sắp xếp làm cây suy biến, nên cần cây tự cân bằng (AVL, đỏ đen; `std::map`).
- Python không có cây có sẵn: dùng list đã sắp xếp với `bisect` (tìm $O(\log n)$, chèn $O(n)$), `sortedcontainers`, hay heap.
- B-tree đặt hàng trăm khóa trong một nút cỡ một trang để mỗi lần đọc bộ nhớ chậm làm được nhiều việc: một tỉ khóa, 4 tầng. B+ tree là nền của cơ sở dữ liệu và hệ thống file.
- Trie trả lời các câu hỏi tiền tố trong $O(L)$; tokenizer WordPiece tách từ bằng khớp tiền tố dài nhất, tham lam và không luôn tối ưu.
- Radix tree nén các đường đơn, tối đa $2n$ nút; chèn có thể tách một cạnh.
- Prefix caching dùng lại KV của tiền tố chung: SGLang dùng radix tree theo token và đuổi lá LRU, vLLM băm từng khối kèm tiền tố của nó. Đặt phần cố định của prompt lên đầu.
