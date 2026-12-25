# Prefix caching

Mục 10.3, bài 2 tính một agent chạy 40 lượt: mỗi lượt gửi lại toàn bộ lịch sử, tổng cộng 588 000 token đầu vào, trong khi token **mới** chỉ có 26 400. Tám câu trả lời cho cùng một prompt khi huấn luyện bằng GRPO cũng vậy, và mọi request của một chatbot đều mở đầu bằng cùng một system prompt. K và V của những phần lặp đó đã từng được tính. Bài trước cho ta các khối có thể dùng chung; bài này giữ chúng lại **sau khi request kết thúc**, và tìm ra chúng khi một request khác cần.

Kỹ thuật này gọi là **prefix caching**. Ý tưởng ngắn, nhưng một lỗi ở đây cho ra câu trả lời trôi chảy dựa trên cache của người khác, nên phần lớn bài nói về ba câu hỏi: khi nào hai khối được coi là một, khối nào bị đuổi, và ai được phép dùng khối của ai.

## Vì sao phải là tiền tố

K và V của token ở vị trí $t$ phụ thuộc vào gì? Với mask nhân quả, trạng thái ẩn ở vị trí $t$ được tính từ các token $0, \ldots, t$ và không token nào sau đó. Vậy nếu hai request giống nhau ở $c$ token đầu, thì K và V của $c$ token ấy giống nhau, dù phần sau khác hẳn.

Chiều ngược lại cũng quan trọng: đổi **một** token ở vị trí 5 thì từ lớp thứ hai trở lên, K và V của mọi vị trí từ 5 trở đi đều đổi, vì attention ở lớp dưới đã trộn token ấy vào chúng. Do đó một đoạn văn giống hệt nằm sau hai phần đầu khác nhau có hai cache khác nhau, và không thể lấy cache của đoạn này lắp vào chỗ kia. Vị trí cũng đã nằm trong K qua phép xoay RoPE (mục 8.1, bài 2). Dùng lại được là dùng lại một **tiền tố ở đúng vị trí cũ**.

Một request trúng $c$ token thì chỉ cần prefill $P - c$ token còn lại. Có một chặn trên: $c \le P - 1$. Dù cache đã có cả prompt, ta vẫn cần logits ở vị trí cuối để chọn token đầu tiên, mà cache chỉ giữ K và V chứ không giữ logits. Token cuối luôn phải chạy.

Với cache theo khối, chỉ khối **đầy** được chia sẻ, nên

$$c = s \cdot \min\!\left(k,\ \left\lfloor \frac{P - 1}{s} \right\rfloor\right),$$

trong đó $k$ là số khối đầy liên tiếp từ đầu prompt đang có trong cache. Prompt 128 token trùng hoàn toàn, $s = 64$: hai khối đều có, nhưng $\lfloor 127/64 \rfloor = 1$, nên $c = 64$ và 64 token phải tính lại chứ không phải một. vLLM 0.35.0 làm đúng như vậy với mô hình attention thường, vì phần cấp khối của nó đòi số token có sẵn là bội của kích thước khối.

:::question hit-length

## Tên của một khối

Làm sao tìm ra các khối đó? Mục 1.1, bài 5 đã xây một radix tree và tìm tiền tố chung dài nhất bằng cách đi từ gốc. SGLang dùng cách này, gọi là RadixAttention. vLLM chọn một bảng băm phẳng, và đặt cho mỗi khối đầy một tên:

$$h_j = H(h_{j-1},\ \text{các token của khối } j), \qquad h_{-1} = \text{gốc}.$$

Tên của khối chứa tên của khối trước nó. Theo quy nạp, $h_j$ xác định **mọi** token từ đầu chuỗi tới hết khối $j$, chứ không chỉ $s$ token trong khối. Đó đúng là điều ta vừa suy ra ở trên: cache của một khối phụ thuộc cả phần đứng trước.

Bỏ $h_{j-1}$ đi thì sao? "Trả lời ngắn gọn." đứng sau hợp đồng A và đứng sau hợp đồng B sẽ có cùng tên. Engine lấy khối tính sau hợp đồng A, không phép kiểm tra hình dạng nào phản đối, và mô hình trả lời người dùng B với một phần cache mang nội dung hợp đồng A.

Tìm kiếm trở thành: băm lần lượt các khối của prompt, tra bảng, dừng ở khối đầu tiên không có. So với radix tree:

| | Chuỗi hash | Radix tree |
|---|---|---|
| Đơn vị trùng | khối đầy | token, hoặc khối |
| Tra cứu | mỗi khối một lần tra bảng, không có con trỏ | đi từ gốc, tách nút |
| Biết nút nào là lá | không, phải nhờ thứ tự trả khối | có |
| Gửi tên sang máy khác | dễ: 32 byte mỗi khối | khó hơn |

Dòng cuối là lý do các hệ thống nhiều máy thích băm: router chỉ cần so tên, không cần thấy token (mục 19.1).

**Băm bằng gì?** Trùng tên nghĩa là dùng nhầm cache, và hàm băm nhanh không chống được người cố ý tạo trùng. vLLM 0.35.0 mặc định SHA-256; xxHash là lựa chọn nhanh hơn cho nơi mọi người dùng đều tin nhau. Với 256 bit và $10^{12}$ khối, xác suất trùng ngẫu nhiên khoảng $n^2 / 2^{257} \approx 4 \cdot 10^{-54}$.

**Gốc chứa gì?** Mọi thứ làm K và V khác đi mà không nằm trong token: digest của mô hình (mục 12.1, bài 2), tên adapter LoRA, và "muối" nói ở cuối bài. Với mô hình đọc ảnh, mọi ảnh cùng thành một loại token giữ chỗ, nên phải thêm hash của ảnh vào khối chứa nó.

:::question chain-hash-why

## Vòng đời của một khối

Ở bài trước, khối có bộ đếm về 0 là khối trống. Bây giờ có thêm một trạng thái ở giữa:

1. **Đang dùng**: bộ đếm lớn hơn 0. Không ai được lấy.
2. **Trống, còn đăng ký**: không request nào dùng, nhưng tên của nó còn trong bảng và nội dung còn nguyên.
3. **Trống, vô danh**: không có tên, ví dụ khối cuối chưa đầy của một request đã xong.

Trạng thái 2 vẫn được **tính là trống**. Đây là điểm đẹp nhất của thiết kế: prefix cache không chiếm bộ nhớ của ai. Nó chỉ dùng những khối đằng nào cũng đang bỏ không, và nhường ngay khi có người cần. Vì vậy `num_free_blocks` không cho biết cache đang giữ bao nhiêu thứ có ích, và một GPU có 100 % khối trống có thể đang chứa đầy tiền tố.

Ba quy tắc giữ cho vòng đời này đúng:

- **Chỉ đăng ký khối đã tính xong.** Một khối được cấp lúc nhận request, nhưng K và V của nó chỉ có thật sau bước prefill ghi nó. Cho request khác trúng khối đó sớm hơn nghĩa là cho đọc rác. vLLM đăng ký ngay lúc lập lịch được, vì các request trong cùng một bước đi qua từng lớp cùng nhau, và mỗi lớp ghi K, V trước khi đọc; khi KV đến từ máy khác thì nó phải hoãn (`delay_cache_blocks`). Bài tập dùng luật dễ kiểm tra hơn: `commit` sau khi tính.
- **Giữ khối trúng trước, rồi mới lấy khối mới.** Các khối trúng có thể đang trống. Nếu lấy khối mới trước, request có thể đuổi đúng phần tiền tố nó sắp dùng.
- **Khối trúng đang trống cũng tốn chỗ trống.** Pool 10 khối, 6 khối đang dùng, 4 khối trống, và 2 trong 4 khối trống đó giữ đúng tiền tố của prompt mới. Prompt cần 5 khối, trúng 2, nên cần thêm 3 khối mới. `num_free_blocks` là 4, trông có vẻ đủ. Nhưng 2 trong số đó là chính phần trúng, chỉ còn 2 cho khối mới, nên phải từ chối.

:::question block-lifecycle

**Hai request tính cùng một khối.** A và B cùng đến với một prompt chưa ai có. Cả hai cùng tính, và khi B đăng ký thì tên đã có chủ. Có thể đổi bảng của B sang khối của A để đỡ một khối, nhưng khi ấy bảng khối của một request đang chạy thay đổi giữa chừng, và mọi nơi giữ bản sao của bảng, kể cả GPU, phải cập nhật.

vLLM chọn luật đơn giản hơn: bảng khối chỉ được **nối thêm**. Nó ghi cả hai khối dưới cùng một tên, và khối nào cũng dùng để trúng được. Bài tập giữ mỗi tên một khối: khối của B ở lại vô danh, kể cả khi khối của A bị đuổi sau đó, và về trạng thái 3 khi B xong. Mỗi khối chỉ được xét một lần, ở lần `commit` đầu tiên phủ hết nó.

## Đuổi khối nào

Hết khối vô danh thì phải lấy một khối đang đăng ký. Chính sách thông dụng là LRU: khối nào lâu không được dùng nhất thì đi trước. Với danh sách trống có thứ tự, LRU gần như miễn phí: khối về bộ đếm 0 thì vào **cuối** hàng, khối được lấy từ **đầu** hàng, và khối trúng thì rút ra khỏi giữa hàng.

Nhưng các khối của một request về 0 **cùng lúc**. Khối nào trong đó nên đi trước? Tên của khối $j$ chỉ có ích khi các khối $0, \ldots, j-1$ còn đó, vì việc tra cứu dừng ở chỗ hụt đầu tiên. Mất khối đầu là mất cả chuỗi; mất khối cuối chỉ mất $s$ token. Vậy phải trả khối **từ đuôi về đầu**, để đuôi đứng trước trong hàng đợi bị đuổi.

Chạy tay: pool 4 khối chứa đúng một tiền tố 16 token, $s = 4$, vừa được trả. Một request khác cần 1 khối. Trả từ đuôi thì tiền tố còn 12 token dùng được. Trả từ đầu thì còn 0, dù ba khối kia vẫn nằm trong bộ nhớ và vẫn chiếm chỗ.

Lợi được bao nhiêu trong một tải thật hơn? Ta mô phỏng 30 cuộc hội thoại chung system prompt 1 000 token, chen nhau ngẫu nhiên, mỗi lượt thêm 50–500 token câu hỏi và 50–400 token trả lời, tối đa 6 000 token rồi bắt đầu lại; $s = 64$, bốn request chạy cùng lúc. Tỉ lệ trúng tính trên token prompt, trung bình 5 seed:

| Pool (khối) | Với Llama 3 8B | Trả từ đuôi | Trả từ đầu |
|---|---|---|---|
| 400 | 3,1 GiB | 0,388 (0,382–0,395) | 0,371 (0,362–0,378) |
| 800 | 6,3 GiB | 0,587 (0,572–0,599) | 0,577 (0,566–0,589) |
| 1 200 | 9,4 GiB | 0,748 (0,738–0,762) | 0,739 (0,725–0,754) |
| 1 600 | 12,5 GiB | 0,864 (0,857–0,874) | 0,857 (0,851–0,868) |
| 2 400 | 18,8 GiB | 0,912 (0,910–0,915) | 0,912 (0,910–0,915) |
| 4 000 | 31,3 GiB | 0,914 (0,913–0,916) | 0,914 (0,913–0,916) |

Thứ tự trả khối chỉ đáng 0,7–1,7 điểm phần trăm ở đây, và không đáng gì khi pool đủ lớn: đa số tiền tố bị đuổi trọn vẹn, và thứ tự chỉ quan trọng khi một tiền tố bị đuổi **dở**. Nó miễn phí nên cứ làm đúng. Thứ quyết định là **dung lượng**, và cả dung lượng cũng bão hòa: từ 2 400 khối trở lên mọi lịch sử đang sống đều vừa, phần còn hụt là token thật sự mới.

:::question eviction-order

Đường bão hòa này thay đổi theo tải. Trên trace của Kimi, Mooncake (Qin và cộng sự, 2024) báo tỉ lệ trúng của LRU, với khối 512 token (gấp tám khối ở bảng trên), là 0,30 với 1 000 khối, 0,40 với 10 000, 0,50 với 50 000 và 0,51 với dung lượng vô hạn. Đừng mang con số "trúng 90 %" từ hệ thống này sang hệ thống khác.

**Thứ tự phục vụ cũng là một đòn bẩy.** Nếu hàng đợi có nhiều request chung vài tiền tố lớn mà cache chỉ chứa nổi một, phục vụ xen kẽ sẽ đuổi qua đuổi lại. SGLang xếp request có phần trùng dài nhất lên trước, và chứng minh rằng với một batch biết trước, đi theo thứ tự duyệt sâu của radix tree đạt tỉ lệ trúng tối ưu khi cache đủ chứa request dài nhất. Giá phải trả là request không trùng gì có thể chờ mãi. Luật ưu tiên và chống chết đói thuộc về bộ lập lịch, mục 19.1.

## Lợi bao nhiêu

Đếm token phải prefill trên ba tải, với đúng thuật toán của bài tập và cache đủ lớn:

| Tải | Không cache | $s = 16$ | $s = 64$ | $s = 256$ |
|---|---|---|---|---|
| Agent của mục 10.3: 40 lượt | 588 000 | 26 560 | 27 488 | 31 200 |
| GRPO: 8 câu trả lời, prompt 1 000 token | 8 000 | 1 056 | 1 280 | 2 624 |
| 1 000 request: system prompt 2 000 + câu hỏi 200 | 2 200 000 | 202 000 | 217 984 | 409 792 |

**Agent.** Mỗi lượt chỉ tính phần mới cộng phần lẻ của khối cuối. Con số này là mức cao nhất: nó coi câu trả lời của lượt trước là token phải prefill lại. Nếu khối của câu trả lời cũng được đăng ký ngay khi sinh thì còn ít hơn.

Ở lượt cuối (26 400 token), mô hình chi phí của mục 17.1 với bộ hằng số giả định cho H100 ($t_0 = 2$ ms, $\eta_F = 0{,}7$, $\eta_W = 0{,}8$; không đo trên H100) và cả FLOP của attention cho 876 ms nếu tính lại hết, 29 ms khi trúng 25 792 token. Số sau là lạc quan: mục 17.1, bài 1 thấy mô hình đoán thấp 26–34 % ở hai khúc có cache dài phía trước, nên nếu H100 cũng vậy thì con số thật khoảng 40–45 ms.

**GRPO** (mục 9.3, bài 3) sinh $G$ câu trả lời dài $T$ cho mỗi prompt dài $P$. Prefix caching bớt cả tính toán lẫn chỗ. Khi $P$ không chia hết cho $s$, prefill từ $GP$ còn $P + (G-1)(P \bmod s)$, và số khối, khi tất cả cùng chạy, từ $G \lceil (P+T)/s \rceil$ còn

$$\lfloor P/s \rfloor + G\left(\left\lceil \frac{P + T}{s} \right\rceil - \lfloor P/s \rfloor\right) .$$

Với $G = 8$, $P = 1\,000$, $T = 500$, $s = 64$: $15 + 8 \cdot (24 - 15) = 87$ khối thay vì 192. So với `fork` của bài trước, khác biệt duy nhất là phần lẻ cuối prompt được tính lại ở mỗi câu.

:::question grpo-blocks

Cùng bảng đó nói một điều về $s$: khối 256 làm GRPO phải tính 2 624 token thay vì 1 056, vì bảy câu sau đều phải tính lại 232 token lẻ của prompt. Khối nhỏ trúng sát hơn, khối lớn băm và tra ít hơn.

**Khi nào không lợi?** Khi prompt không lặp, giá chỉ là việc băm trên CPU. Và prefix caching chỉ rút ngắn **prefill**. Một tải có prompt ngắn, câu trả lời dài hầu như không nhanh lên, đúng như SGLang ghi nhận với hội thoại có câu trả lời dài.

## Thứ gì phá hỏng một lần trúng

Tỉ lệ trúng thấp hơn mong đợi thường không phải do bộ nhớ mà do prompt. Mọi khác biệt làm hụt **từ khối chứa nó trở đi**:

- **Giá trị thay đổi ở đầu prompt**: giờ hiện tại, id của request, tên người dùng. Trong tải agent ở trên, thêm một token đồng hồ ở vị trí 0 đưa số token phải tính từ 27 488 lên 588 040, tức mất sạch. Đặt nó sau 3 000 token cố định vẫn phải tính 473 224. Hãy đặt nó ở cuối.
- **Thứ tự không ổn định**: danh sách công cụ hay khóa JSON xếp mỗi lần một kiểu.
- **Token hóa lại câu trả lời.** Mô hình sinh ra các id, client nhận chữ rồi gửi lại chữ, và server token hóa lại. BPE có nhiều cách ghép cho cùng một chuỗi, nên id mới có thể khác id đã sinh (mục 7.1, bài 3 có ví dụ ở ranh giới prompt). Template cũng có thể bỏ phần suy luận của lượt trước. Giữ id đã sinh nếu được.
- **Nén lịch sử** (mục 10.3, bài 2). Thay 20 lượt đầu bằng một đoạn tóm tắt thì mọi thứ phía sau hụt một lần. Nén một lần nhiều tốt hơn nén mỗi lượt một ít.
- **Đổi trọng số.** Sau mỗi bước cập nhật của RL, mọi cache đều sai mà tên của chúng không đổi, trừ khi digest nằm trong gốc. vLLM có `reset_prefix_cache` cho việc này, nhưng ở bản 0.35.0 nó mặc định **từ chối** và trả `False` khi còn request đang chạy, và chỉ xóa cache trên GPU. KV của trọng số **cũ** ở tầng RAM hay SSD (bài 3) sẽ được nạp lại. `reset_connector=True` cũng chưa chắc đủ: `OffloadingConnector` xóa tầng RAM nhưng cố ý giữ tầng đĩa, còn connector không cài `reset_cache` thì không xóa gì, mà hàm vẫn trả `True`. Chắc chắn hơn là đổi gốc theo trọng số, ví dụ ghép phiên bản trọng số vào muối (cuối bài).

:::question what-breaks-a-hit

Theo dõi tỉ lệ trúng theo thời gian, tính trên **token** chứ không trên request: một request trúng 64 trên 30 000 token không phải là một lần trúng đáng kể.

## Chia sẻ giữa những người không tin nhau

Prefix cache làm một việc mà cache nào cũng làm: nó khiến thời gian phản hồi phụ thuộc vào **request trước đó**. Khi mọi người dùng chung một cache, time-to-first-token (TTFT) của người này mang thông tin về prompt của người kia: phản hồi nhanh bất thường nghĩa là đã có ai đó gửi cùng tiền tố. Đây là một **kênh phụ thời gian** (timing side channel). Nó không làm lộ câu trả lời, nhưng có thể xác nhận rằng một nội dung đã được gửi.

Đây không phải chuyện lý thuyết. Gu và cộng sự (2025) kiểm định thống kê trên 17 nhà cung cấp API vào tháng 9 và 10 năm 2024: phát hiện caching ở 8 nơi, trong đó 7 nơi chia sẻ cache giữa **mọi** người dùng. Họ báo cho các nhà cung cấp trước khi công bố, và ít nhất năm nơi đã sửa.

Cách đóng là không cho hai bên không tin nhau có chung tên khối. Thêm một chuỗi **muối** (salt) vào gốc: hai muối khác nhau cho hai cây tên rời nhau, nên không bao giờ trúng chéo, và thời gian không còn nói gì về bên kia qua đường này. vLLM 0.35.0 nhận muối trong trường `cache_salt` của request và tin giá trị được gửi tới; request không có muối thì dùng chung một cây.

Vài điểm quyết định muối có tác dụng hay không:

- **Server gán muối** từ danh tính đã xác thực, không bao giờ lấy từ client: client tự khai thì ai cũng khai được muối của người khác. Với vLLM, cổng API đứng trước nó phải tự ghi `cache_salt`, đè lên mọi giá trị client gửi, kể cả khi client bỏ trống.
- **Ranh giới là ranh giới tin cậy**, thường là một tổ chức. Muối theo từng request thì an toàn nhưng tắt luôn cache.
- **Mọi tầng dùng cùng tên**. Cache ở RAM và SSD của bài sau, và router, phải dùng tên đã có muối.
- **Muối không che các kênh khác**, như tải chung của GPU hay kích thước gói tin khi stream.

Giá của nó đo được. Dòng thứ ba của bảng trên, với 20 tổ chức có muối riêng và $s = 64$: từ 217 984 lên 255 680 token phải tính, vì mỗi tổ chức tự tính system prompt một lần. Vẫn là 12 % của 2 200 000. Với đa số dịch vụ, đó là cái giá nên trả mặc định.

:::question tenant-salt

## Bài tập

Viết `prefix_cache.py`: `namespace_root` và `block_hashes` đặt tên cho khối; `PrefixCache` với `cached_prefix`, `admit`, `append`, `commit`, `free` và `clear`. Lớp này chỉ làm sổ sách: không có tensor nào.

Test kiểm tra rằng tên khối đúng từng byte theo công thức đã cho, khối đang dùng không bao giờ bị đuổi, khối chưa tính không bao giờ trúng, một request bị từ chối không đuổi khối nào, và đuôi của tiền tố đi trước đầu. Test cuối chạy hàng nghìn phép ngẫu nhiên song song với một mô hình viết thẳng theo luật và so từng con số.

:::exercise block-prefix-cache

## Tóm tắt

- K và V của một vị trí phụ thuộc mọi token đứng trước, nên chỉ **tiền tố** dùng lại được. Tên của khối phải chứa tên khối trước nó.
- Khối trống mà còn đăng ký vẫn là khối trống: prefix cache dùng chỗ thừa và nhường khi cần. Trả khối từ đuôi về đầu.
- Agent 40 lượt chỉ còn tính 5 % số token đầu vào (mục 10.3, bài 2); tám câu trả lời GRPO dùng 87 khối thay vì 192 (mục 9.3, bài 3).
- Một token thay đổi ở đầu prompt làm mất toàn bộ. Đổi trọng số thì phải xóa cache hoặc đổi gốc.
- Cache chung là một kênh phụ thời gian. Muối do server gán theo tổ chức đóng kênh đó với giá nhỏ. Bài sau giữ tiền tố lâu hơn, ở bộ nhớ chậm hơn.
