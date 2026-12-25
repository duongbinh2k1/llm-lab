# Paged attention

KV cache của một chuỗi lớn thêm sau mỗi token, và không ai biết trước nó sẽ dừng ở đâu. Mục 8.3–8.6, bài 5 đã tính kích thước của nó, và cho thấy số chuỗi chạy cùng lúc bị chặn bởi bộ nhớ dành cho cache. Bài này trả lời câu hỏi còn lại: làm sao để nhiều chuỗi có độ dài không biết trước dùng chung một vùng nhớ mà gần như không bỏ phí chỗ nào, trong khi attention vẫn cho đúng kết quả cũ?

Câu trả lời là **PagedAttention** (Kwon và cộng sự, 2023), nền của vLLM. Nó gồm hai phần tách rời: một **bộ cấp phát khối** chỉ làm sổ sách, và một phép attention đọc cache qua một bảng. Bài sau dùng lại chính các khối này để chia sẻ cache giữa các request.

## Ba kiểu lãng phí

Giả sử mỗi chuỗi giữ một vùng nhớ **liên tục**, như `KVCache` cấp phát trước ở mục 8.3–8.6, bài 4. Có ba chỗ mất bộ nhớ:

- **Giữ chỗ trước** (reservation). Vùng nhớ phải đủ cho độ dài tối đa. Một request được phép dài 8 192 token nhưng mới có 500 thì đang giữ 7 692 chỗ mà bây giờ chưa ai dùng. Vài chỗ trong đó sẽ có ích sau này, nhưng cho tới lúc ấy không request nào khác mượn được.
- **Phân mảnh trong** (internal fragmentation). Phần đã cấp mà sẽ không bao giờ dùng tới: request kia kết thúc ở 700 token, 7 492 chỗ còn lại là phí hẳn.
- **Phân mảnh ngoài** (external fragmentation). Bộ nhớ trống có đủ nhưng nằm rải rác. Ba lỗ trống dài 2 000 token cộng lại được 6 000, nhưng không lỗ nào chứa nổi một vùng liên tục 3 000.

Dồn lại cho liền (compaction) thì chữa được phân mảnh ngoài, với giá là chép cache đang dùng: 1 GiB cho mỗi chuỗi 8K của Llama 3 8B, trong lúc các chuỗi đó phải đứng chờ. Đoán trước độ dài câu trả lời thì giảm được giữ chỗ, nhưng đoán thiếu lại phải chuyển nhà. Cả ba kiểu đều có chung một nguyên nhân: ta đòi hỏi vùng nhớ của một chuỗi phải **liền nhau**.

:::question waste-kinds

## Khối và bảng khối

Hệ điều hành gặp đúng bài toán này với bộ nhớ của tiến trình, và giải nó bằng page table (mục 13.1, bài 1): chia bộ nhớ thành các trang bằng nhau, rồi dùng một bảng để tìm trang. PagedAttention làm như vậy với cache:

- Lúc khởi động, engine xin một vùng lớn và chia nó thành các **khối** (KV block) bằng nhau. Mỗi khối chứa K và V của $s$ token liên tiếp. Vùng đó gọi là **pool**.
- Mỗi chuỗi có một **bảng khối** (block table): phần tử thứ $j$ là số hiệu khối vật lý chứa các token $js, \ldots, js + s - 1$ của chuỗi.

Token ở vị trí $i$ (đếm từ 0) nằm ở

$$\text{khối} = \text{table}[\lfloor i / s \rfloor], \qquad \text{ô trong khối} = i \bmod s .$$

Với $s = 4$ và bảng `[7, 2, 9]`, token 6 nằm ở khối logic 1, tức khối vật lý 2, ô 2. Token 7 đứng ngay sau nó trong cùng khối, còn token 8 nhảy sang khối vật lý 9.

:::question block-address

**Một bảng cho mọi lớp.** Mỗi lớp có pool K và pool V riêng, nhưng các pool có cùng số khối, và một token được ghi vào cùng khối, cùng ô ở mọi lớp. Vì vậy mỗi chuỗi chỉ cần một bảng. Với Llama 3 8B ở BF16 và $s = 64$, một khối ở một lớp gồm $2 \times 8 \times 128 \times 2 \times 64$ byte = 256 KiB, qua 32 lớp là 8 MiB. Ngân sách 50 GiB của mục 8.3–8.6, bài 5 thành 6 400 khối, tức 409 600 token chia cho mọi chuỗi. Bảng khối thì nhỏ không đáng kể: chuỗi 8K có 128 số nguyên.

**Hết phân mảnh ngoài.** Mọi khối bằng nhau và khối nào cũng dùng được cho bất kỳ chuỗi nào, nên "còn trống" chỉ là một con số. Không cần tìm lỗ vừa cỡ, không cần dồn. Danh sách khối trống là một hàng đợi, lấy ra và trả lại đều $O(1)$.

**Hết giữ chỗ trước.** Chuỗi chỉ xin khối mới khi khối cuối đã đầy. Phân mảnh trong còn lại đúng một chỗ: các ô chưa dùng của **khối cuối**.

Engine xin pool một lần lúc khởi động. Sau đó việc cấp và trả khối chỉ là sửa vài số nguyên, không đi qua caching allocator của PyTorch (mục 13.2, bài 4) và không gọi `cudaMalloc`.

## Attention trên khối rời

Bộ cấp phát cho ta một cache nằm rải rác. Attention có cần K và V liền nhau không?

Với một query $q$, đặt điểm $z_t = q \cdot k_t / \sqrt{d_{head}}$ cho mỗi vị trí $t$. Đầu ra là

$$o = \frac{\sum_t e^{z_t} v_t}{\sum_t e^{z_t}} .$$

Cả tử lẫn mẫu đều là **tổng theo vị trí**. Tổng thì chia nhóm được, nên gom các vị trí theo khối $B_1, B_2, \ldots$:

$$o = \frac{\sum_j \sum_{t \in B_j} e^{z_t} v_t}{\sum_j \sum_{t \in B_j} e^{z_t}} .$$

Không số hạng nào cần biết khối của nó nằm ở đâu trong bộ nhớ, hay khối bên cạnh là khối nào. Thứ duy nhất mọi khối phải dùng **chung** là mẫu số. Đây cũng là lỗi dễ mắc nhất: lấy softmax trong từng khối rồi trung bình các kết quả.

Một ví dụ đủ nhỏ để tính tay. Khối 1 có hai token, điểm $(0, 0)$, value $(1, 3)$. Khối 2 có một token, điểm $\ln 6$, value 10. Trọng số trước khi chuẩn hóa là $1, 1, 6$, nên $o = (1 + 3 + 60) / 8 = 8$. Lấy softmax từng khối thì được 2 và 10; trung bình của chúng là 6, một số sai mà không có dấu hiệu gì.

**Gộp mà không tràn số.** Điểm có thể lên tới hàng trăm, và $e^{z}$ tràn FP32 từ khoảng $z = 89$. Softmax thường trừ điểm lớn nhất $m = \max_t z_t$ trước khi lấy mũ (mục 2.6, bài 3), nhưng khi đi từng khối ta chưa biết $m$ của cả chuỗi. Mục 2.6, bài 4 đã gặp đúng bài toán này với FlashAttention, và lời giải dùng lại được: cho mỗi phần đã đọc, giữ ba thứ (`top`, `weight`, `value` trong bài tập):

$$m = \max_t z_t, \qquad d = \sum_t e^{z_t - m}, \qquad \tilde{o} = \sum_t e^{z_t - m} v_t .$$

Phần thứ nhất có tổng thật là $e^{m_1} d_1$, phần thứ hai $e^{m_2} d_2$. Đặt $m = \max(m_1, m_2)$ và rút $e^m$ ra ngoài:

$$e^{m_1} d_1 + e^{m_2} d_2 = e^{m}\left(e^{m_1 - m} d_1 + e^{m_2 - m} d_2\right),$$

nên

$$d = e^{m_1 - m} d_1 + e^{m_2 - m} d_2, \qquad \tilde{o} = e^{m_1 - m}\, \tilde{o}_1 + e^{m_2 - m}\, \tilde{o}_2 .$$

Hai số mũ đều không dương nên không gì tràn. Đọc xong mọi khối thì $o = \tilde{o} / d$, còn $e^m$ đã triệt tiêu. Trong ví dụ trên:

| | $m$ | $d$ | $\tilde{o}$ |
|---|---|---|---|
| Phần 1 | $0$ | $2$ | $4$ |
| Phần 2 | $\ln 6$ | $1$ | $10$ |
| Gộp | $\ln 6$ | $2/6 + 1 = 4/3$ | $4/6 + 10 = 32/3$ |

và $\tilde{o} / d = 8$.

Còn một trường hợp biên: với mask nhân quả, một query ở đầu khúc prefill có thể không thấy token nào của khối cuối. Phần đó rỗng, $m = -\infty$, $d = 0$, và $(-\infty) - (-\infty)$ cho NaN nếu cả hai phần đều rỗng. Bài tập bắt bạn xử lý trường hợp này.

:::question split-softmax

Các ô chưa ghi của khối cuối, và mọi ô của một khối vừa được dùng lại, chứa K và V **cũ của chuỗi khác**. Không ai xóa chúng, vì xóa tốn băng thông. Độ dài thật của chuỗi là thứ duy nhất ngăn attention đọc chúng, nên quên nó là một lỗi vừa sai kết quả vừa rò rỉ dữ liệu.

## Chọn kích thước khối

Khối càng nhỏ thì càng ít phí ở khối cuối. Tính xem bao nhiêu.

Viết độ dài hiện tại $n = js + r$ với $1 \le r \le s$, trong đó $r$ là số ô đã dùng của khối cuối. Số ô phí là $s - r$. Nếu chuỗi dài hơn $s$ nhiều lần và độ dài không có lý do gì để ưu tiên một số dư nào, thì $r$ phân phối đều trên $1, \ldots, s$, và

$$E[\text{ô phí}] = \frac{1}{s}\sum_{r=1}^{s}(s - r) = \frac{1}{s} \cdot \frac{s(s-1)}{2} = \frac{s-1}{2} .$$

Con số này không phụ thuộc độ dài chuỗi. Vậy phần pool chứa token thật, khi pool đầy các chuỗi dài trung bình $\bar n$, là

$$\text{độ lấp đầy} \approx \frac{\bar n}{\bar n + (s-1)/2} .$$

:::question block-size-waste

Để kiểm tra, ta mô phỏng một pool 409 600 token và nhận chuỗi cho tới khi chuỗi kế tiếp không còn chỗ. Độ dài prompt và câu trả lời theo phân phối log-chuẩn; mỗi chuỗi đang ở một điểm ngẫu nhiên giữa câu trả lời. Trần độ dài là 8 192. Trung bình 20 seed (nhỏ nhất–lớn nhất); $\bar n$ khoảng 1 400 ở tải dài và 126 ở tải ngắn:

| Cách cấp | Tải dài: lấp đầy | Số chuỗi | Công thức | Tải ngắn: lấp đầy | Công thức |
|---|---|---|---|---|---|
| Giữ chỗ 8 192 | 0,18 (0,14–0,23) | 50 | | 0,02 (0,01–0,02) | |
| Giữ chỗ đúng độ dài cuối | 0,89 (0,87–0,91) | 261 | | 0,82 (0,81–0,83) | |
| $s = 16$ | 0,991 (0,978–0,995) | 290 | 0,995 | 0,944 (0,941–0,945) | 0,944 |
| $s = 64$ | 0,973 (0,960–0,978) | 285 | 0,978 | 0,800 (0,793–0,807) | 0,800 |
| $s = 256$ | 0,916 (0,908–0,925) | 268 | 0,917 | 0,434 (0,423–0,445) | 0,495 |
| $s = 1\,024$ | 0,732 (0,690–0,760) | 215 | 0,732 | 0,120 (0,106–0,128) | 0,194 |

Ba điều đọc được từ bảng:

- Từ giữ chỗ tối đa sang $s = 64$, cùng bộ nhớ chứa được 285 chuỗi thay vì 50. Dòng "đúng độ dài cuối" là một mốc lý tưởng không engine nào có: nó biết trước câu trả lời dài bao nhiêu. Nó vẫn thua khối 16 token ở cả hai tải, vì chỗ dành cho phần chưa sinh bị bỏ trống.
- Công thức khớp khi chuỗi dài hơn khối nhiều lần. Ở tải ngắn với $s \ge 256$ nó **lạc quan**: đa số chuỗi nằm gọn trong một khối, $r$ không còn đều.
- Pool đầy hơn nghĩa là nhiều chuỗi hơn, nhưng cũng nghĩa là **không còn chỗ dự phòng**. 285 chuỗi đó đều sẽ dài thêm. Khi hết khối, ai phải nhường là việc của bộ lập lịch (scheduler; mục 19.1, bài 2).

Vậy sao không lấy $s = 1$? Vì khối nhỏ có giá ở ba nơi khác: bảng dài hơn, nhiều lần băm và nhiều mục phải tra hơn ở bài 2, và nhiều lần chép nhỏ hơn khi chuyển cache ra RAM ở bài 3. Còn bản thân phép attention thì sao? Hãy đo.

Một lớp với hình dạng của Llama 3 8B, 16 chuỗi, mỗi chuỗi 4 096 token trong cache, một query mỗi chuỗi, các khối xáo ngẫu nhiên trong pool. Cách làm đơn giản nhất: gom (`index_select`) K và V về một vùng liền nhau rồi gọi `scaled_dot_product_attention`. RTX 5060 Ti, torch 2.16.0, BF16, trung vị 5 vòng, mỗi vòng 40 lần sau 20 lần làm nóng:

| Cache | µs (nhỏ nhất–lớn nhất) | So với liền nhau |
|---|---|---|
| Liền nhau | 884 (882–887) | 1,00 |
| Pool, $s = 1$ | 2 237 (2 236–2 246) | 2,53 |
| Pool, $s = 16$ | 2 231 (2 230–2 232) | 2,53 |
| Pool, $s = 64$ | 2 229 (2 229–2 238) | 2,52 |
| Pool, $s = 1\,024$ | 2 222 (2 220–2 226) | 2,51 |

Kích thước khối hầu như không ảnh hưởng: ngay cả token rời từng cái, K và V của nó vẫn là 2 KiB liền nhau, quá đủ cho một lần đọc hiệu quả của GPU. Cái đắt là **bản chép**. Nó đọc 268 MB rồi ghi 268 MB, mất khoảng 1,35 ms, lâu hơn cả phép attention.

Vì vậy một engine thật không chép ra trước mà viết kernel đọc thẳng qua bảng khối. Kwon và cộng sự báo kernel của họ chậm hơn kernel liên tục của FasterTransformer 20–26 %, và cho rằng đáng, vì chỉ attention chịu phần thêm đó. Cũng bài báo ấy chọn 16 làm mặc định sau khi đo hai tải: với ShareGPT (chuỗi dài), 16 tới 128 đều tốt; với Alpaca (chuỗi ngắn), khối lớn hơn 32 làm hiệu năng giảm rõ, cùng chiều với tải ngắn của bảng trên. vLLM 0.35.0 đã nâng mặc định lên 64 (`DEFAULT_BLOCK_SIZE` trong `vllm/config/cache.py`). Khi đọc một con số "bao nhiêu khối", luôn xem khối đó dài mấy token.

## Đếm tham chiếu và copy-on-write

Bảng khối cho thêm một khả năng mà vùng liên tục không có: hai chuỗi cùng trỏ tới **một** khối. Sinh $G$ câu trả lời cho cùng một prompt, hay beam search giữ $k$ giả thuyết chung phần đầu (mục 8.8, bài 2), đều có cùng hình dạng này. K và V của phần chung giống hệt nhau, nên chỉ cần một bản.

Để biết lúc nào một khối thật sự trống, mỗi khối có một **bộ đếm tham chiếu** (reference count): số bảng đang chứa nó. Ý này giống `shared_ptr` ở mục 1.3, bài 3. `fork` chép bảng khối và tăng bộ đếm của mọi khối trong bảng, không chép byte KV nào. `free` giảm bộ đếm, và chỉ khối về 0 mới quay lại danh sách trống.

Chuyện gì xảy ra khi một chuỗi ghi token mới?

- **Khối cuối đã đầy.** Chuỗi xin khối mới cho riêng mình. Khối đầy không bao giờ bị ghi nữa, nên dùng chung mãi cũng an toàn.
- **Khối cuối còn chỗ, bộ đếm bằng 1.** Ghi tại chỗ.
- **Khối cuối còn chỗ, bộ đếm lớn hơn 1.** Ghi tại chỗ thì token của chuỗi này đè lên ô mà chuỗi kia cũng sẽ ghi. Phải **chép khi ghi** (copy-on-write): xin khối mới, đổi bảng của chuỗi đang ghi sang khối mới và giảm bộ đếm của khối cũ, chép K và V từ khối cũ sang khối mới, rồi mới ghi token.

Chạy thử với $s = 4$, prompt 6 token, hai câu trả lời A và B:

| Bước | Bảng A | Bảng B | Bộ đếm khối 0, 1, 2 |
|---|---|---|---|
| A nhận prompt | 0, 1 | | 1, 1, 0 |
| `fork` A thành B | 0, 1 | 0, 1 | 2, 2, 0 |
| B thêm một token: chép khối 1 sang 2 | 0, 1 | 0, 2 | 2, 1, 1 |
| A thêm một token: ghi tại chỗ | 0, 1 | 0, 2 | 2, 1, 1 |

Dòng cuối là chỗ hay bị viết sai. Sau khi B chuyển sang khối 2, A là chủ duy nhất của khối 1, nên chép thêm lần nữa chỉ phí một khối. Với $G$ câu trả lời có nhiều nhất $G - 1$ lần chép, mỗi lần một khối, bất kể prompt dài bao nhiêu; prompt chia hết cho $s$ thì không phải chép lần nào.

Thứ tự ấy tách thành hai phần. Bộ cấp phát chỉ làm sổ sách: `append` sửa bảng, giảm bộ đếm và **trả về** lần chép phải làm. Nơi gọi thực hiện lần chép, vì chỉ nó giữ pool.

Ở giữa có một khoảng hở: sổ không còn ghi rằng B cần khối 1, mà byte chưa được chép. Nếu lúc đó A kết thúc, khối 1 thành trống, có thể được cấp lại và bị ghi đè. Vì vậy nơi gọi phải chép xong **trước khi ghi token hay gọi thêm phép nào của bộ cấp phát**. vLLM 0.35.0 cũng đổi bảng trước, chép sau, và che khoảng hở bằng cách khác: giữ bộ đếm của cả hai khối cho tới khi lần chép chạy xong.

Lấy prompt 100 token, tám câu trả lời, mỗi câu thêm 28 token, $s = 16$. Sáu khối đầu của prompt dùng chung. Khối thứ bảy có 4 token của prompt nên cuối cùng mỗi câu có bản riêng, và mỗi câu cần thêm một khối nữa cho đủ 128 token. Tổng là $6 + 8 \times 2 = 22$ khối, thay vì $8 \times 8 = 64$.

:::question fork-refcounts

:::question cow-steps

Hai giới hạn của việc dùng chung:

- **Tiết kiệm chỗ, không tiết kiệm băng thông.** Trong mô hình một bước của mục 17.1, bài 1, số token đọc từ cache $n_\text{read}$ là tổng trên **từng** chuỗi. Tám chuỗi đọc chung một khối thì kernel, vốn tính attention cho từng chuỗi, vẫn đọc nó tám lần. Bước decode không nhanh lên; ta chỉ có thêm chỗ cho nhiều chuỗi hơn.
- **vLLM hiện nay không còn `fork`.** Trong bài báo, các câu trả lời song song được fork như trên. Ở vLLM 0.35.0, một request với `n > 1` được tách thành các request con độc lập (`ParentRequest`), và chúng gặp nhau qua prefix cache của bài sau, vốn chỉ chia sẻ khối **đầy**. Phần lẻ cuối prompt được tính lại ở từng con. Copy-on-write chỉ còn cho trường hợp một tiền tố trúng giữa khối, ở mô hình có lớp trạng thái kiểu Mamba.

Đổi lại, thiết kế mới đơn giản hơn: khối đang dùng chung thì không bao giờ bị ghi. Hiểu copy-on-write vẫn đáng, vì mọi hệ thống chia sẻ khối đang ghi dở đều phải trả lời câu hỏi này, và vì một lỗi ở đây làm hai người dùng thấy token của nhau.

## Bộ cấp phát hứa gì với bộ lập lịch

Bộ cấp phát không quyết định ai được chạy. Nó trả lời câu hỏi và thực hiện lệnh, còn bộ lập lịch (mục 19.1) quyết định khi nào hỏi:

| Phép | Ý nghĩa | Ai cần |
|---|---|---|
| `num_free_blocks` | số khối trống | nhận request mới |
| `blocks_needed(seq, k)` | số khối mà $k$ token nữa sẽ lấy, **kể cả** bản chép | kiểm tra trước mỗi bước |
| `append(seq, k)` | lấy đủ khối, hoặc báo lỗi và không đổi gì | mỗi bước |
| `fork(parent, child)` | chia sẻ mọi khối | nhiều câu trả lời |
| `truncate(seq, n)` | bỏ các token cuối | bản nháp bị từ chối (mục 20.1, bài 1) |
| `free(seq)` | trả mọi khối của chuỗi | xong, hoặc bị thu hồi |

**Vì sao `append` phải trọn gói** (all-or-nothing)? Giả sử còn 10 khối, A và B đều cần 6. Nếu mỗi bên lấy dần, cả hai có thể đang cầm 5 khối và chờ bên kia trả: deadlock, dù pool đủ cho một trong hai chạy xong. Với luật trọn gói, một bên được cả 6 còn bên kia nhận lời từ chối mà chưa cầm gì. Luật này cũng làm cho thất bại trở nên rẻ: bộ lập lịch thử, bị từ chối, chọn một chuỗi để thu hồi, rồi thử lại, không phải dọn dẹp trạng thái dở dang.

**Vì sao thu hồi trả cả chuỗi**, không phải vài khối? Bước decode kế tiếp của chuỗi đó đọc **mọi** token cũ của nó. Thiếu một khối thì cả chuỗi đứng yên, nên giữ phần còn lại chỉ chiếm chỗ. Bài báo cũng gọi luật này là all-or-nothing: trả mọi khối của một chuỗi, hoặc không khối nào. Khi các khối còn có thể giúp request **khác**, câu chuyện đổi, và đó là bài sau.

**`truncate` có một cái bẫy.** Cắt chuỗi B về giữa một khối đầy đang dùng chung với A: khối cuối của B giờ còn chỗ, nhưng các ô sau đó vẫn là token của A. Bộ đếm lớn hơn 1, nên lần `append` kế tiếp của B phải chép. Luật "khối đầy thì an toàn" chỉ đúng khi không ai lùi lại. Cài đúng thì không cần trường hợp riêng: luôn quyết định bằng độ dài **hiện tại** và bộ đếm **hiện tại**.

:::question allocator-contract

## Bài tập

Viết `paged_cache.py` bằng NumPy: `BlockManager` với `blocks_needed`, `append`, `fork`, `truncate`, `free`; `write_kv` ghi qua bảng khối; `attend_block`, `merge_partials` và `paged_attention` cho attention từng khối.

Test kiểm tra rằng sau hàng trăm phép ngẫu nhiên không khối nào mất hay bị cấp hai lần, một lời gọi bị từ chối không đổi gì, bản chép chỉ xảy ra đúng lúc, và kết quả attention bằng bản trên cache liên tục tới $10^{-12}$ dù các ô trống chứa số rác rất lớn. Test cuối cho ba câu trả lời lớn dần từ một prompt và kiểm tra không câu nào đọc phải token của câu khác.

:::exercise block-manager

## Tóm tắt

- Cache chia thành khối $s$ token, bảng khối nối vị trí logic với khối vật lý: không còn phân mảnh ngoài và giữ chỗ trước, chỉ phí trung bình $(s-1)/2$ token ở khối cuối (mục 8.3–8.6, bài 5 cho giá của mỗi token).
- Attention là thương của hai tổng, nên đọc từng khối được, miễn là mọi khối chung một mẫu số.
- Bộ đếm tham chiếu cho nhiều chuỗi dùng chung khối. Chỉ khối cuối **chưa đầy và đang dùng chung** mới phải chép khi ghi.
- Chia sẻ tiết kiệm chỗ, không giảm số byte đọc mỗi bước.
- Bộ cấp phát hứa trọn gói hoặc không gì cả; chọn ai được chạy là việc của bộ lập lịch (mục 19.1). Bài sau dùng lại khối giữa các request khác nhau.
