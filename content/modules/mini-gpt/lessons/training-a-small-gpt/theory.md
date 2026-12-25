# Huấn luyện một GPT nhỏ

Bài 1 dựng một GPT và kiểm tra rằng nó tính đúng. Bài này huấn luyện nó trên văn bản thật, trên CPU, và đo nó bằng đúng thước đo mà mục 7.2 dùng cho Kneser–Ney và mô hình MLP, để ba loại mô hình so được với nhau.

Các thành phần của vòng huấn luyện đã có từ trước: AdamW, warmup, cosine và gradient clipping (mục 2.2, bài 3), nhóm tham số có và không có weight decay (mục 5.3, bài 1), vòng lặp và đánh giá không giữ đồ thị (mục 5.3, bài 2). Bài này ghép chúng cho một mô hình ngôn ngữ, rồi trả lời các câu hỏi đo được: kiểm tra gì trước khi chạy dài, loss đi thế nào, mô hình tốt tới đâu so với n-gram, và ngữ cảnh dài hơn hay mô hình lớn hơn có giúp gì khi dữ liệu chỉ có 700 nghìn byte.

## Dữ liệu: kho của mục 7.2

Mục 7.2, bài 1 dùng một bản chụp cố định: các file `theory.md` của 74 bài trong 22 module có lúc đó, chia **theo file** thành 698 614 byte huấn luyện, 240 951 byte validation và 242 136 byte kiểm tra.

Bài này dựng lại đúng bản chụp đó từ lịch sử git: các file `theory.md` ở commit `946494a`, sắp theo đường dẫn, file thứ $i$ (đếm từ 0) vào tập kiểm tra khi $i \bmod 5 = 0$, vào validation khi $i \bmod 5 = 1$, còn lại vào tập huấn luyện. Quy tắc đó cho đúng ba con số trên tới từng byte. Mỗi tập là các file nối liền theo thứ tự đường dẫn.

Mô hình làm việc trên **byte**: $V = 256$ cộng một token BOS (id 256), đặt một lần ở đầu mỗi tập. BOS cho byte đầu tiên một ngữ cảnh để được dự đoán, đúng như mô hình MLP của mục 7.2, bài 3 đệm bên trái bằng BOS, nên **mọi** byte của tập kiểm tra đều được tính. Không cần token nào khác: các cửa sổ huấn luyện cắt ngang ranh giới file, và văn bản không có khái niệm hội thoại hay kết thúc lượt.

Vì mô hình làm việc trên byte, bits per token chính là **bits per byte** (mục 2.3, bài 3; mục 7.2, bài 1), không phụ thuộc tokenizer.

## Batch là các cửa sổ liền ngẫu nhiên

Với một dòng token dài $T$, một ví dụ huấn luyện là một cửa sổ $n + 1$ token liền nhau bắt đầu ở vị trí ngẫu nhiên $s$: đầu vào $x = t_{s..s+n-1}$, nhãn $y = t_{s+1..s+n}$. Một cửa sổ cho $n$ mục tiêu cùng lúc, mục tiêu thứ $j$ có $j$ token ngữ cảnh. Không cần padding: mọi hàng của batch dài đúng $n$.

Có $T - n$ vị trí bắt đầu hợp lệ: với dòng huấn luyện $698\,615$ token (tính cả BOS) và $n = 256$ là $698\,359$. Vị trí được rút có hoàn lại, nên không có khái niệm epoch chính xác; "số epoch" là số token đã thấy chia cho $T$. Một bước với batch 16 cửa sổ 256 token xử lý $4\,096$ token; 1 000 bước là $4\,096\,000$ token, khoảng 5,9 lần tập huấn luyện.

Rút vị trí bằng một `torch.Generator` riêng (mục 5.3, bài 2): thứ tự dữ liệu được cố định bởi seed của lần chạy, không bởi trạng thái ngẫu nhiên toàn cục mà khởi tạo mô hình hay dropout cũng dùng. Các pipeline lớn đọc dữ liệu từ các shard token đã ánh xạ bộ nhớ (memmap, mục 3.1, bài 3) theo đúng cách này: chỉ cần một mảng 1 chiều và các chỉ số bắt đầu.

:::question tokens-per-epoch

## Optimizer, lịch learning rate, clipping

Ba thành phần, tất cả đã được suy ra ở mục 2.2, bài 3:

- **AdamW** với $\beta_1 = 0{,}9$, $\beta_2 = 0{,}95$ (cấu hình của GPT-3 và Llama), weight decay 0,1 cho các tham số có từ 2 chiều trở lên và 0 cho trọng số của RMSNorm (mục 5.3, bài 1). Với weight tying, ma trận embedding dùng chung có 2 chiều nên bị decay, và `named_parameters()` chỉ liệt kê nó một lần, nên nó không vào nhóm hai lần.
- **Warmup tuyến tính rồi cosine về một mức sàn**: $\eta_t = \eta_\text{max}(t+1)/t_w$ trong $t_w$ bước đầu, rồi
  $$\eta_t = \eta_\text{min} + \tfrac{1}{2}(\eta_\text{max} - \eta_\text{min})\left(1 + \cos\left(\pi\, \tfrac{t - t_w}{T_\text{bước} - t_w}\right)\right),$$
  với $t_w$ bằng 5 % số bước và $\eta_\text{min} = \eta_\text{max}/10$ ở mọi lần chạy của bài.
- **Gradient clipping** theo chuẩn toàn cục, ngưỡng 1,0, đặt sau backward và trước `step`, và ghi lại chuẩn **trước** khi clip.

Chuẩn gradient đo được ở bước đầu tiên của mô hình 2,4 triệu tham số là 9,42: clipping chia gradient cho khoảng 9. Với Adam, bước cập nhật đầu tiên gần như không đổi (khi $m$ và $v$ mới chỉ có một gradient, cập nhật ≈ $\eta \cdot \text{sign}(g)$, dù gradient lớn hay nhỏ), nhưng gradient đã clip là thứ đi vào $m$ và $v$, nên một gradient bất thường không chi phối các bước sau.

Ở lần chạy 1 000 bước, 5,3 % số bước bị clip, 40 trong 53 lần nằm ở 100 bước đầu. Ở lần chạy 2 000 bước của cùng mô hình (phần sau), trung vị của chuẩn gradient trong 100 bước cuối là 1,13, và 397 trong 1 000 bước sau bị clip (75 trong 1 000 bước đầu), đúng ở đoạn mô hình đang quá khớp: chuẩn gradient là một tín hiệu theo dõi rẻ (mục 5.2, bài 3).

:::question lr-schedule

:::question decay-groups

## Kiểm tra đầu tiên: quá khớp một batch

Trước khi chạy hàng nghìn bước, cho mô hình học thuộc **một** batch. Mô hình đủ lớn với code đúng phải đưa loss trên batch đó về gần 0; nếu không, có lỗi ở mô hình, ở loss hay ở optimizer, và một lần chạy dài sẽ chỉ che lỗi đó đi.

Đo trên mô hình 2 411 136 tham số của bài 1 ($d = 192$, $L = 6$), một batch $16 \times 256$ byte của tập huấn luyện, AdamW với learning rate cố định $10^{-3}$, không weight decay:

| Bước | 0 | 50 | 100 | 150 | 250 |
|---|---|---|---|---|---|
| Loss (nat), nhãn dịch đúng | 5,558 | 1,825 | 0,241 | 0,033 | 0,009 |
| Loss (nat), quên dịch ($y = x$) | 3,665 | 0,011 | | | |

Bản đúng bắt đầu ở $\ln 257 = 5{,}549$ như bài 1 dự đoán và xuống dưới 0,1 ở bước 121. Bản quên dịch nhãn để lộ lỗi ngay ở bước 0: loss 3,665, **thấp hơn** $\ln V$, vì mô hình dùng chung embedding vừa khởi tạo đã có xu hướng dự đoán chính token đầu vào (bài 1). Nó về 0,18 sau 25 bước, nhanh hơn hẳn: chép đầu vào dễ hơn học thuộc văn bản.

Phép kiểm tra này không nói gì về khả năng khái quát; nó chỉ nói rằng đường đi của gradient thông suốt.

:::question overfit-check

## Một lần chạy: đường loss

Lần chạy chính dùng mô hình 2 411 136 tham số, ngữ cảnh 256, batch 16, learning rate đỉnh $10^{-3}$, 1 000 bước. Validation đo ở các mốc bằng các khúc 256 byte không chồng nhau trên cả 240 951 byte (phần sau giải thích vì sao con số này hơi bi quan). "Huấn luyện" là trung bình loss của 50 batch ngay trước mốc, đổi sang bit:

| Bước | 0 | 50 | 100 | 250 | 500 | 750 | 1 000 |
|---|---|---|---|---|---|---|---|
| Token đã thấy (triệu) | 0 | 0,20 | 0,41 | 1,02 | 2,05 | 3,07 | 4,10 |
| Huấn luyện (bit mỗi byte) | | 5,45 | 3,28 | 2,31 | 1,89 | 1,66 | 1,54 |
| Validation (bit mỗi byte) | 8,05 | 3,72 | 3,08 | 2,35 | 2,06 | 1,93 | 1,89 |

Phần lớn mức giảm xảy ra trong 250 bước đầu: từ 8 bit (phân phối đều) xuống 2,35 là lúc mô hình học tần suất byte, các chữ cái tiếng Việt có dấu viết bằng nhiều byte UTF-8, rồi các từ thường gặp. Phần sau chậm hơn nhiều, và khoảng cách giữa huấn luyện và validation mở rộng dần: 0,35 bit ở bước 1 000.

Chạy cùng mô hình 2 000 bước (lịch cosine dài gấp đôi, khoảng 11,7 lần tập huấn luyện) cho validation 1,90 ở bước 1 000, **1,89** ở bước 1 500, rồi **1,98** ở bước 2 000, trong khi loss huấn luyện tiếp tục giảm xuống 1,09 bit. Trên 100 000 byte đầu của tập huấn luyện, mô hình đó đạt 1,02 bit: nó đang học thuộc. Cách chữa là early stopping (mục 4.2, bài 1; mục 4.3, bài 2): ở đây nghĩa là chọn số bước trên validation trước khi nhìn kết quả trên tập kiểm tra.

## Đo cho đúng: cửa sổ trượt

Đánh giá trên một dòng dài hơn ngữ cảnh $n$ của mô hình phải cắt dòng thành các cửa sổ. Cắt thành các khúc $n$ token **không chồng nhau** là đơn giản nhất, nhưng token đầu của mỗi khúc chỉ có 1 token ngữ cảnh, token thứ hai có 2, và trung bình mỗi token chỉ thấy khoảng $n/2$. Mô hình bị chấm trên những vị trí mà khi dùng thật nó không gặp.

**Cửa sổ trượt** với bước $s$: cửa sổ bắt đầu ở $0, s, 2s, \dots$, mỗi cửa sổ chỉ chấm các mục tiêu chưa được chấm, nên mọi token được tính đúng một lần, và trừ cửa sổ đầu, mỗi token có ít nhất $n - s$ token ngữ cảnh. Đây là cách tài liệu "Perplexity of fixed-length models" của Hugging Face mô tả. Cái giá là số lượt forward: $T/s$ thay vì $T/n$.

Trên validation, với mô hình tốt nhất của bài ($n = 64$, xem phần sau):

| Bước trượt $s$ | 64 (khúc rời) | 32 | 16 |
|---|---|---|---|
| Bit mỗi byte | 1,911 | 1,834 | 1,832 |

Với mô hình $n = 256$ của lần chạy chính: 1,888 khi cắt khúc, 1,857 với $s = 128$, 1,856 với $s = 64$. Phần lớn lợi ích đến ngay từ $s = n/2$. Khoảng cách giữa hai cách đo lớn hơn khi $n$ nhỏ (0,08 bit ở $n = 64$, 0,13 ở $n = 32$), đủ để tạo ra một thứ hạng không có thật ở phần tiếp theo. Bài này báo mọi con số cuối bằng cửa sổ trượt $s = n/4$.

:::question eval-stride

## Ngữ cảnh và kích thước mô hình

Cùng số token mỗi bước (4 096) và cùng số bước (2 000, tức 8,2 triệu token), mô hình 759 040 tham số ($d = 128$, $L = 4$, 4 head, 2 head key/value, $d_\text{ff} = 344$, learning rate đỉnh $2 \times 10^{-3}$), chỉ đổi độ dài ngữ cảnh khi huấn luyện. Mỗi cấu hình chạy ba seed (seed quyết định cả khởi tạo lẫn thứ tự dữ liệu); bảng ghi trung bình, trong ngoặc là thấp nhất và cao nhất:

| Ngữ cảnh $n$ | Batch | Validation, khúc rời | Validation, trượt $s = n/4$ | 100 000 byte đầu tập huấn luyện |
|---|---|---|---|---|
| 32 | 128 | 1,980 (1,973–1,984) | 1,848 (1,842–1,851) | 1,339 (1,337–1,341) |
| 64 | 64 | 1,928 (1,918–1,937) | 1,850 (1,840–1,859) | 1,301 (1,297–1,305) |
| 256 | 16 | 1,893 (1,888–1,897) | 1,860 (1,855–1,862) | 1,311 (1,296–1,323) |

Đổi seed làm kết quả dao động tới khoảng 0,02 bit, nên chênh nhỏ hơn mức đó không phải là thứ hạng.

Cắt khúc rời thì ngữ cảnh dài nhất có vẻ tốt nhất, hơn $n = 32$ gần 0,09 bit, vượt xa dao động giữa các seed; đo bằng cửa sổ trượt thì ba cấu hình gần như ngang nhau (trung bình 1,848–1,860, các khoảng chồng lên nhau), và $n = 256$ không còn đứng đầu.

Mô hình $n = 256$ có dùng được ngữ cảnh dài: đánh giá seed 0 của nó với ngữ cảnh 32 cho 1,899, với 64 cho 1,876, với 256 cho 1,862. Nhưng ở cùng ngữ cảnh 32 nó kém hơn: 1,898 (1,894–1,903) so với 1,848 của mô hình huấn luyện ở $n = 32$.

Hai giải thích có thể (bài không kiểm chứng): cùng 4 096 token, 16 cửa sổ dài cho ít đoạn văn độc lập hơn 128 cửa sổ ngắn nên gradient của mỗi bước nhiễu hơn; và ngữ cảnh dài giúp học thuộc kho huấn luyện dễ hơn: khoảng cách giữa 100 000 byte huấn luyện và validation là 0,51 bit ở $n = 32$, 0,55 ở $n = 64$ và $n = 256$. Với một kho chỉ 700 nghìn byte, phần lớn thông tin dự đoán một byte nằm trong vài chục byte trước nó.

Theo kích thước, cùng ngữ cảnh 256 và 2 000 bước, validation trượt $s = 64$, mỗi kích thước một learning rate chọn sẵn, không tinh chỉnh; chỉ mô hình 759 040 tham số chạy ba seed, các dòng khác một seed:

| Mô hình | Tham số | Learning rate đỉnh | Validation |
|---|---|---|---|
| $d = 64$, $L = 2$ | 107 392 | $3 \times 10^{-3}$ | 2,047 |
| $d = 128$, $L = 4$ | 759 040 | $2 \times 10^{-3}$ | 1,860 (1,855–1,862) |
| $d = 192$, $L = 6$ | 2 411 136 | $10^{-3}$ | 1,953 |
| như trên, 1 000 bước | 2 411 136 | $10^{-3}$ | 1,856 |

Từ 0,1 lên 0,76 triệu tham số giảm 0,19 bit. Lên 2,4 triệu với cùng 8,2 triệu token thì tệ hơn 0,09 bit, vì quá khớp; giảm số bước còn một nửa thì nó ngang mô hình nhỏ (1,856 so với 1,860, chênh nhỏ hơn dao động giữa các seed). Ở quy mô dữ liệu này, thêm tham số mà không thêm dữ liệu giúp rất ít: đi qua dữ liệu nhiều lần thì quá khớp, ít lần thì chỉ ngang mô hình nhỏ; quan hệ giữa số tham số, số token và loss là chủ đề của mục 9.1.

## So với mục 7.2

Cấu hình tốt nhất theo validation, trong các lần chạy ở trên và một lần chạy nữa: mô hình 2 411 136 tham số, ngữ cảnh 64, batch 64, 1 000 bước. Validation 1,832, rồi đo **một lần** trên tập kiểm tra, cửa sổ trượt $s = 16$:

| Mô hình | Validation | Kiểm tra |
|---|---|---|
| Kneser–Ney bậc 8 (mục 7.2, bài 1) | 1,90 | 1,84 |
| MLP $c = 8$ (mục 7.2, bài 3) | 2,35 | 2,28 |
| trộn 0,3 MLP + 0,7 Kneser–Ney (mục 7.2, bài 3) | 1,86 | 1,81 |
| GPT 2,4 triệu tham số, ngữ cảnh 64 | 1,832 | **1,766** |

GPT vượt Kneser–Ney bậc 8 khoảng 0,07 bit và vượt cả mô hình trộn, trên cùng các byte. Kneser–Ney bậc cao hơn tốt hơn bậc 8 một chút (1,815 ở bậc 16, mục 7.2, bài 1), và GPT vẫn hơn nó khoảng 0,05 bit. GPT chỉ chạy một seed, nhưng khoảng cách 0,05–0,07 bit lớn hơn hai lần mức dao động khoảng 0,02 bit giữa các seed đo ở trên.

MLP của mục 7.2 dùng ngữ cảnh 8 byte, embedding nối thẳng vào một lớp ẩn; attention cho mỗi vị trí đọc trực tiếp 64 byte trước nó với tham số dùng chung theo vị trí. Khoảng cách giữa huấn luyện và kiểm tra vẫn lớn: 1,42 bit trên 100 000 byte đầu của tập huấn luyện, so với 1,77 trên tập kiểm tra.

:::question compare-ngram

## Văn bản sinh ra theo checkpoint

Mẫu của lần chạy chính (ngữ cảnh 256, 1 000 bước), prompt `Attention ` sau BOS, sinh 110 byte. Greedy, và lấy mẫu với temperature 0,8 (seed 0). Ký tự � là chỗ chuỗi byte sinh ra không phải UTF-8 hợp lệ:

- **Bước 0.** Greedy: 110 dấu cách, lặp lại byte cuối của prompt, đúng hiện tượng argmax bằng token đầu vào của bài 1. Lấy mẫu: byte gần như ngẫu nhiên, phần lớn không giải mã được.
- **Bước 50.** Greedy: `chộ chột chột chột chột…`. Lấy mẫu: `sệng và lọngu nà tột mông bang chà…`: đã có hình dạng âm tiết tiếng Việt và dấu cách.
- **Bước 250.** Greedy: `một của chỉ tối tối tối độ trị trên tối tối…`. Lấy mẫu: `số, đúng xiá trị trị dừ, nâu hàng 0 cả nhộo có tên trong nó…`: từ thật, dấu câu, cả `$3 = 1{` của công thức.
- **Bước 1 000.** Greedy: `chỉ có thể trị thì thứ tự trong một lần chạy trong container của một lần thứ tự tr`. Lấy mẫu: `sẽ xử l�= nguyên, tức mô hình nghìn có thể làm có tên thêm mô hình cho một vector hóa…`.

Greedy rơi vào vòng lặp ở mọi checkpoint; mục 8.8, bài 1 đo hiện tượng này và các cách chữa. Ở bước 1 000, từ và cụm từ đúng nhưng câu không có nghĩa: đúng mức mà khoảng 1,86 bit mỗi byte trên validation, với 2,4 triệu tham số và 4 triệu token, cho phép.

## Compute: 6N mỗi token

Mục 8.2, bài 3 ước lượng một token huấn luyện tốn khoảng $6N$ FLOP. Với $N = 2\,411\,136$, đó là $14\,466\,816$ FLOP mỗi token, và lần chạy 1 000 bước tốn

$$6 N D = 6 \cdot 2\,411\,136 \cdot 4\,096\,000 \approx 5{,}93 \times 10^{13} \text{ FLOP},$$

với $D$ là số token huấn luyện (mục 9.1, bài 2 dùng ước lượng này để chia ngân sách compute).

Phần attention mà $6N$ bỏ qua: ở ngữ cảnh 256 với mask nhân quả, mỗi token nhìn trung bình khoảng 128 key, forward tốn $4 \cdot 128 \cdot 192$ FLOP mỗi lớp, nhân 6 lớp và nhân 3 cho forward và backward là $1\,769\,472$ FLOP, thêm 12 % vào $6N$. Ở mô hình lớn với $d$ hàng nghìn, tỉ lệ này nhỏ hơn nhiều ở cùng ngữ cảnh (mục 8.2, bài 3).

:::question compute-6n

Thông lượng nên báo bằng **token mỗi giây** và so với FLOP mỗi giây mà phần cứng làm được (MFU, mục 9.1, bài 2); thời gian theo đồng hồ của bài này không được ghi vì nó phụ thuộc tải của máy lúc chạy. Bài không đo trên GPU: một GPU tiêu dùng hoàn thành lần chạy này nhanh hơn nhiều, nhưng các con số về token, bước và bit thì không đổi.

## Bài tập

`model.py` (chỉ đọc) là GPT của bài 1 không có padding và cache, với `build_model(config, seed)`. Phần cần viết trong `train.py`:

- `sample_windows`: một lời gọi `torch.randint` với bộ sinh riêng, cửa sổ đầu vào và nhãn dịch một vị trí.
- `decay_param_groups`, `make_optimizer`: AdamW với hai nhóm, tham số dùng chung chỉ một lần.
- `lr_at`: warmup tuyến tính rồi cosine về mức sàn.
- `train_step`: đặt learning rate, forward, loss, backward, clip, step; trả về loss và chuẩn gradient trước khi clip.
- `overfit_batch` và `train`: phép kiểm tra một batch, và vòng huấn luyện.
- `evaluate_bits`: cửa sổ trượt, mọi mục tiêu được tính đúng một lần.

Test kiểm tra từng hàm theo quy trình chính xác: cửa sổ so với các lời gọi `torch.randint` tham chiếu, nhóm tham số với embedding dùng chung, các giá trị của lịch learning rate, một bước so với một bước tham chiếu từng bit, cập nhật dùng gradient đã clip, vòng huấn luyện so với vòng tham chiếu và không phụ thuộc bộ sinh toàn cục, và cửa sổ trượt so với một bản tính từng mục tiêu. Cuối cùng, 1 000 bước trên một chuỗi Markov bậc hai sáu token phải đưa bits per token về gần entropy rate tính được chính xác của nguồn, và thấp hơn nhiều entropy khi chỉ biết một token trước.

:::exercise train-small-gpt

## Tóm tắt

- Trước một lần chạy dài, cho mô hình học thuộc một batch: loss phải bắt đầu gần $\ln V$ rồi về gần 0. Phép thử này không nói gì về khái quát.
- Chọn số bước trên validation. Ở kho này, chạy 2 000 bước làm mô hình 2,4 triệu tham số quá khớp, và thêm tham số mà không thêm dữ liệu giúp rất ít.
- Đánh giá bằng cửa sổ trượt: cắt khúc rời chấm nhiều token với quá ít ngữ cảnh, đủ để tạo ra một thứ hạng không có thật.
- Chênh nhỏ hơn dao động giữa các seed (khoảng 0,02 bit) không phải là thứ hạng.
- Mục 9.1 dùng ước lượng $6ND$ để chia ngân sách compute.
