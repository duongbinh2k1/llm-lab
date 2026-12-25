# Ước lượng tốc độ LLM trên giấy

Một mô hình, một GPU, một tải: 32 cuộc hội thoại, mỗi cuộc khoảng 8 000 token. Token đầu tiên tới sau bao lâu, mỗi token sau cách nhau bao nhiêu, và mua card mới thì con số nào đổi? Có thể trả lời trước khi chạy dòng code nào, với một file config, hai con số trên datasheet và một trang giấy. Bài này xây phép tính đó từ roofline của bài 2.

Kết quả là **cận dưới** của thời gian: không engine nào nhanh hơn nó trên phần cứng đó, với đúng cách tính đó (chính xác tới vài phần trăm mà card có thể chạy trên xung nhịp danh định, bài 2). Cận dưới trả lời được hai loại câu hỏi. "Có thể đạt 5 ms mỗi token không?": nếu cận là 9 ms thì không, khỏi thử. "Vì sao nó chậm?": tỉ số giữa thời gian đo và cận cho biết còn bao nhiêu để lấy lại bằng kỹ thuật. Nó không trả lời "sẽ chạy mất bao lâu": việc đó cần các hằng số đo trên máy thật, là chuyện của mục 17.1, bài 1.

Mô hình ví dụ xuyên suốt là Llama 3 8B ở BF16: $L = 32$, $H = 32$ head, $H_{kv} = 8$, $d_\text{head} = 128$, $d = 4\,096$, $V = 128\,256$, $N = 8{,}030$ tỉ tham số, mỗi số dài $b = 2$ byte. Một chuỗi có prompt $P$ token và sinh $T$ token; $B$ là số chuỗi trong một bước, $n$ là số token một chuỗi đang có trong cache.

Hai con số của GPU, và tỉ số của chúng (bài 2):

| BF16 | $F$, tốc độ tính đỉnh | $W$, băng thông bộ nhớ | $R = F/W$ |
|---|---|---|---|
| H100 | 989,5 TFLOP/s | 3,35 TB/s | 295 FLOP/byte |
| RTX 5060 Ti | 47,4 TFLOP/s | 448 GB/s | 106 FLOP/byte |

## Một bước gồm hai phần

Mọi bước của decoder, prefill hay decode, làm hai loại việc nặng:

1. **Nhân với trọng số**: Q, K, V, đầu ra attention, MLP, lớp ra. Mỗi token đi qua mọi trọng số một lần. Trọng số được đọc một lần cho **cả bước**, dù bước có bao nhiêu token.
2. **Attention**: mỗi token so với các token trước nó. Khi decode, K và V của chúng được đọc từ cache, và mỗi chuỗi có cache riêng.

Hai loại việc nằm ở những kernel khác nhau, chạy lần lượt ở từng lớp. Bài 2 đã cho thấy phải làm gì với các phép nối tiếp: lấy cận của từng phép rồi **cộng**. Trong phạm vi một loại, các lớp giống nhau và cùng bị chặn bởi một thứ, nên cộng cận của 32 lớp cũng bằng tính một lần cho cả mô hình. Ngoại lệ là lớp ra khi prefill: nó đọc cả bảng để nhân một hàng. Gộp nó vào chỉ làm cận yếu đi 0,3 ms trên H100, nên ta giữ một công thức:

$$t_\text{step} \;\ge\; \max\!\left(\frac{\text{FLOP trọng số}}{F},\ \frac{S}{W}\right) + \max\!\left(\frac{\text{FLOP attention}}{F},\ \frac{\text{byte cache}}{W}\right).$$

$S$ là số byte trọng số đọc trong một bước. Vế thứ hai của mỗi $\max$ là phần đọc; phần còn lại là phần tính. Ta bỏ qua chuẩn hóa, SiLU và phép cộng residual (chúng nhỏ và chỉ làm thời gian dài thêm), cùng số byte cache đang được **ghi**. Bỏ bớt việc thì cận vẫn là cận dưới, chỉ yếu đi một chút.

## Đếm việc cho đúng

**Trọng số.** Quy tắc nhanh là $2N$ FLOP cho mỗi token và $S = 2N$ byte ở BF16: với 8B là 16 GFLOP và 16 GB. Gọi kết quả tính từ đó là **ước lượng**. Nó đủ để chọn GPU, nhưng không phải cận dưới, vì nó đếm thừa ở hai chỗ:

- Bảng embedding đầu vào chỉ được **tra**. Nó không tốn FLOP, và nếu tách riêng khỏi lớp ra (untied) thì cũng gần như không được đọc.
- Prefill chỉ cần logits ở vị trí **cuối** của mỗi prompt, nên lớp ra chỉ nhân với một hàng.

Gọi $N_\text{body}$ là số tham số ngoài embedding và lớp ra. Với 8B hai bảng riêng, mỗi bảng $Vd = 525\,336\,576$ tham số, nên $N_\text{body} = 8\,030\,261\,248 - 2 \cdot 525\,336\,576 = 6\,979\,588\,096$. Một bước đưa $x$ token qua mô hình và tính $r$ hàng logits cần

$$\text{FLOP trọng số} = 2 N_\text{body}\, x + 2 V d\, r, \qquad S = b\,(N_\text{body} + Vd).$$

Một bước decode đọc $S = 2 \cdot 7{,}505$ tỉ $= 15{,}0$ GB, không phải 16. Bảng ở mục 8.3–8.6, bài 5 dùng dạng làm tròn 16 GB, nên hãy đọc nó như ước lượng: với $B = 1, 8, 32$ ở 8K token nó ghi 5,1; 7,3; 15,0 ms, còn số đếm đúng cho 4,8; 7,0; 14,7. Chênh 0,3 ms ở mọi dòng, đúng thời gian đọc bảng embedding 1,05 GB. Với prefill thì chênh nhiều hơn: $2NP$ cao hơn FLOP thật **15 %**.

**Attention.** Một token so với một token khác, ở một head của một lớp: tích vô hướng của query và key tốn $2 d_\text{head}$ FLOP, cộng value có trọng số tốn $2 d_\text{head}$ nữa. Vậy $4 L H d_\text{head}$ FLOP cho mỗi cặp token, với $H$ là **mọi** query head, không phải $H_{kv}$: GQA không giảm FLOP này.

- Decode: chuỗi $i$ có $n_i$ token trong cache, một token mới nhìn cả $n_i$: tổng $4 L H d_\text{head} \sum_i n_i$ FLOP.
- Prefill $P$ token với mask nhân quả: token thứ $j$ nhìn $j$ token, và $1 + 2 + \dots + P = P(P+1)/2$, nên tổng $2 L H d_\text{head}\, P(P+1)$ FLOP mỗi prompt.

**Cache.** $\kappa = 2 L H_{kv} d_\text{head} b = 131\,072$ byte mỗi token (mục 8.3–8.6, bài 5). Bước decode đọc $\kappa \sum_i n_i$ byte. Prefill từ cache rỗng không đọc gì.

**Lấy số ở đâu.** Mọi đại lượng trên đều có trong `config.json` của mô hình: `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim` (nếu không ghi thì là `hidden_size / num_attention_heads`), `hidden_size`, `vocab_size`, `tie_word_embeddings`. $N$ đếm từ kích thước các ma trận như ở mục 8.7. Hai trường hợp công thức này **không** bao: MoE, nơi FLOP tính theo tham số được kích hoạt còn byte đọc phụ thuộc batch (mục 8.10, bài 2), và cửa sổ trượt, nơi $n_i$ trong phần cache bị chặn ở độ dài cửa sổ.

## Prefill: tính là chính

Prefill một prompt có $x = P$, $r = 1$. Phần trọng số chuyển từ băng thông sang tính toán khi $2 N_\text{body} P / F$ vượt $S/W$: khoảng $P = 318$ trên H100 và 114 trên RTX 5060 Ti, hơi cao hơn $R$ (295 và 106) vì lớp ra được đọc mà gần như không tính. Prompt dài hơn mức đó bị giới hạn bởi tính toán, và thời gian tỉ lệ với $P$.

Ví dụ: $P = 2\,048$ trên H100. FLOP trọng số: $2 \cdot 6{,}980 \cdot 10^9 \cdot 2\,048 = 28{,}59$ TFLOP, tức 28,9 ms; đọc 15,0 GB chỉ mất 4,5 ms nên lấy 28,9. Attention: $2 \cdot 32 \cdot 32 \cdot 128 \cdot 2\,048 \cdot 2\,049 = 1{,}10$ TFLOP, tức 1,1 ms. Tổng **30,0 ms**.

| $P$ | FLOP attention / FLOP trọng số | H100 (ms) | RTX 5060 Ti (ms) |
|---|---|---|---|
| 128 | 0,2 % | 4,5 | 37,8 |
| 512 | 1,0 % | 7,3 | 152 |
| 2 048 | 3,8 % | 30,0 | 626 |
| 8 192 | 15 % | 133 | 2 784 |
| 32 768 | 62 % | 747 | 15 589 |

Attention tăng theo $P^2$ nên không thể bỏ mãi: nó bằng phần trọng số ở khoảng $P = 53\,000$. Với prompt vài nghìn token, bỏ nó sai vài phần trăm; với tài liệu 32K, sai hơn một phần ba.

:::question prefill-seconds

## Decode: đọc là chính

Một bước decode của $B$ chuỗi có $x = r = B$. Attention làm 4 FLOP cho mỗi byte cache, xa dưới $R$, nên phần attention luôn là thời gian đọc:

$$t_\text{step} \;\ge\; \max\!\left(\frac{2 (N_\text{body} + Vd)\, B}{F},\ \frac{S}{W}\right) + \frac{\kappa \sum_i n_i}{W}.$$

Ví dụ: 32 chuỗi, mỗi chuỗi 8 192 token, H100. Trọng số: tính mất $32 \cdot 15{,}2$ µs $= 0{,}49$ ms, đọc mất 4,48 ms, lấy 4,48. Cache: $32 \cdot 8\,192 \cdot 131\,072$ byte = 34,4 GB, mất 10,3 ms. Tổng 14,7 ms, tức nhiều nhất 2 171 token/s cho cả batch và 68 token/s cho mỗi người dùng.

Đó là câu trả lời cho tải ở đầu bài. Prefill một prompt 8 192 token mất ít nhất 133 ms, cả 32 prompt mất ít nhất 4,3 giây; sau đó mỗi token cách nhau ít nhất 14,7 ms. Còn mua card mới thì con số nào đổi, mục "Đổi một thứ" ở dưới trả lời.

Token/s tối đa của cả batch, mọi chuỗi có $n$ token:

| | $B = 1$ | 8 | 64 | 256 | 296 | 512 |
|---|---|---|---|---|---|---|
| H100, $n = 512$ | 222 | 1 724 | 11 106 | 26 642 | 28 408 | 28 408 |
| H100, $n = 2\,048$ | 219 | 1 562 | 6 661 | 10 243 | 10 493 | 10 493 |
| H100, $n = 8\,192$ | 208 | 1 136 | 2 561 | 2 958 | 2 979 | 2 979 |

Hàng nào cũng bắt đầu gần như nhau, vì ở $B = 1$ thời gian là để đọc trọng số. Rồi chúng tách xa nhau, và đều **dừng tăng** ở cùng một $B$.

:::question decode-bound-5060ti

## Batch tới hạn và ngữ cảnh tới hạn

**Batch tới hạn** $B^*$ là batch nhỏ nhất mà phần trọng số bị giới hạn bởi tính toán. Đặt hai vế của $\max$ bằng nhau, với $S = b(N_\text{body} + Vd)$, số tham số triệt tiêu:

$$B^* = \frac{b F}{2 W} = \frac{b}{2} R.$$

Ở BF16 đó chính là $R$: 296 trên H100 (làm tròn lên từ 295,4), 106 trên RTX 5060 Ti, **bất kể mô hình và bất kể ngữ cảnh**. Trọng số 4 bit có $b = 0{,}5$, nên $B^*$ còn một phần tư: trọng số nhỏ hơn thì đọc xong sớm hơn.

:::question critical-batch

Khi $B \ge B^*$ và mọi chuỗi dài $n$, cả hai phần đều tỉ lệ với $B$, nên token/s không phụ thuộc $B$ nữa:

$$\text{token/s} \;\le\; \frac{1}{\dfrac{2(N_\text{body} + Vd)}{F} + \dfrac{\kappa n}{W}}.$$

Mẫu số là chi phí **không chia được** cho ai của một token: 15,2 µs để tính nó, và $n \cdot 0{,}0391$ µs để đọc cache của chính chuỗi nó. Trọng số thì chia được, và ở $B^*$ đã chia hết mức. Tăng batch quá $B^*$ chỉ làm mỗi người dùng chờ lâu hơn mà không được thêm token nào.

Hai chi phí đó bằng nhau ở **ngữ cảnh tới hạn**

$$n^* = \frac{2 (N_\text{body} + Vd)}{R\, \kappa}.$$

Với 8B: 388 token trên H100, 1 082 token trên RTX 5060 Ti (dạng làm tròn $2N$ cho 415 và 1 158). Ngữ cảnh dài hơn $n^*$ thì ngay cả ở batch vô hạn, phần lớn thời gian decode là đọc cache. Cần đọc đúng ý nghĩa của $n^*$: nó **không** nói rằng vượt qua đó thì phép nhân trọng số không bao giờ bị giới hạn bởi tính toán. $B^*$ không đổi theo $n$. Nó nói rằng từ đó trở đi, giảm $\kappa$ hoặc tăng $W$ đáng giá hơn tăng $F$.

388 token là rất ngắn. Hầu như mọi tải hội thoại thật nằm ở phía bên kia, và đó là lý do các kiến trúc mới dồn sức vào $\kappa$: GQA, MLA, cửa sổ trượt, và quantization (lượng tử hóa) cho cache (mục 21.1, bài 3).

:::question critical-context

## Bộ nhớ thường chặn trước

Các batch lớn trong bảng chỉ có thật nếu cache của chúng vừa VRAM. Số chuỗi tối đa là phần còn trống sau **toàn bộ** trọng số (kể cả embedding, vì nó vẫn chiếm chỗ) và phần dự trữ cho activation, chia cho cache của một chuỗi. H100 có 85,5 GB, trừ 16,1 GB trọng số và 2 GiB dự trữ còn 67,3 GB:

| Token mỗi chuỗi | Cache mỗi chuỗi | Số chuỗi vừa | So với $B^* = 296$ |
|---|---|---|---|
| 512 | 67 MB | 1 003 | tính toán chặn trước |
| 1 024 | 134 MB | 501 | tính toán chặn trước |
| 2 048 | 268 MB | 250 | bộ nhớ chặn trước |
| 8 192 | 1,07 GB | 62 | bộ nhớ chặn trước |

Từ khoảng 1 700 token trở lên, H100 hết chỗ trước khi hết khả năng tính. Kết hợp với bảng trên: ở 8K, 62 chuỗi cho khoảng 2 500 token/s, và các tensor core chỉ bận khoảng 5 % thời gian đó. Đó không phải lỗi của engine. Trên RTX 5060 Ti, 8B ở BF16 chiếm 16,1 trong 17,1 GB, gần như không còn chỗ cho cache; muốn chạy nó ở đó phải quantize trọng số (mục 21.1).

**Còn để trọng số ở RAM của máy thì sao?** Thay $W$ của phần trọng số bằng băng thông PCIe. Với card này là 15,75 GB/s trên giấy (mục 13.1, bài 2), nên đọc 15,0 GB cho mỗi bước mất 953 ms thay vì 33,5. Mô hình chạy được, ở khoảng một token mỗi giây; chỉ batch rất lớn hoặc prefill dài mới chia nhỏ được chi phí đó.

:::question which-limit-first

## Đo rồi so

Để có chỗ cho cache lớn, ta đo một mô hình có đúng hình dạng các lớp của Llama 3 8B nhưng chỉ **16 lớp**, trọng số ngẫu nhiên, trên RTX 5060 Ti: $S = 8{,}03$ GB, $\kappa = 65\,536$. PyTorch 2.16 eager, `scaled_dot_product_attention`, 15 bước làm nóng, trung vị của 25 bước (10 với prefill), rồi trung vị của ba lần chạy; ba lần khác nhau dưới 3 %. Hai cột cận: **gộp** cộng mọi FLOP và mọi byte trước khi lấy $\max$, **từng phần** là công thức của bài.

| Bước | Đo (ms) | Cận gộp | Đo / gộp | Cận từng phần | Đo / từng phần |
|---|---|---|---|---|---|
| Decode $B = 1$, $n = 128$ | 20,5 | 17,9 | 1,14 | 17,9 | 1,14 |
| $B = 16$, $n = 128$ | 21,5 | 18,2 | 1,18 | 18,2 | 1,18 |
| $B = 16$, $n = 2\,048$ | 28,0 | 22,7 | 1,23 | 22,7 | 1,23 |
| $B = 32$, $n = 2\,048$ | 35,9 | 27,5 | 1,31 | 27,5 | 1,31 |
| $B = 64$, $n = 128$ | 24,1 | 19,1 | 1,26 | 19,1 | 1,26 |
| $B = 64$, $n = 1\,024$ | 35,5 | 27,5 | 1,29 | 27,5 | 1,29 |
| $B = 96$, $n = 128$ | 28,3 | 19,7 | 1,43 | 19,7 | 1,43 |
| $B = 128$, $n = 128$ | 30,1 | 21,8 | 1,38 | 24,1 | 1,25 |
| $B = 128$, $n = 512$ | 39,5 | 27,5 | 1,44 | 31,3 | 1,26 |
| $B = 256$, $n = 128$ | 57,4 | 43,6 | 1,32 | 48,2 | 1,19 |
| $B = 256$, $n = 256$ | 63,6 | 43,7 | 1,45 | 53,0 | 1,20 |
| Prefill $P = 128$ | 24,6 | 18,9 | 1,30 | 18,9 | 1,30 |
| $P = 512$ | 84,5 | 76,1 | 1,11 | 76,1 | 1,11 |
| $P = 2\,048$ | 331 | 313 | 1,06 | 313 | 1,06 |
| $P = 8\,192$ | 1 472 | 1 392 | 1,06 | 1 392 | 1,06 |

Dưới $B^* = 106$ hai cận trùng nhau. Trên đó chúng tách ra, và cận gộp hụt nặng đúng ở những dòng có cả tính nặng lẫn cache lớn: dòng $B = 256$, $n = 256$ từ 1,45 xuống còn 1,20. Phép đo ủng hộ phép cộng: trong lúc một kernel attention đọc cache, không kernel nào khác tranh thủ tính hộ phép nhân trọng số.

Còn lại một dòng khác thường, $B = 96$, tỉ số 1,43 ở cả hai cách. Bài 2 đã gặp nó: thời gian nhân tăng theo bậc 64 hàng, nên 96 hàng tốn gần bằng 128. Thay phần trọng số bằng của 128 hàng, 21,7 ms, cận là 23,5 và tỉ số còn 1,20, ngang các dòng bên cạnh. Mục 17.1, bài 1 đo cầu thang này trên một mô hình khác. Trên card và thư viện này, khi chọn batch gần $B^*$ hãy chọn **bội của 64**; ở nơi khác thì phải đo lại, vì ta chưa biết nguyên nhân của bậc.

Các dòng khác cho tỉ số 1,14–1,31 khi decode và chỉ 1,06 với prefill dài. Prefill dài có gần cùng số kernel, nhưng mỗi kernel dài và chạy gần đỉnh.

Decode thì đọc bộ nhớ, và không byte nào được đọc ở đúng $W$. Trọng số đạt khoảng 90 % (bài 2), cache kém hơn. Hai dòng $B = 16$ chỉ khác nhau ở cache. Từ $n = 128$ lên 2 048, mỗi bước đọc thêm $16 \cdot 1\,920 \cdot 65\,536$ byte = 2,01 GB và dài thêm $28{,}0 - 21{,}5 = 6{,}5$ ms: 311 GB/s, 69 % của $W$. Làm tương tự với $B$ = 64, 128, 256 được 74–77 %. Vì vậy, dưới $B^*$ và trừ dòng $B = 96$, hai dòng đọc nhiều cache nhất cũng xa cận nhất (1,31 và 1,29). Vì sao kernel attention đọc chậm hơn thì phép đo này không cho biết.

**Một cái bẫy đã thật sự xảy ra.** Trong các lần đo đầu tiên, một số bước mất 40 ms thay vì 21, gần đúng gấp đôi, thoạt nhìn không theo quy luật nào. Phép thử: để GPU nghỉ một lúc, rồi đo từng bước ($B = 4$, $n = 256$, cận 18,1 ms) và đọc xung nhịp.

| Nghỉ trước đó | Xung bộ nhớ khi bắt đầu | Xung SM khi bắt đầu | Bước đầu tiên | Trung vị 60 bước |
|---|---|---|---|---|
| tới 2 giây | 13 801 MHz | khoảng 2 750 MHz | 21–30 ms | 21–22 ms |
| 5 giây | 7 001 MHz | 270 MHz | 40,1 ms (bốn bước đầu 39–41) | 22 ms |
| 10 giây | 405 MHz | 190 MHz | 144 và 203 ms (hai lần thử) | 21–22 ms |

Card hạ cả hai xung khi rảnh và cần một lúc để lên lại. Sau 5 giây, xung bộ nhớ còn một nửa, tức nửa băng thông: cận 18,1 ms thành 36,1, và 40,1 ms đo được là 1,11 lần số đó. Xung SM thấp hơn mười lần nhưng phép tính ở $B = 4$ rất ít, khoảng 6,5 ms ở 270 MHz, nên theo mô hình, bộ nhớ vẫn là thứ chặn. Nửa xung bộ nhớ đủ để giải thích con số; phép thử đổi cả hai xung cùng lúc nên chưa tách riêng được từng cái.

Với hệ thống phục vụ, hệ quả là request đầu tiên sau một lúc vắng khách chậm hơn hẳn; với phép đo, hệ quả là làm nóng **ngay trước** khi đo.

## Đổi một thứ, cái gì đổi theo?

Giá trị thật của công thức là trả lời "nếu…". Cận trên H100 với 8B, mọi chuỗi 512 token, ms mỗi bước:

| Thay đổi | $B = 1$ | $B = 64$ | $B = 512$ | Prefill 2 048 | $B^*$ | $n^*$ |
|---|---|---|---|---|---|---|
| Gốc | 4,50 | 5,76 | 18,0 | 30,0 | 296 | 388 |
| Trọng số 1 byte | 2,26 | 3,52 | 18,0 | 30,0 | 148 | 388 |
| Cache 1 byte | 4,49 | 5,12 | 12,9 | 30,0 | 296 | 775 |
| MHA thay GQA (cache gấp 4, thêm 0,81 tỉ trọng số K và V) | 5,04 | 10,1 | 49,6 | 33,3 | 296 | 107 |
| $F$ gấp đôi | 4,50 | 5,76 | 14,7 | 15,0 | 591 | 194 |
| $W$ gấp đôi | 2,25 | 2,88 | 12,9 | 30,0 | 148 | 775 |

Dòng "trọng số 1 byte" giả sử phép nhân vẫn chạy ở BF16 sau khi giải nén. Đọc theo cột: một người dùng duy nhất chỉ hưởng lợi từ trọng số nhỏ hơn hoặc bộ nhớ nhanh hơn. Batch lớn hưởng lợi từ cache nhỏ hơn. Prefill chỉ quan tâm tới $F$. Không có thay đổi nào giúp cả ba, và đó là một lý do để chạy prefill và decode trên những máy khác nhau (mục 22.1, bài 2).

Cũng từ bảng này thấy vì sao quảng cáo "GPU mới nhanh gấp ba" không cho biết decode nhanh gấp mấy: phải hỏi $W$ tăng bao nhiêu.

:::question what-helps-decode

:::question change-to-effect

## Bài tập

`llm_estimator.py` có sẵn các dataclass và config của Llama 3 8B, H100 và RTX 5060 Ti. Phần cần viết:

- `read_params`, `kv_bytes_per_token`, `decode_work`, `prefill_work`: đếm FLOP và byte, với embedding dùng chung hay riêng.
- `step_bound`: cận của hai phần, tổng của chúng là cận của bước.
- `critical_batch`, `critical_context`, `decode_rate`, `max_sequences`: các ngưỡng của bài.
- `generation_bound`: một lần sinh gồm một prefill và $T - 1$ bước decode với cache dài dần. `ttft_s` (time to first token) là thời gian tới token đầu tiên, `tpot_s` (time per output token) là khoảng cách trung bình giữa hai token; mục 17.1, bài 2 định nghĩa đầy đủ.

Test kiểm tra số đếm tính tay trên một mô hình nhỏ và các con số của Llama 3 8B trong bài, embedding dùng chung và riêng, batch tới hạn so với định nghĩa của nó, token/s ngừng tăng từ batch tới hạn khi mọi chuỗi dài bằng nhau, số chuỗi vừa bộ nhớ kể cả khi không chuỗi nào vừa, và `generation_bound` so với phép cộng từng bước.

:::exercise llm-estimator

## Tóm tắt

- Cận của một bước là tổng hai phần: nhân trọng số ($\max$ của tính và đọc) và attention (khi decode là đọc cache). Cộng từng phần sát phép đo hơn gộp chung khi batch lớn.
- Để gọi là cận dưới phải đếm đúng: embedding chỉ được tra, prefill chỉ tính logits ở vị trí cuối. $2N$ và 16 GB là ước lượng.
- $B^* = bR/2$ không phụ thuộc mô hình hay ngữ cảnh; từ đó token/s ngừng tăng. $n^*$ là nơi đọc cache của một chuỗi tốn bằng tính token của nó: 388 token với 8B trên H100.
- Với ngữ cảnh vài nghìn token, VRAM thường hết trước khi tới $B^*$.
- Đo được 1,06–1,31 lần cận, trừ dòng $B = 96$ ngay dưới điểm gãy. Mục 17.1, bài 1 biến khoảng cách đó thành ba hằng số; bài 4 tìm xem nó nằm ở đâu.
