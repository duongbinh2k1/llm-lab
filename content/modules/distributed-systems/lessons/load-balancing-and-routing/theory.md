# Chia tải bằng số liệu đã cũ

Mục 19.1, bài 4 cho một công thức chọn máy: số token đang chờ cộng số token chưa có trong cache. Router thật nhận hai số đó theo nhịp, nên con số nó cầm mô tả quá khứ. Vậy chọn máy thế nào từ những con số biết chắc là cũ? Và khi một máy hỏng, làm sao cứu request mà không làm hỏng nốt các máy còn lại?

## Hai lựa chọn

Bắt đầu với $M$ máy như nhau và không có tiền tố chung. Gửi ngẫu nhiên thì không cần số liệu nào, nhưng luôn có máy xui xẻo. Nếu gửi tới **máy ngắn nhất**, tức máy đang có ít request nhất (luật "ít việc nhất" của mục 19.1, bài 4), thì phải hỏi cả $M$ máy. Ở giữa là một mẹo rẻ: rút **hai** máy ngẫu nhiên, hỏi hai máy ấy, gửi tới máy ngắn hơn.

Mô hình: request đến theo quá trình Poisson, mỗi máy làm từng request một, thời gian phục vụ có phân phối mũ với trung bình 1, và mỗi máy nhận trung bình $\rho < 1$ request trong một đơn vị thời gian. Gọi $s_i$ là tỉ lệ máy có **ít nhất** $i$ request, $s_0 = 1$. Mỗi request rút $d$ máy.

Một request làm $s_i$ tăng khi máy ngắn nhất trong $d$ máy rút được có đúng $i - 1$ request. Xác suất cả $d$ máy có ít nhất $i-1$ là $s_{i-1}^d$, trừ đi trường hợp cả $d$ có ít nhất $i$. Còn $s_i$ giảm khi một máy có đúng $i$ request làm xong một cái:

$$\frac{\mathrm{d}s_i}{\mathrm{d}t} = \rho\,(s_{i-1}^d - s_i^d) - (s_i - s_{i+1})$$

Ở trạng thái ổn định vế phải bằng 0. Cộng các phương trình từ $i$ trở lên, mọi số hạng ở giữa triệt tiêu, còn lại $s_i = \rho\, s_{i-1}^d$. Thế dần từ $s_0 = 1$:

$$s_i = \rho^{\,1 + d + d^2 + \dots + d^{i-1}}$$

Với $d = 1$, số mũ là $i$: đuôi giảm theo cấp số nhân. Với $d = 2$, số mũ là $2^i - 1$: 1, 3, 7, 15, 31. Ở $\rho = 0{,}9$, tỉ lệ máy có từ năm request trở lên là $0{,}9^5 = 59\ \%$ với một lựa chọn, và $0{,}9^{31} = 3{,}8\ \%$ với hai.

Số request trung bình ở một máy là $s_1 + s_2 + \dots$; chia cho $\rho$ theo định luật Little (mục 17.1, bài 2) thì được thời gian trung bình ở trong hệ thống: 10 đơn vị với một lựa chọn, 2,6 với hai, 2,0 với ba. Bước nhảy nằm ở chỗ từ một lên hai (Mitzenmacher, 2001), nên luật này mang tên **power of two choices**.

Ba chỗ mô hình khác thực tế. Phương trình đúng ở giới hạn $M$ lớn. Thời gian phục vụ thật không theo phân phối mũ: đều nhau hơn thì đuôi nhẹ hơn, chênh nhau hơn thì nặng hơn. Và engine chạy nhiều request cùng lúc, nên lợi ích nhỏ hơn khi cụm còn dư sức: trong mô phỏng ở phần sau, với số liệu tức thời, hai lựa chọn chỉ đưa p99 của TTFT từ 172 xuống 155 ms ở tải 80 %, nhưng từ 502 (210–1 371) xuống 177 ms ở tải 94 %.

:::question two-choice-tail

## Khi số liệu cũ, máy tốt nhất là cái bẫy

Tám máy, 170 request/s, báo cáo tải mỗi giây một lần. Theo báo cáo vừa tới, máy số 3 ngắn nhất. Router tin điều đó suốt một giây, và gửi cả 170 request tới nó. Báo cáo sau cho thấy hàng đợi của máy số 3 dài khủng khiếp, và cả đàn chuyển sang máy số 5. Đây là **hiệu ứng bầy đàn** (herd effect): số liệu không sai lúc đo, nhưng chính quyết định dựa trên nó làm nó sai.

Con số đáng nhớ là số request giữa hai báo cáo, $\lambda \Delta$, với $\lambda$ là tốc độ request và $\Delta$ là nhịp báo cáo. Khi nó nhỏ so với $M$, số liệu gần như mới. Ở đây $\lambda\Delta = 170$, còn $M = 8$.

Có hai cách chữa. Một là **bớt tin**: với hai lựa chọn, máy ngắn nhất chỉ nhận $2/M$ số request, vì đó là xác suất nó được rút. Hai là **sửa số liệu**: router biết mình đã gửi gì kể từ báo cáo, nên cộng thêm vào:

$$\text{ước lượng}_j = \text{báo cáo}_j + (\text{những gì router này đã gửi tới } j \text{ sau báo cáo})$$

Khi báo cáo mới tới, phần đã nằm trong đó phải bỏ ra, nếu không sẽ đếm hai lần. Mốc bỏ là lúc router **hỏi** báo cáo, theo đồng hồ của chính router, vì giờ của hai máy không so được với nhau (bài 1).

Mô phỏng tình huống ấy với Llama 3 8B trên tám H100; 170 request/s là 80 % sức cụm. Prompt trung vị 500 token, câu trả lời 200, tải đo bằng số request đang ở mỗi máy. Mỗi bước tính theo mô hình của mục 17.1, bài 1, với ba hằng số **giả định**: phần cố định $t_0$ = 2 ms, tỉ lệ đạt được của tốc độ tính $\eta_F$ = 0,7 và của băng thông bộ nhớ $\eta_W$ = 0,8.

Các bảng được chạy lại ở bốn góc $\eta_F \in \{0{,}5; 0{,}9\}$, $\eta_W \in \{0{,}6; 0{,}9\}$: năm bộ hằng số tất cả. Ô là p99 của TTFT (ms), trung bình năm seed:

| Luật | $\Delta$ = 0,05 s | 0,25 s | 1 s | 5 s |
|---|---|---|---|---|
| ngắn nhất theo báo cáo | 322 | 906 | 2 710 | 22 800 |
| hai lựa chọn | 175 | 225 | 271 | 303 |
| ngắn nhất, cộng phần tự gửi | 145 | 165 | 182 | 150 |
| như trên, tám router | 274 | 774 | 2 320 | 11 800 |
| hai lựa chọn, cộng phần tự gửi, tám router | 170 | 217 | 261 | 311 |
| ngẫu nhiên | 172 (160–191) | 172 | 172 | 172 |
| lần lượt | 115 (111–124) | 115 | 115 | 115 |

- **Tin hẳn vào báo cáo cũ là tệ nhất.** "Ngắn nhất theo báo cáo" thua cả gửi ngẫu nhiên ngay từ nhịp 50 ms. (Trừ góc $\eta_F = 0{,}5$, $\eta_W = 0{,}6$, nơi 170 request/s đã quá sức cụm: ở đó nó thắng khi $\Delta$ = 50 ms và thua khi $\Delta$ = 1 s.)
- **Hai lựa chọn xấu đi từ từ, nhưng cũng không thắng ngẫu nhiên ở đây.** Nhịp 50 ms thì ngang nhau, từ 0,25 s thì thua. Ba góc chưa quá tải cũng vậy khi $\Delta$ = 1 s. Mitzenmacher (2000) thấy cùng điều đó khi số liệu đủ cũ.
- **Tự đếm sửa được gần hết, nếu router thấy mọi request.** Chia cho tám router thì mỗi router chỉ biết một phần tám, và cả tám cùng đổ về một máy.
- **Chia lần lượt thắng cả bảng** (trừ góc quá tải), vì mọi máy như nhau.

Vậy cần số liệu để làm gì? Hãy đổi tình huống (p99 của TTFT, ms):

| Tình huống | ngẫu nhiên | lần lượt | hai lựa chọn, $\Delta$ = 1 s | $\Delta$ = 5 s |
|---|---|---|---|---|
| như trên | 172 | 115 | 271 | 303 |
| 200 request/s (94 % sức cụm, chỉ bộ hằng số chính) | 502 (210–1 371) | 142 | 386 | 1 652 (977–2 223) |
| 170 request/s, một máy chậm gấp đôi | 24 700 | 24 600 | 411 | 1 396 (643–1 864) |

Cụm gần đầy thì chia lần lượt vẫn thắng, và khi $\Delta$ = 5 s hai lựa chọn thua cả ngẫu nhiên. Nhưng hai luật không nhìn tải gửi cho máy chậm một phần tám, nhiều hơn sức nó; ở đó hai lựa chọn hơn hẳn, với cả năm bộ hằng số, dù số liệu cũ một giây. Đó là bảo hiểm cho ngày một máy chậm đi, với giá khoảng 100 ms p99 so với ngẫu nhiên vào ngày thường.

Đo tải bằng gì? Số request đang ở máy dễ đếm nhưng coi mọi request như nhau. Token chờ prefill dự đoán TTFT tốt hơn, vì đó là thứ phải làm trước token đầu tiên; nhưng nó bỏ sót các chuỗi đang decode, thứ kéo dài mỗi bước (mục 19.1, bài 4). Mức đầy KV cache báo trước việc thu hồi (mục 19.1, bài 2). Mức sử dụng GPU thì vô dụng: engine lúc nào có việc cũng gần 100 % (mục 14, bài 4).

Hai hệ thống thật: router của vLLM (vllm-project/router v0.1.18.1), với luật mặc định `cache_aware`, không hỏi engine mà đếm request đang chạy **do chính nó** gửi; luật `power_of_two` của nó hỏi engine theo nhịp rồi cộng số tự đếm. Gateway API Inference Extension v1.0.0 đọc số request chờ và mức đầy KV cache từ engine, mặc định mỗi 50 ms.

:::question herd-trace

## Tiền tố và cân bằng

Với tiền tố chung, router phải đoán thêm máy nào đang giữ tiền tố nào. Cách không cần số liệu là **rendezvous hashing**: tính hash của cặp (tiền tố, máy) cho từng máy, chọn máy có hash lớn nhất. Mọi router tính ra cùng câu trả lời. Khi một máy rời đi, chỉ những tiền tố mà nó thắng phải dời; với các tiền tố khác, máy thắng vẫn còn đó. Với "hash chia lấy dư cho $M$", đổi $M$ từ 8 thành 7 làm phần lớn tiền tố đổi máy.

Hash không biết tải, nên tiền tố nóng làm nóng một máy. Luật tổng chi phí của mục 19.1 cân được hai phía, và cũng cần sửa số liệu: đã gửi một prompt mang tiền tố X tới máy $j$ thì coi như $j$ sắp có X, kể cả khi báo cáo chưa ghi. Báo cáo cũng phải kể cả tiền tố của những prompt còn đang chờ ở máy.

Mô phỏng cùng kiểu tải với mục 19.1 (bốn máy, 24 tiền tố dài 6 000 token, mỗi máy giữ 8, 40 request/s; chuỗi request khác):

| Luật | Trúng tiền tố | TTFT p99 (s) |
|---|---|---|
| rendezvous hashing | 96 % | 21,8 (0,2–45,8) |
| tổng chi phí, số liệu tức thời | 99 % | 0,16 |
| chỉ theo báo cáo, $\Delta$ = 1 s | 91 % (64–98) | 2,6 (0,4–10,2) |
| chỉ theo báo cáo, $\Delta$ = 5 s | 67 % | 21,2 (18,8–22,7) |
| cộng phần tự gửi, $\Delta$ = 5 s | 99 % | 0,25 (0,15–0,61) |
| như trên, tám router, $\Delta$ = 1 s | 97 % | 0,30 (0,16–0,44) |
| như trên, tám router, $\Delta$ = 5 s | 71 % | 13,8 (5,0–19,6) |

Số liệu cũ ở đây phải trả giá hai lần: đoán sai không chỉ dồn hàng mà còn làm máy khác tính lại 6 000 token và đuổi tiền tố đang dùng. Một router tự đếm đứng vững ở mọi góc (p99 trung bình dưới 1,5 s). Tám router thì không: ở hai góc có $\eta_F = 0{,}5$, $\Delta$ = 1 s đã làm một số seed sụp, p99 trung bình 9 và 17 s. Muốn nhiều router, hãy giảm $\Delta$, hoặc cho request cùng tiền tố đi qua cùng một router.

:::question prefix-owner

## Máy còn sống không

Im lặng không phân biệt được chết với chậm (bài 1), nên router dùng một ngưỡng. **Kiểm tra sức khỏe** (health check) mỗi $h$ giây, chờ tối đa $w$ giây, loại máy sau $k$ lần hỏng **liên tiếp**. Nếu máy chết ngay sau một lần kiểm tra tốt, lần hỏng thứ $k$ được gửi sau $kh$ giây, nên

$$t_\text{phát hiện} \le k h + w$$

Mặc định của router vLLM ở bản trên là $h = 60$, $k = 3$, $w = 5$: tới 185 giây. Một máy treo mà không báo lỗi, nhận 20 request/s, nuốt 3 700 request trong lúc ấy. (Máy trả lỗi thì bị một bộ ngắt riêng loại sau 10 request hỏng liên tiếp.) Kiểm tra dày hơn thì dễ loại nhầm một máy chỉ đang bận. Mà loại nhầm có đà riêng: tải dồn sang máy còn lại, chúng chậm đi, trượt kiểm tra, và bị loại tiếp. Hai điều chỉnh:

- **Đếm cả request thật.** Request hỏng là tín hiệu sớm hơn mọi lần kiểm tra. Nó còn chặn một bẫy: máy hỏng trả lỗi trong 2 ms luôn có hàng đợi ngắn nhất, nên hút hết tải về mình. Riêng 503 "đang bận" (mục 25.1, bài 1) chứng tỏ máy còn sống, nên đừng đếm là hỏng.
- **Quay lại chậm hơn rời đi.** Đòi nhiều lần tốt liên tiếp, để máy chập chờn không vào ra liên tục.

Quá nửa số máy cùng "chết" thì hoặc chúng chết thật, hoặc phép kiểm tra hỏng, và router không phân biệt được. **Mở khi nghi ngờ** (fail open) là gửi như thể mọi máy còn sống: một lần **đánh cược** rằng phép kiểm tra sai. Mô phỏng tám máy, năm máy bị báo chết (chết thật thì trả lỗi ngay), thử lại có ngân sách, mỗi máy tối đa 30 request chờ. Ô là phần trăm request có token đầu trong 2 s, ở tải 30, 50 và 75 % sức cụm đủ tám máy:

| Luật | năm máy chết thật | phép kiểm tra sai |
|---|---|---|
| tin phép kiểm tra | 100, 80, 54 | 100, 80, 54 |
| mở | 42, 42, 42 | 100, 100, 100 |

Thua cược thì mất nhiều: năm phần tám số request rơi vào máy chết. Ở tải 30 %, ba máy còn lại đủ sức, nên mở chỉ có thể làm hại. Ở tải 75 %, mở có lợi khi khả năng phép kiểm tra sai vượt $(54 - 42)/(100 - 42) = 21\ \%$; ở tải 50 % phải vượt 66 %. Vậy chỉ mở khi số máy còn lại không gánh nổi tải (`min_share` của bài tập là ngưỡng ấy), và mỗi lần mở phải kèm một báo động.

:::question detection-time

## Thử lại, và cái bẫy tự nuôi mình

Một request hỏng, gửi lại máy khác. Với từng request thì hợp lý; với cả hệ thống, đó là tải thêm đúng lúc hệ thống yếu nhất.

Cho mỗi request tối đa $g$ lần gửi. Khi mọi lần đều hỏng, tải gửi đi là $g\rho$, với $\rho$ là tải thật so với sức cụm. Nếu $g\rho > 1$ thì cụm quá tải **chỉ vì** thử lại, và vì quá tải nên mọi lần đều hỏng. Nguyên nhân ban đầu đã hết mà hệ thống không tự về. Huang và cộng sự (OSDI 2022) gọi đây là **lỗi siêu bền** (metastable failure), và thấy thử lại góp phần trong hơn nửa số sự cố họ khảo sát.

Mô phỏng: bốn máy, tải bằng 75 % sức cụm, từ giây 20 tới 30 tải tăng 2,5 lần rồi trở về. Client bỏ một lần gửi khi quá 2 s chưa có token đầu, chờ một khoảng ngẫu nhiên rồi gửi lại; trừ dòng "hủy", máy vẫn làm tiếp phần đã bị bỏ. Ô là phần trăm request được phục vụ kịp:

| Chính sách | trong 10 s quá tải | 30 s sau đó | từ giây 90 | số lần gửi mỗi request |
|---|---|---|---|---|
| không thử lại | 57 | 53 (39–62) | 100 | 1 |
| tối đa 3 lần | 57 | 0 | **0** | 2,65 |
| 3 lần, ngân sách 10 % | 57 | 15 (2–24) | 100 | 1,02 |
| 3 lần, hủy lần bị bỏ | 67 | 71 (65–79) | 98 (93–100) | 1,40 |
| 3 lần, mỗi máy tối đa 30 request chờ | 77 | 99 | 100 | 1,10 |
| 3 lần, ngân sách và tối đa 30 request chờ | 74 | 100 | 100 | 1,004 |

Dòng thứ hai là điều công thức nói: $3 \times 0{,}75 > 1$, và một phút sau khi tải bình thường, không request nào kịp, ở cả năm bộ hằng số. Hai dòng kế tiếp cũng chưa ổn: ngân sách hồi phục chậm hơn không thử lại, và chỉ hủy thì chưa đủ. Từ giây 90, dòng "hủy" chỉ được 77 % (65–100) ở góc $\eta_F = 0{,}5$, $\eta_W = 0{,}9$, và 55 % (52–60) ở tải 85 % với đợt tăng 2 lần.

**Ngân sách thử lại** cắt vòng lặp ở gốc. Mỗi request **thật sự được gửi** nộp $r$ vào quỹ ở lần đầu, mỗi lần thử lại rút 1, quỹ có trần. Request bị từ chối ở router thì không nộp. Về lâu dài số lần thử lại không quá $r$ lần số request, nên tải tối đa là $(1 + r)\rho$ thay vì $g\rho$. Với $r = 0{,}1$, cụm chạy ở 75 % vẫn tự hồi phục.

Khi một máy lẻ hỏng, quỹ cứu được mọi request chừng nào phần tải của máy ấy không quá $r$: một trong mười hai máy là 8 %, còn một trong tám là 12,5 %, và quỹ cạn dần cho tới khi máy bị loại. Khi cả cụm hỏng, quỹ cạn và thử lại tự tắt. Sách SRE của Google dùng cả hai giới hạn: 3 lần mỗi request và 10 % mỗi client.

Ba luật đi kèm. Chờ một khoảng ngẫu nhiên tăng dần trước khi thử lại (mục 10.3, bài 2). Chỉ thử lại ở **một** tầng: ba tầng, mỗi tầng 3 lần, thành 27. Và chỉ thử lại trước khi client nhận token đầu tiên; sau đó, chạy lại từ đầu có thể ra một câu khác (viết tiếp thì phải gửi kèm các token đã phát).

:::question retry-storm

## Gửi hai nơi

**Hedging** không đợi lỗi: quá một hạn mà chưa có token đầu thì gửi thêm một bản tới máy khác, lấy bản nào về trước. Nó cắt phần đuôi do những lần đứng máy ngẫu nhiên gây ra. Đuôi ấy đáng lo khi một việc cần nhiều lời gọi: mỗi lời gọi chậm với xác suất 1 %, độc lập, thì việc cần 100 lời gọi chậm với xác suất $1 - 0{,}99^{100} = 63\ \%$.

Đặt hạn ở p95 thì về lý thuyết chỉ thêm 5 % request. Mô phỏng tám máy, mỗi máy cứ khoảng 30 giây lại đứng 1 giây; TTFT tính bằng ms:

| Tải | Chính sách | p99 | p99,9 | Gửi thêm |
|---|---|---|---|---|
| 50 % | không hedge | 155 | 1 049 | 0 |
| 50 % | sau p95 | 117 | 178 (157–189) | 6,8 % |
| 75 % | không hedge | 177 | 1 065 | 0 |
| 75 % | sau p95 | 7 800 (158–27 800) | 8 300 (227–29 100) | 23 % (9–53) |
| 75 % | sau p95, bỏ bản còn chờ khi bản kia xong | 162 | 344 (218–627) | 9,8 % |
| 75 % | sau p50, không bỏ bản nào | 57 400 | 59 400 | 97 % |

Ở tải 50 %, p99,9 giảm gần sáu lần; giá là 7 % request gửi thêm, và p95 tăng từ 73 lên 83 ms. Ở 75 %, cùng chính sách ấy sụp ở hai trong năm seed: bản gửi thêm làm mọi thứ chậm hơn, nhiều request vượt hạn hơn, sinh thêm bản nữa. Vòng tự nuôi như thử lại, nên chữa cùng một cách: hủy bản thua, và rút từ cùng một ngân sách. Cả năm bộ hằng số cho cùng kết luận.

:::question hedge-choice

## Từ chối sớm và rút máy

**Từ chối sớm** (load shedding). Trong bảng thử lại, giới hạn hàng đợi cứu được nhiều nhất. Request phải chờ quá hạn thì phục vụ cũng vô ích, mà vẫn chiếm chỗ của request còn kịp (mục 19.1, bài 4). Router ước lượng được điều đó khi request tới, và trước mỗi lần thử lại:

$$\text{bây giờ} + \frac{\text{token chờ} + \text{token chưa có trong cache}}{\text{tốc độ hàng đợi rút}} > \text{hạn chót} \;\Rightarrow\; \text{từ chối}$$

Tốc độ này phải đo lúc máy **đầy**. Prefill chạy riêng đạt nhiều nhất $\eta_F F / 2N \approx 43\,000$ token/s ($F = 989{,}5$ TFLOP/s là tốc độ tính của H100, $N = 8 \cdot 10^9$ tham số), nhưng lúc đầy, hàng đợi chỉ rút khi có request xong: khoảng 9 400 token/s với tải của mục 25.1, bài 1. Ở đó 80 000 token là 8,5 giây. Số token chờ là của lúc báo cáo, từ đó máy đã làm bớt; $\Delta$ phải nhỏ so với hạn, nếu không router từ chối oan.

Lời từ chối phải tới ngay và nói rõ là quá tải. Engine từ chối thì router được thử máy khác, trừ vào quỹ; router từ chối thì client khỏi thử lại.

**Rút máy** (draining). Muốn tắt máy để nâng cấp: ngừng gửi request mới, để request đang chạy xong, rồi mới dừng tiến trình. Bước giữa lâu: câu trả lời 4 096 token ở 20 ms mỗi token mất 82 giây. Kubernetes v1.38 mặc định cho 30 giây từ lúc báo dừng tới lúc giết. vLLM 0.35.0 còn gắt hơn: `--shutdown-timeout` mặc định bằng 0, tức hủy ngay mọi request đang chạy. Cả hai phải được chỉnh theo câu trả lời dài nhất ta hứa.

Hãy rút từng máy, và chờ cache của máy vừa thay ấm lại rồi mới rút máy kế tiếp. Cách này không giữ bản cũ nạp sẵn như mục 12.1, bài 2, nên rollback mất thêm một vòng. Tách "đang rút" khỏi "đã chết": máy đang rút không được tính vào tỉ lệ máy hỏng, và khi mở, router vẫn không gửi việc cho nó.

:::question drain-order

## Bài tập

Bạn viết một router trong `router.py`. Thời gian và bộ sinh số ngẫu nhiên là tham số.

- `queue_tail`, `two_choices`: công thức đuôi và luật hai lựa chọn.
- `LoadView`: báo cáo cũ cộng phần tự gửi, luật tổng chi phí.
- `Health`, `RetryBudget`: đếm liên tiếp, mở khi còn quá ít máy, quỹ có trần.
- `Router`: chọn, từ chối, thử lại, rút máy.

Test kiểm tra điểm cân bằng của phương trình $s_i$; báo cáo tới muộn hoặc trùng thời điểm; một trăm request giữa hai báo cáo không được dồn vào một máy; ngưỡng đúng bằng tỉ lệ tối thiểu; và một cụm chết hoàn toàn với 1 000 request chỉ nhận thêm khoảng một trăm lần gửi. Request bị từ chối không nộp quỹ, và quỹ chỉ bị trừ khi có một lần thử lại thật sự được gửi.

:::exercise router

## Tóm tắt

- So hai máy rút ngẫu nhiên làm đuôi hàng đợi giảm từ $\rho^i$ xuống $\rho^{2^i - 1}$ khi số liệu mới. Với số liệu cũ, gửi ngẫu nhiên hay lần lượt thắng nó khi máy như nhau và còn dư sức; nó đáng giá khi có máy chậm.
- Gửi tới máy ngắn nhất theo báo cáo cũ gây bầy đàn. Cộng phần tự gửi chữa được khi router thấy mọi request, kể cả trong công thức chi phí của mục 19.1, bài 4.
- Phát hiện máy chết mất tới $kh + w$ giây. Quá nhiều máy cùng chết thì mở là đánh cược, chỉ đáng khi máy còn lại không gánh nổi tải.
- Thử lại và hedging là tải thêm. Ngân sách giữ tải dưới $(1 + r)\rho$; không có nó, quá tải mười giây có thể kéo dài mãi.
- Từ chối sớm khi không kịp hạn, và rút máy bằng cách ngừng gửi trước, dừng sau.
