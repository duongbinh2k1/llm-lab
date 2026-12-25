# Đóng góp cho mã nguồn mở: từ một lỗi chập chờn tới một bản sửa

Nhiều đóng góp cho NumPy, PyTorch hay vLLM bắt đầu bằng một lỗi người dùng gặp trên máy của họ. Biến nó thành một bản sửa được merge là một quy trình: đo xem lỗi xảy ra thường tới đâu, làm nó xảy ra thường hơn, thu nhỏ trường hợp lỗi, tìm phiên bản đã gây ra nó, viết issue, và mở một pull request mà người review đọc được. Phần khó nhất là khi lỗi **chập chờn** (flaky): cùng một chương trình lúc đúng lúc sai. Bài này đi trọn quy trình trên một lỗi thật đã được sửa.

**Trường hợp.** Issue numpy#29391, mở ngày 16/7/2025: gọi `np.dot` từ nhiều luồng cùng lúc, với đối số thứ hai được chuyển vị, đôi khi trả về kết quả **sai mà không báo lỗi gì**, và các giá trị sai trông như kết quả của một luồng khác. Script kèm theo dừng ở lần lỗi đầu tiên, và lần đó là lần chạy thứ bảy. Người báo lỗi viết rằng mảng $50\,000 \times 3$ không gây lỗi còn $100\,000 \times 3$ thì có, rằng đặt `OPENBLAS_NUM_THREADS` bằng 1 hay 2 thì tránh được, và rằng một khóa (lock) quanh lời gọi là cách tránh tạm thời.

Có hai loại luồng ở đây. **Luồng Python** là các luồng gọi `np.dot`. **Luồng BLAS** là các luồng mà OpenBLAS, thư viện nhân ma trận đóng gói kèm NumPy, dùng bên trong một lời gọi để chia nhỏ phép nhân; `OPENBLAS_NUM_THREADS` đặt số luồng này. Từ đây, "luồng" không nói gì thêm là luồng Python.

Các maintainer (người bảo trì dự án) tìm ra lỗi xuất hiện từ NumPy 2.2.0, rồi khoanh tiếp trong OpenBLAS: bản 0.3.27 tốt, 0.3.28 hỏng, và thủ phạm là OpenBLAS PR #4741, một thay đổi 12 dòng trong một tệp để nhiều lời gọi BLAS chạy cùng lúc. NumPy PR #30049 đóng gói một OpenBLAS đã vá, và bản sửa có trong NumPy 2.3.5.

Ta tái hiện lỗi trên một máy macOS 14.6 arm64, 8 lõi, với các wheel chính thức mang tag `macosx_11_0_arm64` (mục 0.3, bài 2), có OpenBLAS đóng gói kèm; mọi số đếm dưới đây là đo thật trên máy đó. Tag đó quan trọng: trên macOS 14 trở lên, `pip` chọn wheel `macosx_14_0_arm64` nếu có (2.3.1 có); wheel đó dùng Accelerate, và một maintainer viết trong issue rằng nó không cho kết quả sai. Kiểm tra bằng `np.show_config()` trước khi kết luận "máy tôi không bị".

Ký hiệu: $q$ là xác suất một lần thử cho ra lỗi; $r$ là số lần thử một ứng viên; $\varepsilon$ là xác suất sai cho phép.

## Một lỗi chập chờn là một tỉ lệ

Một **lần thử** ở đây là: các luồng chạy cùng lúc, luồng thứ $i$ nhân một mảng $n \times 3$ toàn số $i$ với ma trận đơn vị chuyển vị rồi kiểm tra kết quả; lần thử **lỗi** nếu có luồng nào nhận kết quả sai. Đếm số lần lỗi trong 100 lần thử với NumPy 2.3.1, theo số dòng $n$ và số luồng:

| Số dòng $n$ | 1 luồng | 2 luồng | 4 luồng | 10 luồng |
|---|---|---|---|---|
| 50 000 | 0 | 0 | 0 | 0 |
| 100 000 | 0 | 0 | 2 | 2 |
| 200 000 | 0 | 15 | 48 | 72 |
| 300 000 | 0 | 4 | 48 | 76 |

Với một luồng, không lần nào sai trong 400 lần thử, đúng như chờ đợi ở một lỗi **race** giữa các luồng (mục 1.4, bài 3). Khi không chuyển vị ma trận, lỗi vẫn xảy ra: 0, 9, 40, 74 ở 300 000 dòng, gần như bảng trên; 0, 5, 18, 65 ở 200 000 dòng, ít hơn; 0, 1, 5, 9 ở 100 000 dòng, nhiều hơn. Vậy ở máy này chuyển vị không phải điều kiện cần, dù issue mô tả lỗi gắn với nó. Ngưỡng giữa 50 000 và 100 000 dòng khớp với issue. Lặp lại ô 100 000 dòng, 4 luồng với 300 lần thử cho 6 lần lỗi: $q$ khoảng 2 %.

Điều quan trọng nhất về một lỗi chập chờn là sự **bất đối xứng** giữa hai kết quả. Một lần lỗi là bằng chứng: kết quả sai đã xảy ra, và không lần đạt nào xóa được nó. Một lần đạt thì không chứng minh gì. Sau $r$ lần đạt liên tiếp, tỉ lệ lỗi thật vẫn có thể lớn tới mức

$$q_{\max} = 1 - \varepsilon^{1/r},$$

là tỉ lệ lớn nhất còn cho $r$ lần đạt với xác suất $\varepsilon$. Với $\varepsilon = 0{,}05$ và $r$ lớn, $q_{\max} \approx 3/r$: **quy tắc ba** của mục 3.3, bài 1. Sau 100 lần đạt, chỉ loại được $q > 3$ %: một phiên bản hỏng với $q = 2$ % vẫn đạt cả 100 lần với xác suất $0{,}98^{100} = 13$ %. Ở 100 000 dòng, "đạt 100 trên 100" vì thế không phân biệt được bản tốt với bản hỏng.

:::question asymmetry

## Tăng tỉ lệ lỗi trước khi làm gì khác

Muốn một lỗi có thật bị bỏ sót với xác suất không quá $\varepsilon$ thì cần $(1-q)^r \le \varepsilon$, tức

$$r = \left\lceil \frac{\ln \varepsilon}{\ln(1 - q)} \right\rceil.$$

Công thức giả định các lần thử độc lập và có cùng $q$. Với lỗi race, $q$ phụ thuộc vào cách các luồng xen nhau, nên có thể đổi theo tải của máy: hơn một giờ sau, cùng ô 100 000 dòng, 4 luồng của 2.3.1 cho 0 thay vì 6 trên 300 lần thử, 2.3.4 cho 0 trên 300 với cả 4 lẫn 10 luồng, và ở 300 000 dòng, 10 luồng, 2.3.4 cho 40 thay vì 57 trên 100. Vì vậy đo $q$ ngay trước khi dùng, trong đúng điều kiện của cuộc tìm, và đưa vào công thức một giá trị thấp hơn số đo được.

Với $q = 0{,}02$ và $\varepsilon = 0{,}05$: $r = 149$. Với $q = 0{,}71$ (300 000 dòng, 10 luồng, 213 lỗi trên 300 lần thử): $r = 3$. Mọi bước sau đều chạy chương trình hàng chục tới hàng trăm lần, nên tăng $q$ từ 2 % lên 71 % làm số lần chạy của mỗi bước giảm khoảng 50 lần. Vậy việc đầu tiên là tìm điều kiện làm lỗi xảy ra thường nhất (kích thước lớn hơn, nhiều luồng hơn, tải nặng hơn) trước khi thu nhỏ hay khoanh vùng.

Ở điều kiện mạnh này, các phiên bản tách nhau rõ. Chặn trên của $q$ tính với $\varepsilon = 0{,}05$:

| Phiên bản | Lỗi / lần thử | Kết luận |
|---|---|---|
| NumPy 2.1.3 | 0 / 100 | $q \le 3$ % |
| NumPy 2.2.0 | 65 / 100 | hỏng |
| NumPy 2.3.1 | 213 / 300 | hỏng |
| NumPy 2.3.4 | 57 / 100 | hỏng |
| NumPy 2.3.5 | 0 / 50 | $q \le 6$ % |
| 2.3.1, `OPENBLAS_NUM_THREADS=1` | 0 / 100 | $q \le 3$ % |
| 2.3.1, `OPENBLAS_NUM_THREADS=2` | 0 / 100 | $q \le 3$ % |
| 2.3.1, `OPENBLAS_NUM_THREADS=4` | 15 / 100 | hỏng |

Bảng khớp với những gì issue ghi lại: lỗi bắt đầu ở 2.2.0, biến mất ở 2.3.5, và một hay hai luồng BLAS thì tránh được. Mỗi chữ "hỏng" là một chứng minh; mỗi dòng không có lỗi chỉ là một chặn trên, có ích vì ở điều kiện này các bản hỏng lỗi từ 40 % số lần thử trở lên. Ở 100 000 dòng, nơi 2.3.4 có lúc đạt cả 300 lần, cùng bảng này không kết luận được gì.

:::question repeats

## Thu nhỏ trường hợp lỗi: ddmin

Script dùng để tái hiện thường chứa nhiều thứ không liên quan. Thuật toán **delta debugging** (ddmin) của Zeller và Hildebrandt (2002) bỏ bớt chúng một cách có hệ thống. Trường hợp lỗi là một dãy phần tử (dòng của tệp đầu vào, tham số, bước của script). Bắt đầu với dãy chia làm 2 mảnh. Với dãy hiện tại chia làm $k$ mảnh liền nhau:

1. nếu một mảnh tự nó còn lỗi, giữ mảnh đó và quay về $k = 2$;
2. nếu không, nếu một **phần bù** (mọi thứ trừ một mảnh) còn lỗi, giữ phần bù đó, và $k$ giảm một nhưng không dưới 2;
3. nếu không, gấp đôi $k$, tối đa một phần tử mỗi mảnh; nếu mỗi mảnh đã chỉ còn một phần tử, dừng.

Tính tay với tám phần tử 1–8, khi lỗi cần cả 1 và 4 (viết `134` cho dãy 1, 3, 4). Chia đôi: `1234` lỗi, giữ nó (bước 1). Chia đôi tiếp: `12` và `34` đạt; với hai mảnh, phần bù của mảnh này là mảnh kia, nên gấp đôi (bước 3). Bốn mảnh `1`, `2`, `3`, `4` đều đạt; phần bù `234` đạt, `134` lỗi, giữ nó với $k = 3$ (bước 2). Ba mảnh của nó và phần bù `34` đã thử rồi; phần bù `14` lỗi, giữ nó với $k = 2$. Hai mảnh `1`, `4` đã thử, không chia được nữa: dừng. Kết quả là `14`, sau 10 lần thử không kể dãy ban đầu.

Kết quả của ddmin luôn là **1-tối thiểu** (1-minimal): bỏ thêm bất kỳ một phần tử nào thì không còn lỗi. Đó không phải tối thiểu toàn cục: có thể vẫn tồn tại một trường hợp nhỏ hơn mà ddmin không đi qua. Bài báo chứng minh trường hợp xấu nhất cần $|c|^2 + 3|c|$ lần thử với $|c|$ phần tử, và khi chỉ một phần tử gây lỗi, nhiều nhất $2\log_2|c|$ lần.

Hai điều chỉnh để dùng được ddmin trên một lỗi thật. Thứ nhất, kết quả của mỗi lần thử có **ba** giá trị: đạt, lỗi đang tìm, hoặc **không xác định** khi chương trình hỏng vì lý do khác. Không xác định được coi như "không lỗi". Nếu coi mọi exception là lỗi, ddmin sẽ thu nhỏ về một lỗi khác dễ gây ra hơn, chẳng hạn một script đã mất dòng `import` và ném `NameError`.

Thứ hai, với lỗi chập chờn, mỗi ứng viên được thử tối đa $r$ lần và dừng ở lần lỗi đầu tiên. Nhờ bất đối xứng ở trên, ddmin trên lỗi chập chờn không bao giờ trả về một trường hợp *không* lỗi: mọi dãy được giữ đều đã lỗi ít nhất một lần. Cái giá của một lần bỏ sót chỉ là kết quả còn thừa vài phần tử.

Chạy thật trên NumPy 2.3.1. Script đầy đủ có mười thành phần: bộ sinh số có seed, một phép nhân khởi động, mười luồng, 300 000 dòng, ma trận chuyển vị, ma trận xoay ngẫu nhiên thay cho ma trận đơn vị, ma trận dùng chung giữa các luồng, bản sao liên tục theo thứ tự C, cộng kết quả, và nhân lần thứ hai; thiếu một thành phần thì dùng giá trị mặc định đơn giản (1 000 dòng, 1 luồng). Nó lỗi 64 trên 100 lần.

Mỗi ứng viên được thử tối đa $r = 6$ lần. Một ứng viên còn lỗi với cùng tỉ lệ 0,64 chỉ có xác suất $0{,}36^6 = 0{,}2$ % đạt cả sáu lần và bị bỏ sót. ddmin thử 10 ứng viên kể cả script đầy đủ, tổng cộng 41 lần chạy, và trả về đúng hai thành phần: **mười luồng và 300 000 dòng**. Script rút gọn lỗi 80 trên 100 lần, thường hơn bản đầy đủ. Sáu ứng viên đạt tốn 36 lần chạy; bốn ứng viên lỗi chỉ tốn 5, vì dừng ngay khi lỗi.

:::question ddmin-trace

## Khoanh vùng phiên bản khi phép thử chập chờn

Mục 0.2, bài 3 dùng `git bisect` để tìm commit đầu tiên hỏng bằng tìm kiếm nhị phân, và đòi phép thử phải tất định. Phép thử chập chờn làm nó sai theo một cách cụ thể: một phiên bản hỏng mà tình cờ đạt bị gọi là tốt, và cuộc tìm đi sang nửa sai mà không có cách nào quay lại.

Ví dụ: 34 bản build đánh số từ 0, lỗi vào từ bản 20, $q = 0{,}3$. Cuộc tìm lần lượt xét các bản 16, 24, 20, 18, 19, và chỉ trả lời đúng khi cả hai bản hỏng trên đường đi, 24 và 20, đều lỗi lúc được thử. Thử mỗi bản một lần, xác suất đó là $0{,}3^2 = 9$ %: cuộc tìm sai 91 % số lần. Thử ba lần, mỗi bản hỏng lộ ra với xác suất $1 - 0{,}7^3 = 0{,}66$, cả hai là 43 %, và cuộc tìm vẫn sai 57 % số lần.

Cách sửa là chọn $r$ cho cả cuộc tìm chứ không cho một bước. Với $V$ phiên bản, tìm nhị phân cần tối đa $\lceil \log_2(V - 1) \rceil$ bước (mục 0.2, bài 3, với $V - 2$ phiên bản ở giữa), cộng hai lần kiểm tra hai đầu: bản cũ nhất phải tốt, bản mới nhất phải hỏng.

Nếu mỗi lần kiểm tra sai với xác suất $\varepsilon'$, cả cuộc tìm sai với xác suất không quá tổng của chúng (cận hợp, mục 10.1, bài 2), nên chọn $\varepsilon' = \varepsilon/(\lceil \log_2(V-1) \rceil + 2)$. Với 34 bản build, $\lceil \log_2 33 \rceil = 6$ bước cộng hai đầu, $\varepsilon' = 0{,}05/8$, và $r = 15$ thay cho 9 của một bước đơn lẻ.

$q$ ở đây phải là tỉ lệ thấp nhất trong các bản hỏng, không phải tỉ lệ của bản mới nhất. Chi phí không đều: một bản hỏng thường chỉ tốn khoảng $1/q$ lần chạy vì dừng ở lần lỗi đầu tiên; chỉ bản tốt mới tốn đủ $r$ lần.

Hai điều thực tế. `git bisect skip` (mã 125 ở mục 0.2, bài 3) là kết quả "không xác định" của ddmin: một bản build không biên dịch được không nói gì về lỗi. Và tầng phải khoanh vùng không nhất thiết là repo đang báo lỗi: giữa NumPy 2.1.3 và 2.2.0, OpenBLAS đóng gói kèm cũng đổi, nên các maintainer tìm tiếp trên các bản build của OpenBLAS.

:::question bisect-flaky

## Viết issue

Trước khi viết, tìm trong các issue đang mở và đã đóng của dự án; hướng dẫn đóng góp của vLLM yêu cầu điều đó, và một lỗi đã có người báo thì việc hữu ích là thêm thông tin vào đó. Một issue tốt trả lời được sáu câu hỏi mà người sửa sẽ hỏi:

| Phần | Ví dụ từ trường hợp này |
|---|---|
| Điều xảy ra và điều mong đợi | `np.dot` trả về số sai, không có exception |
| Script nhỏ nhất còn lỗi | mười luồng, 300 000 dòng, ma trận đơn vị |
| Tỉ lệ lỗi và cách đo | 80 trên 100 lần thử với script đó, mỗi lần thử là gì |
| Phiên bản đầu tiên hỏng | 2.1.3 tốt, 2.2.0 hỏng |
| Môi trường | hệ điều hành, CPU và số lõi, phiên bản NumPy, wheel và BLAS (`np.show_config()`) |
| Cách tránh tạm thời | khóa quanh lời gọi, hoặc một hay hai luồng BLAS |

Hai issue thật của vLLM cho thấy giá trị của từng phần. vllm#37732 là một báo cáo đã làm xong phần khó: khoanh 33 commit về một, chỉ ra một ngưỡng rất rõ (khoảng 2 340 token thì chạy, khoảng 2 350 thì không), và cho thấy revert commit đó thì hết lỗi. Bản revert được merge khoảng 70 phút sau khi issue mở, dù trong issue chưa ai xác nhận nguyên nhân: người báo có đưa ra một phân tích (một vùng nhớ làm việc được cấp phát trước bước đo bộ nhớ), nhưng thứ đủ để hành động là phép khoanh vùng.

vllm#54843 báo một cờ bị bỏ qua im lặng khi chạy trên CPU; lỗi chỉ thấy được với đầu vào dựng có chủ đích, còn một script dùng số ngẫu nhiên sẽ đạt và che mất nó.

Những thứ không đưa vào issue: log hàng nghìn dòng thay cho script nhỏ; dữ liệu riêng tư hay khóa API trong tệp cấu hình; và phỏng đoán về nguyên nhân viết như sự thật. Một issue nói "đạt 100 trên 100 lần ở 2.1.3" thay vì "2.1.3 không có lỗi" là đang nói đúng điều đã đo.

:::question issue-parts

## Giấy phép, DCO và CLA

Gửi code cho một dự án cũng là trao cho nó quyền dùng code: dự án cần chắc rằng mình được phân phối code đó dưới giấy phép của mình. Có hai cơ chế.

**DCO** (Developer Certificate of Origin, bản 1.1) là bốn cam kết ngắn: (a) code do mình viết và mình có quyền nộp nó dưới giấy phép mã nguồn mở của dự án; hoặc (b) nó dựa trên code đã có giấy phép tương thích; hoặc (c) nó do một người đã cam kết (a), (b) hay (c) đưa cho mình, và mình không sửa nó; và (d) mình hiểu rằng đóng góp cùng chữ ký sẽ được lưu công khai. Người đóng góp chấp nhận bằng một dòng `Signed-off-by:` trong mỗi commit, thêm bằng `git commit -s`; vLLM yêu cầu dòng này.

**CLA** (Contributor License Agreement) là một thỏa thuận riêng, ký một lần với tổ chức đứng sau dự án, thường trao thêm quyền cho tổ chức đó; hướng dẫn đóng góp của PyTorch nói rằng một bước kiểm tra CLA chạy trên mỗi pull request.

Giấy phép của dự án cũng nói điều gì xảy ra khi không có thỏa thuận riêng. Apache-2.0, điều 5: mọi đóng góp gửi cho dự án được hiểu là theo các điều khoản của chính giấy phép đó, trừ khi người gửi nói rõ khác, và một thỏa thuận riêng đã ký (như CLA) được ưu tiên. NumPy dùng giấy phép BSD và nói các đóng góp nằm dưới giấy phép của dự án.

Hệ quả thực tế: code viết trong giờ làm ở công ty có thể thuộc về công ty, và khi đó cam kết (a) của DCO cần sự cho phép của công ty. Code có trợ giúp của AI cũng có quy định riêng: vLLM yêu cầu nói rõ phần nào có trợ giúp của AI và không nhận các pull request do agent tự làm từ đầu tới cuối.

:::question dco-cla

## Một pull request đọc được

Người review có ít thời gian và không có máy của ta. Hướng dẫn đóng góp của các dự án lớn đều nói:

- **Transformers.** Một PR sửa lỗi phải kèm một script lỗi trên nhánh chính và đạt với bản sửa. Một PR tăng tốc phải có số đo trước và sau trên một khối lượng thực tế, kèm phần cứng; microbenchmark trên đoạn code không nằm trên hot path (phần chiếm phần lớn thời gian chạy) thì không tính. Không mở PR khi đã có PR khác cho cùng việc, và giữ diff nhỏ nhất.
- **NumPy.** Test mới phải lỗi trước bản sửa và đạt sau nó.
- **vLLM.** Tiêu đề có thẻ như `[Bugfix]`, và PR phải có test.

Với lỗi chập chờn, "test lỗi trước bản sửa" cần tính toán. Script rút gọn lỗi ở khoảng 80 % số lần thử, nên một test chạy 5 lần thử phát hiện bản hỏng với xác suất $1 - 0{,}2^5 = 99{,}97$ %. Con số đó chỉ đúng trên máy đã đo: máy CI có thể có ít lõi, tức ít luồng BLAS hơn, và bảng trên cho thấy với hai luồng BLAS bản hỏng đạt cả 100 lần. Vì vậy phải thấy test lỗi trên bản hỏng ở **chính CI của dự án**, rồi tính lại số lần thử từ tỉ lệ ở đó.

Trên bản đã sửa, test đó không được lỗi lần nào; nếu nó lỗi dù hiếm, ta vừa thêm một test chập chờn vào CI của người khác. Mô tả PR nói rõ cả hai số: tỉ lệ phát hiện trên bản hỏng và số lần thử đã đạt trên bản sửa.

Thủ phạm của trường hợp này cũng là một bài học review. OpenBLAS PR #4741 thêm 12 dòng vào một tệp để nhiều lời gọi BLAS chạy cùng lúc thay vì lần lượt: nó nhả khóa trước khi lời gọi chạy. Bằng chứng đi kèm là số đo tốc độ và mức dùng lõi trên một máy 64 lõi. Hơn một năm sau, một maintainer của OpenBLAS giải thích lỗi: không có khóa đó, một lời gọi có thể lấy lại vùng nhớ đệm mà lời gọi khác còn đang dùng.

Số đo tốc độ không nói gì về tính đúng của một thay đổi đồng bộ. Câu hỏi một người review nên đặt cho thay đổi như vậy: có phép thử nào chạy nhiều luồng với kích thước lớn và **so kết quả** không? Bảng ở trên cho thấy phép thử đó phải dùng kích thước nào: ở 50 000 dòng, nó đạt 100 trên 100 lần với cả bản hỏng.

Một ví dụ ngược: năm 2026, một PR 1 135 dòng thêm hàm bọc và test cho chính lỗi này, tự ghi rằng NumPy 2.3.5 đã sửa nó, bị đóng sau khoảng năm phút: maintainer viết rằng nó bỏ qua mẫu PR, cho rằng nó do agent AI làm, và dẫn quy định về AI của dự án. Đọc hướng dẫn đóng góp là việc trước khi viết dòng code đầu tiên.

:::question pr-order

## Bài tập

Viết `failure_reducer.py` bằng thư viện chuẩn: các phép tính và thuật toán của bài, từ số lần thử tới ddmin và tìm nhị phân với phép thử chập chờn.

Test kiểm tra số lần thử so với tính tay và không thừa một lần nào; quy tắc ba; lỗi khác không bị tính là lỗi đang tìm và `KeyboardInterrupt` đi qua; lần lỗi đầu tiên kết thúc chuỗi lặp; ddmin từng bước trên một ví dụ, trên hai trăm luật ngẫu nhiên phải ra kết quả còn lỗi, 1-tối thiểu, giữ thứ tự và không thử lại ứng viên nào; ddmin với lỗi chập chờn không bao giờ trả về trường hợp không lỗi; tìm nhị phân ở mọi vị trí, số lần thử theo cận hợp, tỉ lệ trả lời sai trong mô phỏng dưới mức hứa; và các trường hợp `ValueError`.

:::exercise failure-reducer

## Tóm tắt

- Một lỗi chập chờn là một tỉ lệ $q$. Lần lỗi là bằng chứng, lần đạt thì không: $r$ lần đạt chỉ loại được $q > 1 - \varepsilon^{1/r}$, khoảng $3/r$.
- Tăng $q$ trước mọi việc khác: từ 2 % lên 71 %, số lần thử mỗi bước giảm từ 149 xuống 3. $q$ đổi theo máy và tải: đo nó trong điều kiện của cuộc tìm.
- ddmin với ba kết quả trả về một trường hợp 1-tối thiểu; với lỗi chập chờn nó vẫn trả về một trường hợp có lỗi thật. Tìm nhị phân cần $r$ chọn cho cả cuộc tìm bằng cận hợp, với $q$ thấp nhất của các bản hỏng.
- Issue nói điều đã đo, kèm tỉ lệ và cách đo; PR kèm test lỗi trước, đạt sau, với xác suất phát hiện đã tính.
- DCO là chữ ký trên từng commit, CLA là thỏa thuận ký một lần; không có thỏa thuận riêng thì Apache-2.0 coi đóng góp nằm dưới chính giấy phép đó.
