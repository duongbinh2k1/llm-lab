# Registry và triển khai mô hình

Bài này đi từ một lần chạy đã được xác nhận tới lúc phục vụ người dùng.

## Một phiên bản là cả bộ

Những phần quyết định đầu ra:

| Phần | Đổi riêng nó thì |
|---|---|
| Trọng số | mô hình khác; bản quantization cũng là một mô hình khác |
| Config | RoPE hay độ dài ngữ cảnh đổi, trọng số vẫn nạp được |
| Tokenizer | id trỏ sang hàng embedding khác |
| Chat template | prompt lúc phục vụ khác lúc huấn luyện (mục 9.3, bài 1) |
| Thiết lập sinh | câu trả lời dài hơn, ngắn hơn hay lặp lại (mục 8.8) |
| Runtime | dtype hay quantization của KV cache đổi logits |

Vì vậy **phiên bản mô hình** là cả bộ (bundle), tên là digest: SHA-256 của danh sách (tên phần, SHA-256 của nội dung), đã sắp theo tên. Git cũng làm vậy (mục 0.2, bài 1).

Đi cùng phiên bản là **nguồn gốc** (lineage): id của lần chạy, phiên bản dữ liệu, phiên bản cha nếu là bản fine-tune hay quantization. Nó cho biết mô hình nào đã học từ dữ liệu vừa bị yêu cầu xóa (mục 11.1, bài 2), và không nằm trong digest.

## Tệp trọng số: safetensors và pickle

Pickle có thể chạy code khi nạp (mục 5.3, bài 3), vì tệp pickle là một **chương trình** cho một máy ngăn xếp nhỏ. Lệnh `STACK_GLOBAL` lấy một đối tượng theo tên module, lệnh `REDUCE` gọi nó với các tham số trên ngăn xếp. Ví dụ:

```python
import operator, pickle

class Weights:
    def __reduce__(self):          # "to rebuild me, call this function"
        return operator.add, (1, 2)

data = pickle.dumps(Weights())
print(len(data), pickle.loads(data))   # 40 3
```

`loads` đã **gọi** hàm mà tệp chỉ định. Người viết tệp chọn hàm nào cũng được, và nó chạy với quyền của tiến trình nạp; kiểm tra sau khi nạp là quá muộn.

`torch.load(weights_only=True)` chỉ cho gọi một danh sách hàm cho phép. Chưa đủ: theo CVE-2025-32434, các bản PyTorch trước 2.6.0 vẫn bị chạy code dù đã đặt cờ này.

**safetensors** bỏ hẳn khả năng gọi hàm. Theo đặc tả và mã nguồn bản 0.8.0, tệp gồm 8 byte độ dài header, header JSON ghi dtype, shape và `data_offsets` của từng tensor, rồi dữ liệu thô. Bộ đọc từ chối header trên 100 MB, và từ chối khi các offset không phủ kín phần dữ liệu.

Nhưng nó không nói tệp đến từ **ai**, và không kiểm tra giá trị: NaN vẫn hợp lệ. Tệp khác trong bộ cũng có thể là code: file Python khi bật `trust_remote_code`, hay chat template, vốn là một chương trình Jinja. Với mô hình tải về: ưu tiên safetensors, ghim digest, đọc code trước khi cho phép, và chuyển đổi pickle cũ trong một container không có mạng, không có bí mật.

## Registry: phiên bản đứng yên, alias di chuyển

**Registry** giữ hai thứ. **Phiên bản** thì bất biến. **Alias** như `production` hay `canary` (bản đang thử trên một phần nhỏ người dùng) là một con trỏ có tên tới một digest. Phát hành là chuyển con trỏ; **rollback** là chuyển nó về.

Hai chỗ hay sai:

- **Hai người cùng chuyển.** Cùng thấy `production` ở bản 1, A chuyển sang bản 2, B sang bản 3: ai ghi sau thắng. Cần **so sánh rồi thay** (compare-and-swap): "chuyển sang bản 3 **nếu** nó vẫn ở bản 1", trong một giao dịch. Ở MLflow 3.19.0, `set_registered_model_alias` chỉ ghi đè, nên phải tự thêm, chẳng hạn chỉ cho một job được chuyển.
- **"Bản trước" là bản nào?** Lịch sử 1, 2, sau rollback thành 1, 2, 1, và "phần tử liền trước" bây giờ là bản **hỏng**. Bài tập đánh dấu bản bị rollback là đã rút (withdrawn) và lùi tới bản gần nhất chưa bị rút.

### Mỗi bước hỏng nửa chừng thì sao

**Instance** là một tiến trình phục vụ mô hình; **cổng** (gate) là bộ kiểm tra phải đạt trước khi phát hành.

| Bước | Hỏng nửa chừng | Cần có |
|---|---|---|
| 1. Tải tệp lên chỗ mới | thiếu vài tệp | chưa ai trỏ tới; tải lại, so digest |
| 2. Ghi phiên bản | không rõ đã ghi chưa | ghi lại y hệt không đổi gì |
| 3. Chạy cổng | một phần bộ đánh giá không có số đo | thiếu số đo là **không đạt** |
| 4. Chuyển alias `canary` | vài instance chưa nạp được | instance chỉ nhận request canary khi báo đúng digest; tất cả khớp mới đếm, khoảng nào có cái không khớp thì bỏ số đếm; instance chết thì tính vào **giới hạn tuyệt đối** |
| 5. Chuyển `production` | alias mới, instance còn bản cũ | instance báo digest đang nạp; xong là khi tất cả khớp |
| 6. Rollback | bản cũ đã bị gỡ | giữ bản cũ nạp sẵn tới khi bản mới ổn định |

Bước 4 nguy hiểm vì nó im lặng. Nếu nửa số request mang nhãn canary do bản cũ trả lời, một canary hỏng gấp đôi chỉ trông như hỏng gấp $\tfrac12 \cdot 1 + \tfrac12 \cdot 2 = 1{,}5$ lần. Đổi nhãn theo digest đã nạp còn tệ hơn: phần canary thật chỉ còn một nửa, và luật dừng ở dưới, vẫn tính với 5 % đã định, để lọt 97 % số bản như vậy. Theo quy tắc trong bảng, con số là 4,7 %.

Ở bước 5, đừng để mỗi instance tự tra alias: instance bật thêm giữa chừng sẽ lấy bản khác các instance còn lại. Bộ điều phối tra **một lần** rồi giao digest cho tất cả. Quá hạn mà chưa khớp thì nạp nốt hoặc chuyển alias về.

**Tokenizer đã đổi mà trọng số thì chưa** xảy ra khi tệp bị ghi đè tại chỗ, và không gì báo lỗi: id nào cũng hợp lệ. Instance phải nạp cả thư mục của một digest, kiểm từng tệp, rồi mới nhận request. Prefix cache cũng phải có digest trong khóa: KV do bản cũ tính là rác với bản mới.

:::question release-order

## Cổng trước khi phát hành

Cổng chạy trên đúng digest sẽ phát hành. Hai bản trả lời cùng $n$ câu; $w$ câu chỉ bản mới đúng, $l$ câu chỉ bản cũ đúng. Với một bản quantization, câu hỏi không phải "có tốt hơn không" mà là "có **kém đi quá mức chịu được** không".

Luật hay gặp, "cho qua nếu không kém hơn một cách có ý nghĩa", càng ít câu càng dễ qua. **Kiểm định không kém hơn** (non-inferiority) lật lại. Chọn trước một biên $\delta$, lấy $H_0$: "bản mới kém ít nhất $\delta$", và chỉ cho qua khi dữ liệu bác bỏ được $H_0$.

**Thống kê.** Mỗi câu cho $d_i \in \{-1, 0, 1\}$, tổng $w - l$. Gọi $q$ là xác suất một câu chỉ bản mới đúng. Tại ranh giới của $H_0$, xác suất chỉ bản cũ đúng là $q + \delta$, nên $\mathbb{E}[d_i] = -\delta$ và

$$\text{Var}(d_i) = \mathbb{E}[d_i^2] - \mathbb{E}[d_i]^2 = 2q + \delta - \delta^2, \qquad z = \frac{w - l + n\delta}{\sqrt{n\,(2q + \delta - \delta^2)}} .$$

Còn thiếu $q$. Log-likelihood tại ranh giới là $w \ln q + l \ln(q + \delta) + (n - w - l)\ln(1 - 2q - \delta)$. Cho đạo hàm bằng 0 rồi nhân chéo:

$$2n q^2 - \big[(w + l)(1 - \delta) - 2\delta(n - l)\big] q - w\delta(1 - \delta) = 0,$$

lấy nghiệm lớn (tích hai nghiệm không dương, mà $q \ge 0$). Cho qua khi $z \ge 1{,}645$ (một phía, 5 %).

Ước lượng phương sai thẳng từ dữ liệu thì hỏng khi ít bất đồng: chưa bất đồng câu nào thì phương sai bằng 0 và bao nhiêu câu cũng "đủ". Ví dụ $\delta$ = 2 điểm phần trăm, 100 câu, 2 % bất đồng và câu nào cũng là bản cũ đúng: cách đó cho qua nhầm 13,4 %, cách trên 0,0 %.

Xác suất cho qua, 200 000 lần mô phỏng mỗi ô, 10 % số câu bất đồng, vẫn $\delta$ = 2 điểm:

| Bản mới thật ra | Luật | $n$ = 200 | 500 | 1 000 | 2 000 |
|---|---|---|---|---|---|
| kém 2 điểm (ranh giới) | không kém có ý nghĩa | **77,8 %** | 59,1 % | 35,7 % | 11,6 % |
| | không kém hơn quá $\delta$ | 4,7 % | 4,8 % | 4,9 % | 5,0 % |
| ngang nhau | không kém có ý nghĩa | 95,1 % | 95,0 % | 94,8 % | 95,0 % |
| | không kém hơn quá $\delta$ | 21,5 % | 39,7 % | 63,0 % | 87,9 % |

Luật thứ hai giữ xác suất cho qua nhầm quanh 5 % ở mọi $n$ đã thử. Cái giá: với 200 câu, một bản tốt ngang bị chặn gần bốn lần trong năm.

**Từng lát.** Một **lát** (slice) là phần câu hỏi cùng loại, như tiếng Việt hay gọi công cụ. Trung bình che được một lát hỏng. Tám lát, 12 % bất đồng, biên mỗi lát 5 điểm:

| Số câu mỗi lát | Luật | Qua khi tám lát ngang nhau | Qua khi một lát kém 5 điểm |
|---|---|---|---|
| 250 | chặn nếu có lát kém có ý nghĩa | 66,3 % | **17,3 %** |
| | mọi lát phải không kém hơn | 6,6 % | 0,4 % |
| 1 000 | chặn nếu có lát kém có ý nghĩa | 65,9 % | 0,1 % |
| | mọi lát phải không kém hơn | 98,4 % | 4,9 % |

Luật đầu chặn nhầm một phần ba số bản tốt **dù có bao nhiêu câu**, vì nó cho nhiễu tám cơ hội ($1 - 0{,}95^8 = 34\,\%$). Luật sau không cần hiệu chỉnh: bản hỏng chỉ đi qua khi chính lát hỏng qua, xác suất tối đa 5 %. Nó đòi đủ câu cho **mỗi** lát.

:::question gate-reading

**Hơn khi đánh giá không hứa hẹn hơn khi phục vụ.** Bộ đánh giá nửa code nửa trò chuyện; bản mới hơn 4 điểm ở code, kém 2 ở trò chuyện: trung bình $+1$. Lưu lượng thật 20 % code: $0{,}2 \cdot 4 - 0{,}8 \cdot 2 = -0{,}8$.

## Shadow, canary, A/B

- **Shadow**: bản mới nhận bản sao của request thật, câu trả lời bị bỏ đi. Thấy được lỗi, độ trễ, sai khuôn dạng; không thấy phản ứng của người dùng. Phải chặn công cụ có tác dụng phụ, nếu không đơn hàng bị hủy hai lần.
- **Canary**: một phần nhỏ người dùng nhận bản mới. Để **dừng sớm**, không phải đo cải thiện nhỏ.
- **A/B**: chia đủ lớn, thời gian và chỉ số chọn trước, để **ước lượng** hiệu quả (cỡ mẫu ở mục 3.3, bài 2).

**Chia theo người dùng, bằng hash.** $u = \text{SHA-256}(\text{muối}, \text{user})$ quy về $[0, 1)$, và người dùng vào canary khi $u < f$. Một người luôn thấy một bản, và tăng $f$ từ 5 % lên 20 % giữ nguyên người cũ. **Muối** (salt) phải đổi theo từng thí nghiệm: trên 200 000 người dùng với $f = 5\,\%$, hai thí nghiệm cùng muối chọn trùng 100 %, khác muối trùng 5,2 %.

:::question rollout-method

## Dừng canary lúc nào

Kiểm định cỡ mẫu cố định hứa 5 % báo động giả cho **một** lần nhìn. Canary được nhìn liên tục (nhìn trộm, mục 3.3, bài 2), nên cần luật giữ lời hứa ở mọi thời điểm.

**Dẫn ra luật.** Chỉ xét những người dùng gặp lỗi. Nếu canary hỏng y như bản cũ, một người gặp lỗi thuộc canary với xác suất $f$. Nếu tỉ lệ người gặp lỗi của nó gấp $r$ lần, tỉ lệ nền giản ước và xác suất đó là

$$g = \frac{f r}{f r + 1 - f} .$$

Bắt đầu với $S = 1$. Mỗi người gặp lỗi mới nhân $S$ với tỉ số khả năng: $g/f$ nếu thuộc canary, $(1-g)/(1-f)$ nếu không. Khi canary vô hại, kỳ vọng của thừa số là

$$f \cdot \frac{g}{f} + (1 - f)\cdot\frac{1 - g}{1 - f} = g + (1 - g) = 1 ,$$

nên kỳ vọng của $S$ luôn là 1. Giả sử ta dừng ngay khi $S \ge c$ và giữ nguyên $S$ từ đó: kỳ vọng vẫn là 1. Ở những lần đã dừng $S \ge c$, ở các lần khác $S > 0$, nên $1 \ge c \cdot P(\text{đã dừng})$, tức

$$P(\text{có lúc nào đó } S \ge c) \le \frac1c .$$

Đó là **bất đẳng thức Ville**. Rollback khi $S \ge 1/\alpha$: báo động giả không quá $\alpha$ dù kiểm tra sau từng lỗi. Canary tốt hơn bản cũ thì kỳ vọng còn nhỏ hơn, nên lời hứa vẫn giữ.

Chiều ngược lại: nếu canary hỏng gấp $r$, kỳ vọng của $1/S$ không tăng, theo cùng phép tính. Vậy **cho lên** (promote), tức sang chặng sau hay `production`, khi $S \le \beta$: xác suất thả nhầm một bản hỏng gấp $r$ không quá $\beta$. Đây là kiểm định tỉ số khả năng tuần tự (SPRT) của Wald.

Ví dụ $f = 0{,}2$, $r = 2$: $g = 1/3$; mỗi lỗi trong canary nhân $5/3$, mỗi lỗi ngoài nhân $5/6$. Với $\alpha = 0{,}05$, sáu lỗi liền trong canary là đủ: $(5/3)^6 = 21{,}4 \ge 20$. Luật không cần biết tỉ lệ lỗi nền.

:::question canary-evidence

Đo: 4 000 người dùng mới mỗi ngày trong 14 ngày, $f = 5\,\%$, bản cũ hỏng với 1 % người dùng; luật tuần tự đặt $r = 2$, $\alpha = \beta = 5\,\%$; kiểm định z hai tỉ lệ một phía 5 %, hai cột z là tỉ lệ nó đòi rollback. 20 000 lần mỗi dòng, phần thiếu tới 100 % là chưa kết luận:

| Canary hỏng gấp | z một lần, ngày 14 | z nhìn mỗi ngày | Tuần tự: rollback | Tuần tự: cho lên | Trung vị ngày rollback |
|---|---|---|---|---|---|
| 1 (vô hại) | 5,6 % | **21,4 %** | 3,8 % | 94,0 % | 3,2 |
| 1,2 | 28,5 % | 49,7 % | 14,9 % | 76,7 % | 4,1 |
| 2 | 99,6 % | 99,8 % | 94,4 % | 4,2 % | 3,1 |

Nhìn mỗi ngày, kiểm định cỡ mẫu cố định **không giữ được 5 %**; luật tuần tự thì giữ được.

Dòng 1,2: phần lớn được cho lên. Đặt $r$ là mức tăng nhỏ nhất **không chấp nhận được** của **tỉ lệ người** gặp lỗi, không phải tỉ lệ request lỗi. Quy đổi: người gửi 20 request, mỗi request lỗi 1 %, gặp lỗi với xác suất $1 - 0{,}99^{20} = 18\,\%$; lỗi mỗi request gấp đôi thì $1 - 0{,}98^{20} = 33\,\%$, tức chỉ $r = 1{,}8$. Hạ $r$ thì tốn: khi canary vô hại, số người dùng trung vị để kết luận là 16 100 với $r = 2$ và 262 900 với $r = 1{,}2$.

**Phần canary bao nhiêu?** Canary hỏng gấp đôi, chỉ có ngưỡng rollback; trung bình tới lúc rollback:

| $f$ | Tổng số người dùng đã qua | Trong đó thuộc canary | Số người gặp lỗi thêm |
|---|---|---|---|
| 1 % | 85 462 | 855 | 8,5 |
| 5 % | 18 055 | 903 | 9,0 |
| 10 % | 9 572 | 957 | 9,6 |
| 50 % | 3 666 | 1 833 | 18,3 |

Từ 1 % lên 10 %, số người chịu hại gần như không đổi, còn phát hiện nhanh gấp chín.

**Đơn vị là người dùng, không phải request.** Lỗi của một người đi thành chùm. Mô phỏng 4 000 người dùng, $f = 10\,\%$, trung bình 20 request mỗi người, xác suất lỗi mỗi người mỗi khác, canary vô hại: đếm mọi request thì rút nhầm **16,0 %**, chỉ đếm lỗi đầu tiên của mỗi người thì 3,9 %. Đổi lại phải chọn $r$ theo người: ở đây lỗi mỗi request gấp đôi chỉ làm số người gặp lỗi tăng 1,28 lần, nên luật với $r = 2$ cho lên 33 % số bản đó.

**Ngoài $S$, luật phát hành phải có:**

- **Đúng $f$.** $f$ là phần canary lúc đếm: tăng lên 20 % mà vẫn tính với 5 % thì canary vô hại nào cũng bị rút. Đổi $f$ là bắt đầu một phép thử mới, và báo động giả cộng dồn: ba chặng 1 %, 5 %, 20 % rút 11 % số canary vô hại; với $\alpha/3$ mỗi chặng thì còn 3,8 %. $\beta$ không cần chia: bản hỏng phải lọt mọi chặng.
- **Giới hạn tuyệt đối** cho thứ không cần thống kê: instance chết, đầu ra rỗng. Thiếu nó, bản làm chết instance tự xóa bằng chứng, vì khoảng đó bị bỏ số đếm. Khi nửa số lỗi thêm làm chết instance (bản cũ không làm chết cái nào), canary hỏng gấp đôi được cho lên 42 % số lần; rút ngay ở lần chết thứ ba thì còn 7 %.
- **Cách xử lý sự cố chung.** Nó không gây báo động giả nhưng che bản hỏng: cả hai phía thêm 2 điểm lỗi trong ba ngày đầu của bảng trên thì canary hỏng gấp đôi được cho lên 51,5 %. Cách chữa cần biết mức lỗi thường ngày, và dùng hai $S$: $S$ để rút tính mọi lỗi; $S$ để cho lên xét cuối ngày, chỉ tính những ngày bản cũ hỏng không quá 1,5 lần mức đó. Cho lên nhầm còn 1,8 %, rút nhầm 3,9 %.
- **Hạn chót.** Khi sự cố còn kéo dài, luật hai $S$ không cho bản nào lên, và chỉ rút được 42 % số canary hỏng gấp đôi. Hết 14 ngày chưa quyết thì chuyển alias về: nhiều nhất 2 800 người đã gặp canary. Với sự cố ba ngày, 10 % số canary vô hại cũng bị trả về.
- **Số đo còn sống.** Im lặng có thể vì hệ thống ghi nhận đã hỏng: dừng mở rộng, không cho lên.

"Lỗi" với LLM là thứ thấy được ngay: JSON hỏng, người dùng bấm tạo lại, công cụ từ chối tham số. Câu trả lời sai mà trôi chảy thì không.

:::question canary-unit

## Sau khi phát hành: drift

Ba thứ khác nhau: **drift đầu vào** (prompt dài hơn), **drift đầu ra** (câu trả lời, độ tin), và **suy giảm chất lượng**, thứ ta quan tâm nhưng nhãn đến muộn.

Để so hai phân phối, chia giá trị thành $B$ khoảng và tính **PSI** (population stability index) từ tỉ lệ $p_b$ lúc tham chiếu và $q_b$ hiện tại:

$$\text{PSI} = \sum_{b=1}^{B} (p_b - q_b) \ln\frac{p_b}{q_b} .$$

Quy tắc truyền miệng là dưới 0,1 thì ổn, trên 0,25 thì phải hành động; Yurdakul và Naranjo (2020) lưu ý các ngưỡng này không gắn với tỉ lệ sai nào. PSI **không bằng 0** khi không có drift. Với $n$ mẫu tham chiếu và $m$ mẫu hiện tại cùng từ phân phối $p$, viết $\hat p_b, \hat q_b$ cho tỉ lệ đo được. Khi chúng gần nhau, $\ln(\hat p_b/\hat q_b) \approx (\hat p_b - \hat q_b)/p_b$, nên

$$\mathbb{E}[\text{PSI}] \approx \sum_b \frac{\text{Var}(\hat p_b - \hat q_b)}{p_b} = \sum_b (1 - p_b)\Big(\frac1n + \frac1m\Big) = (B - 1)\Big(\frac1n + \frac1m\Big),$$

và PSI chia cho $1/n + 1/m$ xấp xỉ phân phối $\chi^2$ với $B - 1$ bậc tự do; với 10 khoảng, ngưỡng 5 % là $16{,}9\,(1/n + 1/m)$. Mô phỏng, $n = 100\,000$, 10 khoảng, cộng 0,5 vào mỗi số đếm để tránh chia cho 0:

| $m$ | PSI trung bình khi không drift | Vượt 0,1 khi không drift | Ngưỡng 5 % theo $\chi^2$ | Vượt ngưỡng $\chi^2$ khi PSI thật là 0,001 |
|---|---|---|---|---|
| 100 | 0,086 | **31,1 %** | 0,169 | 4,6 % |
| 1 000 | 0,009 | 0 % | 0,017 | 8,2 % |
| 10 000 | 0,001 | 0 % | 0,0019 | 52,5 % |
| 100 000 | 0,0002 | 0 % | 0,0003 | **100 %** |

Ngưỡng cố định báo động giả ở lát nhỏ; ngưỡng thống kê báo động vì thay đổi vô nghĩa ở lát lớn. Hãy đòi **cả hai**: đủ lớn **và** vượt nhiễu.

Kiểm mỗi ngày ở mức 5 % thì 77,8 % số tháng có báo động giả ($m$ = 1 000). Đòi $p \le 0{,}05/30$ và PSI $\ge 0{,}02$ thì còn 4,8 % (cho **một** tín hiệu; $K$ tín hiệu thì chia tiếp cho $K$), vẫn bắt được trong ngày đầu mọi lần drift có PSI 0,10. Lát nhỏ ($m$ = 200) chỉ bắt được 53,5 %: hãy gộp nhiều ngày.

Các công thức này giả định mẫu độc lập. Khi 100 người mỗi người gửi 10 request cùng khoảng, báo động giả là 99,6 %. Lấy một request mỗi người.

:::question psi-noise

### Bộ theo dõi nào thấy gì

Một bộ phân loại nhỏ xếp 1 000 request vào bốn ý định. Ba cột đầu là PSI chia cho ngưỡng 5 % của nó: trên 1 là báo động. Trung bình 10 seed (nhỏ nhất–lớn nhất):

| Kịch bản | Độ dài đầu vào | Lớp dự đoán | Độ tin | Độ đúng |
|---|---|---|---|---|
| Không đổi gì | 0,48 | 0,29 | 0,70 | 0,91 (0,89–0,92) |
| Request dài hơn | **67,5** | 0,38 | 1,51 | **0,94** (0,93–0,94) |
| Tokenizer mới, trọng số cũ | 0,53 | 0,61 | **41,3** | 0,67 (0,62–0,71) |
| Hai ý định đổi nghĩa cho nhau | 0,54 | 0,60 | 0,62 | **0,46** (0,43–0,48) |

Mô hình đồ chơi này cho hướng, không cho độ lớn. Báo động lớn nhất đi với độ đúng **tăng**: drift đầu vào là lý do để xem, không phải để rollback. Tokenizer không khớp (id từ 200 trở lên bị đẩy đi một) chỉ lộ ở độ tin. Khi ý nghĩa của nhãn đổi, chỉ nhãn mới thấy.

Luôn chấm một mẫu ngẫu nhiên của lưu lượng thật, bằng người hay bộ chấm đã hiệu chỉnh (mục 10.2, bài 2). Khi nhãn đến muộn, ghép nó với **digest đã trả lời**, không phải digest đang phục vụ.

**Training-serving skew** là khi cùng một đầu vào được xử lý khác nhau ở hai nơi: template, chuẩn hóa Unicode, cắt ngữ cảnh. Nó kiểm tra được **chính xác**, ngay ở cổng: cho vài trăm hội thoại mẫu đi qua cả hai đường, so từng token id.

:::question monitor-diagnosis

## Bài tập

Viết `release_gate.py` bằng thư viện chuẩn và NumPy: digest, registry, chia người dùng, cổng, luật dừng canary và drift (p-value của PSI mô phỏng thay cho $\chi^2$). Test kiểm tra rằng rollback không quay về bản đã rút, cổng khớp một score test độc lập, và canary quyết định sai quanh 5 %.

:::exercise release-gate

## Tóm tắt

- Phiên bản là cả bộ, tên là digest; phát hành xong khi mọi instance báo đúng digest.
- Nạp pickle là chạy code; safetensors chỉ chứa dữ liệu.
- Cổng phải đòi bằng chứng "không kém hơn quá biên" ở **mọi** lát; thiếu số đo là không đạt.
- Kiểm định cỡ mẫu cố định nhìn mỗi ngày báo động giả quá mức. Ngưỡng $1/\alpha$ trên tỉ số khả năng thì không, nếu đếm theo người dùng, $f$ đúng và instance canary nạp đúng bản. Luật phát hành còn cần giới hạn tuyệt đối và hạn chót.
- Ngưỡng PSI theo cỡ mẫu và số lần nhìn; drift đầu vào không phải suy giảm chất lượng.
