# Beam search và giải mã có ràng buộc

Bài 1 chọn một token ở mỗi bước và không bao giờ quay lại. Bài này nói về hai cách nhìn xa hơn một bước. **Beam search** giữ nhiều tiền tố cùng lúc để tìm một chuỗi có xác suất cao; mục 1.1, bài 4 đã mô tả nó như một top-k trên $B \cdot V$ ứng viên với độ rộng beam $B$ (bài này viết độ rộng beam là $k$), và mục 1.2, bài 3 như một phiên bản xấp xỉ của đường đi ngắn nhất theo tổng $-\log p$. **Giải mã có ràng buộc** (constrained decoding) chỉ cho phép những chuỗi thuộc một ngôn ngữ cho trước: dừng ở một chuỗi dừng, khớp một biểu thức chính quy (regex, như ở mục 7.1, bài 1), khớp một lược đồ JSON.

Các phép đo dùng lại mô hình bigram mức từ của bài 1 (8 360 câu, $V = 5\,079$, `</s>` là EOS). Bigram có một lợi thế hiếm: trạng thái của nó chỉ là từ cuối, nên chuỗi có xác suất cao nhất tìm được **chính xác** bằng Dijkstra trên đồ thị các từ với trọng số $-\log p$ (mục 1.2, bài 3), và ta so được beam search với đáp án đúng.

Bài tập cài đặt beam search với length penalty và điều kiện dừng chính xác, kiểm chứng bằng vét cạn; bảng trạng thái × token cho một automaton và giải mã có ràng buộc; và bộ so khớp stop sequence khi stream.

## Một bước beam search

Gọi độ rộng beam là $k$. Mỗi giả thuyết đang sống có tổng log-xác suất $s$; ở mỗi bước:

1. Với mỗi giả thuyết, gọi mô hình một lần và tạo $V$ ứng viên với điểm $s + \log p(t \mid \text{tiền tố})$.
2. Sắp xếp $k \cdot V$ ứng viên giảm dần. Hòa phải có quy tắc: bài tập xếp theo thứ hạng của giả thuyết cha rồi token id, để kết quả tái lập được.
3. Đi theo thứ tự đó. Một ứng viên kết thúc bằng EOS nằm trong $k$ vị trí đầu trở thành giả thuyết **hoàn thành**; nằm ngoài $k$ vị trí đầu thì bị bỏ. $k$ ứng viên không phải EOS đầu tiên là các giả thuyết sống của bước sau. Ở bước cuối (`max_new_tokens`), $k$ ứng viên đầu đều thành kết quả, kể cả khi chưa gặp EOS: đó là các câu "bị cắt" trong bảng bên dưới.

Bước 3 là cách Hugging Face làm (`_get_top_k_continuations` lấy $\max(2, 1 + n_\text{EOS})\,k$ ứng viên, tức $2k$ khi chỉ có một token EOS; `_update_finished_beams` chỉ nhận các ứng viên EOS nằm trong $k$ vị trí đầu). Lấy $2k$ thay vì $k$ ứng viên bảo đảm còn đủ $k$ tiền tố để đi tiếp kể cả khi một nửa số ứng viên tốt nhất là EOS. Một bản cài đặt nhận mọi ứng viên EOS, kể cả ở vị trí thứ $2k$, sẽ đưa vào danh sách kết quả những câu mà beam không thật sự chọn.

Chi phí là $k$ lần gọi mô hình mỗi bước, gộp thành một batch $k$ dòng. Với KV cache (mục 8.3–8.6, bài 4; vòng sinh của mục 8.7, bài 1 giữ một cache cho mỗi hàng), mỗi giả thuyết có cache riêng, và khi giả thuyết thứ $j$ của bước sau là con của giả thuyết $r$, cache phải được sắp lại theo chỉ số cha; Hugging Face làm việc đó bằng `reorder_cache(beam_idx)` của đối tượng cache (hay `_reorder_cache` của vài mô hình đặc biệt). Nhiều giả thuyết chung một tiền tố dài, nên các server dùng chung khối cache của phần chung thay vì sao chép (mục 18.1).

:::question beam-step

## Độ dài và length penalty

Tổng log-xác suất chỉ giảm khi chuỗi dài thêm, nên so sánh hai chuỗi hoàn thành có độ dài khác nhau thiên vị chuỗi ngắn. Hugging Face chấm điểm một giả thuyết hoàn thành là

$$\text{score} = \frac{\sum_t \log p(y_t \mid y_{<t})}{\ell^{\alpha}}$$

với $\ell$ là số token sinh ra, **tính cả EOS** (trong `_update_finished_beams`: `cur_len + 1 - decoder_prompt_len`), và $\alpha$ là `length_penalty`, **mặc định 1,0**: theo mặc định Hugging Face so sánh log-xác suất trung bình mỗi token, không phải tổng. $\alpha = 0$ cho tổng, $\alpha < 0$ thiên vị câu ngắn. GNMT (Wu và cộng sự, 2016) dùng mẫu số $\big((5 + \ell)/6\big)^{\alpha}$, gần như không phạt câu rất ngắn và tăng chậm hơn.

Length penalty chỉ dùng để chấm giả thuyết hoàn thành; các giả thuyết sống vẫn được xếp theo tổng log-xác suất, nên $\alpha$ không đổi tiền tố nào sống sót, chỉ đổi kết quả nào thắng ở cuối.

Ví dụ: chuỗi A có 2 token, tổng $-2{,}0$; chuỗi B có 6 token, tổng $-4{,}2$. Với $\alpha = 0$, A thắng ($-2{,}0 > -4{,}2$); với $\alpha = 1$, B thắng ($-0{,}70 > -1{,}0$).

## Khi nào dừng

Một giả thuyết đang sống có thể còn vượt được kết quả tốt nhất không? Hugging Face có ba chế độ `early_stopping` (đọc từ `_check_early_stop_heuristic` và `_beam_search_has_unfinished_sequences`):

- `True`: dừng ngay khi đã có $k$ giả thuyết hoàn thành.
- `False` (mặc định): dừng khi điểm của giả thuyết sống tốt nhất, chia cho **độ dài hiện tại** mũ $\alpha$, không tốt hơn điểm kém nhất trong $k$ kết quả. Đây là một heuristic: với $\alpha > 0$, giả thuyết đó còn có thể dài thêm và mẫu số tăng.
- `"never"`: như trên nhưng dùng **độ dài tối đa** khi $\alpha > 0$, một cận trên thật sự. Mã nguồn ghi rằng beam search chuẩn tương ứng với `early_stopping="never"` và `length_penalty=0.0`, không phải các giá trị mặc định.

Cận này đúng vì log-xác suất $\le 0$: thêm token không bao giờ làm tổng tăng. Với tổng $s$ và $\alpha > 0$, điểm tốt nhất có thể là $s / \ell_{\max}^{\alpha}$; với $\alpha \le 0$ là $s / (\ell + 1)^{\alpha}$, kết thúc ngay ở bước sau. Trong bài tập, `early_stopping=False` nghĩa là cận đúng này (tương đương `"never"` của Hugging Face khi $\alpha > 0$, chặt hơn khi $\alpha \le 0$), không phải heuristic mặc định của Hugging Face; test kiểm tra rằng dừng sớm theo nó cho đúng kết quả như chạy đủ `max_new_tokens` bước.

`early_stopping=True` có thể bỏ lỡ: ở bước đầu EOS và một token khác cùng xác suất 0,5 (hòa; quy tắc hòa của bài đặt EOS, id 0, trước), và nhánh kia kết thúc ở bước hai với xác suất $0{,}5 \cdot 0{,}9 = 0{,}45$; $k = 1$, $\alpha = 1$. Chế độ này trả về câu rỗng (điểm $\ln 0{,}5 = -0{,}693$), còn tìm kiếm đầy đủ trả về câu hai token (điểm $\ln 0{,}45 / 2 = -0{,}399$). Mặc định `False` của Hugging Face cũng dừng ở đây: điểm của giả thuyết sống chia cho độ dài hiện tại, $-0{,}693 / 1$, không tốt hơn $-0{,}693$. Chỉ `"never"` (và cận của bài tập) đi tiếp.

:::question early-stopping-modes

## Beam rộng hơn, câu ngắn hơn

Chạy beam search trên bigram, từ 200 prompt, mỗi prompt là hai từ đầu của một câu chọn ngẫu nhiên (200 câu không lặp, `np.random.default_rng(0).choice(8360, 200, replace=False)` trên danh sách câu xếp theo đường dẫn file rồi thứ tự trong file), tối đa 30 token, với đúng các quy tắc của bài tập. Phần còn lại của các câu thật dài trung bình 26,74 token (kể cả `</s>`).

| $k$ | Độ dài, $\alpha = 0$ | Kết thúc bằng `</s>` | $\le 2$ token | Độ dài, $\alpha = 1$ | Kết thúc bằng `</s>` |
|---|---|---|---|---|---|
| 1 | 20,32 | 37,0 % | 8,0 % | 20,74 | 35,5 % |
| 2 | 10,23 | 75,5 % | 22,0 % | 11,01 | 73,0 % |
| 4 | 3,77 | 97,5 % | 42,0 % | 5,51 | 93,5 % |
| 8 | 2,63 | 100 % | 56,5 % | 4,09 | 98,5 % |
| 16 | 2,38 | 100 % | 65,0 % | 6,45 | 93,0 % |
| 64 | 2,31 | 100 % | 70,0 % | 12,38 | 86,0 % |

Chuỗi có xác suất cao nhất, tìm chính xác bằng Dijkstra, dài trung bình 2,29 token, và ở 70 % prompt nó là `. </s>` hoặc chỉ `</s>`: kết thúc câu ngay lập tức. Với $k = 1$ (greedy) phần lớn kết quả kẹt trong vòng lặp của bài 1 và bị cắt ở 30 token; tìm kiếm tốt hơn thoát được vòng lặp nhưng rơi vào **mode** của mô hình, và mode là câu rỗng.

Stahlberg và Byrne (2019) thấy đúng điều này với một mô hình dịch máy thật: tìm kiếm chính xác trả về bản dịch rỗng cho hơn một nửa số câu, và beam search chỉ cho bản dịch dùng được nhờ chính các **lỗi tìm kiếm** của nó. Koehn và Knowles (2017) đo được chất lượng dịch giảm khi beam vượt một độ rộng vừa phải. Đây không phải lỗi của beam search mà của mục tiêu: mô hình gán xác suất cao cho chuỗi ngắn.

Length penalty $\alpha = 1$ không sửa tận gốc. Ở $k = 64$, 14 % kết quả không kết thúc: vòng lặp `, và cộng sự` có log-xác suất **trung bình** mỗi token cao, và khi chia cho độ dài, một chuỗi 30 token lặp lại thắng một câu ngắn đúng ngữ pháp. Vì thế với văn bản mở (chat, viết) người ta lấy mẫu; beam search chỉ còn hợp với tác vụ có một đáp án đúng và độ dài gần cố định, như dịch hay nhận dạng tiếng nói, và thường đi kèm `no_repeat_ngram_size` hay penalty của bài 1.

:::question beam-curse

**n-best.** Beam search trả về tối đa $k$ giả thuyết hoàn thành, xếp theo điểm (`num_return_sequences` của Hugging Face phải $\le$ `num_beams`). Chúng thường chỉ khác nhau ở vài token cuối, vì đều đi ra từ vài tiền tố chung; muốn các câu khác nhau thật sự thì lấy mẫu nhiều lần, hoặc dùng các biến thể như diverse beam search.

## Stop sequence vắt qua ranh giới token

Người dùng muốn dừng khi văn bản chứa một chuỗi như `"</answer>"` hay `"\n\nUser:"`. Chuỗi dừng là văn bản, không phải token: với BPE, `</answer>` có thể được sinh thành `</`, `ans`, `wer>`, hoặc thành `</answer` rồi `>`. Kiểm tra từng token riêng với chuỗi dừng sẽ không khớp trong những trường hợp đó. Kiểm tra trên toàn bộ văn bản đã sinh thì khớp, nhưng nếu server đã stream `</` và `ans` cho người dùng trước khi biết chúng là phần đầu của chuỗi dừng thì không rút lại được.

Cách đúng là **giữ lại** phần cuối của văn bản có thể là phần đầu của một chuỗi dừng. Sau mỗi token, nếu có chuỗi dừng nào xuất hiện thì trả về phần trước nó và dừng; nếu không, gửi đi mọi thứ trừ hậu tố dài nhất trùng với một tiền tố thật sự của chuỗi dừng nào đó.

Với chuỗi dừng `aab` và các token `a`, `a`, `a`, `b`: sau `aa` giữ cả hai ký tự, sau `aaa` gửi một `a` và giữ `aa`, sau `aaab` khớp và dừng. Một bản cài đặt chỉ nhớ "đã khớp được bao nhiêu ký tự" rồi đặt lại về 0 khi gặp ký tự sai sẽ bỏ lỡ lần khớp này. Đó đúng là lỗi mà hàm thất bại (failure function) của thuật toán KMP sửa.

vLLM 0.35.0 (`check_stop_strings` trong `vllm/v1/engine/detokenizer.py`) chọn chuỗi dừng **kết thúc sớm nhất** trong phần văn bản mới, hòa thì theo thứ tự trong danh sách, cắt văn bản trước nó (`include_stop_str_in_output` mặc định `False`), và khi stream giữ lại cố định $\max |s| - 1$ ký tự cuối. Hugging Face có `stop_strings` (`StopStringCriteria`), cũng khớp qua ranh giới token, nhưng chỉ dừng sinh chứ không giữ lại phần stream. Việc này cộng với chuyện chưa giải mã trọn một ký tự UTF-8 (mục 7.1, bài 3): byte dở dang và tiền tố của chuỗi dừng đều phải nằm trong vùng giữ lại.

:::question stop-holdback

## Ràng buộc bằng automaton

Muốn đầu ra luôn khớp một biểu thức chính quy, như một số nguyên `-?(0|[1-9][0-9]*)` hay một đối tượng JSON theo lược đồ, ta dịch biểu thức thành một **automaton hữu hạn tất định** (DFA) trên ký tự: một tập trạng thái, trạng thái đầu, tập trạng thái chấp nhận, và hàm chuyển $\delta(s, c)$. Khó khăn là mô hình sinh **token** nhiều ký tự, không sinh ký tự. Willard và Louf (2023), tác giả của thư viện Outlines, giải quyết bằng cách tính trước, cho mỗi trạng thái $s$ và mỗi token $t$, trạng thái sau khi đọc hết các ký tự của $t$:

$$\text{table}[s, t] = \delta^*(s, \text{text}(t)) \quad \text{hoặc} \quad \text{chết}$$

Bảng có $|S| \times V$ ô và chỉ tính một lần cho mỗi cặp (biểu thức, tokenizer). Khi giải mã, giữ trạng thái hiện tại $s$; tập token được phép là các cột có $\text{table}[s, t]$ khác chết, cộng EOS khi $s$ là trạng thái chấp nhận. Che logit của các token còn lại bằng $-\infty$ rồi lấy mẫu như bài 1, và cập nhật $s \leftarrow \text{table}[s, t]$. Chi phí mỗi bước là đọc một hàng $V$ phần tử (hay một bitmask $V/8$ byte), thay vì đi qua văn bản của từng token trong $V$ token.

**Trạng thái sống.** Một trạng thái có đường ký tự tới trạng thái chấp nhận vẫn có thể là ngõ cụt với từ vựng: nếu ngôn ngữ là $\{\texttt{ab}, \texttt{cd}\}$ mà không token nào chứa `d` ở đầu, sau `c` không đi tiếp được. Phải tính tập trạng thái **sống** theo bước token (lặp đến điểm bất động: trạng thái chấp nhận là sống, trạng thái có một token dẫn tới trạng thái sống là sống), và chỉ cho phép token dẫn tới trạng thái sống. Thiếu bước này, bộ giải mã có thể bước vào một trạng thái mà mọi token đều bị che, và softmax của một hàng toàn $-\infty$ là NaN.

Đo trên một từ vựng rất nhỏ: BPE mức ký tự với 2 000 lần gộp học trên kho bài giảng của bài 1 (cùng các bước làm sạch; pre-token theo regex ` ?\w+| ?[^\w\s]+|\s+`, mỗi lần gộp cặp phổ biến nhất có trọng số theo tần suất pre-token, hòa thì lấy cặp gặp trước; 190 ký tự, 2 191 token kể cả EOS), và DFA dựng tay cho `{"name": "[a-z ]{1,8}", "age": [0-9]{1,3}}`:

| Đại lượng | Giá trị |
|---|---|
| Số trạng thái | 33 (đều sống) |
| Số ô của bảng | 72 303 |
| Ô khác chết | 3 674 (5,1 %) |
| Token được phép mỗi trạng thái | nhỏ nhất 1, trung vị 2, lớn nhất 667 |

Trong phần chữ cố định của JSON chỉ một hay hai token được phép; ngay sau `"name": "` có 667 token được phép. Tính trên mọi trạng thái, 705 token nhiều ký tự (như ` th` hay `ng`) được phép ở ít nhất một chỗ. Với một tokenizer 128 256 token và một lược đồ lớn, bảng có hàng triệu ô, và việc dựng nó là chi phí đáng kể khi request đến lần đầu; các server cache bảng theo lược đồ.

JSON đệ quy (đối tượng lồng nhau tùy ý) không phải ngôn ngữ chính quy, nên cần một automaton đẩy xuống (pushdown) thay cho DFA: llama.cpp dùng ngữ pháp GBNF, và vLLM 0.35.0 có các backend `xgrammar`, `guidance` và `outlines` cho structured output. Với automaton đẩy xuống, mask phụ thuộc cả ngăn xếp nên không tính trước trọn được; XGrammar tính trước mask cho các token không phụ thuộc ngăn xếp và chỉ kiểm tra phần còn lại lúc chạy (phía serving ở mục 22.1).

:::question allowed-at-start

## Che từng bước không phải là điều kiện hóa

Che rồi chuẩn hóa lại ở mỗi bước cho một chuỗi luôn hợp lệ, nhưng phân phối của nó **khác** phân phối của mô hình có điều kiện trên việc cả chuỗi hợp lệ. Ví dụ: ngôn ngữ là $\{\texttt{ab}, \texttt{c}\}$, mô hình cho $p(\texttt{a}) = 0{,}9$, $p(\texttt{c}) = 0{,}1$ ở bước đầu, $p(\texttt{b} \mid \texttt{a}) = 0{,}01$, và EOS chắc chắn sau một chuỗi hoàn chỉnh. Che từng bước: bước đầu cả `a` và `c` đều được phép, nên `ab` được sinh với xác suất 0,9. Điều kiện hóa thật:

$$P(\texttt{ab} \mid \text{hợp lệ}) = \frac{0{,}9 \cdot 0{,}01}{0{,}9 \cdot 0{,}01 + 0{,}1} = 0{,}083$$

Che từng bước quyết định sớm theo xác suất cục bộ, rồi bị buộc đi qua một nhánh mà mô hình gần như không muốn. Trong thực tế điều này hiện ra khi lược đồ ép một định dạng mà mô hình không quen: chuỗi hợp lệ nhưng nội dung kém. Cách giảm độ chệch đơn giản nhất là mô tả định dạng ngay trong prompt, để phân phối của mô hình vốn đã gần với ràng buộc.

Một hệ quả khác: ràng buộc trên ký tự cho phép những cách tách token mà tokenizer không bao giờ tạo ra (như `t`, `r`, `ue}` thay vì `true` rồi `}`), và mô hình đánh giá chúng kém hơn cách tách chuẩn, cùng hiện tượng với ranh giới prompt ở mục 7.1, bài 3.

:::question masking-bias

:::question constrained-order

## Bài tập

Bài tập dùng NumPy. `decoding.py` có sẵn các dataclass `Hypothesis`, `Dfa` (với `step` đi qua một chuỗi ký tự) và `Constrained`, hằng `DEAD`, và các hàm `_checked_logprobs`, `_score`. Cần viết:

- `beam_search`: đúng các quy tắc của bài (ứng viên, hòa, EOS trong và ngoài $k$ vị trí đầu, bước cuối, length penalty tính cả EOS, `early_stopping=True` và điều kiện dừng chính xác), cùng hai hàm phụ `_expand` và `_best_possible`.
- `token_table`, `live_states`, `allowed_mask` và `constrained_decode` (greedy hoặc nghịch đảo CDF như bài 1).
- `StopMatcher`: `push` trả về phần văn bản gửi đi được, giữ lại hậu tố dài nhất là tiền tố của một chuỗi dừng; `finish` xả phần còn lại.

Test kiểm tra beam search so với vét cạn khi beam đủ rộng, so với một bản chạy đủ số bước khi dừng sớm, rằng $k = 1$ với `early_stopping=True` là greedy, các ví dụ của bài (câu rỗng với $\alpha = 0$, `early_stopping=True` bỏ lỡ câu tốt hơn, EOS ngoài $k$ vị trí đầu bị bỏ); bảng trạng thái × token so với đi từng ký tự, trạng thái sống khi từ vựng thiếu ký tự, mọi đầu ra khớp biểu thức chính quy, phân phối của token đầu bằng kiểm định chi bình phương; và stop sequence trên các luồng ngẫu nhiên so với một bản tham chiếu xử lý từng ký tự.

:::exercise beam-and-constrained

## Tóm tắt

- Beam search tìm chuỗi có xác suất cao, và với văn bản mở đó thường là câu quá ngắn hay vòng lặp. Beam rộng hơn hay length penalty không sửa tận gốc; nó hợp với tác vụ có một đáp án đúng và độ dài gần cố định.
- Dừng sớm chỉ chính xác khi dùng cận trên thật sự cho giả thuyết đang sống.
- Chuỗi dừng là văn bản, không phải token: khi stream phải giữ lại phần cuối có thể là đầu của nó.
- Ràng buộc bằng bảng trạng thái × token tính trước, chỉ cho phép token dẫn tới trạng thái sống. Che từng bước bảo đảm chuỗi hợp lệ, nhưng phân phối khác với điều kiện hóa trên cả chuỗi.
- Mục 22.1 nói về phía serving.
