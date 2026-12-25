# Đồng thuận giữa những máy có thể im lặng

Mười hai máy phục vụ cùng một mô hình. Con trỏ `current`, như alias `production` (mục 12.1), cho biết bản đang chạy, và một tiến trình được quyền chuyển nó. Tiến trình ấy có thể hỏng, nên để sẵn hai tiến trình nữa. Ba nơi có thể ghi mà chỉ một nơi được phép. Ai quyết định? Giao cho máy thứ tư thì chỉ dời câu hỏi.

Mục 11.1, bài 2 đã gặp đúng chỗ này: khóa có hạn giờ không bảo đảm người giữ vẫn còn giữ nó. Bài này chữa điều đó, rồi dựng cái nền của một khóa đáng tin: một nhật ký chung.

## Im lặng nói được gì

Bài dùng **mô hình dừng và quay lại**: một máy có thể dừng bất cứ lúc nào, rồi chạy tiếp với những gì đã nằm trên đĩa. Mạng có thể làm mất, lặp, giữ lại, đảo thứ tự tin nhắn, và chia các máy thành hai nhóm không thấy nhau. Tin đã đến thì đúng là tin đã gửi.

Máy A gửi câu hỏi cho B và chờ 5 giây không thấy gì. Có ít nhất bốn cách giải thích: B đã chết; câu hỏi bị mất; B đã làm xong nhưng câu trả lời bị mất; B đang dừng vì thu gom bộ nhớ và sẽ trả lời ở giây thứ sáu. A nhìn thấy cùng một thứ trong cả bốn. **Hạn chờ không phát hiện được máy chết; nó chỉ quyết định khi nào ta thôi chờ.** Đây là trạng thái `unknown` của mục 10.3, bài 2.

Đồng hồ cũng không cứu được: giờ của hai máy khác nhau và có thể nhảy lùi khi được chỉnh, còn đồng hồ đơn điệu chỉ so được trong một máy.

Vì vậy ta tách hai loại lời hứa. **An toàn** (safety): điều sai không bao giờ xảy ra. **Tiến lên** (liveness): điều cần làm rốt cuộc cũng xong.

**Đồng thuận** (consensus) là nhiều máy cùng chọn một giá trị và không đổi ý. Fischer, Lynch và Paterson (1985) chứng minh rằng khi không có giới hạn nào về thời gian, mọi giao thức đồng thuận **tất định** đều có lịch chạy không bao giờ kết thúc, dù chỉ một tiến trình có thể hỏng. Vì vậy an toàn phải đúng **với mọi** thời gian, còn tiến lên được phép dựa vào việc mạng thường nhanh.

## Khóa có hạn giờ

Khóa bình thường sẽ kẹt mãi nếu người giữ chết. **Lease** (mục 22.1, bài 2) chữa điều đó: khóa kèm hạn, ví dụ 10 giây; người giữ phải gia hạn, không gia hạn thì người khác được lấy. Lịch sau làm nó hỏng:

| Giây | A | Dịch vụ khóa | B |
|---|---|---|---|
| 0 | nhận lease, hạn giây 10 | A giữ | |
| 9 | xem đồng hồ: còn hạn, chuẩn bị ghi | | |
| 9,1 | **bị dừng** 6 giây | | |
| 10 | | lease hết hạn | |
| 12 | | B giữ, hạn giây 22 | nhận lease |
| 13 | | | ghi `current = v3` |
| 15,1 | chạy tiếp, ghi `current = v2` | | |

A đã kiểm tra hạn trước khi ghi. Kiểm tra lần nữa cũng vậy: giữa phép kiểm tra và phép ghi luôn có chỗ để bị dừng. HBase từng mắc đúng lỗi này (Kleppmann, 2016).

Lỗi là nơi **nhận** phép ghi không biết A đã thành người giữ cũ. Mỗi lần cấp lease, dịch vụ khóa phát một **fencing token**, số nguyên tăng dần. Mỗi phép ghi kèm token. Kho nhớ token lớn nhất đã nhận và từ chối token nhỏ hơn. A có token 33, B có 34; ở giây 13 kho nhớ 34, ở giây 15,1 nó thấy 33 và từ chối.

Lập luận cần ba giả thiết:

1. Token của lần cấp sau lớn hơn mọi lần cấp trước.
2. Kho so token và ghi dữ liệu trong một thao tác không chia được.
3. Token lớn nhất nằm trên đĩa cùng dữ liệu. Nếu không, kho dừng rồi quay lại sẽ quên số 34 và nhận phép ghi của A.

Khi đó, từ lúc kho nhận một phép ghi mang token $k$, số nó nhớ không bao giờ nhỏ hơn $k$, nên mọi phép ghi mang token nhỏ hơn $k$ đều bị từ chối. Hạn giờ nay chỉ còn lo phần tiến lên.

Có một điều token **không** hứa. Giả sử A tỉnh sớm hơn và ghi ở giây 12,5: kho chưa thấy số 34 nên vẫn nhận. Vì vậy B phải gửi token 34 tới kho trước, từ đó A bị chặn, rồi mới đọc.

Hệ quả:

- Kho không kiểm tra token thì khóa không bảo vệ dữ liệu. Tài liệu etcd v3.6 và mã nguồn thư viện bầu leader của Kubernetes (client-go v0.34.0) đều ghi rõ: tự nó, khóa của họ không bảo đảm chỉ một bên hành động.
- Ở mục 11.1, bài 2, cả phép xóa của bước dọn lẫn phép đổi con trỏ của lần chạy phải mang token, tới cùng một nơi kiểm tra. Thiếu một bên, lần chạy đã mất lease vẫn công bố được tệp vừa bị dọn.
- Phép đọc RDMA ở mục 22.1, bài 2 đi thẳng vào bộ nhớ, không ai kiểm tra token. vLLM 0.35.0 dựa vào thời gian: một giả định. Muốn bảo đảm, bên giữ bộ nhớ phải thu hồi quyền đọc **trước** khi cấp lại khối.

:::question pause-schedule

## Nhiều bản sao và đa số

Dịch vụ khóa nằm trên một máy thì chính nó là điểm hỏng. Chép ra nhiều máy thì tới bao nhiêu máy là xong? Chờ **tất cả** thì một máy chết là dừng. Câu trả lời là **đa số** (majority quorum). Với cụm $M$ máy, đa số là $\lfloor M/2 \rfloor + 1$, và tính chất duy nhất ta cần là:

> Hai đa số bất kỳ luôn có chung ít nhất một máy.

Chứng minh: nếu không chung máy nào, tổng số máy của hai nhóm ít nhất là $2(\lfloor M/2 \rfloor + 1) > M$. Máy chung ấy là nhân chứng cho điều đa số trước đã quyết định.

Muốn chịu được $f$ máy hỏng mà phần còn lại vẫn là đa số thì cần $M - f \ge \lfloor M/2 \rfloor + 1$, tức $M \ge 2f + 1$. Ba máy chịu một, năm máy chịu hai. Bốn máy vẫn chỉ chịu một, lại phải chờ thêm một máy cho mỗi lần ghi.

Đa số một mình chưa đủ. Cho ba bản sao X, Y, Z đang giữ giá trị cũ, mỗi phép ghi và phép đọc hỏi hai máy, người đọc lấy giá trị có số phiên bản lớn hơn:

1. Người ghi bắt đầu ghi giá trị mới. X đã nhận, tin tới Y còn trên đường.
2. Người đọc thứ nhất hỏi X và Y, thấy giá trị **mới**.
3. Sau khi người thứ nhất xong, người đọc thứ hai hỏi Y và Z, thấy giá trị **cũ**.

Tính chất bị vi phạm có tên là **linearizability** (Herlihy và Wing, 1990): mỗi thao tác trông như xảy ra trọn vẹn tại một thời điểm nằm giữa lúc gọi và lúc trả lời, như thể chỉ có một bản sao. Lần đọc thứ nhất đã thấy giá trị mới thì mọi lần đọc bắt đầu sau nó cũng phải thấy.

Người đọc ghi lại giá trị vừa thấy lên một đa số rồi mới trả lời thì sửa được lỗi trên. Còn một việc: hai client cùng đọc phiên bản 7, cùng quyết định ghi phiên bản 8, và mỗi bên được một phần máy nhận. "So sánh rồi thay" của mục 12.1, bài 2 cần các máy đồng ý ai **trước**. Đó là đồng thuận.

:::question stale-read

## Một nhật ký chung

Muốn đồng ý về mọi thứ, chỉ cần đồng ý về **thứ tự các lệnh**. Nếu mỗi máy bắt đầu từ cùng trạng thái và áp dụng cùng dãy lệnh bằng một hàm tất định, mọi máy tới cùng trạng thái. Đó là **máy trạng thái nhân bản** (replicated state machine).

"So sánh rồi thay" nay cũng là một lệnh: "chuyển sang bản 3 nếu vẫn ở bản 1". Hai người cùng gửi (mục 11.1, bài 2) thì lệnh đứng trước thành công, lệnh sau thất bại, và mọi máy thấy như nhau.

Chữ "tất định" có bẫy. Lệnh "cấp lease nếu lease cũ đã hết hạn" cần biết bây giờ là mấy giờ. Nếu mỗi máy tự xem đồng hồ của mình lúc áp dụng, các bản sao sẽ tách nhau vĩnh viễn. Thời điểm phải nằm **trong lệnh**, do người đề xuất ghi vào một lần.

Và vị trí của lệnh "cấp lease" trong nhật ký là một số nguyên chỉ tăng: nó chính là fencing token.

## Raft

Raft (Ongaro và Ousterhout, 2014) giữ nhật ký ấy bằng cách bầu một **leader**: chỉ leader nhận lệnh mới, các máy khác (**follower**) chép theo. Leader đều đặn gửi tin cho họ, rỗng khi không có lệnh mới (**heartbeat**). Chứng minh cuối phần này gọi lại tên các luật in đậm.

### Nhiệm kỳ và lá phiếu

Thời gian chia thành các **nhiệm kỳ** (term) đánh số tăng dần. Mỗi máy nhớ nhiệm kỳ lớn nhất nó từng thấy; mọi tin nhắn đều mang nhiệm kỳ. Thấy số lớn hơn thì theo số ấy và trở về làm follower; nhận yêu cầu mang số nhỏ hơn thì từ chối. Đó là luật **nhiệm kỳ chỉ tăng**.

Follower không nghe tin từ leader trong một khoảng chờ (election timeout) thì thành **ứng viên**: tăng nhiệm kỳ, tự bầu mình và xin phiếu. Mỗi máy bỏ nhiều nhất **một phiếu mỗi nhiệm kỳ**, và được đa số thì thành leader.

*Một nhiệm kỳ có nhiều nhất một leader.* Hai leader thì hai đa số, có chung một máy, và máy đó đã bỏ hai phiếu trong một nhiệm kỳ: trái luật.

Máy dừng, quay lại mà quên lá phiếu thì sẽ bỏ phiếu lần nữa. Vì vậy có luật **ghi đĩa trước khi trả lời**: nhiệm kỳ, lá phiếu và nhật ký phải nằm trên đĩa trước khi máy trả lời, hay tự đếm mình, dựa vào chúng.

### Chép nhật ký

Mỗi mục nhật ký ghi lệnh cùng nhiệm kỳ của leader tạo ra nó. Leader **chỉ nối thêm** vào nhật ký của mình, không xóa hay sửa. Nhiệm kỳ của nó không nhỏ hơn số nào nó từng thấy, nên dọc một nhật ký các nhiệm kỳ không bao giờ giảm.

Khi gửi các mục mới, leader kèm vị trí và nhiệm kỳ của mục **ngay trước** chúng. Follower không có đúng mục đó thì từ chối; leader lùi một bước rồi gửi lại. Khớp rồi, follower chép theo. Gặp chỗ mâu thuẫn, tức cùng vị trí mà khác nhiệm kỳ, nó xóa mục của mình cùng mọi mục sau đó. Nó **chỉ xóa khi mâu thuẫn**, vì một yêu cầu cũ, ngắn hơn, có thể tới muộn.

*Nếu hai nhật ký có mục cùng vị trí và cùng nhiệm kỳ, chúng giống hệt nhau từ đầu tới mục ấy.* Đây là **tính chất khớp**. Chứng minh:

- Một nhiệm kỳ có một leader, và leader chỉ nối thêm, nên tạo nhiều nhất một mục ở mỗi vị trí. Vậy cùng vị trí, cùng nhiệm kỳ thì cùng lệnh.
- Phần phía trước: quy nạp theo từng lần nhật ký đổi. Nhật ký rỗng thì đúng. Leader nối một mục mới thì chưa máy nào khác có mục ở vị trí và nhiệm kỳ ấy. Một lần chép chỉ thành công khi mục ngay trước đã khớp; theo giả thiết quy nạp mọi thứ tới đó đã giống nhau, nên sau khi nối thêm vẫn giống.

### Khi nào một mục được chốt

Một mục **đã chốt** (committed) thì được áp dụng và không bao giờ mất. Muốn vậy leader mới không được thiếu nó, nên lá phiếu có thêm điều kiện **nhật ký đủ mới**: chỉ bầu cho người có nhật ký ít nhất mới bằng mình. So nhiệm kỳ của mục cuối trước, bằng nhau thì so độ dài.

Luật chốt nghe hiển nhiên là: nằm trên đa số thì chốt. Luật ấy **sai**, và đây là lịch chứng minh, theo hình 8 của bài báo. Số trong ngoặc là nhiệm kỳ của mục ở vị trí 1, 2, 3:

| Bước | Sự việc | S1 | S2 | S3 | S4 | S5 |
|---|---|---|---|---|---|---|
| a | S1 là leader nhiệm kỳ 2, chép vị trí 2 tới S2 | [1 2] | [1 2] | [1] | [1] | [1] |
| b | S1 dừng. S5 thắng nhiệm kỳ 3 nhờ S3, S4, nhận một lệnh khác | [1 2] | [1 2] | [1] | [1] | [1 3] |
| c | S5 dừng. S1 thắng nhiệm kỳ 4, nhận lệnh mới, chép tiếp mục cũ tới S3 | [1 2 4] | [1 2] | [1 2] | [1] | [1 3] |
| d | S1 dừng. S5 thắng nhiệm kỳ 5 nhờ S2, S3, S4, chép mục của nó | [1 2 4] | [1 3] | [1 3] | [1 3] | [1 3] |

Ở bước c, mục (vị trí 2, nhiệm kỳ 2) nằm trên S1, S2, S3: đa số. Chốt nó thì tới bước d nó bị ghi đè trên S2 và S3. Phiếu của hai máy ấy hợp lệ: mục cuối của S5 mang số 3, của họ mang số 2. Chép lại trong nhiệm kỳ 4 không đổi số 2 của mục cũ.

Luật đúng là **chốt trong nhiệm kỳ hiện tại**: leader chỉ chốt bằng cách đếm đối với mục mang nhiệm kỳ của chính nó; các mục đứng trước được chốt theo. Nếu ở bước c S1 chép được cả mục nhiệm kỳ 4 lên S2 và S3, hai máy ấy sẽ từ chối S5, và S5 không còn đa số nào. Lúc đó vị trí 2 và 3 cùng chốt.

Mọi yêu cầu mang theo vị trí đã chốt của leader. Follower chốt theo, nhưng **chỉ phần đã khớp**, tức không vượt mục cuối mà yêu cầu ấy xác nhận: phía sau có thể là mục thừa từ một leader cũ.

:::question command-path

### Vì sao các luật ấy đủ

Cần chứng minh: *một mục $e$ mang nhiệm kỳ $t$, được leader nhiệm kỳ $t$ (gọi là $L_t$) chốt bằng cách đếm, có trong nhật ký của mọi leader nhiệm kỳ sau $t$ ngay từ lúc thắng cử.* Leader chỉ nối thêm, nên có lúc ấy thì có mãi.

Giả sử không. Trong các nhiệm kỳ sau $t$ mà leader thiếu $e$, lấy nhiệm kỳ **nhỏ nhất**, gọi là $u$, và leader của nó là $L_u$. Vậy leader của mọi nhiệm kỳ nằm giữa $t$ và $u$ đều có $e$.

1. **Có nhân chứng** (*hai đa số giao nhau*). $e$ nằm trên đĩa của một đa số; $L_u$ được một đa số bầu. Gọi $V$ là một máy chung.
2. **$V$ có $e$ trước, bầu sau** (*nhiệm kỳ chỉ tăng, ghi đĩa trước khi trả lời*). Nếu $V$ bầu trước thì nhiệm kỳ của nó đã là $u > t$, dù có dừng rồi quay lại, và nó không nhận hay tạo mục nhiệm kỳ $t$ nữa.
3. **Lúc bầu, $V$ vẫn còn $e$** (*ghi đĩa, chỉ xóa khi mâu thuẫn, chỉ nối thêm, tính chất khớp*). $V$ có dừng thì $e$ vẫn trên đĩa. Giữa hai việc, $V$ chỉ nhận yêu cầu của các leader nhiệm kỳ từ $t$ tới $u - 1$, và họ đều có $e$. Theo tính chất khớp, nhật ký của $V$ giống của họ từ đầu tới $e$, nên không có chỗ mâu thuẫn nào ở $e$ hay trước $e$ để xóa. Nếu chính $V$ làm leader, nó chỉ nối thêm.
4. **So hai mục cuối** (*nhật ký đủ mới*). $V$ đã bầu, nên nhật ký của $L_u$ ít nhất mới bằng của $V$. Gọi $z$ là nhiệm kỳ mục cuối của $V$. Có hai trường hợp.

**Trường hợp 1: mục cuối của $L_u$ cũng mang $z$.** Khi đó nhật ký của $L_u$ dài ít nhất bằng của $V$. Hai mục cuối do cùng leader nhiệm kỳ $z$ tạo. Theo tính chất khớp, cả hai nhật ký đều là phần đầu của nhật ký leader ấy, và phần dài hơn chứa phần ngắn hơn. Vậy $L_u$ có $e$: mâu thuẫn.

**Trường hợp 2: mục cuối của $L_u$ mang nhiệm kỳ $w > z$.** Ta kẹp $w$ giữa $t$ và $u$:

- $w > t$. Mục cuối của $V$ đứng ở $e$ hoặc sau $e$, mà nhiệm kỳ dọc nhật ký không giảm, nên $z \ge t$. Đây là chỗ dùng luật *chốt trong nhiệm kỳ hiện tại*: $e$ mang chính số $t$.
- $w < u$. Lúc xin phiếu, $L_u$ chưa tạo mục nào của nhiệm kỳ $u$.

Vì $u$ nhỏ nhất, leader nhiệm kỳ $w$ có $e$ từ khi thắng cử. Nó chỉ nối thêm, nên mọi mục nó tạo, kể cả mục cuối của $L_u$, đứng **sau** $e$. Theo tính chất khớp, $L_u$ giống leader ấy từ đầu tới mục cuối của mình, nên cũng có $e$: mâu thuẫn. Vậy không có $u$ nào như thế.

Thử với mục cũ của hình 8. Leader đếm nó là S1 ở nhiệm kỳ $t = 4$, nhưng nó mang số 2. Lấy $u = 5$, $L_u$ là S5, $V$ là S3. Bước 1 tới 3 vẫn đúng. Tới bước 4 thì $z = 2$, không còn $z \ge t$, và S5 thắng với $w = 3 < t$. Chữ "nhỏ nhất" chỉ nói về các leader **sau** nhiệm kỳ 4; leader nhiệm kỳ 3 đúng là không có mục ấy.

Hai hệ quả. Các mục trước $e$ cũng an toàn: theo tính chất khớp, leader nào có $e$ thì có cả phần trước nó. Và *hai máy không bao giờ áp dụng hai lệnh khác nhau ở cùng vị trí*: máy chỉ áp dụng phần đã chốt và đã khớp với một leader, mà từ lần chốt đầu tiên mọi leader sau có cùng mục ở đó. Không bước nào nhắc tới đồng hồ.

:::question figure-eight

## Bỏ một luật thì mất gì

Ta bỏ lần lượt một luật khỏi lời giải của bài tập rồi chạy 20 000 lịch ngẫu nhiên: năm máy, 60 vòng, mỗi vòng chỉ một nhóm máy thấy nhau, tin bị mất, lặp, đảo, có ít nhất 60 % khả năng một máy ứng cử và 30 % một máy dừng rồi quay lại. Số lịch vi phạm an toàn:

| Luật bị bỏ | Số lịch hỏng |
|---|---|
| không bỏ luật nào | 0 |
| nhật ký đủ mới | 15 564 |
| lá phiếu nằm trên đĩa | 1 305 |
| chốt trong nhiệm kỳ hiện tại | 97 |
| follower chỉ chốt phần đã khớp | 6 |

Ba luật khác (một phiếu mỗi nhiệm kỳ, so mục ngay trước, chỉ xóa khi mâu thuẫn): từ 1 372 tới 14 673. Con số thuộc về bộ sinh lịch, nhưng hai dòng cuối dạy một điều: chạy thử không thấy lỗi là bằng chứng yếu; cần chứng minh và lịch dựng tay.

:::question rule-roles

## Đọc, thử lại, tiến lên

**Đọc.** Leader cũ bị cắt khỏi mạng chưa biết mình đã bị thay, nên có thể trả lời bằng dữ liệu cũ. Muốn đọc linearizable thì có ba bước: ghi lại vị trí đã chốt; hỏi một đa số xem mình còn là leader không; áp dụng tới vị trí ấy rồi mới trả lời. Leader vừa được bầu chưa biết các mục cũ đã chốt tới đâu, vì nó không được đếm chúng; nó phải chốt trước một mục rỗng của nhiệm kỳ mình. etcd v3.6 mặc định đọc linearizable; lựa chọn `serializable` nhanh hơn nhưng có thể cũ.

**Thử lại.** Leader chốt rồi chết trước khi trả lời; client gửi lại, và lệnh vào nhật ký hai lần. Khóa idempotency (mục 10.3, bài 2) nằm trong lệnh giúp máy trạng thái nhận ra và trả lại kết quả cũ.

**Tiến lên.** Nhiều máy cùng xin phiếu một lúc có thể chia phiếu mãi. Raft chọn khoảng chờ **ngẫu nhiên**, bài báo gợi ý 150–300 ms, để thường có một máy tỉnh trước.

**Giá.** Một lần chốt cần một lượt đi về tới đa số, cộng thời gian ghi đĩa; những máy chậm hơn đa số không bị chờ. Nếu mỗi lần chốt mất 2,5 ms và làm lần lượt thì được 400 lệnh mỗi giây.

:::question commit-rate

## Cụm phục vụ cần đồng thuận ở đâu

Không thể chạy đồng thuận ở mỗi token. Nó dành cho trạng thái **nhỏ, hiếm đổi, và sai thì hỏng thật**:

| Trạng thái | Cần đồng thuận? | Vì sao |
|---|---|---|
| bản mô hình nào đang chạy | có | hai nơi cùng chuyển thì các máy chạy lẫn hai bản |
| ai được thêm và tắt máy | có, và nơi tắt máy phải kiểm tra token | hai bên cùng tắt máy |
| tải và tiền tố trong cache từng máy | không | cũ rất nhanh, sai chỉ làm chậm |
| KV của một request | không | tính lại được từ prompt và các token đã gửi |

Phép thử là hỏi: *nếu số liệu này cũ, ta mất gì?* Mất chút tốc độ thì đừng trả giá đồng thuận (bài 2).

Đừng để **đường phục vụ** phụ thuộc vào kho đồng thuận. Khi mất đa số, kho dừng nhận lệnh; các máy phục vụ phải tiếp tục với cấu hình cuối cùng chúng biết.

:::question needs-consensus

## Bài tập

Bạn viết phần lõi của Raft trong `raft.py`, rồi đặt một lease lên trên nó. Mỗi hàm nhận một tin và trả về các tin cần gửi, nên mọi lịch chạy đều lặp lại được.

- `majority`, `log_is_current`: hai phép so mà cả chứng minh dựa vào.
- `RaftNode`: bầu cử, chép nhật ký, luật chốt.
- `apply_lease`, `FencedStore.write`: máy trạng thái của lease, và nơi token được kiểm tra.

Test kiểm tra từng luật bằng lịch dựng tay, trong đó có hình 8, rồi chạy hàng trăm lịch ngẫu nhiên với tin mất, lặp, đảo và máy dừng: không được có hai leader cùng nhiệm kỳ, hai nhật ký trái tính chất khớp, hay hai máy chốt khác nhau. Khi mạng lành lại, cụm phải chốt được lệnh mới. Lease được thử với đồng hồ chậm, gia hạn muộn và người giữ cũ ghi sau khi đổi leader.

:::exercise raft-log

## Tóm tắt

- Im lặng không phân biệt được máy chết với máy chậm (mục 10.3, bài 2). An toàn phải đúng với mọi thời gian.
- Lease không chặn được người giữ cũ. Fencing token thì được, nếu nơi nhận phép ghi kiểm tra nó và nhớ số lớn nhất trên đĩa (mục 11.1, bài 2).
- Hai đa số luôn chung một máy. Raft dựa vào đó: một phiếu mỗi nhiệm kỳ, khớp mục ngay trước, chỉ bầu cho nhật ký đủ mới, chỉ đếm để chốt mục của nhiệm kỳ hiện tại.
- Đồng thuận dành cho trạng thái nhỏ, hiếm đổi và sai thì hỏng, không dành cho tải và cache (bài 2).
