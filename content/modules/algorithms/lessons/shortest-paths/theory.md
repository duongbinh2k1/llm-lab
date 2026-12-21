# Đường đi ngắn nhất

BFS tìm đường ít cạnh nhất. Nhưng cạnh thường có **trọng số**: độ trễ giữa hai data center, chi phí truyền một byte giữa hai GPU, thời gian một bước, hay $-\log p$ của một token. Đường ngắn nhất theo tổng trọng số xuất hiện ở những chỗ không ngờ: tokenizer Unigram chọn cách tách từ tốt nhất bằng đúng bài toán này, giải mã Viterbi trong nhận dạng tiếng nói cũng vậy, và beam search là một phiên bản xấp xỉ của nó. Bài này dạy giải thuật Dijkstra (dùng heap của bài trước), vì sao nó sai khi có trọng số âm, Bellman-Ford, đường ngắn nhất trên DAG theo thứ tự topo (bài trước), và cách nhìn việc tách từ hay giải mã như tìm đường trong một đồ thị.

## Bài toán

Cho một đồ thị có hướng, mỗi cạnh $u \to v$ có trọng số $w(u, v)$, và một đỉnh nguồn $s$. Tìm $\text{dist}(v)$, tổng trọng số nhỏ nhất của một đường từ $s$ tới $v$, cho mọi $v$, và một đường đạt được nó. Mọi giải thuật dưới đây dựa trên một thao tác, **nới lỏng** (relax) cạnh $u \to v$:

$$\text{nếu } \text{dist}(u) + w(u, v) < \text{dist}(v) \text{ thì } \text{dist}(v) \leftarrow \text{dist}(u) + w(u, v),\ \text{parent}(v) \leftarrow u.$$

Bắt đầu với $\text{dist}(s) = 0$ và $\infty$ ở mọi chỗ khác; các giải thuật khác nhau ở **thứ tự** nới lỏng. Mảng `parent` lưu đỉnh đứng trước mỗi đỉnh trên đường tốt nhất đã biết; đi ngược theo nó từ đích rồi đảo lại cho đường đi, như với BFS. Cấu trúc này dựa trên một tính chất: mọi đoạn con của một đường ngắn nhất cũng là đường ngắn nhất (nếu đoạn từ $s$ tới $u$ có thể ngắn hơn, thay nó vào thì cả đường ngắn hơn).

:::question path-reconstruct

## Dijkstra

Ý tưởng: lần lượt **chốt** các đỉnh theo khoảng cách tăng dần. Ở mỗi bước, trong các đỉnh chưa chốt, đỉnh có $\text{dist}$ tạm thời nhỏ nhất đã có khoảng cách **đúng**: mọi đường khác tới nó phải đi qua một đỉnh chưa chốt khác, mà đỉnh đó đã không gần hơn, và đi thêm các cạnh **không âm** chỉ làm đường dài thêm. Chốt nó, nới lỏng mọi cạnh đi ra từ nó, lặp lại.

Đỉnh có $\text{dist}$ nhỏ nhất được lấy bằng một min-heap. `heapq` không có thao tác "giảm khóa" (decrease-key), nên dùng **xóa lười** (bài heap): khi tìm được khoảng cách tốt hơn cho $v$, đẩy một mục **mới** $(d, v)$; khi lấy ra một mục của đỉnh đã chốt (một mục cũ, khoảng cách lớn hơn), bỏ qua nó.

```python
import heapq
import itertools


def dijkstra(graph: dict[str, dict[str, float]], source: str) -> dict[str, float]:
    dist = {source: 0.0}
    done: set[str] = set()
    tie = itertools.count()               # equal distances never compare node names
    heap = [(0.0, next(tie), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:                     # a stale entry: skip it
            continue
        done.add(u)
        for v, w in graph.get(u, {}).items():
            if d + w < dist.get(v, float("inf")):
                dist[v] = d + w
                heapq.heappush(heap, (d + w, next(tie), v))
    return dist
```

Mỗi cạnh được nới lỏng tối đa một lần (khi đỉnh đầu của nó được chốt) và đẩy tối đa một mục vào heap, nên heap có tối đa $E + 1$ mục: $O((V + E) \log V)$. Trên một lưới $300 \times 300$ (90 000 đỉnh, 359 000 cạnh), bản Python trên chạy trong khoảng 0,14 giây. Bỏ dòng `continue` thì vẫn ra kết quả đúng, nhưng đỉnh đã chốt bị duyệt cạnh lại mỗi lần một mục cũ của nó được lấy ra; dùng một list và tìm min bằng cách quét thì mỗi lần chọn tốn $O(V)$, tổng $O(V^2)$.

Phần tử thứ hai, bộ đếm, có cùng vai trò như ở bài heap: hai mục có cùng khoảng cách sẽ không bị so tiếp tới tên đỉnh (có thể là đối tượng không so sánh được).

:::question dijkstra-trace

### Trọng số âm làm Dijkstra sai

Lập luận "đỉnh nhỏ nhất đã đúng" dựa hoàn toàn vào việc đi thêm cạnh không làm đường ngắn lại. Với một cạnh âm thì có thể. Ví dụ: $s \to a$ nặng 2, $s \to b$ nặng 3, $b \to a$ nặng $-2$, $a \to t$ nặng 2. Dijkstra chốt $s$ (0), rồi $a$ (2), nới lỏng $a \to t$ cho $t = 4$, rồi chốt $b$ (3) và thấy $a$ có thể là $3 - 2 = 1$, nhưng $a$ đã chốt và cạnh $a \to t$ sẽ không được nới lỏng lại: kết quả $t = 4$, trong khi đường $s \to b \to a \to t$ chỉ dài 3. Với đoạn code ở trên, `dist[a]` vẫn được cập nhật thành 1 (một mục mới vào heap rồi bị bỏ qua), nên kết quả còn tự mâu thuẫn: khoảng cách tới $a$ đúng, nhưng tới $t$, đi qua $a$, thì sai. Không có lỗi nào được báo, chỉ có con số sai, nên một cài đặt tốt kiểm tra trọng số và từ chối cạnh âm.

Cộng một hằng số vào mọi cạnh để hết âm cũng **không** sửa được: nó phạt các đường nhiều cạnh nhiều hơn đường ít cạnh, nên đổi luôn đường ngắn nhất.

## Bellman-Ford

**Bellman-Ford** nới lỏng **mọi** cạnh, lặp lại $V - 1$ lượt. Sau lượt thứ $k$, mọi đường ngắn nhất dùng tối đa $k$ cạnh đã đúng; một đường ngắn nhất không lặp đỉnh có tối đa $V - 1$ cạnh. $O(VE)$: chậm, nhưng đúng với trọng số âm, và nếu lượt thứ $V$ vẫn còn nới lỏng được thì đồ thị có một **chu trình âm** đi tới được từ nguồn, nơi "đường ngắn nhất" không tồn tại vì đi vòng mãi càng ngắn. Trong bài tập, Bellman-Ford chính là cài đặt chậm mà test dùng để kiểm tra Dijkstra của bạn.

:::question negative-weights

## Trên DAG: một lượt theo thứ tự topo

Nếu đồ thị là một DAG, nới lỏng các cạnh theo **thứ tự topo** của đỉnh đầu: khi tới lượt $u$, mọi cạnh đi **vào** $u$ đã được nới lỏng, nên $\text{dist}(u)$ đã đúng. Một lượt $O(V + E)$, không cần heap, và **trọng số âm vẫn được**, vì không có chu trình để đi vòng. Đổi $\min$ thành $\max$ thì được đường **dài** nhất, đúng là phép tính đường găng ở bài trước.

Rất nhiều bài toán "chọn một chuỗi quyết định tốt nhất" là đường đi trên một DAG mà các đỉnh là **vị trí** hay **thời điểm**, vì thời gian chỉ đi một chiều nên không có chu trình. Đó cũng là cầu nối sang bài sau: quy hoạch động trên một dãy chính là tìm đường trên một DAG như vậy.

### Tách từ bằng tokenizer Unigram

Tokenizer **Unigram** (SentencePiece, dùng trong T5, ALBERT, nhiều mô hình đa ngôn ngữ) gán cho mỗi mảnh $x$ trong từ vựng một xác suất $p(x)$ và chọn cách tách một từ thành các mảnh có **tích** xác suất lớn nhất. Dựng một DAG: các đỉnh là các vị trí $0, 1, \dots, n$ giữa các ký tự; mỗi mảnh `word[i:j]` có trong từ vựng là một cạnh $i \to j$. Một cách tách là một đường từ $0$ tới $n$. Lấy trọng số cạnh là $-\log p(x)$:

$$\arg\max \prod_k p(x_k) = \arg\min \sum_k \bigl(-\log p(x_k)\bigr),$$

nên cách tách tốt nhất là **đường ngắn nhất**, và vì $-\log p \ge 0$ mà các cạnh luôn đi tới trước, cả Dijkstra lẫn một lượt theo thứ tự vị trí đều dùng được. Thuật toán này gọi là **Viterbi**. Khác với WordPiece tham lam ở bài cây và trie, Viterbi chắc chắn tìm được cách tách tốt nhất theo mô hình: nó thử ngầm mọi cách tách nhưng chỉ tốn $O(n \cdot L)$ lần tra từ vựng với $L$ là độ dài mảnh dài nhất. Bài tập dùng `dag_shortest_paths` của bạn để tách "unbelievable".

Biến đổi tích xác suất thành tổng $-\log p$ là một mẹo dùng ở khắp nơi: nó biến phép nhân thành phép cộng, tránh tràn số dưới (tích của 200 xác suất $0{,}01$ là $10^{-400}$, nhỏ hơn số float64 dương nhỏ nhất, khoảng $5 \cdot 10^{-324}$, nên thành 0; chương tính toán số sẽ quay lại chuyện này), và biến "xác suất cao nhất" thành "đường ngắn nhất" với trọng số không âm.

:::question unigram-viterbi

### Viterbi và beam search khi giải mã

Khi mô hình sinh ra một dãy, xác suất của token tiếp theo phụ thuộc vào **toàn bộ** tiền tố đã sinh, nên "trạng thái" là cả tiền tố và đồ thị lớn theo hàm mũ: không có Viterbi chính xác. **Beam search** là phiên bản xấp xỉ: ở mỗi bước chỉ giữ $B$ tiền tố có tổng $-\log p$ nhỏ nhất (một top-k trên heap) và bỏ phần còn lại. Nó có thể bỏ sót đường tốt nhất, đổi lại chi phí chỉ là $B$ lần sinh tham lam. Khi số trạng thái hữu hạn và nhỏ, như trong mô hình Markov ẩn, hay một WFST ghép mô hình âm học với một mô hình ngôn ngữ $n$-gram trong nhận dạng tiếng nói, Viterbi lại khả thi, dù trong thực tế vẫn thường kèm cắt tỉa beam để nhanh hơn.

:::question beam-search

## Các biến thể đáng biết

- **0-1 BFS**: trọng số chỉ là 0 hoặc 1. Dùng một `deque`: cạnh nặng 0 đẩy vào **đầu**, nặng 1 đẩy vào **cuối**. $O(V + E)$, không cần heap.
- **A\***: Dijkstra với khóa $\text{dist}(v) + h(v)$, trong đó $h$ là một ước lượng **không vượt quá** khoảng cách thật tới đích (ví dụ khoảng cách đường chim bay trên bản đồ). Để dùng được cách chốt mỗi đỉnh một lần như đoạn code Dijkstra ở trên, $h$ còn phải **nhất quán**: $h(u) \le w(u, v) + h(v)$ với mọi cạnh; đường chim bay thỏa điều này. Vẫn tìm đúng đường ngắn nhất tới **một** đích nhưng xét ít đỉnh hơn nhiều, vì nó ưu tiên hướng về đích.
- **Mọi cặp đỉnh**: Floyd-Warshall $O(V^3)$ cho đồ thị nhỏ và dày, hay chạy Dijkstra từ mỗi đỉnh cho đồ thị thưa.
- **Dừng sớm**: chỉ cần một đích thì dừng Dijkstra ngay khi đích được chốt.

Trong hạ tầng, định tuyến mạng (OSPF chạy Dijkstra trên đồ thị router), chọn đường truyền giữa các GPU khi có nhiều tầng kết nối (NVLink, PCIe, mạng giữa các máy), và lập kế hoạch đặt các tầng của một mô hình lên nhiều thiết bị đều có thể mô hình hóa thành đường ngắn nhất hay biến thể của nó.

:::question algorithm-choice

## Bài tập

Bạn sẽ viết Dijkstra với heap và xóa lười, hàm truy vết đường đi, và đường ngắn nhất trên DAG cho phép trọng số âm. Test so với Bellman-Ford trên hàng trăm đồ thị ngẫu nhiên, đếm số lần duyệt cạnh để chắc mỗi đỉnh chỉ được chốt một lần, và chạy trên một lưới 90 000 đỉnh cùng một đỉnh có 100 000 hàng xóm.

:::exercise dijkstra-routes

## Tóm tắt

- Mọi giải thuật đường ngắn nhất nới lỏng cạnh; chúng khác nhau ở thứ tự nới lỏng. `parent` cho phép khôi phục đường đi.
- Dijkstra chốt đỉnh theo khoảng cách tăng dần bằng heap với xóa lười: $O((V + E) \log V)$, chỉ đúng khi mọi trọng số không âm, và sai một cách im lặng nếu không.
- Bellman-Ford $O(VE)$ xử lý trọng số âm và phát hiện chu trình âm.
- Trên DAG, một lượt theo thứ tự topo cho đường ngắn nhất (cho phép trọng số âm) hay dài nhất trong $O(V + E)$.
- Tích xác suất lớn nhất là tổng $-\log p$ nhỏ nhất: tokenizer Unigram tách từ bằng Viterbi, một đường ngắn nhất trên DAG các vị trí; beam search là phiên bản xấp xỉ khi trạng thái quá lớn.
- 0-1 BFS, A\*, dừng sớm và Floyd-Warshall cho các trường hợp đặc biệt.
