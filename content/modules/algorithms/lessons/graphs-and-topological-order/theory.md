# Đồ thị và thứ tự topo

Rất nhiều thứ trong hệ thống ML thật ra là một đồ thị: các bước của pipeline dữ liệu phụ thuộc nhau, các package phụ thuộc nhau (bộ giải phụ thuộc ở mục 0.3), các phép tính trong một mô hình tạo thành **đồ thị tính toán** mà autograd đi ngược để tính gradient, các văn bản gần trùng nhau nối thành cụm khi khử trùng lặp dữ liệu, các request được định tuyến qua một mạng server. Bài này dạy cách biểu diễn đồ thị trong bộ nhớ, hai cách duyệt nền tảng (BFS và DFS), **thứ tự topo** và cách phát hiện chu trình, **đường găng** của một pipeline, và union-find để gom cụm. Bài sau dùng những thứ này cho đường đi ngắn nhất.

## Khái niệm và cách biểu diễn

Một **đồ thị** gồm các **đỉnh** (node) và các **cạnh** (edge) nối chúng. Cạnh có thể **có hướng** ($u \to v$: "v phụ thuộc u", "u gọi v") hay **vô hướng** (quan hệ đối xứng: "gần trùng nhau"), có thể mang **trọng số** (độ dài, thời gian, chi phí). Ký hiệu $V$ là số đỉnh, $E$ là số cạnh. Một **DAG** (directed acyclic graph) là đồ thị có hướng không có chu trình: không đi theo cạnh mà quay lại được chỗ cũ.

Ba cách lưu trong bộ nhớ:

| Cách | Bộ nhớ | Hỏi "có cạnh $u \to v$?" | Duyệt hàng xóm của $u$ | Dùng khi |
|---|---|---|---|---|
| Ma trận kề $V \times V$ | $O(V^2)$ | $O(1)$ | $O(V)$ | đồ thị nhỏ hay dày; attention mask là một ma trận kề |
| Danh sách kề (`dict[node, list[node]]`) | $O(V + E)$ | $O(\text{bậc})$ | $O(\text{bậc})$ | mặc định cho đồ thị thưa |
| CSR: mảng `offsets` dài $V+1$ và `targets` dài $E$ | $O(V + E)$, liền mạch | $O(\log \text{bậc})$ nếu sắp | $O(\text{bậc})$, tuần tự | đồ thị lớn, cố định; GPU |

Hầu hết đồ thị thật là **thưa**: mỗi đỉnh nối với vài đến vài trăm đỉnh, không phải với mọi đỉnh. Một đồ thị một triệu đỉnh, mười triệu cạnh lưu bằng ma trận kề (mỗi ô một byte) cần $10^{12}$ byte, 1 TB; bằng CSR với chỉ số `int32` cần $4 \cdot (10^6 + 1) + 4 \cdot 10^7 \approx 44$ MB. **CSR** (compressed sparse row) là danh sách kề được "ép phẳng" như bài mảng và cache khuyên: hàng xóm của đỉnh $u$ là `targets[offsets[u]:offsets[u+1]]`, nằm liền nhau. Đây là định dạng của `scipy.sparse.csr_matrix`, của PyTorch Geometric và DGL cho mạng nơ-ron đồ thị, và của các kernel ma trận thưa trên GPU.

:::question graph-memory

## BFS: duyệt theo tầng

**Duyệt theo chiều rộng** (breadth-first search) bắt đầu từ một đỉnh nguồn, thăm mọi hàng xóm của nó, rồi mọi hàng xóm chưa thăm của các hàng xóm đó, từng **tầng** một. Nó dùng một **hàng đợi** FIFO:

```python
from collections import deque


def bfs(graph: dict[str, list[str]], source: str) -> dict[str, int]:
    dist = {source: 0}
    queue = deque([source])
    while queue:
        u = queue.popleft()               # deque: O(1); list.pop(0) would be O(n)
        for v in graph[u]:
            if v not in dist:             # mark when enqueued, not when dequeued
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist
```

Mỗi đỉnh vào hàng đợi đúng một lần, mỗi cạnh được xét một lần (hai lần nếu vô hướng): $O(V + E)$. Tính chất quan trọng: các đỉnh ra khỏi hàng đợi theo thứ tự **khoảng cách tăng dần** tính bằng số cạnh, nên `dist[v]` là **đường đi ngắn nhất theo số cạnh**. Giữ thêm `parent[v] = u` khi gán `dist[v]`, rồi đi ngược từ đích theo `parent` để khôi phục đường đi.

Hai lỗi hay gặp: dùng `list.pop(0)` làm hàng đợi (mỗi lần $O(n)$, bài trước), và đánh dấu đã thăm khi **lấy ra** thay vì khi **đưa vào**: một đỉnh có nhiều hàng xóm cùng tầng sẽ bị đưa vào hàng đợi nhiều lần, trên đồ thị dày thành $O(E)$ phần tử thừa.

:::question bfs-order

## DFS: đi sâu trước

**Duyệt theo chiều sâu** (depth-first search) đi theo một nhánh xa nhất có thể rồi mới quay lui. Viết đệ quy thì ngắn, nhưng Python giới hạn độ sâu đệ quy ở 1000 theo mặc định: DFS đệ quy trên một chuỗi 5000 đỉnh báo `RecursionError`. Tăng giới hạn bằng `sys.setrecursionlimit` chỉ dời vấn đề (và có thể làm tràn ngăn xếp C, crash tiến trình); với đồ thị lớn, viết DFS bằng một **ngăn xếp tường minh**.

DFS trên đồ thị có hướng gán cho mỗi đỉnh một trong ba **màu**:

- **trắng**: chưa thăm;
- **xám**: đang thăm, tức đang nằm trên đường đi hiện tại từ gốc DFS;
- **đen**: đã thăm xong mọi thứ đi được từ nó.

Gặp một cạnh $u \to v$ với $v$ đang **xám** nghĩa là $v$ là tổ tiên của $u$ trên đường hiện tại: một **cạnh ngược** (back edge), và đường từ $v$ xuống $u$ cộng cạnh $u \to v$ là một **chu trình**. Đồ thị có hướng không có chu trình khi và chỉ khi DFS không gặp cạnh ngược nào. Chỉ dùng "đã thăm hay chưa" (hai màu) thì không đủ: gặp lại một đỉnh **đen** (đã xong, từ một nhánh khác) không phải là chu trình, chỉ là hai đường cùng dẫn tới một chỗ, như hình thoi $a \to b \to d$, $a \to c \to d$.

Viết DFS không đệ quy cho đúng có một chỗ khó: một đỉnh chỉ **xong** (đen) sau khi mọi hàng xóm của nó xong, nên ngăn xếp phải nhớ mỗi đỉnh **đã thử tới hàng xóm nào**. Cách gọn là đặt vào ngăn xếp cặp (đỉnh, iterator trên các hàng xóm còn lại); mỗi vòng tiếp tục iterator của đỉnh trên đỉnh ngăn xếp:

```python
WHITE, GRAY, BLACK = 0, 1, 2


def postorder(graph: dict[str, list[str]]) -> list[str]:
    """Every node after everything reachable from it; ValueError on a cycle. No recursion."""
    color = dict.fromkeys(graph, WHITE)
    order: list[str] = []
    for root in graph:
        if color[root] != WHITE:
            continue
        color[root] = GRAY
        stack = [(root, iter(graph[root]))]       # a node and the neighbours it has not tried yet
        while stack:
            node, neighbours = stack[-1]
            for v in neighbours:                  # resume where this node left off
                if color[v] == GRAY:
                    raise ValueError(f"cycle through {node} -> {v}")
                if color[v] == WHITE:
                    color[v] = GRAY
                    stack.append((v, iter(graph[v])))
                    break
            else:                                 # no neighbour left: node is finished
                color[node] = BLACK
                order.append(node)
                stack.pop()
    return order
```

Mỗi đỉnh vào ngăn xếp một lần, mỗi cạnh được iterator đi qua một lần: $O(V + E)$, và chuỗi 100 000 đỉnh không còn là vấn đề. Danh sách `order` là **thứ tự sau** (post-order), dùng ngay ở mục sau.

## Thứ tự topo

Một **thứ tự topo** của một đồ thị có hướng là cách xếp các đỉnh thành một hàng sao cho mọi cạnh $u \to v$ đều có $u$ đứng trước $v$: mọi việc đều làm sau những việc nó phụ thuộc. Thứ tự topo tồn tại **khi và chỉ khi** đồ thị là một DAG; thường có **nhiều** thứ tự hợp lệ.

**Giải thuật Kahn** làm đúng điều người ta làm với một danh sách việc: đếm cho mỗi đỉnh số phụ thuộc chưa xong (bậc vào); đưa mọi đỉnh có số đếm 0 vào một tập "sẵn sàng"; lặp lại: lấy một đỉnh sẵn sàng ra, ghi vào kết quả, giảm số đếm của mọi đỉnh phụ thuộc vào nó, đỉnh nào về 0 thì vào tập sẵn sàng. $O(V + E)$. Nếu kết thúc mà vẫn còn đỉnh chưa được lấy ra, những đỉnh đó nằm trên hoặc phía sau một chu trình: Kahn vừa sắp xếp vừa phát hiện chu trình, không cần đệ quy.

Tập "sẵn sàng" là gì thì quyết định thứ tự **nào** được chọn: một hàng đợi FIFO cho thứ tự theo tầng; một **heap** cho thứ tự nhỏ nhất theo từ điển (ổn định, dễ so sánh giữa các lần chạy, $O(V \log V + E)$: mỗi đỉnh vào và ra heap một lần, mỗi cạnh chỉ giảm một số đếm); một hàng đợi ưu tiên theo độ quan trọng cho một bộ lập lịch.

**Cách DFS**: chạy `postorder` ở trên, nó ghi mỗi đỉnh khi đỉnh chuyển sang **đen**; đảo ngược danh sách đó là một thứ tự topo, vì một đỉnh chỉ xong sau khi mọi đỉnh đi được từ nó đã xong.

:::question topo-valid

### Báo chu trình cho người dùng

"Có chu trình" là một thông báo lỗi tồi; "`tokenize -> shard -> pretrain -> tokenize`" là một thông báo tốt. Để lấy được chu trình: với DFS, khi gặp cạnh ngược tới một đỉnh xám $v$, chu trình là đoạn của đường hiện tại từ $v$ tới đỉnh đang xét. Với Kahn, mọi đỉnh bị kẹt đều chờ ít nhất một đỉnh cũng bị kẹt, nên đi theo phụ thuộc từ một đỉnh bị kẹt (chỉ qua các đỉnh bị kẹt) chắc chắn sẽ quay lại một đỉnh đã đi qua: đoạn từ lần gặp đầu tới lần gặp lại là một chu trình.

:::question kahn-cycle

## Thứ tự topo ở khắp nơi

- **Hệ thống build** (Make, Bazel, CMake/Ninja) và **pipeline dữ liệu** (Airflow, Dagster, `dvc`): mỗi bước là một đỉnh, chạy theo thứ tự topo, chạy song song những bước không phụ thuộc nhau, và chỉ chạy lại những bước nằm phía sau một thay đổi (mục 11.1, bài 2).
- **Cài package**: sau khi bộ giải chọn phiên bản (mục 0.3), installer cài các phụ thuộc trước các package dùng chúng. Phụ thuộc vòng giữa các package có tồn tại (PyPI không cấm), nên installer phải phá vòng khi xếp thứ tự cài thay vì dừng với lỗi.
- **Autograd**: phép tính xuôi tạo một DAG từ đầu vào tới loss. Lan truyền ngược phải tính gradient của một nút sau khi **mọi** nút dùng nó đã gửi gradient về, tức đi theo thứ tự topo **ngược**. Engine autograd của PyTorch đếm số phụ thuộc của mỗi nút rồi chạy các nút sẵn sàng từ một hàng đợi: đúng giải thuật Kahn. Đồ thị có chu trình thì không tính được gradient, vì vậy mạng hồi quy được "trải" theo thời gian thành một DAG.
- **Thứ tự khởi tạo** của các module và service, thứ tự áp dụng migration cơ sở dữ liệu, thứ tự đánh giá công thức trong bảng tính.

:::question autograd-order

## Đường găng: pipeline xong sớm nhất khi nào?

Gán cho mỗi việc một thời lượng. Với số worker không giới hạn, một việc bắt đầu ngay khi việc phụ thuộc xong **muộn nhất** của nó xong:

$$\text{start}(v) = \max_{u \to v} \text{finish}(u), \qquad \text{finish}(v) = \text{start}(v) + d(v).$$

Duyệt theo thứ tự topo thì mọi $\text{finish}(u)$ đã có khi tới lượt $v$: một lượt $O(V + E)$. Thời điểm tất cả xong (**makespan**) bằng độ dài **đường dài nhất** trong DAG tính theo tổng thời lượng, và đường đó là **đường găng** (critical path): làm nhanh bất kỳ việc nào **không** nằm trên nó không rút ngắn được pipeline. Đây là bài toán đường dài nhất, NP-khó trên đồ thị tổng quát, nhưng dễ trên DAG nhờ thứ tự topo.

Ví dụ: tải dữ liệu 30 phút, làm sạch 45, huấn luyện tokenizer 20, tokenize 60, chia shard 10, pretrain 600; song song đó là dựng bộ đánh giá 15 phút sau khi tải. Đường găng là chuỗi dài, $30 + 45 + 20 + 60 + 10 + 600 = 765$ phút tới hết pretrain; dựng bộ đánh giá nhanh gấp đôi cũng không đổi gì. Cùng ý tưởng xuất hiện khi phân tích hiệu năng một bước huấn luyện phân tán: thời gian một bước bằng chuỗi dài nhất của tính toán và giao tiếp không chồng lên nhau được.

Giả định "worker không giới hạn" là quan trọng. Với $p$ worker, chọn lịch ngắn nhất là bài toán NP-khó; cách làm chuẩn là **list scheduling**: chạy Kahn với một hàng đợi ưu tiên, mỗi khi có worker rảnh thì giao việc sẵn sàng có **đường còn lại dài nhất** tới cuối pipeline (việc nằm trên đường găng trước). Makespan của bất kỳ lịch list scheduling nào không quá tổng thời lượng chia cho $p$ cộng độ dài đường găng, tức không quá hai lần tối ưu.

:::question critical-path

## Thành phần liên thông và union-find

Với đồ thị **vô hướng**, một **thành phần liên thông** là một nhóm đỉnh đi được tới nhau. BFS hay DFS từ mỗi đỉnh chưa thăm tìm được mọi thành phần trong $O(V + E)$. Nhưng khi các cạnh **đến dần** (từng cặp một), cấu trúc phù hợp là **union-find** (disjoint set union): mỗi tập được đại diện bằng một gốc; `find(x)` đi theo con trỏ cha tới gốc; `union(x, y)` nối gốc của tập này vào gốc của tập kia.

```python
parent: dict[str, str] = {}


def find(x: str) -> str:
    parent.setdefault(x, x)
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:              # path compression: point everything at the root
        parent[x], x = root, parent[x]
    return root


size: dict[str, int] = {}


def union(x: str, y: str) -> None:
    a, b = find(x), find(y)
    if a == b:
        return
    if size.get(a, 1) < size.get(b, 1):   # union by size: hang the smaller tree under the larger
        a, b = b, a
    parent[b] = a
    size[a] = size.get(a, 1) + size.get(b, 1)
```

Chỉ nén đường thì đã nhanh (khấu hao $O(\log n)$ mỗi thao tác). Thêm **hợp theo kích thước** (hay theo hạng: luôn treo cây nhỏ dưới cây lớn) thì mỗi thao tác tốn thời gian khấu hao $O(\alpha(n))$, với $\alpha$ là hàm Ackermann ngược, không quá 4 với mọi $n$ có thật: hằng số trong thực tế. Ứng dụng điển hình trong ML là **khử trùng lặp gần đúng**: MinHash LSH (mục 9.1, bài 1) cho ra các **cặp** văn bản có lẽ gần trùng; union-find gom các cặp thành **cụm**, rồi giữ một văn bản mỗi cụm. Union-find cũng là cách giải thuật Kruskal tìm cây khung nhỏ nhất.

## Bài tập

Bạn sẽ viết bộ lập lịch cho một pipeline: thứ tự topo bằng Kahn với heap (thứ tự nhỏ nhất theo tên), báo một chu trình thật khi có, và tính thời điểm bắt đầu, makespan và đường găng. Test so với các cài đặt chậm nhưng hiển nhiên đúng trên hàng trăm đồ thị ngẫu nhiên, kiểm tra chu trình được báo là thật, và chạy trên một chuỗi 200 000 việc (không được đệ quy).

:::exercise task-scheduler

## Tóm tắt

- Đồ thị thật thường thưa: dùng danh sách kề, hay CSR khi lớn và cố định; ma trận kề chỉ cho đồ thị nhỏ hay dày.
- BFS dùng hàng đợi (`deque`), đánh dấu khi đưa vào, cho đường ngắn nhất theo số cạnh; $O(V + E)$.
- DFS dùng ngăn xếp (tường minh khi đồ thị sâu); ba màu phân biệt cạnh ngược (chu trình) với hai đường hội tụ.
- Thứ tự topo tồn tại khi và chỉ khi đồ thị là DAG. Kahn vừa sắp vừa phát hiện chu trình; cấu trúc "sẵn sàng" quyết định thứ tự nào. Hãy báo chu trình cụ thể.
- Autograd, build, pipeline, cài package đều chạy theo thứ tự topo.
- Đường găng là đường dài nhất trong DAG có trọng số, tính trong một lượt theo thứ tự topo; chỉ tăng tốc việc trên đường găng mới rút ngắn tổng thời gian.
- Union-find gom cặp thành cụm trong thời gian gần hằng số mỗi thao tác.
