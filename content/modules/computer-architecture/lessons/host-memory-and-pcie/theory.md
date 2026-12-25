# Bộ nhớ máy chủ và PCIe

Trọng số của Llama 3 8B chiếm 16 GB trong RAM. Muốn chạy, chúng phải sang GPU. Tính từ băng thông đo ở dưới, việc đó mất ít nhất 1,2 giây nếu bộ nhớ nguồn được chuẩn bị đúng cách, và từ 1,7 tới hơn 3 giây nếu không. Cũng trên máy đó, 1 MiB dữ liệu mất 0,14 ms khi chép một lần, và 15 ms khi chia thành 256 mảnh: chậm hơn 100 lần, dù số byte bằng nhau.

Câu hỏi của bài: **chép $m$ byte giữa máy chủ (host) và GPU mất bao lâu, và điều gì quyết định con số đó?** Có hai phần, tốc độ của đường truyền và chi phí cố định của mỗi lần chép. Các mục sau dùng lại cả hai: nạp trọng số, đẩy KV cache ra RAM (mục 18.1, bài 3), lấy token về CPU sau mỗi bước (mục 17.1, bài 1).

## Đường đi của một byte

GPU rời là một thiết bị cắm vào máy chủ qua bus **PCIe** (PCI Express). Một byte từ RAM tới bộ nhớ GPU đi qua: thanh RAM, bộ điều khiển bộ nhớ của CPU, đầu PCIe phía CPU (**root complex**), các làn dây, rồi đầu PCIe phía GPU. Bên GPU, các đơn vị chuyên chép gọi là **copy engine** đọc và ghi RAM của máy chủ mà không cần CPU chuyển từng byte. Cách đó gọi là **DMA** (direct memory access).

Đoạn hẹp nhất quyết định tốc độ. Với máy đo của bài:

| Đoạn | Băng thông | Nguồn |
|---|---|---|
| RAM của máy chủ | tối đa 76,8 GB/s | Trang sản phẩm Core i5-14400F của Intel (DDR5-4800, hai kênh); loại RAM đang lắp thì không rõ |
| PCIe, một chiều | 15,75 GB/s | Tính ở phần dưới |
| Bộ nhớ của RTX 5060 Ti | 448 GB/s | Mục 13.2, bài 2 |

PCIe hẹp hơn bộ nhớ GPU 28 lần. Một mô hình không vừa VRAM, phải đọc trọng số qua PCIe ở **mỗi** token, thì mỗi byte đọc theo đường đó chậm hơn chừng ấy lần. Offload trọng số cứu được chương trình khỏi OOM, không cứu được tốc độ.

## PCIe: từ GT/s tới byte dùng được

Một link PCIe gồm nhiều **làn** (lane): ×1, ×4, ×8, ×16. Mỗi làn truyền độc lập theo hai chiều. Mỗi **thế hệ** đặt ra số lần truyền mỗi giây trên một làn: 8, 16, 32 GT/s cho thế hệ 3, 4, 5, mỗi lần một bit. Thế hệ 4 còn được viết là Gen 4 hay PCIe 4.0.

Không phải bit nào cũng là dữ liệu. Ba thế hệ này mã hóa **128b/130b**: cứ 130 bit trên dây chở 128 bit. Vậy **tốc độ đường truyền** (line rate) của một chiều là

$$W_\text{dây} = \frac{\text{GT/s} \times \text{số làn} \times \tfrac{128}{130}}{8}\ \text{byte/s}.$$

Với thế hệ 4, 8 làn: $16 \cdot 10^9 \cdot 8 \cdot \tfrac{128}{130} / 8 = 15{,}75$ GB/s.

Dữ liệu còn được cắt thành gói, và mỗi gói mang thêm header, số thứ tự, mã kiểm lỗi. Theo mô hình của Neugebauer và cộng sự (SIGCOMM 2018), với phần dữ liệu tối đa 256 byte mỗi gói, một giá trị thường gặp:

- GPU **ghi** vào RAM (GPU → máy chủ): mỗi gói thêm 24 byte, còn $256/280 = 91{,}4$ %.
- GPU **đọc** từ RAM (máy chủ → GPU): dữ liệu trở về trong các gói trả lời, mỗi gói thêm 20 byte, còn $256/276 = 92{,}8$ %.

Đó là trần. Các gói xác nhận và điều khiển luồng còn lấy thêm một phần.

| Thế hệ | ×4 | ×8 | ×16 | Trần của dữ liệu ở ×16, ghi / đọc |
|---|---|---|---|---|
| 3 | 3,94 | 7,88 | 15,75 | 14,4 / 14,6 |
| 4 | 7,88 | 15,75 | 31,51 | 28,8 / 29,2 |
| 5 | 15,75 | 31,51 | 63,02 | 57,6 / 58,4 |

(GB/s, một chiều. Mỗi thế hệ gấp đôi thế hệ trước, nên ×8 của thế hệ này bằng ×16 của thế hệ trước.)

:::note
**Đọc quảng cáo cho đúng.** Trang H100 của NVIDIA ghi "PCIe Gen5: 128GB/s". Con số đó cộng cả hai chiều và chưa trừ mã hóa: $2 \times 64$. Cho một lần chép theo một chiều, con số để tính là 63 GB/s, và trần của dữ liệu khoảng 58 GB/s.
:::

:::question link-line-rate

### Máy của bạn thật sự có gì

Card, bo mạch và CPU đều có giới hạn riêng, và link chạy ở mức **thấp nhất** trong số đó. `nvidia-smi -q` cho biết từng giới hạn. Các giá trị ghi lại trên máy đo (không phải bản in nguyên văn):

| Trường | Thế hệ | Số làn |
|---|---|---|
| Current: link đang dùng | 4 | 8 |
| Device Max: card | 5 | |
| Host Max: máy chủ | 4 | |
| Link Width Max | | 16 |

Card hỗ trợ thế hệ 5, máy chủ dừng ở thế hệ 4. Trang của NVIDIA không ghi số làn; các hãng làm card như MSI ghi "Gen 5 x16 (uses x8)": khe cắm dài ×16 nhưng chỉ tám làn được nối. Vậy link thật là Gen 4 ×8, **15,75 GB/s**, bằng một nửa con số bạn sẽ tính nếu tin số làn tối đa mà driver báo.

Đọc hai giá trị `Current` trong lúc đang chép, vì driver có thể hạ thế hệ của link khi GPU rảnh để tiết kiệm điện. Một card nằm nhầm ở khe ×4 không báo lỗi gì.

:::question read-nvidia-smi

## DMA và bộ nhớ pinned

Copy engine làm việc với địa chỉ **vật lý**, không với địa chỉ ảo của tiến trình. Bài 1 cho thấy vì sao đó là vấn đề: kernel có quyền đổi khung của một trang bất kỳ lúc nào. Trang có thể chưa có khung (chưa ai chạm), bị đưa ra swap, hay bị dời đi để gom huge page. Nếu điều đó xảy ra giữa lúc copy engine đang đọc, GPU sẽ đọc nhầm dữ liệu của người khác.

Bộ nhớ **pinned** (hay page-locked) là bộ nhớ mà kernel đã hứa giữ nguyên khung. Bộ nhớ thường gọi là **pageable**. Muốn chép từ bộ nhớ pageable, driver phải đi đường vòng: chép từng phần (chunk) sang một vùng pinned của riêng nó, gọi là **vùng trung chuyển** (staging buffer), rồi cho copy engine đọc từ đó. Mỗi byte đi qua RAM thêm một lượt, và CPU phải làm việc đó.

Chép 1 GiB trên RTX 5060 Ti, Gen 4 ×8:

| Bộ nhớ máy chủ | Máy chủ → GPU | GPU → máy chủ |
|---|---|---|
| Pinned | **13,5 GB/s** (13,5–13,6) | **14,2 GB/s** (14,2–14,3) |
| Pageable | 9,4 GB/s (9,2–9,5) | 10,2 GB/s (9,1–10,4) |

(`dst.copy_(src)` rồi `torch.cuda.synchronize()`, PyTorch 2.16.0, driver 616.92, WSL2; trung vị của ba vòng xen kẽ, mỗi vòng 15 lần sau 5 lần khởi động; trong ngoặc là khoảng của ba trung vị.)

Pinned đạt 86 % và 90 % của tốc độ đường truyền, sát trần 92,8 % và 91,4 % ở phần trước. Bài không có số đo nào trên H100 với Gen 5 ×16. Khi cần ước lượng, có thể lấy 0,86 × 63 = 54 GB/s, nhưng phải ghi rõ đó là ngoại suy từ một máy khác.

### Mô hình của trạm trung chuyển

Mỗi byte đi hai chặng: CPU chép vào vùng pinned ở tốc độ $W_\text{chép}$, rồi link chở đi ở $W_\text{link}$. Chỉ có **một** vùng trung chuyển thì hai chặng không chồng nhau được, vì CPU phải chờ link đọc xong mới đổ chunk kế tiếp. Thời gian cộng lại:

$$W_\text{1 vùng} = \frac{1}{1/W_\text{chép} + 1/W_\text{link}}.$$

Với **hai** vùng, CPU đổ vùng này trong khi link đọc vùng kia. Đó là một pipeline hai tầng, và bản chép lớn tiến tới tốc độ của tầng chậm hơn, $\min(W_\text{chép}, W_\text{link})$. Vùng thứ ba không đổi giới hạn đó.

Tầng nào chậm hơn? Câu trả lời không cố định. Hai buổi đo cho hai tốc độ CPU chép vào vùng pinned rất khác nhau:

| | $W_\text{chép}$ | Một vùng | Hai vùng | Tầng chậm hơn |
|---|---|---|---|---|
| Buổi 1: chép cả 256 MiB một lần | 16,3 GB/s | 7,3 GB/s | 13,2 GB/s | link |
| Buổi 2: chép từng chunk 4 MiB | 4,9 GB/s | 3,6 GB/s | 4,9 GB/s | CPU |

(Hai cột giữa là mô hình, với $W_\text{link} = 13{,}2$ GB/s.) Hai buổi khác nhau cả cách chép, nên bảng không nói được nguyên nhân. Nhưng cùng một lệnh `copy_` từ bộ nhớ pageable cũng dao động: 30 ms ở buổi 1, 51–56 ms ở buổi 2, trong khi link gần như không đổi. Vậy 9,4 GB/s ở bảng trên chỉ đúng cho buổi đo đó.

Tự viết trạm trung chuyển ở buổi 2, với chunk 4 MiB:

| 256 MiB | Mô hình | Đo (ba vòng) |
|---|---|---|
| Chỉ CPU chép vào vùng pinned | | 54–57 ms |
| Chỉ link chở | | 22–23 ms |
| Một vùng | 78 ms | 83–88 ms |
| Hai vùng | 55 ms | 72–73 ms |
| Bốn vùng | 55 ms | 71–74 ms |
| `copy_` của driver, từ bộ nhớ pageable | | 51–56 ms |

(Mô hình ở đây tính thêm $\alpha = 41$ µs cho mỗi chunk.) Hai điều mô hình nói đúng: hai vùng nhanh hơn một, và bốn vùng không nhanh hơn hai. Nhưng với $W_\text{chép}$ đã đo, nó là **cận dưới** cho vòng lặp của ta: bản hai vùng chậm hơn khoảng 30 %, và bài chưa tìm ra phần dư nằm ở đâu. Nó cũng không dự đoán được driver, vốn chép theo cách riêng: ở buổi 2 driver nhanh ngang mô hình hai vùng, còn ở buổi 1 nó đạt 8,8 GB/s, nằm giữa một vùng và hai vùng. Hàm `staged_copy_time` trong bài tập tính mô hình này cho mọi số vùng.

:::question staging-rate

:::question transfer-order

### Pin một lần, dùng nhiều lần

Pin cũng là một việc nặng: kernel phải cấp đủ khung, khóa từng trang, và driver ghi nhận chúng với GPU. Gọi `.pin_memory()` trên một tensor 256 MiB (nó xin một vùng pinned mới rồi chép vào) mất 86 ms, còn lần chép sang GPU mà nó giúp chỉ mất 20–23 ms, và chép thẳng từ bộ nhớ pageable mất 30–56 ms. Vì vậy `x.pin_memory().to("cuda")` cho một tensor dùng một lần **chậm hơn** `x.to("cuda")`. 86 ms là giá của một vùng mới; PyTorch giữ các vùng pinned đã trả để cấp lại, nên lần gọi sau rẻ hơn, nhưng vẫn tốn một lượt CPU chép. Cách đúng là xin vài vùng pinned lúc khởi động rồi dùng lại mãi.

`DataLoader(pin_memory=True)` hợp lý khi có worker (`num_workers > 0`): việc pin chạy ở một luồng riêng, song song với huấn luyện, và mỗi worker chuẩn bị trước 2 batch theo mặc định (`prefetch_factor`). Với `num_workers=0`, mặc định của PyTorch, việc pin chạy ngay trong vòng lặp huấn luyện.

Đừng pin mọi thứ. Trang pinned không thể đưa ra swap hay dời đi, nên pin quá nhiều làm phần còn lại của máy thiếu RAM; và trên WSL2, NVIDIA ghi rõ lượng bộ nhớ pinned mà ứng dụng xin được bị giới hạn.

:::question pinned-why

## Chi phí cố định của mỗi lần chép

Với bản chép nhỏ, phần lớn thời gian không phải là truyền byte mà là chuẩn bị: PyTorch gọi driver, driver ghi lệnh cho GPU, GPU chạy, CPU chờ tín hiệu xong. Mô hình đơn giản nhất có hai hằng số:

$$t(m) = \alpha + \frac{m}{W_\text{link}}$$

Máy chủ → GPU, bộ nhớ pinned:

| $m$ | Đo được | Tốc độ thật $m / t$ |
|---|---|---|
| 4 KiB | 40 µs | 0,10 GB/s |
| 64 KiB | 50 µs | 1,3 GB/s |
| 1 MiB | 125 µs | 8,4 GB/s |
| 16 MiB | 1,34 ms | 12,5 GB/s |
| 1 GiB | 79,4 ms | 13,5 GB/s |

Khớp mô hình bằng bình phương tối thiểu trên sai số **tương đối**: với sai số tuyệt đối, dòng 1 GiB quyết định tất cả và $\alpha$ thành vô nghĩa. Mười cỡ đã đo cho $\alpha = 41$ µs, $W_\text{link} = 13{,}2$ GB/s, sai nhiều nhất 9 %. Bảng trên in năm cỡ; bài tập khớp riêng năm cỡ đó và ra 42 µs, 13,1 GB/s.

Cỡ mà tại đó hai số hạng bằng nhau là $\alpha\, W_\text{link} \approx 0{,}5$ MB; ở cỡ này bạn chỉ nhận được một nửa băng thông. Dưới đó, thời gian do **số lần chép** quyết định; trên đó, do **số byte**. Hai loại dữ liệu của một bộ phục vụ LLM nằm ở hai phía:

- **Token id của một bước.** Batch 64 chuỗi, mỗi id 8 byte: 512 byte, tốn đúng $\alpha$. Lấy từng token bằng 64 lần `.item()` thì tốn 64 lần $\alpha$, khoảng 2,6 ms, đáng kể so với một bước decode vài chục ms. Chọn token trên GPU, rồi chép cả vector về một lần.
- **KV cache.** Một token của Llama 3 8B chiếm $\kappa = 131\,072$ byte cache, ứng với 9,7 µs ở 13,5 GB/s. 8 192 token là 1 GiB, 79 ms. Ở đây $\alpha$ không đáng kể, miễn là các khối được gộp thành những lần chép lớn.

Đo trực tiếp việc gộp, với 1 MiB dữ liệu pinned (một buổi đo khác bảng trên, nên 1 MiB mất 0,14 ms thay vì 0,125 ms):

| Cách chép | Thời gian |
|---|---|
| 256 lần, mỗi lần 4 KiB, chờ từng lần | 15,0 ms |
| 256 lần, `non_blocking=True`, chờ một lần ở cuối | 2,5 ms |
| Gộp thành một tensor 1 MiB, chép một lần | 0,14 ms |

(Mô hình dự đoán khoảng 10,6 ms cho dòng đầu; buổi đo này chậm hơn 40 %, nên hãy coi $\alpha$ là một cỡ độ lớn.) Không chờ từng lần đã nhanh hơn 6 lần. Bản đã gộp còn nhanh hơn 17 lần nữa; tính cả việc CPU gộp 1 MiB ở 5–16 GB/s (0,06–0,21 ms) thì còn khoảng 7–12 lần.

$\alpha$ ở đây là chi phí của một lần chép **bằng PyTorch, có chờ, trong WSL2**, không phải độ trễ của dây PCIe, vốn nhỏ hơn nhiều. Mục 22.1, bài 1 dùng cùng công thức cho NVLink và mạng, với $\alpha$ khác hẳn về bản chất.

:::question small-copies

## `non_blocking` và lỗi nó mang tới

`gpu.copy_(cpu, non_blocking=True)` cho CPU đi tiếp ngay khi lệnh chép đã được xếp hàng. Với bản chép lớn, nó chỉ trả về sớm khi phía máy chủ là bộ nhớ pinned. Với 256 MiB:

| Nguồn | Lời gọi trả về sau | Bản chép xong sau |
|---|---|---|
| Pinned, `non_blocking=True` | 0,14 ms | 21 ms |
| Pinned, mặc định | 21 ms | 21 ms |
| Pageable, `non_blocking=True` | 38 ms | 38 ms |

Ở dòng cuối, CPU vẫn chờ trọn bản chép.

Dòng đầu mang theo một nghĩa vụ. Trong 21 ms đó copy engine đang **đọc** vùng nguồn, và không gì ngăn bạn ghi đè lên nó. (Xóa tensor thì an toàn: PyTorch chờ bản chép xong mới cấp lại vùng đó.) Đoạn sau trông vô hại:

```python
gpu.copy_(staging, non_blocking=True)
staging.fill_(7)          # reuse the pinned buffer for the next batch: too early
```

Chạy 10 lần với 256 MiB, 8 lần có dữ liệu mới lọt vào bản trên GPU. Ở lần chạy thứ mười, 0,2 % số byte bị sai. Không có exception nào, và phép kiểm tra vài phần tử đầu rất dễ bỏ sót tỉ lệ đó.

Chiều ngược lại cũng vậy: sau `cpu.copy_(gpu, non_blocking=True)` với `cpu` là bộ nhớ pinned, hay `x = gpu.to("cpu", non_blocking=True)`, đọc ngay có thể thấy dữ liệu chưa chép xong. Luật chung cho cả hai chiều: **không ghi vùng nguồn, không đọc vùng đích, cho tới khi biết bản chép đã xong**. Cách biết là một sự kiện (event):

```python
done = torch.cuda.Event()
gpu.copy_(staging, non_blocking=True)
done.record()
...                       # other work that does not touch staging
done.synchronize()        # now staging may be reused
```

`torch.cuda.synchronize()` cũng đúng, nhưng chờ mọi việc trên GPU.

:::question non-blocking-bug

## Chép trong lúc GPU đang tính

Copy engine tách rời các đơn vị tính, nên GPU có thể nhận dữ liệu của bước sau trong khi tính bước hiện tại. Gọi thời gian chép và tính của một bước là $t_x$ và $t_c$. Với **một** vùng nhớ trên GPU, bước sau phải chờ bước trước tính xong mới được ghi đè: mỗi bước tốn $t_x + t_c$. Với **hai** vùng thay phiên nhau, một vùng nhận dữ liệu khi vùng kia đang được dùng. Mỗi việc nối tiếp chính nó, nên nhịp là của việc chậm hơn:

$$t_\text{tuần tự} = n_b\,(t_x + t_c), \qquad t_\text{chồng} = n_b \max(t_x, t_c) + \min(t_x, t_c)$$

với $n_b$ bước đều nhau; số hạng cuối là phần không chồng được ở hai đầu.

`non_blocking=True` chưa đủ để có sự chồng đó. Các lệnh trong cùng một **stream** (hàng đợi lệnh của GPU) chạy lần lượt, và mặc định PyTorch xếp mọi lệnh vào một stream. Bản chép phải nằm ở stream riêng, và khi đó ba lần chờ giữ cho dữ liệu đúng:

```python
copies = torch.cuda.Stream()
staging = [torch.empty(n, dtype=torch.uint8).pin_memory() for _ in range(2)]
gpu = [torch.empty(n, dtype=torch.uint8, device="cuda") for _ in range(2)]
copied, used = ([torch.cuda.Event() for _ in range(2)] for _ in range(2))

def load(i):
    b = i % 2
    copied[b].synchronize()           # CPU waits: the last copy out of staging[b] has ended
    staging[b].copy_(batches[i])
    with torch.cuda.stream(copies):
        copies.wait_event(used[b])    # GPU waits: the step that read gpu[b] has ended
        gpu[b].copy_(staging[b], non_blocking=True)
        copied[b].record()

load(0)
for i in range(len(batches)):
    b = i % 2
    torch.cuda.current_stream().wait_event(copied[b])
    compute(gpu[b])                   # default stream
    used[b].record()
    if i + 1 < len(batches):
        load(i + 1)                   # runs beside compute
```

Bỏ bất kỳ lần chờ nào trong ba lần là gặp lại lỗi của phần trước. Nếu mỗi bước cấp một tensor GPU mới trong stream `copies` thay vì dùng lại `gpu[b]`, hãy gọi `x.record_stream(torch.cuda.current_stream())`, để vùng nhớ của `x` không bị cấp lại khi phép tính còn đọc. Chạy trên RTX 5060 Ti với 8 batch 128 MiB, mỗi bước đều đọc đúng batch của nó; thứ tự chờ còn được kiểm tra bằng một bộ mô phỏng stream. Phép đo dưới đây dùng một vòng đơn giản hơn: vẫn hai vùng và một stream riêng, nhưng gọi `torch.cuda.synchronize()` sau mỗi bước, phép tính không đọc dữ liệu vừa chép, và hai vùng pinned đã có sẵn dữ liệu.

Đo trên RTX 5060 Ti: chép 128 MiB mất 11,1–11,4 ms, tính (bốn phép nhân ma trận 4 096 × 4 096, BF16) mất 12,1–12,2 ms. Tám bước:

| | Mô hình | Đo (hai lần) |
|---|---|---|
| Chép rồi tính | 186–189 ms | 182; 182 ms |
| Chép bước sau trong lúc tính | 108–109 ms | 111; 107 ms |

Chồng lên nhau bớt được 40 %, sát mô hình. Khi CPU còn phải đổ dữ liệu vào `staging` như ở đoạn mã, pipeline có thêm một tầng: 128 MiB mất 8–27 ms ở 16,3 và 4,9 GB/s. Tầng này mà chậm nhất thì nó quyết định nhịp. Nhiều hơn hai vùng chỉ giúp khi thời gian mỗi bước dao động. Và khi chép chậm hơn tính ($t_x > t_c$) thì đường truyền quyết định, GPU phải chờ dù có bao nhiêu vùng. Activation offloading (mục 5.1, bài 1) và đẩy KV cache ra RAM đều dựa vào điều này: chúng gần như miễn phí khi $t_x < t_c$, với $t_x$ tính cả lượt đi lẫn lượt về.

:::warning
**Đừng mặc định hai chiều chạy cùng lúc.** PCIe là song công: mỗi chiều có dây riêng. Nhưng trên máy đo, chép 256 MiB sang và 256 MiB về trên hai stream mất 38,6 ms, đúng bằng làm lần lượt (38,7 ms), tổng 13,9 GB/s. Chưa rõ vì sao, và máy khác có thể khác. Nếu cần đẩy ra và nạp vào cùng lúc, hãy đo trước.
:::

## NUMA: RAM cũng có xa gần

Máy chủ hai socket có hai CPU, và mỗi CPU nối trực tiếp với một phần RAM và một số khe PCIe. CPU vẫn đọc được RAM của bên kia, nhưng phải qua đường nối giữa hai socket: chậm hơn, và dùng chung cho mọi việc. Kiến trúc này gọi là **NUMA** (non-uniform memory access), mỗi phần là một **node**.

Trang nằm ở node nào? Mặc định Linux cấp khung ở node của CPU **chạm** trang lần đầu, không phải CPU gọi `malloc`. Từ đó có một lỗi quen: luồng chính khởi tạo cả vùng nhớ, rồi các luồng ở cả hai socket cùng dùng; toàn bộ dữ liệu nằm một phía.

`numactl --hardware` in một bảng **khoảng cách** tương đối. Ví dụ tại chỗ là 10, sang bên kia là 21: tiến trình ở node 0 có bộ nhớ rải đều hai node thì trung bình $(10 + 21)/2 = 15{,}5$. Đó là xếp hạng do firmware khai báo, không phải số đo: nó cho biết nên đặt ở đâu, không cho biết nhanh hơn bao nhiêu.

Với GPU, điều cần là vùng pinned nằm ở node có khe PCIe của **chính GPU đó**; nếu không, mỗi byte đi qua đường nối giữa hai socket trước khi tới PCIe. Trên máy nhiều GPU, tiến trình của mỗi GPU nên được ghim (chưa chạy trên máy đo):

```bash
nvidia-smi topo -m                                   # which NUMA node each GPU belongs to
numactl --cpunodebind=1 --membind=1 python serve.py  # run and allocate on node 1
```

`--membind` là ràng buộc cứng: node 1 thiếu RAM thì việc cấp bộ nhớ thất bại, dù node 0 còn trống; `--preferred=1` cho phép mượn. Máy đo của bài chỉ có một node, nên bài không có số đo nào về NUMA. Trên máy của bạn, hãy đo bằng cách chép 1 GiB pinned từ từng node tới từng GPU.

## Bài tập

Viết `transfer.py`: tốc độ của link, khớp $\alpha$ và $W_\text{link}$ từ số đo, thời gian chép qua trạm trung chuyển, gộp tensor nhỏ, và lịch chép trước.

Test kiểm tra tốc độ theo thế hệ và số làn; phép khớp trên dữ liệu không nhiễu, đối chiếu một bộ tối ưu khác trên dữ liệu có nhiễu, và trường hợp $\alpha$ phải bằng 0; thời gian qua trạm trung chuyển so với một đồng hồ chạy từng nhịp, kể cả chunk cuối ngắn hơn; căn lề, thứ tự và sức chứa của các batch; mỗi việc trong lịch chép trước bắt đầu sớm nhất có thể với 1 tới 4 vùng nhớ; dữ liệu vào không bị sửa, và các trường hợp `ValueError`.

:::exercise transfer-planner

## Tóm tắt

- Tốc độ của link = GT/s × số làn × 128/130 / 8, một chiều. Đọc `Current` của cả thế hệ lẫn số làn: máy đo là Gen 4 ×8, 15,75 GB/s, và một bản chép pinned lớn đạt 13,5–14,2 GB/s.
- Copy engine cần khung không đổi, nên cần bộ nhớ pinned. Pin một lần và dùng lại; pin cho một lần chép thì lỗ. Trên máy nhiều socket, đặt vùng đó ở node NUMA của chính GPU nhận.
- $t = \alpha + m/W_\text{link}$: dưới khoảng 0,5 MB, số lần chép quyết định. Gộp trước, chép sau.
- `non_blocking=True` là lời hứa của bạn: không đụng vào vùng nguồn hay vùng đích cho tới khi event báo xong.
- Hai vùng nhớ đổi tổng $t_x + t_c$ thành $\max(t_x, t_c)$. Mục 14 đặt thời gian này cạnh thời gian tính và đọc bộ nhớ GPU; mục 18.1, bài 3 dùng nó để quyết định nạp lại hay tính lại.
