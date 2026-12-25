# Vòng lặp huấn luyện và dữ liệu

Bài 1 dựng mô hình. Bài này đưa dữ liệu vào nó và viết vòng lặp huấn luyện quanh nó: cách PyTorch tách việc đọc dữ liệu thành Dataset, Sampler và DataLoader, cách gom các chuỗi dài ngắn khác nhau thành một batch có padding và mask, nguồn gốc của mọi số ngẫu nhiên trong một lần chạy và cách cố định chúng, và gradient accumulation, kỹ thuật cho phép batch lớn hơn bộ nhớ nhưng rất dễ cài sai. Bài kết thúc bằng phần đánh giá: chạy mô hình mà không tốn bộ nhớ cho đồ thị, và gộp loss theo token cho đúng.

## Dataset, Sampler và DataLoader

`torch.utils.data` chia việc nạp dữ liệu thành ba vai:

- **Dataset** trả lời "ví dụ thứ $i$ là gì". Dạng map-style cài `__len__` và `__getitem__(i)`; dạng `IterableDataset` chỉ cài `__iter__`, hợp với dữ liệu đọc tuần tự từ các shard token lớn (mục 3.1, bài 3) hay từ mạng.
- **Sampler** quyết định thứ tự các chỉ số. `shuffle=True` dùng `RandomSampler`, tạo một hoán vị bằng `torch.randperm` mỗi epoch.
- **DataLoader** lấy các chỉ số theo từng nhóm `batch_size`, gọi `dataset[i]` cho từng chỉ số, rồi gọi `collate_fn` để ghép danh sách ví dụ thành một batch. Với `num_workers > 0`, việc nạp chạy trong các tiến trình con để không chặn vòng lặp huấn luyện.

`collate_fn` mặc định xếp chồng (stack) các tensor cùng shape. Với văn bản, các chuỗi có độ dài khác nhau nên stack thất bại; ta cần một `collate_fn` riêng làm padding.

## Padding, attention mask và nhãn

Mô hình ngôn ngữ học dự đoán token kế tiếp: từ chuỗi $s = (s_0, \dots, s_{n-1})$, đầu vào là $s_{0..n-2}$ và nhãn là $s_{1..n-1}$, dịch nhau một vị trí. Ví dụ với hai chuỗi `[5, 6, 7]` và `[8, 9]`, độ rộng batch là 2 và:

| | hàng 0 | hàng 1 |
|---|---|---|
| `input_ids` | `[5, 6]` | `[8, PAD]` |
| `labels` | `[6, 7]` | `[9, -100]` |
| `attention_mask` | `[True, True]` | `[True, False]` |

Hai cơ chế khác nhau làm cho padding vô hại. **Attention mask** nói với các lớp attention rằng không được nhìn vào vị trí padding (mục 8.3–8.6 dùng nó cùng mask nhân quả). **Nhãn bằng −100** loại vị trí đó khỏi loss: `F.cross_entropy` có `ignore_index=-100` mặc định, bỏ các vị trí đó khỏi cả tổng lẫn số chia. Thiếu mask thì token thật nhìn thấy padding; thiếu nhãn −100 thì mô hình học dự đoán token PAD. Với một mô hình chỉ xử lý từng vị trí riêng rẽ như MLP của bài tập, chỉ cần nhãn; nhưng `collate_fn` nên trả về cả hai để dùng được cho transformer.

:::question collate-output

**Padding tốn bao nhiêu.** Một batch được pad tới chuỗi dài nhất của nó, nên lượng tính toán là $B \cdot \max_i T_i$ trong khi phần có ích là $\sum_i T_i$. Lấy 10 000 chuỗi có độ dài theo phân phối log-chuẩn (trung vị 243 token, trung bình 337, dài nhất 3 966). Đo phần trăm vị trí là padding:

| batch | chia ngẫu nhiên | gom theo độ dài |
|---|---|---|
| 8 | 60,7 % | 0,50 % |
| 32 | 74,9 % | 1,67 % |

Chia ngẫu nhiên lãng phí phần lớn tính toán, và càng tệ khi batch càng lớn vì batch càng dễ chứa một chuỗi rất dài. **Gom theo độ dài** (length grouping) sắp các chỉ số theo độ dài, cắt thành batch liên tiếp, rồi xáo thứ tự các batch. Cái giá là mỗi batch không còn là một mẫu ngẫu nhiên: các batch toàn chuỗi ngắn và toàn chuỗi dài có gradient khác nhau một cách hệ thống, nên đường loss theo bước dao động theo độ dài.

Khi tiền huấn luyện, người ta thường làm khác: **packing**, nối các tài liệu cách nhau bằng token kết thúc thành một dòng liên tục rồi cắt thành các đoạn đúng độ dài ngữ cảnh, gần như không có padding. Muốn tách hẳn các tài liệu thì cần mask để token không nhìn sang tài liệu khác, và đánh số vị trí lại từ 0 ở đầu mỗi tài liệu; làm việc đó hiệu quả cần kernel attention nhận chuỗi độ dài thay đổi (varlen), như của FlashAttention. Mục 9.1, bài 1 nói về dữ liệu tiền huấn luyện.

:::question padding-waste

## Seed và tính tất định

Một lần huấn luyện có bốn nguồn ngẫu nhiên: khởi tạo trọng số, dropout, thứ tự dữ liệu, và các phép biến đổi dữ liệu ngẫu nhiên. `torch.manual_seed(seed)` đặt bộ sinh toàn cục của CPU và mọi GPU; Python (`random.seed`) và NumPy (`np.random.seed`) có bộ sinh riêng phải đặt riêng.

**Dùng chung bộ sinh toàn cục là một cái bẫy.** Khi không truyền `generator`, `RandomSampler` lấy seed cho mỗi epoch từ bộ sinh toàn cục của PyTorch, cùng bộ sinh mà khởi tạo trọng số và dropout dùng. Thí nghiệm: `torch.manual_seed(0)`, tạo một `nn.Linear(4, 4)`, rồi lấy batch đầu tiên của một DataLoader xáo 10 phần tử: thứ tự là `[2, 6, 7, 9, 0, 4, 5, 8, 3, 1]`. Tạo thêm một lớp `Linear` nữa trước DataLoader thì thứ tự thành `[8, 9, 5, 1, 0, 2, 4, 6, 7, 3]`.

Đổi kiến trúc làm đổi thứ tự dữ liệu, nên hai thí nghiệm "chỉ khác kiến trúc" thật ra khác cả dữ liệu. Truyền `generator=torch.Generator().manual_seed(seed)` cho DataLoader tách thứ tự dữ liệu ra khỏi phần còn lại. Không có `generator`, mỗi lần tạo iterator của DataLoader còn rút một seed từ bộ sinh toàn cục, kể cả khi `shuffle=False` (một lần `torch.rand` gọi sau đó cho giá trị khác), nên chính DataLoader cũng làm đổi mặt nạ dropout và khởi tạo sau nó.

**Worker.** Với `num_workers > 0`, mỗi worker là một tiến trình con. Trong torch 2.16, worker thứ $k$ đặt seed $\text{base\_seed} + k$ cho `torch` và `random`, và một seed suy ra từ đó cho bộ sinh toàn cục của NumPy, với `base_seed` lấy từ `generator` của DataLoader.

Còn một đối tượng `np.random.default_rng(0)` tạo trong `__init__` của Dataset thì được **chép nguyên** vào mọi worker: mỗi worker nhận một bản sao của Dataset, qua `fork` hay qua pickle khi dùng `spawn`, và bản sao mang theo trạng thái bộ sinh. Trong container Lab với hai worker, hai ví dụ đầu, mỗi worker một ví dụ, nhận cùng giá trị ngẫu nhiên 0,637 từ bộ sinh đó, trong khi `np.random.rand()` và `torch.rand()` cho giá trị khác nhau. Mọi phép biến đổi ngẫu nhiên vì thế lặp lại theo cặp. Cách sửa: tạo lại bộ sinh trong `worker_init_fn` từ `torch.utils.data.get_worker_info().seed`.

**Tất định từng bit.** Cùng seed, cùng phần cứng, cùng phiên bản thư viện thì một lần chạy trên CPU thường lặp lại đúng từng bit; trên máy của bài này, một phép nhân $512 \times 4096$ với $4096 \times 512$ cho kết quả giống hệt nhau từng bit với 1, 2, 4 và 6 luồng. Đó là quan sát trên một máy, không phải bảo đảm: thư viện được phép chia việc khác đi theo số luồng, và phép cộng float không kết hợp (mục 2.6, bài 2).

Trên GPU, nhiều kernel cộng dồn bằng phép toán nguyên tử (atomic) theo thứ tự không cố định; `torch.use_deterministic_algorithms(True)` buộc dùng bản tất định (hoặc báo lỗi nếu không có), và với cuBLAS cần đặt biến môi trường `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Tất định từng bit đáng giá khi gỡ lỗi (tái tạo đúng bước gây NaN) và khi kiểm tra chạy tiếp từ checkpoint (bài 3).

:::question rng-sources

## Một bước huấn luyện

Mục 2.2, bài 3 đã cài từng thành phần (optimizer, gradient clipping, lịch learning rate); đây là thứ tự ghép chúng trong PyTorch:

```python
for batch in loader:
    optimizer.zero_grad(set_to_none=True)          # .grad accumulates across backward calls
    logits = model(batch.input_ids)
    loss = F.cross_entropy(logits.flatten(0, 1), batch.labels.flatten())  # ignore_index=-100
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()                               # after optimizer.step()
```

`set_to_none=True` là mặc định từ PyTorch 2.0 (mục 5.1, bài 1). Clip đứng sau backward và trước step. `scheduler.step()` gọi sau `optimizer.step()`; đảo lại thì PyTorch cảnh báo và giá trị learning rate đầu tiên bị bỏ qua. Ghi lại `grad_norm` trước khi clip: nó là chỉ số sớm nhất của một loss spike.

**torch.compile.** Vòng lặp trên chạy ở chế độ eager: mỗi phép toán là một lần gọi kernel riêng. `torch.compile(model)` (hay `model.compile()`) bắt đồ thị của forward bằng TorchDynamo khi chạy và để backend mặc định (Inductor) sinh kernel gộp nhiều phép thành một, trên GPU bằng Triton. Nó dùng được cùng autocast và `torch.utils.checkpoint` (bài 3): trên CPU, một MLP nhỏ chạy trong autocast BF16 và bọc trong `checkpoint`, khi biên dịch bằng `torch.compile`, cho cùng gradient với bản eager.

Code Python mà Dynamo không bắt được, như một lệnh `print` hay hook trong forward, gây **graph break**: đồ thị bị cắt làm hai và phần giữa chạy eager, mất bớt lợi ích. Mục 16.1 viết kernel Triton bằng tay, mục 20.1, bài 2 nói về gộp kernel và CUDA graph.

:::question step-order

## Gradient accumulation

Khi batch mong muốn không vừa bộ nhớ, ta chia nó thành $K$ micro-batch, chạy backward trên từng cái để gradient cộng dồn trong `.grad`, rồi mới gọi `optimizer.step()` một lần. Câu hỏi là chia loss cho cái gì.

Mục tiêu là loss trung bình trên **mọi token** của cả batch: $L = \frac{1}{N}\sum_{t} \ell_t$, với $N = \sum_k N_k$ là tổng số token có nhãn trên $K$ micro-batch. Vì gradient là tuyến tính,

$$\nabla L = \sum_{k=1}^{K} \nabla\Big(\frac{1}{N}\sum_{t \in k} \ell_t\Big),$$

nên micro-batch $k$ phải backward **tổng** loss của nó chia cho $N$ toàn cục. Cách hay gặp là lấy loss trung bình của mỗi micro-batch (đã chia cho $N_k$) rồi chia cho $K$. Kết quả là $\frac{1}{K}\sum_k \frac{1}{N_k}\sum_{t \in k}\ell_t$: mỗi token trong micro-batch ngắn được trọng số lớn hơn. Hai cách chỉ trùng nhau khi mọi $N_k$ bằng nhau, điều hiếm khi xảy ra với văn bản có độ dài khác nhau.

Ví dụ tính tay: micro-batch A có 10 token với loss trung bình 4,0, micro-batch B có 990 token với loss trung bình 2,0. Loss đúng là $(10 \cdot 4 + 990 \cdot 2)/1000 = 2{,}02$; trung bình của hai trung bình là 3,0, và gradient bị kéo về phía 10 token của A. Tháng 10 năm 2024, Unsloth và Hugging Face công bố rằng Trainer của thư viện transformers mắc đúng kiểu lỗi chuẩn hóa này khi accumulation; bản sửa chia cho tổng số token không phải padding của cả bước.

:::question accum-weighting

**Chính xác tới đâu.** Cài đúng, accumulation cho cùng gradient với một batch lớn, chỉ khác ở sai số làm tròn vì thứ tự cộng khác (mục 2.6, bài 2). Với 64 chuỗi dài 5–199 token, chia thành 8 micro-batch so với một batch: sai số tương đối lớn nhất của gradient là $2{,}5 \times 10^{-14}$ ở float64 và $1{,}0 \times 10^{-5}$ ở float32. Phải đếm $N$ **trước** backward đầu tiên; việc đó rẻ vì chỉ cần đọc nhãn.

Khi huấn luyện trên nhiều GPU, $N$ là tổng trên mọi GPU, phải cộng qua all-reduce (phép cộng gộp giữa các GPU, mục 23.1, bài 1). Với `DistributedDataParallel`, mỗi lần backward mặc định đã all-reduce gradient; khi accumulation, chạy forward và backward của mọi micro-batch trừ cái cuối trong `with model.no_sync():` để chỉ đồng bộ một lần mỗi bước.

**Khi nào tương đương bị phá.** Accumulation chỉ đúng khi loss là tổng của các số hạng độc lập theo từng ví dụ. Không còn đúng khi:

- mô hình có **BatchNorm**: thống kê tính trên micro-batch, không phải trên cả batch (mục 5.2, bài 2), và thống kê chạy được cập nhật $K$ lần;
- loss so sánh các ví dụ trong batch với nhau, như contrastive loss (loss kéo cặp dương lại gần và đẩy cặp âm ra xa) dùng các ví dụ khác trong batch làm mẫu âm (in-batch negatives): micro-batch nhỏ hơn thì ít mẫu âm hơn (cách chữa là GradCache, mục 10.1, bài 1);
- loss được định nghĩa là trung bình theo **chuỗi** chứ không theo token: khi đó chia cho số chuỗi toàn cục, không phải số token;
- có dropout: phân phối như nhau nhưng mặt nạ khác, nên chỉ tương đương về kỳ vọng, không từng bit.

:::question accum-breaks

## Đánh giá

Đánh giá cần ba thứ. **Chế độ eval** để dropout tắt (bài 1). **Không dựng đồ thị**: đo bằng `saved_tensors_hooks` (mục 5.1, bài 1) trên 8 lớp `Linear(1024, 1024)` + GELU với batch 512, forward có autograd giữ 32 MiB activation cho backward (loss ở đây là tổng, không giữ gì; bảng của mục 5.1, bài 1 ghi 34 MiB vì loss bình phương giữ thêm đầu ra cuối), trong `torch.no_grad()` thì 0.

`torch.inference_mode()` đi xa hơn `no_grad` (mục 5.1, bài 1): nó bỏ cả bộ đếm phiên bản, đổi lại tensor tạo trong đó không thể được lưu cho backward; dùng một tensor như vậy làm đầu vào của một lớp `Linear` có ghi đồ thị báo lỗi "Inference tensors cannot be saved for backward" ngay ở lượt forward. Dùng `inference_mode` cho đánh giá và phục vụ suy luận (serving); dùng `no_grad` khi kết quả còn có thể đi vào huấn luyện. Cuối cùng, **khôi phục chế độ cũ** sau khi đánh giá, kể cả khi có lỗi.

**Gộp theo token.** Loss validation là tổng loss chia cho tổng số token trên toàn tập, không phải trung bình của loss từng batch: batch cuối nhỏ hơn và các batch có lượng padding khác nhau, cùng lý do như ở accumulation. Perplexity, $\exp(\text{loss})$ (mục 2.3, bài 3), chỉ có nghĩa khi loss được gộp đúng như vậy (mục 7.2, bài 1 dùng nó để so sánh mô hình ngôn ngữ). Với mô hình chưa học, dự đoán đều trên $V$ token, perplexity bằng $V$.

:::question eval-aggregate

## Bài tập

Bài tập cài các phần của bài:

- `pad_collate`: dịch nhãn một vị trí, padding bên phải, mask và nhãn −100.
- `token_loss_sum`: tổng cross-entropy và số token có nhãn.
- `accumulation_step`: một bước optimizer trên nhiều micro-batch, chuẩn hóa theo tổng số token của cả bước, clip rồi step.
- `evaluate`: loss gộp theo token trong `inference_mode`, khôi phục chế độ của mô hình.
- `make_loader`, `length_grouped_batches`, `padding_fraction`: DataLoader có thứ tự chỉ phụ thuộc seed, gom theo độ dài và đo phần padding.

Test kiểm tra rằng accumulation trên các micro-batch có số token khác nhau cho cùng tham số với một batch lớn tới $10^{-12}$ (cả SGD lẫn AdamW), rằng bước cập nhật dùng gradient đã clip, rằng loss đánh giá khớp với một bản tính độc lập theo từng chuỗi, và rằng thứ tự dữ liệu không đổi khi bộ sinh toàn cục đổi.

:::exercise training-step

## Tóm tắt

- Padding cần hai cơ chế: attention mask để token thật không nhìn vào nó, nhãn −100 để loss bỏ qua nó. Gom theo độ dài giảm mạnh phần lãng phí, nhưng batch không còn là mẫu ngẫu nhiên.
- Truyền `generator` riêng cho DataLoader; nếu không, đổi kiến trúc cũng làm đổi thứ tự dữ liệu.
- Khi accumulation, chia tổng loss của mỗi micro-batch cho số token có nhãn của **cả bước**. Phép này chỉ tương đương batch lớn khi loss là tổng các số hạng độc lập theo ví dụ; BatchNorm và contrastive loss phá điều đó.
- Loss validation cũng phải gộp theo token, nếu không perplexity phụ thuộc cách chia batch.
- Bài 3 thêm mixed precision và checkpoint; mục 9.1, bài 1 bàn về dữ liệu tiền huấn luyện.
