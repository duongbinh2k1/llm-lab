# Kiến trúc CNN: từ LeNet tới ViT

Bài 1 dựng một lớp tích chập. Bài này ghép các lớp đó thành mạng, theo thứ tự lịch sử vì mỗi bước giải quyết một vấn đề cụ thể: LeNet cho thấy tích chập và pooling học được từ dữ liệu, VGG chỉ ra rằng chồng nhiều lớp 3 × 3 tốt hơn ít lớp lớn, ResNet làm cho mạng hàng chục lớp huấn luyện được, MobileNet cắt số phép tính bằng tích chập depthwise-separable. Rồi Vision Transformer (ViT) thay gần hết tích chập bằng attention, chỉ giữ một lớp tích chập ở đầu vào.

Phần cuối nối về hệ thống LLM: vision encoder của các mô hình đa phương thức là một ViT có patch embedding bằng tích chập, Whisper có hai lớp `Conv1d` ở đầu, Mamba có một tích chập nhân quả trong mỗi khối. Mọi số tham số và MAC trong bài được đếm bằng cách dựng lại mạng trong PyTorch và gắn hook như hàm `count_macs` của bài tập, quy ước MAC như bài 1.

## LeNet: tích chập, pooling, rồi lớp tuyến tính

LeNet-5 (LeCun và cộng sự, 1998) nhận diện chữ số viết tay trên ảnh 32 × 32 với khung xương mà các CNN sau giữ lại: tích chập, pooling, tích chập, pooling, rồi vài lớp tuyến tính. Một bản dựng lại thường gặp là tích chập 5 × 5 từ 1 lên 6 kênh (đầu ra 28 × 28), average pooling 2 × 2, tích chập 5 × 5 lên 16 kênh (10 × 10), pooling (5 × 5), rồi các lớp tuyến tính $400 \to 120 \to 84 \to 10$ với tanh.

Bản đó có 61 706 tham số và 416 520 MAC cho một ảnh. Hai lớp tích chập chỉ có $156 + 2\,416 = 2\,572$ tham số nhưng chiếm 357 600 MAC (86 %); các lớp tuyến tính có 59 134 tham số (96 %) nhưng chỉ 58 920 MAC. Mỗi trọng số tích chập được dùng ở hàng trăm vị trí, mỗi trọng số tuyến tính chỉ một lần. Mất cân đối này còn rõ hơn ở VGG.

## VGG: chồng các lớp 3 × 3

AlexNet (Krizhevsky và cộng sự, 2012) đưa CNN lên ImageNet bằng GPU, với các kernel lớn 11 × 11 và 5 × 5. VGG (Simonyan và Zisserman, 2015) chỉ dùng kernel 3 × 3, xếp thành nhóm 2–3 lớp, mỗi nhóm kết thúc bằng max pooling 2 × 2 stride 2. Bài báo lập luận: hai lớp 3 × 3 có trường tiếp nhận 5 × 5, ba lớp có 7 × 7 (bài 1), nhưng ba lớp $C \to C$ chỉ có $3 \cdot 9 C^2 = 27 C^2$ trọng số so với $49 C^2$ của một lớp 7 × 7, và có ba hàm kích hoạt thay vì một.

VGG-16 có 138 357 544 tham số và 15,47 tỉ MAC cho một ảnh 224 × 224, khớp con số 138 triệu của bài báo. Bài báo ResNet ghi VGG-16 tốn 15,3 tỉ FLOPs (multiply-adds), khớp phần tích chập 15,35 tỉ MAC ở bảng dưới. Chia theo loại lớp:

| | Tham số | MAC |
|---|---|---|
| 13 lớp tích chập | 14 714 688 (10,6 %) | 15 346 630 656 (99,2 %) |
| 3 lớp tuyến tính | 123 642 856 (89,4 %) | 123 633 664 (0,8 %) |

Riêng lớp tuyến tính đầu, $512 \cdot 7 \cdot 7 = 25\,088 \to 4\,096$, có 102 764 544 tham số. Số tham số và số phép tính là hai đại lượng khác nhau: tham số quyết định bộ nhớ lưu trọng số, MAC quyết định thời gian tính. LLM có cùng hiện tượng: bảng embedding của mô hình có từ vựng lớn chiếm nhiều tham số (mục 5.3, bài 1) nhưng tra bảng chỉ là một phép gather, gần như không tốn phép tính (mục 5.1, bài 3).

:::question vgg-params

:::question three-3x3

## ResNet: kết nối residual

Thêm lớp vào một mạng kiểu VGG không làm nó tốt hơn mãi. He và cộng sự (2016) chỉ ra hiện tượng **thoái hóa** (degradation): trên CIFAR-10 (ảnh 32 × 32, 10 lớp), mạng "thường" (plain) 56 lớp có sai số **huấn luyện** cao hơn mạng 20 lớp. Đây không phải quá khớp, vì sai số trên chính tập huấn luyện cũng tăng: optimizer không tìm được nghiệm tốt cho mạng sâu, dù mạng sâu biểu diễn được mọi thứ mạng nông biểu diễn được (các lớp thừa chỉ cần là hàm đồng nhất).

**Khối residual** cộng đầu vào với đầu ra của nhánh chính (kết nối tắt của mục 2.2, bài 1): $y = \text{ReLU}(F(x) + x)$, với $F$ là hai tích chập 3 × 3, mỗi tích chập theo sau là BatchNorm, ReLU ở giữa. Khi kích thước thay đổi (stride 2 hay số kênh tăng), nhánh tắt (shortcut) là một tích chập 1 × 1 có stride và BatchNorm, gọi là phương án B trong bài báo.

Mục 5.2, bài 2 đã phân tích hai mặt của residual: gradient có một đường đi thẳng qua phép cộng, còn phương sai của luồng residual tăng theo độ sâu, và khởi tạo hệ số khuếch đại $\gamma = 0$ cho BatchNorm cuối mỗi khối làm khối thành hàm đồng nhất lúc bắt đầu.

Thí nghiệm trên tác vụ tổng hợp của bài tập (ảnh 10 × 10 chứa một trong ba mẫu 3 × 3 ở vị trí ngẫu nhiên, cộng nhiễu), độ rộng 8 kênh, mỗi khối hai tích chập 3 × 3 có BatchNorm, Adam với learning rate $10^{-3}$, 200 bước batch 32 trên 1 000 ảnh. Bản plain bỏ phép cộng của mọi khối; độ chính xác đo trên chính tập huấn luyện ở chế độ đánh giá, loss là trung bình 20 bước huấn luyện cuối:

| Số lớp tích chập | Plain | Residual | Loss 20 bước cuối (plain; residual) | Tỉ số chuẩn gradient lớp đầu / lớp cuối lúc khởi tạo (plain; residual) |
|---|---|---|---|---|
| 5 | 98,0 % (96,7–98,9) | 96,0 % (92,8–97,9) | 0,40–0,49; 0,30–0,42 | 0,16–1,27; 0,08–0,34 |
| 33 | 68,1 % (53,5–81,9) | 97,4 % (91,7–99,4) | 0,54–0,95; 0,03–0,10 | 6,8–95,9; 0,08–0,68 |

Độ chính xác là trung bình và khoảng thấp nhất–cao nhất trên 10 seed, hai cột sau là khoảng trên 10 seed. Với 5 lớp hai bản tương đương. Với 33 lớp, bản plain không khớp được cả tập huấn luyện ở seed nào (loss huấn luyện còn trên 0,5), còn bản residual khớp gần hết ở mọi seed.

Cột cuối là một dấu hiệu, chưa phải nguyên nhân. Lúc khởi tạo, gradient ở lớp đầu của mạng plain sâu lớn gấp hàng chục lần gradient ở lớp cuối và thay đổi mạnh theo seed, còn mạng residual giữ tỉ số dưới 1; nhưng seed có tỉ số nhỏ nhất (6,8) vẫn chỉ đạt 65,5 %. He và cộng sự (2016) cũng kiểm tra rằng gradient của mạng plain có BatchNorm không triệt tiêu, và cho rằng thoái hóa là một khó khăn tối ưu hóa chứ không phải vanishing gradient.

ResNet-50 thay khối hai lớp bằng khối **bottleneck** ba lớp: 1 × 1 giảm số kênh, 3 × 3 trên số kênh nhỏ, 1 × 1 tăng lại gấp 4. Dựng lại theo torchvision (lớp đầu 7 × 7 stride 2, max pooling, 3 + 4 + 6 + 3 khối, global average pooling, lớp tuyến tính 2 048 → 1 000) cho 25 557 032 tham số và $4{,}09 \times 10^9$ MAC: ít tham số hơn VGG-16 5,4 lần, ít MAC hơn 3,8 lần, và theo bài báo có sai số trên ImageNet thấp hơn.

Bài báo ghi $3{,}8 \times 10^9$ "FLOPs (multiply-adds)" cho ResNet-50. Chênh lệch nằm ở chỗ đặt stride: torchvision đặt stride 2 ở tích chập 3 × 3 của khối đầu mỗi tầng (thường gọi là ResNet-50 v1.5), còn bản gốc đặt ở tích chập 1 × 1 đầu tiên, nên tích chập 3 × 3 của khối đó chạy trên bản đồ đã thu nhỏ. Dời stride về chỗ cũ cho $3{,}86 \times 10^9$ MAC với cùng số tham số. Hai mạng cùng tên "ResNet-50" khác nhau 6 % số phép tính: khi so FLOP, kiểm tra cả quy ước đếm lẫn đúng biến thể kiến trúc.

:::question resnet-shortcut

## BatchNorm trong CNN và gộp vào tích chập

`BatchNorm2d` chuẩn hóa từng kênh theo trung bình và phương sai lấy trên cả batch và mọi vị trí $(N, H, W)$, với hai chế độ và thống kê chạy như mục 5.2, bài 2 đã cài đặt. Ở chế độ đánh giá, nó là một phép affine cố định theo kênh, $y = a_c (z - \mu_c) + \beta_c$ với $a_c = \gamma_c / \sqrt{\sigma^2_c + \epsilon}$, trong đó $\gamma_c$, $\beta_c$ là hệ số khuếch đại và độ dịch học được, $\mu_c$, $\sigma^2_c$ là thống kê chạy.

Một phép affine theo kênh đặt sau một tích chập có thể **gộp** (fold) vào chính tích chập đó: nhân bộ lọc thứ $c$ với $a_c$ và đặt bias mới $b'_c = a_c (b_c - \mu_c) + \beta_c$, với $b_c$ là bias của tích chập (0 nếu không có). Mạng sau khi gộp bỏ hẳn lớp BatchNorm: bớt được một lượt đọc và ghi toàn bộ bản đồ đặc trưng cho mỗi lớp, cùng kết quả. PyTorch có sẵn `torch.nn.utils.fusion.fuse_conv_bn_eval` làm việc này; bài tập cài lại nó.

Phép gộp chỉ đúng ở chế độ đánh giá, khi thống kê đã cố định; lúc huấn luyện, BatchNorm phụ thuộc batch. Kết quả gộp khớp tới sai số làm tròn: với lớp 16 → 32 kênh có thống kê chạy khác 0, sai số tuyệt đối lớn nhất ở FP32 là $1{,}1 \times 10^{-6}$ trên đầu ra có độ lớn tới 2. Đây là kiểu biến đổi đồ thị mà các trình biên dịch mô hình làm trước khi suy luận, nhưng khác với gộp kernel (mục 20.1, bài 2), nơi phép tính giữ nguyên và chỉ số lần đọc ghi bộ nhớ giảm.

:::question bn-fold

## Tích chập depthwise-separable

Một tích chập thường trộn cùng lúc vị trí (trong cửa sổ $k \times k$) và kênh. **Tích chập depthwise-separable** tách hai việc đó: một tích chập **depthwise** ($k \times k$, `groups = C`, mỗi kênh một bộ lọc riêng, không trộn kênh), rồi một tích chập **pointwise** 1 × 1 trộn kênh. Với $C$ kênh vào và ra, tỉ lệ MAC so với tích chập thường là

$$\frac{H W C k^2 + H W C^2}{H W C^2 k^2} = \frac{1}{C} + \frac{1}{k^2}$$

đúng công thức của MobileNet (Howard và cộng sự, 2017). Với $C = 256$, $k = 3$, trên bản đồ 14 × 14: tích chập thường tốn 115 605 504 MAC, depthwise 451 584, pointwise 12 845 056, tổng bằng 11,5 % (ít hơn 8,7 lần). Bài báo MobileNet ghi các tích chập 1 × 1 chiếm 95 % thời gian tính của mạng.

Ít phép tính hơn không có nghĩa là nhanh hơn tương ứng. Đếm arithmetic intensity (mục 2.1, bài 2), ở đây là số MAC trên mỗi phần tử phải đọc hoặc ghi (đầu vào, đầu ra, trọng số), cho ba lớp trên: tích chập thường 167,5, pointwise 77,4, depthwise chỉ 4,4. Phép depthwise làm rất ít phép tính trên mỗi byte di chuyển, nên tốc độ của nó bị giới hạn bởi băng thông bộ nhớ chứ không bởi khả năng tính (mục 14, bài 2 phân tích điều này bằng mô hình roofline). Tích chập trong lớp Mamba cũng là depthwise: `groups=d_inner`.

:::question depthwise-cost

## Từ CNN sang ViT: patch embedding là một tích chập

ViT (Dosovitskiy và cộng sự, 2021, "An Image is Worth 16x16 Words") cắt ảnh thành các mảnh (patch) $P \times P$ không chồng nhau, làm phẳng mỗi mảnh và chiếu tuyến tính thành một vector $D$ chiều, thêm một token CLS (một vector học được đặt đầu chuỗi, đầu ra của nó dùng để phân loại) và position embedding học được, rồi đưa chuỗi đó qua các khối transformer như văn bản.

Phép "cắt mảnh, làm phẳng, chiếu" chính là một tích chập kernel $P$, stride $P$: các cửa sổ không chồng nhau, và mỗi đầu ra là tích vô hướng của một mảnh với một bộ lọc. Ma trận im2col của nó (bài 1) không chép trùng byte nào; đó là phép `patchify` của bài tập.

Cấu hình thật của CLIP ViT-L/14 (Radford và cộng sự, 2021), đọc từ `config.json` và phần đầu của tệp `model.safetensors` của `openai/clip-vit-large-patch14`: ảnh 224, patch 14, nên $16 \times 16 = 256$ mảnh cộng token CLS thành 257 vị trí; độ rộng 1 024, 24 lớp, 16 head, MLP 4 096. Lớp chiếu là `Conv2d(3, 1024, 14, stride=14, bias=False)`, trọng số dạng $(1\,024, 3, 14, 14)$, 602 112 tham số; cùng vector CLS và bảng position embedding $257 \times 1\,024$ là 866 304 tham số.

Cả phần mã hóa ảnh (vision tower, mọi tensor số thực dưới `vision_model.`) có 303 179 776 tham số; con số này không tính buffer chỉ số vị trí `position_ids` kiểu số nguyên, và không tính lớp `visual_projection` 1 024 → 768 nối sang không gian chung với văn bản. Đối chiếu trên chính trọng số thật: `conv2d(img, W, stride=14)` và `patchify(img, 14) @ W.reshape(1024, -1).T` ở float64 cho cùng kết quả, sai số tuyệt đối lớn nhất 0,0. Lớp này tốn 154 140 672 MAC cho một ảnh 224, rất nhỏ so với 24 khối transformer phía sau.

Bài báo ViT có ba cỡ cơ sở:

| Mô hình | Lớp | $D$ | MLP | Head | Tham số |
|---|---|---|---|---|---|
| ViT-Base | 12 | 768 | 3 072 | 12 | 86 triệu |
| ViT-Large | 24 | 1 024 | 4 096 | 16 | 307 triệu |
| ViT-Huge | 32 | 1 280 | 5 120 | 16 | 632 triệu |

Attention thay được tích chập khi có đủ dữ liệu. Bài báo viết rằng transformer thiếu một số **thiên kiến quy nạp** (inductive bias) vốn có của CNN, như tính đẳng biến tịnh tiến và tính cục bộ. Huấn luyện trên tập cỡ vừa như ImageNet mà không điều chuẩn mạnh, ViT kém ResNet cùng cỡ vài điểm phần trăm; huấn luyện trên 14 triệu tới 300 triệu ảnh thì ViT vượt lên. Thiên kiến quy nạp thay cho dữ liệu: khi dữ liệu đủ nhiều, mạng học được các quy luật đó.

Khi dữ liệu ít, thiên kiến đó có giá trị rõ. Ảnh 12 × 12 có mẫu 3 × 3 chỉ nằm ở 6 cột bên trái lúc huấn luyện, 2 000 ảnh, 300 bước Adam với learning rate $10^{-2}$; kiểm tra trên ảnh mới có mẫu ở cùng vùng và trên ảnh có mẫu chỉ ở 6 cột bên phải, 10 seed (trung bình, thấp nhất–cao nhất):

| Mô hình | Tham số | Cùng vùng | Vùng bên phải |
|---|---|---|---|
| ResNet nhỏ (`SmallResNet`, độ rộng 8) | 5 003 | 95,9 % (90,1–98,9) | 94,0 % (86,5–98,4) |
| MLP 144 → 256 → 3 | 37 891 | 73,0 % (71,6–74,1) | 33,9 % (32,7–35,4) |

Mạng tích chập, nhờ các lớp đẳng biến rồi global average pooling, nhận ra mẫu ở vùng chưa từng thấy; MLP với gấp 7,6 lần tham số về mức đoán ngẫu nhiên (33 %) ở mọi seed, vì trọng số của các pixel bên phải chưa bao giờ nhận tín hiệu. Mạng tích chập vẫn mất 0,2–6 điểm ở vùng mới tùy seed: phần đệm số 0 ở biên cho mạng một chút thông tin về vị trí tuyệt đối. Seed thấp nhất là do huấn luyện chưa đủ (độ chính xác ở cùng vùng cũng thấp), không phải do mất tính đẳng biến.

:::question vit-patches

## Mảnh CNN trong hệ thống LLM

**Vision encoder.** LLaVA-1.5 (Liu và cộng sự, 2023) dùng CLIP-ViT-L ở độ phân giải 336 và một MLP chiếu đặc trưng ảnh vào không gian embedding của LLM. Với patch 14, mỗi ảnh thành $(336/14)^2 = 24^2 = 576$ token ảnh (LLaVA lấy đặc trưng các mảnh ở lớp áp chót và bỏ token CLS), nối với token văn bản. Số token tăng theo bình phương độ phân giải: đi từ 224 lên 336 tăng từ 256 lên 576 token, và mỗi token chiếm KV cache như một token văn bản (mục 8.3–8.6). Kích thước ảnh, patch size và cách gộp token là các tham số trực tiếp của chi phí suy luận đa phương thức.

**Whisper.** Encoder của Whisper (Radford và cộng sự, 2022) bắt đầu bằng hai `Conv1d` kernel 3 trên các khung của phổ mel (mel spectrogram); theo mã nguồn của Hugging Face, lớp thứ hai có stride 2, nên số vị trí đưa vào transformer bằng một nửa số khung, và encoder kiểm tra độ dài đầu vào bằng `max_source_positions` nhân tích các stride.

**Mamba.** Mỗi khối Mamba có một `Conv1d` depthwise nhân quả với kernel 4 (bài 1). Khi sinh từng token, một tích chập nhân quả kernel $k$ chỉ cần nhớ $k - 1 = 3$ đầu vào gần nhất của mỗi kênh (mã nguồn giữ một vùng nhớ `d_conv = 4` ô mỗi kênh, gồm cả đầu vào hiện tại): trạng thái có kích thước cố định, khác KV cache của attention tăng theo độ dài chuỗi. Đó mới là trạng thái của phần tích chập; phần mô hình không gian trạng thái giữ thêm một trạng thái riêng $d_\text{inner} \times d_\text{state}$ mỗi lớp, cũng có kích thước cố định.

:::question llm-conv

## Bài tập

Bài tập cài đặt bằng PyTorch (CPU):

- `conv_cost` và `count_macs`: số tham số và MAC của một lớp theo công thức, và của một mạng bằng forward hook.
- `ResidualBlock` và `SmallResNet`: khối residual cơ bản với nhánh tắt chiếu khi cần, và một ResNet nhỏ có global average pooling.
- `fold_batchnorm`: gộp một BatchNorm ở chế độ đánh giá vào tích chập trước nó.
- `patchify` và `PatchEmbedding`: cắt ảnh thành mảnh, và patch embedding của ViT/CLIP như một tích chập có stride.
- `train_classifier` và `accuracy`: vòng huấn luyện với thứ tự lấy mẫu cố định, và độ chính xác ở chế độ đánh giá.

Test kiểm tra các con số của bài (LeNet, CLIP ViT-L/14, tỉ lệ depthwise-separable), forward của khối và mạng so với cách ghép trực tiếp bằng `torch.nn.functional`, phép gộp BatchNorm so với hai lớp gốc, phép cắt mảnh so với `F.unfold` và với tích chập stride $P$, vòng huấn luyện so với một bản tham chiếu từng bước, và ResNet nhỏ học được tác vụ tổng hợp trên ảnh mới.

:::exercise resnet-and-patches

## Tóm tắt

- Tham số khác MAC: ở VGG-16, lớp tuyến tính giữ 89,4 % tham số, tích chập chiếm 99,2 % MAC. Khi so FLOP, kiểm tra quy ước đếm và biến thể kiến trúc.
- Mạng plain sâu kém ngay trên tập huấn luyện, nên đó là khó khăn tối ưu hóa; residual giúp mạng sâu học được.
- BatchNorm gộp được vào tích chập trước nó, chỉ ở chế độ đánh giá.
- Depthwise-separable giảm mạnh số MAC, nhưng phần depthwise bị giới hạn bởi băng thông bộ nhớ nên thời gian không giảm tương ứng (mục 14, bài 2).
- Patch embedding của ViT là tích chập có stride bằng kernel. Số token ảnh tăng theo bình phương độ phân giải, và mỗi token đều chiếm KV cache.
