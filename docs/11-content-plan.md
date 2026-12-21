# 11. Kế hoạch nội dung

Lộ trình gốc có **32 mục (đánh số 0-31)** chia thành **10 phần (phase)**. Bản đầu tiên làm đủ khung cả 32 mục (đề cương), và viết kỹ 3 module.

## Quy ước ánh xạ roadmap → module

- `roadmap.yaml` có một section cho mỗi mục đánh số 0-31 (giữ số thứ tự trong `title`, ví dụ `"8. Transformer Architecture"`).
- Khi một module chỉ dạy **một phần** của mục (ví dụ chỉ 2.6 của mục 2), tách mục đó thành các section con có số thứ tự thập phân (`"2.6 Numerical Computing"`), mỗi section con gắn module riêng. Phần chưa viết của mục cha vẫn là outline.
- Một module gắn với **đúng một** section.

## Ánh xạ 10 phase

| Phase (id) | Mục | Ghi chú |
|---|---|---|
| `core-foundations` (I) | 0, 1, 2 | Công cụ, CS + C++, Toán và Numerical Computing |
| `data-science-ml` (II) | 3, 4 | Data science, Classical ML |
| `deep-learning` (III) | 5, 6 | DL cơ bản + PyTorch; Computer Vision (OPTIONAL) |
| `nlp-transformers-llm` (IV) | 7, 8, 9, 10 | NLP, Transformer, Training/Post-training, RAG/Agents |
| `ai-engineering` (V) | 11, 12 | Data Engineering, MLOps |
| `gpu-performance` (VI) | 13, 14, 15, 16 | GPU, Performance Modeling, CUDA, Triton |
| `llm-inference` (VII) | 17-25 | Inference, KV cache, scheduling, tối ưu, quantization, serving nâng cao, parallelism, phần cứng khác, mini engine |
| `distributed-production` (VIII) | 26, 27 | Distributed systems, production |
| `research` (IX) | 28, 29, 30 | Phương pháp nghiên cứu, nhánh tùy chọn, open source |
| `capstone` (X) | 31 | Capstone |

Tag (`CORE`/`PRACTICE`/`OPTIONAL`), `topics`, `project`, `milestones` của mỗi section **lấy nguyên từ file lộ trình đầy đủ** (các mục `Nội dung`, `Project`, `Milestone kiểm tra`). Việc này làm một lần khi tạo `roadmap.yaml`.

## Ba module viết kỹ

Chọn vì chúng là nền tảng của mọi thứ phía sau và rất hợp với kiểu "tính trước, đo sau".

### Module 1: `numerical-computing` (section "2.6 Numerical Computing", ~6 giờ)

Câu hỏi trung tâm: *vì sao `(a+b)+c` khác `a+(b+c)`, và hệ quả với inference?*

| Bài | Nội dung | Loại câu hỏi dự kiến | Bài tập |
|---|---|---|---|
| `float-formats` | IEEE 754, FP32/FP16/BF16, dấu/mũ/định trị, phạm vi và độ chính xác; FP8 E4M3/E5M2, scale per-tensor/per-channel/per-block, FP8 so với INT8 khi có outlier | `single`, `numeric` (số bit, giá trị lớn nhất), `matching` (định dạng ↔ đặc tính), `ordering` | `implement`: viết hàm giải mã bit float16 thành giá trị; `implement`: lượng tử hóa sang E4M3 với scale |
| `rounding-and-nonassociativity` | Sai số làm tròn, ULP, mất độ chính xác khi cộng số lớn với nhỏ, triệt tiêu (phương sai LayerNorm), không có tính kết hợp, split-K và batch invariance | `code_output` (ví dụ `(0.1+0.2)+0.3` so với `0.1+(0.2+0.3)`), `multi`, `numeric` | `debug`: hàm cộng dồn mất độ chính xác; sửa bằng cộng theo cặp/Kahan; `implement`: matmul split-K bất biến theo batch |
| `stable-softmax` | Overflow của `exp`, trừ max, log-sum-exp, cross-entropy và gradient, temperature, mask | `numeric` (giá trị `exp` tràn từ đâu), `text`, `single` | `implement`: softmax ổn định; `debug`: softmax trả NaN trên đầu vào lớn |
| `online-softmax` | Tính softmax một lượt, chứng minh bằng bất biến, gộp khối, lưu lượng HBM và FlashAttention, LSE cho backward, Flash-Decoding | `ordering` (các bước cập nhật), `single`, `numeric`, `matching` | `implement`: online softmax khớp bản ổn định trên khối ngẫu nhiên; `implement`: gộp attention từng phần bằng log-sum-exp |

Widget: `float-explorer`, `softmax-playground`.
Milestone: giải thích được tính không kết hợp của float và hệ quả với batch inference; tự viết online softmax khớp bản ổn định; lượng tử hóa sang FP8 với scale.

### Module 2: `attention-kv-cache` (section "8.3-8.6 Attention & KV Cache", ~10 giờ)

Câu hỏi trung tâm: *KV cache lớn cỡ nào, và vì sao GQA/MLA sinh ra?*

| Bài | Nội dung | Loại câu hỏi dự kiến | Bài tập |
|---|---|---|---|
| `scaled-dot-product-attention` | Q, K, V, chia căn `d_k`, softmax, độ phức tạp | `single`, `numeric` (kích thước ma trận điểm), `ordering` | `implement`: attention bằng NumPy khớp tham chiếu |
| `causal-mask-multi-head` | Mask nhân quả, tách đầu, ghép đầu | `code_output` (mask in ra), `multi`, `matching` | `debug`: mask sai chiều làm lộ token tương lai; `implement`: multi-head |
| `attention-variants` | MHA, MQA, GQA, MLA, sliding window; tác động tới KV cache | `matching` (biến thể ↔ số KV head), `single`, `numeric` | `implement`: GQA bằng cách nhóm đầu |
| `kv-cache-mechanics` | Prefill và decode, vì sao cần cache, cập nhật cache theo từng token | `ordering`, `single`, `text` | `implement`: decode có cache cho kết quả **trùng khớp** decode không cache |
| `kv-cache-sizing` | Công thức bộ nhớ theo layer/KV head/head dim/dtype/độ dài/batch | **nhiều `numeric`** | `implement`: hàm tính bộ nhớ KV cache; `benchmark`: đo tốc độ có cache vs không cache và so với ước lượng |

Công thức trung tâm:

`bytes_per_token = 2 × n_layers × n_kv_heads × head_dim × bytes_per_element` (hệ số 2 là K và V)

Ví dụ kiểm chứng (cấu hình kiểu Llama-3-8B: 32 layer, 8 KV head, head_dim 128, bf16 = 2 byte):
- Mỗi token: 2 × 32 × 8 × 128 × 2 = **131.072 byte = 128 KiB**.
- Ngữ cảnh 8.192 token: 128 KiB × 8192 = **1 GiB**; 32.768 token = **4 GiB** (batch 1).
- Nếu là MHA đủ 32 KV head: gấp **4 lần** (512 KiB/token).

Widget: `attention-matrix`, `kv-cache-calculator`, `cache-growth`.
Milestone: tự viết lại attention không nhìn code; tính đúng KV cache của một model thật ở nhiều độ dài ngữ cảnh.

### Module 3: `perf-modeling` (section "14. Performance Modeling & Profiling", ~10 giờ)

Câu hỏi trung tâm: *vì sao decode bị chặn bởi băng thông bộ nhớ, và ta ước lượng được tốc độ trước khi đo thế nào?*

| Bài | Nội dung | Loại câu hỏi dự kiến | Bài tập |
|---|---|---|---|
| `memory-hierarchy-and-matmul` | Cache, locality, duyệt theo hàng/cột, blocking, SIMD, đa luồng (C++) | `single`, `numeric` (số lần chạm bộ nhớ), `code_output` | `benchmark` (C++): matmul chia khối nhanh hơn bản ngây thơ ≥ ngưỡng, **kết quả đúng** |
| `arithmetic-intensity-roofline` | FLOP/byte, đỉnh tính toán, băng thông, roofline | `numeric` (cường độ số học), `ordering`, `matching` | `implement`: hàm phân loại phép toán là compute-bound hay memory-bound theo thông số phần cứng |
| `llm-decode-back-of-envelope` | FLOPs/token ≈ 2·N, vì sao decode memory-bound, TPOT lý thuyết = byte đọc mỗi bước / băng thông, tác động của batch | **nhiều `numeric`**, `single`, `multi` | `implement`: công cụ ước lượng TTFT/TPOT/số request đồng thời từ thông số model + GPU; `benchmark`: đo thật và so với ước lượng |

Ví dụ kiểm chứng (số làm tròn, mang tính minh họa): model 8 tỉ tham số bf16 ≈ 16 GB trọng số; GPU băng thông 1 TB/s ⇒ mỗi bước decode batch 1 đọc ~16 GB ⇒ **~16 ms/token (~62 token/s)** là cận trên lý thuyết. Tăng batch thì tải trọng số được chia cho nhiều request nên tốc độ tổng tăng gần tuyến tính cho tới khi chạm giới hạn tính toán.

Widget: `roofline`, `matmul-tiling`.
Milestone: ước lượng TTFT/TPOT trên GPU của bạn rồi so với số đo thật và giải thích chênh lệch.
Điều kiện tiên quyết: C++ cơ bản (mục 1.7); bài đầu của module có phần ôn nhanh.

## Phân loại câu hỏi và bài tập theo mục đích

| Mục đích | Công cụ phù hợp |
|---|---|
| Nhớ khái niệm | `single`, `multi`, `matching` |
| Hiểu quy trình | `ordering`, `text` |
| Đọc code | `code_output` |
| Tính toán ước lượng | `numeric` |
| Viết code theo đặc tả | bài tập `implement` |
| Tìm lỗi thực tế | bài tập `debug` |
| Tối ưu hiệu năng | bài tập `benchmark` |
| Kết nối lý thuyết và thực tế | cặp `numeric` (ước lượng) rồi `benchmark` (đo) |

## Thứ tự viết các module tiếp theo (gợi ý)

Theo mức "phụ thuộc xuôi dòng" của lộ trình: `micrograd-autograd` (mục 5) → `tokenization-bpe` (8.1) → `rope-positional` (8.2) → `mini-gpt` (8, project) → `sampling` (8.5) → `cuda-basics` (15) → `triton-kernels` (16) → `inference-loop` (17) → `paged-kv-cache` (18) → `continuous-batching` (19) → `quantization` (21) → `mini-engine` (25). Mỗi module mới theo công thức ở [09](09-extension-guide.md) mục 2.
