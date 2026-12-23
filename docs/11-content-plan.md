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
| `profiling-in-practice` | PyTorch Profiler, Nsight Systems/Compute (kiểm tra trên WSL2 trước, xem docs/07), `perf`; đọc timeline, tìm thời gian GPU rảnh, khớp số đo với ước lượng roofline | `ordering`, `single`, `matching` | `implement`: từ một trace đã ghi, tính thời gian GPU rảnh và kernel chiếm nhiều thời gian nhất |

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

## Kế hoạch đầy đủ theo thứ tự học

Mỗi mục được chia thành các section con (số thập phân), mỗi section con một module viết kỹ theo chuẩn của ba module mẫu: 3-6 bài, mỗi bài lý thuyết chi tiết (khoảng 1500-2500 từ, có ví dụ tính tay và số đo thật), ít nhất 6 câu hỏi thuộc ≥ 3 loại, 1-2 bài tập có test ẩn, review độc lập trước khi commit. Thứ tự viết là thứ tự học: không bài nào dùng kiến thức chưa được dạy ở bài trước nó. Hai module đã viết trước (2.6, 8.3-8.6) được rà lại khi các module nền xong, để thêm liên kết ngược.

Tiêu đề, chủ đề, project và milestone vẫn phải đối chiếu với file lộ trình gốc khi có; bảng dưới là phạm vi tối thiểu.

Bảng có thêm các bài ngoài lộ trình gốc (ADR-018): 8.9–8.11, mục 13.1 mới (`gpu-architecture` thành 13.2), và một bài mới trong 13.2, 14, 18.1, 19.1, 22.1. Mỗi phần thêm vào lấp một chỗ mà các bài sau dựa vào nhưng chưa ai dạy: encoder cho mục 10.1, MoE cho expert parallelism, interconnect cho prefill/decode tách rời và collectives. Nếu file lộ trình gốc đã có chủ đề nào trong số đó thì theo file gốc, không nhân đôi.

| Section | Module | Bài (dự kiến) | Runner |
|---|---|---|---|
| 0.1 | `linux-shell` | (đã xong) processes-and-signals, files-and-streams, shell-scripting | python (chạy bash) |
| 0.2 | `git-internals` | (đã xong) objects-and-commits, branches-merge-rebase, history-and-recovery | python (chạy git) |
| 0.3 | `python-environments` | (đã xong) imports-and-packaging, environments-and-dependencies, containers-and-gpu | python |
| 1.1 | `complexity-data-structures` | (đã xong) complexity-and-amortization, arrays-and-cache, hash-tables, heaps-and-priority-queues, trees-and-tries | python, cpp |
| 1.2 | `algorithms` | (đã xong) sorting-and-searching, graphs-and-topological-order, shortest-paths, dynamic-programming | python |
| 1.3 | `cpp-memory` | (đã xong) stack-heap-pointers, lifetime-and-undefined-behavior, raii-and-smart-pointers, value-and-move-semantics | cpp |
| 1.4 | `modern-cpp` | (đã xong) templates-and-stl, lambdas-and-algorithms, threads-and-synchronization, atomics-and-memory-order | cpp |
| 2.1 | `linear-algebra` | (đã xong) vectors-and-similarity, matrices-and-matmul, broadcasting-and-einsum, rank-svd-low-rank | python |
| 2.2 | `calculus-optimization` | (đã xong) derivatives-and-chain-rule, gradients-and-jacobians, gradient-descent | python |
| 2.3 | `probability-information` | (đã xong) random-variables-and-distributions, estimation-and-mle, entropy-cross-entropy-kl, sampling | python |
| 2.6 | `numerical-computing` | (đã xong) | python |
| 3.1 | `numpy-arrays` | (đã xong) memory-layout-strides-views, vectorization, dtypes-and-memmap | python |
| 3.2 | `pandas-data` | (đã xong) dataframes-and-groupby, cleaning-and-joins, memory-and-performance | python |
| 3.3 | `statistics-experiments` | (đã xong) confidence-and-bootstrap, hypothesis-tests, benchmarking-statistics | python |
| 4.1 | `linear-models` | (đã xong) linear-regression, logistic-regression, regularization | python |
| 4.2 | `model-evaluation` | (đã xong) splits-and-cross-validation, metrics, bias-variance | python |
| 4.3 | `trees-ensembles` | (đã xong) decision-trees, random-forests-and-boosting | python |
| 4.4 | `unsupervised-learning` | (đã xong) k-means, pca | python |
| 5.1 | `micrograd-autograd` | (đã xong) computational-graphs, reverse-mode-autodiff, tensor-autograd | python |
| 5.2 | `neural-networks` | (đã xong) mlp-and-activations, initialization-and-normalization, optimizers-sgd-adam | python |
| 5.3 | `pytorch-training` | (đã xong) tensors-and-modules, training-loop-and-data, mixed-precision-and-checkpointing | python |
| 6.1 | `cnn-vision` (OPTIONAL) | (đã xong) convolution, cnn-architectures | python |
| 7.1 | `tokenization-bpe` | (đã xong) text-to-tokens, byte-pair-encoding, tokenizer-pitfalls | python |
| 7.2 | `embeddings-language-models` | (đã xong) n-gram-models-and-perplexity, word-embeddings, neural-language-models | python |
| 8.1 | `positional-encoding-rope` | (đã xong) sinusoidal-and-learned, rope | python |
| 8.2 | `transformer-block` | (đã xong) layernorm-rmsnorm, mlp-swiglu, residual-and-decoder-block (LayerNorm/RMSNorm, SwiGLU, pre-LN/post-LN và residual đã dạy ở 5.2 bài 1–2: chỉ tóm tắt, tập trung vào việc ghép chúng trong khối decoder) | python |
| 8.3-8.6 | `attention-kv-cache` | (đã xong) | python |
| 8.7 | `mini-gpt` | (đã xong) assembling-gpt, training-a-small-gpt | python |
| 8.8 | `sampling-decoding` | (đã xong) greedy-temperature-top-k-top-p, beam-and-constraints | python |
| 8.9 | `encoder-models` | (đã xong) bidirectional-encoders (BERT, MLM, pooling, bi-encoder và cross-encoder: nền của mục 10.1), encoder-decoder-cross-attention (T5, Whisper, cache của cross-attention tính một lần) | python |
| 8.10 | `mixture-of-experts` | (đã xong) routing-and-load-balancing (router top-k, gating, loss cân bằng tải, capacity và token bị bỏ, shared expert), moe-cost (tham số tổng và tham số hoạt động, FLOP so với byte trọng số khi decode theo batch; nền của expert parallelism ở mục 23.1) | python |
| 8.11 | `state-space-models` (OPTIONAL) | linear-attention-and-recurrence (ôn RNN/LSTM của mục 7.2, linear attention như một RNN), selective-ssm-and-hybrids (Mamba, scan song song, mô hình lai; trạng thái cố định so với KV cache lớn dần). Toán dạy tại chỗ: tích chập và FFT, vì SSM tuyến tính bất biến theo thời gian tính được như một phép tích chập dài | python |
| 9.1 | `pretraining-scaling` | (đã xong) data-and-tokens, compute-6nd, scaling-laws | python |
| 9.2 | `fine-tuning-lora` | (đã xong) full-fine-tuning, lora-and-qlora | python |
| 9.3 | `post-training` | sft (chat template và loss chỉ trên lượt assistant; nhãn −100 ở mục 8.7, bài 1, thêm token ở mục 7.1, bài 3, learning rate, mức quên và LoRA ở mục 9.2: chỉ nhắc lại), reward-models-rlhf (tỉ số xác suất bị cắt của PPO, KL ngược tới mô hình tham chiếu, logprob sau xử lý của mục 8.8, bài 1), dpo-and-grpo. Toán dạy tại chỗ: tối ưu có ràng buộc và nhân tử Lagrange, để suy ra nghiệm đóng của RL có ràng buộc KL mà DPO dựa vào (mục 9.1, bài 3 chỉ dùng phép thế và nêu điều kiện KKT của NNLS trong một câu) | python |
| 10.1 | `retrieval` | embeddings-for-search (huấn luyện contrastive của mô hình embedding: InfoNCE, negative trong batch và hard negative; đánh giá truy hồi; kiến trúc encoder, pooling, bi-encoder và cross-encoder đã có ở mục 8.9, bài 1: chỉ nhắc lại), ann-indexes (LSH cho cosine, IVF-PQ, HNSW; MinHash, LSH theo dải và đường cong chữ S đã có ở mục 9.1, bài 1, product quantization ở mục 4.4, bài 1: chỉ nhắc lại). Toán dạy tại chỗ: bất đẳng thức tập trung và chiếu ngẫu nhiên (Johnson–Lindenstrauss), vì sao LSH, ANN và nén embedding giữ được khoảng cách | python |
| 10.2 | `rag-pipelines` | chunking-and-retrieval, evaluation-of-rag | python |
| 10.3 | `agents-tools` | tool-calling, agent-loops | python |
| 11.1 | `data-engineering` | formats-parquet-arrow (Parquet so với CSV, đọc theo cột và theo bộ lọc đã có ở mục 3.2, bài 3: chỉ nhắc lại), data-pipelines (chạy pipeline trên nhiều máy: điều phối, chạy lại được, phiên bản dữ liệu; các bước lọc, khử trùng lặp, khử nhiễm, shard và packing của dữ liệu tiền huấn luyện đã có ở mục 9.1, bài 1: chỉ nhắc lại) | python |
| 12.1 | `mlops` | experiment-tracking, model-registry-and-deployment | python |
| 13.1 | `computer-architecture` | cpu-pipeline-and-virtual-memory (pipeline, out-of-order, dự đoán nhánh, bộ nhớ ảo, page table, TLB, page fault, huge page; cache và memory order đã có ở mục 1.1, 1.4), host-memory-and-pcie (NUMA, pinned memory, DMA, PCIe, chép host ↔ device) | python, cpp |
| 13.2 | `gpu-architecture` | sms-warps-threads, memory-hierarchy, tensor-cores (đỉnh FLOP/s từ số core và xung nhịp; cách đọc đỉnh BF16 dày đặc trên datasheet đã có ở mục 9.1, bài 2), gpu-memory-allocator (caching allocator của PyTorch, phân mảnh, OOM khi vẫn còn VRAM trống) | python |
| 14 | `perf-modeling` | (xem Module 3 ở trên, thêm bài profiling-in-practice; bài arithmetic-intensity-roofline giải thích vì sao MFU không gần 100 %, định nghĩa MFU và HFU đã có ở mục 9.1, bài 2) | python, cpp |
| 15.1 | `cuda-basics` | kernels-and-indexing, memory-and-transfers | cpp (CUDA) |
| 15.2 | `cuda-optimization` | coalescing-and-shared-memory, reductions, tiled-matmul | cpp (CUDA) |
| 16.1 | `triton-kernels` | triton-programming-model, fused-softmax, triton-matmul | python |
| 17.1 | `inference-loop` | prefill-decode-loop (vòng sinh có KV cache và batch đệm bên trái đã có ở mục 8.7, bài 1: ở đây là thời gian của nó, prefill bị giới hạn bởi compute và decode bởi băng thông bộ nhớ), latency-metrics | python |
| 18.1 | `paged-kv-cache` | paged-attention, prefix-caching, kv-offload-and-tiering (GPU → RAM → SSD, chính sách đuổi, khi nào nạp lại rẻ hơn tính lại) | python |
| 19.1 | `continuous-batching` | static-vs-continuous, schedulers-and-preemption (gồm tính lại hay swap khi preempt), chunked-prefill, fairness-and-slo-scheduling (công bằng giữa tenant, độ ưu tiên, SLO, head-of-line blocking, routing theo prefix cache) | python |
| 20.1 | `inference-optimizations` | speculative-decoding, cuda-graphs-and-fusion | python |
| 21.1 | `quantization` | int8-int4-basics (activation có chiều ngoại lai và LLM.int8(); FP8 và scale ở mục 2.6, bài 1, codebook k-means ở mục 4.4, bài 1, NF4, khối 64 và double quantization ở mục 9.2, bài 2: chỉ nhắc lại), gptq-awq (dữ liệu hiệu chỉnh, giảm sai số của đầu ra chứ không chỉ của trọng số), kv-cache-quantization | python |
| 22.1 | `advanced-serving` | interconnects-and-kv-transfer (NVLink, NVSwitch, InfiniBand và RDMA, topology, thời gian chuyển KV; nền của collectives ở mục 23.1), disaggregated-prefill-decode, multi-lora-serving (chọn adapter theo request, nhiều adapter trong một batch; công thức LoRA, gộp và sai số làm tròn đã có ở mục 9.2, bài 2: chỉ nhắc lại), structured-output (phía serving: grammar engine, chi phí mask trong batch; thuật toán mask ở mục 8.8, bài 2) | python |
| 23.1 | `parallelism` | collectives, data-tensor-pipeline (gồm chia trạng thái huấn luyện bằng ZeRO và FSDP; 16 byte mỗi tham số đã có ở mục 9.1, bài 2: chỉ nhắc lại), expert-parallelism (all-to-all dispatch và combine, chồng giao tiếp lên tính toán, giới hạn số node mỗi token, cân bằng tải giữa các GPU; lớp MoE, routing, capacity và chi phí tham số/byte đã có ở mục 8.10: chỉ nhắc lại) | python |
| 24.1 | `alternative-hardware` (OPTIONAL) | tpu-and-accelerators | python |
| 25.1 | `mini-engine` | engine-architecture, building-the-engine | python |
| 26.1 | `distributed-systems` | consistency-and-consensus, load-balancing-and-routing | python |
| 27.1 | `production-llm` | observability-and-slos, cost-and-capacity | python |
| 28-30 | `research-practice` | reading-papers, reproducing-results, contributing-to-open-source | python |
| 31 | `capstone` | (project) | python |

Các module 15-16 và phần đo thật của 13-25 cần GPU: chỉ viết sau khi C0 qua nghiệm thu GPU trên máy thật.
