# 12. Kế hoạch xây dựng

Làm theo chặng nhỏ; mỗi chặng kết thúc bằng thứ **chạy được và kiểm tra được**. Không bắt đầu chặng sau khi chặng trước chưa nghiệm thu.

## Hiện trạng

- Tài liệu thiết kế: xong (bộ tài liệu này).
- **B0: xong.** Backend trong `backend/`, kiểm tra bằng `make check` (ruff, mypy strict, import-linter, pytest, `verify_content`). Đã nghiệm thu: `uvicorn` chạy, `GET /api/roadmap` trả 10 phase, 32 mục; `verify_content` chạy trên module mẫu (`backend/tests/fixtures/content`); `Host`/`Origin` lạ trả 403.
- `content/roadmap.yaml` mới là **khung tạm**: tiêu đề theo bảng ở [11](11-content-plan.md); `tag`, `topics`, `project`, `milestones` cần thay bằng nội dung nguyên văn của file lộ trình đầy đủ.
- **B1: xong.** Module `numerical-computing` (mục 2.6) với bài `stable-softmax`: lý thuyết, 9 câu hỏi đủ 7 loại, hai bài tập `implement-softmax` và `debug-softmax`. Đã nghiệm thu: `verify_content` xác nhận starter fail, solution pass 3 lần; qua HTTP, `check` bằng solution pass, bằng starter fail; tiến độ bài và dashboard tăng đúng. Roadmap nay có 33 mục (thêm 2.6, xem [11](11-content-plan.md)).
- **F0: xong.** `frontend/` (Vite, React, TypeScript strict, TanStack Query, React Router, CSS Modules + token theo ADR-013). Kiểu TS sinh từ `openapi.json` (`make api-types`, `make api-types-check` chặn lệch). Trang Tổng quan và Lộ trình đọc dữ liệu thật; module, bài học, lab, ghi chú là trang tạm. Đã nghiệm thu: `make fe-build` rồi mở `http://localhost:8000` thấy tiến độ thật; tick cột mốc lưu và cập nhật số liệu ngay.
- **F1: xong.** Trang bài học (lý thuyết Markdown + KaTeX, directive tự tách, đủ 7 loại câu hỏi, khung thực hành với Monaco, Run/Check, gợi ý, lời giải có xác nhận, nháp, ghi chú tự lưu, đánh dấu đã đọc), trang module và trang Ghi chú. Đã nghiệm thu trên trình duyệt thật: làm trọn bài `stable-softmax` (9/9 câu, 2/2 bài tập; starter fail, solution pass), bài tự đánh dấu đã đọc, Tổng quan và trang module hiện 1/1 bài xong; giao diện 375px không tràn ngang.
- **F2: xong phần mã.** WebSocket `/api/terminal` (shell trên pty, giới hạn số terminal, dọn tiến trình khi đóng), trang Lab với terminal xterm.js, scratchpad Python/C++ và panel thông tin máy. Đã nghiệm thu trên trình duyệt thật (macOS, ngoài container): lệnh chạy trong `workspace/`, kích thước pty theo khung, màu ANSI, Ctrl+C ngắt lệnh, thoát shell rồi mở phiên mới, đổi tab không mất shell, rời trang thì không còn tiến trình shell; scratchpad chạy được Python và C++; 375px không tràn ngang. **Còn lại, làm cùng C0:** gõ `nvidia-smi` thấy GPU; chạy test dọn session (`test_background_job_ignoring_hangup_is_killed`, chỉ chạy trên Linux) trong container; container chạy với `--init`.
- **C0: xong phần mã.** `container/Containerfile` (web → runtime CUDA 13.2 + PyTorch 2.16 cu132 → test), `container/lab.sh` (`build`, `up`, `down`, `restart`, `status`, `shell`, `logs`, `test`, `doctor`, `reset-data`), `container/lab.ps1`. Đã nghiệm thu trên Podman macOS với base Ubuntu 24.04 + PyTorch CPU (không GPU): health `healthy`, bind mount giữ chủ sở hữu máy chủ, `content/` chỉ đọc, chạy được Python/C++/torch, terminal trong lab, rời trang thì job nền (kể cả bỏ qua HUP và `nohup`) bị dọn, `gdb`/`valgrind` chạy dưới `no-new-privileges` + `--cap-drop ALL`, `verify_content` sạch, bộ test backend 249/249 trên Linux (gồm test dọn session). **Còn lại, trên Windows + WSL2 + GPU thật:** `./container/lab.sh doctor` qua hết (GPU, `nvcc`, `torch.cuda.is_available()`, Triton), `lab.ps1` từ PowerShell, terminal gõ `nvidia-smi` (nghiệm thu còn treo của F2).
- **N1, module `numerical-computing`: xong.** Bốn bài (`float-formats`, `rounding-and-nonassociativity`, `stable-softmax`, `online-softmax`) với bài tập `decode-float16`, `quantize-fp8`, `debug-accumulation`, `batch-invariant-matmul`, `implement-softmax`, `debug-softmax`, `implement-online-softmax`, `merge-attention-partials`; nội dung đã được viết lại sâu hơn (FP8 và scale, ULP, triệt tiêu, batch invariance, cross-entropy, chứng minh online softmax, FlashAttention và Flash-Decoding); widget `float-explorer`, `softmax-playground` và control `Slider`, `ToggleButton`. Bắt đầu N1 trước khi C0 qua `doctor` trên máy thật vì nội dung module này không cần GPU; nghiệm thu GPU của C0 vẫn còn treo.
- **N1, module `attention-kv-cache`: xong.** Năm bài (`scaled-dot-product-attention`, `causal-mask-multi-head`, `attention-variants`, `kv-cache-mechanics`, `kv-cache-sizing`) với bài tập `implement-attention`, `debug-causal-mask`, `implement-multi-head`, `implement-gqa`, `implement-kv-cache`, `implement-kv-size`, `benchmark-kv-cache`; widget `attention-matrix`, `kv-cache-calculator`, `cache-growth` (logic kích thước dùng chung ở `widgets/kvcache.ts`). Nghiệm thu GPU của C0 vẫn còn treo.
- **Nội dung đầy đủ theo thứ tự học (docs/11), module `linux-shell` (0.1): xong.** Ba bài (`processes-and-signals`, `files-and-streams`, `shell-scripting`) với bài tập `run-with-timeout` (dừng cả nhóm tiến trình: SIGTERM, ân hạn, SIGKILL), `debug-cli-streams` (stdout/stderr, bộ đệm, BrokenPipe), `debug-log-summary` (file `.sh` chạy bằng bash từ pytest). Editor chọn grammar theo đuôi từng file, thêm grammar shell.
- **Module `git-internals` (0.2): xong.** Ba bài (`objects-and-commits`, `branches-merge-rebase`, `history-and-recovery`) với bài tập `git-objects` (băm blob, tree, commit khớp với git), `merge-base` (tổ tiên, merge base, `a..b`, so với `git merge-base`/`rev-list` trên một lịch sử thật), `debug-bisect`.
- **Module `python-environments` (0.3): xong.** Ba bài (`imports-and-packaging`, `environments-and-dependencies`, `containers-and-gpu`) với bài tập `debug-package-imports` (package chỉ chạy ở một chỗ: import vòng, import theo script, file dữ liệu theo cwd, in khi import), `dependency-resolver` (PEP 440 rút gọn và bộ giải quay lui, so với `packaging` và một bộ giải vét cạn), `layer-cache` (`.containerignore` và khóa cache từng bước).
- **Module `complexity-data-structures` (1.1): xong.** Năm bài (`complexity-and-amortization`, `arrays-and-cache`, `hash-tables`, `heaps-and-priority-queues`, `trees-and-tries`) với bài tập `debug-dynamic-array` (chính sách dung lượng của mảng động, đếm số lần ghi), `benchmark-matmul-order` (bài C++ đầu tiên: nhân ma trận nhanh gấp 3 so với thứ tự i-j-p đo cùng lần chạy, biên dịch `-O3` vì GCC 13 ở `-O2` không vector hóa vòng trong), `open-addressing` (dò tuyến tính, bia mộ, dựng lại bảng, đếm số lần dò), `binary-heap` (C++: heap tổng quát, top-k, trộn k dãy, đếm phép so sánh), `prefix-cache` (radix tree theo token với đuổi lá LRU). Hai bài C++ đã chạy với GCC 13 trong image Lab (arm64); vẫn cần `./container/lab.sh test` trên máy x86-64 thật.
- **Module `algorithms` (1.2): xong.** Bốn bài (`sorting-and-searching`, `graphs-and-topological-order`, `shortest-paths` tách ra từ bài đồ thị vì đủ nội dung cho một bài, `dynamic-programming`) với sáu bài tập Python: `debug-binary-search` (bốn lỗi biên trong lower/upper bound, tìm kiếm trên đáp án, lấy mẫu theo trọng số), `quickselect` (chọn ba đường, đếm phép so sánh, phân vị độ trễ), `task-scheduler` (Kahn với heap, báo chu trình thật, đường găng), `dijkstra-routes` (heap với xóa lười, so với Bellman-Ford, quy hoạch trên DAG với trọng số âm, tách từ Unigram), `edit-distance` (bộ nhớ hai hàng đo bằng tracemalloc, căn chỉnh với quy tắc ưu tiên cố định, WER), `padding-aware-batching` (chọn k bucket padding tối ưu, trạng thái trên các độ dài khác nhau).
- **Module `cpp-memory` (1.3): xong.** Bốn bài (`stack-heap-pointers`, `lifetime-and-undefined-behavior` tách ra vì đời sống đối tượng, undefined behavior và sanitizer đủ cho một bài, `raii-and-smart-pointers`, `value-and-move-semantics`) với bốn bài tập C++ biên dịch dưới AddressSanitizer và UBSan, mỗi test chạy trong một tiến trình con riêng (`tests/check.hpp`) để một lỗi bộ nhớ chỉ làm hỏng test đó: `arena-allocator` (căn lề theo địa chỉ, kiểm tra dung lượng không tràn, marker), `debug-memory-bugs` (view lơ lửng, con trỏ bị vô hiệu khi vector lớn lên, đọc ngoài mảng, tràn số có dấu), `buffer-pool` (unique_ptr với deleter trả khối về pool, trạng thái dùng chung qua weak_ptr), `tensor-rule-of-five` (copy-and-swap với bảo đảm mạnh, move noexcept, allocator đếm và ép thất bại). Rò rỉ được kiểm bằng bộ đếm để kết quả giống nhau trên macOS (không có LeakSanitizer) và trong container.
- **Module `modern-cpp` (1.4): xong.** Bốn bài (`templates-and-stl`, `lambdas-and-algorithms`, và bài luồng dự kiến được tách thành `threads-and-synchronization` và `atomics-and-memory-order` vì memory order đủ cho một bài riêng) với bốn bài tập C++: `ring-buffer` (template ràng buộc bằng concept, iterator thỏa `std::forward_iterator`, phần tử chỉ-move), `topk-sampling` (top-k generic theo comparator với ngân sách số lần so sánh, nucleus), `bounded-queue` (mutex và condition variable, đóng gọn, `pop_batch`) và `spsc-ring` (ring lock-free với release/acquire, `fetch_max` bằng vòng CAS). Hai bài tập luồng biên dịch với ThreadSanitizer; `tests/check.hpp` nhận cả báo cáo của TSan, và mỗi trường hợp test bị dừng sau 5 giây nên một deadlock chỉ làm hỏng trường hợp đó.
- **Module `linear-algebra` (2.1): xong.** Bốn bài (`vectors-and-similarity`, `matrices-and-matmul`, `broadcasting-and-einsum`, `rank-svd-low-rank`), mỗi bài một bài tập Python: `similarity-search` (cosine theo hàng, top-k bằng `argpartition`, so thời gian với `argsort` đo trong cùng lần chạy), `tiled-matmul` (lớp linear theo quy ước `(out, in)`, FLOP/byte/intensity, phép nhân theo tile được kiểm tra bằng một lớp con `ndarray` ghi lại shape của mọi `@`), `debug-broadcasting` (năm lỗi shape im lặng, bộ nhớ đỉnh đo bằng `tracemalloc`) và `low-rank-compression` (SVD mỏng, Eckart–Young, kích thước LoRA). Số đo trong bài lấy từ container Lab (OpenBLAS, ARM64, 4 lõi).
- **Module `calculus-optimization` (2.2): xong.** Ba bài (`derivatives-and-chain-rule`, `gradients-and-jacobians`, `gradient-descent`), mỗi bài một bài tập Python: `scalar-autograd` (engine autograd trên số vô hướng, backward theo thứ tự tô pô không đệ quy, test đếm số lần mỗi nút được xử lý và chạy chuỗi 40 000 nút; kiểm tra gradient bằng sai phân trung tâm), `manual-backprop` (backward viết tay của lớp linear với số chiều đứng trước bất kỳ, ReLU, softmax không dựng Jacobian, cross-entropy ổn định, ghép thành MLP và so với sai phân hữu hạn) và `optimizers` (SGD momentum, AdamW, gradient clipping toàn cục, warmup + cosine; quỹ đạo so với `torch.optim` nhúng sẵn trong test nên test chỉ cần NumPy).
- **Module `probability-information` (2.3): xong.** Bốn bài (`random-variables-and-distributions`, `estimation-and-mle`, `entropy-cross-entropy-kl`, `sampling`), mỗi bài một bài tập Python chỉ dùng NumPy: `running-stats` (`RunningStats` bất biến theo Welford và phép gộp của Chan, khoảng tin cậy; test với dữ liệu quanh 10⁹ và float32, độ phủ 95% qua 2000 thí nghiệm), `bigram-mle` (đếm bằng `np.bincount` với ngưỡng thời gian là tỉ số so với chính `np.bincount` trong cùng lần chạy, làm trơn add-k, NLL, chọn k trên validation; dữ liệu sinh từ một chuỗi Markov đã biết), `information-measures` (entropy, cross-entropy, KL theo từng hàng, KL từ logits có mask `-inf`, perplexity, bits per byte; mọi `RuntimeWarning` là lỗi) và `samplers` (nghịch đảo CDF, Gumbel-max, quy tắc chấp nhận của speculative decoding; kiểm định chi bình phương với seed cố định và một generator giả cho các biên của [0, 1)). Mọi con số trong bài được đo trong container, kể cả bigram và các bộ nén trên chính `docs/`.
- **Module `numpy-arrays` (3.1): xong.** Ba bài (`memory-layout-strides-views`, `vectorization`, `dtypes-and-memmap`), mỗi bài một bài tập Python chỉ dùng NumPy: `strided-views` (strides liền mạch C/F, quyết định reshape không chép so với `np.reshape(copy=False)` trên hàng nghìn view ngẫu nhiên có bước âm và trục stride 0, `broadcast_view` và `sliding_windows` bằng `as_strided`, một test đọc AST từ chối `reshape`/`broadcast_to`), `vectorize-ops` (khoảng cách cặp với giới hạn bộ nhớ đỉnh qua `tracemalloc`, `topk` bằng `argpartition` đúng cả với số nguyên không dấu, `segment_sum` bằng `np.add.at`, mặt nạ padding, trung bình trượt O(n) cộng dồn float64; các test thời gian so với cách làm chậm đo trong cùng lần chạy) và `token-shards` (header int64 little-endian, ghi nguyên tử qua tệp tạm và `os.replace` có test giả lập crash, `open_shard` trả memmap chỉ đọc có kiểm tra magic/version/itemsize/kích thước, `get_batch` với bộ nhớ đỉnh dưới 2 MB trên shard 20 triệu token). Số đo trong bài (temporary elision, OOM khi broadcast 6 GB, memmap so với `np.load`) lấy từ container.
- Tiếp theo: 3.2 `pandas-data`; `perf-modeling` (14) đến theo thứ tự đó.

## Các chặng

### B0. Nền backend chạy được
- Dựng `pyproject.toml`, `requirements.txt`, cấu hình ruff/mypy/import-linter.
- Cài đặt backend theo [02](02-architecture.md) và [03](03-content-model.md), viết test theo [10](10-testing-quality.md) song song (viết grader nào, test grader đó).
- Viết `app/tools/verify_content.py`.
- Tạo `content/roadmap.yaml` đủ 32 mục từ lộ trình.
- **Nghiệm thu:** `pytest` xanh; `uvicorn` chạy; `GET /api/roadmap` trả đúng 10 phase, 32 mục; `verify_content` chạy được trên một module mẫu tối thiểu; kiểm tra tay middleware trả 403 với `Host` lạ.

### B1. Nội dung mẫu và vòng chấm bài
- Viết **một** bài hoàn chỉnh (ví dụ `stable-softmax`) làm khuôn: `theory.md`, `quiz.yaml` đủ vài loại, hai bài tập (implement, debug) với starter/tests/solution.
- **Nghiệm thu:** `verify_content` xác nhận starter fail và solution pass; gọi API `check` bằng solution thì pass, bằng starter thì fail, tiến độ tăng đúng.

### F0. Khung frontend
- Vite + TypeScript + design tokens + layout + router + client API + kiểu TS khớp DTO (cân nhắc sinh từ `openapi.json`).
- Trang Dashboard và Roadmap đọc dữ liệu thật.
- **Nghiệm thu:** mở `http://localhost:8000` (build tĩnh do backend phục vụ), thấy dashboard và roadmap với tiến độ thật.

### F1. Trang bài học
- Renderer markdown (KaTeX, code, directive), nhúng câu hỏi và bài tập, đủ 7 loại câu hỏi, khung thực hành với Monaco, Run/Check, gợi ý, lời giải, ghi chú, đánh dấu đã đọc.
- **Nghiệm thu:** làm trọn bài mẫu ở B1 trên giao diện; tiến độ phản ánh ở dashboard và roadmap sau khi làm.

### F2. Terminal và trang Lab
- xterm.js nối `/api/terminal`, scratchpad Python/C++, panel thông tin máy/GPU.
- **Nghiệm thu:** mở terminal gõ `nvidia-smi` thấy GPU (khi chạy trong container thật).

### C0. Đóng gói container
- `container/Containerfile`, `container/lab.sh`, `container/lab.ps1`, theo [07](07-lab-environment.md).
- **Nghiệm thu:** chạy chuỗi kiểm tra ở cuối [07](07-lab-environment.md) trên máy Windows + WSL2 + GPU thật; `torch.cuda.is_available()` là `True`.

### N1. Ba module viết kỹ
- Viết lần lượt `numerical-computing`, `attention-kv-cache`, `perf-modeling` theo [11](11-content-plan.md), kèm các widget.
- **Nghiệm thu:** mỗi module qua `verify_content`, và người học đầu tiên làm trọn từng bài trên giao diện.

### N2. Hoàn thiện
- Panel milestone trong module, bộ lọc roadmap, tìm kiếm nội dung (tùy chọn), phím tắt, đáp ứng màn hình hẹp.
- Rà soát truy cập (bàn phím, tương phản).
- Gom lệnh `check` chạy toàn bộ kiểm tra; (tùy chọn) E2E Playwright.

### Sau đó
Viết các module tiếp theo theo thứ tự gợi ý ở [11](11-content-plan.md); thêm runner `cuda`; các tính năng như ôn tập lặp lại ngắt quãng theo [09](09-extension-guide.md) mục 8.

## Rủi ro và cách giảm

| Rủi ro | Cách giảm |
|---|---|
| Podman + GPU trên WSL2 không chạy ngay | Làm C0 sớm sau B1/F0, đừng để cuối; có bước `doctor` chẩn đoán |
| Nội dung quá nhiều, viết không kịp | Khung 32 mục đã đủ giá trị điều hướng; mỗi module độc lập, làm tới đâu có giá trị tới đó |
| Bài benchmark chạy không ổn định giữa các máy/lần chạy | Chấm theo tỉ lệ với baseline cùng lần chạy; `verify_content` chạy solution nhiều lần |
| Kiểu TS lệch với DTO Python | Kiểu sinh từ `openapi.json`; `make api-types-check` (trong `make check`) báo lỗi khi lệch |
| Sandbox không đủ chặt | Chấp nhận có chủ ý: chỉ localhost, container rootless có giới hạn tài nguyên ([05](05-execution-security.md)) |
| Nội dung kỹ thuật sai | `verify_content` + người học đầu tiên đọc thử + đối chiếu nguồn cho mọi con số |
| Đổi id nội dung làm mất tiến độ | Id bất biến; chỉ đổi `title` ([08](08-conventions.md)) |
