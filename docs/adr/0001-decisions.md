# Nhật ký quyết định kiến trúc (ADR)

Mỗi quyết định: bối cảnh → quyết định → hệ quả. Thêm quyết định mới ở cuối, đánh số tăng dần; đừng sửa quyết định cũ, nếu đổi ý thì ghi quyết định mới và đánh dấu cái cũ là "Bị thay thế bởi ADR-n".

---

## ADR-001: Nội dung là dữ liệu (YAML + Markdown), tách khỏi code
**Trạng thái:** chấp nhận
**Bối cảnh:** Phần lớn công việc lâu dài là viết nội dung; nếu mỗi bài là code thì mở rộng chậm và dễ hỏng.
**Quyết định:** Mọi bài, câu hỏi, bài tập là file trong `content/`. Backend chỉ đọc và phục vụ.
**Hệ quả:** Thêm bài không cần deploy code; có thể kiểm tra tự động (`verify_content`); sửa nội dung có hiệu lực ngay (đọc lại file mỗi request). Đổi lại: cần định nghĩa schema chặt và công cụ kiểm tra.

## ADR-002: Phân tầng với quy tắc phụ thuộc một chiều
**Trạng thái:** chấp nhận
**Bối cảnh:** Người dùng yêu cầu bổ sung tính năng/nội dung mà không ảnh hưởng phần khác.
**Quyết định:** `api → services → {content, storage, execution, grading} → domain`, một điểm lắp ráp duy nhất (`container.py`), phụ thuộc truyền qua constructor.
**Hệ quả:** Thay hạ tầng (DB, runner) không đụng service; test dễ; có thể ép bằng import-linter. Đổi lại: nhiều file nhỏ hơn một app "phẳng".

## ADR-003: Registry thay cho chuỗi `if/else`
**Trạng thái:** chấp nhận
**Bối cảnh:** Loại câu hỏi, ngôn ngữ chạy code, widget sẽ tăng dần.
**Quyết định:** Mỗi thứ là một lớp/component đăng ký vào registry theo khóa chuỗi (`type`, `runner`, tên widget). Service tra registry, không biết lớp cụ thể.
**Hệ quả:** Thêm một biến thể = thêm một file + một dòng đăng ký. Loại lạ báo lỗi rõ ràng thay vì hỏng ngầm.

## ADR-004: Container Podman rootless là ranh giới an toàn
**Trạng thái:** chấp nhận
**Bối cảnh:** Ứng dụng chạy code tùy ý; sandbox trong tiến trình không đủ tin cậy và người dùng là chính chủ.
**Quyết định:** Không cố tự xây sandbox; dùng container rootless có giới hạn RAM/CPU/PIDs, cổng chỉ publish `127.0.0.1`. Trong tiến trình chỉ có timeout, giới hạn CPU/file, cắt output để tránh treo máy.
**Hệ quả:** Đơn giản và trung thực về mức an toàn. Không phù hợp để mở cho người lạ (ngoài phạm vi, xem [05](../05-execution-security.md)).

## ADR-005: Test ẩn chỉ được chép vào workspace lúc Check, ghi sau cùng
**Trạng thái:** chấp nhận
**Bối cảnh:** Người học không nên thấy test; code người học không được can thiệp test.
**Quyết định:** Test nằm ngoài `starter/`, không gửi về trình duyệt; workspace ghi starter, rồi file người học, **rồi test**.
**Hệ quả:** Không thể ghi đè test; đổi lại người học khó biết chính xác điều gì được kiểm, nên thông báo của test phải viết để hướng dẫn.

## ADR-006: Không xác thực, chỉ localhost, kiểm tra Host và Origin
**Trạng thái:** chấp nhận
**Bối cảnh:** Một người dùng, máy cá nhân; nhưng endpoint chạy code là mục tiêu hấp dẫn cho trang web độc hại mở cùng trình duyệt.
**Quyết định:** Bỏ đăng nhập; middleware từ chối `Host`/`Origin` ngoài danh sách localhost, áp cho cả WebSocket; không bật CORS.
**Hệ quả:** Chống được DNS rebinding và gọi chéo trang. Nếu sau này muốn truy cập từ máy khác, phải thêm xác thực **trước** khi mở danh sách host.

## ADR-007: SQLite cho tiến độ, không dùng ORM
**Trạng thái:** chấp nhận
**Bối cảnh:** Dữ liệu nhỏ, một người dùng, cần bền và không phải cài thêm gì.
**Quyết định:** `sqlite3` chuẩn của Python, SQL tham số hóa trong `storage/repositories.py`, migration là danh sách câu lệnh chỉ thêm.
**Hệ quả:** Không phụ thuộc thêm; dễ sao lưu (một file). Đổi lại phải tự viết SQL; có thể thay thế sau nhờ lớp repository.

## ADR-008: Tiến độ lưu theo ref ổn định, tính tổng hợp lúc đọc
**Trạng thái:** chấp nhận
**Bối cảnh:** Nội dung thay đổi thường xuyên; không muốn lưu "% hoàn thành" bị lệch khi nội dung đổi.
**Quyết định:** Chỉ lưu sự kiện ở mức mục (đã đọc, đã trả lời đúng, đã pass bài tập, milestone). Tiến độ bài/module/phase tính lúc đọc từ nội dung hiện tại.
**Hệ quả:** Thêm câu hỏi mới tự làm bài về "đang học", đúng ý. Đổi lại: đổi id mục làm mất tiến độ mục đó, nên id bất biến.

## ADR-009: Frontend React SPA do backend phục vụ, một origin
**Trạng thái:** chấp nhận
**Bối cảnh:** Cần giao diện giàu tương tác (editor, terminal, widget) nhưng chỉ chạy local.
**Quyết định:** Vite build ra file tĩnh; FastAPI phục vụ cùng API, có fallback `index.html` cho route client. Lúc phát triển dùng proxy của Vite.
**Hệ quả:** Một process, một cổng, không CORS. Đổi lại: không SSR/SEO (không cần).

## ADR-010: Chấm hiệu năng theo tỉ lệ, không theo số tuyệt đối
**Trạng thái:** chấp nhận
**Bối cảnh:** Máy khác nhau, WSL2 thêm nhiễu, GPU đổi đồng hồ.
**Quyết định:** Bài `benchmark` đo baseline và bài làm trong cùng lần chạy và so sánh tỉ lệ; `verify_content` chạy solution nhiều lần để phát hiện test bất ổn.
**Hệ quả:** Kết quả bền hơn; đổi lại ngưỡng phải đặt thận trọng (còn dư địa so với solution).

## ADR-011: Chỉ nội dung được liệt kê mới thuộc khóa học
**Trạng thái:** chấp nhận
**Bối cảnh:** Thư mục bài học hoặc bài tập có thể tồn tại mà chưa được liệt kê (bản nháp). Trước đây bài tập mồ côi bị chặn nhưng bài học mồ côi vẫn xem được và vẫn ghi tiến độ, tức là hai luật khác nhau cho cùng một khái niệm.
**Quyết định:** Mọi use case lấy bài học và bài tập qua `services/catalog.py` (`listed_lesson`, `listed_exercise`); mục không được liệt kê trả 404.
**Hệ quả:** Viết nháp an toàn ngay trong `content/` mà không làm bẩn tiến độ; `verify_content` vẫn cảnh báo thư mục mồ côi.

## ADR-012: Streak đo sự đều đặn, không đo kết quả
**Trạng thái:** chấp nhận
**Bối cảnh:** Cần quyết định lần làm sai hay đọc lại có tính là "có học" trong ngày không.
**Quyết định:** Mọi lần ghi nhận (đọc, trả lời quiz, `check`) đều tăng hoạt động trong ngày, kể cả khi sai. `Run` và scratch không ghi nhận.
**Hệ quả:** Một ngày làm bài khó mà chưa qua vẫn giữ streak. `resume` chọn bài chưa xong có lần thử gần nhất, tính trên toàn bộ tiến độ, không giới hạn số bản ghi.

## ADR-013: Giao diện sáng tối giản, theme tối để sau
**Trạng thái:** chấp nhận (thay ý "theme tối mặc định" trong bản đầu của [06](../06-frontend.md))
**Bối cảnh:** Hai bản canvas đầu (tối với màu nhấn hổ phách; "giáo trình" xanh Phổ và bút dạ vàng) bị đánh giá là trông giống giao diện AI sinh ra và cũ. So ba hướng trên cùng trang bài học: trắng tinh tế, studio tối, tươi sáng.
**Quyết định:** Chọn hướng trắng tinh tế: nền trắng, viền 1px, Inter + JetBrains Mono tự host, màu chỉ dùng cho nghĩa (đúng, sai, liên kết, tag). Style bằng CSS variables + CSS Modules.
**Hệ quả:** Lý thuyết dài đọc dễ trên nền sáng; editor và terminal dùng theme sáng tương ứng. Theme tối làm ở N2 bằng cách đổi giá trị token.

## ADR-014: Tô màu code bằng Shiki và Monaco dùng chung token màu
**Trạng thái:** chấp nhận
**Bối cảnh:** [06](../06-frontend.md) để ngỏ "Shiki hoặc highlight của Monaco". Monaco nặng (cỡ 1 MB gzip); dùng nó để tô màu code tĩnh buộc mọi trang bài học tải nó, kể cả bài không có bài tập.
**Quyết định:** Code tĩnh (lý thuyết, lời giải, `code_output`) dùng Shiki với theme CSS variables, grammar tải theo từng ngôn ngữ khi gặp. Editor dùng Monaco, theme dựng lúc chạy từ cùng các token `--syntax-*` trong `tokens.css`. Monaco đóng gói cục bộ, chỉ grammar Python và C++, không qua CDN (container không ra mạng). Directive tách bằng hàm riêng thay vì `remark-directive`, để khớp đúng regex của backend.
**Hệ quả:** Một bảng màu cho cả hai nơi, đổi theme (N2) chỉ cần đổi token. Thêm ngôn ngữ = thêm grammar vào `shared/markdown/highlight.ts` và `features/exercise/monacoSetup.ts`. Danh sách tính năng Monaco trong `monacoSetup.ts` phải sinh lại khi nâng cấp `monaco-editor`.

## ADR-015: Terminal là shell trên pty, mỗi kết nối một shell
**Trạng thái:** chấp nhận
**Bối cảnh:** Trang Lab cần terminal thật (docs/01). Có thể nối vào một shell dùng chung (tmux) cho mọi tab, hoặc tạo shell riêng cho mỗi kết nối.
**Quyết định:** Mỗi WebSocket `/api/terminal` một shell riêng trên pty, session riêng từ lúc fork (`start_new_session` + shim nhận terminal điều khiển, không `preexec_fn`), đọc/ghi không chặn trên event loop với giới hạn đệm hai chiều. Tối đa `LAB_MAX_TERMINALS` shell; đóng kết nối thì SIGHUP, rồi SIGKILL shell và mọi tiến trình còn trong session của nó. Giao thức (phân biệt `resize` với phím gõ) và vòng bơm hai chiều nằm ở `services/terminal.py`; router chỉ là lớp chuyển WebSocket. Frontend giữ shell sống khi đổi tab trong trang Lab, đóng khi rời trang. Tab trong terminal dùng cùng phím bật/tắt "Tab chuyển focus" với Monaco.
**Hệ quả:** Đơn giản, không phụ thuộc tmux, không rò tiến trình khi tab bị đóng. Đổi lại: tải lại trang là mất shell và lịch sử của nó. Muốn việc dài sống qua khi đóng tab thì dùng `setsid`/tmux; `nohup` hay `&` thì không.

## ADR-016: Một image ba giai đoạn, một venv, torch ngoài lock
**Trạng thái:** chấp nhận
**Bối cảnh:** C0 cần image chạy được backend, frontend đã build, toolchain CUDA và PyTorch bản GPU ([07](../07-lab-environment.md)). Wheel torch bản CUDA nằm trên index riêng của PyTorch, theo từng bản CUDA, và nặng nhiều GB; `uv.lock` khóa cho macOS/Linux CPU không chứa nó. Test dọn session của terminal chỉ chạy trên Linux.
**Quyết định:** `container/Containerfile` ba giai đoạn: `web` (Node build frontend), `runtime` (`nvidia/cuda:<ver>-devel-ubuntu24.04`, Python 3.12 của Ubuntu, một venv `/opt/venv` thuộc root cho cả server lẫn code người học), `test` (runtime + nhóm dev + `backend/tests`, chạy bằng `lab.sh test`). Torch cài trước, ở lớp riêng, từ index chọn qua build arg (`TORCH_INDEX`, `TORCH_VERSION`, mặc định cu132 / 2.16.0); sau đó `uv sync --frozen --no-dev --no-install-project --inexact` ép mọi gói lock có ghim về đúng bản lock, và `uv pip check` chặn tổ hợp lệch. Container chạy với `--init`, `--userns=keep-id:uid=1000,gid=1000`, cổng `127.0.0.1`, `--security-opt no-new-privileges`, `--cap-drop ALL`, giới hạn RAM/CPU/PID mặc định theo máy. `lab.sh` là nơi duy nhất ghép lệnh container (podman hay docker, ADR-017); `lab.ps1` chỉ chuyển tiếp vào WSL.
**Hệ quả:** Sửa `uv.lock` không tải lại torch. Ngoài container, `make setup` cài cùng bản torch (bản CPU từ PyPI, `TORCH_VERSION` trong `Makefile`, ngoài lock) vào `backend/.venv` sau `uv sync`, vì bài tập PyTorch (từ mục 5.3) chạy bằng chính Python của server và `make content` chạy chúng trên máy phát triển; đổi `TORCH_VERSION` thì đổi cả build arg của image. Đổi cặp CUDA/torch (driver cũ, máy không GPU) chỉ cần biến môi trường, không sửa file. Các gói phụ thuộc riêng của torch (sympy, triton, nvidia-*) không được lock ghim; image base theo tag, không digest, nên build lại sau này có thể khác. Người học không `pip install` vào venv chung được; họ tạo venv riêng trong `/workspace`.

## ADR-017: Docker là engine thứ hai, Podman rootless vẫn là mặc định
**Trạng thái:** chấp nhận
**Bối cảnh:** Máy GPU dùng thật chạy Docker Desktop (WSL integration), không có Podman. ADR-004 lấy container rootless làm ranh giới an toàn; daemon Docker Desktop luôn chạy bằng root, trong VM WSL dùng chung kernel với distro.
**Quyết định:** `lab.sh` chọn engine qua `LAB_ENGINE=podman|docker`; không đặt thì dùng podman nếu có, không thì docker (Podman rootless vẫn được ưu tiên, nhưng máy chỉ có Docker không phải cấu hình gì). Chỉ ba chỗ khác nhau: build (`--format docker` cho podman), ánh xạ user (`--userns=keep-id:uid=1000,gid=1000` với podman; `--user=1000:1000` với docker, và `lab.sh` từ chối khi uid:gid trên máy không phải `1000:1000`, vì docker không có keep-id), GPU (CDI `--device` với podman; `--gpus` với docker, trừ khi `LAB_GPU_DEVICE` là tên CDI). Mọi tùy chọn khác (cổng `127.0.0.1`, `--cap-drop ALL`, `no-new-privileges`, giới hạn RAM/CPU/PID, `--init`) giống hệt. `doctor` coi daemon root là `warn`, không phải lỗi. Build context lọc bằng `.dockerignore` (tên duy nhất Docker đọc, Podman cũng đọc), thay cho `.containerignore`. Truy cập từ máy khác đi qua SSH tunnel tới `127.0.0.1`, không mở cổng hay nới kiểm tra Host/Origin (ADR-006).
**Hệ quả:** Lab chạy được trên Docker Desktop với GPU qua `--gpus` mà không cần NVIDIA Container Toolkit trong WSL. Với Docker root, thoát container (cần lỗ hổng kernel, vì lab chạy uid 1000 không capability) cho root trong VM WSL thay vì một user thường: chấp nhận được cho một lab một người chạy code của chính mình, và được ghi rõ trong `doctor` lẫn [07](../07-lab-environment.md). `lab.ps1` chuyển mọi biến `LAB_*` vào WSL qua `WSLENV`; vì Windows không có biến rỗng, `LAB_GPU_DEVICE=none` cũng nghĩa là không GPU.

## ADR-018: Thêm bài ngoài lộ trình gốc khi các bài sau cần chúng

**Bối cảnh:** Lộ trình gốc không có encoder và cross-attention, mixture-of-experts, state space model, kiến trúc máy tính phía host, bộ cấp phát bộ nhớ GPU, interconnect, KV cache nhiều tầng, lập lịch theo SLO và profiling thực hành, trong khi các bài sau dựa vào chúng (mục 10.1 dùng encoder, 23.1 dùng MoE và interconnect, 22.1 cần thời gian chuyển KV). Các bài đã viết chỉ nhắc tới chúng một hai câu.
**Quyết định:** Thêm chúng vào [11](../11-content-plan.md) ở ngay trước chỗ đầu tiên cần đến: module 8.9 `encoder-models`, 8.10 `mixture-of-experts`, 8.11 `state-space-models` (OPTIONAL), mục 13.1 `computer-architecture` (`gpu-architecture` thành 13.2), và một bài mới trong 13.2, 14, 18.1, 19.1, 22.1. Ranh giới với bài sẵn có được ghi trong bảng (ví dụ constrained decoding: thuật toán ở 8.8, phía serving ở 22.1). Không thêm: một bài compiler riêng, warp scheduler/MPS/MIG, đa phương thức, chịu lỗi khi huấn luyện lớn, bảo mật LLM, diffusion.
**Hệ quả:** Khóa học dài thêm khoảng 11 bài. Section của `roadmap.yaml` cho các mục này có thêm topic; entry module được thêm khi module được viết, như mọi module khác. Nếu file lộ trình gốc đã có chủ đề nào trong số đó, theo file gốc và bỏ phần thêm tương ứng.
