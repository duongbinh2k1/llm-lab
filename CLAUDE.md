# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current state

Stages **B0 (backend)**, **B1 (template lesson `content/modules/numerical-computing/lessons/stable-softmax`, the model for every future lesson)** **F0 (frontend shell: Dashboard and Roadmap on real data)**, **F1 (lesson, module and notes pages)** and **F2 (Lab page: terminal over `/api/terminal`, scratchpad, machine panel)** and **C0 (container: `container/Containerfile`, `lab.sh`, `lab.ps1`)** are done. GPU acceptance passed on the real machine (Windows + WSL2 + Docker Desktop, RTX 5060 Ti): `doctor` GPU checks, `nvidia-smi` and CUDA PyTorch in the Lab terminal; the TSan doctor step still needs `sudo sysctl vm.mmap_rnd_bits=28` there (docs/07). See `docs/12-build-plan.md` for what follows (N1 → N2). Do not start a stage before the previous one meets its acceptance criteria. N1 is under way: modules `numerical-computing` (4 lessons, widgets `float-explorer`, `softmax-playground`) and `attention-kv-cache` (5 lessons, widgets `attention-matrix`, `kv-cache-calculator`, `cache-growth`) are complete. All 32 sections are now being written in learning order per the table in `docs/11-content-plan.md`: `linux-shell` (0.1), `git-internals` (0.2) and `python-environments` (0.3), 3 lessons each, `complexity-data-structures` (1.1, 5 lessons, the first C++ exercises), `algorithms` (1.2, 4 lessons), `cpp-memory` (1.3, 4 lessons, C++ exercises under ASan/UBSan with the fork-per-case `tests/check.hpp`) `modern-cpp` (1.4, 4 lessons, the threaded exercises under TSan) `linear-algebra` (2.1, 4 lessons, NumPy exercises), `calculus-optimization` (2.2, 3 lessons: scalar autograd, hand-written backprop, optimizers checked against `torch.optim` trajectories), `probability-information` (2.3, 4 lessons: streaming statistics, bigram MLE, information measures from logits, samplers checked by chi-square) `numpy-arrays` (3.1, 3 lessons: strides and copy-free reshape, vectorization with time/memory checks, dtypes and memmapped token shards) and `pandas-data` (3.2, 3 lessons: eval reports with groupby, cleaning/joins/hash splits for an SFT set, chunked log statistics; pandas and pyarrow are runtime dependencies) and `statistics-experiments` (3.3, 3 lessons: Wilson/t/clustered/bootstrap intervals, permutation and McNemar tests with Holm/BH, interleaved benchmarking with quantile and speedup intervals; scipy is a runtime dependency) and `linear-models` (4.1, 3 lessons: least squares by QR with standard errors and power-law fits, logistic/softmax regression with Newton, ridge path from one SVD and lasso by coordinate descent checked by its optimality conditions), `model-evaluation` (4.2, 3 lessons: leakage-free k-fold/stratified/group/time splits and nested CV, classification and LLM-eval metrics checked against brute force, bias–variance by simulation), `trees-ensembles` (4.3, 2 lessons: prefix-sum split search, bagging with out-of-bag error, gradient boosting with Newton leaves and early stopping) and `unsupervised-learning` (4.4, 2 lessons: k-means++/Lloyd with product quantization and ADC, PCA by SVD and randomized SVD), `micrograd-autograd` (5.1, 3 lessons: tape and graph lifetime with version counters, forward/reverse mode with HVP and gradient checkpointing, a NumPy tensor autograd engine), `neural-networks` (5.2, 3 lessons: activations and SwiGLU, initialization and normalization, optimizers in real training with BF16 rounding and Adafactor) and `pytorch-training` (5.3, 3 lessons, the first exercises importing torch: modules and state_dict, training loop and data with gradient accumulation, mixed precision, exact resume and activation checkpointing), `cnn-vision` (6.1, optional, 2 lessons: conv2d by im2col with backward, ResNet blocks, BatchNorm folding and ViT patch embedding), `tokenization-bpe` (7.1, 3 lessons: hand-written UTF-8 and GPT-2 pre-tokenization, byte-level BPE, a debug exercise on tokenizer serving bugs) and `embeddings-language-models` (7.2, 3 lessons: Kneser–Ney, PPMI/SVD and SGNS embeddings, a Bengio-style MLP language model), `positional-encoding-rope` (8.1, 2 lessons: sinusoidal/learned/ALiBi/T5 positions, RoPE layouts and context extension) and `transformer-block` (8.2, 3 lessons: norms, SwiGLU MLP and the Llama-style decoder block with a debug exercise), `mini-gpt` (8.7, 2 lessons: a Llama-style GPT with weight tying, left-padded batched generation with KV cache, then training on the 7.2 byte corpus with sliding-window bits per byte), `sampling-decoding` (8.8, 2 lessons: logits processors in HF and vLLM order with logprobs, beam search with exact stopping, stop sequences and automaton-constrained decoding) , `encoder-models` (8.9, 2 lessons: a post-LN BERT encoder with transformers-exact MLM masking, masked pooling and bi-/cross-encoder costs; a T5-style encoder-decoder with span corruption and a cross-attention cache computed once), `mixture-of-experts` (8.10, 2 lessons: Mixtral/Qwen/Switch/DeepSeek-V3 gating, dispatch/combine, capacity and drop order, aux loss, z-loss and bias balancing; total vs active parameters and decode bytes vs batch), `pretraining-scaling` (9.1, 3 lessons: the data pipeline with MinHash/LSH dedup, packing and resumable sample order; C = 6ND, MFU, checkpoint interval and goodput; scaling laws fitted by variable projection with bootstrap intervals and inference-aware sizing), `fine-tuning-lora` (9.2, 2 lessons: full fine-tuning measured on target and source domains with LLRD, L2-SP, rehearsal and WiSE-FT; LoRA and QLoRA with bitsandbytes-exact NF4 codes, double quantization and merge rounding), `post-training` (9.3, 3 lessons: SFT with token-exact ChatML masks and packing; Bradley–Terry reward models, GAE and PPO against an exactly enumerable optimum; the closed form of KL-regularised RL by Lagrange multipliers, DPO derived from it, GRPO compared with rejection sampling), `retrieval` (10.1, 2 lessons: Lucene BM25, InfoNCE with hard negatives and GradCache, ranking metrics with paired intervals and rank fusion; Johnson–Lindenstrauss, hyperplane LSH and HNSW from the paper with filtered search), `rag-pipelines` (10.2, 2 lessons: chunking with offsets, index sync by content hash, permission filtering before ranking, budgeted context and citation checks; retrieval loss separated from generation loss, ALCE citation metrics, abstention, Rogan–Gladen intervals for an imperfect judge), `agents-tools` (10.3, 2 lessons: tool-call rendering with an exact loss mask, a strict parser and JSON Schema validation; an agent runtime with budgets, ordered checks, confirmation, idempotent retries and unknown outcomes, unbiased pass@k and pass^k), `data-engineering` (11.1, 2 lessons: Arrow and Parquet byte by byte with files pyarrow reads back and pruning that is safe with null and NaN; a pipeline runner with fingerprints, atomic publish, lineage and a quality gate, tested by crashing at every storage operation) and `mlops` (12.1, 2 lessons: run identity, an append-only metric log, the optimism of the winning configuration and successive halving; bundle digests, a registry with compare-and-swap aliases, non-inferiority gates per slice, a sequential canary rule and PSI drift against its sampling noise) are done; `computer-architecture` (13.1) is next, and `state-space-models` (8.11, optional) is postponed. `content/roadmap.yaml` is a provisional skeleton: its tags/topics/projects/milestones must be replaced with the original roadmap's text.

The design docs (`docs/`, Vietnamese, indexed by `docs/README.md`) are the spec. Read the relevant doc before implementing; when a decision changes, update the doc and `docs/adr/0001-decisions.md` in the same change.

## What it is

LLM Systems Lab: a local, single-user learning site following a 32-section (0–31) roadmap on Data Science / AI / LLM Systems Engineering. Lessons mix theory (Markdown + KaTeX), auto-graded quizzes, and code exercises (Python, C++, later CUDA) with hidden tests, plus a real terminal. Everything runs in one rootless Podman container ("lab") on WSL2 with an NVIDIA GPU via CDI; the browser is only the UI. No auth, no deployment, localhost only.

Stack: Python 3.12+ / FastAPI / SQLite backend that also serves the built React + TypeScript + Vite frontend (Monaco, xterm.js, TanStack Query). One process, same origin, no CORS.

## Commands

Backend uses uv with Python 3.12 (`backend/.venv`). From the repo root:

```
make setup        # uv sync, then torch (CPU, outside the lock) for the PyTorch exercises
make check        # everything below; must pass before a change is done
make lint         # ruff format --check + ruff check (line length 120)
make typecheck    # mypy --strict
make layers       # import-linter: layer contracts in backend/pyproject.toml
make test         # pytest
make content      # python -m app.tools.verify_content (add --no-run to skip executing exercises)
make dev          # uvicorn app.main:create_app --factory --reload on 127.0.0.1:8000
```

Container (docs/07, from WSL; `container/lab.ps1 <cmd>` from PowerShell): `./container/lab.sh build|up|down|restart|status|shell|logs|test|doctor|reset-data`. `test` runs the backend suite inside the Linux test image (the only place the terminal's `/proc` session-cleanup test runs). Settings are `LAB_*` env vars at the top of `lab.sh`; the engine is rootless Podman when installed, else Docker (ADR-017; Docker Desktop on the GPU machine), `LAB_ENGINE=podman|docker` overrides; on a machine without an NVIDIA GPU use `LAB_GPU_DEVICE= LAB_BASE_IMAGE=docker.io/library/ubuntu:24.04 LAB_TORCH_INDEX=https://download.pytorch.org/whl/cpu`.

Single test (from `backend/`): `.venv/bin/pytest tests/test_grading.py::TestNumeric::test_parse`. Verify another tree: `.venv/bin/python -m app.tools.verify_content --content-dir tests/fixtures/content`.

Tests use the sample tree in `backend/tests/fixtures/content` (copied per test, so tests may edit it), a `FakeClock`, temp data/workspace dirs, and `TestClient(base_url="http://localhost:8000")`: any other host is rejected with 403 by the localhost middleware. Frontend (Node ≥ 22, from the repo root):

```
make fe-setup         # npm ci
make fe-check         # api-types-check + eslint + tsc + vitest + vite build (also part of `make check`)
make api-types        # regenerate frontend/src/shared/api/schema.gen.ts from the backend's OpenAPI after a DTO change
npm --prefix frontend run dev   # Vite on localhost:5173, proxies /api; run the backend with LAB_ALLOWED_ORIGINS=http://localhost:5173
```

`make fe-build` writes `frontend/dist`, which the backend serves at `http://localhost:8000`. Frontend tests stub `fetch` with `src/test/render.tsx` (`stubApi`, `renderAt` on the real route table) and fixtures in `src/test/fixtures.ts`.

## Architecture

Backend layers under `backend/app/`, one-way dependencies:

```
api → services → {content, storage, execution, grading} → domain
```

- `domain`: pure models, errors (`NotFound`, `InvalidInput`, `LabError`), view DTOs, and `refs.py` — the **only** place progress refs are built (`read:<m>/<l>`, `quiz:<m>/<l>/<q>`, `exercise:<m>/<l>/<e>`, `<module>#<idx>`).
- `content`: reads the `content/` tree on every request (edit content → reload page, no restart).
- `storage`: all SQL (parameterized only); schema changes are **append-only** migrations at the end of `MIGRATIONS`.
- `grading/quiz` and `execution`: registries keyed by `type` / `runner`. A grader subclasses `QuestionGrader[Spec]`: a pydantic `Spec` for its type-specific fields, `private_fields`, `_grade`, optional `_check`/`_public`. Adding a question type, runner or widget = one file + one registry line (backend `default_registry()` and frontend `features/quiz/questions/registry.ts` / `features/widgets/registry.ts`). No `if/else` on type.
- `services`: use cases; collaborators injected via constructor. Lesson-completion rule lives only in `LearningService`.
- `api`: thin routers; never import content/storage/execution/grading. Domain errors map to HTTP in one place, `main.py` (`NotFound` 404, `InvalidInput` 422, `ContentError` 500, `LabError` 400).
- `container.py`: the single composition root — the only place concrete infra classes are constructed. Routers reach services through `app.state.services` (the `Services` bundle in `services/bundle.py`), never by importing the container.
- `tools/verify_content.py` + `tools/verifier.py`: outside the layers; reuse `ExerciseEvaluator` (services/exercises.py) so content is checked through the same path learners use.
- `settings.py`: the only reader of env vars (`LAB_CONTENT_DIR`, `LAB_DATA_DIR`, `LAB_WORKSPACE_DIR`, `LAB_FRONTEND_DIST`, `LAB_RUN_TIMEOUT_S`, `LAB_MAX_CONCURRENT_RUNS`, `LAB_ALLOWED_ORIGINS`, `LAB_SHELL`, `LAB_MAX_TERMINALS`). No `os.environ` or ad-hoc path joining elsewhere.

Frontend: `frontend/src/{app,features,shared}`; features are self-contained and imported only via their `index.ts` (ESLint `no-restricted-imports` enforces this and that `shared` never imports `features`/`app`); server data only through hooks in `shared/api` (query keys in `queries.ts`; progress writes invalidate `progressQueryKeys`); client paths only via `shared/lib/routes.ts`. Every control (button, checkbox, select, text input, segmented filter, disclosure) comes from `shared/ui`; raw `<input>/<select>/<option>/<textarea>/<button>` in `features/` or `app/` fail ESLint, and `Select` is a custom ARIA combobox because native option lists can't be styled. Styling: CSS Modules plus the tokens in `shared/ui/tokens.css` (light theme, docs/06 "Design system", ADR-013), no hard-coded colours; Shiki (static code) and Monaco (editor, bundled locally, lazy chunk via `features/exercise/monacoSetup.ts`) both colour from the `--syntax-*` tokens (ADR-014). Tests load the real `tokens.css`. API types are **generated** (`schema.gen.ts`, re-exported by name in `shared/api/types.ts`), so change the DTO, run `make api-types`, commit both together; `api-types-check` fails on drift. Route filters live in the URL.

## Invariants that are easy to break

- **Answers never reach the browser before answering.** Each grader declares `private_fields`; lessons go through `grader.public_view()`. A test must iterate the whole registry checking no `answer`/`answers`/`regex`/`pairs` leak.
- **Hidden tests are written last** into the temp run dir (starter → learner files → `tests/`), and learners may only overwrite files listed in `files:` (else 422). `safe_join` rejects absolute paths, `..`, escaping symlinks; 512 KB per file.
- An exercise passes only if ≥1 test ran, all passed, no timeout. Zero tests = fail. A C++ test program that crashes or exits non-zero fails even after printing `[PASS]` lines.
- Never use `preexec_fn` (unsafe in the threaded server); rlimits are applied by an exec shim. Concurrent runs are capped by `LAB_MAX_CONCURRENT_RUNS`. Content mistakes (unknown question `type`/`runner`, missing module) raise `ContentError`, not `InvalidInput`.
- Process limits (`execution/process.py`): wall-clock timeout with `SIGKILL` of the `setsid` group, `RLIMIT_CPU = timeout*4+10`, 200 MB `RLIMIT_FSIZE`, no core, stdout/err cut at 60k chars, stdin `/dev/null`. RAM and PIDs are capped at container level; the GPU is not (the container picks the card, VRAM and load are shared, docs/07 "GPU không bị chia"). C++ compile timeout ≥ 30 s.
- The Lab terminal (`execution/terminal.py`, ADR-015) is the one process without rlimits: a shell on a pty in its own session (`start_new_session` + a shim taking the controlling tty), capped at `LAB_MAX_TERMINALS`; on close SIGHUP, then SIGKILL of the shell and everything left in its session. The protocol and pump live in `services/terminal.py`; the router only adapts the WebSocket.
- Security boundary is the rootless container. `api/security.py` rejects a non-localhost `Host`, and any `Origin` that is not same-origin or listed in `LAB_ALLOWED_ORIGINS` (set it to the Vite dev URL during frontend work), for HTTP (403) and WebSocket (close 1008); port published on `127.0.0.1` only. Unknown `/api/` paths return JSON 404, not `index.html`.
- Content ids (`^[a-z0-9][a-z0-9_-]*$`, equal to the directory name) are **immutable** — progress is keyed on them. Rename via `title`.

## Content (`content/`)

`roadmap.yaml` → `modules/<id>/module.yaml` → `lessons/<id>/{lesson.yaml, theory.md, quiz.yaml}` → `exercises/<id>/{exercise.yaml, starter/, tests/, solution/}`. Full schema in `docs/03-content-model.md`. Directives in `theory.md`: `:::question <id>`, `:::exercise <id>`, `:::widget <name> {json}`, `:::note|warning|tip`. Question types: `single`, `multi`, `numeric` (comma = decimal point), `text`, `code_output`, `ordering`, `matching`. Exercise kinds: `implement`, `debug`, `benchmark` (thresholds are ratios against a baseline measured in the same run, never absolute ms).

`verify_content` must stay clean: starter must FAIL tests, solution must PASS three times, every question has a non-empty `explanation`, ≥3 question types per lesson, all refs/directives resolve.

## Conventions

- Lesson content in **Vietnamese**, keeping English technical terms; code, identifiers, file names, comments and commits in **English**.
- Python: `from __future__ import annotations`, absolute `app.` imports, pydantic for boundary data, class suffixes `*Repository/*Service/*Grader/*Runner/*Registry`.
- TS: `strict`, no `any`, labelled and keyboard-accessible controls.
- Conventional Commits with scopes `content, api, services, grading, execution, storage, frontend, container, docs`; keep content and code changes in separate commits.
- Never commit `data/`, `workspace/`, `frontend/dist/`, `node_modules/`, `.venv/`, `__pycache__/`.
