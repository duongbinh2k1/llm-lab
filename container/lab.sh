#!/usr/bin/env bash
# Control the lab container (docs/07-lab-environment.md). Run from WSL, any directory:
#   ./container/lab.sh <build|up|down|restart|status|shell|logs|test|doctor|reset-data> [options]
# Every setting below can be overridden by an environment variable of the same name.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly ROOT

# Container engine: podman (rootless, preferred) or docker (Docker Desktop with WSL integration, or Docker
# Engine, preferably rootless). Unset: podman if installed, else docker. Only build_target, cmd_up and the
# doctor checks differ between the two.
default_engine() {
  if command -v podman >/dev/null 2>&1; then echo podman
  elif command -v docker >/dev/null 2>&1; then echo docker
  else echo podman  # neither: `need podman` names what to install
  fi
}
ENGINE="${LAB_ENGINE:-$(default_engine)}"
IMAGE="${LAB_IMAGE:-localhost/llm-lab:latest}"
TEST_IMAGE="${LAB_TEST_IMAGE:-localhost/llm-lab-test:latest}"
NAME="${LAB_CONTAINER:-lab}"
PORT="${LAB_PORT:-8000}"
DATA_DIR="${LAB_HOST_DATA_DIR:-$ROOT/data}"
WORKSPACE_DIR="${LAB_HOST_WORKSPACE_DIR:-$ROOT/workspace}"
CACHE_VOLUME="${LAB_CACHE_VOLUME:-lab-cache}"
# Resource caps are mandatory: the backend limits CPU time and file size per run, not RAM or process count.
# Defaults fit the machine (the WSL VM may be capped by .wslconfig): 3/4 of its RAM, at most 8 CPUs.
default_memory() { awk '/^MemTotal:/ { printf "%dm", $2 * 3 / 4 / 1024 }' /proc/meminfo 2>/dev/null || true; }
default_cpus() { local n; n="$(nproc 2>/dev/null || echo 8)"; if [ "$n" -gt 8 ]; then n=8; fi; echo "$n"; }
MEMORY="${LAB_MEMORY:-$(default_memory)}"
CPUS="${LAB_CPUS:-$(default_cpus)}"
PIDS="${LAB_PIDS:-4096}"
SHM="${LAB_SHM:-2g}"
# Empty or "none" to run without a GPU (the lab still works; CUDA exercises and the GPU panel do not); "none" is
# for PowerShell, where an empty variable does not exist. A CDI device name (contains "/") goes to --device:
# Podman, or Docker 25+ with CDI enabled. Anything else is a Docker --gpus value ("all", "device=0").
default_gpu() { if [ "$ENGINE" = docker ]; then echo all; else echo nvidia.com/gpu=all; fi; }
GPU_DEVICE="${LAB_GPU_DEVICE-$(default_gpu)}"
if [ "$GPU_DEVICE" = none ]; then GPU_DEVICE=""; fi
# Image build arguments; see the top of container/Containerfile. Empty means the Containerfile default.
BASE_IMAGE="${LAB_BASE_IMAGE:-}"
TORCH_INDEX="${LAB_TORCH_INDEX:-}"
TORCH_VERSION="${LAB_TORCH_VERSION:-}"
readonly ENGINE IMAGE TEST_IMAGE NAME PORT DATA_DIR WORKSPACE_DIR CACHE_VOLUME MEMORY CPUS PIDS SHM GPU_DEVICE \
  BASE_IMAGE TORCH_INDEX TORCH_VERSION

say() { printf '%s\n' "$*"; }
die() { printf 'lab: %s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$1 not found${2:+: $2}"; }
engine() { "$ENGINE" "$@"; }
# `container inspect` and `image inspect` behave the same in podman and docker.
exists() { engine container inspect "$NAME" >/dev/null 2>&1; }
image_exists() { engine image inspect "$IMAGE" >/dev/null 2>&1; }
running() { [ "$(engine container inspect --format '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ]; }
uses_cdi() { [[ "$GPU_DEVICE" == */* ]]; }

case "$ENGINE" in
  podman | docker) ;;
  *) die "LAB_ENGINE must be podman or docker, not '$ENGINE'" ;;
esac

usage() {
  cat <<EOF
Usage: ./container/lab.sh <command>        (engine: $ENGINE; LAB_ENGINE=podman|docker overrides)

  build        build the lab image ($IMAGE)
  up           start the lab at http://localhost:$PORT (builds the image if missing)
  down         stop and remove the container; data/ and workspace/ stay
  restart      down, then up
  status       container state and health
  shell        bash inside the running lab
  logs [-f]    server logs
  test         build the test image and run the backend test suite on Linux
  doctor       check the host, the GPU and the running lab step by step
  reset-data   delete data/ (progress, notes), after confirmation
EOF
}

build_target() {
  local target="$1" tag="$2"
  local args=(--file "$ROOT/container/Containerfile" --target "$target" --tag "$tag")
  if [ -n "$BASE_IMAGE" ]; then args+=(--build-arg "BASE_IMAGE=$BASE_IMAGE"); fi
  if [ -n "$TORCH_INDEX" ]; then args+=(--build-arg "TORCH_INDEX=$TORCH_INDEX"); fi
  if [ -n "$TORCH_VERSION" ]; then args+=(--build-arg "TORCH_VERSION=$TORCH_VERSION"); fi
  need "$ENGINE"
  # Podman builds OCI images by default, and those drop HEALTHCHECK; Docker always builds the docker format.
  if [ "$ENGINE" = podman ]; then args=(--format docker "${args[@]}"); fi
  engine build "${args[@]}" "$ROOT"
}

cmd_build() { build_target runtime "$IMAGE"; }

# Files the lab writes in data/ and workspace/ must belong to the host user.
user_args() {
  if [ "$ENGINE" = podman ]; then
    # The host user becomes uid 1000 ("lab") inside, whatever its uid outside.
    echo --userns=keep-id:uid=1000,gid=1000
    return
  fi
  # Docker has no keep-id: the lab runs as 1000:1000, which is the host user only if that is its uid.
  [ "$(id -u):$(id -g)" = "1000:1000" ] \
    || die "with Docker the lab runs as uid:gid 1000:1000, but you are $(id -u):$(id -g), so it could not write data/ and workspace/; use Podman (LAB_ENGINE=podman)"
  echo --user=1000:1000
}

gpu_args() {
  if [ -z "$GPU_DEVICE" ]; then return; fi
  if [ "$ENGINE" = docker ] && ! uses_cdi; then echo "--gpus=$GPU_DEVICE"; else echo "--device=$GPU_DEVICE"; fi
}

cmd_up() {
  need "$ENGINE"
  need curl
  [ -n "$MEMORY" ] || die "cannot read /proc/meminfo; set LAB_MEMORY (e.g. LAB_MEMORY=16g)"
  # Before anything slow or destructive: a uid Docker cannot map stops here, not after a build.
  local user gpu
  user="$(user_args)"
  gpu="$(gpu_args)"
  if running; then say "lab is already running: http://localhost:$PORT"; return; fi
  if exists; then engine rm "$NAME" >/dev/null; fi
  image_exists || cmd_build
  mkdir -p "$DATA_DIR" "$WORKSPACE_DIR"

  local args=(
    --detach --name "$NAME"
    --init
    "$user"
    # 127.0.0.1 only: nothing outside this machine reaches the lab.
    --publish "127.0.0.1:$PORT:8000"
    --shm-size "$SHM" --memory "$MEMORY" --cpus "$CPUS" --pids-limit "$PIDS"
    # Learner code and the shell run here: no setuid escalation, no capabilities.
    --security-opt no-new-privileges --cap-drop ALL
    --volume "$ROOT/content:/app/content:ro,z"
    --volume "$DATA_DIR:/data:z"
    --volume "$WORKSPACE_DIR:/workspace:z"
    --volume "$CACHE_VOLUME:/home/lab/.cache"
  )
  if [ -n "$gpu" ]; then args+=("$gpu"); fi
  engine run "${args[@]}" "$IMAGE" >/dev/null
  wait_healthy
  say "lab is up: http://localhost:$PORT"
}

readonly START_TIMEOUT_S=60
wait_healthy() {
  local attempt
  for attempt in $(seq 1 "$START_TIMEOUT_S"); do
    if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then return; fi
    running || { engine logs --tail 30 "$NAME" >&2; die "the lab exited while starting (logs above)"; }
    sleep 1
  done
  die "the lab did not answer on port $PORT within $START_TIMEOUT_S s; see ./container/lab.sh logs"
}

cmd_down() {
  need "$ENGINE"
  exists || { say "lab is not running"; return; }
  # Stop first: SIGTERM, then SIGKILL after 10 s (`rm --force` alone kills at once under docker).
  if running; then engine stop -t 10 "$NAME" >/dev/null; fi
  engine rm --force "$NAME" >/dev/null
  say "lab stopped"
}

cmd_status() {
  need "$ENGINE"
  exists || { say "lab: not created"; return; }
  engine ps --all --filter "name=^${NAME}\$" --format '{{.Names}}  {{.Status}}  {{.Ports}}'
}

cmd_shell() {
  need "$ENGINE"
  running || die "lab is not running (./container/lab.sh up)"
  engine exec --interactive --tty --workdir /workspace "$NAME" bash
}

cmd_logs() { need "$ENGINE"; engine logs "$@" "$NAME"; }

cmd_test() {
  build_target test "$TEST_IMAGE"
  # No bind mounts: the suite uses its own temp dirs and copies of the fixture tree. The GPU is for the CUDA
  # runner tests, which skip themselves without one (LAB_GPU_DEVICE=none).
  local args=(--rm --init) gpu
  gpu="$(gpu_args)"
  if [ -n "$gpu" ]; then args+=("$gpu"); fi
  engine run "${args[@]}" "$TEST_IMAGE"
}

cmd_reset_data() {
  [ -d "$DATA_DIR" ] || { say "nothing to delete: $DATA_DIR does not exist"; return; }
  if running; then die "stop the lab first (./container/lab.sh down): it holds the database open"; fi
  local answer
  read -r -p "Delete $DATA_DIR (progress, quiz answers, notes)? This cannot be undone. Type 'delete': " answer
  [ "$answer" = "delete" ] || { say "kept"; return; }
  rm -rf -- "$DATA_DIR"
  say "deleted $DATA_DIR"
}

# ---- doctor -------------------------------------------------------------------------------------------
FAILED=0
# check fails the doctor; advise only prints a warning (a known trade-off, not a broken setup).
run_check() {
  local level="$1" label="$2"; shift 2
  local output
  if output="$("$@" 2>&1)"; then
    printf '  ok    %s\n' "$label"
  else
    if [ "$level" = FAIL ]; then FAILED=1; fi
    printf '  %-4s  %s\n' "$level" "$label"
    if [ -n "$output" ]; then printf '%s\n' "$output" | tail -n 5 | sed 's/^/        /'; fi
  fi
  return 0
}
check() { run_check FAIL "$@"; }
advise() { run_check warn "$@"; }

on_wsl_fs() { case "$ROOT" in /mnt/[a-z]/*) return 1 ;; *) return 0 ;; esac; }
# On WSL the driver's nvidia-smi lives in /usr/lib/wsl/lib, which is often not on PATH.
host_gpu() {
  local smi
  smi="$(command -v nvidia-smi || true)"
  if [ -z "$smi" ] && [ -x /usr/lib/wsl/lib/nvidia-smi ]; then smi=/usr/lib/wsl/lib/nvidia-smi; fi
  [ -n "$smi" ] || { echo "nvidia-smi not found (on WSL: /usr/lib/wsl/lib/nvidia-smi, from the Windows driver)"; return 1; }
  "$smi" --query-gpu=name,driver_version --format=csv,noheader
}
podman_rootless() { [ "$(podman info --format '{{.Host.Security.Rootless}}')" = "true" ]; }
docker_rootless() {
  local info
  info="$(docker info --format '{{.OperatingSystem}}: {{range .SecurityOptions}}{{.}} {{end}}')" || return 1
  [ -n "$info" ] || { echo "docker info printed nothing: is the daemon running?"; return 1; }
  case "$info" in
    *rootless*) return 0 ;;
    *) echo "$info"
       echo "the Docker daemon runs as root (Docker Desktop always does): a container escape gets root in the WSL VM"
       echo "the lab still drops every capability and runs as uid 1000; Podman or rootless Docker avoid the risk"
       return 1 ;;
  esac
}
cdi_gpu() { nvidia-ctk cdi list | grep -F "$GPU_DEVICE"; }
health() { curl -fsS "http://127.0.0.1:$PORT/api/health"; }
in_lab() { engine exec "$NAME" "$@"; }
torch_cuda() { in_lab python -c 'import sys, torch; ok = torch.cuda.is_available(); print(torch.__version__, "cuda", torch.version.cuda, "available", ok); sys.exit(0 if ok else 1)'; }
triton() { in_lab python -c 'import triton; print(triton.__version__)'; }
writable() { in_lab sh -c 'for d in /data /workspace; do t="$d/.lab-doctor"; touch "$t" && rm "$t" || exit 1; done'; }
# The C++ exercises fork every test case under ASan/UBSan or TSan; old TSan runtimes abort on some kernels
# ("unexpected memory mapping" with a high vm.mmap_rnd_bits), so build and run one forked program with each.
sanitizers() {
  in_lab sh -c 'd=$(mktemp -d) && cd "$d" && cat > s.cpp <<CPP
#include <sys/wait.h>
#include <unistd.h>
#include <thread>
int main() {
    pid_t pid = fork();
    if (pid == 0) { int x = 0; std::thread t([&] { x = 1; }); t.join(); _exit(x == 1 ? 0 : 1); }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) && WEXITSTATUS(status) == 0 ? 0 : 1;
}
CPP
  for f in "-fsanitize=address,undefined" "-fsanitize=thread"; do
    g++ -std=c++20 -O1 -g -pthread $f s.cpp -o s && ./s || { echo "failed with $f"; rm -rf "$d"; exit 1; }
  done
  rm -rf "$d"'
}

cmd_doctor() {
  need "$ENGINE"
  need curl
  say "Host ($ENGINE)"
  check "project lives in the WSL file system, not /mnt/<drive>" on_wsl_fs
  if [ "$ENGINE" = podman ]; then
    check "podman runs rootless" podman_rootless
  else
    advise "docker runs rootless" docker_rootless
  fi
  if [ -n "$GPU_DEVICE" ]; then
    check "nvidia-smi sees a GPU on the host" host_gpu
    # docker --gpus needs no CDI spec; the checks inside the lab show whether the GPU arrived.
    if uses_cdi; then check "CDI spec lists $GPU_DEVICE (nvidia-ctk cdi list)" cdi_gpu; fi
  fi
  say "Lab container"
  if ! running; then
    printf '  FAIL  container %s is not running (./container/lab.sh up)\n' "$NAME"
    exit 1
  fi
  check "GET /api/health answers on 127.0.0.1:$PORT" health
  check "data/ and workspace/ are writable from the lab" writable
  check "C++ sanitizers (ASan/UBSan, TSan) run forked programs" sanitizers
  if [ -n "$GPU_DEVICE" ]; then
    check "nvidia-smi inside the lab" in_lab nvidia-smi
    check "nvcc inside the lab" in_lab nvcc --version
    check "PyTorch sees CUDA" torch_cuda
    check "Triton imports" triton
  fi
  if [ "$FAILED" -ne 0 ]; then say "Some checks failed (details under each)."; exit 1; fi
  say "All checks passed. Open http://localhost:$PORT/lab"
}

main() {
  local command="${1:-}"
  if [ $# -gt 0 ]; then shift; fi
  case "$command" in
    build) cmd_build ;;
    up) cmd_up ;;
    down) cmd_down ;;
    restart) cmd_down; cmd_up ;;
    status) cmd_status ;;
    shell) cmd_shell ;;
    logs) cmd_logs "$@" ;;
    test) cmd_test ;;
    doctor) cmd_doctor ;;
    reset-data) cmd_reset_data ;;
    -h | --help | help | "") usage ;;
    *) usage >&2; exit 2 ;;
  esac
}

main "$@"
