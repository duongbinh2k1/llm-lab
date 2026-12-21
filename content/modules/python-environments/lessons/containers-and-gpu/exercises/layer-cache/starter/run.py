"""Two Containerfiles for one project: which steps rebuild after an everyday change?"""

from layer_cache import build_context, cache_keys

IGNORE = """
.git
**/__pycache__
data
**/.env*
"""

PROJECT = {
    "pyproject.toml": b'[project]\nname = "app"\ndependencies = ["torch"]\n',
    "uv.lock": b"torch 2.8.0+cu128 sha256:...\n",
    "src/app/__init__.py": b"",
    "src/app/model.py": b"HIDDEN = 512\n",
    "src/app/__pycache__/model.cpython-312.pyc": b"\x00compiled",
    ".git/HEAD": b"ref: refs/heads/main\n",
    "data/train.bin": b"\x00" * 64,
    ".env": b"HF_TOKEN=secret\n",
}

NAIVE = [
    "FROM docker.io/library/python:3.12-slim",
    "WORKDIR /app",
    "COPY . .",
    "RUN pip install uv && uv sync --frozen",
    'CMD ["python", "-m", "app.train"]',
]
LAYERED = [
    "FROM docker.io/library/python:3.12-slim",
    "WORKDIR /app",
    "COPY pyproject.toml uv.lock ./",
    "RUN pip install uv && uv sync --frozen --no-install-project",
    "COPY src/ src/",
    'CMD ["python", "-m", "app.train"]',
]

CHANGES = {
    "edit src/app/model.py": {"src/app/model.py": b"HIDDEN = 1024\n"},
    "new commit (.git/HEAD)": {".git/HEAD": b"ref: refs/heads/exp\n"},
    "update uv.lock": {"uv.lock": b"torch 2.9.0+cu128 sha256:...\n"},
}

for title, steps in (("naive, no .containerignore", NAIVE), ("layered, with .containerignore", LAYERED)):
    ignore = IGNORE if steps is LAYERED else ""
    before = cache_keys(steps, build_context(PROJECT, ignore))
    print(f"== {title}")
    for change, edits in CHANGES.items():
        after = cache_keys(steps, build_context(PROJECT | edits, ignore))
        rebuilt = [steps[i].split(" ", 1)[0] + f"#{i}" for i, (old, new) in enumerate(zip(before, after)) if old != new]
        print(f"  {change:24} rebuilds {', '.join(rebuilt) or 'nothing'}")
    print("  .env in the image:", ".env" in build_context(PROJECT, ignore))
