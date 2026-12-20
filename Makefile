# One command runs every check (docs/10-testing-quality.md, "Chạy tất cả").
BACKEND := backend
BIN := $(BACKEND)/.venv/bin

.PHONY: setup check lint typecheck layers test content dev

setup:
	cd $(BACKEND) && uv sync

check: lint typecheck layers test content

lint:
	cd $(BACKEND) && .venv/bin/ruff format --check . && .venv/bin/ruff check .

typecheck:
	cd $(BACKEND) && .venv/bin/mypy

layers:
	cd $(BACKEND) && .venv/bin/lint-imports

test:
	cd $(BACKEND) && .venv/bin/pytest

content:
	cd $(BACKEND) && .venv/bin/python -m app.tools.verify_content

dev:
	cd $(BACKEND) && .venv/bin/uvicorn app.main:create_app --factory --reload --host 127.0.0.1 --port 8000
