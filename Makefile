# One command runs every check (docs/10-testing-quality.md, "Chạy tất cả").
BACKEND := backend
BIN := $(BACKEND)/.venv/bin
FRONTEND := frontend
NPM := npm --prefix $(FRONTEND)
# Same torch as the image (container/Containerfile TORCH_VERSION); outside uv.lock (ADR-016), CPU wheel from PyPI.
TORCH_VERSION := 2.16.0

.PHONY: setup check lint typecheck layers test content dev \
	fe-setup fe-check fe-lint fe-typecheck fe-test fe-build api-types api-types-check

setup: fe-setup
	cd $(BACKEND) && uv sync && uv pip install --python .venv/bin/python "torch==$(TORCH_VERSION)"

check: lint typecheck layers test content fe-check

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

# --- frontend (docs/06-frontend.md) -------------------------------------------

fe-setup:
	$(NPM) ci

fe-check: api-types-check fe-lint fe-typecheck fe-test fe-build

fe-lint:
	$(NPM) run lint

fe-typecheck:
	$(NPM) run typecheck

fe-test:
	$(NPM) run test

# Build the static app the backend serves at http://localhost:8000.
fe-build:
	$(NPM) run build

# TypeScript types are generated from the backend's OpenAPI schema; change a DTO, then run this, same commit.
api-types:
	cd $(BACKEND) && .venv/bin/python -m app.tools.export_openapi > ../$(FRONTEND)/.openapi.json
	$(NPM) run gen:api

# Fails when schema.gen.ts is stale against the backend.
api-types-check:
	cd $(BACKEND) && .venv/bin/python -m app.tools.export_openapi > ../$(FRONTEND)/.openapi.json
	$(NPM) run check:api
