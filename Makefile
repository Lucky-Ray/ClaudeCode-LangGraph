.PHONY: lint format typecheck test test-unit test-integration test-e2e check install \
        dev-server dev-frontend build-frontend

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e ".[all]"

lint:
	$(PYTHON) -m ruff check cc/ tests/

format:
	$(PYTHON) -m ruff format cc/ tests/

typecheck:
	$(PYTHON) -m mypy cc/

test:
	$(PYTHON) -m pytest tests/ -v

test-unit:
	$(PYTHON) -m pytest tests/unit/ -v

test-integration:
	$(PYTHON) -m pytest tests/integration/ -v

test-e2e:
	$(PYTHON) -m pytest tests/e2e/ -v -m e2e

check: lint typecheck test-unit

# Web server commands
dev-server:
	$(PYTHON) -m uvicorn cc.server.app:create_app --factory --reload --port 8000

dev-frontend:
	cd web && npm run dev

build-frontend:
	cd web && npm install && npm run build
