# ===== Variables =====
PY        ?= python
PIP       ?= pip
APP       ?= app.api.main:app
WORKER    ?= app.workers.runner
ENV_FILE  ?= .env.example
UVICORN_OPTS ?= --host 0.0.0.0 --port 8000 --reload

# ===== Setup =====
.PHONY: install install-dev
install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements-dev.txt
	pre-commit install

# ===== Run (local) =====
.PHONY: run worker
run:
	$(PY) -m uvicorn $(APP) $(UVICORN_OPTS)

worker:
	$(PY) -m $(WORKER)

# ===== Quality =====
.PHONY: fmt lint typecheck test
fmt:
	ruff format .
	black . --line-length 100
	isort . --profile black --line-length 100

lint:
	ruff .

typecheck:
	mypy app

test:
	pytest -q

# ===== Docker (dev) =====
.PHONY: docker-build docker-up docker-down
docker-build:
	docker compose -f infra/docker/docker-compose.dev.yml build

docker-up:
	ENV_FILE=$(ENV_FILE) docker compose -f infra/docker/docker-compose.dev.yml up

docker-down:
	docker compose -f infra/docker/docker-compose.dev.yml down -v

# ===== Utilities =====
.PHONY: freeze
freeze:
	# Optional: lock current environment to exact versions
	$(PIP) freeze --exclude-editable > requirements.lock

.PHONY: help
help:
	@echo "install           - install runtime deps"
	@echo "install-dev       - install dev deps + pre-commit"
	@echo "run               - start FastAPI with reload"
	@echo "worker            - run background worker"
	@echo "fmt               - format code (ruff/black/isort)"
	@echo "lint              - lint code (ruff)"
	@echo "typecheck         - mypy type checking"
	@echo "test              - run pytest"
	@echo "docker-build      - build dev images"
	@echo "docker-up         - start dev stack (compose)"
	@echo "docker-down       - stop dev stack"
	@echo "freeze            - write requirements.lock from current env"

# ===== Ingestion (local) =====
.PHONY: ingest clean-ingest

# Defaults you can override on the command line:
PEOPLE ?= "Elon Musk,Jeff Bezos"
LIMIT  ?= 10
# You can pass extra CLI flags via EXTRA, e.g. EXTRA=--debug or EXTRA="--no-filter --debug"

ingest:
	@mkdir -p data
	$(PY) -m app.ingestion.run \
		--people $(PEOPLE) \
		--limit $(LIMIT) \
		--json  data/hnwi.json \
		--excel data/hnwi.xlsx \
		--out   data/hnwi.csv \
		$(EXTRA)

clean-ingest:
	@rm -f data/hnwi.csv data/hnwi.json data/hnwi.jsonl data/hnwi.xlsx
