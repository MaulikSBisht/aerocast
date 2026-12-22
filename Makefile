# Canonical task runner. CI uses this file.
# Windows developers: use the mirror `.\make.ps1 <target>`, kept in sync target for target.

PYTHON      ?= python
DOCKER_IMAGE ?= aerocast:dev
LOAD_TEST_HOST ?= http://127.0.0.1:8000
LOAD_TEST_USERS ?= 20
LOAD_TEST_RUNTIME ?= 1m

.DEFAULT_GOAL := help
.PHONY: help setup fmt lint type test validate run migrate load-test docker-build image-size fetch-model parity-real dummy-model

help:  ## List available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup:  ## Install dependencies and pre-commit hooks
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pre_commit install

fmt:  ## Format with ruff
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

lint:  ## Lint with ruff (check + format verification)
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

type:  ## Type-check with mypy --strict
	$(PYTHON) -m mypy

test:  ## Run pytest, then enforce the per-package coverage gates
	$(PYTHON) -m pytest --cov=src/aerocast --cov-report=term-missing \
		--cov-report=json:coverage.json
	$(PYTHON) scripts/check_coverage.py

docker-build:  ## Build the production image
	docker build --provenance=false --sbom=false -t $(DOCKER_IMAGE) .

image-size:  ## Report the built image size in MB
	@docker history $(DOCKER_IMAGE) --format '{{.Size}}' --no-trunc | awk '/GB$$/{sub(/GB/,"");s+=$$1*1024} /MB$$/{sub(/MB/,"");s+=$$1} /kB$$/{sub(/kB/,"");s+=$$1/1024} /[0-9]B$$/&&!/[kMG]B$$/{sub(/B/,"");s+=$$1/1048576} END{printf "%s image size: %.1f MB\n", "$(DOCKER_IMAGE)", s}'

fetch-model:  ## Download and verify the pinned model release into models/
	$(PYTHON) scripts/fetch_model.py

dummy-model:  ## Regenerate the committed dummy model fixture
	$(PYTHON) scripts/generate_dummy_model.py

parity-real: fetch-model  ## Tier 3 parity against the real downloaded artifact
	AEROCAST_PARITY_BUNDLE=models $(PYTHON) -m pytest tests/parity -v

validate: lint type test docker-build image-size  ## The done gate: lint + type + test + docker build

run:  ## Run the API locally with reload
	$(PYTHON) -m uvicorn aerocast.main:create_app --factory --app-dir src --reload --host 127.0.0.1 --port 8000

migrate:  ## Apply database migrations
	$(PYTHON) -m alembic upgrade head

load-test:  ## Run Locust headless against LOAD_TEST_HOST
	$(PYTHON) -m locust -f loadtest/locustfile.py --headless \
		--host $(LOAD_TEST_HOST) --users $(LOAD_TEST_USERS) \
		--spawn-rate 5 --run-time $(LOAD_TEST_RUNTIME)
