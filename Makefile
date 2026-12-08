.PHONY: help install dev test test-models lint train calibrate pipeline serve up down clean

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

install: ## Install package
	pip install -e .

dev: ## Install with dev + tracking extras
	pip install -e ".[dev,tracking,claude]"

test: ## Fast tests (no model downloads)
	pytest -q -m "not model"

test-models: ## Full tests incl. Hugging Face models
	RUN_MODEL_TESTS=1 pytest -q

lint: ## Ruff
	ruff check src tests

train: ## LoRA fine-tune the NLI verifier
	ccs train --epochs 2 --n-train 1200

calibrate: ## Conformal calibration (alpha=0.05)
	ccs calibrate --alpha 0.05 --method crc

pipeline: ## train -> register -> calibrate -> promote
	ccs pipeline --alpha 0.05

serve: ## Run API on :8000
	ccs serve

up: ## API + MLflow + Prometheus + Grafana
	docker compose up --build -d

down:
	docker compose down

clean:
	rm -rf artifacts/_staging_adapter .pytest_cache .ruff_cache mlruns
