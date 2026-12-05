.PHONY: lint typecheck security test cov run

lint:
	ruff check src tests
	ruff format --check src tests

typecheck:
	mypy src --ignore-missing-imports

security:
	bandit -r src -q
	pip-audit -r requirements.lock

test:
	pytest tests/ -q

cov:
	pytest tests/ -q --cov=src --cov-branch --cov-fail-under=95

run:
	uvicorn src.dashboard.app:create_app --factory --host 127.0.0.1 --port 8000 --ws-max-size 4096
