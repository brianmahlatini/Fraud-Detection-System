# Convenience targets. On Windows, run under Git Bash or use the commands directly.
PY ?= ./.venv/Scripts/python.exe
COMPOSE = docker compose -f deploy/docker-compose.yml
ROWS ?= 200000
FRAUD_RATE ?= 0.017

.PHONY: help venv data train test test-ml test-api test-fe api seed \
        up down logs clean

help:
	@echo "Targets: venv data train test api seed up down logs clean"

venv:
	python -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r ml/requirements.txt -r backend/requirements.txt

data:
	$(PY) data/generate_data.py --rows $(ROWS) --fraud-rate $(FRAUD_RATE) --out data/transactions.csv

train:
	$(PY) -m ml.train --data data/transactions.csv --out ml/artifacts

test-ml:
	$(PY) -m pytest ml/tests -q

test-api:
	$(PY) -m pytest backend/tests -q

test-fe:
	cd frontend && npm test

test: test-ml test-api

api:
	MODEL_DIR=$$(pwd)/ml/artifacts DATABASE_URL=sqlite:///./fraud.db \
	$(PY) -m uvicorn backend.app.main:app --reload

seed:
	$(PY) -m backend.seed --api http://localhost:8000 --count 2000

up:
	$(COMPOSE) up --build -d
	@echo "API:       http://localhost:8000/docs"
	@echo "Dashboard: http://localhost:5173"

seed-docker:
	$(COMPOSE) --profile seed up seeder

down:
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f

clean:
	$(COMPOSE) down -v
	rm -f data/*.csv ml/artifacts/*.joblib ml/artifacts/*.json *.db
