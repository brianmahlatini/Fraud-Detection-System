# Fraud Detection System

Fraud Detection System is a full-stack, real-time credit-card fraud platform with a React + Vite frontend, a FastAPI backend, PostgreSQL transactional storage, a versioned machine-learning model artifact, SHAP explainability, and Docker Compose orchestration.

Every incoming transaction is scored by a gradient-boosted model, assigned a risk band, persisted for audit, and surfaced on a live monitoring dashboard.

```
Transaction ──▶ FastAPI ──▶ ML Model ──▶ Risk Score ──▶ PostgreSQL ──▶ Dashboard
```

The best model by PR-AUC is promoted automatically during training (Logistic Regression and Random Forest baselines, then XGBoost and LightGBM). The decision threshold is tuned for recall-weighted F-beta and shipped alongside the model.

## Screenshots

### Monitoring dashboard
Live KPIs, recent transactions, risk-band distribution, hourly volume, and top flagged merchant categories.

![Monitoring dashboard](docs/screenshots/dashboard.png)

### Real-time scoring + SHAP explainability
Score any transaction and see the signed feature contributions behind the risk score.

![Score simulator with SHAP](docs/screenshots/score-simulator.png)

### Per-decision explanation
Click any stored transaction to replay its SHAP attribution — every decision is auditable.

![Explanation modal](docs/screenshots/explanation.png)

### Interactive API docs
Auto-generated OpenAPI documentation for every endpoint.

![API docs](docs/screenshots/api-docs.png)

## Features

- Real-time transaction risk scoring with a production ML pipeline.
- Binary fraud classification: `0 = legitimate`, `1 = fraudulent`.
- Four candidate models trained and compared: Logistic Regression, Random Forest, XGBoost, LightGBM.
- Automatic model promotion by PR-AUC; the winner is refit on train+validation.
- Class-imbalance handling via class weights / `scale_pos_weight`, with optional SMOTE.
- Decision threshold tuned for F-beta (recall weighted), persisted with the model.
- SHAP explainability for every prediction, on-the-fly and for stored decisions.
- Synthetic transaction generator producing realistic, noisy fraud signal.
- FastAPI service with single + batch scoring, history, stats, and explanation endpoints.
- PostgreSQL stores every scored decision with its full raw payload for audit and retraining.
- React + Vite + Recharts dashboard with live polling, filtering, and a scoring simulator.
- Fully decoupled tiers communicating only through data contracts and HTTP/JSON.
- Dockerized frontend, backend, one-shot trainer, seeder, and PostgreSQL.
- Tested: ML pipeline, API integration, and a frontend component test.

## Run With Docker

```
cp .env.example .env
docker compose -f deploy/docker-compose.yml up --build
```

Open:

- Dashboard: http://localhost:5173
- API docs: http://localhost:8000/docs
- Backend health: http://localhost:8000/health

Run in background:

```
docker compose -f deploy/docker-compose.yml up --build -d
```

Populate the dashboard with synthetic scored transactions:

```
docker compose -f deploy/docker-compose.yml --profile seed up seeder
```

Stop:

```
docker compose -f deploy/docker-compose.yml down
```

Clean database + model volumes:

```
docker compose -f deploy/docker-compose.yml down -v
docker compose -f deploy/docker-compose.yml up --build
```

Bring-up order is enforced automatically: `db` (healthy) → `trainer` (generates data + trains a model, then exits) → `api` (loads the model) → `frontend`.

## Local Development (no Docker)

Generate data and train the model:

```
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r ml/requirements.txt
./.venv/Scripts/python.exe data/generate_data.py --rows 200000 --fraud-rate 0.017 --out data/transactions.csv
./.venv/Scripts/python.exe -m ml.train --data data/transactions.csv --out ml/artifacts
```

Run the API:

```
./.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
MODEL_DIR=$(pwd)/ml/artifacts DATABASE_URL=sqlite:///./fraud.db \
  ./.venv/Scripts/python.exe -m uvicorn backend.app.main:app --reload
```

Run the dashboard:

```
cd frontend
npm install
npm run dev
```

Seed the running API:

```
./.venv/Scripts/python.exe -m backend.seed --api http://localhost:8000 --count 2000
```

## Machine Learning Flow

```
generate data → engineer features → stratified 60/20/20 split
  → train LR / RF / XGBoost / LightGBM (class-imbalance aware)
  → tune threshold for F-beta on validation
  → rank by PR-AUC → refit winner on train+val
  → evaluate on held-out test → persist artifacts (model + metadata + SHAP background)
```

A representative run on 60k synthetic rows at a 2% fraud rate:

| Model               | Val PR-AUC | Val ROC-AUC |
|---------------------|------------|-------------|
| Logistic Regression | 0.861      | 0.997       |
| Random Forest       | 0.854      | 0.997       |
| XGBoost             | 0.867      | 0.997       |
| **LightGBM** (promoted) | **0.871** | **0.997** |

Held-out test: PR-AUC 0.84, ROC-AUC 0.995, recall 0.93 at the tuned threshold.

## Backend API

Interactive docs: http://localhost:8000/docs

### Health

```
GET  /health
GET  /
```

### Scoring

```
POST /api/v1/score
POST /api/v1/score/batch
POST /api/v1/explain
```

Score body:

```
{
  "customer_id": "10432",
  "amount": 249.90,
  "merchant_category": "electronics",
  "device_type": "web",
  "country": "ZA",
  "card_present": 0,
  "is_foreign": 0,
  "distance_from_home_km": 12.3,
  "amount_to_avg_ratio": 1.4,
  "txn_count_1h": 1,
  "txn_count_24h": 6,
  "seconds_since_last_txn": 3600,
  "hour": 14,
  "day_of_week": 2
}
```

Score response:

```
{
  "transaction_id": "e528c057-003d-4e35-9852-4a3db9cae771",
  "customer_id": "10432",
  "risk_score": 0.0123,
  "threshold": 0.017,
  "is_fraud_prediction": 0,
  "risk_band": "LOW",
  "model_name": "lightgbm",
  "scored_at": "2026-07-22T10:07:29.683233Z"
}
```

Batch body:

```
{
  "transactions": [ { ...transaction }, { ...transaction } ]
}
```

### Transactions and explanations

```
GET  /api/v1/transactions?limit=50&offset=0&risk_band=HIGH&only_flagged=true
GET  /api/v1/explain/{transaction_id}
```

`GET /api/v1/explain/{transaction_id}` replays the stored raw payload and returns the SHAP attribution for that exact decision.

### Stats

```
GET  /api/v1/stats
```

Returns aggregate metrics for the dashboard: totals, fraud rate, average risk, risk-band counts, amount flagged, hourly volume, and top flagged merchant categories.

Supported risk bands:

```
LOW, MEDIUM, HIGH
```

## Project Structure

```
data/
  generate_data.py          # synthetic transaction generator (canonical schema)

ml/
  config.py                 # shared feature contract + artifact names
  features.py               # feature engineering + sklearn preprocessing
  train.py                  # train, compare, promote, persist
  evaluate.py               # PR-AUC metrics + F-beta threshold tuning
  explain.py                # SHAP explainer
  artifacts/                # model.joblib, metadata.json, shap_background.joblib
  tests/

backend/
  app/
    main.py                 # FastAPI app factory + lifespan
    config.py               # env-driven settings
    database.py             # SQLAlchemy engine/session
    models.py               # ScoredTransaction ORM
    schemas.py              # Pydantic request/response models
    ml_service.py           # model loading + scoring service
    routers/
      health.py
      score.py
      transactions.py
      stats.py
  seed.py                   # seed the API with synthetic transactions
  Dockerfile
  tests/

frontend/
  src/
    App.jsx
    api.js
    index.css
    components/
      StatCards.jsx
      Charts.jsx
      TransactionsTable.jsx
      ScoreSimulator.jsx
  scripts/
    capture-screenshots.mjs
  Dockerfile
  nginx.conf
  vite.config.js

deploy/
  docker-compose.yml        # db → trainer → api → frontend (+ seeder)

docs/
  screenshots/
```

## Data Storage

### PostgreSQL

Stores every scored decision for audit and retraining:

- `scored_transactions` — transaction attributes, risk score, threshold, prediction, risk band, model name, and the full raw payload as JSON.

SQLite is supported out of the box for local development (`DATABASE_URL=sqlite:///./fraud.db`).

### Model artifacts

The training pipeline writes a self-contained, versioned model bundle that the API loads at startup:

- `model.joblib` — a fitted scikit-learn `Pipeline` (preprocessing + estimator).
- `metadata.json` — chosen model, tuned threshold, feature list, and metrics.
- `shap_background.joblib` — sampled rows for the SHAP explainer.

## Local Commands

Data + training:

```
./.venv/Scripts/python.exe data/generate_data.py --rows 200000 --fraud-rate 0.017 --out data/transactions.csv
./.venv/Scripts/python.exe -m ml.train --data data/transactions.csv --out ml/artifacts
```

Tests:

```
./.venv/Scripts/python.exe -m pytest ml/tests backend/tests -q
cd frontend && npm test
```

Frontend build:

```
cd frontend
npm install
npm run build
```

Regenerate screenshots (requires the API + dashboard running and seeded):

```
cd frontend
npm install -D playwright
npx playwright install chromium
node scripts/capture-screenshots.mjs
```

## Verification

Useful checks:

```
docker compose -f deploy/docker-compose.yml ps
docker compose -f deploy/docker-compose.yml logs --tail=100 api
docker compose -f deploy/docker-compose.yml logs --tail=100 trainer
```

Backend health:

```
curl http://localhost:8000/health
```

Full test suite (16 tests: 6 ML + 9 API + 1 frontend):

```
./.venv/Scripts/python.exe -m pytest ml/tests backend/tests -q
cd frontend && npm test
```

## Environment

Backend and deployment configuration is documented in `.env.example`. Copy it to `.env` before running Docker:

```
cp .env.example .env
```

Important values:

```
POSTGRES_USER
POSTGRES_PASSWORD
POSTGRES_DB
POSTGRES_HOST
POSTGRES_PORT
DATABASE_URL
MODEL_DIR
CORS_ORIGINS
TRAIN_ROWS
TRAIN_FRAUD_RATE
VITE_API_BASE_URL
```

`.env` is ignored by Git. Do not commit real secrets. Use a strong PostgreSQL password outside local development.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the decoupling contract between tiers, class-imbalance strategy, explainability design, and the production/MLOps considerations addressed.

## Tech Stack

Python · Pandas · scikit-learn · XGBoost · LightGBM · SHAP · imbalanced-learn · FastAPI · SQLAlchemy · PostgreSQL · React · Vite · Recharts · Docker.

## Production Notes

Before production, add TLS, strong secret management, rate limiting, a model registry (e.g. MLflow) with versioned artifacts, a real feature store for online velocity/aggregate features, data + prediction drift monitoring, champion/challenger shadow deployment, backups, monitoring, and CI/CD.
