# Fraud Detection System

> **📌 Portfolio version:** this project is a portfolio version of the kind of system I build for companies. Client data is confidential and can't be shared publicly, so it is built on non-confidential data that mirrors a real business scenario — the data used is described in this README.

A full-stack system that looks at credit-card transactions **as they happen** and decides, in real time, how likely each one is to be **fraud**. It gives every transaction a risk score from 0% to 100%, explains *why* it made that decision, saves everything to a database, and shows it all on a live dashboard.

Think of it as a digital fraud analyst that never sleeps: a card transaction comes in, the system studies it in a fraction of a second, and either says "this looks normal" or "this looks suspicious — flag it."

```
A card is swiped ──▶ FastAPI ──▶ ML Model ──▶ Risk Score ──▶ Database ──▶ Dashboard
   (transaction)     (the API)   (the brain)   (0%–100%)     (memory)    (the screen)
```

---

## 1. The problem this solves

Banks lose enormous amounts of money to fraudulent card transactions. Someone steals a card number and suddenly there is a R9,000 "cash advance" at 3 a.m. from another country. A human cannot possibly review millions of transactions per day fast enough.

So banks use **machine learning** to do it automatically. The challenge is hard for two reasons:

1. **Fraud is rare.** Out of 1,000 transactions, maybe only 15–20 are fraud. A lazy system that says "everything is fine" would be right 98% of the time and still be useless — it would catch zero fraud.
2. **Speed matters.** The decision has to happen *while the transaction is being authorised*, in milliseconds.

This project is a complete, working example of how a real bank system would tackle that.

---

## 2. What the system actually does (in plain English)

Every time a transaction arrives, the system asks a series of questions:

- How big is the amount compared to what this customer normally spends?
- Is it happening in the middle of the night?
- Is it in a foreign country, far from home?
- Was the physical card present, or was it an online/"card-not-present" purchase?
- Have there been a burst of transactions in the last hour (a sign a stolen card is being drained)?
- What type of merchant is it? (A "cash advance" is riskier than a grocery store.)

It weighs **all of these clues together** using a trained model and produces:

- a **risk score** — a number from 0% (definitely fine) to 100% (almost certainly fraud),
- a **risk band** — `LOW`, `MEDIUM`, or `HIGH`, for quick reading,
- a **decision** — flagged as fraud or cleared,
- an **explanation** — the exact reasons behind the score (so an analyst or auditor can trust it).

No single clue decides the outcome. A large amount alone is not fraud (people buy laptops). A foreign transaction alone is not fraud (people travel). It is the **combination** that matters — and that is exactly what the model learns.

---

## 3. Screenshots

### Monitoring dashboard
The main screen. Live totals at the top (how many transactions were scored, how many were flagged, the overall fraud rate, and the total money flagged). Below: recent transactions, the split of low/medium/high-risk decisions, transaction volume over time, and which merchant categories get flagged most.

![Monitoring dashboard](docs/screenshots/dashboard.png)

### Real-time scoring + explanation
You can type in a transaction yourself and score it live. Here a suspicious one (R9,450 cash advance, foreign country, 3 a.m., card not present) scores **100% — HIGH**. The coloured bars underneath are the **SHAP explanation**: they show which features pushed the risk *up* and by how much. Distance from home and transaction velocity were the biggest red flags.

![Score simulator with SHAP](docs/screenshots/score-simulator.png)

### Per-decision explanation
Click any past transaction in the table and the system re-explains that exact decision. Every score is fully auditable — critical for a bank that must justify why a payment was blocked.

![Explanation modal](docs/screenshots/explanation.png)

### Interactive API documentation
The backend automatically publishes documentation for every endpoint, so other systems (or developers) know exactly how to talk to it.

![API docs](docs/screenshots/api-docs.png)

---

## 4. How it works, step by step

Here is the full journey of one transaction through the system:

1. **A transaction arrives.** Another system (or, in this demo, the seeder / the dashboard form) sends the transaction details to the API as JSON.
2. **The API validates it.** FastAPI checks that all the required fields are present and sensible (amount can't be negative, hour must be 0–23, etc.). Bad data is rejected immediately.
3. **Features are engineered.** The raw fields are turned into the signals the model understands — for example the amount is log-scaled, "is this at night?" is computed, and a "velocity ratio" (recent vs. daily transaction rate) is calculated.
4. **The model scores it.** The trained model (LightGBM in the shipped version) outputs a probability of fraud between 0 and 1.
5. **A decision is made.** The score is compared against a carefully chosen **threshold**. Above it → flagged as fraud (`HIGH`). Well below it → `LOW`. In between → `MEDIUM`.
6. **Everything is saved.** The transaction, its score, the decision, and the full original data are written to the database (PostgreSQL in production, SQLite for local dev) for auditing and future retraining.
7. **The dashboard updates.** The frontend polls the API every few seconds and refreshes the charts and tables so a fraud team sees activity live.
8. **Anyone can ask "why?".** For any transaction, the system can produce a SHAP explanation listing the top reasons behind the score.

---

## 5. How the "brain" (the machine-learning model) is built

The model is not hand-written rules — it is **trained** on examples. Here is the training process in plain terms:

1. **Generate realistic data.** Because real card data is private, this project includes a generator (`data/generate_data.py`) that creates hundreds of thousands of fake-but-realistic transactions, where fraud is *correlated* with the risky patterns described above but never perfectly — just like real life, where fraud is messy and noisy.

2. **Split the data.** It is divided into three groups: **training** (to learn from), **validation** (to tune settings), and **test** (a final, unseen exam). The model never sees the test set during training, so its test score is honest.

3. **Train four different models and compete them:**
   - **Logistic Regression** — a simple, fast baseline.
   - **Random Forest** — many decision trees voting together.
   - **XGBoost** and **LightGBM** — advanced "gradient boosting" models, usually the strongest.
   The best one (by the metric below) is automatically promoted to production.

4. **Handle the rare-fraud problem.** Since fraud is only ~2% of data, the models are told to pay far more attention to the rare fraud cases (using class weights / `scale_pos_weight`), and optionally with **SMOTE**, a technique that creates synthetic fraud examples to balance the training data. These balancing tricks are applied *only* to the training data, never the exam, so results stay honest.

5. **Measure the right thing.** Accuracy is a trap here (a "do nothing" model looks 98% accurate). Instead the project ranks models by **PR-AUC**, which measures how well the model finds the rare fraud cases without crying wolf too often.

6. **Tune the threshold.** By default a model flags fraud at 50% probability, but for rare fraud that misses too much. The project searches for the threshold that maximises **F-beta (β=2)** — a setting that deliberately values *catching fraud* (recall) more than *avoiding false alarms* — and saves that threshold with the model.

7. **Save the finished model.** The trained model, the chosen threshold, the list of features, and the metrics are all saved to `ml/artifacts/`. The API loads this bundle when it starts up.

A representative training run (60,000 rows, ~2% fraud):

| Model               | PR-AUC (higher = better at finding fraud) |
|---------------------|-------------------------------------------|
| Logistic Regression | 0.861                                     |
| Random Forest       | 0.854                                     |
| XGBoost             | 0.867                                     |
| **LightGBM** (winner) | **0.871**                               |

On the final unseen test set, the winning model caught **93% of all fraud** at the tuned threshold.

---

## 6. What the transaction fields mean

Each transaction the system scores has these fields (this is the shared "contract" used by the generator, the model, and the API):

| Field | Plain-English meaning |
|-------|-----------------------|
| `amount` | The transaction amount, in Rand. |
| `merchant_category` | Type of shop: grocery, fuel, electronics, travel, cash_advance, etc. |
| `device_type` | How it was paid: `mobile`, `web`, `pos` (card machine), `atm`. |
| `card_present` | 1 if the physical card was used, 0 if it was online/remote. |
| `country` | Country where the transaction happened. |
| `is_foreign` | 1 if it happened outside the home country. |
| `distance_from_home_km` | How far from the customer's usual location. |
| `amount_to_avg_ratio` | This amount ÷ the customer's normal spend (e.g. 14 = 14× their average). |
| `hour` | Hour of day, 0–23 (used to detect suspicious night activity). |
| `day_of_week` | 0 = Monday … 6 = Sunday. |
| `txn_count_1h` | How many transactions this card made in the last hour (velocity). |
| `txn_count_24h` | How many in the last 24 hours. |
| `seconds_since_last_txn` | Time since the previous transaction on this card. |

The system also derives extra signals from these automatically (log of the amount, an "is it night?" flag, a weekend flag, a velocity ratio, and a "high value" flag).

---

## 7. Features (technical summary)

- Real-time transaction risk scoring with a production ML pipeline.
- Binary fraud classification: `0 = legitimate`, `1 = fraudulent`.
- Four candidate models trained and compared; the best by PR-AUC is auto-promoted.
- Class-imbalance handling via class weights / `scale_pos_weight`, with optional SMOTE.
- Decision threshold tuned for F-beta (recall weighted) and saved with the model.
- SHAP explainability for every prediction — on demand and for stored decisions.
- Synthetic transaction generator producing realistic, noisy fraud signal.
- FastAPI service: single + batch scoring, history, stats, and explanations.
- PostgreSQL stores every decision with its full raw payload for audit and retraining.
- React + Vite + Recharts dashboard with live polling, filtering, and a scoring simulator.
- Fully decoupled tiers communicating only through data contracts and HTTP/JSON.
- Dockerized frontend, backend, one-shot trainer, seeder, and PostgreSQL.
- Tested: ML pipeline, API integration, and a frontend component test (16 tests total).

---

## 8. Run it with Docker (easiest way)

You need [Docker](https://www.docker.com/) installed. Then, from the project folder:

```
cp .env.example .env
docker compose -f deploy/docker-compose.yml up --build
```

What this does, automatically and in order:

1. Starts a **PostgreSQL** database.
2. Runs a one-time **trainer** container that generates data and trains the model.
3. Starts the **API** once the model is ready.
4. Starts the **dashboard**.

Then open:

- Dashboard: http://localhost:5173
- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

Fill the dashboard with demo transactions (in a second terminal):

```
docker compose -f deploy/docker-compose.yml --profile seed up seeder
```

Run in the background instead:

```
docker compose -f deploy/docker-compose.yml up --build -d
```

Stop everything:

```
docker compose -f deploy/docker-compose.yml down
```

Wipe the database and model and start fresh:

```
docker compose -f deploy/docker-compose.yml down -v
docker compose -f deploy/docker-compose.yml up --build
```

---

## 9. Run it locally (without Docker)

**Step 1 — create the model.** Generate data and train:

```
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r ml/requirements.txt
./.venv/Scripts/python.exe data/generate_data.py --rows 200000 --fraud-rate 0.017 --out data/transactions.csv
./.venv/Scripts/python.exe -m ml.train --data data/transactions.csv --out ml/artifacts
```

**Step 2 — run the API:**

```
./.venv/Scripts/python.exe -m pip install -r backend/requirements.txt
MODEL_DIR=$(pwd)/ml/artifacts DATABASE_URL=sqlite:///./fraud.db \
  ./.venv/Scripts/python.exe -m uvicorn backend.app.main:app --reload
```

**Step 3 — run the dashboard** (in another terminal):

```
cd frontend
npm install
npm run dev
```

**Step 4 — add demo data:**

```
./.venv/Scripts/python.exe -m backend.seed --api http://localhost:8000 --count 2000
```

Now open http://localhost:5173.

> On Windows, use `./.venv/Scripts/python.exe`. On macOS/Linux use `.venv/bin/python`.

---

## 10. What each folder does

```
data/      → makes realistic fake transactions to train and test on
ml/        → the "brain": builds features, trains models, picks the best, explains scores
backend/   → the API that scores transactions and saves them; talks to the database
frontend/  → the dashboard website you look at
deploy/    → the Docker recipe that runs everything together
docs/      → screenshots used in this README
```

In more detail:

```
data/
  generate_data.py          # synthetic transaction generator (the shared data schema)

ml/
  config.py                 # the list of features everyone agrees on
  features.py               # turns raw fields into model-ready signals + scaling
  train.py                  # trains all models, compares them, saves the winner
  evaluate.py               # scoring metrics + threshold tuning
  explain.py                # SHAP explanations
  artifacts/                # the saved model, its settings, and metrics
  tests/

backend/
  app/
    main.py                 # starts the API, loads the model
    config.py               # reads settings from environment variables
    database.py             # database connection
    models.py               # the "scored_transactions" table definition
    schemas.py              # the exact shape of API requests and responses
    ml_service.py           # loads the model and scores transactions
    routers/                # the individual API endpoints
      health.py  score.py  transactions.py  stats.py
  seed.py                   # fills the API with demo transactions
  Dockerfile
  tests/

frontend/
  src/
    App.jsx                 # the main dashboard page
    api.js                  # talks to the backend
    components/             # stat cards, charts, table, scoring form
  Dockerfile  nginx.conf  vite.config.js

deploy/
  docker-compose.yml        # runs db → trainer → api → frontend (+ seeder)
```

---

## 11. The API explained

Full interactive docs run at http://localhost:8000/docs. The main endpoints:

| Method | Endpoint | What it does |
|--------|----------|--------------|
| `GET`  | `/health` | Is the service up and is the model loaded? |
| `POST` | `/api/v1/score` | Score one transaction and save the decision. |
| `POST` | `/api/v1/score/batch` | Score many transactions at once. |
| `POST` | `/api/v1/explain` | Explain the risk score for a given transaction. |
| `GET`  | `/api/v1/transactions` | List recent scored transactions (with filters). |
| `GET`  | `/api/v1/explain/{id}` | Re-explain a specific past decision. |
| `GET`  | `/api/v1/stats` | The summary numbers shown on the dashboard. |

Example — scoring a transaction. You send this:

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

And you get back:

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

`risk_score` is the probability of fraud (here 1.2%), `threshold` is the cut-off, and because the score is below it, `risk_band` is `LOW` and `is_fraud_prediction` is `0` (cleared).

---

## 12. Where data is stored

**PostgreSQL** (or SQLite locally) keeps one row per decision in a `scored_transactions` table: the transaction details, the risk score, the threshold, the decision, the risk band, the model name, and the **full original payload as JSON** — so any decision can be replayed, audited, or used to retrain the model later.

**Model artifacts** (`ml/artifacts/`) are the saved "brain":

- `model.joblib` — the trained model plus its data-preparation steps, bundled together so what the model saw in training is exactly what it sees in production (no mismatch).
- `metadata.json` — which model won, the tuned threshold, the feature list, and the metrics.
- `shap_background.joblib` — reference data used to generate explanations.

---

## 13. Testing and verification

Run the full test suite (6 ML + 9 API + 1 frontend = 16 tests):

```
./.venv/Scripts/python.exe -m pytest ml/tests backend/tests -q
cd frontend && npm test
```

Check the system is healthy:

```
curl http://localhost:8000/health
```

Check Docker services and logs:

```
docker compose -f deploy/docker-compose.yml ps
docker compose -f deploy/docker-compose.yml logs --tail=100 api
```

Regenerate the screenshots (API + dashboard must be running and seeded):

```
cd frontend
npm install -D playwright
npx playwright install chromium
node scripts/capture-screenshots.mjs
```

---

## 14. Configuration

Settings live in environment variables. Copy the example file and adjust as needed:

```
cp .env.example .env
```

Key values:

```
POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB   # database credentials
DATABASE_URL                                       # where the API stores data
MODEL_DIR                                          # where the trained model lives
CORS_ORIGINS                                       # which frontends may call the API
TRAIN_ROWS / TRAIN_FRAUD_RATE                      # size + fraud rate of generated data
VITE_API_BASE_URL                                  # where the dashboard finds the API
```

`.env` is ignored by Git — never commit real passwords or secrets.

---

## 15. Deeper architecture notes

See [ARCHITECTURE.md](ARCHITECTURE.md) for how the tiers are kept independent, the class-imbalance strategy in detail, the explainability design, and the production/MLOps considerations.

---

## 16. Tech stack

Python · Pandas · scikit-learn · XGBoost · LightGBM · SHAP · imbalanced-learn · FastAPI · SQLAlchemy · PostgreSQL · React · Vite · Recharts · Docker.

---

## 17. What would come next in a real bank

This is a complete, working prototype. To run it for real, you would add: TLS/HTTPS, proper secret management, request rate-limiting, a model registry (e.g. MLflow) to version models, a live "feature store" to compute velocity features at scale, monitoring for data/model drift, champion/challenger testing before promoting a new model, database backups, and CI/CD pipelines.
