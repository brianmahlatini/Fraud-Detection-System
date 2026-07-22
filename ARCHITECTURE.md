# Architecture

## System overview

```
                    ┌─────────────────────────────────────────────┐
                    │                 Dashboard                    │
                    │        React + Vite + Recharts (nginx)        │
                    └───────────────────────┬─────────────────────┘
                                             │ HTTP (/api, /health)
                    ┌───────────────────────▼─────────────────────┐
                    │                  FastAPI                      │
                    │  routers → MLService → SQLAlchemy             │
                    │  /score  /score/batch  /explain  /stats       │
                    └───────┬───────────────────────────┬─────────┘
                            │ load model.joblib          │ persist decisions
                    ┌───────▼─────────┐         ┌────────▼─────────┐
                    │  Model artifact │         │   PostgreSQL     │
                    │  (LightGBM +    │         │ scored_transactions
                    │  threshold +    │         └──────────────────┘
                    │  SHAP background)│
                    └───────▲─────────┘
                            │ produced offline
                    ┌───────┴─────────────────────────────────────┐
                    │           Training pipeline (ml/)             │
                    │  generate → features → LR/RF/XGB/LGBM →       │
                    │  SMOTE → threshold tune → SHAP → promote      │
                    └──────────────────────────────────────────────┘
```

## Decoupling contract

The three tiers never share in-process state — they agree only on **data
contracts**:

- **Raw feature schema** — defined once in `ml/config.py`
  (`NUMERIC_FEATURES` + `CATEGORICAL_FEATURES`). The data generator emits it,
  the training pipeline consumes it, and the API request schema
  (`backend/app/schemas.py`) mirrors it. Change it in one place and the
  contract propagates.
- **Model artifact** — `model.joblib` (a self-contained sklearn `Pipeline`:
  preprocessing + estimator), `metadata.json` (tuned threshold, chosen model,
  feature list, metrics), and `shap_background.joblib`. The API loads these at
  startup and is otherwise ignorant of how they were produced.
- **HTTP/JSON** — the frontend knows nothing about Python, SQL, or the model;
  it speaks only to the documented REST API.

Because the model ships as a single fitted `Pipeline`, **train/serve skew is
structurally prevented**: the exact same scaler and one-hot encoder fitted
during training run at inference time. The only hand-written transform,
`engineer_features`, is pure and row-wise, so a single transaction scores
identically to a batch.

## Handling class imbalance (fraud ≈ 1–3%)

1. **Cost-sensitive learning** — `class_weight="balanced"` (LR/RF) and
   `scale_pos_weight = negatives/positives` (XGBoost/LightGBM) rather than
   naively resampling.
2. **Optional SMOTE** (`--smote`) applied *only* to the training fold, inside
   the pipeline, so validation and test sets stay untouched (no leakage).
3. **PR-AUC**, not accuracy or ROC-AUC alone, is the model-selection metric —
   it is the honest signal under heavy imbalance.
4. **Threshold tuning** — the operating point maximises F-beta (β=2, recall
   weighted) over the PR curve instead of defaulting to 0.5, and is persisted
   with the model so serving and training agree.

## Explainability

Every decision is auditable. `FraudExplainer` picks the correct SHAP explainer
for the estimator family (TreeExplainer for the boosters, LinearExplainer for
LR) and returns signed, ranked feature contributions both on-the-fly
(`POST /api/v1/explain`) and for any stored decision
(`GET /api/v1/explain/{id}`), replaying the persisted raw features.

## Production / MLOps considerations addressed

- **Reproducibility** — fixed seeds throughout; deterministic artifacts.
- **Containerised** — one backend image reused for API, one-shot trainer, and
  seeder; multi-stage frontend build served by nginx; Postgres with a healthcheck.
- **Ordered bring-up** — `service_completed_successfully` on the trainer and
  `service_healthy` on the DB/API gate downstream services.
- **Audit trail** — the full raw payload of every scored transaction is stored
  as JSON for replay and retraining.
- **Config via environment** — twelve-factor style; no secrets in code.
- **Tested** — ML pipeline, API integration, and a frontend component test.

## Where this would go next

- Model registry + versioned artifacts (MLflow) instead of a flat directory.
- A real feature store to compute velocity/aggregate features online.
- Drift monitoring on the incoming feature distribution and score distribution.
- Async scoring queue (Kafka) for high-throughput ingestion.
- Champion/challenger shadow deployment before promotion.
