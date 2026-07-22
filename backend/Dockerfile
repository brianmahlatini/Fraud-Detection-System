# Single image used for the API, the one-shot trainer, and the seeder.
# Build context is the repository root so ml/, data/, and backend/ are copied.
FROM python:3.11-slim

# System libs required by lightgbm/xgboost.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first for layer caching.
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Application code (all three tiers of Python code).
COPY ml/ ./ml/
COPY data/ ./data/
COPY backend/ ./backend/

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/models

EXPOSE 8000

# Default: run the API. Overridden by the trainer/seeder services.
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
