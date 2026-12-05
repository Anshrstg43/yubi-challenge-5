FROM python:3.14-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock || pip install --no-cache-dir -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md Makefile ./

RUN pytest -q

CMD ["python", "-m", "apms.cli", "--accounts", "50", "--days", "504", "--scenario", "stress_crisis", "--adversarial"]
