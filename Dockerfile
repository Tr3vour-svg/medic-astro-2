# Build from the repository root:  docker build -t medic-astro .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    PORT=8080 \
    DEV_MODE=false \
    CHECKPOINT_DB_PATH=/app/data/hospital_agent_checkpoints.sqlite \
    REQUIRE_LOGIN=true \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Optional: keep conversations in PostgreSQL (Cloud SQL) instead of local SQLite.
#   docker build --build-arg WITH_POSTGRES=true -t medic-astro .
ARG WITH_POSTGRES=false
RUN if [ "$WITH_POSTGRES" = "true" ]; then \
        pip install --no-cache-dir langgraph-checkpoint-postgres "psycopg[binary,pool]"; \
    fi

COPY app.py ./
COPY core ./core

RUN useradd -m -u 1000 appuser && mkdir -p /app/data && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
CMD ["python", "app.py"]
