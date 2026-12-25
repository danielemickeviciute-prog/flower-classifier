FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_PYTHON_DOWNLOADS=0
ENV UV_NO_CACHE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
COPY conf/ ./conf/
COPY templates/ ./templates/
COPY static/ ./static/

COPY models/flower_classifier.keras models/classes.json ./models/

RUN useradd --system --uid 10001 --create-home appuser

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn src.flower_web:app --host 0.0.0.0 --port ${PORT:-8000}"]