FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml ./
COPY app ./app
RUN pip install --no-cache-dir 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir '.[model]' \
    && groupadd --system api && useradd --system --gid api --home-dir /app api \
    && mkdir -p /app/artifacts && chown -R api:api /app
COPY --chown=api:api alembic.ini ./
COPY --chown=api:api migrations ./migrations
USER api
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
