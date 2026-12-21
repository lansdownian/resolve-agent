FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
RUN pip install --no-cache-dir . \
    && python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5')"

# Ephemeral-but-writable locations for cloud hosts (Render, HF Spaces, ...).
ENV RESOLVE_QDRANT_PATH=/tmp/resolve-qdrant \
    PORT=8000

EXPOSE 8000
CMD ["sh", "-c", "uvicorn resolve_agent.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
