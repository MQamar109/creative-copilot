FROM python:3.11-slim

WORKDIR /srv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so `docker compose up` does not
# download ~90MB on first run, and so the app works without network access
# to Hugging Face at runtime.
ENV SENTENCE_TRANSFORMERS_HOME=/srv/.models
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY . .

EXPOSE 8000

# One worker with threads, not several processes: document ingestion runs
# on an in-process thread pool (copilot/tasks.py), so a single worker keeps
# every queued job visible to the process that accepted the upload.
CMD ["gunicorn", "config.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", "--threads", "8", \
     "--timeout", "120", "--access-logfile", "-"]
