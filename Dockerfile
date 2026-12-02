# --- frontend ----------------------------------------------------------
# The React bundle is compiled here and copied into the Python image as
# static files. Node never reaches the final image and nobody running this
# project needs npm installed: `docker compose up` is still the only
# command. package.json is copied before the sources so a change to a
# component does not re-run `npm ci`.
FROM node:22-alpine AS frontend

WORKDIR /ui
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build


# --- application -------------------------------------------------------
FROM python:3.11-slim

WORKDIR /srv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

# PyTorch BEFORE the other requirements, from its CPU-only index.
#
# sentence-transformers depends on torch, and torch's default wheel on PyPI
# bundles the whole NVIDIA CUDA runtime -- about 6GB of GPU libraries. We
# embed on the CPU, so none of it is ever loaded. Installing the CPU build
# first means pip already has a satisfied torch when it reaches
# requirements.txt, so the CUDA packages are never pulled at all.
#
# This one line is the difference between a 10.5GB image and roughly 2GB.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image so `docker compose up` does not
# download ~90MB on first run, and so the app works without network access
# to Hugging Face at runtime.
ENV SENTENCE_TRANSFORMERS_HOME=/srv/.models
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

COPY . .

# Deliberately not into /srv/web: docker-compose mounts the host's web/
# directory there for live editing, and a mount would hide a build placed
# inside it. config/settings.py looks here first.
COPY --from=frontend /ui/dist /srv/frontend

EXPOSE 8000

# One worker with threads, not several processes: document ingestion runs
# on an in-process thread pool (copilot/tasks.py), so a single worker keeps
# every queued job visible to the process that accepted the upload.
CMD ["gunicorn", "config.wsgi:application", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "1", "--threads", "8", \
     "--timeout", "120", "--access-logfile", "-"]
