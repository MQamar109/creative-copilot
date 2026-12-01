"""Django settings for Creative Copilot.

Everything environment-specific is read here and nowhere else, so swapping
the model, the database or the retrieval tuning is a one-file change.
"""

import os
from pathlib import Path

import dj_database_url
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- Django core ------------------------------------------------------
# This is a take-home demo with no public deployment and no user accounts.
# A generated development key is used when none is supplied, so the project
# runs from a fresh clone without a secret. A real deployment must set
# DJANGO_SECRET_KEY.
SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-not-for-production")
DEBUG = os.environ.get("DJANGO_DEBUG", "true").lower() == "true"
ALLOWED_HOSTS = os.environ.get("DJANGO_ALLOWED_HOSTS", "*").split(",")

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "django.contrib.staticfiles",
    "rest_framework",
    "copilot",
]

# No auth, sessions or admin: this demo has no users to authenticate.
# Per-user data separation is listed in the README as a known limitation.
MIDDLEWARE = [
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates",
              "DIRS": [BASE_DIR / "web"], "APP_DIRS": False, "OPTIONS": {}}]

DATABASES = {
    "default": dj_database_url.parse(
        os.environ.get("DATABASE_URL", "postgresql://copilot:copilot@db:5432/copilot"),
        conn_max_age=600,
    )
}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "web"] if (BASE_DIR / "web").exists() else []
USE_TZ = True

REST_FRAMEWORK = {
    "DEFAULT_RENDERER_CLASSES": [
        "rest_framework.renderers.JSONRenderer",
        "rest_framework.renderers.BrowsableAPIRenderer",
    ],
    # django.contrib.auth is not installed, so DRF must not reach for
    # AnonymousUser -- importing it pulls in the auth models and raises
    # "Model class ... isn't in an application in INSTALLED_APPS" on every
    # request. Setting both to the empty case is the documented way to run
    # DRF without the auth app. Caught by tests/test_health.py.
    "DEFAULT_AUTHENTICATION_CLASSES": [],
    "DEFAULT_PERMISSION_CLASSES": [],
    "UNAUTHENTICATED_USER": None,
}

# --- Application settings --------------------------------------------
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL",
                                 "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384

# Retrieval. The distance ceiling matters more than k: without it, a
# question the documents do not cover still returns the k least-irrelevant
# chunks, which invites the model to invent an answer.
RETRIEVAL_TOP_K = int(os.environ.get("RETRIEVAL_TOP_K", "8"))
RETRIEVAL_MAX_DISTANCE = float(os.environ.get("RETRIEVAL_MAX_DISTANCE", "0.55"))

# Chunking, in characters (~500 tokens at ~4 chars/token).
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "300"))

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", BASE_DIR / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# Background processing. A bounded pool rather than one thread per upload,
# so ten uploads queue instead of spawning ten threads. See copilot/tasks.py
# for why this is not Celery.
INGEST_WORKERS = int(os.environ.get("INGEST_WORKERS", "2"))
