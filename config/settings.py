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
    # Serves the built frontend. Without it the React bundle 404s under
    # gunicorn: django.contrib.staticfiles only serves files under
    # `runserver`, so the app would work in development and show a blank
    # page in Docker -- the worst shape a bug can take.
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "config.urls"
WSGI_APPLICATION = "config.wsgi.application"
# No project templates: the page is build output, served as a file. APP_DIRS
# is on for DRF alone, whose browsable API lives in its own app templates.
# With it off, opening any /api/ URL in a browser answered 500
# (TemplateDoesNotExist: rest_framework/api.html) while curl was fine --
# which is exactly the endpoint a reviewer clicks first.
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates",
              "DIRS": [], "APP_DIRS": True, "OPTIONS": {}}]

DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://copilot:copilot@db:5432/copilot"
)
DATABASES = {"default": dj_database_url.parse(DATABASE_URL, conn_max_age=600)}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
USE_TZ = True

# --- the built frontend -----------------------------------------------
# Two places, because the same Django serves both situations: the Docker
# image receives the compiled bundle at /srv/frontend from the Node build
# stage, while a developer who ran `npm run build` by hand has it under
# web/dist. Whichever exists is used; if neither does, the API still works
# and `/` explains how to build the page (see copilot/views.py).
#
# Note what is NOT listed: web/ itself. docker-compose mounts the source
# there for live Python reload, and serving that directory would publish
# src/, package.json and node_modules under /static/.
STATIC_URL = "static/"
FRONTEND_CANDIDATES = [BASE_DIR / "frontend", BASE_DIR / "web" / "dist"]
FRONTEND_DIR = next((p for p in FRONTEND_CANDIDATES if p.is_dir()), None)
STATICFILES_DIRS = [FRONTEND_DIR] if FRONTEND_DIR else []
STATIC_ROOT = BASE_DIR / ".static"

# Serve straight from STATICFILES_DIRS rather than requiring a
# `collectstatic` pass first. The cost is no hashed-filename manifest,
# which a single-page demo does not need; the gain is that `docker compose
# up` and a local `npm run build` behave identically with no extra step.
WHITENOISE_USE_FINDERS = True
WHITENOISE_AUTOREFRESH = DEBUG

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

# The agent. Provider is named in exactly one other place --
# copilot/agent/llm.py -- so swapping Claude for Gemini is this variable
# and that file, not a change to the graph or the tools.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

# How hard the model thinks. Haiku 5.5 runs adaptive thinking unless told
# otherwise and thinking bills at the output rate -- five times the input
# rate -- so "low" is the default. The questions here are small; raising
# this costs money without making them easier.
LLM_EFFORT = os.environ.get("LLM_EFFORT", "low")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

# How many times the graph may loop back to the model before giving up.
# A confused model calling tools in a circle costs more on every lap,
# because the history it re-sends grows each time. This is a cost control
# as much as a safety one.
AGENT_MAX_ITERATIONS = int(os.environ.get("AGENT_MAX_ITERATIONS", "6"))

# Hard ceiling on total model spend, in dollars, across the life of the
# database. Checked before every call; see copilot/agent/budget.py for why
# it can overshoot by at most one call. Set deliberately low during
# development so a mistake costs cents.
MAX_SPEND_USD = os.environ.get("MAX_SPEND_USD", "0.10")

# --- Tracing ----------------------------------------------------------
# LangChain and LangGraph emit a trace for every node, tool and model call
# on their own. Nothing in this project calls a tracing API; switching
# these on is the whole integration for the chat path. Ingestion is not
# LangChain code and is traced explicitly -- see copilot/ingest/pipeline.py.
LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.environ.get("LANGSMITH_PROJECT", "creative-copilot")

# Tracing requires BOTH the switch and a key. Asking for tracing without a
# key makes the SDK warn on every single call, which buries real log
# output; a demo with a half-configured key should be quiet, not noisy.
LANGSMITH_TRACING = (
    os.environ.get("LANGSMITH_TRACING", "false").strip().lower() == "true"
    and bool(LANGSMITH_API_KEY)
)

# Written back to the environment on purpose. The LangSmith SDK reads
# os.environ directly and knows nothing about Django settings, so deciding
# here and not publishing the decision would leave the two disagreeing --
# settings saying tracing is off while the SDK carries on sending.
os.environ["LANGSMITH_TRACING"] = "true" if LANGSMITH_TRACING else "false"
os.environ["LANGSMITH_PROJECT"] = LANGSMITH_PROJECT

EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL",
                                 "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DIM = 384

# Retrieval. The distance ceiling matters more than k: without it, a
# question the documents do not cover still returns the k least-irrelevant
# chunks, which invites the model to invent an answer.
#
# 0.60 is measured, not chosen. `python manage.py calibrate_retrieval`
# asks eight questions the brand guide answers and six it does not, and
# prints what each threshold costs:
#
#     threshold   kept of 8 real   rejected of 6 unanswerable
#       0.55          5/8              5/6
#       0.60          7/8              5/6
#       0.70          8/8              3/6
#
# 0.55 threw away three real answers. 0.70 let half the unanswerable
# questions through. 0.60 is the knee.
#
# The groups overlap slightly and no threshold separates them completely:
# "what does the brand guide say about discounts?" scores 0.4659 because
# the question names the document, so it matches the guide's own language
# about claims and pricing. A number cannot fix that. The model is shown
# the passage and has to notice it is about superlatives, not discounts --
# which is what the system prompt and the evals check.
RETRIEVAL_TOP_K = int(os.environ.get("RETRIEVAL_TOP_K", "8"))
RETRIEVAL_MAX_DISTANCE = float(os.environ.get("RETRIEVAL_MAX_DISTANCE", "0.60"))

# The ceiling on `read_document`, which returns a document whole instead
# of searching it (copilot/retrieval/search.py). Above this the tool
# returns nothing and says to search, because a truncated document
# presented as the document is the failure it exists to prevent.
#
# 40,000 characters is about 10,000 tokens, or roughly 25 pages of the
# sample guide's density -- a third of a Haiku turn's input at the cheap
# tier, and comfortably inside the 200k context. The sample guide is
# 6,171. A number this far above the real file is deliberate: the cap is
# here to stop a pathological upload, not to second-guess normal ones.
DOCUMENT_READ_MAX_CHARACTERS = int(
    os.environ.get("DOCUMENT_READ_MAX_CHARACTERS", "40000"))

# Chunking, in characters. 2000 was the first guess and it was wrong: the
# five-page brand guide became five chunks, one per page, and a chunk
# holding six unrelated rules embeds as a blur that matches everything
# weakly. At 400 the same guide becomes 19 chunks, each about one rule,
# and the distance to a real question dropped from 0.51-0.79 to 0.42-0.70.
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "400"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "80"))

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", BASE_DIR / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

# Background processing. A bounded pool rather than one thread per upload,
# so ten uploads queue instead of spawning ten threads. See copilot/tasks.py
# for why this is not Celery.
INGEST_WORKERS = int(os.environ.get("INGEST_WORKERS", "2"))

# How long a document may sit on "processing" before it is treated as
# abandoned. The pipeline catches everything it can raise, so a row only
# gets stuck when the process itself dies -- a container restart, an OOM
# kill, a hard stop mid-embedding. Without a ceiling that row stays
# "processing" forever and the browser polls it forever, which looks
# identical to a slow upload and never resolves.
#
# Ten minutes is deliberately generous: a 200-page PDF is minutes of
# embedding on a CPU, and calling a live job dead is worse than waiting.
INGEST_TIMEOUT_SECONDS = int(os.environ.get("INGEST_TIMEOUT_SECONDS", "600"))
