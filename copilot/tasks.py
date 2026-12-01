"""Background work.

Document ingestion -- text extraction, chunking, embedding -- takes tens of
seconds for a large PDF. Holding the HTTP request open for it would mean a
browser timeout on a 200-page file, so the upload endpoint returns
immediately and the work continues behind it.

Why a thread pool and not Celery: Celery needs a broker (Redis), a second
container and a worker process, and buys durability -- a job survives a
restart. Here the work is I/O-bound (file read, model inference, database
writes), bounded in length, and the document's status column already
records failure, so a restart means re-uploading one file rather than
losing data silently. The README states where this stops being the right
answer: multiple app instances, jobs that must survive deploys, or
retries with backoff.

The pool is bounded at INGEST_WORKERS rather than one thread per upload,
so ten uploads queue instead of spawning ten embedding models.
"""

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from django.conf import settings
from django.db import connection

log = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(
    max_workers=settings.INGEST_WORKERS,
    thread_name_prefix="ingest",
)


def _run(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
    """Run a job, log anything it raises, and close its DB connection.

    Django opens a connection per thread and does not close it when the
    thread's work ends. A pool thread is reused for the next job, so
    without this the connection is held for the process's lifetime --
    harmless with two workers, a leak with twenty.
    """
    try:
        fn(*args, **kwargs)
    except Exception:
        # The job itself records failure on the Document row; this is the
        # last resort so a crash is never silent.
        log.exception("background job %s failed", getattr(fn, "__name__", fn))
    finally:
        connection.close()


def submit(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
    """Queue a job on the ingestion pool."""
    return _executor.submit(_run, fn, *args, **kwargs)
