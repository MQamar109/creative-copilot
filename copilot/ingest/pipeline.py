"""The ingestion job: file on disk -> searchable chunks in the database.

This runs on a background thread (see copilot/tasks.py), so nothing here
may raise into a request. Every failure path ends with the Document row
carrying status=failed and a message a person can act on, because a job
that dies quietly leaves a document stuck on "processing" forever and the
user never learns why.
"""

import hashlib
import logging
from datetime import timedelta
from pathlib import Path, PureWindowsPath

from django.conf import settings
from django.db import transaction
from django.utils import timezone
from langsmith import traceable

from copilot.ingest.chunk import chunk_pages
from copilot.ingest.embeddings import embed_texts
from copilot.ingest.extract import ExtractionFailed, UnsupportedFile, extract
from copilot.models import Document, DocumentChunk

log = logging.getLogger(__name__)


def hash_bytes(data: bytes) -> str:
    """SHA-256 of a file's contents, used to spot a re-upload."""
    return hashlib.sha256(data).hexdigest()


# --- traced steps -----------------------------------------------------
#
# The chat path traces itself: every LangGraph node, tool and model call is
# a LangChain object and the SDK records it without being asked. Ingestion
# is plain Python and emits nothing, so the three expensive steps are
# wrapped by hand. That is the whole reason this section exists -- the
# brief asks for uploads to be traced too, and "it happens automatically"
# is only true of the half of the system built on LangChain.
#
# `@traceable` is a no-op when tracing is off, so these cost nothing in a
# test run or a deployment with no key.
#
# What each step reports is chosen, not default. Handing the tracer a list
# of 384-dimension vectors would upload about a megabyte of floats per
# document to display a number nobody can read; the summaries below are
# what someone debugging a slow upload actually wants.

# A note on the two shapes, because they are not the same and the
# difference is silent: `process_inputs` receives a dict of the call's
# arguments, while `process_outputs` receives the returned value itself.
# Writing both as dicts makes the output summariser throw, the SDK logs
# "process_outputs failed ... dropping outputs" and carries on, and the
# trace simply arrives with nothing in it. Nothing fails. Only a real
# traced run shows the mistake.

def _pages_summary(pages) -> dict:
    pages = pages or []
    return {"pages": len(pages),
            "characters": sum(len(p.text) for p in pages)}


def _chunks_summary(chunks) -> dict:
    chunks = chunks or []
    return {"chunks": len(chunks),
            "mean_characters": (sum(len(c.text) for c in chunks) // len(chunks))
            if chunks else 0}


def _vectors_summary(vectors) -> dict:
    return {"vectors": len(vectors or [])}


def _path_input(inputs: dict) -> dict:
    """Send the file's name, not where it lives on this machine.

    The default would ship an absolute path -- user account and directory
    layout included -- to a third-party service on every upload. The
    filename is the part anyone debugging actually needs.

    `PureWindowsPath` and not `Path`, which is the whole point of this
    being three lines instead of one. `Path` is `PosixPath` in the
    container, and PosixPath does not treat a backslash as a separator --
    so a Windows-shaped path handed to it comes back *entirely unchanged*
    and the leak this function exists to prevent happens anyway. The test
    for it passed on the developer's Windows machine and failed in Docker,
    where the app actually runs.
    `PureWindowsPath` splits on both separators, so the result does not
    depend on which platform is asking. A privacy control should not.

    The trade: a POSIX filename containing a literal backslash is legal
    and would be truncated here. In a trace label that is the right way
    round -- a clipped name costs a debugger a moment, a leaked home
    directory cannot be taken back.
    """
    path = inputs.get("path")
    return {"file": PureWindowsPath(str(path)).name if path else None}


@traceable(run_type="parser", name="extract_text",
           process_inputs=_path_input, process_outputs=_pages_summary)
def _extract(path: Path):
    return extract(path)


@traceable(run_type="parser", name="chunk_pages",
           # Without this the whole extracted document is uploaded as the
           # input of this span, having already been uploaded as the
           # output of the one before it. Megabytes, twice, per upload.
           process_inputs=lambda inputs: _pages_summary(inputs.get("pages")),
           process_outputs=_chunks_summary)
def _chunk(pages):
    return chunk_pages(pages)


@traceable(run_type="embedding", name="embed_chunks",
           process_inputs=lambda inputs: {"chunks": len(inputs.get("texts") or [])},
           process_outputs=_vectors_summary)
def _embed(texts: list[str]):
    return embed_texts(texts)


@traceable(run_type="chain", name="ingest_document")
def ingest_document(document_id: str) -> None:
    """Extract, chunk, embed and store one document.

    Takes an id rather than a Document instance: the job runs on another
    thread, and passing the object would carry a row read before the thread
    started. Re-reading it here means the job always acts on current state.

    Traced as one run with three children, so a slow upload can be blamed
    on the right step. Extraction and embedding are the two that take real
    time, and which of them dominates depends entirely on the file.
    """
    document = Document.objects.get(pk=document_id)
    path = Path(document.file_path())

    try:
        pages = _extract(path)
        chunks = _chunk(pages)
        if not chunks:
            raise ExtractionFailed("The file produced no text to index.")

        vectors = _embed([c.text for c in chunks])

        with transaction.atomic():
            # Delete-then-insert so re-running the job for one document is
            # safe; without it a retry would collide with the unique
            # constraint on (document, chunk_index).
            DocumentChunk.objects.filter(document=document).delete()
            DocumentChunk.objects.bulk_create([
                DocumentChunk(
                    document=document,
                    chunk_index=chunk.index,
                    page=chunk.page,
                    text=chunk.text,
                    embedding=vector,
                )
                for chunk, vector in zip(chunks, vectors)
            ])

            pages_with_numbers = [p.number for p in pages if p.number is not None]
            Document.objects.filter(pk=document.pk).update(
                status=Document.Status.READY,
                error="",
                page_count=max(pages_with_numbers) if pages_with_numbers else None,
                chunk_count=len(chunks),
                processed_at=timezone.now(),
            )

    except (UnsupportedFile, ExtractionFailed) as exc:
        # Expected failures: a scan with no text, a password, a .docx.
        # The message is written for the person who uploaded the file.
        _fail(document, str(exc))

    except Exception as exc:  # noqa: BLE001 - last resort, nothing may escape
        log.exception("ingestion failed for document %s", document_id)
        _fail(document, f"Processing failed: {exc.__class__.__name__}")


def _fail(document: Document, message: str) -> None:
    Document.objects.filter(pk=document.pk).update(
        status=Document.Status.FAILED,
        error=message[:2000],
        processed_at=timezone.now(),
    )


def release_stuck_documents(*, everything_in_flight: bool = False) -> int:
    """Fail documents whose ingestion job no longer exists.

    The pipeline above turns every exception into status=failed, so a row
    can only be left on "processing" when the process itself died -- a
    container restart, an OOM kill, a stop in the middle of embedding.
    Nothing then ever writes to that row again. It stays "processing"
    forever, the browser polls it forever, and a dead job is indis-
    tinguishable from a slow one.

    Two callers, because there are two different truths:

    `everything_in_flight=True` is for server start-up. The ingestion pool
    lives inside this process (copilot/tasks.py), so at the moment the
    server boots there is no running job anywhere, by construction --
    every row still marked "processing" is orphaned regardless of age.
    That is why this is called from wsgi.py and not from AppConfig.ready:
    ready() also runs for `manage.py` commands and for the test suite,
    where it would sweep the developer's real database.

    The default is the age-based pass, for a process that is still alive
    but lost a thread. It is called while listing documents, which is
    exactly when someone is waiting on one, so the state repairs itself
    without a scheduler to run and explain.

    Returns the number of rows released, so a caller can log or test it.
    """
    stuck = Document.objects.filter(status=Document.Status.PROCESSING)
    if everything_in_flight:
        reason = ("Processing was interrupted when the server restarted. "
                  "Please upload the file again.")
    else:
        cutoff = timezone.now() - timedelta(
            seconds=settings.INGEST_TIMEOUT_SECONDS)
        stuck = stuck.filter(uploaded_at__lt=cutoff)
        reason = (f"Processing did not finish within "
                  f"{settings.INGEST_TIMEOUT_SECONDS // 60} minutes and was "
                  f"abandoned. Please upload the file again.")

    released = stuck.update(
        status=Document.Status.FAILED,
        error=reason,
        processed_at=timezone.now(),
    )
    if released:
        log.warning("released %d document(s) stuck on processing", released)
    return released
