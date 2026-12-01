"""The ingestion job: file on disk -> searchable chunks in the database.

This runs on a background thread (see copilot/tasks.py), so nothing here
may raise into a request. Every failure path ends with the Document row
carrying status=failed and a message a person can act on, because a job
that dies quietly leaves a document stuck on "processing" forever and the
user never learns why.
"""

import hashlib
import logging
from pathlib import Path

from django.db import transaction
from django.utils import timezone

from copilot.ingest.chunk import chunk_pages
from copilot.ingest.embeddings import embed_texts
from copilot.ingest.extract import ExtractionFailed, UnsupportedFile, extract
from copilot.models import Document, DocumentChunk

log = logging.getLogger(__name__)


def hash_bytes(data: bytes) -> str:
    """SHA-256 of a file's contents, used to spot a re-upload."""
    return hashlib.sha256(data).hexdigest()


def ingest_document(document_id: str) -> None:
    """Extract, chunk, embed and store one document.

    Takes an id rather than a Document instance: the job runs on another
    thread, and passing the object would carry a row read before the thread
    started. Re-reading it here means the job always acts on current state.
    """
    document = Document.objects.get(pk=document_id)
    path = Path(document.file_path())

    try:
        pages = extract(path)
        chunks = chunk_pages(pages)
        if not chunks:
            raise ExtractionFailed("The file produced no text to index.")

        vectors = embed_texts([c.text for c in chunks])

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
