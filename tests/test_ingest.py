"""Extraction, chunking and the ingestion job.

Embedding is mocked everywhere except one test. Loading MiniLM takes about
two seconds and embedding is not what these tests are checking -- they are
checking that page numbers survive, that failures land on the Document row
instead of vanishing, and that re-running a job does not duplicate rows.
One test does run the real model, to prove the vector width matches the
column.
"""

from pathlib import Path
from unittest import mock

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from copilot.ingest.chunk import chunk_pages
from copilot.ingest.extract import (ExtractionFailed, Page, UnsupportedFile,
                                    extract)
from copilot.ingest.pipeline import hash_bytes, ingest_document
from copilot.models import Conversation, Document, DocumentChunk


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Build a real PDF with known text on each page."""
    pdf = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        if text:
            pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return path


# --- extraction -------------------------------------------------------

def test_extracts_pdf_pages_with_numbers(tmp_path):
    path = write_pdf(tmp_path / "doc.pdf", ["First page text", "Second page text"])
    pages = extract(path)
    assert [p.number for p in pages] == [1, 2]
    assert "First page" in pages[0].text


def test_skips_pages_with_no_text(tmp_path):
    """A blank page should not become an empty chunk, but it must not shift
    the numbering of the pages after it either."""
    path = write_pdf(tmp_path / "doc.pdf", ["Page one", "", "Page three"])
    pages = extract(path)
    assert [p.number for p in pages] == [1, 3]


def test_pdf_with_no_text_at_all_is_a_clear_failure(tmp_path):
    """A scanned document. We do not OCR, and saying so beats storing an
    empty document that silently matches nothing."""
    path = write_pdf(tmp_path / "scan.pdf", ["", ""])
    with pytest.raises(ExtractionFailed, match="OCR"):
        extract(path)


def test_extracts_markdown_without_inventing_a_page_number(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Title\n\nSome body text.", encoding="utf-8")
    pages = extract(path)
    assert len(pages) == 1
    assert pages[0].number is None


def test_extracts_plain_text(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("plain body", encoding="utf-8")
    assert extract(path)[0].text == "plain body"


def test_rejects_unsupported_type(tmp_path):
    path = tmp_path / "sheet.xlsx"
    path.write_bytes(b"not really a spreadsheet")
    with pytest.raises(UnsupportedFile):
        extract(path)


def test_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")
    with pytest.raises(ExtractionFailed, match="empty"):
        extract(path)


def test_corrupt_pdf_fails_with_a_message(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4 this is not a pdf")
    with pytest.raises(ExtractionFailed):
        extract(path)


# --- chunking ---------------------------------------------------------

def test_chunking_keeps_the_page_number(settings):
    settings.CHUNK_SIZE = 50
    settings.CHUNK_OVERLAP = 10
    pages = [Page(number=4, text="word " * 60), Page(number=5, text="other " * 60)]
    chunks = chunk_pages(pages)
    assert {c.page for c in chunks} == {4, 5}


def test_chunks_never_span_two_pages(settings):
    """The reason chunking runs per page: a chunk covering the end of page
    4 and the start of page 5 could not be cited honestly."""
    settings.CHUNK_SIZE = 10_000
    settings.CHUNK_OVERLAP = 0
    pages = [Page(number=1, text="alpha"), Page(number=2, text="beta")]
    chunks = chunk_pages(pages)
    assert len(chunks) == 2
    assert chunks[0].text == "alpha"
    assert chunks[1].text == "beta"


def test_chunk_index_runs_across_the_document(settings):
    settings.CHUNK_SIZE = 40
    settings.CHUNK_OVERLAP = 0
    pages = [Page(number=1, text="a " * 80), Page(number=2, text="b " * 80)]
    chunks = chunk_pages(pages)
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_chunking_respects_the_size_setting(settings):
    settings.CHUNK_SIZE = 100
    settings.CHUNK_OVERLAP = 0
    chunks = chunk_pages([Page(number=1, text="sentence. " * 200)])
    assert all(len(c.text) <= 120 for c in chunks)  # splitter may keep a separator
    assert len(chunks) > 1


def test_markdown_chunks_carry_no_page(settings):
    settings.CHUNK_SIZE = 50
    settings.CHUNK_OVERLAP = 0
    chunks = chunk_pages([Page(number=None, text="word " * 40)])
    assert all(c.page is None for c in chunks)


# --- hashing ----------------------------------------------------------

def test_hash_changes_with_content():
    assert hash_bytes(b"same") == hash_bytes(b"same")
    assert hash_bytes(b"same") != hash_bytes(b"different")


# --- the ingestion job ------------------------------------------------

@pytest.fixture
def conversation(db):
    return Conversation.objects.create(title="Test chat")


def make_document(conversation, tmp_path, settings, filename, body) -> Document:
    """Create a Document row with its bytes already on disk."""
    settings.UPLOAD_DIR = tmp_path
    data = body if isinstance(body, bytes) else body.encode("utf-8")
    document = Document.objects.create(
        conversation=conversation, filename=filename,
        content_hash=hash_bytes(data),
    )
    document.file_path().write_bytes(data)
    return document


@pytest.fixture
def fake_embeddings():
    """384 zeros per chunk -- the right shape, none of the cost."""
    with mock.patch("copilot.ingest.pipeline.embed_texts",
                    side_effect=lambda texts: [[0.0] * 384 for _ in texts]) as m:
        yield m


def test_ingest_stores_chunks_and_marks_ready(
        conversation, tmp_path, settings, fake_embeddings):
    document = make_document(conversation, tmp_path, settings, "notes.md",
                             "# Title\n\n" + "body text. " * 500)
    ingest_document(str(document.id))

    document.refresh_from_db()
    assert document.status == Document.Status.READY
    assert document.error == ""
    assert document.chunk_count == DocumentChunk.objects.filter(
        document=document).count()
    assert document.chunk_count > 1
    assert document.processed_at is not None


def test_ingest_records_the_page_count_for_a_pdf(
        conversation, tmp_path, settings, fake_embeddings):
    settings.UPLOAD_DIR = tmp_path
    pdf = write_pdf(tmp_path / "src.pdf", ["Page one text", "Page two text",
                                           "Page three text"])
    document = make_document(conversation, tmp_path, settings, "guide.pdf",
                             pdf.read_bytes())
    ingest_document(str(document.id))

    document.refresh_from_db()
    assert document.status == Document.Status.READY
    assert document.page_count == 3
    assert set(DocumentChunk.objects.filter(document=document)
               .values_list("page", flat=True)) == {1, 2, 3}


def test_ingest_leaves_page_null_for_markdown(
        conversation, tmp_path, settings, fake_embeddings):
    document = make_document(conversation, tmp_path, settings, "guide.md",
                             "some markdown body")
    ingest_document(str(document.id))

    document.refresh_from_db()
    assert document.page_count is None
    assert DocumentChunk.objects.filter(document=document).first().page is None


def test_a_failure_lands_on_the_row_and_does_not_raise(
        conversation, tmp_path, settings, fake_embeddings):
    """The job runs on a background thread. If it raised, nobody would see
    it and the document would sit on 'processing' forever."""
    document = make_document(conversation, tmp_path, settings, "empty.txt", "")
    ingest_document(str(document.id))   # must not raise

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert "empty" in document.error.lower()
    assert document.processed_at is not None


def test_a_missing_file_fails_cleanly(
        conversation, tmp_path, settings, fake_embeddings):
    settings.UPLOAD_DIR = tmp_path
    document = Document.objects.create(
        conversation=conversation, filename="gone.md", content_hash="deadbeef")
    ingest_document(str(document.id))

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert document.error


def test_rerunning_the_job_does_not_duplicate_chunks(
        conversation, tmp_path, settings, fake_embeddings):
    """Chunk index is unique per document, so a retry that did not clear the
    old rows would hit the constraint instead of reprocessing."""
    document = make_document(conversation, tmp_path, settings, "notes.md",
                             "body text. " * 200)
    ingest_document(str(document.id))
    first = DocumentChunk.objects.filter(document=document).count()

    ingest_document(str(document.id))
    document.refresh_from_db()
    assert DocumentChunk.objects.filter(document=document).count() == first
    assert document.status == Document.Status.READY


@pytest.mark.slow
def test_real_embeddings_match_the_column_width(
        conversation, tmp_path, settings):
    """The one test that loads MiniLM. If the model ever changed to one with
    a different output size, every other test would still pass while every
    insert failed in production."""
    document = make_document(conversation, tmp_path, settings, "short.md",
                             "The brand guide forbids absolute claims.")
    ingest_document(str(document.id))

    document.refresh_from_db()
    assert document.status == Document.Status.READY, document.error
    chunk = DocumentChunk.objects.get(document=document)
    assert len(chunk.embedding) == settings.EMBEDDING_DIM
