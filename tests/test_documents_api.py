"""The upload API.

The duplicate rules are the point of this file. A document belongs to one
chat, and within that chat the same file cannot be uploaded twice --
decided by the SHA-256 of the bytes, so a rename is still a duplicate and
an edit is still a new document.

Ingestion is mocked out: these tests are about what the endpoint accepts,
rejects and returns, not about what happens on the background thread.
"""

from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from copilot.models import Conversation, Document

pytestmark = pytest.mark.django_db


@pytest.fixture(autouse=True)
def no_background_jobs(settings, tmp_path):
    """Keep uploads off the thread pool and out of the real upload dir."""
    settings.UPLOAD_DIR = tmp_path
    with mock.patch("copilot.views.tasks.submit") as submit:
        yield submit


@pytest.fixture
def chat(db):
    return Conversation.objects.create(title="Chat A")


def upload(client, conversation, name="guide.md", body=b"# Brand guide\n\nBody."):
    return client.post("/api/documents", {
        "conversation_id": str(conversation.id),
        "file": SimpleUploadedFile(name, body),
    })


# --- the happy path ---------------------------------------------------

def test_upload_returns_202_without_waiting_for_processing(client, chat):
    """202 Accepted, not 201 Created: the row exists but the document is not
    usable yet. The client polls until status is ready."""
    response = upload(client, chat)
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "processing"
    assert body["filename"] == "guide.md"
    assert body["chunk_count"] is None


def test_upload_queues_the_ingestion_job(client, chat, no_background_jobs):
    response = upload(client, chat)
    no_background_jobs.assert_called_once()
    assert response.json()["id"] in no_background_jobs.call_args.args


def test_upload_writes_the_bytes_to_disk(client, chat):
    upload(client, chat, body=b"exact bytes")
    document = Document.objects.get()
    assert document.file_path().read_bytes() == b"exact bytes"


# --- the duplicate rules ----------------------------------------------

def test_same_file_twice_in_one_chat_is_rejected(client, chat):
    assert upload(client, chat).status_code == 202
    second = upload(client, chat)
    assert second.status_code == 409
    assert Document.objects.count() == 1


def test_a_rename_is_still_a_duplicate(client, chat):
    """The hash is of the bytes, so the filename is only a label."""
    upload(client, chat, name="guide.md", body=b"identical content")
    second = upload(client, chat, name="totally-different.md",
                    body=b"identical content")
    assert second.status_code == 409


def test_same_name_with_edited_content_is_a_new_document(client, chat):
    """This is the case that filename-based deduplication gets wrong."""
    upload(client, chat, name="guide.md", body=b"version one")
    second = upload(client, chat, name="guide.md", body=b"version two")
    assert second.status_code == 202
    assert Document.objects.count() == 2


def test_the_same_file_is_allowed_in_another_chat(client, chat):
    other = Conversation.objects.create(title="Chat B")
    upload(client, chat, body=b"shared file")
    assert upload(client, other, body=b"shared file").status_code == 202
    assert Document.objects.count() == 2


def test_the_database_constraint_backs_up_the_check(client, chat):
    """Two simultaneous uploads would both pass a Python check. The unique
    constraint is what actually prevents the second row."""
    from django.db import IntegrityError

    upload(client, chat, body=b"content")
    existing = Document.objects.get()
    with pytest.raises(IntegrityError):
        Document.objects.create(
            conversation=chat, filename="other.md",
            content_hash=existing.content_hash,
        )


# --- rejections -------------------------------------------------------

def test_missing_file_is_rejected(client, chat):
    response = client.post("/api/documents",
                           {"conversation_id": str(chat.id)})
    assert response.status_code == 400


def test_missing_conversation_is_rejected(client, chat):
    response = client.post("/api/documents", {
        "file": SimpleUploadedFile("a.md", b"body")})
    assert response.status_code == 400
    assert "conversation_id" in response.json()["detail"]


def test_unknown_conversation_is_404(client):
    response = client.post("/api/documents", {
        "conversation_id": "11111111-1111-1111-1111-111111111111",
        "file": SimpleUploadedFile("a.md", b"body")})
    assert response.status_code == 404


def test_unsupported_file_type_is_rejected_before_anything_is_written(
        client, chat, no_background_jobs):
    response = client.post("/api/documents", {
        "conversation_id": str(chat.id),
        "file": SimpleUploadedFile("sheet.xlsx", b"binary")})
    assert response.status_code == 400
    assert Document.objects.count() == 0
    no_background_jobs.assert_not_called()


def test_oversized_file_is_rejected(client, chat, settings):
    settings.MAX_UPLOAD_BYTES = 10
    response = upload(client, chat, body=b"x" * 50)
    assert response.status_code == 413
    assert Document.objects.count() == 0


def test_a_path_in_the_filename_cannot_escape_the_upload_directory(
        client, chat, settings, tmp_path):
    """A filename arrives over HTTP, so it is untrusted input, not a path."""
    upload(client, chat, name="../../evil.md", body=b"body")
    document = Document.objects.get()
    assert document.filename == "evil.md"
    assert document.file_path().parent == tmp_path


# --- listing and polling ----------------------------------------------

def test_documents_are_listed_per_chat(client, chat):
    other = Conversation.objects.create(title="Chat B")
    upload(client, chat, body=b"a")
    upload(client, other, body=b"b")

    listed = client.get(f"/api/documents?conversation_id={chat.id}").json()
    assert len(listed) == 1
    # str(): the id comes back from JSON as text, not as a UUID object.
    assert listed[0]["conversation"] == str(chat.id)


def test_detail_endpoint_is_what_the_ui_polls(client, chat):
    document_id = upload(client, chat).json()["id"]
    response = client.get(f"/api/documents/{document_id}")
    assert response.status_code == 200
    assert response.json()["status"] == "processing"


def test_conversation_can_be_created_and_listed(client):
    created = client.post("/api/conversations",
                          {"title": "Q4 creative review"})
    assert created.status_code == 201
    assert created.json()["title"] == "Q4 creative review"

    listed = client.get("/api/conversations").json()
    assert [c["title"] for c in listed] == ["Q4 creative review"]


def test_conversation_reports_its_document_count(client, chat):
    upload(client, chat, body=b"a")
    upload(client, chat, body=b"b")
    assert client.get(f"/api/conversations/{chat.id}").json()["document_count"] == 2
