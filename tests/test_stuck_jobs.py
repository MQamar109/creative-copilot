"""Releasing documents whose ingestion job no longer exists.

The pipeline turns every exception it can catch into status=failed, so a
row only sticks on "processing" when the process itself dies. Nothing then
writes to that row again: the browser polls it forever and a dead job looks
exactly like a slow one. These tests cover the two ways out.
"""

from datetime import timedelta

import pytest
from django.test import override_settings
from django.urls import reverse
from django.utils import timezone

from copilot.ingest.pipeline import release_stuck_documents
from copilot.models import Conversation, Document

pytestmark = pytest.mark.django_db


def make(status=Document.Status.PROCESSING, age_seconds=0, **kwargs):
    conversation = kwargs.pop("conversation", None) or Conversation.objects.create(
        title="chat")
    document = Document.objects.create(
        conversation=conversation,
        filename=kwargs.pop("filename", "guide.pdf"),
        content_hash=kwargs.pop("content_hash", "h" * 64),
        status=status,
    )
    if age_seconds:
        # auto_now_add means uploaded_at cannot be set on create.
        Document.objects.filter(pk=document.pk).update(
            uploaded_at=timezone.now() - timedelta(seconds=age_seconds))
    document.refresh_from_db()
    return document


# --- the age-based pass -----------------------------------------------

@override_settings(INGEST_TIMEOUT_SECONDS=600)
def test_an_old_processing_document_is_released():
    document = make(age_seconds=1200)

    assert release_stuck_documents() == 1

    document.refresh_from_db()
    assert document.status == Document.Status.FAILED
    assert "upload the file again" in document.error
    assert document.processed_at is not None


@override_settings(INGEST_TIMEOUT_SECONDS=600)
def test_a_document_still_inside_the_window_is_left_alone():
    """The important half. Calling a live job dead is the worse failure.

    Embedding a long PDF on a CPU is minutes of work, and a sweep that
    cannot tell slow from dead would fail exactly the uploads that most
    need to succeed.
    """
    document = make(age_seconds=60)

    assert release_stuck_documents() == 0

    document.refresh_from_db()
    assert document.status == Document.Status.PROCESSING


@override_settings(INGEST_TIMEOUT_SECONDS=600)
@pytest.mark.parametrize("status", [Document.Status.READY, Document.Status.FAILED])
def test_finished_documents_are_never_touched(status):
    document = make(status=status, age_seconds=99_999)

    assert release_stuck_documents() == 0

    document.refresh_from_db()
    assert document.status == status


@override_settings(INGEST_TIMEOUT_SECONDS=600)
def test_the_error_names_the_window_so_it_is_actionable():
    make(age_seconds=1200)
    release_stuck_documents()

    assert "10 minutes" in Document.objects.get().error


# --- the start-up pass ------------------------------------------------

def test_start_up_releases_everything_in_flight_regardless_of_age():
    """At boot there is no running job, so age is irrelevant.

    The pool lives in the process. A row uploaded one second before the
    previous process died is just as orphaned as an hour-old one, and
    making the user wait out the timeout for it would be pointless.
    """
    fresh = make(age_seconds=0)
    old = make(age_seconds=99_999, content_hash="x" * 64)

    assert release_stuck_documents(everything_in_flight=True) == 2

    for document in (fresh, old):
        document.refresh_from_db()
        assert document.status == Document.Status.FAILED
        assert "restarted" in document.error


def test_start_up_still_leaves_finished_documents_alone():
    ready = make(status=Document.Status.READY)

    assert release_stuck_documents(everything_in_flight=True) == 0

    ready.refresh_from_db()
    assert ready.status == Document.Status.READY


# --- wired into the endpoint the browser polls ------------------------

@override_settings(INGEST_TIMEOUT_SECONDS=600)
def test_listing_documents_releases_a_stuck_one(client):
    """Self-healing without a scheduler.

    The browser already polls this endpoint while anything is processing,
    so the repair happens exactly when somebody is waiting on it -- and
    the poll that notices is the same poll that stops, because the status
    is no longer "processing".
    """
    document = make(age_seconds=1200)

    response = client.get(reverse("documents"),
                          {"conversation_id": str(document.conversation_id)})

    assert response.status_code == 200
    assert [row["status"] for row in response.json()] == ["failed"]


@override_settings(INGEST_TIMEOUT_SECONDS=600)
def test_listing_does_not_disturb_a_live_ingest(client):
    document = make(age_seconds=5)

    response = client.get(reverse("documents"),
                          {"conversation_id": str(document.conversation_id)})

    assert [row["status"] for row in response.json()] == ["processing"]
