"""The /api/search endpoint and the two document tools.

Retrieval itself is covered in test_retrieval.py; these check the two
things wrapped around it -- the HTTP contract, and that the tool cannot be
pointed at another chat.
"""

from unittest import mock

import pytest

from copilot.agent.tools.documents import (build_read_document,
                                           build_search_documents)
from copilot.models import Conversation, Document, DocumentChunk
from copilot.retrieval.search import Passage

pytestmark = pytest.mark.django_db


@pytest.fixture
def chat(db):
    return Conversation.objects.create(title="Chat A")


PASSAGE = Passage(document_id="d1", filename="brand-guide.pdf", page=2,
                  text="Do not set words in all capitals.", distance=0.31)


@pytest.fixture
def fake_hits():
    """Patch retrieval at both call sites so these tests never load the
    embedding model. Yields the tool's copy, which is the one whose
    arguments the scoping test inspects."""
    with mock.patch("copilot.views.retrieval_search", return_value=[PASSAGE]), \
         mock.patch("copilot.agent.tools.documents.search",
                    return_value=[PASSAGE]) as tool_search:
        yield tool_search


# --- the endpoint -----------------------------------------------------

def test_search_returns_passages_with_citations(client, chat, fake_hits):
    response = client.post("/api/search", {
        "query": "are capitals allowed?", "conversation_id": str(chat.id),
    }, content_type="application/json")

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 1
    assert body["results"][0]["cite_as"] == "[brand-guide.pdf, p. 2]"
    assert body["results"][0]["page"] == 2


def test_search_reports_the_threshold_it_used(client, chat, fake_hits, settings):
    settings.RETRIEVAL_MAX_DISTANCE = 0.6
    body = client.post("/api/search", {
        "query": "anything", "conversation_id": str(chat.id),
    }, content_type="application/json").json()
    assert body["threshold"] == 0.6


def test_search_requires_a_query(client, chat):
    response = client.post("/api/search", {"conversation_id": str(chat.id)},
                           content_type="application/json")
    assert response.status_code == 400


def test_search_requires_a_conversation(client):
    response = client.post("/api/search", {"query": "anything"},
                           content_type="application/json")
    assert response.status_code == 400


def test_search_404s_on_an_unknown_conversation(client):
    response = client.post("/api/search", {
        "query": "anything",
        "conversation_id": "11111111-1111-1111-1111-111111111111",
    }, content_type="application/json")
    assert response.status_code == 404


# --- the tool ---------------------------------------------------------

def test_the_tool_takes_only_a_query(chat):
    """conversation_id must not be in the schema the model sees. If it
    were, one hallucinated id would read another chat's documents."""
    tool = build_search_documents(str(chat.id))
    assert set(tool.args_schema.model_fields) == {"query"}


def test_the_tool_is_bound_to_the_conversation_it_was_built_with(chat, fake_hits):
    """Whatever the model passes, the search runs against the conversation
    the tool was built for."""
    other = Conversation.objects.create(title="Chat B")
    build_search_documents(str(other.id)).invoke({"query": "capitals"})

    assert fake_hits.call_args.kwargs["conversation_id"] == str(other.id)


def test_the_tool_returns_a_ready_made_citation(chat, fake_hits):
    results = build_search_documents(str(chat.id)).invoke({"query": "capitals"})
    assert results[0]["cite_as"] == "[brand-guide.pdf, p. 2]"
    assert results[0]["source"] == "brand-guide.pdf"


def test_the_tool_description_tells_the_model_what_empty_means(chat):
    """An empty result is the answer to 'the documents do not cover this'.
    If the description does not say so, the model fills the silence with
    general knowledge."""
    description = build_search_documents(str(chat.id)).description
    assert "EMPTY RESULT IS A REAL ANSWER" in description


# --- the read_document tool -------------------------------------------
#
# What the model is handed back matters as much as what came out of the
# database, because every branch here is a sentence the model has to turn
# into an honest answer: a complete file, a file too long to return, and
# a name that matches nothing.

def a_document_in(chat, filename="brand-guide.pdf", pages=2):
    document = Document.objects.create(
        conversation=chat, filename=filename, content_hash=filename,
        status=Document.Status.READY, page_count=pages, chunk_count=pages)
    DocumentChunk.objects.bulk_create([
        DocumentChunk(document=document, chunk_index=i, page=i + 1,
                      text=f"Rule {i + 1}. Do not claim a product is the best.",
                      embedding=[0.0] * 384)
        for i in range(pages)
    ])
    return document


def test_read_document_takes_only_a_filename(chat):
    """Same boundary as the search tool: no conversation_id in the schema
    the model sees. This tool is the one that takes a name, so it is the
    one where a leak would look like an ordinary argument."""
    tool = build_read_document(str(chat.id))
    assert set(tool.args_schema.model_fields) == {"filename"}


def test_read_document_is_bound_to_its_own_conversation(chat):
    a_document_in(chat)
    other = Conversation.objects.create(title="Chat B")

    result = build_read_document(str(other.id)).invoke({"filename": "brand-guide.pdf"})

    assert "error" in result
    assert result["available"] == []


def test_read_document_returns_the_file_with_citations(chat):
    a_document_in(chat, pages=2)

    result = build_read_document(str(chat.id)).invoke({"filename": "brand-guide.pdf"})

    assert result["complete"] is True
    assert result["source"] == "brand-guide.pdf"
    assert [p["cite_as"] for p in result["passages"]] == [
        "[brand-guide.pdf, p. 1]", "[brand-guide.pdf, p. 2]"]


def test_read_document_needs_no_filename_when_there_is_one_file(chat):
    a_document_in(chat)

    result = build_read_document(str(chat.id)).invoke({})

    assert result["complete"] is True


def test_read_document_names_the_files_it_does_have(chat):
    """A dead end the model can recover from in one more call, instead of
    guessing at a filename or telling the user the file is missing."""
    a_document_in(chat, filename="creative-brief.pdf")

    result = build_read_document(str(chat.id)).invoke({"filename": "media-plan.xlsx"})

    assert result["available"] == ["creative-brief.pdf"]
    assert "media-plan.xlsx" in result["error"]


def test_read_document_says_when_nothing_is_uploaded(chat):
    result = build_read_document(str(chat.id)).invoke({"filename": "anything.pdf"})

    assert result["available"] == []
    assert "No documents" in result["error"]


def test_a_file_too_long_to_read_returns_no_passages(chat, settings):
    """`complete: False` with an empty list, never a truncated file. The
    note is what stops the model summarising half a document."""
    settings.DOCUMENT_READ_MAX_CHARACTERS = 5
    a_document_in(chat, pages=2)

    result = build_read_document(str(chat.id)).invoke({"filename": "brand-guide.pdf"})

    assert result["complete"] is False
    assert result["passages"] == []
    assert "search_documents" in result["note"]


def test_read_document_description_separates_it_from_search(chat):
    """The two tools overlap, and the description is the only thing that
    tells the model which question each one is for. Without it the model
    reads whole files for specific questions and pays for the lot."""
    description = build_read_document(str(chat.id)).description
    assert "contains overall" in description
    assert "use search_documents" in description
    # The tie-breaker. Without it the model reads whole files for
    # specific questions, which answers them correctly and quietly stops
    # exercising retrieval at all.
    assert "If either tool would do, search." in description
