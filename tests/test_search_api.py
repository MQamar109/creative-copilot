"""The /api/search endpoint and the search_documents tool.

Retrieval itself is covered in test_retrieval.py; these check the two
things wrapped around it -- the HTTP contract, and that the tool cannot be
pointed at another chat.
"""

from unittest import mock

import pytest

from copilot.agent.tools.documents import build_search_documents
from copilot.models import Conversation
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
