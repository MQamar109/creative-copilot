"""Vector search over a chat's documents.

These use the real embedding model. Mocking it would leave the tests
asserting that a fake number is less than another fake number, which
proves nothing about retrieval -- the behaviour under test IS what the
model considers close.

Chunks are written directly rather than going through the upload endpoint,
so each test controls exactly what is in the index.
"""

import pytest

from copilot.ingest.embeddings import embed_texts
from copilot.models import Conversation, Document, DocumentChunk
from copilot.retrieval.search import Passage, search

pytestmark = [pytest.mark.django_db, pytest.mark.slow]


BRAND_RULES = [
    (1, "Do not write that a product is the best, the finest or the "
        "cheapest. We cannot prove a superlative, and a claim we cannot "
        "prove is one we must not make."),
    (2, "Do not set words in all capitals for emphasis in any headline or "
        "caption. Capitals read as shouting and reduce legibility on small "
        "screens."),
    (3, "Keep videos between six and thirty seconds. Anything longer "
        "belongs on the website rather than in a feed."),
]


def make_document(conversation, filename="brand-guide.pdf",
                  status=Document.Status.READY, rules=BRAND_RULES):
    document = Document.objects.create(
        conversation=conversation, filename=filename,
        content_hash=filename + status, status=status,
        page_count=len(rules), chunk_count=len(rules),
    )
    vectors = embed_texts([text for _, text in rules])
    DocumentChunk.objects.bulk_create([
        DocumentChunk(document=document, chunk_index=i, page=page,
                      text=text, embedding=vector)
        for i, ((page, text), vector) in enumerate(zip(rules, vectors))
    ])
    return document


@pytest.fixture
def chat(db):
    return Conversation.objects.create(title="Chat A")


@pytest.fixture
def guide(chat):
    return make_document(chat)


# --- finding the right passage ----------------------------------------

def test_finds_the_passage_that_answers_the_question(chat, guide):
    hits = search("can we say our product is the best?", str(chat.id))
    assert hits
    assert "superlative" in hits[0].text


def test_ranks_the_best_match_first(chat, guide):
    hits = search("are capital letters allowed?", str(chat.id))
    assert "capitals" in hits[0].text.lower()
    assert hits[0].distance <= min(h.distance for h in hits)


def test_results_are_ordered_by_distance(chat, guide):
    hits = search("video length", str(chat.id), max_distance=2.0)
    assert [h.distance for h in hits] == sorted(h.distance for h in hits)


def test_the_page_number_survives_into_the_result(chat, guide):
    hits = search("how long can a video be?", str(chat.id))
    assert hits[0].page == 3


def test_a_citation_includes_the_page(chat, guide):
    hits = search("can we say our product is the best?", str(chat.id))
    assert hits[0].cite() == "[brand-guide.pdf, p. 1]"


def test_a_citation_without_a_page_falls_back_to_the_filename():
    """Markdown and text have no pages. The citation must not invent one."""
    passage = Passage(document_id="x", filename="notes.md", page=None,
                      text="t", distance=0.1)
    assert passage.cite() == "[notes.md]"


# --- the distance ceiling ---------------------------------------------

def test_an_unrelated_question_returns_nothing(chat, guide):
    """The point of the whole threshold. Without it this returns the three
    least-irrelevant rules and the model answers from them."""
    assert search("what is the delivery time to Karachi?", str(chat.id)) == []


@pytest.mark.parametrize("question", [
    "which payment methods do we accept?",
    "how many people work at the company?",
    "what is the warranty period?",
])
def test_questions_the_document_does_not_cover_return_nothing(
        chat, guide, question):
    assert search(question, str(chat.id)) == []


def test_raising_the_ceiling_lets_the_noise_back_in(chat, guide):
    """Shows the threshold is doing the work, not luck: the same question
    that returns nothing at the configured ceiling returns chunks when the
    ceiling is removed."""
    question = "what is the delivery time to Karachi?"
    assert search(question, str(chat.id)) == []
    assert search(question, str(chat.id), max_distance=2.0)


def test_top_k_limits_the_number_of_results(chat, guide):
    assert len(search("brand rules", str(chat.id), top_k=1,
                      max_distance=2.0)) == 1


# --- scoping ----------------------------------------------------------

def test_another_chats_documents_are_invisible(chat, guide):
    """The isolation that makes binding conversation_id at build time
    worth doing. Chat B uploaded nothing, so it finds nothing."""
    other = Conversation.objects.create(title="Chat B")
    assert search("can we say our product is the best?", str(other.id)) == []


def test_each_chat_searches_only_its_own_copy(chat):
    other = Conversation.objects.create(title="Chat B")
    make_document(chat, filename="guide-a.pdf")
    make_document(other, filename="guide-b.pdf")

    hits_a = search("can we say our product is the best?", str(chat.id))
    hits_b = search("can we say our product is the best?", str(other.id))
    assert {h.filename for h in hits_a} == {"guide-a.pdf"}
    assert {h.filename for h in hits_b} == {"guide-b.pdf"}


# --- only finished documents ------------------------------------------

@pytest.mark.parametrize("state", [Document.Status.PROCESSING,
                                   Document.Status.FAILED])
def test_unfinished_documents_are_not_searched(chat, state):
    """A document still processing has some chunks written and not others.
    Half a document is a worse answer than no document."""
    make_document(chat, filename="half.pdf", status=state)
    assert search("can we say our product is the best?", str(chat.id)) == []


def test_an_empty_query_returns_nothing_without_touching_the_database(
        chat, guide):
    assert search("   ", str(chat.id)) == []
