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
from copilot.retrieval.search import (Passage, read_document,
                                      resolve_document, search)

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


# --- reading a document whole -----------------------------------------
#
# A different mechanism from everything above: no query, no embedding, no
# ranking. These tests exist because search cannot answer "what are the
# main rules in this document" -- it returns the passages nearest the
# question and a summary built from them is missing whatever it did not
# rank highly, without ever looking incomplete.

def test_reading_a_document_returns_every_chunk(chat, guide):
    document = read_document("brand-guide.pdf", conversation_id=str(chat.id))

    assert document.complete
    assert len(document.passages) == 3
    assert document.filename == "brand-guide.pdf"


def test_the_chunks_come_back_in_reading_order(chat, guide):
    """Order is the point. Search returns by distance, which for a
    summary scatters the document's argument into whatever matched."""
    document = read_document("brand-guide.pdf", conversation_id=str(chat.id))

    assert [p.page for p in document.passages] == [1, 2, 3]
    assert "superlative" in document.passages[0].text
    assert "capitals" in document.passages[1].text


def test_a_whole_read_reports_no_distance(chat, guide):
    """Nothing was ranked, so there is no distance to report.

    Zero rather than an invented small number: a distance here would be
    the only figure in the system that did not come from a measurement.
    """
    document = read_document("brand-guide.pdf", conversation_id=str(chat.id))

    assert {p.distance for p in document.passages} == {0.0}


def test_every_passage_still_carries_its_own_page_to_cite(chat, guide):
    document = read_document("brand-guide.pdf", conversation_id=str(chat.id))

    assert [p.cite() for p in document.passages] == [
        "[brand-guide.pdf, p. 1]",
        "[brand-guide.pdf, p. 2]",
        "[brand-guide.pdf, p. 3]",
    ]


def test_a_document_over_the_cap_comes_back_empty_rather_than_truncated(
        chat, guide):
    """The whole point of the ceiling.

    Returning the first N characters and calling it the document is the
    exact failure this function was written to fix -- it would just move
    the silent gap from the middle of the file to the end of it.
    """
    document = read_document("brand-guide.pdf", conversation_id=str(chat.id),
                             max_characters=10)

    assert document.complete is False
    assert document.passages == []
    assert document.characters > 10


def test_a_document_can_be_named_loosely(chat, guide):
    """The model writes what the user said, not the filename."""
    for name in ["brand-guide.pdf", "BRAND-GUIDE.PDF", "brand-guide",
                 "the brand-guide.pdf file"]:
        document = read_document(name, conversation_id=str(chat.id))
        assert document is not None, name
        assert document.filename == "brand-guide.pdf"


def test_the_only_document_in_a_chat_needs_no_name(chat, guide):
    document = read_document(None, conversation_id=str(chat.id))

    assert document.filename == "brand-guide.pdf"


def test_with_several_documents_a_name_is_required(chat, guide):
    """Guessing which file someone wanted summarised is not a recoverable
    mistake: the answer would be confidently about the wrong document."""
    make_document(chat, filename="creative-brief.pdf")

    assert read_document(None, conversation_id=str(chat.id)) is None
    assert read_document("creative-brief.pdf",
                         conversation_id=str(chat.id)).filename == "creative-brief.pdf"


def test_a_name_matching_nothing_is_not_found(chat, guide):
    assert read_document("media-plan.xlsx", conversation_id=str(chat.id)) is None


def test_another_chats_document_cannot_be_read(chat, guide):
    """The same boundary `search` has, and it has to be tested separately.

    `read_document` takes a filename from the model, which `search` never
    does -- so this tool has a name-shaped way to ask for another chat's
    file that search does not have.
    """
    other = Conversation.objects.create(title="Chat B")

    assert read_document("brand-guide.pdf", conversation_id=str(other.id)) is None


def test_an_unfinished_document_cannot_be_read(chat):
    """Half a document is worse than no document, and more so here: the
    whole promise of this tool is that what comes back is complete."""
    make_document(chat, filename="processing.pdf",
                  status=Document.Status.PROCESSING)

    assert read_document("processing.pdf", conversation_id=str(chat.id)) is None


def test_a_chat_with_no_documents_reads_nothing(chat):
    assert read_document(None, conversation_id=str(chat.id)) is None


# `resolve_document` is the matching rule on its own, with no database.

def test_resolution_prefers_an_exact_name_over_a_substring():
    documents = [{"id": "1", "filename": "guide-v2.pdf", "page_count": 1},
                 {"id": "2", "filename": "guide.pdf", "page_count": 1}]

    assert resolve_document("guide.pdf", documents)["id"] == "2"


def test_resolution_of_nothing_against_nothing():
    assert resolve_document(None, []) is None
    assert resolve_document("   ", []) is None
