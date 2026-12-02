"""Find the passages in a chat's documents that answer a question.

Two things make this more than a nearest-neighbour query:

1. It is scoped to one conversation. A chat can only ever see the
   documents uploaded to it. The conversation id comes from the HTTP
   request and is bound into the tool when the agent is built, so the
   model never supplies it and cannot name another chat.

2. There is a distance ceiling, and it matters more than the value of k.
   A vector search always returns the NEAREST chunks, even when the
   nearest are still unrelated -- ask about something the documents never
   mention and you still get k paragraphs back. Hand those to a model with
   a question and it will write a confident answer out of them. The
   ceiling is what makes "we don't cover that" a possible outcome.

Only chunks from documents with status=ready are searched. A document that
is still processing has some of its chunks written and not others, and
half a document is a worse answer than no document.

There are two ways into a document here, and the second half of this file
exists because the first one cannot answer every question. `search` finds
the passages nearest a query; `read_document` returns a short document
whole. "What are the main rules in the brand guide" needs the second, and
the comment above it has the measurement that shows why.
"""

from dataclasses import dataclass

from django.conf import settings
from django.db import connection

from copilot.ingest.embeddings import embed_query


@dataclass(frozen=True)
class Passage:
    """One retrieved chunk, with everything a citation needs."""

    document_id: str
    filename: str
    page: int | None
    text: str
    # Defaulted because a whole-document read (below) produces passages
    # that were never ranked against a query -- there is no distance to
    # report, and inventing one would be the only dishonest number in the
    # system.
    distance: float = 0.0

    def cite(self) -> str:
        """How this passage is referred to in an answer."""
        return f"[{self.filename}, p. {self.page}]" if self.page else f"[{self.filename}]"


# `<=>` is pgvector's cosine distance. Embeddings are normalised at write
# time (see ingest/embeddings.py), so this is 1 - cosine similarity: 0 is
# the same direction, 1 is unrelated.
#
# The inner query takes the k nearest, the outer drops any that are not
# close enough. Done in that order because "the 8 best, if any are good
# enough" is the question being asked -- not "everything closer than x".
SEARCH_SQL = """
SELECT * FROM (
    SELECT d.id::text          AS document_id,
           d.filename          AS filename,
           c.page              AS page,
           c.text              AS text,
           c.embedding <=> %(query_vector)s::vector AS distance
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.conversation_id = %(conversation_id)s
      AND d.status = 'ready'
    ORDER BY c.embedding <=> %(query_vector)s::vector
    LIMIT %(top_k)s
) nearest
WHERE distance <= %(max_distance)s
ORDER BY distance
"""


def search(
    query: str,
    conversation_id: str,
    top_k: int | None = None,
    max_distance: float | None = None,
) -> list[Passage]:
    """Return the passages in this chat's documents closest to `query`.

    An empty list means the documents do not cover the question. That is a
    real answer, not a failure.
    """
    query = (query or "").strip()
    if not query:
        return []

    params = {
        # pgvector reads a vector from its text form, so no psycopg type
        # adapter has to be registered on Django's connection.
        "query_vector": "[" + ",".join(f"{v:.8f}" for v in embed_query(query)) + "]",
        "conversation_id": str(conversation_id),
        "top_k": top_k or settings.RETRIEVAL_TOP_K,
        "max_distance": (settings.RETRIEVAL_MAX_DISTANCE
                         if max_distance is None else max_distance),
    }

    with connection.cursor() as cur:
        cur.execute(SEARCH_SQL, params)
        return [
            Passage(document_id=row[0], filename=row[1], page=row[2],
                    text=row[3], distance=float(row[4]))
            for row in cur.fetchall()
        ]


# --- reading a document whole -----------------------------------------
#
# Vector search answers "which passages are nearest this question". That
# is the wrong question for "what are the main rules in the brand guide",
# and measurably so: on the sample guide that query clears the distance
# ceiling with 3 of 19 chunks, and the nearest match is the paragraph that
# *talks about* the guide rather than any rule in it. Raising top_k does
# nothing, because the ceiling is what binds, and lowering the ceiling
# admits the loosely-related text it exists to keep out.
#
# A broad question about a document is not a retrieval problem. The fix is
# to stop retrieving: hand over the whole file, in order, and let the model
# summarise what it can see. The sample guide is 6,171 characters -- about
# 1,500 tokens, where the 8-chunk cap returns roughly 650.
#
# The size ceiling is the honest part. This cannot scale to a 200-page
# contract, so above the cap the tool returns nothing at all and says to
# search instead. Returning the first N characters of a long document and
# calling it the document is how a summary comes back quietly missing its
# second half, which is the exact failure this function was written to fix.

READY_DOCUMENTS_SQL = """
SELECT id::text, filename, page_count
FROM documents
WHERE conversation_id = %(conversation_id)s AND status = 'ready'
ORDER BY uploaded_at
"""

DOCUMENT_CHUNKS_SQL = """
SELECT d.id::text, d.filename, c.page, c.text
FROM document_chunks c
JOIN documents d ON d.id = c.document_id
WHERE c.document_id = %(document_id)s
ORDER BY c.chunk_index
"""


@dataclass(frozen=True)
class WholeDocument:
    """One document returned in full, or declined for being too long."""

    filename: str
    page_count: int | None
    characters: int
    passages: list[Passage]
    # False means the file is over the cap and `passages` is empty. It is
    # never "the first part of the document".
    complete: bool


def ready_documents(conversation_id: str) -> list[dict]:
    """The documents this chat can see, oldest first.

    Scoped to the conversation for the same reason `search` is: the id
    comes from the request, never from the model.
    """
    with connection.cursor() as cur:
        cur.execute(READY_DOCUMENTS_SQL,
                    {"conversation_id": str(conversation_id)})
        return [{"id": r[0], "filename": r[1], "page_count": r[2]}
                for r in cur.fetchall()]


def resolve_document(filename: str | None, documents: list[dict]) -> dict | None:
    """Pick the document the model meant.

    Exact match first, then a substring in either direction, so "brand
    guide" finds "brand-guide.pdf" and so does the full filename. With no
    name given and exactly one document in the chat, that one is meant;
    with several, the caller has to ask, because guessing which file
    someone wanted summarised is not a recoverable mistake.
    """
    if not documents:
        return None

    wanted = (filename or "").strip().lower()
    if not wanted:
        return documents[0] if len(documents) == 1 else None

    for document in documents:
        if document["filename"].lower() == wanted:
            return document
    for document in documents:
        name = document["filename"].lower()
        if wanted in name or name in wanted:
            return document
    return None


def read_document(
    filename: str | None,
    conversation_id: str,
    max_characters: int | None = None,
) -> WholeDocument | None:
    """Return one of this chat's documents in full, in reading order.

    None means no document in this conversation matches `filename` -- a
    different outcome from a document that exists and is too long, which
    comes back as `complete=False`, and the caller must tell them apart.
    """
    cap = (settings.DOCUMENT_READ_MAX_CHARACTERS
           if max_characters is None else max_characters)

    document = resolve_document(filename, ready_documents(conversation_id))
    if document is None:
        return None

    with connection.cursor() as cur:
        cur.execute(DOCUMENT_CHUNKS_SQL, {"document_id": document["id"]})
        rows = cur.fetchall()

    characters = sum(len(row[3]) for row in rows)
    if characters > cap:
        return WholeDocument(filename=document["filename"],
                             page_count=document["page_count"],
                             characters=characters, passages=[],
                             complete=False)

    return WholeDocument(
        filename=document["filename"],
        page_count=document["page_count"],
        characters=characters,
        passages=[Passage(document_id=row[0], filename=row[1],
                          page=row[2], text=row[3]) for row in rows],
        complete=True,
    )
