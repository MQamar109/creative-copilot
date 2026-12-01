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
    distance: float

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
