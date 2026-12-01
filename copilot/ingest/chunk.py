"""Split extracted pages into chunks small enough to embed.

Two decisions:

1. LangChain's RecursiveCharacterTextSplitter does the splitting. An
   earlier draft of this project had a hand-written splitter; there is no
   reason for one. The library version already tries paragraph breaks
   first, then sentences, then words, then characters, which is exactly the
   behaviour you would end up writing badly.

2. Splitting happens WITHIN a page, never across pages. Concatenating the
   document and splitting the whole thing would be marginally better for
   passages that straddle a page break, and would destroy the page number
   on every chunk. Citations are a requirement; a slightly better boundary
   is not.
"""

from dataclasses import dataclass

from django.conf import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from copilot.ingest.extract import Page


@dataclass(frozen=True)
class Chunk:
    """A slice of a document, still carrying the page it came from."""

    index: int
    page: int | None
    text: str


def chunk_pages(pages: list[Page]) -> list[Chunk]:
    """Split pages into overlapping chunks, numbered across the document.

    `index` runs 0..n-1 over the whole document, not per page, so it is a
    stable identifier for a chunk and satisfies the unique constraint on
    (document, chunk_index).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        # Longest separator first: break at a blank line if there is one,
        # and only fall back to mid-word if there is nothing better.
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[Chunk] = []
    for page in pages:
        for piece in splitter.split_text(page.text):
            piece = piece.strip()
            if piece:
                chunks.append(Chunk(index=len(chunks), page=page.number, text=piece))
    return chunks
