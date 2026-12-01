"""The chatbot's tool for reading uploaded documents.

Built by a factory rather than declared at module level, because the tool
must be tied to one conversation and the model must not be the thing that
decides which. `conversation_id` is not a parameter: it is captured when
the agent is constructed, from the HTTP request. The model only ever
supplies search text.

The alternative -- search_documents(query, conversation_id) -- is simpler
to write and puts a data leak between chats one hallucinated id away. The
model cannot reach another chat's documents because it has no way to name
one.
"""

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from copilot.retrieval.search import search


class SearchDocumentsInput(BaseModel):
    query: str = Field(
        description="What to look for, in natural language. Search for the "
                    "subject rather than the user's exact words: for a "
                    "question about shouting in headlines, search for "
                    "'capital letters in headlines'."
    )


def build_search_documents(conversation_id: str) -> StructuredTool:
    """Return a search_documents tool bound to one conversation."""

    def search_documents(query: str) -> list[dict]:
        passages = search(query, conversation_id=conversation_id)
        return [
            {
                "text": p.text,
                "source": p.filename,
                "page": p.page,
                "cite_as": p.cite(),
                # Distance is returned so the model can see how confident a
                # match is. Anything above the threshold was already
                # dropped, so everything here is usable.
                "distance": round(p.distance, 4),
            }
            for p in passages
        ]

    return StructuredTool.from_function(
        func=search_documents,
        name="search_documents",
        args_schema=SearchDocumentsInput,
        description=(
            "Search the documents uploaded to this chat -- brand guides, "
            "creative briefs, strategy notes.\n\n"
            "Use this for any question about rules, guidelines, policy or "
            "anything written down, and for questions that need both the "
            "documents and the ad data, such as whether the best-performing "
            "hooks follow the brand guide.\n\n"
            "Each result carries a 'cite_as' string. Put it in your answer "
            "immediately after the claim it supports.\n\n"
            "AN EMPTY RESULT IS A REAL ANSWER. It means the documents do "
            "not cover this. Say so plainly -- do not fall back on general "
            "knowledge, and do not guess what a document probably says. "
            "You may try one differently worded search first."
        ),
    )
