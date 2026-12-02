"""The chatbot's two tools for reading uploaded documents.

`search_documents` finds the passages nearest a question.
`read_document` returns a short file whole, for questions about a
document rather than about a fact inside it -- see the comment above
`read_document` in copilot/retrieval/search.py for the measurement that
made the second tool necessary.

Both are built by a factory rather than declared at module level, because
each must be tied to one conversation and the model must not be the thing
that decides which. `conversation_id` is not a parameter: it is captured
when the agent is constructed, from the HTTP request. The model supplies
only search text, or a filename matched against this chat's own uploads.

The alternative -- search_documents(query, conversation_id) -- is simpler
to write and puts a data leak between chats one hallucinated id away. The
model cannot reach another chat's documents because it has no way to name
one.
"""

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from copilot.retrieval.search import read_document, ready_documents, search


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


class ReadDocumentInput(BaseModel):
    filename: str | None = Field(
        default=None,
        description="Which uploaded file to read, as it is named in the "
                    "list of available files. May be left out when only "
                    "one file has been uploaded to this chat.",
    )


def build_read_document(conversation_id: str) -> StructuredTool:
    """Return a read_document tool bound to one conversation.

    Bound the same way and for the same reason as `search_documents`: the
    conversation id is captured here, not accepted from the model, so no
    hallucinated filename can reach another chat's uploads. The filename
    the model does supply is matched only against the documents already
    scoped to this conversation.
    """

    def read_document_tool(filename: str | None = None) -> dict:
        document = read_document(filename, conversation_id=conversation_id)

        if document is None:
            # Two different situations, and the model needs to tell them
            # apart: nothing uploaded at all, or a name that matched
            # nothing. Handing back the real names turns a dead end into a
            # second attempt that works.
            available = [d["filename"] for d in ready_documents(conversation_id)]
            if not available:
                return {"error": "No documents have been uploaded to this chat.",
                        "available": []}
            return {"error": f"No uploaded file matches {filename!r}.",
                    "available": available}

        if not document.complete:
            return {
                "source": document.filename,
                "complete": False,
                "characters": document.characters,
                "passages": [],
                "note": ("This file is too long to read whole. Use "
                         "search_documents instead, and say that your "
                         "answer covers only the parts you searched for."),
            }

        return {
            "source": document.filename,
            "complete": True,
            "pages": document.page_count,
            "passages": [
                {"text": p.text, "page": p.page, "cite_as": p.cite()}
                for p in document.passages
            ],
        }

    return StructuredTool.from_function(
        func=read_document_tool,
        name="read_document",
        args_schema=ReadDocumentInput,
        description=(
            "Read one uploaded file from beginning to end, in order.\n\n"
            "Two cases only. First, a question about what the document "
            "contains overall: 'what are the main rules', 'summarise the "
            "brief', 'what does this cover'. Searching cannot answer "
            "those reliably -- it returns only the passages nearest your "
            "words and will miss whole sections it never ranked highly, "
            "which makes a summary look complete when it is not. Second, "
            "checking that a document really is silent on something, "
            "after a search for it came back empty.\n\n"
            "For anything else use search_documents, including a question "
            "that needs several rules at once ('which rules does this "
            "hook break?'). It is cheaper and lands on the rule itself. "
            "If either tool would do, search.\n\n"
            "Every passage carries a 'cite_as' string with its page. Cite "
            "the page the claim came from, not the first page of the file."
            "\n\n"
            "If 'complete' is false the file was too long to return and no "
            "passages came back; search it instead. An 'error' key means "
            "no such file -- 'available' lists what this chat actually has."
        ),
    )
