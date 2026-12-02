"""The agent: a two-node LangGraph loop over the six tools.

    START -> agent -> (tool calls?) -> tools -> agent -> ... -> END

The model decides everything. Nothing routes by keyword, nothing decides
in Python whether a question is "about ads" or "about documents" -- the
four shapes a turn can take (no tool, ads only, documents only, both in
sequence) are consequences of the model's choices, not branches in this
file. That is the whole point of handing it typed tools.

State lives in Postgres, in LangGraph's own checkpoint tables, keyed by
the conversation's UUID. The conversation id IS the thread id, so a
restart loses nothing and there is one identifier rather than two.
"""

import json
import logging
import threading
from urllib.parse import quote

from django.conf import settings
from django.db import DatabaseError, connection
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langsmith.run_helpers import get_current_run_tree
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from copilot.agent import budget
from copilot.agent.llm import get_llm
from copilot.agent.prompts import system_prompt
from copilot.agent.tools.ads import ADS_TOOLS
from copilot.agent.tools.documents import (build_read_document,
                                           build_search_documents)
from copilot.agent.tools.sql_guard import UnsafeQuery
from copilot.models import Document, ModelCall

log = logging.getLogger(__name__)

_pool: ConnectionPool | None = None
_checkpointer: PostgresSaver | None = None
_lock = threading.Lock()


def _tag_cost(call) -> None:
    """Put our own cost figure on the current trace span.

    LangSmith prices a run from its own table, which will not know a model
    released this month -- so a Haiku 5.5 trace shows nothing, or a guess.
    budget.py already has the exact number, so the trace carries that.

    Every failure here is swallowed deliberately. Observability going
    wrong must not fail a chat turn: the answer is the product, the trace
    is a convenience, and a tracing bug taking the chat down with it would
    be the worst possible trade.
    """
    try:
        run = get_current_run_tree()
        if run is not None:
            run.add_metadata({"cost_usd": float(call.cost_usd)})
    except Exception:  # noqa: BLE001 - see docstring
        log.debug("could not attach cost to the trace", exc_info=True)


def _dsn() -> str:
    """A libpq connection string for the database Django is using.

    Built from `connection.settings_dict` rather than from
    settings.DATABASE_URL, and the difference matters: pytest-django
    rewrites the database NAME to the test database, so reading the live
    settings dict is what keeps the checkpointer's tables out of the
    development data during a test run.
    """
    d = connection.settings_dict
    user, password = quote(d.get("USER") or ""), quote(d.get("PASSWORD") or "")
    auth = f"{user}:{password}@" if user else ""
    host = d.get("HOST") or "localhost"
    port = d.get("PORT") or "5432"
    return f"postgresql://{auth}{host}:{port}/{d['NAME']}"


def get_checkpointer() -> PostgresSaver:
    """The process-wide checkpointer, created on first use.

    Its own connection pool rather than Django's connection: the saver
    needs autocommit and dict rows, and borrowing Django's connection
    would mean its transaction state and ours interfering. Two pools
    against one database is the cheaper problem.

    `setup()` creates the checkpoint tables and is idempotent, so there is
    no migration to write and nothing to remember to run.
    """
    global _pool, _checkpointer
    if _checkpointer is not None:
        return _checkpointer

    with _lock:
        if _checkpointer is None:
            _pool = ConnectionPool(
                conninfo=_dsn(),
                min_size=1,
                max_size=4,
                open=True,
                kwargs={"autocommit": True, "prepare_threshold": 0,
                        "row_factory": dict_row},
            )
            saver = PostgresSaver(_pool)
            saver.setup()
            _checkpointer = saver
    return _checkpointer


def _answer_text(message) -> str:
    """The prose out of a response, ignoring thinking and tool blocks.

    Haiku 5.5 thinks by default, so content arrives as a list of blocks
    rather than a string. Only the text blocks are the answer.
    """
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = [b.get("text", "") for b in content
             if isinstance(b, dict) and b.get("type") == "text"]
    return "\n".join(p for p in parts if p).strip()


def _tool_error(exc: DatabaseError | UnsafeQuery) -> str:
    """Hand a failed query back to the model instead of ending the turn.

    `run_ads_query` lets the model write SQL, so the model can write SQL
    that does not run. LangGraph's default is to re-raise anything that
    is not a ToolInvocationError, which means one bad query takes down
    the whole turn: the person gets an error instead of an answer, and
    the model never learns what was wrong with it. An eval run found this
    the honest way -- the model reached for `substr(launched_on, 1, 7)`,
    Postgres has no substr() for a date, and the question died.

    Returning the message instead lets the next lap fix it, which is the
    behaviour a person would expect: a wrong first attempt at SQL is not
    a failed question.

    Deliberately narrow. Only a database error and a rejected write are
    converted, because those are the two the model caused and can act on.
    Anything else -- a bug in a typed tool, a missing setting -- still
    raises, because a model apologising for a crash it cannot fix is how
    a real fault gets buried. The annotation is what selects the types:
    LangGraph reads it to decide what this handler covers.
    """
    return (f"That tool call failed: {exc}. "
            "Fix the call and try again. If the question cannot be "
            "expressed this way, say what you could not work out rather "
            "than estimating it.")


DOCUMENT_TOOLS = ("search_documents", "read_document")


def _document_sources(messages) -> list[str]:
    """Which documents the tools actually returned text from this turn.

    This is what separates a real citation from a convincing one: a
    filename in the answer that is not in this list was invented, and the
    eval set checks exactly that. It is also what the UI lists under an
    answer, so a gap here is visible twice.

    Both document tools have to be read, and they do not return the same
    shape -- `search_documents` gives a list of hits each carrying its own
    source, `read_document` gives one object for one file. That asymmetry
    is worth a named function because getting it wrong is silent:
    iterating a dict yields its keys, so a list-only version of this code
    does not crash on a `read_document` result, it collects nothing, and a
    perfectly honest citation is then scored as invented.
    """
    sources: list[str] = []
    for message in messages:
        if not (isinstance(message, ToolMessage)
                and message.name in DOCUMENT_TOOLS):
            continue
        try:
            payload = json.loads(str(message.content))
        except (ValueError, TypeError):
            log.debug("could not read sources from a tool result")
            continue
        for hit in (payload if isinstance(payload, list) else [payload]):
            if not isinstance(hit, dict) or not hit.get("source"):
                continue
            # `read_document` names the file even when it declined to
            # return it for being too long, and the error shape names
            # none. Nothing came back, so citing it is still unfounded.
            if "passages" in hit and not hit["passages"]:
                continue
            sources.append(hit["source"])
    return sorted(set(sources))


def build_graph(conversation_id, checkpointer=None, document_names=None):
    """Compile the graph for one conversation.

    Built per conversation, not once at import, because the two document
    tools are bound to this conversation and must not be able to reach
    another chat's uploads -- see copilot/agent/tools/documents.py.
    The five ads tools are shared; the ads table belongs to everyone.

    `checkpointer` is injectable so tests can hand in their own and the
    restart test can build two graphs over one database.
    """
    conversation_id = str(conversation_id)
    tools = [*ADS_TOOLS,
             build_search_documents(conversation_id),
             build_read_document(conversation_id)]
    llm = get_llm(tools)

    def agent(state: MessagesState):
        # Before the call, not after: a ceiling checked afterwards has
        # already spent the money it was meant to prevent.
        budget.assert_within_budget(settings.ANTHROPIC_MODEL)

        prompt = system_prompt(document_names=document_names)
        system = SystemMessage(content=[{
            "type": "text",
            "text": prompt,
            # Caches the tool definitions and this prompt together -- they
            # are identical on every call of every turn and make up most
            # of the input. Anthropic ignores cache_control below its
            # minimum cacheable length, so at this prompt size this may
            # simply do nothing; it costs nothing when it does.
            "cache_control": {"type": "ephemeral"},
        }])

        reply = llm.invoke([system, *state["messages"]])
        _tag_cost(budget.record(settings.ANTHROPIC_MODEL, reply, conversation_id))
        return {"messages": [reply]}

    def should_continue(state: MessagesState):
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=_tool_error))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, ["tools", END])
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=checkpointer or get_checkpointer())


def _ready_document_names(conversation_id) -> list[str]:
    return list(Document.objects.filter(
        conversation_id=conversation_id, status=Document.Status.READY,
    ).values_list("filename", flat=True))


def run_turn(conversation, text: str, checkpointer=None) -> dict:
    """One turn: the user's message in, the agent's answer out.

    Returns the answer, the tools that ran to produce it, and what the
    turn cost. The tool list is not decoration -- it is how a reviewer
    sees that the agent chose `search_documents` rather than taking the
    answer's word for it, and it is what the UI shows under each reply.
    """
    documents = _ready_document_names(conversation.id)
    graph = build_graph(conversation.id, checkpointer=checkpointer,
                        document_names=documents)
    config = {
        "configurable": {"thread_id": str(conversation.id)},
        # Two nodes per lap, plus the final answer.
        "recursion_limit": settings.AGENT_MAX_ITERATIONS * 2 + 1,
        # Trace labelling. thread_id above already groups a conversation's
        # turns in LangSmith; this is what makes an individual trace
        # legible without opening it -- which chat, which model, and
        # whether the chat had any documents to search at all, which is
        # the first thing to check when an answer cites nothing.
        "run_name": "chat_turn",
        "tags": ["creative-copilot", f"model:{settings.ANTHROPIC_MODEL}"],
        "metadata": {
            "conversation_id": str(conversation.id),
            "model": settings.ANTHROPIC_MODEL,
            "effort": settings.LLM_EFFORT,
            "documents_available": len(documents),
        },
    }

    before = graph.get_state(config)
    already = len((before.values or {}).get("messages", []))
    spent_before = ModelCall.objects.order_by("-id").values_list(
        "id", flat=True).first() or 0

    result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
    fresh = result["messages"][already:]

    tool_calls = [call["name"] for m in fresh if isinstance(m, AIMessage)
                  for call in (m.tool_calls or [])]
    answers = [_answer_text(m) for m in fresh
               if isinstance(m, AIMessage) and _answer_text(m)]

    turn_calls = ModelCall.objects.filter(id__gt=spent_before)
    return {
        "answer": answers[-1] if answers else "",
        "tool_calls": tool_calls,
        "sources": _document_sources(fresh),
        "model_calls": turn_calls.count(),
        "usage": {
            "input_tokens": sum(c.input_tokens for c in turn_calls),
            "output_tokens": sum(c.output_tokens for c in turn_calls),
            "cache_read_tokens": sum(c.cache_read_tokens for c in turn_calls),
        },
        "cost_usd": sum((c.cost_usd for c in turn_calls), start=0),
    }


def history(conversation_id, checkpointer=None) -> list[dict]:
    """The conversation so far, read back out of the checkpointer.

    There is no `messages` table. The checkpointer already stores every
    turn, and a second copy in Django would be two things to keep in step
    -- the kind of duplication that is fine until the day they disagree.
    The `conversations` table holds the title and the ordering for the
    sidebar, which is all the checkpointer does not give us.

    Reads the checkpointer directly rather than through a compiled graph,
    and that is not a shortcut. Building the graph builds the model
    client, so going through it would mean a missing or rejected API key
    made an existing conversation unreadable -- the UI would fail to
    render yesterday's chat because it could not reach Anthropic to show
    text that is sitting in Postgres. Reading history needs no model.
    """
    saver = checkpointer or get_checkpointer()
    saved = saver.get_tuple(
        {"configurable": {"thread_id": str(conversation_id)}})
    stored = ((saved.checkpoint.get("channel_values") or {}).get("messages", [])
              if saved else [])

    out: list[dict] = []
    for message in stored:
        if isinstance(message, HumanMessage):
            out.append({"role": "user", "content": message.content})
        elif isinstance(message, AIMessage):
            text = _answer_text(message)
            names = [c["name"] for c in (message.tool_calls or [])]
            if text or names:
                out.append({"role": "assistant", "content": text,
                            "tool_calls": names})
        elif isinstance(message, ToolMessage):
            out.append({"role": "tool", "name": message.name,
                        "content": str(message.content)[:2000]})
    return out
