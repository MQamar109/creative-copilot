"""HTTP API.

Endpoints are thin: validate, delegate, serialise. The work lives in
copilot/ingest (extraction, chunking, embedding) and copilot/agent (the
graph and its tools), so each boundary can be tested without starting a
web server. LangGraph is imported inside the chat view rather than at
module scope, so the other endpoints neither load it nor fail without it.
"""

from pathlib import Path

from django.conf import settings
from django.db import IntegrityError, connection
from django.http import FileResponse, HttpResponse
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.decorators import api_view, parser_classes
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response

from copilot import tasks
from copilot.ingest.extract import SUPPORTED_SUFFIXES
from copilot.ingest.pipeline import (hash_bytes, ingest_document,
                                     release_stuck_documents)
from copilot.models import Ad, Conversation, Document
from copilot.retrieval.search import search as retrieval_search
from copilot.serializers import ConversationSerializer, DocumentSerializer


@api_view(["GET"])
def health(request):
    """Report whether the stack is actually usable, not just running.

    A health check that returns {"ok": true} without touching anything
    proves the process started. This one proves the database answers, the
    pgvector extension is installed and the schema is migrated -- the three
    things that are wrong when the app looks up but cannot serve a request.
    """
    checks: dict[str, object] = {}
    ok = True

    try:
        with connection.cursor() as cur:
            cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            row = cur.fetchone()
        checks["database"] = "ok"
        checks["pgvector"] = row[0] if row else "missing"
        ok = ok and bool(row)
    except Exception as exc:
        checks["database"] = f"error: {exc.__class__.__name__}"
        ok = False

    if checks.get("database") == "ok":
        try:
            checks["ads"] = Ad.objects.count()
            checks["documents"] = Document.objects.count()
        except Exception as exc:
            checks["schema"] = f"error: {exc.__class__.__name__} (run migrate)"
            ok = False

    checks["model"] = settings.ANTHROPIC_MODEL
    checks["anthropic_key_present"] = bool(settings.ANTHROPIC_API_KEY)
    # Reported because tracing is silently off when the key is missing, and
    # "I switched it on but no traces appeared" is otherwise a ten-minute
    # mystery. Not part of `ok`: tracing is observability, and a demo with
    # no LangSmith key is still a working application.
    checks["tracing"] = settings.LANGSMITH_TRACING
    checks["tracing_project"] = settings.LANGSMITH_PROJECT

    return Response({"ok": ok, **checks}, status=200 if ok else 503)


# --- conversations ----------------------------------------------------

@api_view(["GET", "POST"])
def conversations(request):
    """List chats, or start one.

    A conversation's id is also the thread_id handed to LangGraph, so
    creating one here is what gives the agent somewhere to keep its state.
    """
    if request.method == "POST":
        title = (request.data.get("title") or "New conversation").strip()[:255]
        conversation = Conversation.objects.create(title=title)
        return Response(ConversationSerializer(conversation).data,
                        status=status.HTTP_201_CREATED)

    return Response(ConversationSerializer(
        Conversation.objects.all(), many=True).data)


@api_view(["GET"])
def conversation_detail(request, pk):
    conversation = get_object_or_404(Conversation, pk=pk)
    return Response(ConversationSerializer(conversation).data)


# --- chat -------------------------------------------------------------

@api_view(["GET", "POST"])
def messages(request, pk):
    """Send the agent a message, or read the conversation back.

    One endpoint rather than a global /chat, because a turn is meaningless
    without the conversation it belongs to: the id is the LangGraph thread
    id, it scopes document search, and it groups the trace. Making it part
    of the path means it cannot be forgotten.

    LangGraph is imported inside the function on purpose. Importing it at
    module scope would pull the agent, its tools and the embedding model
    into every process that serves any endpoint at all, and would make a
    missing API key a startup failure rather than a 503 on one route.
    """
    conversation = get_object_or_404(Conversation, pk=pk)

    from langgraph.errors import GraphRecursionError

    from copilot.agent import graph as agent_graph
    from copilot.agent.budget import (BudgetExceeded, UnknownModelPricing,
                                      remaining, spend_to_date)
    from copilot.agent.llm import LLMNotConfigured

    if request.method == "GET":
        try:
            return Response({
                "conversation_id": str(conversation.id),
                "messages": agent_graph.history(conversation.id),
            })
        except Exception as exc:
            return _error(f"Could not read conversation state: "
                          f"{exc.__class__.__name__}: {exc}",
                          status.HTTP_502_BAD_GATEWAY)

    text = (request.data.get("message") or "").strip()
    if not text:
        return _error("message is required.")
    if len(text) > 8000:
        return _error("message is too long; 8000 characters maximum.")

    try:
        turn = agent_graph.run_turn(conversation, text)
    except BudgetExceeded as exc:
        # 503, not 500: nothing is broken. The operator set a ceiling and
        # it was reached, and the fix is a configuration change.
        return _error(str(exc), status.HTTP_503_SERVICE_UNAVAILABLE)
    except (LLMNotConfigured, UnknownModelPricing) as exc:
        return _error(str(exc), status.HTTP_503_SERVICE_UNAVAILABLE)
    except GraphRecursionError:
        return _error(
            f"The agent did not reach an answer within "
            f"{settings.AGENT_MAX_ITERATIONS} tool rounds and was stopped. "
            f"Try asking something narrower.",
            status.HTTP_502_BAD_GATEWAY)
    except Exception as exc:
        # The model provider being down, rate-limiting us or rejecting the
        # request is not this server's bug. Report what happened in one
        # line; the traceback is in the log, not in the response.
        return _error(f"The model call failed: {exc.__class__.__name__}: {exc}",
                      status.HTTP_502_BAD_GATEWAY)

    # The first thing someone says is the best title available without
    # spending a model call on naming the chat.
    if conversation.title == "New conversation":
        conversation.title = text[:50]
    conversation.save(update_fields=["title", "updated_at"])

    return Response({
        "conversation_id": str(conversation.id),
        "answer": turn["answer"],
        "tool_calls": turn["tool_calls"],
        "sources": turn["sources"],
        "model_calls": turn["model_calls"],
        "usage": turn["usage"],
        "cost_usd": round(float(turn["cost_usd"]), 8),
        "spend_to_date_usd": round(float(spend_to_date()), 8),
        "budget_remaining_usd": round(float(remaining()), 8),
    })


# --- documents --------------------------------------------------------

@api_view(["GET", "POST"])
@parser_classes([MultiPartParser, FormParser])
def documents(request):
    """Upload a document, or list the ones in a chat.

    The upload returns as soon as the bytes are on disk. Extraction,
    chunking and embedding happen on a background thread, because a
    200-page PDF takes tens of seconds and a browser will not wait.
    """
    if request.method == "GET":
        # The browser polls this while anything is processing, which makes
        # it the right place to notice a job that died. One UPDATE that
        # normally touches no rows, run exactly when somebody is waiting.
        release_stuck_documents()

        queryset = Document.objects.all()
        conversation_id = request.query_params.get("conversation_id")
        if conversation_id:
            queryset = queryset.filter(conversation_id=conversation_id)
        return Response(DocumentSerializer(queryset, many=True).data)

    upload = request.FILES.get("file")
    if upload is None:
        return _error("Attach a file in the 'file' field.")

    conversation_id = request.data.get("conversation_id")
    if not conversation_id:
        return _error("conversation_id is required: a document belongs to a chat.")
    try:
        conversation = Conversation.objects.get(pk=conversation_id)
    except (Conversation.DoesNotExist, ValueError, TypeError):
        return _error(f"No conversation with id {conversation_id}.",
                      status.HTTP_404_NOT_FOUND)

    # Trust nothing from the upload: take only the basename, so a filename
    # like "../../etc/passwd" cannot escape the upload directory.
    filename = Path(str(upload.name)).name[:512]
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return _error(
            f"{suffix or 'That file type'} is not supported. "
            f"Upload a PDF, .txt or .md file."
        )

    if upload.size > settings.MAX_UPLOAD_BYTES:
        return _error(
            f"File is {upload.size / 1_048_576:.1f}MB; the limit is "
            f"{settings.MAX_UPLOAD_BYTES // 1_048_576}MB.",
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        )

    data = upload.read()
    content_hash = hash_bytes(data)

    existing = Document.objects.filter(
        conversation=conversation, content_hash=content_hash
    ).first()
    if existing:
        return Response(
            {"detail": f"This file is already in this chat as "
                       f"'{existing.filename}'.",
             "document": DocumentSerializer(existing).data},
            status=status.HTTP_409_CONFLICT,
        )

    try:
        document = Document.objects.create(
            conversation=conversation, filename=filename,
            content_hash=content_hash,
        )
    except IntegrityError:
        # The check above lost a race with a simultaneous upload. The
        # constraint caught it, which is why the constraint exists.
        return Response({"detail": "This file is already in this chat."},
                        status=status.HTTP_409_CONFLICT)

    path = document.file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    tasks.submit(ingest_document, str(document.id))

    return Response(DocumentSerializer(document).data,
                    status=status.HTTP_202_ACCEPTED)


@api_view(["GET"])
def document_detail(request, pk):
    """Poll this to watch status go processing -> ready or failed."""
    return Response(DocumentSerializer(get_object_or_404(Document, pk=pk)).data)


# --- retrieval --------------------------------------------------------

@api_view(["POST"])
def search(request):
    """Run a document search directly, without the agent.

    Not required by the brief. It exists because retrieval is the part of
    a RAG system that quietly goes wrong, and being able to see exactly
    which passages a question returns -- and at what distance -- is how
    the distance threshold was calibrated rather than guessed. It is also
    how you demonstrate retrieval working before the agent exists.
    """
    query = (request.data.get("query") or "").strip()
    conversation_id = request.data.get("conversation_id")
    if not query:
        return _error("query is required.")
    if not conversation_id:
        return _error("conversation_id is required: documents belong to a chat.")
    if not Conversation.objects.filter(pk=conversation_id).exists():
        return _error(f"No conversation with id {conversation_id}.",
                      status.HTTP_404_NOT_FOUND)

    max_distance = request.data.get("max_distance")
    passages = retrieval_search(
        query,
        conversation_id=conversation_id,
        top_k=int(request.data["top_k"]) if request.data.get("top_k") else None,
        max_distance=float(max_distance) if max_distance is not None else None,
    )

    return Response({
        "query": query,
        "threshold": (float(max_distance) if max_distance is not None
                      else settings.RETRIEVAL_MAX_DISTANCE),
        "count": len(passages),
        "results": [
            {"source": p.filename, "page": p.page, "cite_as": p.cite(),
             "distance": round(p.distance, 4), "text": p.text}
            for p in passages
        ],
    })


# --- the page ---------------------------------------------------------

def index(request):
    """Serve the built single-page app at /.

    Not a TemplateView: index.html is build output, not a Django template,
    and routing it through the template engine would mean the engine
    parsing Vite's hashed asset tags for no reason.

    When no build is present the API still works, so this answers with the
    two commands that produce one rather than a 404 that looks like the
    whole app is broken.
    """
    if settings.FRONTEND_DIR:
        page = settings.FRONTEND_DIR / "index.html"
        if page.is_file():
            return FileResponse(page.open("rb"), content_type="text/html")

    return HttpResponse(
        "<!doctype html><meta charset='utf-8'>"
        "<title>Creative Copilot</title>"
        "<body style=\"font:14px/1.6 system-ui;max-width:34rem;"
        "margin:4rem auto;padding:0 1.5rem;background:#0b0b0d;color:#e8e8ee\">"
        "<h1 style='font-size:1.1rem'>The frontend has not been built</h1>"
        "<p>The API is running and <code>/api/health</code> works. "
        "To build the page:</p>"
        "<pre style=\"background:#1e1e24;padding:.75rem 1rem;border-radius:.5rem;"
        "overflow:auto\">cd web\nnpm install\nnpm run build</pre>"
        "<p><code>docker compose up</code> does this for you; this message "
        "means Django is running outside the image without a local build.</p>"
        "</body>",
        content_type="text/html",
        status=200,
    )


def _error(detail: str, code: int = status.HTTP_400_BAD_REQUEST) -> Response:
    return Response({"detail": detail}, status=code)
