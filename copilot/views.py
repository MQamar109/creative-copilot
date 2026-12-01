"""HTTP API.

Endpoints are thin: parse, delegate, serialise. The work lives in
copilot/ingest (extraction, chunking, embedding) and copilot/agent (the
graph and its tools), so each boundary can be tested without starting a
web server.
"""

from django.conf import settings
from django.db import connection
from rest_framework.decorators import api_view
from rest_framework.response import Response

from copilot.models import Ad, Document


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

    return Response({"ok": ok, **checks}, status=200 if ok else 503)
