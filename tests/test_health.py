"""The health endpoint.

A health check that returns {"ok": true} without touching anything proves
only that the process started. These tests pin it to the three things that
are actually wrong when the app looks up but cannot serve a request: the
database is unreachable, pgvector is missing, or the schema is not
migrated.
"""

import pytest
from django.urls import reverse

pytestmark = pytest.mark.django_db


def test_health_reports_ok(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_health_confirms_pgvector_is_installed(client):
    """If the extension were missing, every embedding write would fail at
    insert time rather than at startup. This surfaces it immediately."""
    body = client.get("/api/health").json()
    assert body["pgvector"] not in (None, "missing")


def test_health_counts_rows_so_a_missing_schema_shows_up(client, ads):
    body = client.get("/api/health").json()
    assert body["ads"] == 4
    assert body["documents"] == 0


def test_health_reports_the_configured_model(client, settings):
    settings.ANTHROPIC_MODEL = "claude-haiku-5-5"
    assert client.get("/api/health").json()["model"] == "claude-haiku-5-5"


def test_health_does_not_leak_the_api_key(client, settings):
    """It says whether a key is present, never what it is."""
    settings.ANTHROPIC_API_KEY = "sk-ant-secret-value"
    body = client.get("/api/health").json()
    assert body["anthropic_key_present"] is True
    assert "sk-ant-secret-value" not in response_text(body)


def response_text(body: dict) -> str:
    return str(body)


def test_health_url_is_named(client):
    assert reverse("health") == "/api/health"
