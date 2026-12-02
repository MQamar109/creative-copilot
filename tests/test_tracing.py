"""Tracing configuration and the hand-traced ingestion path.

No traces are sent from here. What these check is the wiring that decides
whether anything is sent at all, and that the ingestion steps are actually
wrapped -- because the chat path traces itself and ingestion does not, so
ingestion is the half that can silently stop being observable.
"""

import importlib
import os
from decimal import Decimal
from unittest import mock

import pytest

from copilot.ingest import pipeline


@pytest.fixture(autouse=True)
def restore_real_settings():
    """Put the settings module back after a test has reloaded it.

    Autouse, so it tears down last -- after monkeypatch has restored the
    environment -- which means the final reload sees the real values
    again. Without this, a reload here would leave every later test in the
    session running against whatever environment this file invented.
    """
    yield
    import config.settings
    importlib.reload(config.settings)


def reload_settings(monkeypatch, **env):
    """Re-import settings with a given environment.

    The tracing decision is made at import time and written back into
    os.environ, so it cannot be tested by setting an attribute.

    `load_dotenv` is disabled for the reload. It is not optional: without
    it the reload re-reads the developer's own .env and quietly puts a
    real LANGSMITH_API_KEY back, so the "no key" cases pass on a machine
    with no key and fail on the machine that has one. A test whose result
    depends on an untracked file is worse than no test.
    """
    for key in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)

    import config.settings as settings_module
    with mock.patch("dotenv.load_dotenv", return_value=False):
        return importlib.reload(settings_module)


# --- the switch ----------------------------------------------------------

def test_tracing_needs_both_the_switch_and_a_key(monkeypatch):
    """Asking for tracing without a key makes the SDK warn on every call
    and send nothing. Quietly off is better than loudly broken."""
    settings = reload_settings(monkeypatch, LANGSMITH_TRACING="true")
    assert settings.LANGSMITH_TRACING is False


def test_tracing_is_off_when_the_switch_is_off(monkeypatch):
    settings = reload_settings(monkeypatch, LANGSMITH_TRACING="false",
                               LANGSMITH_API_KEY="lsv2_fake")
    assert settings.LANGSMITH_TRACING is False


def test_tracing_is_on_with_both(monkeypatch):
    settings = reload_settings(monkeypatch, LANGSMITH_TRACING="true",
                               LANGSMITH_API_KEY="lsv2_fake")
    assert settings.LANGSMITH_TRACING is True


def test_the_decision_is_published_to_the_environment(monkeypatch):
    """The LangSmith SDK reads os.environ and knows nothing about Django
    settings. If the decision stayed in settings, the SDK would carry on
    sending while the app believed tracing was off."""
    reload_settings(monkeypatch, LANGSMITH_TRACING="true")
    assert os.environ["LANGSMITH_TRACING"] == "false"

    reload_settings(monkeypatch, LANGSMITH_TRACING="true",
                    LANGSMITH_API_KEY="lsv2_fake")
    assert os.environ["LANGSMITH_TRACING"] == "true"


def test_the_project_name_has_a_default(monkeypatch):
    settings = reload_settings(monkeypatch)
    assert settings.LANGSMITH_PROJECT == "creative-copilot"
    assert os.environ["LANGSMITH_PROJECT"] == "creative-copilot"


# --- health reports it ---------------------------------------------------

@pytest.mark.django_db
def test_health_reports_whether_tracing_is_on(client):
    """"I switched it on and no traces appeared" is otherwise a ten-minute
    mystery."""
    body = client.get("/api/health").json()
    assert "tracing" in body
    assert body["tracing_project"] == "creative-copilot"


# --- ingestion is traced by hand -----------------------------------------

@pytest.mark.parametrize("step", ["_extract", "_chunk", "_embed"])
def test_each_expensive_ingestion_step_is_wrapped(step):
    """LangChain traces itself; this pipeline does not. If a refactor
    unwraps one of these, uploads stop being observable and nothing else
    would notice."""
    assert hasattr(getattr(pipeline, step), "__wrapped__")


def test_ingest_document_is_traced_as_one_run():
    assert hasattr(pipeline.ingest_document, "__wrapped__")


class Piece:
    """Stands in for a Page or a Chunk: both are objects with `.text`."""

    def __init__(self, text):
        self.text = text


def test_the_page_summary_counts_pages_and_characters():
    """Takes the returned list itself, not a dict wrapping it.

    `process_inputs` gets a dict of arguments and `process_outputs` gets
    the return value, which is easy to get backwards -- the first version
    of these took `{"output": [...]}`. Nothing failed: the SDK logged
    "process_outputs failed, dropping outputs" and sent the trace with
    nothing in it. Only a real traced run showed it.
    """
    assert pipeline._pages_summary([Piece("abc"), Piece("de")]) \
        == {"pages": 2, "characters": 5}


def test_the_chunk_summary_reports_size_not_contents():
    """What a slow upload needs is how many chunks and how big, not the
    text of every one of them."""
    assert pipeline._chunks_summary([Piece("a" * 400), Piece("b" * 200)]) \
        == {"chunks": 2, "mean_characters": 300}


def test_the_vector_summary_is_a_count_not_the_vectors():
    """384 floats per chunk is roughly a megabyte per document, uploaded
    to display a number nobody can read."""
    assert pipeline._vectors_summary([[0.1] * 384 for _ in range(19)]) \
        == {"vectors": 19}


def test_the_file_path_is_not_sent_to_langsmith():
    """The default input would ship an absolute path -- user account and
    directory layout included -- to a third-party service on every
    upload."""
    summary = pipeline._path_input(
        {"path": r"C:\Users\someone\uploads\4f2a-9c1b.pdf"})
    assert summary == {"file": "4f2a-9c1b.pdf"}
    assert "Users" not in str(summary)


def test_the_chunking_step_does_not_re_upload_the_whole_document():
    """The extracted text is already the output of the step before. Without
    an input summariser it is uploaded again as the input of this one."""
    assert pipeline._pages_summary([Piece("x" * 5000)]) == {
        "pages": 1, "characters": 5000}


def test_the_summaries_survive_an_empty_document():
    assert pipeline._pages_summary([]) == {"pages": 0, "characters": 0}
    assert pipeline._chunks_summary([]) == {"chunks": 0, "mean_characters": 0}
    assert pipeline._vectors_summary(None) == {"vectors": 0}
    assert pipeline._pages_summary(None) == {"pages": 0, "characters": 0}


# --- cost on the trace ---------------------------------------------------

def test_cost_is_attached_to_the_current_span():
    """LangSmith prices runs from its own table, which will not know a
    model released this month. budget.py has the exact figure."""
    from copilot.agent.graph import _tag_cost

    run = mock.Mock()
    call = mock.Mock(cost_usd=Decimal("0.00089400"))
    with mock.patch("copilot.agent.graph.get_current_run_tree",
                    return_value=run):
        _tag_cost(call)

    run.add_metadata.assert_called_once_with({"cost_usd": 0.000894})


def test_a_tracing_failure_never_breaks_the_turn():
    """The answer is the product; the trace is a convenience. A tracing
    bug taking chat down with it would be the worst possible trade."""
    from copilot.agent.graph import _tag_cost

    with mock.patch("copilot.agent.graph.get_current_run_tree",
                    side_effect=RuntimeError("langsmith is down")):
        _tag_cost(mock.Mock(cost_usd=Decimal("0.001")))  # must not raise


def test_no_current_span_is_not_an_error():
    from copilot.agent.graph import _tag_cost

    with mock.patch("copilot.agent.graph.get_current_run_tree",
                    return_value=None):
        _tag_cost(mock.Mock(cost_usd=Decimal("0.001")))
