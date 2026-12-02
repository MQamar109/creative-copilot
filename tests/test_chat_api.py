"""The chat endpoint.

The agent loop itself is covered in test_agent.py. These check the HTTP
contract around it: what a client gets back, what it gets back when
something is wrong, and that a failure in the model or the budget comes
out as a readable status code rather than a 500 and a traceback.
"""

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from copilot.agent import graph as agent_graph
from copilot.agent.llm import LLMNotConfigured
from copilot.models import Conversation, ModelCall

pytestmark = pytest.mark.django_db


@pytest.fixture
def chat(db):
    return Conversation.objects.create()


@pytest.fixture(autouse=True)
def memory_checkpointer(monkeypatch):
    """Keep agent state in memory for these tests.

    The real checkpointer writes through its own connection, outside the
    transaction pytest-django rolls back, so it would leave rows behind.
    Persistence has its own test in test_agent.py.
    """
    saver = MemorySaver()
    monkeypatch.setattr(agent_graph, "get_checkpointer", lambda: saver)
    return saver


def scripted(monkeypatch, *replies):
    queue = list(replies)

    class Model:
        def invoke(self, messages):
            return queue.pop(0)

    monkeypatch.setattr(agent_graph, "get_llm", lambda tools: Model())


def says(text):
    return AIMessage(content=text, usage_metadata={
        "input_tokens": 1800, "output_tokens": 90, "total_tokens": 1890})


def calls(name, **args):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": "c1"}], usage_metadata={
        "input_tokens": 1800, "output_tokens": 30, "total_tokens": 1830})


def post(client, chat, message):
    return client.post(f"/api/conversations/{chat.id}/messages",
                       {"message": message}, content_type="application/json")


# --- the happy path ------------------------------------------------------

def test_a_question_comes_back_with_an_answer(client, chat, monkeypatch):
    scripted(monkeypatch, says("Your blended ROAS last month was 2.03."))
    response = post(client, chat, "what was my ROAS last month?")

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Your blended ROAS last month was 2.03."
    assert body["conversation_id"] == str(chat.id)


def test_the_response_says_which_tools_ran(client, chat, ads, monkeypatch):
    """Not decoration: it is how a reviewer sees the agent chose a tool
    rather than taking the answer's word for it."""
    scripted(monkeypatch, calls("search_ads", query="video"),
             says("Two video ads."))
    body = post(client, chat, "find my video ads").json()

    assert body["tool_calls"] == ["search_ads"]
    assert body["model_calls"] == 2


def test_the_response_reports_what_the_turn_cost(client, chat, monkeypatch,
                                                 settings):
    settings.MAX_SPEND_USD = "0.10"
    scripted(monkeypatch, says("done"))
    body = post(client, chat, "hello").json()

    assert body["cost_usd"] > 0
    assert body["usage"]["input_tokens"] == 1800
    assert body["budget_remaining_usd"] == pytest.approx(
        0.10 - body["spend_to_date_usd"])


def test_the_first_message_becomes_the_title(client, chat, monkeypatch):
    scripted(monkeypatch, says("done"))
    post(client, chat, "which creatives should I retire this week?")

    chat.refresh_from_db()
    assert chat.title == "which creatives should I retire this week?"


def test_a_long_first_message_is_truncated_for_the_title(client, chat,
                                                          monkeypatch):
    scripted(monkeypatch, says("done"))
    post(client, chat, "x" * 400)

    chat.refresh_from_db()
    assert len(chat.title) == 50


def test_a_title_already_set_is_left_alone(client, monkeypatch):
    chat = Conversation.objects.create(title="Q4 review")
    scripted(monkeypatch, says("done"))
    post(client, chat, "and what about November?")

    chat.refresh_from_db()
    assert chat.title == "Q4 review"


# --- reading the conversation back ---------------------------------------

def test_history_comes_back_in_order(client, chat, monkeypatch):
    scripted(monkeypatch, says("First answer."), says("Second answer."))
    post(client, chat, "first question")
    post(client, chat, "second question")

    body = client.get(f"/api/conversations/{chat.id}/messages").json()
    assert [m["role"] for m in body["messages"]] == [
        "user", "assistant", "user", "assistant"]
    assert body["messages"][0]["content"] == "first question"
    assert body["messages"][3]["content"] == "Second answer."


def test_a_fresh_conversation_has_no_messages(client, chat):
    body = client.get(f"/api/conversations/{chat.id}/messages").json()
    assert body["messages"] == []


# --- bad requests --------------------------------------------------------

def test_an_empty_message_is_rejected(client, chat):
    assert post(client, chat, "   ").status_code == 400


def test_a_missing_message_is_rejected(client, chat):
    response = client.post(f"/api/conversations/{chat.id}/messages", {},
                           content_type="application/json")
    assert response.status_code == 400


def test_an_overlong_message_is_rejected(client, chat):
    assert post(client, chat, "x" * 8001).status_code == 400


def test_an_unknown_conversation_is_a_404(client):
    response = client.post(
        "/api/conversations/11111111-1111-1111-1111-111111111111/messages",
        {"message": "hello"}, content_type="application/json")
    assert response.status_code == 404


# --- things going wrong --------------------------------------------------

def test_the_budget_ceiling_is_a_503_not_a_500(client, chat, monkeypatch,
                                               settings):
    """Nothing is broken: the operator set a ceiling and it was reached.
    The response has to say which, so the fix is obvious."""
    from decimal import Decimal
    settings.MAX_SPEND_USD = "0.01"
    ModelCall.objects.create(model="claude-haiku-5-5", cost_usd=Decimal("0.01"))
    scripted(monkeypatch, says("never reached"))

    response = post(client, chat, "anything")
    assert response.status_code == 503
    assert "MAX_SPEND_USD" in response.json()["detail"]


def test_a_missing_api_key_is_a_503_naming_the_variable(client, chat,
                                                        monkeypatch):
    def refuse(tools):
        raise LLMNotConfigured("ANTHROPIC_API_KEY is empty. Add it to .env")

    monkeypatch.setattr(agent_graph, "get_llm", refuse)
    response = post(client, chat, "anything")

    assert response.status_code == 503
    assert "ANTHROPIC_API_KEY" in response.json()["detail"]


def test_a_model_failure_is_a_502_with_a_readable_reason(client, chat,
                                                         monkeypatch):
    class Broken:
        def invoke(self, messages):
            raise RuntimeError("upstream connect error")

    monkeypatch.setattr(agent_graph, "get_llm", lambda tools: Broken())
    response = post(client, chat, "anything")

    assert response.status_code == 502
    detail = response.json()["detail"]
    assert "RuntimeError" in detail and "upstream connect error" in detail


def test_a_looping_agent_is_a_502_naming_the_cap(client, chat, ads,
                                                 monkeypatch, settings):
    settings.AGENT_MAX_ITERATIONS = 2
    scripted(monkeypatch, *[calls("search_ads", query="x") for _ in range(20)])

    response = post(client, chat, "go in circles")
    assert response.status_code == 502
    assert "tool rounds" in response.json()["detail"]
