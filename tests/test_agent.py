"""The agent loop, the budget ceiling and the system prompt.

The model is scripted, not called. What is under test here is the wiring:
that the tool the model asks for is the tool that runs, that the loop stops
when the model stops asking, that a looping model is cut off, that every
call is paid for on the meter, and that state outlives the graph object
that wrote it.

Whether the model *chooses well* is a different question, and no amount of
mocking can answer it. That is what the Phase 6 eval set is for.
"""

from datetime import date
from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.errors import GraphRecursionError
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from copilot.agent import budget
from copilot.agent import graph as agent_graph
from copilot.agent.budget import BudgetExceeded, UnknownModelPricing, cost_usd
from copilot.agent.prompts import system_prompt
from copilot.models import Conversation, ModelCall

pytestmark = pytest.mark.django_db


# --- a model that does exactly what the test says -------------------------

class ScriptedModel:
    """Returns prepared replies in order and remembers what it was sent.

    Mirrors the one method the graph uses. Anything more would be a mock of
    LangChain rather than a stand-in for a model.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def invoke(self, messages):
        self.prompts.append(messages)
        if not self.replies:
            raise AssertionError(
                "the graph called the model more times than the test scripted")
        return self.replies.pop(0)


def says(text):
    return AIMessage(content=text, usage_metadata={
        "input_tokens": 1500, "output_tokens": 120, "total_tokens": 1620})


def calls(name, **args):
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": f"call_{name}"}
    ], usage_metadata={
        "input_tokens": 1500, "output_tokens": 40, "total_tokens": 1540})


@pytest.fixture
def model(monkeypatch):
    """Install a scripted model, and hand the test the script."""
    holder = {}

    def install(*replies):
        holder["model"] = ScriptedModel(*replies)
        monkeypatch.setattr(agent_graph, "get_llm",
                            lambda tools: holder["model"])
        return holder["model"]

    return install


@pytest.fixture
def chat(db):
    return Conversation.objects.create(title="New conversation")


@pytest.fixture
def memory():
    return MemorySaver()


def run(chat, text, checkpointer):
    return agent_graph.run_turn(chat, text, checkpointer=checkpointer)


# --- the four shapes a turn can take -------------------------------------

def test_a_question_needing_no_tool_is_answered_directly(chat, model, memory):
    model(says("Hello. Ask me about your ad performance."))
    turn = run(chat, "hi", memory)

    assert turn["tool_calls"] == []
    assert "ad performance" in turn["answer"]
    assert turn["model_calls"] == 1


def test_the_tool_the_model_asks_for_is_the_tool_that_runs(chat, ads, model, memory):
    model(calls("metrics_for_ads", ad_ids=["ad_a"]),
          says("ad_a returned a ROAS of 3.0."))
    turn = run(chat, "how did ad_a do?", memory)

    assert turn["tool_calls"] == ["metrics_for_ads"]
    assert turn["answer"] == "ad_a returned a ROAS of 3.0."
    assert turn["model_calls"] == 2


def test_documents_only(chat, model, memory):
    model(calls("search_documents", query="discounts"),
          says("The uploaded documents do not cover discounts."))
    turn = run(chat, "what do the guidelines say about discounts?", memory)

    assert turn["tool_calls"] == ["search_documents"]


def test_both_sources_in_one_turn(chat, ads, model, memory):
    """The question the whole design exists for: ads first, then the rules
    that apply to what the ads turned out to be."""
    model(calls("top_ads_by_metric", metric="ctr", limit=5),
          calls("search_documents", query="rules for ad hooks"),
          says("Four of the five comply [brand-guide.pdf, p. 2]."))
    turn = run(chat, "do my top CTR ads follow the brand guide?", memory)

    assert turn["tool_calls"] == ["top_ads_by_metric", "search_documents"]
    assert turn["model_calls"] == 3


# --- the loop ------------------------------------------------------------

def test_the_loop_ends_when_the_model_stops_calling_tools(chat, ads, model, memory):
    scripted = model(calls("search_ads", query="video"), says("Two video ads."))
    run(chat, "find video ads", memory)
    assert scripted.replies == []


def test_a_looping_model_is_cut_off(chat, ads, model, memory, settings):
    """Without a cap, a model that keeps calling tools runs until the
    account is empty, and each lap costs more than the last because the
    history it re-sends has grown."""
    settings.AGENT_MAX_ITERATIONS = 2
    model(*[calls("search_ads", query="video") for _ in range(20)])

    with pytest.raises(GraphRecursionError):
        run(chat, "go in circles", memory)


def test_thinking_is_not_part_of_the_answer(chat, model, memory):
    """Haiku 5.5 thinks by default, so content arrives as blocks. Only the
    text blocks are the answer; leaking the thinking into the reply would
    show the user the model's working."""
    model(AIMessage(content=[
        {"type": "thinking", "thinking": "The user greeted me."},
        {"type": "text", "text": "Hello."},
    ]))
    assert run(chat, "hi", memory)["answer"] == "Hello."


# --- state survives the process ------------------------------------------

@pytest.fixture
def savers(db):
    """A factory for independent PostgresSavers.

    Two savers with two pools is as close to "restart the container" as a
    test can get: the second one shares nothing with the first except the
    database.
    """
    pools = []

    def make():
        pool = ConnectionPool(
            conninfo=agent_graph._dsn(), min_size=1, max_size=2, open=True,
            kwargs={"autocommit": True, "prepare_threshold": 0,
                    "row_factory": dict_row},
        )
        pools.append(pool)
        saver = PostgresSaver(pool)
        saver.setup()
        return saver

    yield make
    for pool in pools:
        pool.close()


def test_the_conversation_survives_a_restart(chat, model, savers):
    """Requirement 1: state persists. The first turn is written by one
    saver and read back by another that did not exist when it was written."""
    model(says("Noted."))
    run(chat, "remember that our target ROAS is 3.5", savers())

    restarted = agent_graph.history(chat.id, checkpointer=savers())
    roles = [m["role"] for m in restarted]
    assert "user" in roles and "assistant" in roles
    assert any("3.5" in m["content"] for m in restarted if m["role"] == "user")


def test_history_reports_the_tools_that_ran(chat, ads, model, memory):
    model(calls("search_ads", query="video"), says("Two video ads."))
    run(chat, "find video ads", memory)

    told = agent_graph.history(chat.id, checkpointer=memory)
    assistant = [m for m in told if m["role"] == "assistant"]
    assert ["search_ads"] in [m["tool_calls"] for m in assistant]


# --- the budget ----------------------------------------------------------

def test_every_model_call_is_recorded(chat, ads, model, memory):
    model(calls("search_ads", query="video"), says("Two video ads."))
    run(chat, "find video ads", memory)

    assert ModelCall.objects.count() == 2
    assert ModelCall.objects.filter(conversation=chat).count() == 2
    assert all(c.cost_usd > 0 for c in ModelCall.objects.all())


def test_the_ceiling_refuses_the_next_call(chat, model, memory, settings):
    settings.MAX_SPEND_USD = "0.01"
    ModelCall.objects.create(model="claude-haiku-5-5", cost_usd=Decimal("0.01"))

    model(says("never reached"))
    with pytest.raises(BudgetExceeded):
        run(chat, "anything", memory)


def test_the_ceiling_is_checked_before_the_call_not_after(chat, model, memory,
                                                          settings):
    """The difference between a ceiling and a receipt: nothing new is
    recorded, because no call was made."""
    settings.MAX_SPEND_USD = "0.01"
    ModelCall.objects.create(model="claude-haiku-5-5", cost_usd=Decimal("0.02"))

    model(says("never reached"))
    with pytest.raises(BudgetExceeded):
        run(chat, "anything", memory)
    assert ModelCall.objects.count() == 1


def test_spending_below_the_ceiling_is_allowed(chat, model, memory, settings):
    settings.MAX_SPEND_USD = "1.00"
    model(says("fine"))
    assert run(chat, "anything", memory)["answer"] == "fine"


def test_an_unpriced_model_raises_instead_of_recording_nothing(chat, model,
                                                               memory, settings):
    """A model with no price would record every call as $0.00, which would
    leave the ceiling in place and completely inert -- worse than having
    none, because it looks like protection."""
    settings.ANTHROPIC_MODEL = "claude-opus-5-5"
    model(says("never reached"))

    with pytest.raises(UnknownModelPricing):
        run(chat, "anything", memory)
    assert ModelCall.objects.count() == 0


# --- the arithmetic ------------------------------------------------------

def test_the_short_rate_card_matches_the_price_list():
    """$0.10 per million in, $0.50 out, $0.01 for a cache read -- for a
    prompt under 100,000 tokens, which is every prompt this app sends.

    Written with 50,000 tokens rather than a round million on purpose: a
    million-token prompt is priced on the *other* card, so asserting
    $0.10 for it would be asserting a bug.
    """
    assert cost_usd("claude-haiku-5-5", 50_000, 0) == Decimal("0.005")
    assert cost_usd("claude-haiku-5-5", 0, 1_000_000) == Decimal("0.50")
    assert cost_usd("claude-haiku-5-5", 0, 0, cache_read_tokens=50_000) \
        == Decimal("0.0005")


def test_a_long_prompt_is_charged_at_the_long_rate():
    """Haiku 5.5 has two rate cards, chosen by prompt length. A prompt
    over 100,000 tokens costs five times as much per token, and pricing it
    on the short card would under-report the spend the ceiling limits."""
    short_per_token = cost_usd("claude-haiku-5-5", 50_000, 0) / 50_000
    long_per_token = cost_usd("claude-haiku-5-5", 150_000, 0) / 150_000
    assert long_per_token == short_per_token * 5


def test_cache_reads_count_towards_the_prompt_length():
    """Anthropic counts cache reads in the prompt length that picks the
    rate card. A mostly cached prompt can still be a long prompt.

    `input_tokens` is the whole prompt here, cache included -- see
    `usage_from` -- so both calls below describe a prompt of exactly that
    size, of which all but 1,000 tokens came from cache. The earlier
    version of this test passed 1,000 with a 150,000-token cache read,
    which describes nothing real: a 1,000-token prompt cannot contain
    150,000 cached tokens. It happened to pass anyway, which is the worst
    way for a test to behave.
    """
    cheap = cost_usd("claude-haiku-5-5", 51_000, 0, cache_read_tokens=50_000)
    dear = cost_usd("claude-haiku-5-5", 151_000, 0, cache_read_tokens=150_000)
    assert dear / 151_000 > cheap / 51_000


def test_cached_tokens_are_not_also_charged_at_the_full_input_rate():
    """The double count, pinned.

    `input_tokens` already contains the cache read. Charging it whole and
    then adding the cache read on top bills that prefix twice -- once at
    ten times its real price. Recorded spend ran 2x reality until this
    was measured against a real run, in the conservative direction, so
    nothing overspent and nothing complained.
    """
    # 3,000-token prompt, 2,752 of it from cache: only 248 tokens are new.
    actual = cost_usd("claude-haiku-5-5", 3_000, 0, cache_read_tokens=2_752)
    expected = (Decimal(248) * Decimal("0.10")
                + Decimal(2_752) * Decimal("0.01")) / Decimal(1_000_000)
    assert actual == expected

    # What the bug produced, for contrast: the whole prompt at full rate.
    double_counted = (Decimal(3_000) * Decimal("0.10")
                      + Decimal(2_752) * Decimal("0.01")) / Decimal(1_000_000)
    assert double_counted > actual * 3


def test_a_fully_cached_prompt_costs_only_the_cache_rate():
    """Nothing new in the prompt means nothing at the input rate."""
    assert (cost_usd("claude-haiku-5-5", 2_752, 0, cache_read_tokens=2_752)
            == Decimal(2_752) * Decimal("0.01") / Decimal(1_000_000))


def test_a_typical_turn_costs_about_a_tenth_of_a_cent():
    """The figure the README quotes, pinned to arithmetic so it cannot
    quietly drift when the model or the prompt changes."""
    turn = (cost_usd("claude-haiku-5-5", 2_000, 150)
            + cost_usd("claude-haiku-5-5", 4_000, 400))
    assert Decimal("0.0005") < turn < Decimal("0.002")


def test_remaining_budget_counts_down(settings):
    settings.MAX_SPEND_USD = "0.10"
    assert budget.remaining() == Decimal("0.10")
    ModelCall.objects.create(model="claude-haiku-5-5", cost_usd=Decimal("0.04"))
    assert budget.remaining() == Decimal("0.06")


def test_usage_is_read_off_the_response():
    message = AIMessage(content="x", usage_metadata={
        "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
        "input_token_details": {"cache_read": 7, "cache_creation": 3},
    })
    assert budget.usage_from(message) == {
        "input_tokens": 10, "output_tokens": 2,
        "cache_read_tokens": 7, "cache_write_tokens": 3,
    }


def test_cache_writes_are_read_from_the_per_lifetime_split():
    """Anthropic reports a cache write twice and langchain keeps one copy.

    The write appears as `cache_creation` and again split by cache
    lifetime. When the split is present langchain-anthropic zeroes the
    combined key so the two are not added together -- so reading only
    `cache_creation`, as this did, recorded every write as zero. A run
    with 93 cache hits and not one recorded write is what exposed it.
    """
    message = AIMessage(content="x", usage_metadata={
        "input_tokens": 2_900, "output_tokens": 5, "total_tokens": 2_905,
        "input_token_details": {
            "cache_read": 0,
            "cache_creation": 0,            # zeroed by langchain
            "ephemeral_5m_input_tokens": 2_752,
            "ephemeral_1h_input_tokens": 0,
        },
    })
    assert budget.usage_from(message)["cache_write_tokens"] == 2_752


def test_cache_writes_still_read_the_combined_key_when_it_is_the_only_one():
    """The other shape, so an SDK that stops sending the split still bills."""
    message = AIMessage(content="x", usage_metadata={
        "input_tokens": 2_900, "output_tokens": 5, "total_tokens": 2_905,
        "input_token_details": {"cache_read": 0, "cache_creation": 2_752},
    })
    assert budget.usage_from(message)["cache_write_tokens"] == 2_752


def test_a_response_without_usage_is_still_recorded():
    """A provider that reports nothing must not make a call invisible."""
    assert budget.usage_from(AIMessage(content="x"))["input_tokens"] == 0


# --- the system prompt ---------------------------------------------------

def test_the_prompt_carries_todays_date():
    """Without it the model cannot turn "last month" into real dates, and
    every date-filtered question is wrong."""
    assert "2026-03-14" in system_prompt(today=date(2026, 3, 14))


def test_the_prompt_forbids_citing_what_was_not_retrieved():
    assert "not in this turn's tool results" in system_prompt()


def test_the_prompt_says_what_an_empty_search_means():
    prompt = system_prompt()
    assert "empty list" in prompt
    assert "general marketing knowledge" in prompt


def test_the_prompt_lists_the_documents_in_this_chat():
    assert "brand-guide.pdf" in system_prompt(document_names=["brand-guide.pdf"])


def test_the_prompt_says_so_when_nothing_is_uploaded():
    assert "No documents have been uploaded" in system_prompt(document_names=[])


def test_the_prompt_forbids_estimating_numbers():
    assert "Never recall, estimate" in system_prompt()
