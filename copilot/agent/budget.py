"""What a model call costs, and a ceiling on the total.

Two jobs that turn out to be one job:

  * the README has to state a cost per chat turn, and a figure measured
    from real calls is worth more than one estimated from a price list;
  * this project runs on a few dollars of credit, and an agent that loops
    has to be stopped by something other than someone watching it.

So every call to the model is written to `model_calls` with its token
counts and what it cost, and the total is checked *before* each call.

The ceiling has one-call granularity. It is checked before a call, not
during one, so the most it can overshoot by is the cost of a single call --
about $0.001 on Haiku. It is a ceiling, not a pre-authorisation, and the
docstring says so because the difference matters when the per-call cost
stops being a tenth of a cent.

Prices are listed only for models this project has actually been priced
for. An unlisted model raises rather than costing nothing: a model swap
that silently recorded $0.00 would leave the ceiling in place and
completely inert, which is worse than no ceiling at all.
"""

from dataclasses import dataclass
from decimal import Decimal

from django.conf import settings
from django.db.models import Sum

from copilot.models import ModelCall

MILLION = Decimal("1000000")


class BudgetExceeded(RuntimeError):
    """The configured spending ceiling has been reached."""


class UnknownModelPricing(RuntimeError):
    """A model was configured that this module has no prices for."""


@dataclass(frozen=True)
class Rate:
    """Prices in USD per million tokens.

    `prompt_ceiling` is the largest prompt this row applies to. Anthropic
    prices Haiku 5.5 by prompt length -- a request whose prompt is over
    100,000 tokens pays five times as much -- and prompt length counts
    every input token including cache reads and cache writes. This project
    sends roughly 6,000, so the first row is the one that applies in
    practice; the second exists so that a long conversation is costed
    correctly rather than under-reported.
    """

    prompt_ceiling: float
    input_usd: Decimal
    output_usd: Decimal
    cache_read_usd: Decimal
    cache_write_usd: Decimal


def _rate(ceiling: float, inp: str, out: str, c_read: str, c_write: str) -> Rate:
    return Rate(ceiling, Decimal(inp), Decimal(out), Decimal(c_read), Decimal(c_write))


# Read from Anthropic's pricing page on 2 Dec 2026. Cache-write figures are
# the 5-minute rate, which is the only one this project uses.
#
# Deliberately short. Adding a model here means looking its prices up
# rather than guessing them, and until someone does, switching to one
# fails loudly in assert_within_budget() instead of quietly disabling the
# ceiling. The error names this file, the variable, the pricing page and
# the models that are priced, so a reviewer who swaps the model is told
# what to do rather than left guessing -- which is why no speculative
# rows are kept here for models this project does not run.
PRICING: dict[str, tuple[Rate, ...]] = {
    "claude-haiku-5-5": (
        _rate(100_000, "0.10", "0.50", "0.01", "0.125"),
        _rate(float("inf"), "0.50", "2.50", "0.05", "0.625"),
    ),
    "claude-haiku-4-5": (
        _rate(float("inf"), "1.00", "5.00", "0.10", "1.25"),
    ),
}


def rate_for(model: str, prompt_tokens: int) -> Rate:
    """The price row that applies to a prompt of this size."""
    rows = PRICING.get(model)
    if not rows:
        raise UnknownModelPricing(
            f"No prices recorded for {model!r}. Add its row to "
            f"copilot/agent/budget.py PRICING, from "
            f"https://platform.claude.com/docs/en/about-claude/pricing. "
            f"Priced models: {', '.join(sorted(PRICING))}."
        )
    for row in rows:
        if prompt_tokens <= row.prompt_ceiling:
            return row
    return rows[-1]


def cost_usd(model: str, input_tokens: int, output_tokens: int,
             cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> Decimal:
    """What one call cost, in dollars.

    **`input_tokens` is the whole prompt, cache included.** That is the
    convention LangChain normalises every provider to, and it is the
    opposite of the raw Anthropic field of the same name -- see
    `usage_from` below, which is where the number comes from. So the
    tokens billed at the full input rate are what is left after the
    cached ones are taken out, and the cached ones are charged once, at
    their own rate. Charging `input_tokens` in full *and* adding
    `cache_read_tokens` on top bills the cached prefix twice, once at ten
    times its real price; this function did exactly that until the
    double count was measured against a real run.

    Clamped at zero rather than trusted: the subtraction only makes sense
    while the caller honours the convention above, and a negative price is
    a worse failure than a slightly wrong one.

    Thinking tokens are not a separate category: Anthropic counts them in
    `output_tokens`, which is why `effort` is set low in llm.py -- thinking
    is billed at the output rate, five times the input rate on Haiku.
    """
    fresh_tokens = max(input_tokens - cache_read_tokens - cache_write_tokens, 0)
    # The rate card is chosen by the whole prompt, cache reads and writes
    # included, which `input_tokens` already is.
    row = rate_for(model, input_tokens)
    return (
        Decimal(fresh_tokens) * row.input_usd
        + Decimal(output_tokens) * row.output_usd
        + Decimal(cache_read_tokens) * row.cache_read_usd
        + Decimal(cache_write_tokens) * row.cache_write_usd
    ) / MILLION


def spend_to_date() -> Decimal:
    """Everything this installation has spent on the model, ever."""
    return ModelCall.objects.aggregate(t=Sum("cost_usd"))["t"] or Decimal("0")


def ceiling() -> Decimal:
    return Decimal(settings.MAX_SPEND_USD)


def remaining() -> Decimal:
    return ceiling() - spend_to_date()


def assert_within_budget(model: str) -> None:
    """Refuse to make a call that the ceiling does not allow.

    Also the point where an unpriced model is caught. Checking it here
    rather than after the call means a misconfigured model never spends
    anything at all.
    """
    rate_for(model, 0)

    spent = spend_to_date()
    limit = ceiling()
    if spent >= limit:
        raise BudgetExceeded(
            f"Spending ceiling reached: ${spent:.6f} of ${limit:.6f} used. "
            f"Raise MAX_SPEND_USD in .env to continue, or run "
            f"`python manage.py spend --reset` to clear the record."
        )


def usage_from(message) -> dict[str, int]:
    """Pull token counts out of a LangChain response.

    langchain-core normalises every provider's usage into
    `usage_metadata`, with cache numbers nested under
    `input_token_details`.

    **The `input_tokens` here is the whole prompt.** The raw Anthropic
    field of that name excludes cached tokens -- "tokens after the last
    cache breakpoint" -- but langchain-anthropic adds the cache reads and
    writes back before handing it over, so what arrives is the total.
    Two different numbers wear the same name, and the one in this dict is
    the inclusive one. `cost_usd` above depends on that.

    Cache writes need both keys. Anthropic reports them twice: once as
    `cache_creation_input_tokens`, and once split by cache lifetime into
    `ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`. When the
    split is present langchain-anthropic zeroes the combined key so the
    two are not added together, so reading only `cache_creation` recorded
    every write as zero -- which is what it did until a run with 93 cache
    hits and not one recorded write gave it away.

    Returns zeros rather than raising when a response carries no usage at
    all -- a mocked model in a test, for instance. A zero-cost row is
    still recorded, because the call happening is itself worth knowing.
    """
    usage = getattr(message, "usage_metadata", None) or {}
    details = usage.get("input_token_details") or {}

    by_ttl = (int(details.get("ephemeral_5m_input_tokens") or 0)
              + int(details.get("ephemeral_1h_input_tokens") or 0))

    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cache_read_tokens": int(details.get("cache_read") or 0),
        "cache_write_tokens": by_ttl or int(details.get("cache_creation") or 0),
    }


def record(model: str, message, conversation_id=None) -> ModelCall:
    """Write down what a call cost. Called after every model call."""
    tokens = usage_from(message)
    return ModelCall.objects.create(
        conversation_id=conversation_id,
        model=model,
        cost_usd=cost_usd(model, **tokens),
        **tokens,
    )
