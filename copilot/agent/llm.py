"""The only place in the project where a model provider is named.

The graph asks for "a model with these tools bound" and gets one. It does
not know which company's model it is, which keeps the swap to Gemini --
plausible here, because a free Google key would leave the Anthropic credit
untouched -- a change to this file and one environment variable rather
than a change to the agent.

Provider-specific parameters stay inside this file for the same reason.
`output_config` is Anthropic's; Gemini has no equivalent and must not need
one.
"""

from django.conf import settings


class LLMNotConfigured(RuntimeError):
    """No API key for the configured provider."""


def get_llm(tools):
    """A chat model with `tools` bound to it, ready for the graph.

    Two Anthropic details worth knowing, both of them traps:

    **No `temperature`.** Haiku 5.5 runs adaptive thinking unless a
    request says otherwise, and with thinking on, a non-default sampling
    parameter is rejected with a 400. `temperature=0` -- the obvious thing
    to write, and what every older example does -- would break every
    request. Determinism here comes from the tools computing the numbers
    in SQL, not from pinning the sampler.

    **`effort`, not `budget_tokens`.** The older way of capping thinking
    returns a 400 on this model. Effort lives inside `output_config`.
    """
    provider = settings.LLM_PROVIDER.lower()

    if provider == "gemini":
        # Imported here, not at module scope: the package is not in
        # requirements.txt, so an unused branch must not break startup.
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not settings.GOOGLE_API_KEY:
            raise LLMNotConfigured(
                "LLM_PROVIDER=gemini but GOOGLE_API_KEY is empty. "
                "Add it to .env."
            )
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0,
        ).bind_tools(tools)

    if provider != "anthropic":
        raise LLMNotConfigured(
            f"Unknown LLM_PROVIDER {settings.LLM_PROVIDER!r}. "
            f"Supported: anthropic, gemini."
        )

    from langchain_anthropic import ChatAnthropic

    if not settings.ANTHROPIC_API_KEY:
        raise LLMNotConfigured(
            "ANTHROPIC_API_KEY is empty. Add it to .env -- the chat "
            "endpoint is the only part of this project that needs it."
        )

    return ChatAnthropic(
        model=settings.ANTHROPIC_MODEL,
        api_key=settings.ANTHROPIC_API_KEY,
        max_tokens=settings.LLM_MAX_TOKENS,
        output_config={"effort": settings.LLM_EFFORT},
    ).bind_tools(tools)
