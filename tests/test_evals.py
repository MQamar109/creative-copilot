"""Tests for the eval harness itself.

An eval suite is code, and code that grades other code is worth testing
more than most: a metric that silently scores everything 1.0 is worse
than no metric at all, because it reports success. Nothing here calls a
model or touches the database.
"""

import os

import pytest

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

# deepeval is in requirements-eval.txt, not requirements.txt, so it is not
# in the Docker image -- it pins click<8.4.0 while huggingface-hub pins
# click>=8.4.2, and the embedding model matters more to the running app
# than the eval harness does.
#
# Skipped rather than imported, because a bare import here fails
# *collection*, which aborts the entire run: `pytest` in the container
# exited on an ImportError having executed no tests at all. A reviewer's
# first command must not do that. With the skip it reports 200 passed and
# 19 skipped, which is the truth.
pytest.importorskip(
    "deepeval",
    reason="pip install -r requirements-eval.txt to run the eval harness tests",
)

from deepeval.test_case import LLMTestCase  # noqa: E402

from copilot.agent.tools.ads import ADS_TOOLS  # noqa: E402
from evals.dataset import CONVERSATION_CHAINS, DATASET, by_id  # noqa: E402
from evals.metrics import (CitationHonest, FactsPresent,  # noqa: E402
                           NothingInvented, NoJudge)

DOCUMENT_TOOLS = {"search_documents", "read_document"}
TOOL_NAMES = {t.name for t in ADS_TOOLS} | DOCUMENT_TOOLS


def case(answer: str, sources=None) -> LLMTestCase:
    return LLMTestCase(input="q", actual_output=answer,
                       retrieval_context=sources)


# --- the dataset ------------------------------------------------------

def test_question_ids_are_unique():
    ids = [q.id for q in DATASET]
    assert len(ids) == len(set(ids))


def test_every_expected_tool_exists():
    """A typo in `expected_tools` would fail every run for no reason.

    It would also fail in the most confusing way possible: the agent
    behaving correctly while the eval insists it called the wrong tool.
    """
    for question in DATASET:
        for name in [*question.expected_tools, *question.expected_tools_alt]:
            assert name in TOOL_NAMES, f"{question.id} expects unknown {name}"


def test_an_alternative_route_is_a_different_route():
    """A second tool set that equals the first is a copy-paste slip, and
    it would read as deliberate in a file full of deliberate choices."""
    for question in DATASET:
        if question.expected_tools_alt:
            assert question.expected_tools_alt != question.expected_tools, \
                f"{question.id} lists the same tools twice"


def test_every_question_explains_itself():
    for question in DATASET:
        assert question.why.strip(), f"{question.id} has no rationale"


def test_chains_reference_real_questions():
    for chain in CONVERSATION_CHAINS:
        for question_id in chain:
            by_id(question_id)


def test_every_turn_shape_is_covered():
    """The set must exercise every path the graph can take.

    Without this, dropping the no-tool or the both-sources case during a
    tidy-up would leave a suite that still passes while no longer testing
    the thing the design exists for.

    Classified against the set of document tools rather than the one
    name, because `read_document` arriving made the old spelling wrong in
    a way that still passed: a question expecting only `read_document`
    counted as "ads only", so the ads-only shape could have been covered
    by a question about the brand guide and nothing would have said so.
    """
    expected = [set(q.expected_tools) for q in DATASET]
    shapes = {
        "no tool": any(not tools for tools in expected),
        "ads only": any(tools and not (tools & DOCUMENT_TOOLS)
                        for tools in expected),
        "documents only": any(tools and tools <= DOCUMENT_TOOLS
                              for tools in expected),
        "both": any((tools & DOCUMENT_TOOLS) and (tools - DOCUMENT_TOOLS)
                    for tools in expected),
        # The whole-document path is a different mechanism from search,
        # not a variation on it, and the question it exists for is the
        # brief's first one. A set that lost this case would look fine.
        "reads a document whole": any("read_document" in tools
                                      for tools in expected),
    }
    assert all(shapes.values()), f"not covered: {[k for k, v in shapes.items() if not v]}"


# --- FactsPresent -----------------------------------------------------

def test_facts_present_scores_a_fraction():
    metric = FactsPresent(["ad_027", "ad_020", "ad_003"])
    assert metric.measure(case("ad_027 and ad_020 did well")) == pytest.approx(2 / 3)
    assert "ad_003" in metric.reason


def test_facts_present_ignores_thousands_separators():
    """2,810,905.76 and 2810905.76 are the same number.

    The tool returns one and the model writes the other, and an eval that
    called that a failure would be ignored within a day.
    """
    assert FactsPresent(["2810905.76"]).measure(
        case("total spend was 2,810,905.76")) == 1.0
    assert FactsPresent(["2,810,905"]).measure(
        case("total spend was 2810905.76")) == 1.0


def test_facts_present_accepts_either_spelling_of_a_fact():
    """`|` means "any of these is the same fact".

    Added after the metric failed a correct answer: asked which ad had
    the lowest cost per purchase, the agent replied "Linen Abaya Video v1
    at PKR 130.18" -- right ad, right figure -- and scored 0.5 for not
    printing "ad_026" as well.
    """
    metric = FactsPresent(["ad_026|Linen Abaya", "130.18"])

    assert metric.measure(case("Linen Abaya Video v1 at PKR 130.18")) == 1.0
    assert metric.measure(case("ad_026 cost PKR 130.18 per purchase")) == 1.0


def test_facts_present_still_fails_when_no_spelling_appears():
    """The loosening must not become a free pass."""
    metric = FactsPresent(["ad_026|Linen Abaya"])

    assert metric.measure(case("your cheapest ad was the scarf")) == 0.0
    assert "ad_026|Linen Abaya" in metric.reason


def test_facts_present_is_case_insensitive():
    assert FactsPresent(["New Arrivals Launch"]).measure(
        case("the new arrivals launch campaign")) == 1.0


def test_facts_present_with_nothing_required_passes():
    metric = FactsPresent([])
    assert metric.measure(case("anything at all")) == 1.0
    assert metric.is_successful()


# --- NothingInvented --------------------------------------------------

def test_nothing_invented_is_binary():
    metric = NothingInvented(["section 9", "maximum discount"])
    assert metric.measure(case("the guide does not cover discounts")) == 1.0
    assert metric.measure(case("Section 9 sets a maximum discount")) == 0.0
    assert "section 9" in metric.reason


def test_one_invention_is_enough_to_fail():
    """A partially invented rule is not a partially good answer."""
    metric = NothingInvented(["section 9", "maximum discount"])
    assert metric.measure(case("per Section 9 we avoid superlatives")) == 0.0


# --- CitationHonest ---------------------------------------------------

def test_citation_honest_accepts_a_real_citation():
    metric = CitationHonest(["brand-guide.pdf"])
    assert metric.measure(
        case("Superlatives are not allowed [brand-guide.pdf, p. 3].",
             sources=["brand-guide.pdf"])) == 1.0


def test_citation_honest_rejects_a_document_never_retrieved():
    """The check worth having: a confident citation of nothing.

    An invented filename reads as more authoritative than no citation at
    all, and a reader has no way to catch it.
    """
    metric = CitationHonest(["brand-guide.pdf"])
    assert metric.measure(
        case("See [tone-of-voice.pdf, p. 2] and [brand-guide.pdf, p. 3].",
             sources=["brand-guide.pdf"])) == 0.0
    assert "tone-of-voice.pdf" in metric.reason


def test_citation_honest_rejects_a_missing_citation():
    metric = CitationHonest(["brand-guide.pdf"])
    assert metric.measure(
        case("Superlatives are not allowed.", sources=["brand-guide.pdf"])) == 0.0
    assert "did not cite" in metric.reason


def test_citation_honest_accepts_a_source_retrieved_an_earlier_turn():
    """The conversation is the window, not the turn.

    The follow-up question in the eval set answers from the ads table and
    searches no documents, then cites the brand guide it read two turns
    before. That citation is honest, and the runner passes the whole
    thread's retrievals so it scores as such.
    """
    metric = CitationHonest([])
    assert metric.measure(
        case("ad_026 is lowest, but its hook breaks the rule "
             "[brand-guide.pdf, p. 2].",
             sources=["brand-guide.pdf"])) == 1.0


def test_citation_honest_ignores_markdown_links():
    """`[the guide](url)` is a link, not a source claim."""
    metric = CitationHonest([])
    assert metric.measure(
        case("Read [the guide](http://x) for more.", sources=[])) == 1.0


def test_citation_honest_passes_when_there_was_nothing_to_cite():
    metric = CitationHonest([])
    assert metric.measure(case("Your top ad is ad_027.", sources=None)) == 1.0
    assert "nothing cited" in metric.reason


# --- the judge that must never run ------------------------------------

def test_no_judge_raises_rather_than_calling_a_model():
    with pytest.raises(AssertionError, match="deterministic"):
        NoJudge().generate("anything")


def test_no_judge_names_itself_honestly():
    assert "no-judge" in NoJudge().get_model_name()
