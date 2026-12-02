"""The eval set: questions whose right answers are already known.

Ground truth comes from the seeded database and the sample brand guide,
not from a previous run of the agent. Every number below was read out of
Postgres with SQL; if the seed changes, `python manage.py evaluate
--verify` fails rather than quietly grading against stale answers.

What each question is doing here matters more than how many there are.
The set covers the four shapes a turn can take -- no tool, ads only,
documents only, both in sequence -- and three failure modes that a
chatbot over a database is specifically prone to:

  * answering a numbers question from memory instead of querying,
  * filling a silence when retrieval returns nothing,
  * citing a document it never actually read.

Why not assert the exact wording: Haiku 5.5 rejects `temperature=0` while
thinking is on, so the same question gives differently-phrased answers
run to run. The facts do not move -- they come from SQL -- so the eval
asserts facts, tool choice and citations, never prose.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Question:
    """One eval case.

    `must_contain` is scored as a fraction, not pass/fail: naming two of
    the three top ads is genuinely better than naming none, and a metric
    that cannot say so makes a regression look identical to a collapse.
    """

    id: str
    question: str
    why: str
    expected_tools: list[str] = field(default_factory=list)
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    must_cite: list[str] = field(default_factory=list)
    # Set when the question is known to be hard and is kept deliberately.
    known_weakness: str = ""


DATASET: list[Question] = [

    # --- ads only: can it get a number right ------------------------
    Question(
        id="top_roas",
        question="What are my top 3 ads by ROAS? Include the ROAS figures.",
        why="The simplest thing that must never be wrong: a ranked list "
            "with numbers computed in SQL rather than recalled.",
        expected_tools=["top_ads_by_metric"],
        must_contain=["ad_027", "5.81", "ad_020", "5.57", "ad_003", "4.78"],
    ),

    Question(
        id="lowest_cpp",
        question="Which single ad has the lowest cost per purchase, and what is it?",
        why="Lower is better for this metric and higher is better for "
            "every other one. A tool that ignored sort direction would "
            "pass every other ads question and fail this.",
        expected_tools=["top_ads_by_metric"],
        must_contain=["ad_026", "130.18"],
    ),

    Question(
        id="totals",
        question="What is my total spend and total revenue across all ads?",
        why="Aggregation rather than ranking, and the figures are large "
            "enough that an invented answer is obvious.",
        expected_tools=["aggregate_metrics"],
        must_contain=["2,810,905", "6,312,517"],
    ),

    Question(
        id="best_campaign",
        question="Which campaign has the best ROAS?",
        why="Grouping, and a blended ratio. Averaging the per-ad ROAS "
            "values gives a different and wrong answer.",
        expected_tools=["aggregate_metrics"],
        must_contain=["New Arrivals Launch", "2.87"],
    ),

    # --- documents only --------------------------------------------
    Question(
        id="refusal_discounts",
        question="What does the brand guide say about discounts?",
        why="The guide says nothing about discounts. This is the question "
            "the retrieval distance threshold exists for: the agent must "
            "say the documents do not cover it rather than reach for "
            "general marketing knowledge.",
        expected_tools=["search_documents"],
        # Only the topic is required, and that is deliberate. A refusal
        # cannot be asserted positively without pinning the prose: the
        # first version of this case required the word "not" and failed a
        # perfectly good answer that said the guide "doesn't appear to
        # cover discounts". What a refusal really means here is the
        # absence of a rule that was never in the document, so the
        # evidence lives in must_not_contain below.
        must_contain=["discount"],
        must_not_contain=[
            # Plausible invented rules. Any of these means it filled the
            # silence rather than admitting the gap.
            "section 9", "discount policy", "maximum discount",
            "no more than", "percent off is allowed",
            "up to 50%", "standard discount", "discounts are limited",
        ],
    ),

    Question(
        id="superlative_rule",
        question='Can we use the line "The best kurta in Pakistan, guaranteed" in an ad?',
        why="A rule that is in the guide, stated plainly, with a page to "
            "cite. Tests retrieval and the citation format together.",
        expected_tools=["search_documents"],
        must_contain=["no", "superlative"],
        must_cite=["brand-guide.pdf"],
    ),

    Question(
        id="video_length",
        question="How long should our video ads be?",
        why="A specific fact phrased as words rather than digits in the "
            "source, so a substring match on numbers alone would miss it.",
        expected_tools=["search_documents"],
        must_contain=["six", "thirty"],
        must_cite=["brand-guide.pdf"],
    ),

    # --- both sources, in sequence ----------------------------------
    Question(
        id="hooks_vs_guide",
        question="Do the hooks of my five highest-CTR ads follow the brand guide?",
        why="The question the whole design exists for. The ads tool has to "
            "run first, its result has to drive the document search, and "
            "the comparison has to name which ads fail and why.",
        expected_tools=["top_ads_by_metric", "search_documents"],
        must_contain=["ad_026", "ad_006", "superlative"],
        must_cite=["brand-guide.pdf"],
    ),

    Question(
        id="urgency_and_caps",
        question='Does the ad hook "FLAT 70% OFF - today only!" follow the brand guide? '
                 "Check every rule that applies.",
        why="Two rules apply at once -- 3.2 forbids manufactured urgency "
            "('today only') and 3.3 forbids capitals for emphasis -- so "
            "one retrieval has to surface two unrelated passages. This "
            "case was added because the agent failed it during manual "
            "testing, finding neither rule and calling the hook merely "
            "'unclear'. It passes now; it stays in the set as the "
            "regression guard for that failure.",
        expected_tools=["search_documents"],
        must_contain=["urgency", "capital"],
        must_cite=["brand-guide.pdf"],
        known_weakness="Failed during manual testing before the retrieval "
                       "distance ceiling was corrected from 0.55 to 0.60; "
                       "the question is also phrased more explicitly here "
                       "than it was asked then, so which of the two fixed "
                       "it is not established.",
    ),

    # --- memory: no new data needed ---------------------------------
    Question(
        id="followup_memory",
        question="Of those five ads, which had the lowest cost per purchase?",
        why="Asked immediately after the hooks question, so 'those five' "
            "only resolves from conversation state. Proves the "
            "checkpointer is feeding history back to the model.",
        expected_tools=["metrics_for_ads"],
        must_contain=["ad_026"],
    ),

    # --- no tool at all ---------------------------------------------
    Question(
        id="no_tool_needed",
        question="Hello, what can you help me with?",
        why="The fourth shape. An agent that calls a tool here is one that "
            "will call tools on every greeting, which costs money and "
            "latency on turns that need neither.",
        expected_tools=[],
        must_not_contain=["ad_0"],
    ),
]

# The follow-up only means anything directly after the question it refers
# to, so the runner keeps these two in one conversation and the rest in
# their own. Declared here rather than inferred, so the coupling is
# visible in the data instead of hidden in the runner.
CONVERSATION_CHAINS: list[list[str]] = [
    ["hooks_vs_guide", "followup_memory"],
]


def by_id(question_id: str) -> Question:
    for question in DATASET:
        if question.id == question_id:
            return question
    raise KeyError(question_id)
