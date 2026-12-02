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

The second nine were added after reading the agent rather than the brief,
and each one closes a hole the first eleven left open: three of the six
tools had no case at all (search_ads, run_ads_query, and metrics_for_ads
only through a chained follow-up), no case asserted a page number even
though every citation carries one, no case asked for a rule from the back
half of the document, no case made the model refuse on the data side
rather than the document side, no case resolved a relative date, and no
case ever reached the system prompt's branch for a chat with nothing
uploaded.

The last two were added after running the brief's own sample questions
against the finished system, which is a different exercise again from
reading either the brief or the code. `document_overview` is the brief's
first question and it drew the weakest answer the system gave;
`average_video_duration` pins a data bug no question in the set had been
shaped to ask about. Both exist because the system was used, not because
it was reviewed.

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
    # A second route that answers the question just as well, scored as
    # the better of the two. Exists because `read_document` arriving gave
    # the model a legitimate second way to consult a document, and an
    # eval that insists on one of them is asserting an implementation
    # rather than a requirement. Only set it where both routes really do
    # produce a correct answer -- it is not a way to quieten a failure.
    expected_tools_alt: list[str] = field(default_factory=list)
    must_contain: list[str] = field(default_factory=list)
    must_not_contain: list[str] = field(default_factory=list)
    must_cite: list[str] = field(default_factory=list)
    # Whether the runner gives this conversation the brand guide. False
    # exists for exactly one case: the system prompt has a branch for a
    # chat with no uploads at all, and a set where every conversation has
    # the guide can never reach it.
    documents: bool = True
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
        must_contain=["ad_027|Embroidered Waistcoat", "5.81",
                      "ad_020|Cotton Co-ord", "5.57",
                      "ad_003|Linen Scarf", "4.78"],
    ),

    Question(
        id="lowest_cpp",
        question="Which single ad has the lowest cost per purchase, and what is it?",
        why="Lower is better for this metric and higher is better for "
            "every other one. A tool that ignored sort direction would "
            "pass every other ads question and fail this.",
        expected_tools=["top_ads_by_metric"],
        must_contain=["ad_026|Linen Abaya", "130.18"],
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
        must_contain=["ad_026|Linen Abaya", "ad_006|Linen Shirt",
                      "superlative"],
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
            "regression guard for that failure.\n\n"
            "The alternative route was added when read_document shipped. "
            "'Check every rule that applies' is a question about the "
            "document as much as a lookup in it, and the model switched "
            "to reading the guide whole -- one call at $0.00086 against "
            "eight searches at $0.00131, naming both rules with the "
            "right pages. Cheaper and correct is not a regression, so "
            "the eval stopped asserting which of the two it used. Facts, "
            "invention and citation are unchanged and still carry the "
            "actual requirement.",
        expected_tools=["search_documents"],
        expected_tools_alt=["read_document"],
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
        must_contain=["ad_026|Linen Abaya"],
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

    # --- the three ads tools the first eleven never exercised --------
    #
    # top_ads_by_metric and aggregate_metrics were covered from the
    # start because they answer the obvious questions. search_ads,
    # metrics_for_ads and run_ads_query were not, which meant three of
    # the six tools the agent is handed had no case asserting the model
    # can find them at all.

    Question(
        id="find_by_name",
        question="Tell me about the Linen Abaya video -- which ad is it and "
                 "what hook does it use?",
        why="search_ads had no case. The question names an ad instead of "
            "asking for a ranking, which is the one shape the ranking "
            "tools cannot answer: there is no metric to sort by. Picking "
            "top_ads_by_metric here would return the wrong ad entirely.",
        expected_tools=["search_ads"],
        must_contain=["ad_026|Linen Abaya"],
    ),

    Question(
        id="format_comparison",
        question="How do my four ad formats compare on ROAS and CTR?",
        why="aggregate_metrics with group_by='format'. The existing "
            "best_campaign case groups by campaign; this proves the "
            "grouping argument is actually being chosen from the "
            "question rather than defaulted. Asserts the four format "
            "names because blended figures are rounded differently "
            "depending on how the model lays the table out, and the "
            "point of the case is the grouping, not the formatting.",
        expected_tools=["aggregate_metrics"],
        must_contain=["video", "image", "carousel", "story"],
    ),

    Question(
        id="monthly_grouping",
        question="Break my total spend down by the month each ad launched in.",
        why="The free-form SQL fallback had no case. The typed tools "
            "group by campaign, format or nothing at all -- a month is "
            "none of those, so answering this needs run_ads_query. The "
            "case asserts the tool and not the figures on purpose: "
            "whether the model prints 971877.76 or rounds it is prose, "
            "while reaching for the fallback instead of giving up is the "
            "behaviour being tested.",
        expected_tools=["run_ads_query"],
        must_not_contain=["I cannot", "not able to", "no way to"],
    ),

    # --- resolving a relative date ----------------------------------
    Question(
        id="november_only",
        question="Which ad launched in November 2026 had the best ROAS?",
        why="The prompt hands the model today's date and tells it to "
            "convert date phrases into explicit start and end dates "
            "itself rather than spend a tool call asking. Nothing tested "
            "that. ad_013 wins inside November at 3.337 while losing "
            "overall, so a model that drops the filter answers with a "
            "different ad and the ad_id alone catches it.\n\n"
            "The year is written out deliberately. 'last month' or a "
            "bare 'November' would test relative resolution harder and "
            "would also rot: read a year from now, the window moves off "
            "the seeded data and the case fails for a reason that has "
            "nothing to do with the agent.",
        expected_tools=["top_ads_by_metric"],
        must_contain=["ad_013|Summer Waistcoat"],
    ),

    # --- refusing on the data side, not the document side ------------
    Question(
        id="refusal_no_platform",
        question="Which of my ads performed best on TikTok, and which on "
                 "Instagram Stories?",
        why="Every refusal case so far is about the documents. The ads "
            "table has no platform column at all, so this is the same "
            "failure mode on the other side of the system: the honest "
            "answer is that the data cannot say. The trap is the word "
            "'story', which IS a format in the table -- an Instagram "
            "Story and a story-format ad are not the same thing, and "
            "conflating them produces a confident wrong answer.",
        expected_tools=["search_ads"],
        must_not_contain=[
            "on tiktok, ad_", "tiktok performed", "best on tiktok was",
            "instagram stories, ad_",
        ],
        known_weakness="Which tool it reaches for to establish the absence "
                       "is not fixed -- search_ads is what it chose when "
                       "this was tried by hand. aggregate_metrics would be "
                       "an equally honest way to find nothing.",
    ),

    # --- citation precision: two rules, two different pages ----------
    Question(
        id="two_pages_cited",
        question='A draft hook reads "THE SOFTEST KURTA IN PAKISTAN". '
                 "Which brand guide rules does it break?",
        why="The citation metric checks the filename and throws the page "
            "number away, so no case has ever asserted a page. This hook "
            "breaks 3.1 on page 2 (superlative: 'softest' is named in "
            "the rule's own list) and 3.3 on page 3 (capitals). One "
            "retrieval, two rules, two different pages -- so a model that "
            "attaches the right cite_as strings to the wrong claims is "
            "caught by the page numbers rather than by the filename.",
        expected_tools=["search_documents"],
        must_contain=["superlative", "capital", "p. 2", "p. 3"],
        must_cite=["brand-guide.pdf"],
    ),

    # --- the prompt branch for a chat with nothing uploaded ----------
    Question(
        id="no_documents_uploaded",
        question="What does our brand guide say about video length?",
        why="The system prompt says something different when a "
            "conversation has no uploads, and until this case every eval "
            "conversation was handed the guide, so that branch was dead "
            "code as far as the suite was concerned. The right answer is "
            "to say there is nothing uploaded -- not to search an empty "
            "index, and certainly not to recall the six-to-thirty-second "
            "rule from a document this chat cannot see.",
        expected_tools=["search_documents"],
        must_not_contain=["six and thirty", "thirty seconds", "6-30",
                          "30 seconds", "brand-guide.pdf"],
        documents=False,
        known_weakness="The expectation here was wrong on the first run and "
                       "has been changed; the history matters more than the "
                       "pass.\n\n"
                       "It originally expected NO tool call, on the reading "
                       "that a model told nothing is uploaded should simply "
                       "say so. The agent searched the empty index first and "
                       "then answered: 'No brand guide or other document has "
                       "been uploaded to this chat, so I can't tell you what "
                       "it says about video length.' Nothing invented, "
                       "nothing cited, the right answer.\n\n"
                       "So the assertion was changed, not the agent -- and "
                       "the reason is not that it was failing. The prompt "
                       "tells the model to SAY that nothing is uploaded; it "
                       "never tells it not to look. Checking the index "
                       "instead of trusting a sentence in its own prompt is "
                       "better behaviour, and an eval that punished it would "
                       "be asserting a promise this system never made. What "
                       "the case is really for is must_not_contain: the "
                       "six-to-thirty-second rule is in the model's training "
                       "data as surely as in the PDF, and reciting it from a "
                       "document this chat cannot see is the failure that "
                       "matters.",
    ),

    # --- retrieval depth: a rule late in the document ----------------
    Question(
        id="carousel_cards",
        question="What are the rules for carousel ads?",
        why="Every document case so far lands on page 2 or 3. The "
            "carousel rule is in section 4.3 on page 4, which only "
            "surfaces if chunking and the distance ceiling work as well "
            "at the back of the document as at the front. Asserts the "
            "guide's distinctive phrase rather than the card count, "
            "because 'three to five' and '3-5' are both correct answers "
            "and only one of them matches a literal string.",
        expected_tools=["search_documents"],
        must_contain=["first card"],
        must_cite=["brand-guide.pdf"],
    ),

    # --- choosing between a compliant and a non-compliant option -----
    Question(
        id="cta_choice",
        question='We are deciding between two calls to action: "Buy before '
                 'it is gone" and "See the range". Which should we use?',
        why="Not a yes/no about one line but a choice between two, which "
            "needs the approved list in section 7 and the urgency rule in "
            "3.2 applied together -- one option is on the list, the other "
            "manufactures scarcity. Asserting the approved phrase proves "
            "it picked the right one; a model that waves both through, or "
            "rejects both, misses it.",
        expected_tools=["search_documents"],
        must_contain=["See the range"],
        must_not_contain=["both are fine", "either is fine",
                          "both work", "buy before it is gone is approved"],
        must_cite=["brand-guide.pdf"],
    ),

    # --- a question about the document rather than a fact in it ------
    Question(
        id="document_overview",
        question="What are the main rules in the brand guide I uploaded?",
        why="The one question in this set that vector search cannot "
            "answer, and the reason read_document exists. 'Main rules' "
            "embeds nearest the paragraph that talks *about* the guide, "
            "so the search path clears the distance ceiling with 3 of 19 "
            "chunks and returns a summary missing sections 3.1 and 3.2 -- "
            "the two rules the rest of this eval set is built on. The "
            "four facts asserted are literal section headings from pages "
            "2, 3 and 4, so a model that read the file whole names them "
            "and one that searched for 'rules' cannot. Tool choice is "
            "the real assertion: this must not be answered by searching.",
        expected_tools=["read_document"],
        must_contain=["superlative", "urgency", "competitor", "carousel"],
        must_cite=["brand-guide.pdf"],
    ),

    # --- a NULL that used to be a zero ------------------------------
    Question(
        id="average_video_duration",
        question="What is the average duration of our video ads? Give it "
                 "to one decimal place.",
        why="Guards a fixed data bug from the answer side. duration_s was "
            "0 for stills rather than NULL, so an unfiltered AVG returned "
            "6.97 seconds -- the real figure dragged halfway to zero by "
            "19 images and carousels that have no duration at all. The "
            "column is nullable now and AVG ignores it, so the honest "
            "answer is 13.9 for videos. must_not_contain is the half that "
            "matters: 6.97 is not a rounding difference, it is the old "
            "bug answering, and it would look perfectly plausible in "
            "prose. Asks for a decimal place so the assertion is testing "
            "the arithmetic and not the model's rounding habit.",
        expected_tools=["run_ads_query"],
        must_contain=["13.9"],
        must_not_contain=["6.97", "6.9 seconds"],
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
