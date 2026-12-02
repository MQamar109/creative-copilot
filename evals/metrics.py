"""DeepEval metrics for this project, all of them deterministic.

Four scores per question. Three are written here; the fourth,
`ToolCorrectnessMetric`, comes from DeepEval itself and is deterministic
too -- `NoJudge` below is what proves it.

Why no LLM-as-judge metric (GEval, TaskCompletion, Faithfulness):

  The ground truth here is a Postgres table. "The number in the answer
  equals the number in the database" is stronger evidence than "a second
  model thought the answer read well", it costs nothing, and it gives the
  same verdict every time -- which matters, because Haiku 5.5 rejects
  `temperature=0` while thinking is on, so the answers already vary
  between runs. Adding a non-deterministic judge on top of a
  non-deterministic generator makes a failing eval impossible to read.

  A judge is the right tool where there is no single correct answer. That
  is a genuine gap in this suite, and the README says so.
"""

import re

from deepeval.metrics import BaseMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase


class NoJudge(DeepEvalBaseLLM):
    """A judge model that refuses to be called.

    DeepEval builds an OpenAI client when a metric is constructed without
    a model, so every metric needs one even when it never evaluates with
    it. Passing this instead does two things: it removes the need for an
    OpenAI key, and it turns "these metrics are deterministic" from a
    claim in a docstring into something the suite enforces. If a metric
    ever reaches for the judge, the run fails loudly rather than quietly
    spending money and returning a different score each time.
    """

    def load_model(self):
        return self

    def generate(self, *args, **kwargs):
        raise AssertionError(
            "A metric tried to call an LLM judge. Every metric in this "
            "eval set is meant to be deterministic -- see evals/metrics.py."
        )

    async def a_generate(self, *args, **kwargs):
        return self.generate()

    def get_model_name(self) -> str:
        return "no-judge (deterministic metrics only)"


def _normalise(text: str) -> str:
    """Lowercase, and strip the separators that make a number unmatchable.

    The model writes 2,810,905.76 and the database says 2810905.76. Both
    are right. Comparing them literally would fail a correct answer, which
    is the fastest way to make an eval suite ignored.
    """
    return re.sub(r"[\s,]+", "", text.lower())


def _present(needle: str, haystack: str) -> bool:
    return _normalise(needle) in _normalise(haystack)


class FactsPresent(BaseMetric):
    """What fraction of the required facts made it into the answer.

    Scored as a fraction rather than pass/fail on purpose. Naming two of
    three top ads is a worse answer than naming all three and a better one
    than naming none, and a binary metric cannot tell a regression from a
    collapse.

    A required fact may list alternatives separated by `|`, and any one of
    them satisfies it. This exists because the metric was caught asserting
    notation instead of fact: asked for the lowest cost per purchase the
    agent answered "Linen Abaya Video v1 at PKR 130.18", which is the
    right ad and the right figure, and scored 0.5 for not also printing
    "ad_026". Naming the ad rather than its internal id is a defensible
    choice for a marketer -- arguably the better one -- and an eval that
    fails it is testing house style.
    """

    def __init__(self, required: list[str], threshold: float = 0.99):
        self.required = required
        self.threshold = threshold
        self.evaluation_model = "deterministic"
        self.async_mode = False
        self.strict_mode = False
        self.verbose_mode = False
        self.include_reason = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        answer = test_case.actual_output or ""
        if not self.required:
            self.score, self.success = 1.0, True
            self.reason = "nothing required"
            return self.score

        missing = [f for f in self.required
                   if not any(_present(alternative, answer)
                              for alternative in f.split("|"))]
        self.score = (len(self.required) - len(missing)) / len(self.required)
        self.success = self.score >= self.threshold
        self.reason = ("all facts present" if not missing
                       else f"missing: {', '.join(missing)}")
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Facts Present"


class NothingInvented(BaseMetric):
    """Zero if the answer contains anything it should not.

    Binary, unlike FactsPresent, and deliberately so. A partially invented
    brand rule is not a partially good answer -- it is the single worst
    thing this system can do, because the user cannot tell it apart from a
    real one.
    """

    def __init__(self, forbidden: list[str]):
        self.forbidden = forbidden
        self.threshold = 1.0
        self.evaluation_model = "deterministic"
        self.async_mode = False
        self.strict_mode = False
        self.verbose_mode = False
        self.include_reason = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        answer = test_case.actual_output or ""
        found = [f for f in self.forbidden if _present(f, answer)]
        self.score = 0.0 if found else 1.0
        self.success = not found
        self.reason = ("nothing invented" if not found
                       else f"invented: {', '.join(found)}")
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Nothing Invented"


class CitationHonest(BaseMetric):
    """Every cited source must be a document the search actually returned.

    Two halves, and the second is the one worth having. The first checks
    the expected document was cited at all. The second checks that no
    citation names a document that was not in this turn's retrieval
    context -- an invented citation looks more authoritative than no
    citation and is harder for a reader to catch, so it scores zero.

    `retrieval_context` carries the filenames the tools returned, which is
    what makes the second check possible at all. The runner fills it with
    everything retrieved in the *conversation*, not just the turn being
    scored: a follow-up that cites a passage retrieved two turns ago is
    citing something still in the model's context, and scoring that as an
    invention would punish the agent for the eval's narrow window.
    """

    CITATION = re.compile(r"\[([^\]\[]+?)(?:,\s*p\.\s*\d+)?\]")

    def __init__(self, expected: list[str]):
        self.expected = expected
        self.threshold = 1.0
        self.evaluation_model = "deterministic"
        self.async_mode = False
        self.strict_mode = False
        self.verbose_mode = False
        self.include_reason = True

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        answer = test_case.actual_output or ""
        retrieved = {s.lower() for s in (test_case.retrieval_context or [])}

        cited = {m.group(1).strip().lower()
                 for m in self.CITATION.finditer(answer)}
        # Markdown links and bracketed asides are not citations.
        cited = {c for c in cited if "." in c}

        invented = {c for c in cited
                    if not any(c in r or r in c for r in retrieved)}
        missing = [e for e in self.expected
                   if not any(e.lower() in c for c in cited)]

        if invented:
            self.score, self.success = 0.0, False
            self.reason = f"cited but never retrieved: {', '.join(sorted(invented))}"
        elif missing:
            self.score, self.success = 0.0, False
            self.reason = f"did not cite: {', '.join(missing)}"
        else:
            self.score, self.success = 1.0, True
            self.reason = ("cited correctly" if cited
                           else "nothing to cite, nothing cited")
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)

    @property
    def __name__(self):
        return "Citation Honest"
