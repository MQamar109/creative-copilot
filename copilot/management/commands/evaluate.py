"""Run the eval set and report per-question and aggregate scores.

    python manage.py evaluate              run everything
    python manage.py evaluate --verify     check ground truth, spend nothing
    python manage.py evaluate --only top_roas lowest_cpp

Every question is scored by four deterministic metrics -- DeepEval's
ToolCorrectness plus three written for this project. No LLM judge: see
evals/metrics.py for why that is a decision rather than a shortcut.

The budget ceiling is checked before every question, not only inside the
agent. A run that would cross MAX_SPEND_USD stops and reports what it
managed, rather than failing halfway through with a 503 and leaving the
scores meaningless.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

# Must be set before deepeval is imported: nothing about this project's
# eval run belongs on someone else's server.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import ToolCorrectnessMetric  # noqa: E402
from deepeval.test_case import LLMTestCase, ToolCall  # noqa: E402
from django.conf import settings  # noqa: E402
from django.core.management.base import BaseCommand  # noqa: E402
from django.db import connection  # noqa: E402

from copilot.agent import budget  # noqa: E402
from copilot.agent.graph import run_turn  # noqa: E402
from copilot.ingest.pipeline import hash_bytes, ingest_document  # noqa: E402
from copilot.models import Conversation, Document  # noqa: E402
from evals.dataset import CONVERSATION_CHAINS, DATASET, Question  # noqa: E402
from evals.metrics import (CitationHonest, FactsPresent,  # noqa: E402
                           NothingInvented, NoJudge)

GUIDE = Path("samples/brand-guide.pdf")

# Bars set before the run, not after seeing the scores. Tool choice and
# invention are absolutes: calling the wrong tool is a bug, and an
# invented brand rule is the worst thing this system can produce.
BARS = {
    "tool_choice": 1.00,
    "facts": 0.90,
    "no_invention": 1.00,
    "citation": 0.90,
}


class Command(BaseCommand):
    help = "Evaluate the agent against the questions in evals/dataset.py."

    def add_arguments(self, parser):
        parser.add_argument("--verify", action="store_true",
                            help="Check the ground truth against the "
                                 "database and exit. Costs nothing.")
        parser.add_argument("--only", nargs="*", default=None,
                            help="Run only these question ids.")
        parser.add_argument("--out", default="evals/results",
                            help="Where to write the results JSON.")

    # --- ground truth --------------------------------------------------

    def handle_verify(self) -> int:
        """Re-derive the expected numbers from the database.

        The dataset is only worth anything if its answers are still the
        right ones. Re-seeding with a different random seed, or changing
        the metric SQL, would otherwise leave the eval grading against
        numbers nobody checked.
        """
        checks = [
            ("top_roas", "ad_027",
             "SELECT ad_id FROM ads ORDER BY revenue/NULLIF(spend,0) DESC LIMIT 1"),
            ("lowest_cpp", "ad_026",
             "SELECT ad_id FROM ads WHERE purchases>0 "
             "ORDER BY spend/NULLIF(purchases,0) ASC LIMIT 1"),
            ("best_campaign", "New Arrivals Launch",
             "SELECT campaign FROM ads GROUP BY campaign "
             "ORDER BY SUM(revenue)/NULLIF(SUM(spend),0) DESC LIMIT 1"),
            # The date-filtered case. Checked here because it is the most
            # fragile answer in the set: it depends not only on the seed
            # but on which rows fall inside one month, so a reseed can
            # move it without moving any of the totals above.
            ("november_only", "ad_013",
             "SELECT ad_id FROM ads "
             "WHERE launched_on BETWEEN '2026-11-01' AND '2026-11-30' "
             "ORDER BY revenue/NULLIF(spend,0) DESC LIMIT 1"),
            ("find_by_name", "ad_026",
             "SELECT ad_id FROM ads WHERE ad_name ILIKE '%Linen Abaya%' "
             "AND format = 'video' LIMIT 1"),
        ]
        failures = 0
        with connection.cursor() as cur:
            for name, expected, sql in checks:
                cur.execute(sql)
                actual = str(cur.fetchone()[0])
                ok = actual == expected
                failures += not ok
                mark = self.style.SUCCESS("ok") if ok else self.style.ERROR("STALE")
                self.stdout.write(f"  {mark:22} {name}: expected {expected!r}, "
                                  f"database says {actual!r}")

            # `must_contain` may accept an ad by its id or by its name
            # ("ad_026|Linen Abaya"). A name that does not belong to that
            # id is dead weight: the alternative silently never matches
            # and the case quietly goes back to demanding the id. Caught
            # here rather than in the unit tests because only the
            # database knows what an ad is called -- and it caught a name
            # written from memory on the first run.
            for question in DATASET:
                for fact in question.must_contain:
                    if "|" not in fact or not fact.startswith("ad_"):
                        continue
                    ad_id, name = fact.split("|", 1)
                    cur.execute("SELECT ad_name FROM ads WHERE ad_id = %s",
                                [ad_id])
                    row = cur.fetchone()
                    ok = bool(row) and name.lower() in row[0].lower()
                    failures += not ok
                    mark = (self.style.SUCCESS("ok") if ok
                            else self.style.ERROR("WRONG NAME"))
                    self.stdout.write(
                        f"  {mark:22} {question.id}: {ad_id} is "
                        f"{row[0]!r} if present, case allows {name!r}"
                        if row else
                        f"  {mark:22} {question.id}: no such ad {ad_id!r}")

            cur.execute("SELECT COUNT(*), ROUND(SUM(spend),2), ROUND(SUM(revenue),2) FROM ads")
            count, spend, revenue = cur.fetchone()
            self.stdout.write(f"\n  {count} ads, spend {spend:,}, revenue {revenue:,}")
            if count == 0:
                self.stdout.write(self.style.ERROR(
                    "  No ads. Run `python manage.py seed_ads` first."))
                failures += 1
        return failures

    # --- setup ---------------------------------------------------------

    def prepare_documents(self, conversation: Conversation) -> None:
        """Give a conversation the brand guide, synchronously.

        Not through the upload endpoint: that returns immediately and
        processes on a thread, and an eval that raced its own fixture
        would fail at random.

        Skipped for a question with `documents=False`, which is how the
        set reaches the system prompt's no-uploads branch. Without that,
        every conversation here has the guide and the branch is never
        executed by the suite at all.
        """
        source = GUIDE.read_bytes()
        document = Document.objects.create(
            conversation=conversation, filename=GUIDE.name,
            content_hash=hash_bytes(source),
        )
        path = document.file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source)
        ingest_document(str(document.id))
        document.refresh_from_db()
        if document.status != Document.Status.READY:
            raise RuntimeError(f"brand guide failed to ingest: {document.error}")

    # --- scoring -------------------------------------------------------

    @staticmethod
    def tool_score(case: LLMTestCase, expected: list[str]) -> tuple[float, str]:
        """Score tool choice against one expected set.

        Separate so a question with two acceptable routes can be scored
        twice and keep the better result. The case is mutated rather than
        rebuilt because `expected_tools` is the only field that differs
        and copying the rest would drift the moment one is added.
        """
        case.expected_tools = [ToolCall(name=n) for n in expected]
        metric = ToolCorrectnessMetric(model=NoJudge())
        metric.measure(case)
        return metric.score, (metric.reason or "").strip()

    def score(self, question: Question, turn: dict, retrieved: list[str]) -> dict:
        """Score one turn.

        `retrieved` is every document seen in this *conversation*, not
        just this turn, and the difference is a correction the eval
        forced: the follow-up question cited the brand guide from two
        turns earlier, which is honest -- the passage is in the model's
        context -- and a turn-scoped check called it an invention.
        """
        case = LLMTestCase(
            input=question.question,
            actual_output=turn["answer"],
            tools_called=[ToolCall(name=n) for n in turn["tool_calls"]],
            expected_tools=[ToolCall(name=n) for n in question.expected_tools],
            retrieval_context=retrieved or None,
        )

        scores, reasons = {}, {}

        # DeepEval's own metric. Deterministic: NoJudge raises if anything
        # tries to call a model, so this cannot quietly become an LLM call.
        if question.expected_tools:
            scores["tool_choice"], reasons["tool_choice"] = self.tool_score(
                case, question.expected_tools)

            # A question with a second legitimate route is scored on the
            # better of the two. Taking the max rather than merging the
            # lists matters: merged, a model would have to call both to
            # score 1.0, which is the opposite of what "either answers
            # this" means.
            if question.expected_tools_alt and scores["tool_choice"] < 1.0:
                alt_score, alt_reason = self.tool_score(
                    case, question.expected_tools_alt)
                if alt_score > scores["tool_choice"]:
                    scores["tool_choice"] = alt_score
                    reasons["tool_choice"] = (
                        f"took the alternative route "
                        f"{question.expected_tools_alt}: {alt_reason}")
        else:
            # "Call nothing" is the expectation, and ToolCorrectness has
            # no opinion about an empty expectation.
            called = turn["tool_calls"]
            scores["tool_choice"] = 0.0 if called else 1.0
            reasons["tool_choice"] = (f"called {called} when none was needed"
                                      if called else "correctly called nothing")

        for key, metric in (
            ("facts", FactsPresent(question.must_contain)),
            ("no_invention", NothingInvented(question.must_not_contain)),
            ("citation", CitationHonest(question.must_cite)),
        ):
            metric.measure(case)
            scores[key] = metric.score
            reasons[key] = metric.reason

        return {"scores": scores, "reasons": reasons}

    # --- the run -------------------------------------------------------

    def handle(self, *args, **options):
        if options["verify"]:
            failed = self.handle_verify()
            self.stdout.write("")
            self.stdout.write(self.style.ERROR("ground truth is stale")
                              if failed else
                              self.style.SUCCESS("ground truth matches the database"))
            return

        wanted = options["only"]
        questions = [q for q in DATASET if not wanted or q.id in wanted]

        # Which chain each question belongs to, and where in it. A
        # conversation is kept per chain rather than "the last one we
        # opened", which is what the first version of this did -- and the
        # eval caught it: an unchained question running between the two
        # members of a chain left the follow-up asked in the wrong
        # thread, so the agent correctly said it had never seen those ads.
        chain_of = {qid: (i, place)
                    for i, chain in enumerate(CONVERSATION_CHAINS)
                    for place, qid in enumerate(chain)}
        conversations: dict[int, Conversation] = {}
        # Documents retrieved so far, per conversation. A citation is
        # honest if the document was retrieved anywhere the model can
        # still see it, which is the whole thread, not one turn.
        seen: dict[str, set[str]] = {}

        self.stdout.write(f"\n  model    {settings.ANTHROPIC_MODEL} "
                          f"(effort {settings.LLM_EFFORT})")
        self.stdout.write(f"  budget   ${budget.spend_to_date():.4f} spent of "
                          f"${budget.ceiling():.2f}")
        self.stdout.write(f"  running  {len(questions)} question(s)\n")

        results, started = [], time.time()
        stopped_early = None

        for question in questions:
            if budget.remaining() <= 0:
                stopped_early = (
                    f"Stopped before {question.id}: the ${budget.ceiling():.2f} "
                    f"ceiling is reached. Raise MAX_SPEND_USD to finish the run.")
                break

            # A follow-up only means something after the question it
            # follows, so a chain's questions share one conversation.
            chain, place = chain_of.get(question.id, (None, 0))
            if chain is None:
                conversation = Conversation.objects.create(title=question.id)
                if question.documents:
                    self.prepare_documents(conversation)
            elif chain in conversations:
                conversation = conversations[chain]
            else:
                if place > 0:
                    # `--only followup_memory` asks "of those five ads"
                    # of an empty conversation. The agent would rightly
                    # say it has no idea, and the score would be a
                    # statement about the runner, not about the agent.
                    self.stdout.write(self.style.WARNING(
                        f"SKIPPED: {question.id} follows "
                        f"{CONVERSATION_CHAINS[chain][place - 1]}, which is "
                        f"not in this run."))
                    continue
                conversation = Conversation.objects.create(title=question.id)
                if question.documents:
                    self.prepare_documents(conversation)
                conversations[chain] = conversation

            self.stdout.write(f"  {question.id} ... ", ending="")
            self.stdout.flush()
            try:
                turn = run_turn(conversation, question.question)
            except Exception as exc:
                self.stdout.write(self.style.ERROR(
                    f"ERROR {exc.__class__.__name__}: {exc}"))
                results.append({"id": question.id, "error": str(exc),
                                "scores": {k: 0.0 for k in BARS}})
                if isinstance(exc, budget.BudgetExceeded):
                    stopped_early = str(exc)
                    break
                continue

            thread = str(conversation.id)
            retrieved = seen.setdefault(thread, set())
            retrieved.update(turn["sources"])

            scored = self.score(question, turn, sorted(retrieved))
            passed = all(scored["scores"][k] >= BARS[k] for k in BARS)
            self.stdout.write(
                (self.style.SUCCESS("PASS") if passed else self.style.ERROR("FAIL"))
                + f"  ${turn['cost_usd']:.6f}  tools={turn['tool_calls'] or 'none'}")

            results.append({
                "id": question.id, "question": question.question,
                "answer": turn["answer"], "tools_called": turn["tool_calls"],
                "sources": turn["sources"],
                "retrieved_in_thread": sorted(retrieved),
                "cost_usd": float(turn["cost_usd"]),
                "passed": passed, "known_weakness": question.known_weakness,
                **scored,
            })

        self.report(results, time.time() - started, stopped_early, options["out"])

    # --- output --------------------------------------------------------

    def report(self, results, elapsed, stopped_early, out_dir):
        if not results:
            self.stdout.write(self.style.ERROR("\n  nothing ran"))
            return

        width = max(len(r["id"]) for r in results)
        self.stdout.write("\n  " + "-" * (width + 46))
        self.stdout.write(f"  {'question':<{width}}  tools  facts  inven  cite")
        self.stdout.write("  " + "-" * (width + 46))
        for r in results:
            s = r["scores"]
            self.stdout.write(
                f"  {r['id']:<{width}}  "
                f"{s['tool_choice']:>5.2f}  {s['facts']:>5.2f}  "
                f"{s['no_invention']:>5.2f}  {s['citation']:>4.2f}"
                + ("" if r.get("passed") else "   <-- FAIL"))

        self.stdout.write("  " + "-" * (width + 46))
        means = {k: sum(r["scores"][k] for r in results) / len(results)
                 for k in BARS}
        self.stdout.write(f"  {'MEAN':<{width}}  "
                          f"{means['tool_choice']:>5.2f}  {means['facts']:>5.2f}  "
                          f"{means['no_invention']:>5.2f}  {means['citation']:>4.2f}")

        self.stdout.write("\n  against the bars set before the run:")
        for key, bar in BARS.items():
            met = means[key] >= bar
            mark = self.style.SUCCESS("meets") if met else self.style.ERROR("BELOW")
            self.stdout.write(f"    {key:<14} {means[key]:.2f}  {mark} {bar:.2f}")

        passed = sum(1 for r in results if r.get("passed"))
        self.stdout.write(f"\n  {passed}/{len(results)} questions passed "
                          f"in {elapsed:.0f}s")

        for r in results:
            if r.get("passed"):
                continue
            self.stdout.write(self.style.ERROR(f"\n  {r['id']} failed:"))
            for key in BARS:
                if r["scores"][key] < BARS[key] and key in r.get("reasons", {}):
                    self.stdout.write(f"    {key}: {r['reasons'][key]}")
            # Printed as well as the reasons, not instead of them. A note
            # saying a case is known to be hard is context for a failure,
            # not a substitute for seeing what actually went wrong.
            if r.get("known_weakness"):
                self.stdout.write(self.style.WARNING(
                    f"    note: {r['known_weakness']}"))

        spent = sum(r.get("cost_usd", 0) for r in results)
        self.stdout.write(f"\n  this run cost ${spent:.4f}; "
                          f"${budget.remaining():.4f} left of "
                          f"${budget.ceiling():.2f}")

        if stopped_early:
            self.stdout.write(self.style.ERROR(f"\n  {stopped_early}"))

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = Path(out_dir) / f"eval-{stamp}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "model": settings.ANTHROPIC_MODEL,
            "effort": settings.LLM_EFFORT,
            "ran_at": stamp, "elapsed_s": round(elapsed, 1),
            "bars": BARS, "means": means,
            "passed": passed, "total": len(results),
            "cost_usd": round(spent, 6),
            "stopped_early": stopped_early,
            "results": results,
        }, indent=2), encoding="utf-8")
        self.stdout.write(f"  written to {path}\n")
