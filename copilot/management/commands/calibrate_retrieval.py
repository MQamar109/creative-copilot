"""Measure where the retrieval distance threshold should sit.

    python manage.py calibrate_retrieval

RETRIEVAL_MAX_DISTANCE decides when a question is answered from the
documents and when the honest answer is "we don't cover that". Picking it
by intuition means one of two failures, both quiet:

  too tight -> real questions return nothing and the bot says it does not
               know while the answer sits on page 2
  too loose -> unanswerable questions return the least-irrelevant
               paragraphs, and the model writes a confident answer from
               passages that do not support it

So it is measured. This command ingests the sample brand guide, asks
questions whose answers are in it and questions whose answers are not, and
prints the closest distance each one achieves. If retrieval is working
there is a visible gap between the two groups; the threshold belongs in
that gap.

Re-run it after changing the embedding model, the chunk size, or the
sample documents -- any of those moves the numbers.
"""

from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

from copilot.ingest.pipeline import hash_bytes, ingest_document
from copilot.models import Conversation, Document
from copilot.retrieval.search import search

# Answers to these are in samples/brand-guide.md.
ANSWERABLE = [
    "can we say our kurta is the best in Pakistan?",
    "are capital letters allowed in headlines?",
    "can we tell customers that prices go up tonight?",
    "how long can a video ad be?",
    "what colours is the logo allowed to be?",
    "are we allowed to retouch a model's skin?",
    "which calls to action are approved?",
    "do we have to caption spoken lines in video?",
]

# The guide says nothing about any of these. Each one must come back empty
# once the threshold is applied.
UNANSWERABLE = [
    "what does the brand guide say about discounts?",
    "what is the return and refund policy?",
    "how many people work at the company?",
    "what is the delivery time to Karachi?",
    "which payment methods do we accept?",
    "what is the warranty period on stitching?",
]


class Command(BaseCommand):
    help = "Measure retrieval distances to calibrate RETRIEVAL_MAX_DISTANCE."

    def handle(self, *args, **options) -> None:
        conversation = self._prepare()
        if conversation is None:
            return

        # No ceiling and a single result: this measures raw distance rather
        # than testing the threshold that is being chosen.
        def closest(question: str) -> float | None:
            hits = search(question, conversation_id=str(conversation.id),
                          top_k=1, max_distance=2.0)
            return hits[0].distance if hits else None

        self.stdout.write("\nSHOULD match (answers are in the guide)")
        answerable = []
        for q in ANSWERABLE:
            d = closest(q)
            answerable.append(d)
            self.stdout.write(f"  {d:.4f}  {q}" if d is not None
                              else f"  ------  {q}")

        self.stdout.write("\nSHOULD NOT match (the guide never mentions these)")
        unanswerable = []
        for q in UNANSWERABLE:
            d = closest(q)
            unanswerable.append(d)
            self.stdout.write(f"  {d:.4f}  {q}" if d is not None
                              else f"  ------  {q}")

        self._report(answerable, unanswerable)

    def _prepare(self) -> Conversation | None:
        pdf = Path(settings.BASE_DIR) / "samples" / "brand-guide.pdf"
        if not pdf.exists():
            self.stderr.write("samples/brand-guide.pdf is missing. "
                              "Run: python manage.py make_sample_pdf")
            return None

        Conversation.objects.filter(title="retrieval calibration").delete()
        conversation = Conversation.objects.create(title="retrieval calibration")

        data = pdf.read_bytes()
        document = Document.objects.create(
            conversation=conversation, filename="brand-guide.pdf",
            content_hash=hash_bytes(data),
        )
        document.file_path().parent.mkdir(parents=True, exist_ok=True)
        document.file_path().write_bytes(data)

        self.stdout.write("ingesting samples/brand-guide.pdf ...")
        ingest_document(str(document.id))
        document.refresh_from_db()
        if document.status != Document.Status.READY:
            self.stderr.write(f"ingestion failed: {document.error}")
            return None
        self.stdout.write(
            f"  {document.page_count} pages, {document.chunk_count} chunks")
        return conversation

    def _report(self, answerable: list, unanswerable: list) -> None:
        hits = [d for d in answerable if d is not None]
        misses = [d for d in unanswerable if d is not None]
        if not hits or not misses:
            self.stdout.write("\nNot enough data to suggest a threshold.")
            return

        worst_hit, best_miss = max(hits), min(misses)
        self.stdout.write(
            f"\nworst question that SHOULD match:     {worst_hit:.4f}"
            f"\nclosest question that SHOULD NOT:     {best_miss:.4f}"
            f"\ncurrent RETRIEVAL_MAX_DISTANCE:       "
            f"{settings.RETRIEVAL_MAX_DISTANCE}"
        )

        if worst_hit < best_miss:
            suggestion = round((worst_hit + best_miss) / 2, 2)
            self.stdout.write(
                f"gap:                                  "
                f"{best_miss - worst_hit:.4f}\n"
                f"suggested RETRIEVAL_MAX_DISTANCE:     {suggestion}"
            )
        else:
            self.stdout.write(
                "\nNo single number separates the two groups: at least one "
                "unanswerable question scores closer than a real one."
            )

        # The groups overlap, so report what each candidate threshold
        # actually costs instead of pretending a perfect one exists.
        self.stdout.write("\nthreshold   kept of 8 real   rejected of 6 unanswerable")
        for t in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            kept = sum(1 for d in answerable if d is not None and d <= t)
            rejected = sum(1 for d in unanswerable if d is None or d > t)
            marker = "  <- current" if abs(
                t - settings.RETRIEVAL_MAX_DISTANCE) < 1e-9 else ""
            self.stdout.write(
                f"  {t:.2f}          {kept}/8              {rejected}/6{marker}")
