"""Report what the model has cost, and reset the meter.

This is where the README's cost-per-turn figure comes from. It is measured
from real calls rather than estimated from the price list, which is the
difference between "about a tenth of a cent" and a number you can defend.
"""

from django.core.management.base import BaseCommand
from django.db.models import Avg, Count, Sum

from copilot.agent import budget
from copilot.models import ModelCall


class Command(BaseCommand):
    help = "Show model spend against the configured ceiling."

    def add_arguments(self, parser):
        parser.add_argument(
            "--reset", action="store_true",
            help="Delete every recorded call. The money is still spent; "
                 "this only clears the local meter and the ceiling with it.",
        )

    def handle(self, *args, **options):
        if options["reset"]:
            deleted, _ = ModelCall.objects.all().delete()
            self.stdout.write(self.style.WARNING(
                f"Cleared {deleted} recorded call(s). The ceiling now counts "
                f"from zero -- this does not refund anything."))
            return

        rows = ModelCall.objects.aggregate(
            calls=Count("id"), total=Sum("cost_usd"),
            tokens_in=Sum("input_tokens"), tokens_out=Sum("output_tokens"),
            cached=Sum("cache_read_tokens"), mean=Avg("cost_usd"),
        )
        calls = rows["calls"] or 0
        total = rows["total"] or 0
        ceiling = budget.ceiling()

        self.stdout.write("")
        self.stdout.write(f"  model calls        {calls}")
        self.stdout.write(f"  input tokens       {rows['tokens_in'] or 0:,}")
        self.stdout.write(f"  output tokens      {rows['tokens_out'] or 0:,}")
        self.stdout.write(f"  cached reads       {rows['cached'] or 0:,}")
        self.stdout.write("")
        self.stdout.write(f"  spent              ${total:.6f}")
        self.stdout.write(f"  ceiling            ${ceiling:.6f}  (MAX_SPEND_USD)")
        self.stdout.write(f"  remaining          ${ceiling - total:.6f}")
        if calls:
            self.stdout.write(f"  mean per call      ${rows['mean']:.6f}")

        # A turn is normally two calls -- one to choose tools, one to
        # answer -- so this is the figure the README quotes.
        turns = ModelCall.objects.exclude(conversation__isnull=True).values(
            "conversation_id").distinct().count()
        if turns:
            self.stdout.write(
                f"  mean per conversation  ${total / turns:.6f}  "
                f"over {turns} conversation(s)")

        self.stdout.write("")
        if total >= ceiling:
            self.stdout.write(self.style.ERROR(
                "  CEILING REACHED -- further chat requests return 503. "
                "Raise MAX_SPEND_USD in .env to continue."))
        else:
            share = float(total) / float(ceiling) if ceiling else 0
            self.stdout.write(self.style.SUCCESS(
                f"  {share:.0%} of the ceiling used."))
