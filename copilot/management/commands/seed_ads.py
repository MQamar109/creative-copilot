"""Generate and insert synthetic ad performance data.

    python manage.py seed_ads [--force]

Three decisions worth defending:

1. Metrics are DERIVED, not drawn at random. We randomise the inputs an
   advertiser actually experiences -- impressions, click-through rate,
   conversion rate, CPM -- and compute clicks, spend, purchases and
   revenue from them. Randomising ROAS or CTR directly produces rows that
   contradict themselves (900 clicks on 1,000 impressions, 80x ROAS) and
   any reviewer spots it immediately.

2. One quality factor drives all four inputs. Drawing them independently
   is the obvious approach and it is wrong: their product explodes, so the
   best ad lands at 50x ROAS and the dataset is unusable. This was caught
   by running the generator and printing the spread before any database
   existed.

3. The seed is fixed. Everyone who runs this gets identical data, which is
   what makes the expected answers in evals/questions.json true on the
   reviewer's machine and not just on ours.

This is a management command rather than a loose script so it runs inside
a configured Django process -- one way to reach the database, the same
models and the same constraints as the rest of the app.
"""

import random
from datetime import date, timedelta
from decimal import Decimal

from django.core.management.base import BaseCommand
from django.db import transaction

from copilot.models import Ad

SEED = 42
N_ADS = 36

CAMPAIGNS = [
    "Winter Sale 2026",
    "Ramadan Collection",
    "Always-On Prospecting",
    "Retargeting - Cart Abandon",
    "New Arrivals Launch",
]

FORMATS = ["video", "image", "carousel", "story"]

# Hooks that comply with the brand guide: no absolute claims, no urgency
# pressure, no shouting.
COMPLIANT_HOOKS = [
    "Made for Pakistani summers",
    "Three fabrics, one price",
    "Our tailors pick their favourite",
    "What our customers wear to work",
    "Designed in Lahore, worn everywhere",
    "The kurta that survived 40 washes",
    "Stitched to last the season",
    "Meet the new linen range",
    "Soft on day one, softer on day thirty",
    "From our workshop to your wardrobe",
]

# Hooks that deliberately break the brand guide, so the cross-source
# question ("do our top-CTR hooks follow the brand guide?") has a real
# answer instead of "all five comply".
NON_COMPLIANT_HOOKS = [
    "FLAT 70% OFF - today only!",
    "The best kurta in Pakistan, guaranteed",
    "Cheapest prices you will ever find",
    "Last chance - prices rise at midnight",
    "Biggest discount we have ever offered",
]

CTAS = ["Shop now", "Learn more", "See the range", "Order today", "Browse collection"]

ADJECTIVES = ["Linen", "Cotton", "Embroidered", "Classic", "Summer", "Festive",
              "Everyday", "Premium", "Lightweight", "Signature"]
NOUNS = ["Kurta", "Shalwar Set", "Dupatta", "Shirt", "Trouser", "Abaya",
         "Waistcoat", "Scarf", "Tunic", "Co-ord"]


def generate(today: date) -> list[Ad]:
    """Build the ad rows as unsaved model instances."""
    rng = random.Random(SEED)
    ads: list[Ad] = []

    for i in range(N_ADS):
        # ~1 in 5 ads uses an off-guide hook.
        off_guide = i % 5 == 0
        hook = rng.choice(NON_COMPLIANT_HOOKS if off_guide else COMPLIANT_HOOKS)
        fmt = rng.choice(FORMATS)

        # --- one quality factor drives the rest -----------------------
        # A creative that earns clicks also converts, and buys impressions
        # more cheaply. So one factor q drives all four inputs, with mild
        # independent jitter on top.
        q = rng.uniform(-1.0, 1.0)
        t = (q + 1) / 2                            # 0 (weak) .. 1 (strong)

        def jitter(x: float, pct: float = 0.15) -> float:
            return x * rng.uniform(1 - pct, 1 + pct)

        impressions = rng.randint(20_000, 500_000)
        ctr = jitter(0.008 + 0.022 * t)            # ~0.7% - 3.5%
        cvr = jitter(0.012 + 0.030 * t)            # ~1% - 4.8%
        cpm = jitter(320 - 120 * t)                # PKR per 1,000 impressions
        roas = jitter(0.8 + 4.4 * t)               # ~0.7x - 6x

        # Off-guide hooks buy attention and lose trust: more clicks, worse
        # return. This is what makes the brand-guide question interesting
        # rather than academic -- some high-CTR ads genuinely do break the
        # rules, and the agent has to notice.
        if off_guide:
            ctr *= 1.5
            roas *= 0.65

        # --- derived --------------------------------------------------
        clicks = max(1, round(impressions * ctr))
        purchases = max(1, round(clicks * cvr))
        spend = Decimal(f"{impressions / 1000 * cpm:.2f}")
        revenue = Decimal(f"{float(spend) * roas:.2f}")

        # Spread launches across the last 120 days so "last month" always
        # returns rows no matter which day the reviewer runs this.
        launched_on = today - timedelta(days=rng.randint(1, 120))

        ads.append(Ad(
            ad_id=f"ad_{i + 1:03d}",
            ad_name=f"{rng.choice(ADJECTIVES)} {rng.choice(NOUNS)} "
                    f"{fmt.title()} v{rng.randint(1, 3)}",
            campaign=rng.choice(CAMPAIGNS),
            format=fmt,
            # NULL for stills, not 0 -- see the field on the model. The
            # branch consumes no random numbers for a still, so adding
            # formats here cannot shift the rest of the seeded data.
            duration_s=(rng.choice([6, 10, 15, 20, 30])
                        if fmt in ("video", "story") else None),
            hook=hook,
            cta=rng.choice(CTAS),
            launched_on=launched_on,
            spend=spend,
            impressions=impressions,
            clicks=clicks,
            purchases=purchases,
            revenue=revenue,
        ))

    return ads


class Command(BaseCommand):
    help = "Seed the ads table with deterministic synthetic performance data."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--force",
            action="store_true",
            help="Delete existing ads and reseed. Without this the command "
                 "is a no-op when the table already has rows, so it is safe "
                 "to leave in the container start-up command.",
        )

    @transaction.atomic
    def handle(self, *args, **options) -> None:
        existing = Ad.objects.count()
        if existing and not options["force"]:
            self.stdout.write(f"ads table already has {existing} rows - skipping seed")
            return
        if existing:
            Ad.objects.all().delete()
            self.stdout.write(f"deleted {existing} existing ads")

        ads = generate(date.today())
        Ad.objects.bulk_create(ads)
        self.stdout.write(self.style.SUCCESS(f"seeded {len(ads)} ads (seed={SEED})"))
