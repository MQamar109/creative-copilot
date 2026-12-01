"""Shared fixtures.

The ads here are hand-built so every expected number in the tests is one
that can be checked on paper. Four ads is enough to pin down ordering in
both directions, a date filter and a blended aggregate; more rows would
only make the arithmetic harder to verify by eye.

    ad      imp      clicks  purch  spend   revenue |  roas   ctr     cpp
    ad_a    100,000   2,000    100  20,000   60,000 |  3.0   2.0%    200
    ad_b     50,000   2,500     40  10,000   50,000 |  5.0   5.0%    250
    ad_c    200,000   2,000    100  40,000   40,000 |  1.0   1.0%    400
    ad_d     10,000      50     10   5,000    2,500 |  0.5   0.5%    500

Chosen so that no two ads tie on any metric, and so that ranking by ROAS
and ranking by cost per purchase give different orders -- otherwise a tool
that ignored the sort direction would still pass.
"""

from datetime import date
from decimal import Decimal

import pytest

from copilot.models import Ad

# Totals, for the aggregate tests:
#   spend       75,000      revenue   152,500   ->  blended roas  2.033
#   impressions 360,000     clicks      6,550   ->  blended ctr   0.01819
#   purchases       250                         ->  blended cpp   300.00
#
# Note the average of the four ROAS values is 2.375, not 2.033. The tests
# assert 2.033, which is what pins the aggregate to "sum then divide"
# rather than "average the ratios".

ADS = [
    dict(ad_id="ad_a", ad_name="Linen Kurta Video v1", campaign="Alpha",
         format="video", duration_s=15, hook="Made for Pakistani summers",
         cta="Shop now", launched_on=date(2026, 1, 10),
         impressions=100_000, clicks=2_000, purchases=100,
         spend=Decimal("20000.00"), revenue=Decimal("60000.00")),
    dict(ad_id="ad_b", ad_name="Cotton Shirt Image v2", campaign="Alpha",
         format="image", duration_s=0, hook="Three fabrics, one price",
         cta="Learn more", launched_on=date(2026, 2, 10),
         impressions=50_000, clicks=2_500, purchases=40,
         spend=Decimal("10000.00"), revenue=Decimal("50000.00")),
    dict(ad_id="ad_c", ad_name="Festive Abaya Video v1", campaign="Beta",
         format="video", duration_s=30, hook="FLAT 70% OFF - today only!",
         cta="Order today", launched_on=date(2026, 3, 10),
         impressions=200_000, clicks=2_000, purchases=100,
         spend=Decimal("40000.00"), revenue=Decimal("40000.00")),
    dict(ad_id="ad_d", ad_name="Summer Scarf Story v3", campaign="Beta",
         format="story", duration_s=6, hook="Stitched to last the season",
         cta="Browse collection", launched_on=date(2026, 4, 10),
         impressions=10_000, clicks=50, purchases=10,
         spend=Decimal("5000.00"), revenue=Decimal("2500.00")),
]


@pytest.fixture
def ads(db) -> list[Ad]:
    """Insert the four reference ads."""
    return Ad.objects.bulk_create([Ad(**row) for row in ADS])
