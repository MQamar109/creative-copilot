"""The ads tools, against a real Postgres.

These run the SQL rather than inspecting it, because the things that break
here -- a sort direction, an integer division, a NULL from a zero
denominator -- only break in the database.

Every expected number comes from the table in conftest.py and can be
checked by hand.
"""

from datetime import date
from decimal import Decimal

import pytest
from django.db.utils import IntegrityError

from copilot.agent.tools.ads import (aggregate_metrics, metrics_for_ads,
                                     run_ads_query, search_ads,
                                     top_ads_by_metric)
from copilot.agent.tools.sql_guard import UnsafeQuery
from copilot.models import Ad

pytestmark = pytest.mark.django_db


# --- ranking ----------------------------------------------------------

def test_ranks_by_roas_highest_first(ads):
    rows = top_ads_by_metric.invoke({"metric": "roas", "limit": 4})
    assert [r["ad_id"] for r in rows] == ["ad_b", "ad_a", "ad_c", "ad_d"]
    assert float(rows[0]["roas"]) == 5.0


def test_ranks_cost_per_purchase_lowest_first(ads):
    """The one metric where the sort direction flips.

    ad_a is the cheapest per purchase at 200, ad_d the worst at 500. If the
    direction were ignored this test fails while the ROAS test above still
    passes -- which is the whole reason it is a separate test.
    """
    rows = top_ads_by_metric.invoke({"metric": "cost_per_purchase", "limit": 4})
    assert [r["ad_id"] for r in rows] == ["ad_a", "ad_b", "ad_c", "ad_d"]
    assert float(rows[0]["cost_per_purchase"]) == 200.0


def test_ranks_by_ctr(ads):
    rows = top_ads_by_metric.invoke({"metric": "ctr", "limit": 2})
    assert [r["ad_id"] for r in rows] == ["ad_b", "ad_a"]
    assert float(rows[0]["ctr"]) == 0.05


def test_limit_is_respected(ads):
    assert len(top_ads_by_metric.invoke({"metric": "roas", "limit": 2})) == 2
    # A model asking for 10,000 rows gets the 4 that exist, not an error.
    assert len(top_ads_by_metric.invoke({"metric": "roas", "limit": 10_000})) == 4


def test_date_filter_excludes_ads_outside_the_window(ads):
    rows = top_ads_by_metric.invoke({
        "metric": "roas", "limit": 10,
        "start_date": date(2026, 2, 1), "end_date": date(2026, 3, 31),
    })
    assert {r["ad_id"] for r in rows} == {"ad_b", "ad_c"}


def test_open_ended_date_filter(ads):
    rows = top_ads_by_metric.invoke({
        "metric": "roas", "limit": 10, "start_date": date(2026, 3, 1),
    })
    assert {r["ad_id"] for r in rows} == {"ad_c", "ad_d"}


# --- derived metrics are computed, never stored -----------------------

def test_derived_metrics_match_hand_calculation(ads):
    row = metrics_for_ads.invoke({"ad_ids": ["ad_a"]})[0]
    assert float(row["roas"]) == 3.0                  # 60,000 / 20,000
    assert float(row["ctr"]) == 0.02                  # 2,000 / 100,000
    assert float(row["cost_per_purchase"]) == 200.0   # 20,000 / 100
    assert float(row["conversion_rate"]) == 0.05      # 100 / 2,000


def test_ctr_is_not_integer_division(ads):
    """clicks and impressions are both integers. Without the ::numeric cast
    Postgres would return 0 for every CTR."""
    row = metrics_for_ads.invoke({"ad_ids": ["ad_d"]})[0]
    assert float(row["ctr"]) == 0.005


def test_zero_denominator_yields_null_not_an_error(ads):
    """An ad with no spend and no clicks must not crash the tool."""
    Ad.objects.create(
        ad_id="ad_zero", ad_name="Unlaunched", campaign="Alpha", format="image",
        duration_s=0, hook="x", cta="y", launched_on=date(2026, 5, 1),
        impressions=0, clicks=0, purchases=0,
        spend=Decimal("0.00"), revenue=Decimal("0.00"),
    )
    row = metrics_for_ads.invoke({"ad_ids": ["ad_zero"]})[0]
    assert row["roas"] is None
    assert row["ctr"] is None
    assert row["cost_per_purchase"] is None


# --- lookups ----------------------------------------------------------

def test_metrics_for_ads_returns_exactly_what_was_asked(ads):
    rows = metrics_for_ads.invoke({"ad_ids": ["ad_a", "ad_d"]})
    assert {r["ad_id"] for r in rows} == {"ad_a", "ad_d"}


def test_metrics_for_ads_handles_an_empty_list(ads):
    assert metrics_for_ads.invoke({"ad_ids": []}) == []


def test_metrics_for_ads_ignores_unknown_ids(ads):
    rows = metrics_for_ads.invoke({"ad_ids": ["ad_a", "does_not_exist"]})
    assert [r["ad_id"] for r in rows] == ["ad_a"]


# --- aggregation ------------------------------------------------------

def test_totals_are_blended_not_averaged(ads):
    """The averaged ROAS of these four ads is 2.375; the blended figure is
    2.033. Asserting 2.033 is what holds the aggregate to summing spend and
    revenue first, which is the correct way to combine a ratio."""
    row = aggregate_metrics.invoke({"group_by": "none"})[0]
    assert row["ad_count"] == 4
    assert float(row["total_spend"]) == 75_000.0
    assert float(row["total_revenue"]) == 152_500.0
    assert float(row["blended_roas"]) == 2.033
    assert float(row["blended_ctr"]) == 0.01819             # 6,550 / 360,000
    assert float(row["blended_cost_per_purchase"]) == 300.0  # 75,000 / 250


def test_group_by_campaign_orders_by_revenue(ads):
    rows = aggregate_metrics.invoke({"group_by": "campaign"})
    assert [r["group_value"] for r in rows] == ["Alpha", "Beta"]
    assert float(rows[0]["blended_roas"]) == 3.667   # 110,000 / 30,000
    assert float(rows[1]["blended_roas"]) == 0.944   #  42,500 / 45,000


def test_group_by_format(ads):
    rows = {r["group_value"]: r
            for r in aggregate_metrics.invoke({"group_by": "format"})}
    assert set(rows) == {"video", "image", "story"}
    assert rows["video"]["ad_count"] == 2


def test_aggregate_respects_dates(ads):
    row = aggregate_metrics.invoke({
        "group_by": "none", "start_date": date(2026, 4, 1),
    })[0]
    assert row["ad_count"] == 1
    assert float(row["total_spend"]) == 5_000.0


# --- search -----------------------------------------------------------

def test_search_matches_name_case_insensitively(ads):
    rows = search_ads.invoke({"text": "KURTA"})
    assert [r["ad_id"] for r in rows] == ["ad_a"]


def test_search_matches_the_hook(ads):
    rows = search_ads.invoke({"text": "70% off"})
    assert [r["ad_id"] for r in rows] == ["ad_c"]


def test_search_matches_the_cta(ads):
    rows = search_ads.invoke({"text": "browse"})
    assert [r["ad_id"] for r in rows] == ["ad_d"]


def test_search_filters_combine(ads):
    rows = search_ads.invoke({"campaign": "Alpha", "format": "video"})
    assert [r["ad_id"] for r in rows] == ["ad_a"]


def test_search_with_no_filters_returns_everything_newest_first(ads):
    rows = search_ads.invoke({})
    assert [r["ad_id"] for r in rows] == ["ad_d", "ad_c", "ad_b", "ad_a"]


# --- the SQL fallback -------------------------------------------------

def test_run_ads_query_executes_a_select(ads):
    rows = run_ads_query.invoke({
        "sql": "SELECT campaign, COUNT(*) AS n FROM ads "
               "GROUP BY campaign ORDER BY campaign"
    })
    assert rows == [{"campaign": "Alpha", "n": 2},
                    {"campaign": "Beta", "n": 2}]


def test_run_ads_query_blocks_a_write(ads):
    with pytest.raises(UnsafeQuery):
        run_ads_query.invoke({"sql": "DELETE FROM ads"})
    assert Ad.objects.count() == 4


# --- the database defends itself --------------------------------------

def test_clicks_cannot_exceed_impressions(ads):
    """The seed script derives its numbers so this holds. The constraint
    makes it the database's guarantee rather than the script's promise."""
    with pytest.raises(IntegrityError):
        Ad.objects.create(
            ad_id="ad_bad", ad_name="Impossible", campaign="Alpha",
            format="image", duration_s=0, hook="x", cta="y",
            launched_on=date(2026, 5, 1),
            impressions=100, clicks=900, purchases=1,
            spend=Decimal("1.00"), revenue=Decimal("1.00"),
        )


def test_purchases_cannot_exceed_clicks(ads):
    with pytest.raises(IntegrityError):
        Ad.objects.create(
            ad_id="ad_bad2", ad_name="Impossible", campaign="Alpha",
            format="image", duration_s=0, hook="x", cta="y",
            launched_on=date(2026, 5, 1),
            impressions=1000, clicks=10, purchases=50,
            spend=Decimal("1.00"), revenue=Decimal("1.00"),
        )


# --- duration is NULL for a still, not zero -----------------------------
#
# The column held 0 for images and carousels, which reads as a duration
# of zero seconds rather than as no duration at all. SQL treats the two
# very differently: AVG and MIN skip a NULL and fold in a 0. The fixture
# is 15, NULL, 30 and 6 seconds, so every assertion below separates by a
# wide margin -- 17.0 against 12.75, 6 against 0.

def test_a_still_has_no_duration_rather_than_a_zero_one(ads):
    by_id = {ad.ad_id: ad for ad in Ad.objects.all()}

    assert by_id["ad_b"].format == "image"
    assert by_id["ad_b"].duration_s is None
    assert by_id["ad_a"].duration_s == 15


def test_an_average_duration_ignores_the_stills(ads):
    """The bug this guards, in one number.

    With 0 in the column the answer was 12.75 seconds -- a figure no ad
    in the table is near, arrived at by averaging in a still image as a
    zero-second video. The honest average of 15, 30 and 6 is 17.
    """
    rows = run_ads_query.invoke({
        "sql": "SELECT ROUND(AVG(duration_s), 2) AS mean_s, "
               "COUNT(duration_s) AS timed, COUNT(*) AS total FROM ads"
    })

    assert rows == [{"mean_s": Decimal("17.00"), "timed": 3, "total": 4}]


def test_the_shortest_ad_is_the_shortest_real_ad(ads):
    """MIN would have returned 0, naming a still as the shortest video."""
    rows = run_ads_query.invoke({
        "sql": "SELECT MIN(duration_s) AS shortest FROM ads"
    })

    assert rows == [{"shortest": 6}]


def test_filtering_on_duration_excludes_the_stills(ads):
    """`duration_s < 10` must not return an image.

    Under the old sentinel every still satisfied it, so "which of our ads
    are under ten seconds" answered with a list of photographs.
    """
    rows = run_ads_query.invoke({
        "sql": "SELECT ad_id FROM ads WHERE duration_s < 10 ORDER BY ad_id"
    })

    assert rows == [{"ad_id": "ad_d"}]
