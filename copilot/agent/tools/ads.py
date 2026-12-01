"""Agent tools over the ads table.

Why raw SQL and not the ORM: requirement 3 says numbers in answers must be
calculated from the data, not estimated. The calculation IS this SQL --
ROAS, CTR and cost per purchase are expressions the database evaluates,
never values the model produces. Writing them as ORM annotations would
hide the arithmetic behind another layer for no gain; keeping them here,
in one table, makes every number in an answer reviewable in one place.

Everything else in the project -- schema, migrations, CRUD, seeding --
uses the ORM. This module is the deliberate exception, and the README
says so.

Every value is parameterised. The only place the model supplies SQL is
run_ads_query, which goes through sql_guard first.
"""

from datetime import date
from typing import Literal

from django.db import connection, transaction
from langchain_core.tools import tool

from copilot.agent.tools.sql_guard import assert_safe_select

Metric = Literal["roas", "ctr", "cost_per_purchase", "conversion_rate",
                 "spend", "revenue", "purchases", "impressions", "clicks"]

# Every denominator is wrapped in NULLIF so a zero-spend or zero-click row
# yields NULL rather than raising a division error.
METRIC_SQL: dict[str, str] = {
    "roas":              "revenue / NULLIF(spend, 0)",
    "ctr":               "clicks::numeric / NULLIF(impressions, 0)",
    "cost_per_purchase": "spend / NULLIF(purchases, 0)",
    "conversion_rate":   "purchases::numeric / NULLIF(clicks, 0)",
    "spend":             "spend",
    "revenue":           "revenue",
    "purchases":         "purchases",
    "impressions":       "impressions",
    "clicks":            "clicks",
}

LOWER_IS_BETTER = {"cost_per_purchase"}

SELECT_COLUMNS = """
    ad_id, ad_name, campaign, format, duration_s, hook, cta, launched_on,
    spend, impressions, clicks, purchases, revenue,
    ROUND((revenue / NULLIF(spend, 0))::numeric, 3)               AS roas,
    ROUND((clicks::numeric / NULLIF(impressions, 0))::numeric, 5) AS ctr,
    ROUND((spend / NULLIF(purchases, 0))::numeric, 2)             AS cost_per_purchase,
    ROUND((purchases::numeric / NULLIF(clicks, 0))::numeric, 5)   AS conversion_rate
"""


def _rows(sql: str, params: dict) -> list[dict]:
    """Run a query and return dicts, so tool output is JSON-ready."""
    with connection.cursor() as cur:
        cur.execute(sql, params)
        columns = [c[0] for c in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def _date_filter(start_date: date | None, end_date: date | None) -> tuple[str, dict]:
    clauses, params = [], {}
    if start_date:
        clauses.append("launched_on >= %(start_date)s")
        params["start_date"] = start_date
    if end_date:
        clauses.append("launched_on <= %(end_date)s")
        params["end_date"] = end_date
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


@tool
def top_ads_by_metric(
    metric: Metric,
    limit: int = 5,
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[dict]:
    """Rank ads by a performance metric and return the best ones.

    Use for questions like "top 5 ads by ROAS", "highest click-through
    rate", or "worst ads by cost per purchase". For cost_per_purchase
    lower is better, and the ranking is reversed automatically.

    Dates filter on when the ad launched. Convert relative phrases such as
    "last month" into explicit start_date and end_date yourself; today's
    date is given in your instructions.
    """
    where, params = _date_filter(start_date, end_date)
    params["limit"] = max(1, min(limit, 50))
    direction = "ASC" if metric in LOWER_IS_BETTER else "DESC"

    return _rows(
        f"""SELECT {SELECT_COLUMNS} FROM ads {where}
            ORDER BY ({METRIC_SQL[metric]}) {direction} NULLS LAST
            LIMIT %(limit)s""",
        params,
    )


@tool
def metrics_for_ads(ad_ids: list[str]) -> list[dict]:
    """Return the full metric set for specific ads, identified by ad_id.

    Use for follow-up questions about ads already mentioned, such as "of
    those five, which had the lowest cost per purchase". Pass the ad_ids
    from the earlier result rather than running a fresh ranking, so the
    follow-up is answered about the same ads the user means.
    """
    if not ad_ids:
        return []
    return _rows(
        f"SELECT {SELECT_COLUMNS} FROM ads WHERE ad_id = ANY(%(ids)s)",
        {"ids": list(ad_ids)[:50]},
    )


@tool
def aggregate_metrics(
    group_by: Literal["campaign", "format", "none"] = "none",
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[dict]:
    """Totals and blended metrics across ads, optionally grouped.

    Use for "what did we spend in total", "which campaign performed best",
    or "how do video ads compare with image ads". Metrics here are blended
    -- computed from summed spend and revenue rather than averaged across
    ads -- which is the correct way to aggregate a ratio.
    """
    where, params = _date_filter(start_date, end_date)
    column = None if group_by == "none" else group_by

    return _rows(
        f"""
        SELECT {f'{column} AS group_value,' if column else ''}
               COUNT(*)         AS ad_count,
               SUM(spend)       AS total_spend,
               SUM(revenue)     AS total_revenue,
               SUM(impressions) AS total_impressions,
               SUM(clicks)      AS total_clicks,
               SUM(purchases)   AS total_purchases,
               ROUND((SUM(revenue) / NULLIF(SUM(spend), 0))::numeric, 3)               AS blended_roas,
               ROUND((SUM(clicks)::numeric / NULLIF(SUM(impressions), 0))::numeric, 5) AS blended_ctr,
               ROUND((SUM(spend) / NULLIF(SUM(purchases), 0))::numeric, 2)             AS blended_cost_per_purchase
        FROM ads
        {where}
        {f'GROUP BY {column} ORDER BY SUM(revenue) DESC' if column else ''}
        """,
        params,
    )


@tool
def search_ads(
    text: str | None = None,
    campaign: str | None = None,
    format: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Find ads by name, hook, call-to-action, campaign or format.

    Use when the user names or describes an ad rather than asking for a
    ranking -- "the linen kurta video", "ads in the Winter Sale campaign".
    `text` matches case-insensitively against ad name, hook and CTA.
    """
    clauses, params = [], {"limit": max(1, min(limit, 50))}
    if text:
        clauses.append("(ad_name ILIKE %(text)s OR hook ILIKE %(text)s OR cta ILIKE %(text)s)")
        params["text"] = f"%{text}%"
    if campaign:
        clauses.append("campaign ILIKE %(campaign)s")
        params["campaign"] = f"%{campaign}%"
    if format:
        clauses.append("format = %(format)s")
        params["format"] = format

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    return _rows(
        f"SELECT {SELECT_COLUMNS} FROM ads {where} ORDER BY launched_on DESC LIMIT %(limit)s",
        params,
    )


@tool
def run_ads_query(sql: str) -> list[dict]:
    """Run a read-only SQL SELECT against the ads table.

    Use ONLY when none of the other ad tools can express the question --
    an unusual grouping, or a comparison across columns they do not cover.
    The typed tools are the primary path because their arithmetic is fixed
    and reviewed; this is a fallback.

    Columns: ad_id, ad_name, campaign, format, duration_s, hook, cta,
    launched_on, spend, impressions, clicks, purchases, revenue. Money is
    PKR. Derived metrics are not stored -- compute them, for example
    revenue / NULLIF(spend, 0) AS roas.

    Only a single SELECT is permitted; anything else is rejected.
    """
    safe_sql = assert_safe_select(sql)
    # The timeout must be inside a transaction: SET LOCAL is scoped to one,
    # and Django runs in autocommit, where it would be silently discarded.
    # Verified by rendering these statements -- the first version of this
    # function set the timeout and never applied it.
    with transaction.atomic(), connection.cursor() as cur:
        cur.execute("SET LOCAL statement_timeout = '5s'")
        cur.execute(safe_sql)
        columns = [c[0] for c in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchmany(100)]


ADS_TOOLS = [top_ads_by_metric, metrics_for_ads, aggregate_metrics,
             search_ads, run_ads_query]
