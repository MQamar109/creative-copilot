"""The free-form SQL fallback must not become a way to write to the database.

These need no database: the guard is a pure function, which is why it was
written as one. Each attack below is a shape a model could plausibly emit
-- not because it is malicious, but because a model asked for "the ads
with no purchases" can produce a DELETE by accident.
"""

import pytest

from copilot.agent.tools.sql_guard import MAX_ROWS, UnsafeQuery, assert_safe_select


@pytest.mark.parametrize("sql", [
    "DROP TABLE ads",
    "UPDATE ads SET spend = 0",
    "INSERT INTO ads (ad_id) VALUES ('x')",
    "TRUNCATE ads",
    "SET ROLE postgres",
    "COPY ads TO '/tmp/out.csv'",
])
def test_rejects_writes(sql):
    with pytest.raises(UnsafeQuery):
        assert_safe_select(sql)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM ads; DELETE FROM ads",
    "SELECT * FROM ads /* sneaky */ ; INSERT INTO ads VALUES (1)",
])
def test_rejects_stacked_statements(sql):
    """A second statement after a semicolon is the classic injection shape."""
    with pytest.raises(UnsafeQuery, match="single statement"):
        assert_safe_select(sql)


def test_rejects_comment_hidden_write():
    """Comments are stripped before the keyword scan, not after.

    If they were stripped after, this query would look like a plain SELECT
    to the validator and arrive at Postgres with the DROP intact.
    """
    with pytest.raises(UnsafeQuery):
        assert_safe_select("SELECT * FROM ads -- \nDROP TABLE ads")


@pytest.mark.parametrize("sql", [
    "SELECT * FROM documents",
    "SELECT * FROM document_chunks",
    "SELECT * FROM pg_user",
    "SELECT * FROM ads JOIN documents ON true",
])
def test_rejects_other_tables(sql):
    """Only the ads table is readable; document text is not reachable here."""
    with pytest.raises(UnsafeQuery, match="only read the ads table"):
        assert_safe_select(sql)


def test_rejects_time_bomb():
    with pytest.raises(UnsafeQuery, match="forbidden keyword"):
        assert_safe_select("SELECT pg_sleep(60)")


def test_rejects_empty():
    with pytest.raises(UnsafeQuery, match="Empty"):
        assert_safe_select("   ")


@pytest.mark.parametrize("sql", [
    "SELECT campaign, SUM(spend) FROM ads GROUP BY campaign",
    "select * from ads where format = 'video'",
    "SELECT ad_id, revenue / NULLIF(spend, 0) AS roas FROM ads ORDER BY 2 DESC",
])
def test_allows_plain_selects(sql):
    assert assert_safe_select(sql).lower().startswith(("select", "with"))


def test_allows_cte_and_does_not_mistake_it_for_a_table():
    """A CTE name looks like a table reference to a regex. It must not be
    rejected as an unknown table."""
    out = assert_safe_select(
        "WITH best AS (SELECT * FROM ads ORDER BY revenue DESC LIMIT 5) "
        "SELECT ad_name FROM best"
    )
    assert "best" in out


def test_adds_a_limit_when_missing():
    assert assert_safe_select("SELECT * FROM ads").endswith(f"LIMIT {MAX_ROWS}")


def test_caps_an_oversized_limit():
    """A model that asks for 100,000 rows gets 100, not a timeout."""
    out = assert_safe_select("SELECT * FROM ads LIMIT 100000")
    assert out.endswith(f"LIMIT {MAX_ROWS}")
    assert "100000" not in out


def test_leaves_a_reasonable_limit_alone():
    assert assert_safe_select("SELECT * FROM ads LIMIT 10").endswith("LIMIT 10")
