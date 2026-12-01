"""Validation for the free-form SQL fallback.

The model is told to prefer the typed tools. This module assumes it
sometimes will not, and that a prompt instruction is not a security
control. Defence is in layers:

  1. this validator rejects anything that is not a single plain SELECT;
  2. a LIMIT is forced on, so a careless query cannot return the table;
  3. the query runs under a 5-second statement timeout (see ads.py);
  4. in production this would also run as a read-only Postgres role --
     noted in the README as the one layer not built, because provisioning
     a second role is deployment work rather than application work.
"""

import re

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|"
    r"copy|vacuum|call|do|merge|comment|reindex|cluster|listen|notify|"
    r"pg_sleep|pg_read_file|pg_read_binary_file|lo_import|lo_export|"
    r"dblink|set\s+role|set\s+session\s+authorization)\b",
    re.IGNORECASE,
)

ALLOWED_TABLES = {"ads"}
TABLE_REF = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][a-zA-Z0-9_\.]*)", re.IGNORECASE)

MAX_ROWS = 100


class UnsafeQuery(ValueError):
    """Raised when the model's SQL is rejected."""


def assert_safe_select(sql: str) -> str:
    """Return a validated, LIMIT-capped SELECT, or raise UnsafeQuery."""
    if not sql or not sql.strip():
        raise UnsafeQuery("Empty query.")

    cleaned = _strip_comments(sql).strip().rstrip(";").strip()

    if ";" in cleaned:
        raise UnsafeQuery("Only a single statement is allowed.")

    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise UnsafeQuery("Only SELECT queries are allowed.")

    if FORBIDDEN.search(cleaned):
        raise UnsafeQuery("Query contains a forbidden keyword. Only reads are allowed.")

    referenced = {t.lower().split(".")[-1] for t in TABLE_REF.findall(cleaned)}
    # CTE names defined in this query are fine; subtract them out.
    cte_names = {m.lower() for m in re.findall(
        r"(?:with|,)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+as\s*\(", cleaned, re.IGNORECASE)}
    unknown = referenced - ALLOWED_TABLES - cte_names
    if unknown:
        raise UnsafeQuery(
            f"Query may only read the ads table; it referenced: {', '.join(sorted(unknown))}."
        )

    return _force_limit(cleaned)


def _strip_comments(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return sql


def _force_limit(sql: str) -> str:
    match = re.search(r"\blimit\s+(\d+)\s*$", sql, re.IGNORECASE)
    if match:
        if int(match.group(1)) <= MAX_ROWS:
            return sql
        return sql[: match.start()] + f"LIMIT {MAX_ROWS}"
    return f"{sql} LIMIT {MAX_ROWS}"
