"""Read table structure and sample data from Snowflake so the LLM designs from real columns."""

import re

IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_$]*$")
MAX_COLUMNS = 40
SAMPLE_ROWS = 10000


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def parse_table_lines(text: str) -> list[dict]:
    """Parse lines like 'DB.SCHEMA.TABLE: COL1, COL2' (the column list is optional)."""
    items = []
    for raw in text.splitlines():
        line = raw.strip().rstrip(";")
        if not line or line.startswith("--"):
            continue
        name, _, cols = line.partition(":")
        parts = [p.strip() for p in name.strip().split(".")]
        if len(parts) != 3 or not all(IDENT.match(p) for p in parts):
            raise ValueError(f"Use DATABASE.SCHEMA.TABLE without quotes: '{name.strip()}'")
        columns = [c.strip().upper() for c in cols.split(",") if c.strip()]
        bad = [c for c in columns if not IDENT.match(c)]
        if bad:
            raise ValueError(f"Invalid column name(s) for {name.strip()}: {', '.join(bad)}")
        items.append({"table": ".".join(p.upper() for p in parts), "columns": columns})
    if not items:
        raise ValueError("Enter at least one table.")
    return items


def profile_table(session, table: str, columns: list[str]) -> dict:
    desc = session.sql("DESCRIBE TABLE IDENTIFIER(?)", params=[table]).collect()
    types = {r["name"]: r["type"] for r in desc}
    if columns:
        missing = [c for c in columns if c not in types]
        if missing:
            raise ValueError(f"{table}: column(s) not found: {', '.join(missing)}")
    else:
        columns = list(types)[:MAX_COLUMNS]

    sample = f"(SELECT * FROM IDENTIFIER(?) LIMIT {SAMPLE_ROWS})"
    exprs = ["COUNT(*)"]
    for c in columns:
        qc = quote(c)
        exprs += [
            f"COUNT({qc})",
            f"COUNT(DISTINCT {qc})",
            f"ARRAY_SLICE(ARRAY_AGG(DISTINCT LEFT({qc}::VARCHAR, 80)), 0, 5)",
        ]
    row = session.sql(f"SELECT {', '.join(exprs)} FROM {sample}", params=[table]).collect()[0]
    total = session.sql("SELECT COUNT(*) FROM IDENTIFIER(?)", params=[table]).collect()[0][0]

    sampled = row[0] or 0
    cols = []
    for i, c in enumerate(columns):
        non_null, distinct, samples = row[1 + i * 3], row[2 + i * 3], row[3 + i * 3]
        cols.append({
            "name": c,
            "type": types[c],
            "filled_pct": round(100 * non_null / sampled, 1) if sampled else 0.0,
            "distinct": distinct,
            "samples": _as_list(samples),
        })
    return {"table": table, "row_count": total, "columns": cols}


def check_join(session, child: str, fk: str, parent: str, pk: str) -> dict:
    """Share of child rows whose foreign key finds a parent row."""
    for ident in (fk, pk):
        if not IDENT.match(ident):
            raise ValueError(f"Invalid column name: {ident}")
    sql = (
        f"SELECT COUNT(*), COUNT(p.k) FROM IDENTIFIER(?) c "
        f"LEFT JOIN (SELECT DISTINCT {quote(pk)} AS k FROM IDENTIFIER(?)) p ON c.{quote(fk)} = p.k"
    )
    total, matched = session.sql(sql, params=[child, parent]).collect()[0]
    return {
        "child_table": child, "child_column": fk, "parent_table": parent, "parent_column": pk,
        "child_rows": total, "matched_rows": matched,
        "match_pct": round(100 * matched / total, 1) if total else 0.0,
    }


def _as_list(value) -> list:
    import json
    if value is None:
        return []
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return [value]
    return list(value)
