"""Modelling rules enforced in code, so naming never depends on the LLM."""

import re
from dataclasses import dataclass

from agent.profiler import IDENT

RESERVED = {
    "ALL", "ALTER", "AND", "ANY", "AS", "BETWEEN", "BY", "CALL", "CASE", "CAST", "CHECK", "COLUMN",
    "CONNECT", "CREATE", "CROSS", "CURRENT", "DATE", "DELETE", "DISTINCT", "DROP", "ELSE", "EXISTS",
    "FALSE", "FOLLOWING", "FOR", "FROM", "FULL", "GRANT", "GROUP", "HAVING", "ILIKE", "IN",
    "INCREMENT", "INNER", "INSERT", "INTERSECT", "INTO", "IS", "JOIN", "LATERAL", "LEFT", "LIKE",
    "LIMIT", "MINUS", "NATURAL", "NOT", "NULL", "OF", "ON", "OR", "ORDER", "QUALIFY", "REGEXP",
    "REVOKE", "RIGHT", "RLIKE", "ROW", "ROWS", "SAMPLE", "SELECT", "SET", "SOME", "START", "TABLE",
    "TABLESAMPLE", "THEN", "TIME", "TIMESTAMP", "TO", "TRIGGER", "TRUE", "TRY_CAST", "UNION",
    "UNIQUE", "UPDATE", "USING", "VALUES", "VIEW", "WHEN", "WHENEVER", "WHERE", "WITH", "USER",
    "ACCOUNT", "DATABASE", "SCHEMA", "ORGANIZATION", "LOCALTIME", "LOCALTIMESTAMP", "REGION",
}

# LLM-written expressions are embedded in generated SQL, so they may only be expressions.
FORBIDDEN = re.compile(
    r";|--|/\*|\b(DROP|DELETE|INSERT|UPDATE|MERGE|GRANT|REVOKE|ALTER|CREATE|TRUNCATE|CALL|EXECUTE|"
    r"COPY|PUT|GET|REMOVE|UNDROP|USE)\b",
    re.IGNORECASE,
)


@dataclass
class RuleSettings:
    fact_prefix: str = "oce"
    fact_suffix: str = "_agg0"
    unknown_code: str = "-1"
    unknown_dscr: str = "Unknown"


def snake(name: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", str(name).lower())).strip("_")


def fact_table_name(base: str, settings: RuleSettings) -> str:
    base = snake(base)
    prefix = snake(settings.fact_prefix)
    if prefix and base.startswith(prefix + "_"):
        base = base[len(prefix) + 1:]
    base = re.sub(r"_agg\d*$", "", base)
    return f"{prefix}_{base}{settings.fact_suffix}" if prefix else f"{base}{settings.fact_suffix}"


def enforce(spec: dict, profiles: list[dict], settings: RuleSettings) -> tuple[dict, list[str]]:
    """Normalise names to the rules and return (spec, errors). Errors go back to the LLM."""
    errors: list[str] = []
    cols = {p["table"]: {c["name"] for c in p["columns"]} for p in profiles}
    tables = spec.get("tables", [])

    for t in tables:
        t["table"] = str(t.get("table", "")).upper()
        t["role"] = str(t.get("role", "")).lower()
        if t["table"] not in cols:
            errors.append(f"Table {t['table']} was not in the input.")
    parents = [t for t in tables if t["role"] == "parent"]
    if len(parents) != 1:
        errors.append("Exactly one table must have role 'parent'.")
    kept = {t["table"] for t in tables if t["role"] in ("parent", "child")}
    missing = set(cols) - {t["table"] for t in tables}
    if missing:
        errors.append(f"Every input table needs a role (parent, child or excluded). Missing: {', '.join(sorted(missing))}")

    seen_types = set()
    for t in tables:
        if t["role"] not in ("parent", "child"):
            continue
        key = str(t.get("join_column", "")).upper()
        t["join_column"] = key
        if key not in cols.get(t["table"], set()):
            errors.append(f"{t['table']}: join_column '{key}' is not one of its columns.")
        code = re.sub(r"[^A-Z0-9_]", "_", str(t.get("activity_type_code", "")).upper()).strip("_")
        if not code or code == settings.unknown_code:
            errors.append(f"{t['table']}: needs an activity_type_code.")
        if code in seen_types:
            errors.append(f"activity_type_code '{code}' is used twice.")
        seen_types.add(code)
        t["activity_type_code"] = code
        t["activity_type_dscr"] = str(t.get("activity_type_dscr") or code.title())

    spec["fact_table"] = fact_table_name(spec.get("fact_base_name", "fact"), settings)

    dim_names = set()
    for d in spec.get("dimensions", []):
        d["name"] = snake(d.get("name", ""))
        n = d["name"]
        if not n or not IDENT.match(n):
            errors.append(f"Invalid dimension name '{d.get('name')}'.")
            continue
        if n.upper() in RESERVED:
            errors.append(f"Dimension name '{n}' is a reserved word. Rename it (e.g. call_{n}).")
        if n in dim_names or n == "activity_type":
            errors.append(f"Dimension name '{n}' is duplicated or reserved for the generated activity_type dimension.")
        dim_names.add(n)
        d["attributes"] = [snake(a) for a in d.get("attributes", [])]
        if len(set(d["attributes"])) != len(d["attributes"]):
            errors.append(f"Dimension '{n}' has duplicate attributes.")
        if not d.get("sources"):
            errors.append(f"Dimension '{n}' has no sources.")
        for s in d.get("sources", []):
            s["table"] = str(s.get("table", "")).upper()
            if s["table"] not in kept:
                errors.append(f"Dimension '{n}' uses {s['table']}, which is not a kept table.")
            s["attributes"] = {snake(k): v for k, v in (s.get("attributes") or {}).items()}
            for a in d["attributes"]:
                if a not in s["attributes"]:
                    errors.append(f"Dimension '{n}', source {s['table']}: attribute '{a}' has no expressions.")
            _check_exprs(errors, f"dimension '{n}'", [s.get("code_expr"), s.get("dscr_expr")]
                         + [e for v in s["attributes"].values() for e in (v.get("code_expr"), v.get("dscr_expr"))])

    measure_names = set()
    for m in spec.get("measures", []):
        m["name"] = snake(m.get("name", ""))
        m["table"] = str(m.get("table", "")).upper()
        if not m["name"] or m["name"].endswith("_code") or m["name"] == "activity_count":
            errors.append(f"Invalid measure name '{m['name']}' (must not end in _code or be activity_count).")
        if m["name"] in measure_names:
            errors.append(f"Measure '{m['name']}' is duplicated.")
        measure_names.add(m["name"])
        if m["table"] not in kept:
            errors.append(f"Measure '{m['name']}' uses {m['table']}, which is not a kept table.")
        _check_exprs(errors, f"measure '{m['name']}'", [m.get("expr")])

    return spec, errors


def _check_exprs(errors: list[str], where: str, exprs: list) -> None:
    for e in exprs:
        if not e or not str(e).strip():
            errors.append(f"{where}: an expression is empty.")
        elif FORBIDDEN.search(str(e)):
            errors.append(f"{where}: expression must be a plain SQL expression: {e}")
