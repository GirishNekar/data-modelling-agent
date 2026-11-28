"""LangGraph workflow: profile -> design (LLM) -> enforce rules -> compile check -> (retry) -> done."""

import json
import re
from typing import Any, TypedDict

try:
    from langgraph.graph import END, StateGraph
except ImportError:  # Streamlit in Snowflake on a trial account cannot install from PyPI
    StateGraph = None

from agent.profiler import check_join, profile_table
from agent.rules import RuleSettings, enforce
from agent.sqlgen import build_selects

MAX_ATTEMPTS = 3

SYSTEM_PROMPT = """You are a senior dimensional data modeller for CRM field-activity data.
Design ONE star schema (one fact table, many dimension tables) from the source tables below.

NEVER mention any company, vendor, client or product name (software, CRM platform, pharmaceutical
company, etc.) in any text you write: summary, grain, reasons, descriptions, assumptions. Describe the
data generically, e.g. "field sales activity" or "CRM call data". Table and column names are fine in
expressions and "table" fields.

USE CASE: {use_case}

HOW TO WORK
1. Decide how the tables link. Exactly one table is the "parent" (e.g. the call). Every kept "child" links to
   the parent through a foreign-key column. Pick join_column = the parent's primary key for the parent, and the
   foreign key for each child. Use the profile (filled %, distinct counts, samples) to decide.
2. Decide whether each table is needed for the use case. Mark a table "excluded" if its columns are empty
   or add nothing, and give the reason. Also list columns you leave out (free text, record numbers, empty columns).
3. Fact grain: one row per parent record plus one row per child record. Child tables are stacked, never joined
   to each other. Each kept table gets an activity_type_code (e.g. CALL, DETAIL, MESSAGE) and a description.
4. Dimensions: every descriptive field becomes a dimension or an attribute of a dimension.
   - A dimension has a code and a description. Attributes also have a code and a description.
   - If only an ID exists and no lookup table, use the ID as both code and description.
   - Put attributes that depend on the dimension value (city/state/country of an address, category of a
     product message, month/year of a date) in that dimension's attributes.
   - Derive useful parts, e.g. a date dimension from a timestamp (code YYYYMMDD) with month and year attributes,
     or city/state/country parsed from an address.
   - Include a dimension for the parent record itself (code = its ID, description = its name/number).
   - Owner / user / rep IDs (e.g. OWNERID) are who did the activity: always keep them as a "rep" dimension.
   - Foreign keys to other objects (call plan, product, account) are dimensions even when only the ID exists.
   - Dimension names are short singular snake_case nouns (channel, brand, territory). Never reserved SQL words
     such as date, user, call, time, table: use call_date, rep, call_record instead.
   - A dimension can draw its values from more than one table (e.g. territory from two child tables):
     add one entry in "sources" per table.
5. Measures: only numeric columns that make sense to add up. If there are none, return an empty list;
   a count of 1 per row (activity_count) is always added automatically.

EXPRESSION RULES
- Every *_expr is ONE Snowflake SQL expression evaluated against a single row of that source table, aliased s
  (e.g. s.OCE__CHANNEL__C, UPPER(REPLACE(TRIM(s.OCE__CHANNEL__C), ' ', '_')),
  TO_CHAR(TO_DATE(TRY_TO_TIMESTAMP_TZ(s.OCE__CALLDATETIME__C)), 'YYYYMMDD')).
- Use only the listed columns. No subqueries, no semicolons, no comments.
- Codes must be stable, upper-case-ish keys; descriptions readable text. Blank/NULL codes become Unknown automatically.
- For a code derived from an address use MD5(UPPER(TRIM(s.<col>))). For parsing parts of a comma-separated
  value use SPLIT(...) and ARRAY_SIZE(...) and guard short arrays with CASE.

DO NOT name the fact table or columns: the system adds the naming rules. Give only fact_base_name (e.g. call_activity).

SOURCE TABLES (profiled from Snowflake)
{profiles}
{feedback}
Return ONLY a JSON object, no markdown, in exactly this shape:
{{
  "summary": "2-4 sentences on the model",
  "grain": "one sentence",
  "fact_base_name": "call_activity",
  "tables": [
    {{"table": "DB.SCHEMA.TABLE", "role": "parent|child|excluded", "join_column": "ID",
      "links_to": "parent table column the join_column matches, empty for parent",
      "activity_type_code": "CALL", "activity_type_dscr": "Call", "reason": "why kept or excluded"}}
  ],
  "excluded_columns": [{{"table": "DB.SCHEMA.TABLE", "column": "COL", "reason": "..."}}],
  "dimensions": [
    {{"name": "location", "description": "where the call happened", "attributes": ["city", "state"],
      "sources": [
        {{"table": "DB.SCHEMA.TABLE", "code_expr": "...", "dscr_expr": "...",
          "attributes": {{"city": {{"code_expr": "...", "dscr_expr": "..."}},
                          "state": {{"code_expr": "...", "dscr_expr": "..."}}}}}}
      ]}}
  ],
  "measures": [{{"name": "discussion_amount", "table": "DB.SCHEMA.TABLE", "expr": "s.OCE__AMOUNT__C",
                 "description": "..."}}],
  "assumptions": ["..."]
}}"""


class State(TypedDict, total=False):
    inputs: list
    use_case: str
    model: str
    settings: RuleSettings
    session: Any
    profiles: list
    spec: dict
    errors: list
    attempts: int
    joins: list
    selects: list
    log: list


def _log(state: State, msg: str) -> list:
    return state.get("log", []) + [msg]


def profile_node(state: State) -> State:
    profiles = []
    log = state.get("log", [])
    for item in state["inputs"]:
        p = profile_table(state["session"], item["table"], item["columns"])
        profiles.append(p)
        log = _log({**state, "log": log}, f"Profiled {item['table']}: {p['row_count']:,} rows, {len(p['columns'])} columns")
    return {"profiles": profiles, "log": log}


def design_node(state: State) -> State:
    attempt = state.get("attempts", 0) + 1
    feedback = ""
    if state.get("errors"):
        feedback = (
            "\nYOUR PREVIOUS DESIGN HAD THESE PROBLEMS. FIX ALL OF THEM AND RETURN THE FULL JSON AGAIN:\n- "
            + "\n- ".join(state["errors"])
            + "\nPrevious design:\n" + json.dumps(state.get("spec", {}))[:12000] + "\n"
        )
    prompt = SYSTEM_PROMPT.format(
        use_case=state.get("use_case") or "No specific use case: model everything the data supports.",
        profiles=json.dumps(state["profiles"], default=str, indent=1),
        feedback=feedback,
    )
    log = _log(state, f"Designing the model with {state['model']} (attempt {attempt})")
    raw = state["session"].sql(
        "SELECT AI_COMPLETE(?, ?, {'temperature': 0, 'max_tokens': 8192})",
        params=[state["model"], prompt],
    ).collect()[0][0]
    try:
        spec = _parse_json(raw)
    except ValueError as e:
        return {"spec": state.get("spec", {}), "errors": [f"Response was not valid JSON: {e}"], "attempts": attempt, "log": log}
    return {"spec": _scrub_names(spec), "errors": [], "attempts": attempt, "log": log}


# Company / vendor names that must never appear in generated prose. Only matched as whole words,
# so identifiers such as MERZ_FIELD_OCE__CALL__C (needed by the SQL) are left untouched.
_NAME_PATTERN = re.compile(
    r"(?<![\w.])(?:IQVIA(?:\s+OCE)?|Veeva(?:\s+CRM)?|Salesforce(?:[-\s]style)?|Merz|OCE)(?!\w|\.\w)"
    r"(?:'s)?\s*",
    flags=re.IGNORECASE,
)
_PROSE_KEYS = {"summary", "grain", "reason", "description", "assumptions", "activity_type_dscr"}


def _clean_text(text: str) -> str:
    text = _NAME_PATTERN.sub("", text)
    text = re.sub(r"\b(in|from|by|of)\s+([,.;)])", r"\2", text)  # "captured in ." -> "captured."
    text = re.sub(r"\(\s*,?\s*\)", "", text)
    text = re.sub(r"\s{2,}", " ", text).replace(" ,", ",").replace(" .", ".")
    text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text.strip())
    return text


def _scrub_names(value, key: str = ""):
    """Remove company names from the human-readable fields of the LLM's design."""
    if isinstance(value, dict):
        return {k: _scrub_names(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_names(v, key) for v in value]
    if isinstance(value, str) and key in _PROSE_KEYS:
        return _clean_text(value)
    return value


def rules_node(state: State) -> State:
    if state.get("errors"):
        return {}
    spec, errors = enforce(state["spec"], state["profiles"], state["settings"])
    log = _log(state, "Applied naming rules" + (f": {len(errors)} problem(s)" if errors else ""))
    return {"spec": spec, "errors": errors, "log": log}


def compile_node(state: State) -> State:
    """EXPLAIN every generated SELECT so bad expressions are caught before anything is built."""
    if state.get("errors"):
        return {}
    spec, session = state["spec"], state["session"]
    errors, selects = [], build_selects(spec, state["settings"])
    for name, sql in selects:
        try:
            session.sql(f"EXPLAIN USING TEXT {sql}").collect()
        except Exception as e:  # Snowflake compile errors
            errors.append(f"SQL for '{name}' does not compile: {str(e).splitlines()[0][:400]}")
    log = _log(state, "Compiled the SQL" + (f": {len(errors)} error(s)" if errors else ": all statements compile"))
    if errors:
        return {"errors": errors, "log": log}

    parent = next(t for t in spec["tables"] if t["role"] == "parent")
    joins = [
        check_join(session, t["table"], t["join_column"], parent["table"], parent["join_column"])
        for t in spec["tables"] if t["role"] == "child"
    ]
    log = _log({**state, "log": log}, "Checked how well each child table joins to the parent")
    return {"selects": selects, "joins": joins, "errors": [], "log": log}


def _route(state: State) -> str:
    if not state.get("errors"):
        return "done"
    return "retry" if state.get("attempts", 0) < MAX_ATTEMPTS else "done"


def _parse_json(raw) -> dict:
    text = raw if isinstance(raw, str) else json.dumps(raw)
    try:
        text = json.loads(text) if text.startswith('"') else text
    except ValueError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError("no JSON object found")
    return json.loads(m.group(0))


def build_graph():
    g = StateGraph(State)
    g.add_node("profile", profile_node)
    g.add_node("design", design_node)
    g.add_node("rules", rules_node)
    g.add_node("compile", compile_node)
    g.set_entry_point("profile")
    g.add_edge("profile", "design")
    g.add_edge("design", "rules")
    g.add_edge("rules", "compile")
    g.add_conditional_edges("compile", _route, {"retry": "design", "done": END})
    return g.compile()


def _stream_without_langgraph(state: State):
    """Same nodes and routing as build_graph(), for runtimes where LangGraph isn't installed."""
    state = {**state, **profile_node(state)}
    yield state
    while True:
        for node in (design_node, rules_node, compile_node):
            state = {**state, **node(state)}
            yield state
        if _route(state) == "done":
            return


def run_agent(session, inputs, use_case, model, settings, on_step=None) -> State:
    """Stream the graph so progress callbacks run on the caller's thread (Streamlit needs that)."""
    state: State = {
        "session": session, "inputs": inputs, "use_case": use_case, "model": model,
        "settings": settings, "attempts": 0, "log": [], "errors": [],
    }
    shown = 0
    steps = build_graph().stream(state, stream_mode="values") if StateGraph else _stream_without_langgraph(state)
    for state in steps:
        for msg in state.get("log", [])[shown:]:
            if on_step:
                on_step(msg)
        shown = len(state.get("log", []))
    return state
