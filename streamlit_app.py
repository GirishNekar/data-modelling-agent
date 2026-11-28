import json
import re

import pandas as pd
import streamlit as st

from agent.graph import run_agent
from agent.profiler import IDENT, parse_table_lines
from agent.rules import RuleSettings
from agent.sqlgen import build_script, build_selects, dimension_columns, validation_sql

MODELS = ["claude-sonnet-4-5", "llama3.1-70b"]
EXAMPLE = """DATA_MODELLING_SANDBOX.ODP_MERZ_SANDBOX.MERZ_FIELD_OCE__CALL__C: ID, OWNERID, NAME, OCE__CALLDATETIME__C, OCE__CALLADDRESS__C, OCE__CALLPLAN__C, OCE__CHANNEL__C
DATA_MODELLING_SANDBOX.ODP_MERZ_SANDBOX.MERZ_FIELD_OCE__CALLPRESENTATION__C: ID, OCE__CALL__C, NAME, OCE__ACCOUNTTERRITORIES__C
DATA_MODELLING_SANDBOX.ODP_MERZ_SANDBOX.MERZ_FIELD_OCE__CALLMESSAGE__C: ID, NAME, OCE__CALLSTATUS__C, OCE__CALL__C, OCE__CATEGORY__C, OCE__MESSAGEGROUP__C, OCE__PRODUCTMESSAGE__C
DATA_MODELLING_SANDBOX.ODP_MERZ_SANDBOX.MERZ_FIELD_OCE__CALLDISCUSSION__C: ID, NAME, OCE__AMOUNT__C, OCE__CALL__C, OCE__NOTES__C, OCE__TOPIC__C, OCE__TYPE__C
DATA_MODELLING_SANDBOX.ODP_MERZ_SANDBOX.MERZ_FIELD_OCE__CALLDETAIL__C: ID, NAME, OCE__ACCOUNTTERRITORIES__C, OCE__BRAND__C, OCE__CALL__C"""

st.set_page_config(page_title="Data modelling agent", layout="wide")


@st.cache_resource
def get_session():
    return st.connection("snowflake").session()


if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.build_result = None

with st.sidebar:
    st.header("Rules")
    fact_prefix = st.text_input("Fact table prefix (abc)", "oce")
    fact_suffix = st.text_input("Fact table suffix", "_agg0")
    unknown_code = st.text_input("Unknown member code", "-1")
    st.caption(
        "Fact: `<prefix>_<name>_agg0` with only `_code` columns and measures. "
        "Dimensions: `<dim>_code`, `<dim>_dscr`, `<dim>_<attribute>_code`, `<dim>_<attribute>_dscr`. "
        "No measure in the data: `activity_count = 1`. Star schema, one fact."
    )
    st.header("Model")
    model = st.selectbox("LLM (Snowflake Cortex)", MODELS)

settings = RuleSettings(fact_prefix=fact_prefix, fact_suffix=fact_suffix, unknown_code=unknown_code)


def public_mode() -> bool:
    """Public deployments set public_mode = true in secrets: the app then never writes to Snowflake."""
    try:
        return bool(st.secrets.get("public_mode", False))
    except FileNotFoundError:
        return False


VIEWS = ["Tables and links", "Diagram", "Columns", "SQL"] + ([] if public_mode() else ["Build"])

st.title(":material/schema: Data modelling agent")
st.caption("Give it source tables and a use case. It links the tables, drops what isn't needed and designs a star schema using your rules.")

with st.form("inputs"):
    tables_text = st.text_area(
        "Source tables, one per line: `DATABASE.SCHEMA.TABLE: COLUMN, COLUMN` (columns optional)",
        EXAMPLE, height=180, key="tables_text",
    )
    use_case = st.text_input("Use case", placeholder="Optional, e.g. call activity by brand, rep and channel")
    submitted = st.form_submit_button("Design model", icon=":material/auto_awesome:", type="primary", key="design")

if submitted:
    try:
        inputs = parse_table_lines(tables_text)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    with st.status("Working…", expanded=True) as status:
        try:
            state = run_agent(get_session(), inputs, use_case, model, settings, on_step=st.write)
        except Exception as e:
            status.update(label="Failed", state="error")
            st.error(f"{type(e).__name__}: {e}")
            st.stop()
        ok = not state.get("errors")
        status.update(label="Model designed" if ok else "Could not produce a valid model",
                      state="complete" if ok else "error", expanded=not ok)
    st.session_state.result = {"state": state, "settings": settings}
    st.session_state.build_result = None

result = st.session_state.result
if not result:
    st.stop()

state, rs = result["state"], result["settings"]
spec = state.get("spec", {})
if state.get("errors"):
    st.error("\n".join(f"- {e}" for e in state["errors"]), title="The design still has problems after retries")
    with st.expander("Raw design"):
        st.json(spec)
    st.stop()

fact = spec["fact_table"]
kept = [t for t in spec["tables"] if t["role"] in ("parent", "child")]
excluded = [t for t in spec["tables"] if t["role"] == "excluded"]

with st.container(horizontal=True):
    st.metric("Fact table", fact, border=True)
    st.metric("Dimensions", len(spec["dimensions"]) + 1, border=True)
    st.metric("Tables used", f"{len(kept)} of {len(spec['tables'])}", border=True)
    st.metric("Measures", len(spec["measures"]) + 1, border=True)

st.info(spec.get("summary", ""), title=f"Grain: {spec.get('grain', '')}")

view = st.segmented_control(
    "View", VIEWS, default="Tables and links",
    label_visibility="collapsed", key="view",
)

if view == "Tables and links":
    joins = {j["child_table"]: j for j in state.get("joins", [])}
    rows = []
    for t in spec["tables"]:
        j = joins.get(t["table"])
        rows.append({
            "Table": t["table"].split(".")[-1], "Role": t["role"], "Join column": t.get("join_column", ""),
            "Activity type": t.get("activity_type_code", ""),
            "Rows matching parent": f"{j['matched_rows']:,} of {j['child_rows']:,} ({j['match_pct']}%)" if j else "",
            "Reason": t.get("reason", ""),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Source tables, their role and how they link")
    low = [j for j in joins.values() if j["match_pct"] < 95]
    if low:
        st.warning(", ".join(f"{j['child_table'].split('.')[-1]} ({j['match_pct']}%)" for j in low),
                   title="Some child rows don't find their parent; they map to the Unknown member")
    if spec.get("excluded_columns"):
        st.subheader("Columns left out")
        st.dataframe(pd.DataFrame(spec["excluded_columns"]), hide_index=True, alt="Columns not used")
    if spec.get("assumptions"):
        st.subheader("Assumptions")
        st.markdown("\n".join(f"- {a}" for a in spec["assumptions"]))

elif view == "Diagram":
    def node(name, cols, color):
        body = "".join(f'<TR><TD ALIGN="LEFT">{c}</TD></TR>' for c in cols)
        return (f'"{name}" [shape=plain label=<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="4">'
                f'<TR><TD BGCOLOR="{color}"><B>{name}</B></TD></TR>{body}</TABLE>>];')
    dims = [{"name": "activity_type", "attributes": []}] + spec["dimensions"]
    fact_cols = [f"{d['name']}_code" for d in dims] + ["activity_count"] + [m["name"] for m in spec["measures"]]
    dot = ["digraph G { graph [layout=neato overlap=false sep=\"+20\"]; node [fontname=Helvetica fontsize=10];",
           node(fact, fact_cols, "#FFD966")]
    for d in dims:
        dot.append(node(d["name"], dimension_columns(d), "#BDD7EE"))
        dot.append(f'"{d["name"]}" -> "{fact}" [arrowhead=crow];')
    dot.append("}")
    st.graphviz_chart("\n".join(dot), height=700)

elif view == "Columns":
    rows = [{"Table": fact, "Type": "fact", "Column": f"{d['name']}_code", "Meaning": f"Links to {d['name']}"}
            for d in [{"name": "activity_type"}] + spec["dimensions"]]
    rows.append({"Table": fact, "Type": "fact", "Column": "activity_count", "Meaning": "1 per row"})
    rows += [{"Table": fact, "Type": "fact", "Column": m["name"], "Meaning": m.get("description", m["expr"])}
             for m in spec["measures"]]
    for d in spec["dimensions"]:
        for c in dimension_columns(d):
            rows.append({"Table": d["name"], "Type": "dimension", "Column": c, "Meaning": d.get("description", "")})
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="All columns in the star schema")

elif view == "SQL":
    target_hint = st.text_input("Target schema for the script", "DATA_MODELLING_SANDBOX.AGENT_OUTPUT", key="sql_target")
    script = build_script(spec, rs, target_hint)
    st.download_button("Download SQL", script, file_name=f"{fact}.sql", icon=":material/download:")
    st.download_button("Download design (JSON)", json.dumps(spec, indent=2), file_name=f"{fact}.json",
                       icon=":material/data_object:")
    st.code(script, language="sql")

elif view == "Build" and not public_mode():
    target = st.text_input("Build into schema (DATABASE.SCHEMA)", "DATA_MODELLING_SANDBOX.AGENT_OUTPUT", key="build_target")
    st.warning(f"This creates or replaces {len(spec['dimensions']) + 2} tables in {target}.", title="Review before building")
    if st.button("Approve and build", icon=":material/construction:", type="primary", key="build"):
        parts = target.split(".")
        if len(parts) != 2 or not all(IDENT.match(p) for p in parts):
            st.error("Use DATABASE.SCHEMA without quotes.")
            st.stop()
        session = get_session()
        with st.spinner("Building tables…"):
            try:
                session.sql(f"CREATE SCHEMA IF NOT EXISTS {target}").collect()
                for name, sql in build_selects(spec, rs):
                    session.sql(f"CREATE OR REPLACE TABLE {target}.{name} AS\n{sql}").collect()
                checks = session.sql(validation_sql(spec, rs, target)).to_pandas()
                counts = session.sql(
                    f"SELECT activity_type_code, COUNT(*) AS fact_rows FROM {target}.{fact} GROUP BY 1 ORDER BY 1"
                ).to_pandas()
                st.session_state.build_result = {"target": target, "checks": checks, "counts": counts}
            except Exception as e:
                st.session_state.build_result = {"target": target, "error": str(e)}

    build = st.session_state.build_result
    if build:
        if "error" in build:
            st.error(build["error"], title="Build failed")
        else:
            failed = build["checks"][build["checks"].iloc[:, 1] != 0]
            if failed.empty:
                st.success(f"All {len(build['checks'])} checks passed.", title=f"Built in {build['target']}")
            else:
                st.error(f"{len(failed)} check(s) failed.", title=f"Built in {build['target']}")
            left, right = st.columns(2)
            left.dataframe(build["checks"], hide_index=True, alt="Validation checks")
            right.dataframe(build["counts"], hide_index=True, alt="Fact rows by activity type")
