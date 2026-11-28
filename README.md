# Data Modelling Agent

An AI agent that designs a **star schema** from source tables and your modelling rules. Give it table names and a use case; it profiles the tables, works out how they link, drops what isn't needed, designs one fact table and its dimensions, and generates tested SQL.

Built with **Streamlit**, **LangGraph** and **Snowflake Cortex** (`claude-sonnet-4-5` through `AI_COMPLETE`).

## What it does

1. **Profile**: runs `DESCRIBE` and samples rows to find columns, fill rates and join keys (for example `OCE__CALL__C = CALL.ID`).
2. **Design**: the LLM decides the links, what to drop and why, the grain, the dimensions, attributes and measures.
3. **Apply rules** (enforced in code, so naming never drifts):
   - fact table named `<prefix>_<name>_agg0`
   - dimension columns `<dim>_code` / `<dim>_dscr` and `<dim>_<attr>_code` / `<dim>_<attr>_dscr`
   - only codes and measures in the fact; `activity_count = 1` when the data has no measure
   - an Unknown `-1` row in every dimension; one fact, star schema
4. **Generate SQL**: DDL and load SQL. Every statement is compiled first; errors go back to the LLM to fix, up to 3 times.
5. **Build on approval** (Build tab): creates the tables in a sandbox schema and runs the validation checks.

Example result on the OCE call tables: `oce_call_activity_agg0` with 26 rows (no rows lost), 16 dimensions, all checks passing.

## Project layout

```
streamlit_app.py      UI: inputs, rules sidebar, Tables / Diagram / Columns / SQL / Build views
agent/graph.py        LangGraph workflow (falls back to a built-in runner when LangGraph isn't installed)
agent/profiler.py     Reads table structure and sample data from Snowflake
agent/rules.py        Naming and modelling rules
agent/sqlgen.py       DDL, load SQL and validation checks
snowflake.yml         Streamlit in Snowflake deployment manifest
```

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # then fill in your Snowflake login
streamlit run streamlit_app.py
```

`.streamlit/secrets.toml` is git-ignored. Never commit a real copy.

## Deploy

- **Streamlit Community Cloud**: create an app from this repo (`streamlit_app.py`), and paste your secrets under **Advanced settings → Secrets**. Set `public_mode = true` to hide the Build tab so the public app never writes to Snowflake, and use a read-only Snowflake role.
- **Streamlit in Snowflake**: `snow streamlit deploy --replace` using `snowflake.yml`. LangGraph isn't installed there on trial accounts, so the built-in runner is used.
