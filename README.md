# Agentic Data Cleaner v2

An MCP (Model Context Protocol) server that exposes data cleaning as structured tool-calls so AI agents can clean datasets programmatically — no GUI, no scripts, just function calls. MAEDA, Claude Desktop, Cursor, or any MCP-compatible client can call `profile_dataset`, `get_cleaning_plan`, `clean_dataset`, and `validate_quality` to orchestrate a full cleaning pipeline over any CSV, Excel, TSV, JSON, JSONL, or Parquet file. The server handles everything internally: profiling, rule-based or LLM-driven planning, and execution across seven cleaning operations.

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env          # fill in ANTHROPIC_API_KEY if using LLM planner

python -m mcp_server.mcp_app --transport http --port 8000   # MAEDA / HTTP clients
python -m mcp_server.mcp_app                                # Claude Desktop / stdio
```

---

## The 4 MAEDA Tools

| Tool | Required args | Optional args | Returns |
|---|---|---|---|
| `profile_dataset` | `dataset_path` | — | `row_count`, `column_count`, `columns[]`, `quality_issues[]`, `duplicates`, `outliers` |
| `get_cleaning_plan` | `dataset_path` | `planner_mode` (`rule`/`llm`) | `steps[]` with operation, target_column, rationale, estimated_impact; `plan_path` |
| `clean_dataset` | `dataset_path` | `plan` (JSON string), `planner_mode`, `max_rounds` | `cleaned_path`, `changes_summary`, `rows_affected` (row-count delta only), `impact` (diff-based: `cells_changed`/`rows_modified`/…), `original_rows`, `cleaned_rows`, `executed_steps[]` |
| `validate_quality` | `dataset_path` | — | `passed` (bool), `score` (0–1), `issues[]`, `details` |

**Canonical workflow:**

```
profile_dataset → get_cleaning_plan → clean_dataset(plan=...) → validate_quality
```

Call `get_cleaning_plan` first to inspect and optionally modify the plan before passing it as a JSON string to `clean_dataset`. Skip `get_cleaning_plan` to let the server auto-generate the plan inline.

---

## What It Actually Cleans

| Operation | What it does | Triggered when |
|---|---|---|
| `clean_strings` | Trims whitespace, converts `"N/A"`/`"null"`/`"-"` to real NaN, normalizes casing | Pseudo-nulls or whitespace detected |
| `coerce_types` | Converts object columns to numeric or datetime | `looks_numeric` or `looks_date` columns detected |
| `normalize_schema` | Column names to snake_case | Inconsistent column naming detected |
| `handle_missing` | Fills NaN using median/mean/mode/KNN per column type | Any null values present |
| `normalize_dates` | Standardizes date formats to ISO 8601 | Mixed date formats detected |
| `deduplicate` | Removes exact or fuzzy duplicate rows | Duplicate rows detected |
| `handle_outliers` | Clips/flags/removes outliers using quantile/IQR/z-score | IQR outliers detected |

---

## Configuration

Copy `.env.example` to `.env` and set:

| Variable | Default | Description |
|---|---|---|
| `PLANNER_MODE` | `rule` | `rule` for deterministic planner, `llm` for LLM-driven |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | Any model supported by litellm (Claude, GPT-4o, Ollama) |
| `ANTHROPIC_API_KEY` | — | Required when `PLANNER_MODE=llm` and using Anthropic models |

---

## CLI Usage

```bash
python -m cli.main --dataset data.csv --planner rule --max-rounds 2
```

| Flag | Default | Description |
|---|---|---|
| `--dataset` | `demo_data/crm_export_dirty.csv` | Path to the input file |
| `--planner` | env var or `rule` | `rule` or `llm` |
| `--max-rounds` | `1` | Max auto-feedback cleaning rounds |
| `--review` | off | Enable human-in-the-loop plan review before execution |

Output is written to `artifacts/runs/<run_id>/` and the summary is printed as JSON.

---

## Streamlit UI

```bash
streamlit run app_streamlit.py
```

Upload a file, inspect the profiling report, review the plan, and download the cleaned dataset — all in the browser.

---

## MAEDA Integration

Start the server in HTTP mode:

```bash
python -m mcp_server.mcp_app --transport http --port 8000
```

Send JSON-RPC requests to:

```
POST http://localhost:8000/mcp
Content-Type: application/json
Accept: application/json, text/event-stream
```

MAEDA discovers all four tools automatically via the MCP tool-listing protocol. No additional configuration is required on the server side.

---

## Running Tests

```bash
pytest tests/ -v
```

The test suite covers profiling, planning, all cleaning tools, and MCP tool contracts (284 tests).
