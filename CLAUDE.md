# CLAUDE.md — Agentic Data Cleaner v2

This file is read by Claude Code at session start. It documents everything needed to work on this codebase effectively.

---

## Project Purpose

MCP server for automated data cleaning. AI agents (MAEDA, Claude Desktop, Cursor) call the four exposed MCP tools to profile, plan, clean, and validate tabular datasets. The server supports CSV, Excel, TSV, JSON, JSONL, and Parquet. No GUI; all interaction is via tool-calls.

---

## Architecture

The pipeline runs in two stages via `agent/runner.py::run_two_stage()`:

**Stage 1 — Profile**
- `mcp_server/tools/profiling.py` reads the dataset and emits a profiling report: per-column stats, detected issues, duplicate info, outlier info.

**Stage 2 — Plan + Execute**
- `agent/planner.py` (`CleaningPlanner`) reads the profiling report and emits a JSON plan (list of steps, each with `mcp_tool`, `params`, `decision`, `effects`).
- Alternatively, `agent/llm_planner.py` (`LLMPlanner`) generates the plan via an LLM call (same output contract).
- `agent/executor.py` iterates the plan steps and calls each tool via `mcp_server/client.py` (`MCPClient`).
- Each tool in `mcp_server/tools/<name>.py` receives `(dataset_path, params, run_dir)` and returns a result dict.
- After execution, `mcp_server/tools/generate_scorecard.py` scores the result; if `max_rounds > 1`, the runner feeds the scorecard back into planning for another round.

**Artifact layout** — every run writes to `artifacts/runs/<run_id>/`:
- `profiling_report.json`
- `cleaning_plan.json`
- `data/` — versioned dataset snapshots
- `diffs/` — per-step diffs
- `scorecard.json`
- `manifest.json` — index of all paths produced

---

## Key Files

| Path | Role |
|---|---|
| `mcp_server/mcp_app.py` | FastMCP server; defines the 4 MAEDA tools and 5 internal tools |
| `mcp_server/tools/profiling.py` | Core profiler — detects issues, computes column stats |
| `mcp_server/tools/_utils.py` | Shared helpers: `ingest_dataset`, diff utilities |
| `mcp_server/client.py` | `MCPClient` — in-process tool dispatcher used by the executor |
| `agent/planner.py` | Deterministic rule-based planner (`CleaningPlanner`) |
| `agent/llm_planner.py` | LLM-driven planner (`LLMPlanner`) |
| `agent/executor.py` | Iterates plan steps and calls tools |
| `agent/runner.py` | `run_two_stage()` — top-level entry point for the full pipeline |
| `agent/contracts/plan.py` | Pydantic models for the plan schema; `AVAILABLE_TOOLS` list |
| `agent/skill_registry.py` | Loads `skills/*.yaml`; provides tool metadata to the planner |
| `cli/main.py` | CLI entry point — wraps `run_two_stage()` |
| `app_streamlit.py` | Streamlit web UI |
| `tests/` | pytest suite (284 tests) |

---

## Adding a New Cleaning Tool

Follow all five steps. Missing any one will break planning or execution.

1. **Create the tool module** at `mcp_server/tools/<name>.py` with:
   ```python
   def run(dataset_path: str, params: dict, run_dir: str) -> dict:
       ...
   ```
   Return at minimum `{"output_dataset_path": ..., "diff_path": ...}`.

2. **Create the skill definition** at `skills/<name>.yaml`:
   ```yaml
   name: <name>
   mcp_tool: <name>
   description: "..."
   params_schema: { ... }
   effects:
     produces_new_dataset_version: true
     produces_diff: true
   ```

3. **Register in `mcp_server/client.py`** — add the tool name to `TOOL_ALIASES` so `MCPClient` can dispatch it.

4. **Register in `agent/contracts/plan.py`** — add the tool name to `DATA_MUTATING_TOOLS` if it writes a new dataset version, otherwise to `READ_ONLY_TOOLS`. `AVAILABLE_TOOLS` is built from these.

5. **Wire into `agent/planner.py`** — three edits:
   - Add a `_has_<name>()` method that reads the profiling report and returns `True` when the tool should fire.
   - Add a `_add_<name>_step()` method that builds the step dict.
   - Call both inside `build_plan()` in the correct canonical order (see below).

---

## Pipeline Step Order

The planner always emits steps in this order. Maintain it when adding new tools.

```
clean_strings → coerce_types → normalize_schema → handle_missing
    → normalize_dates → deduplicate → handle_outliers
```

Later steps depend on earlier ones (e.g., `handle_missing` after `coerce_types` so numeric imputation works on correctly typed columns).

---

## Testing

```bash
pytest tests/ -v
```

284 tests. Run the full suite before pushing. Individual modules:

```bash
pytest tests/test_profiling.py -v
pytest tests/test_planner.py -v
pytest tests/test_tools.py -v
```

---

## Running Locally

**stdio mode** (Claude Desktop / subprocess clients):
```bash
python -m mcp_server.mcp_app
```

**HTTP mode** (MAEDA / any HTTP client):
```bash
python -m mcp_server.mcp_app --transport http --port 8001
# Endpoint: POST http://localhost:8001/mcp
# Headers:  Content-Type: application/json
#           Accept: application/json, text/event-stream
```

Port 8001 is this service's assigned port in the three-project ecosystem integration plan (rag-framework takes 8002); the server's own `--port` default is still 8000, so pass `--port 8001` explicitly when running alongside MAEDA/rag-framework.

**CLI** (direct pipeline, no MCP client needed):
```bash
python -m cli.main --dataset data.csv --planner rule --max-rounds 2
```

**Environment** — copy `.env.example` to `.env`. Set `ANTHROPIC_API_KEY` only when `PLANNER_MODE=llm`. The rule-based planner requires no API key.
