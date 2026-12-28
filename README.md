# Agentic Data Cleaner v2

An MCP (Model Context Protocol) server that exposes data cleaning as structured tool-calls so AI agents can clean datasets programmatically — no GUI, no scripts, just function calls. MAEDA, Claude Desktop, Cursor, or any MCP-compatible client can call `profile_dataset`, `get_cleaning_plan`, `clean_dataset`, and `validate_quality` to orchestrate a full cleaning pipeline over any CSV, Excel, TSV, JSON, JSONL, or Parquet file. The server handles everything internally: profiling, rule-based or LLM-driven planning, and execution across seven cleaning operations.

> **Update (2026-11-17): what changed since this README was written (2026-08-22).**
> The original text below is kept as written. Where it no longer matches the code, a
> note marked **Update** says what changed.
>
> - **New quality contract, version 2.** `profile_dataset` and `validate_quality` now
>   return `quality_contract_version: "2"`, a `has_critical_issues` flag, and
>   intent-scoped quality scores. MAEDA checks the version and treats a mismatch as an
>   error.
> - **New arguments** on the four tools: `run_id`, `artifact_root` and (on all but
>   `get_cleaning_plan`) `intent`. See the table notes below.
> - **New `health` tool** that reports the contract version, which planner modes are
>   actually usable, and whether an API key is present (never the key itself).
> - **Risk tiers and lineage.** `clean_dataset` returns an `execution_plan` in which each
>   step carries `risk_tier` (`safe` / `lossy_reversible` / `high_risk`), the reason it
>   was escalated, a rollback reference and diff-based impact.
> - **Test count** is now 512, not 284.
> - **How it was used in MAEDA's phase 4 experiment** (2026-11): see
>   [Used in MAEDA's phase 4 experiment](#update-used-in-maedas-phase-4-experiment) at
>   the end of this file.

## Version 2: changes for MAEDA V2

V1 and V2 are the two versions of [MAEDA](https://github.com/UrBaneee/MAEDA), a data-analysis agent that uses this server. The "v2" in this repository's name is older and unrelated.

**What changed since commit `1b1b898`, the cleaner MAEDA V1 used.** A request can now carry *constraints*. When it does:

- The server enforces what may be written, removed or renamed. Outliers are never clipped or removed, and blank numbers never get a column's median or mean.
- The caller can declare a *unit-price rule* (amount = quantity x a group's usual price). If the data passes its consistency check, the rule can fill blank amounts and repair some amounts that are ten, a hundred or a thousand times too large or small.
- Amounts written as text (currency marks, separators) become numbers when they have only one reading.

**Cleaning result** (MAEDA V2 system, with Claude Haiku 5.5 both answering and planning the cleaning; V1's 119 numeric questions on dirty data, 3 runs per setup):

| Setup | Average correct, of 119 |
|---|---|
| No cleaning | 31.7 |
| The model decides whether to clean | 36.3 |
| Always clean first | 105 |
| Clean input (reference) | 118.3 |

Limits:

- The errors here (blank and ten-times-too-large amounts) are the kind the configured rule can repair; gains may be smaller elsewhere.
- The model could tidy the data itself in every setup; how often it did was not measured.
- When the model decided, it called the cleaner in 14 of 357 runs.
- The dirty data differs from the V1 experiment below, so the scores are not comparable.

**Known limitation: refunds.** If a rule's group (such as one product) has a negative amount with a positive quantity, none of its blank amounts are filled (reported as `negative_in_group`).

The formal V1-V2 comparison ([MAEDA](https://github.com/UrBaneee/MAEDA)), on business-event questions, had the cleaning tool off in both versions, so it says nothing about cleaning.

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

> **Update:** the table above lists only the original arguments. All four tools now also
> accept `run_id` and `artifact_root`, which put every artifact of one MAEDA run under one
> directory. `profile_dataset`, `clean_dataset` and `validate_quality` also accept
> `intent`, so quality can be scored on the columns the question actually uses.
> New return fields: `has_critical_issues` and `quality_contract_version` on
> `profile_dataset` and `validate_quality`, and `execution_plan` on `clean_dataset`.
> A fifth MAEDA-facing tool, `health()`, now exists.
>
> MAEDA itself does not call `get_cleaning_plan`. It calls `profile_dataset`, then
> `clean_dataset` (letting the server plan inline), then `validate_quality`.
>
> **When is an issue "critical"?** Any one of: the mean null ratio is above 0.10, the
> duplicate-row ratio is above 0.05, or a schema or type inconsistency is detected.
> Negative values and outliers do not count. `validate_quality` passes when there are no
> critical issues.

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

> **Update:** "triggered when" describes the rule-based planner. The LLM planner can
> decide differently. In MAEDA's phase 4 runs, the gpt-4o planner called
> `handle_outliers` with `skip_columns: ["revenue", "units", "rep_id"]`, so the injected
> ×10 revenue values were never clipped. See the note at the end of this file.
>
> Each executed step is now also classified by risk. Lossy steps (for example dropping
> rows or imputing) are `lossy_reversible` by default and become `high_risk` when they
> remove or change too large a share of the data, or when a confidence gate skips them.

> **Version 2:** there is now an eighth operation, `repair_magnitude`, and requests with
> constraints behave differently; see [Version 2](#version-2-changes-for-maeda-v2).

---

## Configuration

Copy `.env.example` to `.env` and set:

| Variable | Default | Description |
|---|---|---|
| `PLANNER_MODE` | `rule` | `rule` for deterministic planner, `llm` for LLM-driven |
| `LLM_MODEL` | `claude-sonnet-4-20250514` | Any model supported by litellm (Claude, GPT-4o, Ollama) |
| `CLEANER_LLM_MAX_TOKENS` | `4096` | Reply limit of the LLM planner; a reply cut off at it fails planning |
| `ANTHROPIC_API_KEY` | — | Required when `PLANNER_MODE=llm` and using Anthropic models |

> **Update:** for an OpenAI model such as `gpt-4o`, set `OPENAI_API_KEY` instead (it is
> commented out in `.env.example`). Call `health()` to confirm the key was picked up:
> `llm` appears in `planner_modes_available` only when litellm is installed and a key
> matching `LLM_MODEL` is present.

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

> **Update:** MAEDA's default `DATA_CLEANER_MCP_URL` expects the cleaner on port
> **8001**, not 8000 (port 8000 is MAEDA's own optional MCP server). Start it with
> `--port 8001`, or point `DATA_CLEANER_MCP_URL` at the port you chose. The server is
> single-threaded, so one slow LLM planning call blocks other requests. For parallel
> runs, start one cleaner process per client.

---

## Running Tests

```bash
pytest tests/ -v
```

The test suite covers profiling, planning, all cleaning tools, and MCP tool contracts (284 tests).

> **Update:** 512 tests are collected as of 2026-11-17.

---

## Update: used in MAEDA's phase 4 experiment

In November 2026 this server was the cleaning arm of a pre-registered A/B experiment in
[MAEDA](https://github.com/UrBaneee/MAEDA). It ran at commit `c3639dc` with
`PLANNER_MODE=llm` (gpt-4o). Full results:
[MAEDA docs/phase4_results.md](https://github.com/UrBaneee/MAEDA/blob/main/docs/phase4_results.md).

- **It helped.** Forcing cleaning on raised MAEDA's numeric accuracy from 0.067 to
  0.256 on 119 held-out questions (+0.189, 98.3% CI [+0.114, +0.272]). The gain came
  from deduplication and imputing missing revenue.
- **It did not fix the ×10 revenue outliers**, because the LLM planner skipped the
  numeric columns in `handle_outliers` (see above). That is the main reason the
  absolute accuracy stays low.
- **Its auto trigger never fired.** On that dataset the mean null ratio is at most 0.03
  and the duplicate ratio about 0.02, both under the thresholds, and negative values
  and outliers are not trigger dimensions. So when MAEDA ran in auto mode, it never
  cleaned and got none of the gain. Widening the trigger is a contract change and is
  left for a future round.
- The data was synthetic: one generated sales table with injected defects.
