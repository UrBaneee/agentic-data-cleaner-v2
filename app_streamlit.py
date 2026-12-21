# app_streamlit.py
import copy
import json
import os
import time
import uuid
from pathlib import Path

import streamlit as st
import pandas as pd

from dotenv import load_dotenv

load_dotenv()

from agent.executor import PlanExecutor
from agent.plan_review import format_plan_summary
from agent.planner import CleaningPlanner
from agent.runner import run_two_stage
from agent.skill_registry import SkillRegistry
from mcp_server.client import MCPClient
from mcp_server.tools._utils import read_excel, _READERS


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOOL_DEFAULT_PARAMS = {
    "clean_strings":   {"case": "none"},
    "coerce_types":    {"numeric_columns": [], "date_columns": []},
    "normalize_schema":{"rename_strategy": "snake_case"},
    "handle_missing":  {"strategy": {"numeric": "median", "categorical": "mode"}},
    "normalize_dates": {"date_columns": [], "output_format": "%Y-%m-%d"},
    "deduplicate":     {"method": "exact"},
    "handle_outliers": {"method": "iqr", "action": "clip"},
}

TOOL_DESCRIPTIONS = {
    "clean_strings":    "Trim whitespace, convert pseudo-nulls (N/A, null…) to NaN, normalize case",
    "coerce_types":     "Convert object columns to numeric or ISO date types",
    "normalize_schema": "Standardize column names to snake_case, strip spaces",
    "handle_missing":   "Impute missing values — median/mean for numeric, mode/empty for categorical",
    "normalize_dates":  "Standardize all date formats to YYYY-MM-DD (or custom format)",
    "deduplicate":      "Remove duplicate rows — exact match or fuzzy string similarity",
    "handle_outliers":  "Clip, flag, or remove outliers using IQR, z-score, or quantile bounds",
}

_INTERNAL_STEP_IDS = {
    "step_02_pattern_extraction",
    "step_quality_metrics",
    "step_reporting",
}

RISK_COLOR = {
    "low":    ("#ecfdf5", "#059669", "#a7f3d0"),   # bg, text, border
    "medium": ("#fffbeb", "#b45309", "#fde68a"),
    "high":   ("#fef2f2", "#dc2626", "#fecaca"),
}

ISSUE_LABEL = {
    "missing_values":            "Missing values",
    "possible_duplicates":       "Duplicates",
    "near_duplicates":           "Near-duplicates",
    "type_inconsistency":        "Type mismatch",
    "date_format_inconsistency": "Date format mix",
    "dirty_string_values":       "Dirty strings",
    "case_inconsistency":        "Case inconsistency",
    "outlier_candidates":        "Outliers",
    "high_cardinality":          "High cardinality",
    "schema_inconsistency":      "Schema issues",
}

ISSUE_ICON = {
    "missing_values":            "⬜",
    "possible_duplicates":       "👥",
    "near_duplicates":           "🔀",
    "type_inconsistency":        "🔢",
    "date_format_inconsistency": "📅",
    "dirty_string_values":       "🧹",
    "case_inconsistency":        "🔡",
    "outlier_candidates":        "📊",
    "high_cardinality":          "🔑",
    "schema_inconsistency":      "📋",
}


# ---------------------------------------------------------------------------
# CSS injection
# ---------------------------------------------------------------------------

def _inject_css() -> None:
    st.markdown("""
<style>
/* ── Page background ────────────────────────────────────────────────────── */
[data-testid="stAppViewContainer"] { background: #f0f2f6; }
[data-testid="stMain"]             { background: #f0f2f6; }

/* ── Header / title ─────────────────────────────────────────────────────── */
h1 {
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    color: #111827 !important;
    letter-spacing: -0.025em !important;
    margin-bottom: 0 !important;
}
[data-testid="stCaptionContainer"] p { color: #6b7280 !important; }

/* ── Sidebar – light ────────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #f8fafc !important;
    border-right: 1px solid #e2e8f0 !important;
}

/* ── Step list rows (bordered containers → flat list rows) ───────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    margin: 0 0 -1px 0 !important;
    transition: background 0.12s ease !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:first-of-type {
    border-top-left-radius: 10px !important;
    border-top-right-radius: 10px !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:last-of-type {
    border-bottom-left-radius: 10px !important;
    border-bottom-right-radius: 10px !important;
    margin-bottom: 8px !important;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    background: #f9fafb !important;
    box-shadow: none !important;
    border-color: #d1d5db !important;
}

/* ── Step header HTML elements ───────────────────────────────────────────── */
.step-header {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    padding: 4px 0 2px 0;
}
.step-name {
    font-size: 13.5px;
    font-weight: 650;
    color: #0f172a;
    letter-spacing: -0.01em;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.step-name-disabled {
    color: #94a3b8;
    text-decoration: line-through;
}
.step-why {
    font-size: 12px;
    color: #64748b;
    margin: 1px 0 6px 0;
    line-height: 1.5;
}
.drag-handle-right {
    color: #9ca3af;
    font-size: 20px;
    text-align: center;
    line-height: 1;
    padding: 4px 0 2px;
    cursor: grab;
    user-select: none;
    letter-spacing: 0;
}

/* ── Pill badges ─────────────────────────────────────────────────────────── */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 550;
    white-space: nowrap;
    border: 1px solid transparent;
}
.pill-tool {
    background: #eff6ff;
    color: #1d4ed8;
    border-color: #bfdbfe;
    font-family: 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
}
.pill-conf {
    background: #f8fafc;
    color: #475569;
    border-color: #e2e8f0;
}
.pill-low    { background: #ecfdf5; color: #059669; border-color: #a7f3d0; }
.pill-medium { background: #fffbeb; color: #b45309; border-color: #fde68a; }
.pill-high   { background: #fef2f2; color: #dc2626; border-color: #fecaca; }

/* ── Issue badge chips ───────────────────────────────────────────────────── */
.issue-chip {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
    background: #f1f5f9;
    color: #334155;
    border: 1px solid #e2e8f0;
    margin: 2px 3px 2px 0;
}

/* ── Metrics cards ───────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 14px 18px !important;
    box-shadow: 0 1px 3px rgba(15,23,42,.05);
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-size: 12px !important;
    font-weight: 600 !important;
    color: #64748b !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 26px !important;
    font-weight: 700 !important;
    color: #0f172a !important;
    letter-spacing: -0.03em;
}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
.stButton > button {
    border-radius: 9px !important;
    font-weight: 550 !important;
    font-size: 13px !important;
    transition: all 0.15s ease !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 2px 8px rgba(37,99,235,.30) !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 4px 16px rgba(37,99,235,.40) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    color: #374151 !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #f8fafc !important;
    border-color: #cbd5e1 !important;
}

/* ── Step control buttons (reorder / delete in right column) ─────────────── */
button[data-testid^="baseButton"].step-ctrl {
    padding: 2px 5px !important;
    font-size: 13px !important;
    min-height: 26px !important;
    height: 26px !important;
    background: transparent !important;
    border: 1px solid #e5e7eb !important;
    color: #9ca3af !important;
    border-radius: 6px !important;
    line-height: 1 !important;
    width: 100% !important;
}
button[data-testid^="baseButton"].step-ctrl:hover {
    background: #f3f4f6 !important;
    color: #374151 !important;
    border-color: #d1d5db !important;
}

/* ── Expanders ───────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
}
[data-testid="stExpander"] summary {
    font-size: 12.5px !important;
    color: #475569 !important;
    font-weight: 550 !important;
}

/* ── Text areas ──────────────────────────────────────────────────────────── */
.stTextArea textarea {
    font-family: 'SF Mono', 'Fira Code', monospace !important;
    font-size: 12px !important;
    border-radius: 8px !important;
    border: 1px solid #e2e8f0 !important;
    background: #ffffff !important;
}

/* ── File uploader ───────────────────────────────────────────────────────── */
[data-testid="stFileUploaderDropzone"] {
    border-radius: 14px !important;
    border: 2px dashed #cbd5e1 !important;
    background: #f8fafc !important;
}

/* ── Info / success / warning boxes ─────────────────────────────────────── */
[data-testid="stAlertContainer"] {
    border-radius: 10px !important;
}

/* ── Dividers ────────────────────────────────────────────────────────────── */
hr { border-color: #e2e8f0 !important; margin: 1rem 0 !important; }

/* ── Dataframe tables ────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    overflow: hidden;
    border: 1px solid #e2e8f0 !important;
}

/* ── Sortable component iframe wrapper ───────────────────────────────────── */
[data-testid="stCustomComponentV1"] iframe {
    border-radius: 10px !important;
    border: 1px solid #e5e7eb !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HTML helpers
# ---------------------------------------------------------------------------

def _pill(text: str, cls: str) -> str:
    return f'<span class="pill {cls}">{text}</span>'


def _step_header_html(step: dict, index: int) -> str:
    decision = step.get("decision", {})
    risk      = decision.get("risk_level", "medium")
    conf      = decision.get("confidence", 0)
    conf_pct  = f"{conf:.0%}" if isinstance(conf, (int, float)) else str(conf)
    step_id   = step.get("step_id", f"step_{index}")
    mcp_tool  = step.get("mcp_tool", "unknown")
    enabled   = step.get("_enabled", True)
    why       = decision.get("why", "")

    name_cls = "step-name" if enabled else "step-name step-name-disabled"
    conf_icon = "●" if conf >= 0.8 else ("◐" if conf >= 0.6 else "○")

    risk_dots = {"low": "🟢", "medium": "🟡", "high": "🔴"}
    risk_dot  = risk_dots.get(risk, "🟡")

    badges = (
        _pill(mcp_tool, "pill pill-tool")
        + _pill(f"{conf_icon} {conf_pct}", "pill pill-conf")
        + _pill(f"{risk_dot} {risk}", f"pill pill-{risk}")
    )

    why_html = f'<div class="step-why">{why}</div>' if why else ""

    return f"""
<div class="step-header">
  <span class="{name_cls}">{step_id}</span>
  {badges}
</div>
{why_html}"""


def _issue_chips_html(issues: list) -> str:
    chips = []
    for issue in issues:
        icon  = ISSUE_ICON.get(issue, "•")
        label = ISSUE_LABEL.get(issue, issue)
        chips.append(f'<span class="issue-chip">{icon} {label}</span>')
    return "".join(chips)


# ---------------------------------------------------------------------------
# Per-tool human-readable params form
# ---------------------------------------------------------------------------

def _render_params_form(tool: str, params: dict, key_prefix: str) -> dict:
    """Render a plain-English form for a tool's params. Returns the updated params dict."""
    new_params = dict(params)

    if tool == "handle_missing":
        st.caption("How should missing values be filled in?")
        num_opts = ["median", "mean", "zero", "knn"]
        cat_opts_display = ["most common value (mode)", "leave empty", "mark as missing"]
        cat_map   = {"mode": "most common value (mode)", "empty": "leave empty", "encode_missing": "mark as missing"}
        cat_rev   = {v: k for k, v in cat_map.items()}
        strat     = params.get("strategy", {})
        curr_num  = strat.get("numeric", "median")
        curr_cat  = cat_map.get(strat.get("categorical", "mode"), "most common value (mode)")
        c1, c2 = st.columns(2)
        with c1:
            new_num = st.selectbox(
                "For numbers", num_opts,
                index=num_opts.index(curr_num) if curr_num in num_opts else 0,
                key=f"{key_prefix}_num",
            )
        with c2:
            new_cat_disp = st.selectbox(
                "For text / categories", cat_opts_display,
                index=cat_opts_display.index(curr_cat) if curr_cat in cat_opts_display else 0,
                key=f"{key_prefix}_cat",
            )
        new_params["strategy"] = {"numeric": new_num, "categorical": cat_rev.get(new_cat_disp, "mode")}
        # Drop settings that no longer apply to the chosen strategy
        if new_num != "knn":
            new_params.pop("knn_neighbors", None)
        if new_params["strategy"]["categorical"] != "mode":
            new_params.pop("mode_dominance_threshold", None)

    elif tool == "deduplicate":
        st.caption("Which rows count as duplicates?")
        method_opts = ["exact match only", "fuzzy / approximate match"]
        curr = "fuzzy / approximate match" if params.get("method") == "fuzzy" else "exact match only"
        choice = st.radio("Match type", method_opts, index=method_opts.index(curr),
                          horizontal=True, key=f"{key_prefix}_method")
        new_params["method"] = "fuzzy" if choice == "fuzzy / approximate match" else "exact"
        if choice == "fuzzy / approximate match":
            threshold = st.slider(
                "How similar must two values be? (higher = stricter)",
                min_value=50, max_value=100,
                value=int(params.get("threshold", 92)),
                format="%d%%", key=f"{key_prefix}_thresh",
            )
            new_params["threshold"] = threshold
            if not new_params.get("subset"):
                st.caption("Fuzzy matching needs columns to compare; none are set, so exact matching is used.")
                new_params["method"] = "exact"
                new_params.pop("threshold")
                new_params.pop("max_comparisons", None)
        else:
            new_params.pop("threshold", None)
            new_params.pop("max_comparisons", None)

    elif tool == "handle_outliers":
        st.caption("Handle extreme / unusual values")
        method_labels = {
            "iqr":            "IQR — interquartile range (robust, recommended)",
            "zscore":         "Z-score — standard deviations from mean",
            "quantile_clip":  "Quantile clip — top/bottom % of values",
        }
        action_labels = {
            "clip":   "Clip — cap values at the boundary",
            "flag":   "Flag — add a True/False column, keep values",
            "remove": "Remove — delete outlier rows entirely",
        }
        m_opts = list(method_labels.values())
        a_opts = list(action_labels.values())
        curr_m = method_labels.get(params.get("method", "iqr"), m_opts[0])
        curr_a = action_labels.get(params.get("action", "clip"), a_opts[0])
        c1, c2 = st.columns(2)
        with c1:
            new_m = st.selectbox("Detection method", m_opts,
                                 index=m_opts.index(curr_m) if curr_m in m_opts else 0,
                                 key=f"{key_prefix}_method")
        with c2:
            new_a = st.selectbox("What to do with outliers", a_opts,
                                 index=a_opts.index(curr_a) if curr_a in a_opts else 0,
                                 key=f"{key_prefix}_action")
        m_rev = {v: k for k, v in method_labels.items()}
        a_rev = {v: k for k, v in action_labels.items()}
        new_params["method"] = m_rev[new_m]
        new_params["action"] = a_rev[new_a]
        for name, owner in (("iqr_multiplier", "iqr"), ("lower_q", "quantile_clip"),
                            ("upper_q", "quantile_clip"), ("z_threshold", "zscore")):
            if new_params["method"] != owner:
                new_params.pop(name, None)

    elif tool == "clean_strings":
        st.caption("String cleaning operations")
        all_ops = ["trim", "collapse_whitespace", "strip_nonprintable", "normalize_empty"]
        op_labels = {
            "trim":               "Trim spaces from the start and end of values",
            "collapse_whitespace": "Collapse multiple spaces into a single space",
            "strip_nonprintable": "Remove invisible / control characters",
            "normalize_empty":    'Convert "N/A", "null", "none", "-" → blank (missing)',
        }
        curr_ops = set(params.get("operations", all_ops))
        selected = [op for op in all_ops if st.checkbox(
            op_labels[op], value=(op in curr_ops), key=f"{key_prefix}_{op}"
        )]
        new_params["operations"] = selected
        case_opts = ["keep as-is", "UPPERCASE", "lowercase", "Title Case"]
        case_map  = {"keep as-is": None, "UPPERCASE": "upper", "lowercase": "lower", "Title Case": "title"}
        case_rev  = {v: k for k, v in case_map.items()}
        curr_case_label = case_rev.get(params.get("case"), "keep as-is")
        new_case_label = st.selectbox(
            "Overall case normalization", case_opts,
            index=case_opts.index(curr_case_label) if curr_case_label in case_opts else 0,
            key=f"{key_prefix}_case",
        )
        new_params["case"] = case_map[new_case_label]

    elif tool == "normalize_schema":
        st.caption("Standardize column names across the dataset")
        opts = {
            "snake_case": "snake_case   e.g.  First Name  →  first_name",
            "keep":       "Keep as-is — don't rename columns",
        }
        curr = params.get("rename_strategy", "snake_case")
        labels = list(opts.values())
        curr_label = opts.get(curr, labels[0])
        new_label = st.radio("Rename columns to", labels,
                             index=labels.index(curr_label) if curr_label in labels else 0,
                             key=f"{key_prefix}_strategy")
        new_params["rename_strategy"] = {v: k for k, v in opts.items()}[new_label]

    elif tool == "normalize_dates":
        st.caption("Standardize all date columns to a single format")
        fmt = st.text_input(
            "Output format",
            value=params.get("output_format", "%Y-%m-%d"),
            help="%Y-%m-%d  →  2024-03-15  (ISO 8601, recommended)",
            key=f"{key_prefix}_fmt",
        )
        new_params["output_format"] = fmt
        date_cols = params.get("date_columns", [])
        if date_cols:
            st.caption(f"Date columns auto-detected: `{'`, `'.join(date_cols)}`")

    elif tool == "coerce_types":
        st.caption("Convert text columns that contain numbers or dates")
        num_cols = params.get("numeric_columns", [])
        if num_cols:
            st.caption(f"Will convert to numbers: `{'`, `'.join(num_cols)}`")
        else:
            st.caption("Columns are auto-detected from the profile.")
        extra = st.text_input(
            "Add extra columns to convert to numbers (comma-separated)",
            value="",
            placeholder="e.g.  price, quantity, age",
            key=f"{key_prefix}_extra",
        )
        if extra.strip():
            new_params["numeric_columns"] = list(
                dict.fromkeys(num_cols + [c.strip() for c in extra.split(",") if c.strip()])
            )

    else:
        # Fallback for unknown tools — raw JSON editor
        raw = st.text_area(
            "Parameters (JSON)", value=json.dumps(params, indent=2),
            height=100, key=f"{key_prefix}_json",
        )
        try:
            new_params = json.loads(raw)
        except Exception:
            pass

    return new_params


def _step_plain_description(step: dict) -> str:
    """Return a detailed plain-English summary of what a step does."""
    tool   = step.get("mcp_tool", "")
    params = step.get("params", {})

    if tool == "clean_strings":
        ops = params.get("operations", [])
        parts = []
        if "trim" in ops:
            parts.append("trim leading/trailing spaces")
        if "collapse_whitespace" in ops:
            parts.append("collapse multiple spaces into one")
        if "normalize_empty" in ops:
            parts.append('convert "N/A", "null", "none", "-" → blank (missing)')
        if "strip_nonprintable" in ops:
            parts.append("strip invisible control characters")
        case = params.get("case")
        if case == "upper":
            parts.append("convert all text to UPPERCASE")
        elif case == "lower":
            parts.append("convert all text to lowercase")
        elif case == "title":
            parts.append("convert all text to Title Case")
        abbr = params.get("abbreviation_columns", [])
        if abbr:
            parts.append(f"uppercase abbreviations in {', '.join(abbr)}")
        body = "; ".join(parts) if parts else "standard whitespace and null cleanup"
        return f"Clean strings — {body}"

    if tool == "coerce_types":
        num_cols  = params.get("numeric_columns", [])
        date_cols = params.get("date_columns", [])
        parts = []
        if num_cols:
            parts.append(f"parse {', '.join(num_cols)} as numbers so math works")
        if date_cols:
            parts.append(f"parse {', '.join(date_cols)} as proper date objects")
        if parts:
            return "Coerce types — " + "; ".join(parts)
        return "Coerce types — detect and convert text columns storing numbers or dates"

    if tool == "normalize_schema":
        strat = params.get("rename_strategy", "snake_case")
        if strat == "snake_case":
            return 'Normalize schema — rename every column to snake_case (e.g. "First Name" → first_name, "Date Of Birth" → date_of_birth)'
        return "Normalize schema — standardize column header formatting"

    if tool == "handle_missing":
        strat   = params.get("strategy", {})
        num     = strat.get("numeric", "median")
        cat     = strat.get("categorical", "mode")
        num_lbl = {"median": "the column median", "mean": "the column mean",
                   "zero": "0", "drop": "drop the row"}.get(num, num)
        cat_lbl = {"mode": "the most common value", "empty": "leave blank",
                   "drop": "drop the row"}.get(cat, cat)
        return f"Handle missing — fill blank numbers with {num_lbl}; fill blank text with {cat_lbl}"

    if tool == "normalize_dates":
        fmt  = params.get("output_format", "%Y-%m-%d")
        cols = params.get("date_columns", [])
        fmt_display = fmt.replace("%Y", "YYYY").replace("%m", "MM").replace("%d", "DD")
        if cols:
            col_part = f"{', '.join(cols)} ({len(cols)} column{'s' if len(cols) != 1 else ''})"
        else:
            col_part = "all detected date columns"
        return f"Normalize dates — reformat {col_part} to {fmt_display} (ISO 8601)"

    if tool == "deduplicate":
        method = params.get("method", "exact")
        if method == "fuzzy":
            thr = params.get("threshold", 85)
            return (f"Deduplicate — remove rows that are {thr}%+ similar to another row "
                    f"(fuzzy / approximate match)")
        return "Deduplicate — scan all rows and delete any that are 100% identical"

    if tool == "handle_outliers":
        method = params.get("method", "iqr").upper()
        action = params.get("action", "clip")
        action_desc = {
            "clip":   f"cap extreme values at the {method} fence (keeps the row, changes the value)",
            "flag":   f"add a True/False flag column for each outlier column (keeps the value)",
            "remove": f"delete entire rows that contain extreme values",
        }.get(action, action)
        return f"Handle outliers — {action_desc}  [detection: {method}]"

    # fallback
    return step.get("step_id", tool)


# ---------------------------------------------------------------------------
# Affected-column resolver
# ---------------------------------------------------------------------------

def _step_affected_columns(step: dict, profile: dict | None) -> list:
    """
    Return (label, [col_names]) for the step.
    label is a short human string describing the scope (e.g. "Columns modified").
    col_names is [] when a step operates on rows rather than specific columns,
    or when profile info isn't available.
    """
    tool   = step.get("mcp_tool", "")
    params = step.get("params", {})
    cols   = (profile or {}).get("columns", [])

    if tool == "coerce_types":
        affected = params.get("numeric_columns", []) + params.get("date_columns", [])
        return "Columns retyped", affected

    if tool == "normalize_dates":
        explicit = params.get("date_columns", [])
        if explicit:
            return "Date columns reformatted", explicit
        # Fall back to profiling
        inferred = [c["name"] for c in cols
                    if c.get("looks_date") or c.get("inferred_type") in ("date", "datetime")]
        return "Date columns reformatted", inferred

    if tool == "handle_missing":
        specific = params.get("columns", [])
        if specific:
            return "Columns with missing values filled", specific
        inferred = [c["name"] for c in cols if (c.get("null_ratio") or 0) > 0]
        return "Columns with missing values filled", inferred

    if tool == "handle_outliers":
        specific = params.get("columns", [])
        if specific:
            return "Numeric columns checked for outliers", specific
        inferred = [c["name"] for c in cols
                    if c.get("inferred_type") in ("numeric", "float", "int", "integer")
                    or c.get("looks_numeric")]
        return "Numeric columns checked for outliers", inferred

    if tool == "clean_strings":
        inferred = [c["name"] for c in cols
                    if c.get("inferred_type") in ("string", "str", "object", "text")
                    or c.get("pseudo_null_count", 0) > 0
                    or c.get("whitespace_padded_count", 0) > 0]
        return "Text columns cleaned", inferred

    if tool == "normalize_schema":
        all_cols = [c["name"] for c in cols]
        return "All column headers renamed", all_cols

    if tool == "deduplicate":
        return "Operates on rows (all columns used for comparison)", []

    return "Columns affected", []


# ---------------------------------------------------------------------------
# Column-selection helpers (read / write the right param key per tool)
# ---------------------------------------------------------------------------

def _get_selected_columns(tool: str, params: dict, all_cols: list) -> list:
    """Return the currently-selected column list for a step's params."""
    if tool == "clean_strings":
        stored = params.get("columns")
        return stored if stored is not None else list(all_cols)

    if tool == "handle_missing":
        skip = set(params.get("skip_columns", []))
        return [c for c in all_cols if c not in skip]

    if tool == "handle_outliers":
        stored = params.get("columns")
        return stored if stored is not None else list(all_cols)

    if tool == "coerce_types":
        return list(params.get("numeric_columns", [])) + list(params.get("date_columns", []))

    if tool == "normalize_dates":
        stored = params.get("date_columns")
        return stored if stored is not None else list(all_cols)

    if tool == "deduplicate":
        stored = params.get("subset")
        return stored if stored else list(all_cols)

    return list(all_cols)


def _apply_column_selection(tool: str, params: dict, selected: list, all_cols: list) -> dict:
    """Write the column selection back into the correct param key(s)."""
    p = dict(params)
    sel_set = set(selected)
    all_set = set(all_cols)

    if tool == "clean_strings":
        if sel_set == all_set:
            p.pop("columns", None)          # no restriction = clean everything
        else:
            p["columns"] = selected

    elif tool == "handle_missing":
        skip = [c for c in all_cols if c not in sel_set]
        if skip:
            p["skip_columns"] = skip
        else:
            p.pop("skip_columns", None)

    elif tool == "handle_outliers":
        if sel_set == all_set:
            p.pop("columns", None)
        else:
            p["columns"] = selected

    elif tool == "coerce_types":
        # Keep each column in whichever list it came from
        existing_num  = set(p.get("numeric_columns", []))
        existing_date = set(p.get("date_columns", []))
        p["numeric_columns"] = [c for c in selected if c in existing_num]
        p["date_columns"]    = [c for c in selected if c in existing_date]
        # Any newly-added cols (not previously in either list) go to numeric
        known = existing_num | existing_date
        p["numeric_columns"] += [c for c in selected if c not in known]

    elif tool == "normalize_dates":
        p["date_columns"] = selected

    elif tool == "deduplicate":
        if sel_set == all_set:
            p.pop("subset", None)
        else:
            p["subset"] = selected

    return p


# ---------------------------------------------------------------------------
# Natural-language step parser
# ---------------------------------------------------------------------------

def _parse_nl_to_step(text: str) -> tuple:
    """
    Parse a plain-English instruction into (tool, params, human_description).
    Raises ValueError with a helpful message if the text can't be understood.
    """
    import re
    t = text.lower().strip()

    # ── handle_missing ───────────────────────────────────────────────────────
    if (re.search(r'\b(fill|impute|replace)\b.*\bmissing\b', t)
            or re.search(r'\bmissing\b.*\b(fill|impute)\b', t)
            or re.search(r'\b(drop|remove)\b.*\bmissing\b', t)):

        if re.search(r'\b(drop|remove)\b.*\bmissing\b', t):
            params = {"strategy": {"numeric": "drop", "categorical": "drop"}}
            return "handle_missing", params, "Drop rows that have missing values"

        num = "median"
        if re.search(r'\b(mean|average|avg)\b', t):
            num = "mean"
        elif re.search(r'\bzero\b', t):
            num = "zero"

        cat = "mode"
        if re.search(r'\b(empty|blank)\b', t):
            cat = "empty"

        params = {"strategy": {"numeric": num, "categorical": cat}}
        return "handle_missing", params, f"Fill missing: numbers → {num};  text → {cat}"

    # ── deduplicate ──────────────────────────────────────────────────────────
    if (re.search(r'\b(dedup|deduplicate)\b', t)
            or re.search(r'\b(remove|drop|delete)\b.*\b(duplicate|duplicates)\b', t)
            or re.search(r'\b(duplicate|duplicates)\b.*\b(remove|drop|delete)\b', t)):

        fuzzy = bool(re.search(r'\b(fuzzy|approximate|near|similar)\b', t))
        params = {"method": "fuzzy" if fuzzy else "exact"}
        if fuzzy:
            thr_match = re.search(r'(\d+)\s*%', t)
            params["threshold"] = int(thr_match.group(1)) if thr_match else 85
            return "deduplicate", params, f"Remove near-duplicate rows (fuzzy match, {params['threshold']}% similarity)"
        return "deduplicate", params, "Remove exact duplicate rows"

    # ── coerce_types — numeric ───────────────────────────────────────────────
    if (re.search(r'\b(convert|parse|cast|coerce)\b.*\bnumbers?\b', t)
            or re.search(r'\b(convert|parse|cast|coerce)\b.*\b(numeric|integer|float)\b', t)
            or re.search(r'\b(number|numeric)\b.*\b(convert|parse|cast)\b', t)):
        params: dict = {"numeric_columns": [], "date_columns": []}
        col_match = re.search(
            r'\b(?:convert|parse|cast|coerce)\b\s+([\w ,]+?)\s+(?:column[s]?\s+)?(?:to|as|into)\s+(?:numbers?|numeric|integer|float)',
            t,
        )
        if col_match:
            raw = col_match.group(1)
            cols = [c.strip() for c in re.split(r'[,\s]+', raw)
                    if c.strip() and c.strip() not in ("and", "the", "column", "columns")]
            params["numeric_columns"] = cols
        desc = (f"Convert {', '.join(params['numeric_columns'])} to numeric"
                if params["numeric_columns"] else
                "Convert text columns that contain numbers to numeric type")
        return "coerce_types", params, desc

    # ── coerce_types — date ──────────────────────────────────────────────────
    if re.search(r'\b(convert|parse|cast)\b.*\b(date|datetime|timestamp)\b', t):
        params = {"numeric_columns": [], "date_columns": []}
        col_match = re.search(
            r'\b(?:convert|parse|cast)\b\s+([\w ,]+?)\s+(?:column[s]?\s+)?(?:to|as)\s+(?:date|datetime)',
            t,
        )
        if col_match:
            raw = col_match.group(1)
            cols = [c.strip() for c in re.split(r'[,\s]+', raw)
                    if c.strip() and c.strip() not in ("and", "the", "column", "columns")]
            params["date_columns"] = cols
        desc = (f"Convert {', '.join(params['date_columns'])} to date type"
                if params["date_columns"] else
                "Convert text columns to date type")
        return "coerce_types", params, desc

    # ── clean_strings ────────────────────────────────────────────────────────
    if (re.search(r'\b(trim|strip|clean\s+string|clean\s+text|whitespace|remove\s+(spaces|blanks))\b', t)
            or re.search(r'\b(pseudo.?null|normalize.?empty|n/?a.*blank|blank.*n/?a)\b', t)
            or re.search(r'\b(lower.?case|upper.?case|title.?case)\b', t)):
        params = dict(TOOL_DEFAULT_PARAMS["clean_strings"])
        ops: set = set()

        if re.search(r'\btrim\b|\bstrip\b', t):
            ops.add("trim")
        if re.search(r'\bwhitespace\b|\bcollapse\b', t):
            ops.update({"trim", "collapse_whitespace"})
        if re.search(r'\b(n/?a|null|pseudo.?null|normalize.?empty|blank)\b', t):
            ops.add("normalize_empty")
        if re.search(r'\bnonprint\b|\bcontrol\s+char\b|\binvisible\b', t):
            ops.add("strip_nonprintable")
        if not ops:
            ops = {"trim", "normalize_empty"}

        params["operations"] = sorted(ops)

        case = None
        if re.search(r'\blower.?case\b', t):
            case = "lower"
        elif re.search(r'\bupper.?case\b', t):
            case = "upper"
        elif re.search(r'\btitle.?case\b', t):
            case = "title"
        params["case"] = case

        ops_desc = ", ".join(params["operations"])
        case_desc = f";  {case}case all text" if case else ""
        return "clean_strings", params, f"Clean strings — {ops_desc}{case_desc}"

    # ── normalize_schema ─────────────────────────────────────────────────────
    if re.search(r'\b(rename\s+col|snake.?case|standardize\s+col|normalize\s+(col|schema|header))\b', t):
        params = {"rename_strategy": "snake_case"}
        return "normalize_schema", params, "Rename columns to snake_case"

    # ── normalize_dates ──────────────────────────────────────────────────────
    if re.search(r'\b(fix\s+dates?|standardize\s+dates?|normalize\s+dates?|parse\s+dates?|format\s+dates?|date\s+format)\b', t):
        params = {"date_columns": [], "output_format": "%Y-%m-%d"}
        fmt_match = re.search(r'format\s+(?:to\s+)?([%\w/-]+)', t)
        if fmt_match:
            params["output_format"] = fmt_match.group(1)
        fmt_disp = (params["output_format"]
                    .replace("%Y", "YYYY").replace("%m", "MM").replace("%d", "DD"))
        return "normalize_dates", params, f"Standardize date columns → {fmt_disp}"

    # ── handle_outliers ──────────────────────────────────────────────────────
    if re.search(r'\b(outlier|outliers|extreme\s+value)\b', t):
        method = "iqr"
        if re.search(r'\bz.?score\b|\bstandard\s+deviation\b', t):
            method = "zscore"
        elif re.search(r'\bquantile\b', t):
            method = "quantile_clip"

        action = "clip"
        if re.search(r'\b(remove|delete|drop)\b', t):
            action = "remove"
        elif re.search(r'\b(flag|mark|label)\b', t):
            action = "flag"

        params = {"method": method, "action": action}
        action_lbl = {"clip": "Clip", "remove": "Remove", "flag": "Flag"}[action]
        return "handle_outliers", params, f"{action_lbl} outliers detected by {method.upper()}"

    raise ValueError(
        "Couldn't understand that. Try: "
        '"fill missing with median", "remove duplicates", '
        '"convert price to numbers", "trim spaces", '
        '"standardize dates", "remove outliers"'
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_for_arrow(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].astype(str)
    return df


def _show_diff_summary(summary: dict) -> None:
    manifest_path = summary.get("manifest_path", "")
    if not manifest_path or not Path(manifest_path).exists():
        return
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except Exception:
        return

    diff_paths = manifest.get("diff_paths", [])
    if not diff_paths:
        return

    total_rows_removed = 0
    total_cells_changed = 0
    all_col_changes: dict = {}
    step_diffs = []

    for dp in diff_paths:
        if not Path(dp).exists():
            continue
        try:
            diff = json.loads(Path(dp).read_text(encoding="utf-8"))
        except Exception:
            continue
        stem      = Path(dp).name.replace(".diff.json", "")
        parts     = stem.split("__")
        step_name = parts[-1] if len(parts) > 1 else stem

        rows_removed  = int(diff.get("rows_removed", 0))
        cells_changed = int(diff.get("cells_changed", 0))
        col_changes   = diff.get("columns_with_changes", []) or []

        total_rows_removed  += rows_removed
        total_cells_changed += cells_changed
        for cc in col_changes:
            col = cc["column"]
            all_col_changes[col] = all_col_changes.get(col, 0) + int(cc.get("cells_changed", 0))

        if rows_removed > 0 or cells_changed > 0:
            step_diffs.append({
                "step": step_name,
                "rows_removed": rows_removed,
                "cells_changed": cells_changed,
                "columns": col_changes,
            })

    st.markdown("### What Changed")
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows removed",    total_rows_removed)
    m2.metric("Cells changed",   total_cells_changed)
    m3.metric("Columns affected", len(all_col_changes))

    if all_col_changes:
        col_df = pd.DataFrame(
            [{"Column": k, "Cells Changed": v}
             for k, v in sorted(all_col_changes.items(), key=lambda x: -x[1])]
        )
        st.bar_chart(col_df.set_index("Column"), height=200)

    if step_diffs:
        st.markdown("**Per-step breakdown**")
        for sd in step_diffs:
            label = f"`{sd['step']}` — {sd['cells_changed']} cells changed"
            if sd["rows_removed"]:
                label += f", **{sd['rows_removed']} rows removed**"
            with st.expander(label):
                for cc in sd["columns"]:
                    st.markdown(f"**{cc['column']}** — {cc['cells_changed']} values changed")
                    samples = cc.get("sample", [])
                    if samples:
                        st.dataframe(
                            pd.DataFrame(samples),
                            use_container_width=True,
                            hide_index=True,
                        )


def _is_internal_step(step: dict) -> bool:
    sid = step.get("step_id", "")
    if sid in _INTERNAL_STEP_IDS:
        return True
    if "validate_after" in sid:
        return True
    return False


def _load_plan_into_editor(plan: dict) -> None:
    edit_steps    = []
    skipped_steps = []
    for step in plan.get("steps", []):
        if _is_internal_step(step):
            skipped_steps.append(step)
        else:
            s = copy.deepcopy(step)
            s["_enabled"] = True
            edit_steps.append(s)
    st.session_state.edit_steps    = edit_steps
    st.session_state.skipped_steps = skipped_steps


def _build_preset_plan(base_plan: dict, edit_steps: list, skipped_steps: list) -> dict:
    """
    Rebuild the plan for execution, preserving the ORIGINAL step order from base_plan.

    The original approach (active_steps + skipped_steps) breaks the depends_on chain:
    step_02_pattern_extraction is marked internal and moved to the END, but all cleaning
    steps have depends_on=["step_02_pattern_extraction"], so they all get skipped.

    Fix: walk base_plan["steps"] in their original order and substitute user-edited
    versions. User-added steps (not in base_plan) are appended at the very end.
    """
    plan = copy.deepcopy(base_plan)

    # Build a set of step_ids from the original plan
    base_step_ids = {s.get("step_id") for s in base_plan.get("steps", [])}

    # Index edit_steps by step_id; collect disabled ids and user-added steps
    edit_by_id: dict = {}
    disabled_ids: set = set()
    user_added: list = []  # steps the user added that weren't in the original plan

    for s in edit_steps:
        sid = s.get("step_id")
        if not sid:
            continue
        s_clean = {k: v for k, v in s.items() if k != "_enabled"}
        if not s.get("_enabled", True):
            disabled_ids.add(sid)
        elif sid not in base_step_ids:
            user_added.append(s_clean)
        else:
            edit_by_id[sid] = s_clean

    # Walk original steps in ORDER, substituting user-edited versions
    result_steps = []
    for orig_step in base_plan.get("steps", []):
        sid = orig_step.get("step_id")
        if sid in disabled_ids:
            continue          # user disabled this step
        elif sid in edit_by_id:
            result_steps.append(edit_by_id[sid])   # user-edited version
        else:
            result_steps.append(copy.deepcopy(orig_step))  # original (internal etc.)

    # Append user-added steps at the end (they use dataset_ref="current")
    result_steps.extend(user_added)

    plan["steps"] = result_steps
    return plan


def _show_profiling_report(profile: dict) -> None:
    raw_issues = profile.get("issues_detected", [])
    if isinstance(raw_issues, dict):
        issues_list = raw_issues.get("static", []) + raw_issues.get("patterns", [])
    elif isinstance(raw_issues, list):
        issues_list = raw_issues
    else:
        issues_list = []

    row_count = profile.get("row_count", "—")
    col_count = profile.get("column_count", "—")

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows",             f"{row_count:,}" if isinstance(row_count, int) else str(row_count))
    m2.metric("Columns",          str(col_count))
    m3.metric("Issues detected",  str(len(issues_list)))

    if issues_list:
        st.markdown(_issue_chips_html(issues_list), unsafe_allow_html=True)
        st.markdown("")  # spacer

    dup_info = profile.get("duplicates") or {}
    if dup_info:
        dup_rows  = dup_info.get("duplicate_row_count", 0)
        dup_ratio = dup_info.get("duplicate_row_ratio", 0.0)
        st.caption(f"**Duplicates:** {dup_rows} exact duplicate rows ({dup_ratio:.1%})")

    outlier_info = profile.get("outliers") or {}
    if outlier_info:
        out_rows  = outlier_info.get("outlier_row_count", 0)
        out_ratio = outlier_info.get("outlier_row_ratio", 0.0)
        st.caption(f"**Outliers:** {out_rows} rows ({out_ratio:.1%})")

    columns_info = profile.get("columns") or []
    if columns_info:
        rows = []
        for col_stats in columns_info:
            col_name     = col_stats.get("name", "?")
            dtype        = col_stats.get("inferred_type", "—")
            null_ratio   = col_stats.get("null_ratio", 0.0)
            unique_ratio = col_stats.get("unique_ratio", 0.0)
            null_pct     = f"{null_ratio:.0%}" if isinstance(null_ratio, (int, float)) else "—"
            unique_pct   = f"{unique_ratio:.0%}" if isinstance(unique_ratio, (int, float)) else "—"

            flags = []
            if col_stats.get("looks_numeric"):          flags.append("🔢")
            if col_stats.get("looks_date"):             flags.append("📅")
            if col_stats.get("case_inconsistent"):      flags.append("🔡")
            if col_stats.get("abbreviation_casing"):    flags.append("Aa")
            if col_stats.get("is_identifier"):          flags.append("🔑")
            if col_stats.get("dayfirst_likely"):        flags.append("📆↙")
            if isinstance(null_ratio, (int, float)) and null_ratio > 0:
                flags.append("⬜")
            if col_stats.get("pseudo_null_count", 0) > 0:      flags.append("🧹")
            if col_stats.get("whitespace_padded_count", 0) > 0: flags.append("↔")

            rows.append({
                "Column":   col_name,
                "Type":     str(dtype),
                "Null %":   null_pct,
                "Unique %": unique_pct,
                "Flags":    " ".join(flags) if flags else "—",
            })

        with st.expander("📊 Column Details", expanded=True):
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _new_user_step(tool: str, params_dict: dict, steps: list) -> dict:
    return {
        "step_id":     f"user_{tool}_{len(steps)}",
        "skill_name":  tool.replace("_", " ").title(),
        "mcp_tool":    tool,
        "params":      params_dict,
        "_enabled":    True,
        "depends_on":  [],
        "inputs":      {"dataset_ref": "current", "requires": []},
        "effects": {
            "mutates_dataset":           True,
            "produces_new_dataset_version": True,
            "new_dataset_ref":           None,
            "produces_diff":             True,
            "reversible":                "reversible_with_diff",
        },
        "decision": {
            "why":        "User-added step",
            "signals":    [],
            "risk_level": "medium",
            "confidence": 0.90,
            "assumptions": [],
            "evidence":   {},
        },
        "guards": {
            "preconditions":  [],
            "postconditions": [],
            "on_guard_fail":  "continue_with_warning",
        },
    }


# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Agentic Data Cleaner",
    layout="wide",
    initial_sidebar_state="expanded",
)
_inject_css()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown("# 🧹 Agentic Data Cleaner")
st.caption(
    "Upload a dataset — CSV, Excel, TSV, JSON, or Parquet — "
    "and the pipeline will profile, plan, and clean it automatically."
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")
    planner_mode = st.radio(
        "Planner",
        options=["rule", "llm"],
        index=0,
        help="'rule' = deterministic rule-based planner. 'llm' = LLM-driven planner.",
    )
    max_rounds = st.slider(
        "Max cleaning rounds",
        min_value=1,
        max_value=5,
        value=1,
        help="More rounds = better results but slower.",
    )
    stage2_profiling = st.checkbox(
        "Re-profile in stage 2", value=False,
        help="Run a second profiling pass inside the cleaning stage (debug)."
    )
    preview_rows = st.number_input(
        "Preview rows", min_value=5, max_value=200, value=30
    )
    st.markdown("---")
    st.markdown(
        "<small style='color:#475569'>Powered by Claude · MCP pipeline</small>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

for _key in (
    "pending_plan", "edit_steps", "skipped_steps",
    "upload_path", "run_root", "profiling_report", "summary",
):
    if _key not in st.session_state:
        st.session_state[_key] = None

# ---------------------------------------------------------------------------
# File upload
# ---------------------------------------------------------------------------

uploaded = st.file_uploader(
    "Upload a dataset",
    type=["csv", "xlsx", "xls", "tsv", "tab", "json", "jsonl", "ndjson", "parquet"],
)

if uploaded is not None:
    Path("data/uploads").mkdir(parents=True, exist_ok=True)
    upload_path = Path("data/uploads") / (
        f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{uploaded.name}"
    )
    upload_path.write_bytes(uploaded.getvalue())
    st.session_state.upload_path = str(upload_path)

    st.success(f"✅ Saved: `{upload_path.name}`")

    try:
        suffix = Path(uploaded.name).suffix.lower()
        reader = _READERS.get(suffix)
        if reader is not None:
            with st.spinner(f"Reading {suffix.lstrip('.').upper()} file…"):
                df_raw = reader(str(upload_path))
        else:
            df_raw = pd.read_csv(upload_path)
        st.markdown(f"**Raw Preview** — {len(df_raw):,} rows × {len(df_raw.columns)} columns")
        st.dataframe(_safe_for_arrow(df_raw.head(int(preview_rows))), use_container_width=True)
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        st.stop()

    # =========================================================================
    # Phase 1 — Generate plan or quick-run
    # =========================================================================
    if st.session_state.pending_plan is None and st.session_state.summary is None:
        st.markdown("---")
        col_gen, col_quick = st.columns(2)

        with col_gen:
            if st.button("🗺 Generate Plan", type="primary", use_container_width=True):
                run_id   = f"run_ui_{int(time.time())}_{uuid.uuid4().hex[:6]}"
                run_root = str(Path("artifacts/runs") / run_id)
                st.session_state.run_root = run_root

                with st.spinner("Analysing dataset and generating cleaning plan…"):
                    summary = run_two_stage(
                        dataset_path=str(upload_path),
                        run_root=run_root,
                        include_stage2_profiling=stage2_profiling,
                        planner_mode=planner_mode,
                        max_rounds=max_rounds,
                        dry_run=True,
                    )

                plan_path = summary.get("plan_stage2_path", "")
                if plan_path and Path(plan_path).exists():
                    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
                    st.session_state.pending_plan = plan
                    _load_plan_into_editor(plan)
                    profile_json = Path(run_root) / "stage1" / "reports" / "step_01_profile.json"
                    if profile_json.exists():
                        st.session_state.profiling_report = json.loads(
                            profile_json.read_text(encoding="utf-8")
                        )
                    st.rerun()
                else:
                    st.error("Failed to generate plan.")

        with col_quick:
            if st.button("⚡ Quick Run", use_container_width=True,
                         help="Skip the editor and run the full pipeline immediately"):
                run_id   = f"run_ui_{int(time.time())}_{uuid.uuid4().hex[:6]}"
                run_root = str(Path("artifacts/runs") / run_id)

                with st.spinner("Running two-stage pipeline…"):
                    summary = run_two_stage(
                        dataset_path=str(upload_path),
                        run_root=run_root,
                        include_stage2_profiling=stage2_profiling,
                        planner_mode=planner_mode,
                        max_rounds=max_rounds,
                    )
                st.session_state.summary = summary
                st.rerun()

    # =========================================================================
    # Phase 2 — Interactive plan editor
    # =========================================================================
    if st.session_state.pending_plan is not None and st.session_state.summary is None:
        plan       = st.session_state.pending_plan
        edit_steps = st.session_state.edit_steps or []
        skipped_steps = st.session_state.skipped_steps or []

        st.markdown("---")
        st.markdown("### 📋 Cleaning Plan")

        source = plan.get("plan_notes", "unknown")
        st.info(f"**Plan source:** {source}", icon="ℹ️")

        # Profiling report (collapsed by default)
        if st.session_state.profiling_report:
            with st.expander("🔍 Dataset Profile — why these steps were chosen", expanded=False):
                _show_profiling_report(st.session_state.profiling_report)

        st.markdown(
            f"**{len(edit_steps)} cleaning step{'s' if len(edit_steps) != 1 else ''}** "
            "— ▲/▼ to reorder · ✕ to remove · click a row to adjust settings"
        )

        # ----- Step list: expander rows with reorder/delete buttons -----
        for i, step in enumerate(edit_steps):
            enabled = step.get("_enabled", True)
            desc    = _step_plain_description(step)
            label   = f"~~{desc}~~" if not enabled else desc

            exp_col, up_col, dn_col, del_col = st.columns([11, 0.55, 0.55, 0.55])

            with exp_col:
                with st.expander(label, expanded=False):
                    tool_name = step.get("mcp_tool", "")
                    cur_params = step.get("params", {})

                    # ── Column selector ───────────────────────────────────
                    col_label, all_col_names = _step_affected_columns(
                        step, st.session_state.profiling_report
                    )
                    if all_col_names and tool_name != "normalize_schema":
                        current_sel = _get_selected_columns(
                            tool_name, cur_params, all_col_names
                        )
                        # Guard: drop any stale names not in all_col_names
                        current_sel = [c for c in current_sel if c in all_col_names]
                        selected_cols = st.multiselect(
                            col_label,
                            options=all_col_names,
                            default=current_sel,
                            key=f"col_sel_{i}",
                            help="Uncheck columns you want this step to skip.",
                        )
                    else:
                        selected_cols = all_col_names
                        st.markdown(
                            f'<div style="margin:2px 0 8px 0;font-size:12px;color:#64748b">'
                            f'<em>{col_label}</em></div>',
                            unsafe_allow_html=True,
                        )

                    # ── Enable / disable ──────────────────────────────────
                    new_enabled = st.checkbox("Include this step", value=enabled, key=f"chk_{i}")
                    if new_enabled != enabled:
                        edit_steps[i]["_enabled"] = new_enabled
                        st.session_state.edit_steps = edit_steps
                        st.rerun()

                    st.divider()
                    new_params = _render_params_form(
                        tool_name,
                        cur_params,
                        f"form_{i}",
                    )
                    if st.button("✓ Apply changes", key=f"apply_{i}", type="primary"):
                        # Merge column selection into params
                        merged = _apply_column_selection(
                            tool_name, new_params,
                            selected_cols, all_col_names,
                        )
                        edit_steps[i]["params"] = merged
                        st.session_state.edit_steps = edit_steps
                        # No st.rerun() — rerun closes the expander and discards
                        # any message before it renders. State is already saved;
                        # the step label refreshes on the next interaction.
                        st.success("✅ Saved! Changes will apply when you run the pipeline.")

            with up_col:
                if st.button("▲", key=f"up_{i}", use_container_width=True,
                             disabled=(i == 0), help="Move up"):
                    edit_steps[i - 1], edit_steps[i] = edit_steps[i], edit_steps[i - 1]
                    st.session_state.edit_steps = edit_steps
                    st.rerun()

            with dn_col:
                if st.button("▼", key=f"dn_{i}", use_container_width=True,
                             disabled=(i == len(edit_steps) - 1), help="Move down"):
                    edit_steps[i], edit_steps[i + 1] = edit_steps[i + 1], edit_steps[i]
                    st.session_state.edit_steps = edit_steps
                    st.rerun()

            with del_col:
                if st.button("✕", key=f"del_{i}", use_container_width=True,
                             help="Remove this step"):
                    edit_steps.pop(i)
                    st.session_state.edit_steps = edit_steps
                    st.rerun()

        # ---- Add step section ----
        st.markdown("---")
        with st.expander("➕ Add a cleaning step", expanded=False):

            # ── Natural-language shortcut ─────────────────────────────────
            st.markdown("**Describe in plain English**")
            nl_col, btn_col = st.columns([9, 1])
            with nl_col:
                nl_text = st.text_input(
                    "Natural language",
                    placeholder='e.g. "fill missing salary with mean"  or  "remove outliers"',
                    label_visibility="collapsed",
                    key="nl_step_input",
                )
            with btn_col:
                nl_clicked = st.button("→ Add", key="nl_step_btn", use_container_width=True)

            if nl_clicked and nl_text.strip():
                try:
                    nl_tool, nl_params, nl_desc = _parse_nl_to_step(nl_text)
                    new_step = _new_user_step(nl_tool, nl_params, edit_steps)
                    edit_steps.append(new_step)
                    st.session_state.edit_steps = edit_steps
                    st.success(f"Added: {nl_desc}")
                    st.rerun()
                except ValueError as exc:
                    st.warning(str(exc))
            elif nl_clicked:
                st.warning("Please type a description first.")

            st.markdown(
                "<small style='color:#94a3b8'>Examples: "
                "\"fill missing age with median\" · "
                "\"remove fuzzy duplicates\" · "
                "\"convert price to numbers\" · "
                "\"trim spaces\" · "
                "\"standardize dates\" · "
                "\"clip outliers\"</small>",
                unsafe_allow_html=True,
            )

            st.markdown("---")
            st.markdown("**Or choose a tool manually**")

            available_tools = list(TOOL_DEFAULT_PARAMS.keys())
            chosen_tool = st.selectbox("Tool", options=available_tools, key="add_tool_select")
            if chosen_tool:
                st.caption(TOOL_DESCRIPTIONS.get(chosen_tool, ""))
            new_step_params = _render_params_form(
                chosen_tool,
                TOOL_DEFAULT_PARAMS.get(chosen_tool, {}),
                "add_step",
            )
            if st.button("➕ Add Step", key="add_step_btn", type="primary"):
                new_step = _new_user_step(chosen_tool, new_step_params, edit_steps)
                edit_steps.append(new_step)
                st.session_state.edit_steps = edit_steps
                st.success(f"Added: {_step_plain_description(new_step)}")
                st.rerun()

        with st.expander("🔎 View full plan JSON", expanded=False):
            st.json(plan)

        # Plan save / load
        with st.expander("💾 Save or load plan", expanded=False):
            # Download current (edited) plan
            exportable = []
            for s in edit_steps:
                s_clean = {k: v for k, v in s.items() if k != "_enabled"}
                s_clean["_enabled"] = s.get("_enabled", True)
                exportable.append(s_clean)
            plan_json_bytes = json.dumps(exportable, indent=2).encode()
            st.download_button(
                label="⬇️ Download plan as JSON",
                data=plan_json_bytes,
                file_name="cleaning_plan.json",
                mime="application/json",
            )

            st.markdown("**Or restore a previously saved plan:**")
            uploaded_plan = st.file_uploader(
                "Upload plan JSON", type=["json"], key="plan_upload"
            )
            if uploaded_plan is not None:
                try:
                    loaded_steps = json.loads(uploaded_plan.getvalue().decode())
                    if isinstance(loaded_steps, list):
                        for s in loaded_steps:
                            if "_enabled" not in s:
                                s["_enabled"] = True
                        st.session_state.edit_steps = loaded_steps
                        st.success(f"Loaded {len(loaded_steps)} steps from plan file.")
                        st.rerun()
                    else:
                        st.error("Invalid plan file: expected a JSON array of steps.")
                except Exception as exc:
                    st.error(f"Failed to parse plan file: {exc}")

        st.markdown("---")
        col_run, col_reject = st.columns(2)

        with col_run:
            if st.button("▶ Run Cleaning", type="primary", use_container_width=True):
                preset_plan = _build_preset_plan(
                    st.session_state.pending_plan,
                    st.session_state.edit_steps or [],
                    st.session_state.skipped_steps or [],
                )
                run_root = st.session_state.run_root
                with st.spinner("Executing cleaning pipeline…"):
                    summary = run_two_stage(
                        dataset_path=str(st.session_state.upload_path),
                        run_root=run_root,
                        include_stage2_profiling=stage2_profiling,
                        planner_mode=planner_mode,
                        max_rounds=max_rounds,
                        preset_plan=preset_plan,
                    )
                st.session_state.summary       = summary
                st.session_state.pending_plan  = None
                st.session_state.edit_steps    = None
                st.session_state.skipped_steps = None
                st.rerun()

        with col_reject:
            if st.button("✕ Discard Plan", use_container_width=True):
                st.session_state.pending_plan    = None
                st.session_state.edit_steps      = None
                st.session_state.skipped_steps   = None
                st.session_state.profiling_report = None
                st.warning("Plan discarded.")
                st.rerun()

    # =========================================================================
    # Phase 3 — Results
    # =========================================================================
    if st.session_state.summary is not None:
        summary = st.session_state.summary

        total_rounds = summary.get("total_rounds", 1)
        st.success(
            f"✅ Done! ({total_rounds} round{'s' if total_rounds != 1 else ''} executed)",
            icon="🎉",
        )

        # ---- Step execution status panel ----
        run_log_stage2_path = summary.get("run_log_stage2_path") or str(
            Path(summary.get("run_root", "")) / "run_log_stage2.json"
        )
        if run_log_stage2_path and Path(run_log_stage2_path).exists():
            try:
                _run_log = json.loads(Path(run_log_stage2_path).read_text(encoding="utf-8"))
                _steps_info = _run_log.get("steps") or []
                if _steps_info:
                    _STEP_ICONS = {"succeeded": "✅", "skipped": "⏭️", "failed": "❌"}
                    _cnt = {"succeeded": 0, "skipped": 0, "failed": 0}
                    for _si in _steps_info:
                        _status = _si.get("status", "")
                        if _status in _cnt:
                            _cnt[_status] += 1
                    _has_issues = _cnt["skipped"] > 0 or _cnt["failed"] > 0
                    with st.expander(
                        f"⚙️ Steps: {_cnt['succeeded']} ran · {_cnt['skipped']} skipped · {_cnt['failed']} failed",
                        expanded=_has_issues,
                    ):
                        for _si in _steps_info:
                            _icon = _STEP_ICONS.get(_si.get("status", ""), "❓")
                            _sid  = _si.get("step_id", "?")
                            _err  = _si.get("error") or {}
                            _reason = _si.get("skip_reason") or (
                                _err.get("message") if isinstance(_err, dict) else str(_err)
                            ) or ""
                            _line = f"{_icon} **{_sid}**"
                            if _reason:
                                _line += f" — _{_reason}_"
                            st.markdown(_line)
            except Exception:
                pass

        final_csv = summary.get("final_dataset_path") or ""
        if final_csv and Path(final_csv).exists():
            # Before / After side-by-side
            st.markdown("### Before & After")
            col_before, col_after = st.columns(2)
            with col_before:
                st.markdown("**Raw**")
                if st.session_state.upload_path and Path(st.session_state.upload_path).exists():
                    try:
                        df_raw_cmp = pd.read_csv(st.session_state.upload_path, low_memory=False)
                        st.dataframe(
                            _safe_for_arrow(df_raw_cmp.head(int(preview_rows))),
                            use_container_width=True,
                        )
                    except Exception:
                        st.caption("(could not reload raw file)")
            with col_after:
                st.markdown("**Cleaned**")
                df_clean = pd.read_csv(final_csv, low_memory=False)
                st.dataframe(
                    _safe_for_arrow(df_clean.head(int(preview_rows))),
                    use_container_width=True,
                )

            st.markdown("---")
            _show_diff_summary(summary)

            st.markdown("---")
            st.download_button(
                label="⬇️  Download cleaned CSV",
                data=Path(final_csv).read_bytes(),
                file_name="cleaned_latest.csv",
                mime="text/csv",
                type="primary",
                use_container_width=False,
            )
        else:
            st.warning("Final cleaned CSV not found. Check stage2/data_versions.")

        with st.expander("🔎 Run summary JSON", expanded=False):
            st.json(summary)

        report_path = summary.get("final_report_path") or ""
        if report_path and Path(report_path).exists():
            with st.expander("📄 Final Report JSON", expanded=False):
                st.json(Path(report_path).read_text(encoding="utf-8"))

        st.markdown("---")
        if st.button("🔄 Start New Run", use_container_width=False):
            for _k in ("summary", "pending_plan", "edit_steps",
                       "skipped_steps", "profiling_report"):
                st.session_state[_k] = None
            st.rerun()
