# mcp_server/tools/profiling.py
from __future__ import annotations

from typing import Any, Dict
from pathlib import Path
import re
import pandas as pd

from ._utils import AMBIGUOUS_NULLS, ensure_dirs, read_csv, write_json, utc_now
from .column_stats import add_column_stats
from .number_text import mostly_numbers, number_facts

"""
Tool: profiling

What this tool does (as implemented):
- Reads the input CSV into a DataFrame.
- Produces a lightweight dataset profile:
  - row_count, column_count
  - per-column stats: inferred_type, null_ratio, unique_ratio, example_values
  - issues_detected:
    - "missing_values" if any column has null_ratio > 0
    - "possible_duplicates" if any duplicate row exists in the dataset
- Writes a JSON report to:
  {run_dir}/reports/step_01_profile.json

Inputs:
- dataset_path (str): Path to the dataset CSV.
- params (Dict[str, Any]): Currently unused in this implementation.
- run_dir (str): Stage run directory where artifacts are written.

Outputs (returned dict):
- profile (dict): The computed profile payload (intended for executor/run_state.profile).
- report_path (str): File path to the written profile JSON report.

Side effects:
- Creates directories under run_dir (reports/).
- Writes a profile report JSON file.

Notes:
- This tool does not mutate the dataset; it only analyzes and reports.
"""


def _looks_numeric_series(s: pd.Series) -> bool:
      # 如果是 object/string，但大多数值都能转成数字，就认为"看起来是数字"
      if pd.api.types.is_numeric_dtype(s):
           return True
      if s.dtype != "object":
           return False
      x = pd.to_numeric(s.dropna().astype(str), errors="coerce")
      if len(x) == 0:
           return False
      return float(x.notna().mean()) >= 0.75  # lowered: 90%→75% to catch mostly-numeric cols


# Keywords that strongly suggest a column is an identifier / code and should
# NOT be coerced to a numeric type even when all values look like numbers.
_IDENTIFIER_NAME_KEYWORDS = frozenset({
    "zip", "postal", "postcode", "post_code",
    "phone", "mobile", "cell", "fax", "tel", "telephone",
    "ssn", "sin", "ein", "tin", "vat",
    "iban", "bic", "swift", "routing",
    "barcode", "isbn", "upc", "ean",
    "imei", "serial",
    "account_no", "account_num", "acct_no", "acct_num",
    "npi", "ndc",
})

_IDENTIFIER_NAME_RE = re.compile(
    r"(zip|phone|mobile|fax|ssn|postal|barcode|serial|imei|routing|iban|ean|upc|isbn)$",
    re.IGNORECASE,
)


def _looks_like_identifier_col(col_name: str, series: pd.Series) -> bool:
    """
    Return True if this column appears to be an identifier / formatted code that
    should NOT be coerced to numeric (zip codes, phone numbers, SSNs, barcodes…).

    Checks (in order):
      1. Column name contains known identifier keyword.
      2. Values have leading zeros — numeric but zero-padded = identifier.
      3. Values match phone-like patterns (digits + separators -, (, ), space, .).
    """
    name_lower = col_name.lower()

    # 1. Name-based check
    if any(kw in name_lower for kw in _IDENTIFIER_NAME_KEYWORDS):
        return True
    if _IDENTIFIER_NAME_RE.search(name_lower):
        return True

    # 2 & 3. Content-based checks on a small sample
    str_vals = series.dropna().astype(str).head(50)
    if len(str_vals) == 0:
        return False

    # 2. Leading zeros: starts with "0" and consists only of digits
    leading_zero_frac = float(
        str_vals.apply(lambda v: bool(v.startswith("0") and re.match(r"^\d+$", v.strip())))
        .mean()
    )
    if leading_zero_frac > 0.1:  # > 10% of values have leading zeros
        return True

    # 3. Phone-like: 7-15 chars of digits + allowed separators, AND has at least
    #    one separator (pure digit strings ≤ 6 digits are just short integers).
    def _is_phone_like(v: str) -> bool:
        stripped = v.strip()
        if not re.match(r"^\+?[\d\s\-\(\)\.]{7,20}$", stripped):
            return False
        return bool(re.search(r"[\-\(\)\.\s]", stripped))

    phone_like_frac = float(str_vals.apply(_is_phone_like).mean())
    if phone_like_frac > 0.5:
        return True

    return False


def _detect_dayfirst(series: pd.Series) -> bool:
    """
    Heuristic: scan the first numeric component of each date string.
    If ANY value has a 1-2 digit first component that exceeds 12, the value
    CANNOT be a month — so the format MUST be day-first (DD/MM/YYYY etc.).

    4-digit first components (YYYY-…) are skipped — they unambiguously indicate
    ISO / year-first format and don't contribute to the day-first decision.
    """
    str_vals = series.dropna().astype(str).head(100)
    for v in str_vals:
        m = re.match(r"^\s*(\d{1,4})\s*[/\-\.\s]", v)
        if m:
            part = m.group(1)
            if len(part) == 4:
                # Year-first format — not relevant to dayfirst ambiguity
                continue
            if int(part) > 12:
                return True
    return False

def run(dataset_path: str, params: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    d = ensure_dirs(run_dir)
    df = read_csv(dataset_path)

    prof = {
        "dataset_path": dataset_path,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": [],
        "issues_detected":  {
            "static": [],
            "patterns": []   # ⬅️ 先留空，Stage2 填
        },
        "generated_at": utc_now(),
    }

    
    # 列级统计（非常简化但好用）
    for col in df.columns:
        s = df[col]
        null_ratio = float(s.isna().mean())
        nunique = int(s.nunique(dropna=True))
        unique_ratio = float(nunique / max(len(s), 1))
        inferred_type = str(s.dtype)

        looks_numeric = _looks_numeric_series(s)
        # amounts written as text ("$1,234.50", "-") are numbers too
        written = {}
        if s.dtype == "object" and not looks_numeric:
            looks_numeric = mostly_numbers(s.dropna().astype(str))
        if s.dtype == "object" and looks_numeric:
            written = number_facts(s.dropna().astype(str))

        # Identifier guard: check whether this column is a formatted code (zip,
        # phone, SSN, barcode…) that should NOT be coerced to float.
        #
        # Two-tier check:
        #   1. Name-based — works for ALL dtypes (int64, float64, object).
        #      Important for int64 columns because pandas silently strips leading
        #      zeros at CSV read time ("01234" → 1234) before we can inspect them.
        #   2. Content-based — only available for object-dtype columns (leading zeros
        #      and phone separators are still visible in the raw string values).
        #
        # NOTE: is_identifier=True does NOT flip looks_numeric — the column genuinely
        # contains numeric-parseable values.  Downstream components (planner,
        # coerce_types) check is_identifier independently to decide whether to skip.
        is_identifier = False
        # Tier 1 — name-based: applies to all numeric-looking or already-numeric columns.
        # This is the only reliable check for int64/float64 columns because pandas strips
        # leading zeros at CSV-read time before profiling even starts.
        if looks_numeric or pd.api.types.is_numeric_dtype(s):
            name_lower = col.lower()
            if (
                any(kw in name_lower for kw in _IDENTIFIER_NAME_KEYWORDS)
                or bool(_IDENTIFIER_NAME_RE.search(name_lower))
            ):
                is_identifier = True

        # Tier 2 — content-based: applies to ALL object-dtype columns.
        # Catches phone numbers with separators (555-123-4567) and zero-padded codes
        # ("01234") that appear in mixed-content columns pandas kept as object dtype.
        # Also overrides looks_numeric when content reveals it's an identifier.
        if not is_identifier and s.dtype == "object":
            if _looks_like_identifier_col(col, s):
                is_identifier = True
                looks_numeric = False  # content evidence overrides numeric inference

        # looks_date detection (object columns only, only if not looks_numeric)
        # pandas 2.x vectorised pd.to_datetime fails silently on mixed-format
        # series (e.g. ISO + DD/MM/YYYY in the same column).  Element-wise
        # parsing via .apply() handles each value independently and is accurate
        # for the small profiling sample (≤ 100 rows).
        looks_date = False
        dayfirst_likely = False
        if s.dtype == "object" and not looks_numeric:
            sample = s.dropna().head(100).astype(str)
            if len(sample) > 0:
                import warnings as _warnings
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore", UserWarning)
                    parsed = sample.apply(lambda v: pd.to_datetime(v, errors="coerce"))
                if float(parsed.notna().mean()) >= 0.8:
                    looks_date = True
                    # Detect whether the date format is day-first (DD/MM/…).
                    # If any value's first 1-2 digit component exceeds 12 it MUST
                    # be a day — months only go to 12.
                    dayfirst_likely = _detect_dayfirst(sample)

        # Per-column dirty-string counts (object columns only)
        pseudo_null_count = 0
        whitespace_padded_count = 0
        if s.dtype == "object":
            _PSEUDO_NULL_RE = re.compile(
                r"^\s*(n/?a|na|null|none|nan|-|\.+|--|missing|undefined|#n/a|#ref!|#value!)\s*$",
                re.IGNORECASE,
            )
            str_vals = s.dropna().astype(str)
            pseudo_null_count = int(str_vals.apply(
                lambda v: v.strip() not in AMBIGUOUS_NULLS
                and bool(_PSEUDO_NULL_RE.match(v))).sum())
            whitespace_padded_count = int(str_vals.apply(lambda v: v != v.strip()).sum())

        # Abbreviation casing: column has Title-Case long values (like "Engineering")
        # alongside short all-lowercase values (like "hr") that are abbreviations
        # requiring uppercasing.  Since "hr" has only one variant the existing
        # most-frequent-variant check cannot detect it — this flag triggers a separate
        # abbreviation_columns pass in clean_strings.
        abbreviation_casing = False
        # Use an absolute unique-count cap rather than unique_ratio: a small test
        # dataset with 6 departments in 9 rows would fail a ratio-based threshold
        # (6/9=0.67) even though 6 departments is clearly a categorical column.
        if s.dtype == "object" and not looks_numeric and not looks_date and nunique <= 30:
            non_null_str = s.dropna().astype(str)
            if len(non_null_str) > 0:
                unique_vals = non_null_str.unique()
                # Long Title-Case values: len > 3 AND the stripped value equals its title form
                title_case_long = [
                    v for v in unique_vals
                    if len(v.strip()) > 3 and v.strip() == v.strip().title()
                ]
                # Short all-lowercase values: stripped len ≤ 3 AND all chars are lowercase
                short_lowercase = [
                    v for v in unique_vals
                    if len(v.strip()) <= 3 and v.strip().islower() and v.strip().isalpha()
                ]
                if len(title_case_long) >= 1 and len(short_lowercase) >= 1:
                    abbreviation_casing = True

        # Case inconsistency detection for low-cardinality object columns
        case_inconsistent = False
        if (
            s.dtype == "object"
            and not looks_numeric
            and not looks_date
            and unique_ratio < 0.5
        ):
            unique_vals = s.dropna().astype(str).unique()
            lower_groups: dict = {}
            for v in unique_vals:
                lower_groups.setdefault(v.lower(), []).append(v)
            # Inconsistent if any lowercase group has more than one case variant
            if any(len(variants) > 1 for variants in lower_groups.values()):
                case_inconsistent = True
        elif (
            s.dtype == "object"
            and not looks_numeric
            and not looks_date
            and unique_ratio >= 0.5
        ):
            # Re-check using lowercase-normalized cardinality: a column may have a high
            # raw unique_ratio due to dirty data (pseudo-nulls, trailing spaces) but still
            # be a low-cardinality categorical column once values are normalised.
            unique_vals = s.dropna().astype(str).unique()
            lower_groups: dict = {}
            for v in unique_vals:
                lower_groups.setdefault(v.lower().strip(), []).append(v)
            lower_unique_ratio = float(len(lower_groups) / max(len(s), 1))
            if lower_unique_ratio < 0.5:
                # Inconsistent if any lowercase group has more than one case variant
                if any(len(variants) > 1 for variants in lower_groups.values()):
                    case_inconsistent = True

        prof["columns"].append(
            {
                "name": col,
                "inferred_type": inferred_type,
                "null_ratio": null_ratio,
                "unique_ratio": unique_ratio,
                "example_values": [x for x in s.dropna().astype(str).head(2).tolist()],
                "looks_numeric": bool(looks_numeric),
                "looks_date": bool(looks_date),
                "dayfirst_likely": bool(dayfirst_likely),
                "is_identifier": bool(is_identifier),
                "pseudo_null_count": pseudo_null_count,
                "whitespace_padded_count": whitespace_padded_count,
                "case_inconsistent": bool(case_inconsistent),
                "abbreviation_casing": bool(abbreviation_casing),
                **written,
            }
        )

    add_column_stats(df, prof["columns"])

    row_count = int(df.shape[0])
    duplicate_mask = df.duplicated(keep="first")
    duplicate_row_count = int(duplicate_mask.sum())
    duplicate_row_ratio = float(
        duplicate_row_count / row_count) if row_count else 0.0

    prof["duplicates"] = {
        "method": "exact_row",
        "duplicate_row_count": duplicate_row_count,
        "duplicate_row_ratio": round(duplicate_row_ratio, 6),
    }

    # issues_detected
    if any(c["null_ratio"] > 0 for c in prof["columns"]):
        prof["issues_detected"]["static"].append("missing_values")
    if duplicate_row_count > 0:
        prof["issues_detected"]["static"].append("possible_duplicates")

    # --- Near-duplicate estimate (sample-based, requires rapidfuzz) ---
    # Only run on datasets with >=10 rows and at least one high-cardinality string column.
    # We deliberately EXCLUDE columns that look like identifiers or auto-generated values
    # (emails, URLs, sequential IDs like "Employee 1"/"Employee 2") because fuzzy matching
    # on those produces massive false-positive chains in Union-Find dedup.
    _near_dup_estimate = None
    _high_card_obj_col = None
    if row_count >= 10:
        def _looks_like_id_or_email(col_name: str, series: "pd.Series") -> bool:
            """Return True if this column should be excluded from near-dup analysis."""
            name_lower = col_name.lower()
            # Column name hints
            if any(kw in name_lower for kw in ("email", "mail", "url", "link", "id", "phone", "mobile")):
                return True
            # Email content: > 30% of non-null values contain "@"
            sample_vals = series.dropna().astype(str).head(50)
            if len(sample_vals) > 0 and (sample_vals.str.contains("@").mean() > 0.3):
                return True
            # Sequential pattern: values look like "Word N" (e.g. "Employee 42")
            # Heuristic: > 60% of values match "<alpha><space><digits>" pattern
            if len(sample_vals) > 0:
                seq_frac = sample_vals.str.match(r"^[A-Za-z ]+\d+$").mean()
                if seq_frac > 0.6:
                    return True
            return False

        obj_cols_high = [
            c for c in prof["columns"]
            if (c["inferred_type"] == "object"
                and c["unique_ratio"] > 0.5
                and not _looks_like_id_or_email(c["name"], df[c["name"]]))
        ]
        if obj_cols_high:
            _high_card_obj_col = max(obj_cols_high, key=lambda c: c["unique_ratio"])["name"]
            try:
                from rapidfuzz.fuzz import token_sort_ratio as _tsr
                _sample = df[_high_card_obj_col].dropna().astype(str)
                if len(_sample) > 200:
                    _sample = _sample.sample(200, random_state=42)
                _sample_list = _sample.tolist()
                _n_sample = len(_sample_list)
                if _n_sample >= 2:
                    _above = 0
                    _total_pairs = 0
                    for _i in range(_n_sample):
                        for _j in range(_i + 1, _n_sample):
                            _score = _tsr(_sample_list[_i], _sample_list[_j])
                            if _score >= 85:
                                _above += 1
                            _total_pairs += 1
                    _near_dup_estimate = _above / _total_pairs if _total_pairs > 0 else 0.0
                    # Raised from 0.05 → 0.20: a meaningful near-dup signal requires
                    # at least 20% of sampled pairs to be similar, not just 5%.
                    if _near_dup_estimate > 0.20:
                        prof["issues_detected"]["static"].append("near_duplicates")
            except ImportError:
                pass  # rapidfuzz not installed, skip silently

    prof["duplicates"]["near_duplicate_estimate"] = _near_dup_estimate
    prof["duplicates"]["near_duplicate_column"] = _high_card_obj_col

    if any(c["unique_ratio"] > 0.95 for c in prof["columns"]):
        prof["issues_detected"]["static"].append("high_cardinality")
    if any(
        (c["inferred_type"] == "object" and c.get("looks_numeric") and not c.get("is_identifier"))
        for c in prof["columns"]
    ):
        prof["issues_detected"]["static"].append("type_inconsistency")
    if any((c["inferred_type"] == "object" and c.get("looks_date") and not c.get("looks_numeric")) for c in prof["columns"]):
        prof["issues_detected"]["static"].append("date_format_inconsistency")

    # -------------------------
    # NEW: extra issues_detected
    # -------------------------
    cols = list(df.columns)

    # schema_inconsistency: duplicates / spaces / messy casing
    if len(set(cols)) != len(cols):
        prof["issues_detected"]["static"].append("schema_inconsistency")
    if any((" " in c) for c in cols) or any((c != c.strip()) for c in cols):
        prof["issues_detected"]["static"].append("schema_inconsistency")

        
    # NEW: outliers evidence (IQR)
    # =========================
    row_count = int(df.shape[0])  # 如果你上面 duplicates 已经算过，也可以复用
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    outlier_rows = set()
    for col in numeric_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        q1 = s.quantile(0.25)
        q3 = s.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (s < lower) | (s > upper)
        outlier_rows.update(s.index[mask].tolist())

    outlier_row_count = int(len(outlier_rows))
    outlier_row_ratio = float(outlier_row_count / row_count) if row_count else 0.0

    prof["outliers"] = {
        "method": "iqr",
        "outlier_row_count": outlier_row_count,
        "outlier_row_ratio": round(outlier_row_ratio, 6),
    }

    if outlier_row_count > 0:
        prof["issues_detected"]["static"].append("outlier_candidates")

    # dirty_string_values detection
    # Trigger if ANY value has whitespace padding (count > 0) or more than
    # 1% of values are pseudo-nulls ("N/A", "null", etc.).
    # The old 5% whitespace threshold was too high — a single padded value
    # (e.g. " Alice") is enough reason to run clean_strings.
    _dirty_string_triggered = False
    for col_info in prof["columns"]:
        if col_info.get("inferred_type") != "object":
            continue
        col_name = col_info["name"]
        s = df[col_name]
        non_null_count = int(s.notna().sum())
        if non_null_count == 0:
            continue
        pseudo_ratio = col_info["pseudo_null_count"] / non_null_count
        ws_count = col_info["whitespace_padded_count"]
        if pseudo_ratio > 0.01 or ws_count > 0:
            _dirty_string_triggered = True
            break
    if _dirty_string_triggered:
        prof["issues_detected"]["static"].append("dirty_string_values")

    if any(c.get("case_inconsistent") for c in prof["columns"]):
        prof["issues_detected"]["static"].append("case_inconsistency")

    report_path = Path(d["reports"]) / "step_01_profile.json"
    write_json(prof, report_path)

    # executor / run_state 需要的字段名
    return {
        "profile": prof,                 # 给 run_state.profile 用
        "report_path": str(report_path),  # 给 run_log 写
    }
