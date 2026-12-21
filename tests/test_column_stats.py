"""C6 / W4: descriptive column statistics in the profile."""
import asyncio
import json

import pandas as pd

from agent.llm_planner import _prompt_copy
from mcp_server.tools.column_stats import STATS_KEYS
from mcp_server.tools.profiling import run as profiling_run


def _profile(tmp_path, frame):
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    result = profiling_run(str(path), {}, str(tmp_path / "run"))["profile"]
    return result, {c["name"]: c for c in result["columns"]}


def _sales():
    revenue = [100.0] * 100 + [50.0] * 100
    revenue[3] = 1000.0      # ten times its group
    revenue[150] = -50.0     # a refund
    return pd.DataFrame({
        "region": ["East"] * 100 + ["West"] * 99 + ["Nrth"],
        "revenue": revenue,
        "day": ["2024-01-05"] * 199 + ["05/01/2024"],
    })


def test_numeric_summary_compares_values_with_their_group(tmp_path):
    _, columns = _profile(tmp_path, _sales())
    summary = columns["revenue"]["numeric_summary"]
    assert summary["rows"] == 200
    assert summary["negative_count"] == 1
    assert summary["max"] == 1000.0
    grouped = summary["ratio_to_group_median"][0]
    assert grouped["group_by"] == "region"
    # "Nrth" has one row, too few for a median
    assert (grouped["groups"], grouped["rows"]) == (2, 199)
    assert grouped["over_5"] == 1
    assert grouped["examples"] == [{"value": 1000.0, "group": "East", "ratio": 10.0}]


def test_rare_categories_and_odd_formats_are_listed(tmp_path):
    _, columns = _profile(tmp_path, _sales())
    assert columns["region"]["low_frequency_values"]["examples"] == [
        {"value": "Nrth", "rows": 1}]
    odd = columns["day"]["format_mismatch"]
    assert odd["dominant_shape"] == "9-9-9"
    assert (odd["mismatched_rows"], odd["examples"]) == (1, ["05/01/2024"])


def test_identifiers_blanks_and_infinities_are_left_out(tmp_path):
    frame = pd.DataFrame({
        "zip": ["00123", "00456"] * 10,
        "empty": [None] * 20,
        "ratio": ["inf", "1.5"] * 10,
    })
    profile, columns = _profile(tmp_path, frame)
    assert "numeric_summary" not in columns["zip"]
    assert not set(STATS_KEYS) & set(columns["empty"])
    assert columns["ratio"]["numeric_summary"]["rows"] == 10
    json.dumps(profile, allow_nan=False)


def test_the_planner_prompt_does_not_carry_the_statistics(tmp_path):
    profile, columns = _profile(tmp_path, _sales())
    assert set(STATS_KEYS) <= {k for c in columns.values() for k in c}
    shown, _ = _prompt_copy(profile, {})
    assert not any(set(STATS_KEYS) & set(c) for c in shown["columns"])
    assert "numeric_summary" in profile["columns"][1]   # the report keeps them


def test_profile_dataset_returns_the_statistics_beside_the_columns(tmp_path):
    from mcp_server.mcp_app import profile_dataset

    path = tmp_path / "data.csv"
    _sales().to_csv(path, index=False)
    out = asyncio.run(profile_dataset(str(path), run_id="s1", artifact_root=str(tmp_path)))
    assert set(out["column_stats"]) == {"region", "revenue", "day"}
    assert set(out["columns"][0]) == {
        "name", "dtype", "null_pct", "null_ratio", "unique_count", "sample_values"}
