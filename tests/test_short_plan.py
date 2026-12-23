"""The model planner's short form, for requests with `constraints`."""

import asyncio
import json
import sys

import pytest

from agent import identity, short_plan
from mcp_server.mcp_app import clean_dataset
from mcp_server.tools._utils import read_raw
from test_call_protocol import Stub
from test_model_plan import INTENT, PRICE, REPLY, _table


def reduced(plan):
    """A full plan cut down to what the short form asks the model for."""
    return {"steps": [
        {"tool": s["mcp_tool"], "params": s["params"], "why": s["decision"]["why"][:60]}
        for s in plan["steps"]
        if s["mcp_tool"] not in ("profile_dataset", "extract_patterns", "validate_data",
                                 "compute_metrics", "generate_report")]}


SHORT = reduced(REPLY)


def _clean(tmp_path, monkeypatch, *replies, path=None, mode="llm", finish_reason=None):
    fake = Stub(*replies) if replies else None
    if fake and finish_reason:
        plain = fake.completion

        def completion(**kwargs):
            response = plain(**kwargs)
            response.choices[0].finish_reason = finish_reason
            return response

        fake.completion = completion
    if fake:
        monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    path = path or _table(tmp_path / "v0.csv")
    result = asyncio.run(clean_dataset(
        path, run_id=f"r_{mode}", artifact_root=str(tmp_path), planner_mode=mode,
        intent={**INTENT, "dataset_path": path}))
    return path, result, fake


def _table_of(result):
    return read_raw(result["cleaned_path"]).to_dict("list")


def _ran(result):
    return [s["mcp_tool"] for s in result["execution_plan"]["steps"]
            if s["execution_status"] == "executed"]


def _expected(path):
    before = read_raw(path)
    expected = before.iloc[:200].copy()
    for row in (4, 16, 29):
        expected.loc[row, "revenue"] = \
            f"{PRICE[expected['product'][row]] * int(expected['units'][row]):.2f}"
    return expected.to_dict("list")


def test_a_short_reply_gives_the_same_table_as_the_full_one(tmp_path, monkeypatch):
    path, short, fake = _clean(tmp_path, monkeypatch, SHORT)
    assert _table_of(short) == _expected(path)
    assert len(fake.requests) == 1 and short["needs_review"] is False
    assert _ran(short) == [
        "extract_patterns", "handle_missing", "repair_magnitude", "deduplicate",
        "validate_data", "compute_metrics", "generate_report"]
    assert {s["confidence"] for s in short["execution_plan"]["steps"]} == {None}
    (tmp_path / "full").mkdir()
    _, full, _ = _clean(tmp_path / "full", monkeypatch, REPLY)
    assert _table_of(full) == _table_of(short)


@pytest.mark.parametrize("copies", [1, 100], ids=["201 rows", "20001 rows"])
def test_the_rule_plan_in_short_form_gives_the_same_table(tmp_path, monkeypatch, copies):
    path = tmp_path / "v0.csv"
    _table(path)
    lines = path.read_text().splitlines()
    # the same sales on further days, so that only the last row is a copy
    body = [f"{year}{row[4:]}" for year in range(2021, 2021 + copies)
            for row in lines[1:-1]] + [lines[-1]]
    path.write_text("\n".join([lines[0], *body]) + "\n")
    _, by_rules, _ = _clean(tmp_path, monkeypatch, path=str(path), mode="rule")
    plan = json.loads(next(tmp_path.rglob("plan_stage2.json")).read_text())
    (tmp_path / "llm").mkdir()
    _, by_model, _ = _clean(tmp_path / "llm", monkeypatch, reduced(plan), path=str(path))
    assert _table_of(by_model) == _table_of(by_rules)
    after = _table_of(by_model)  # every amount is price times units again
    assert len(after["revenue"]) == 200 * copies
    assert all(float(r) == PRICE[p] * int(u)
               for r, p, u in zip(after["revenue"], after["product"], after["units"]))


def test_the_order_of_the_reply_does_not_matter(tmp_path, monkeypatch):
    path, result, _ = _clean(tmp_path, monkeypatch, {"steps": SHORT["steps"][::-1]})
    assert _table_of(result) == _expected(path)


def test_an_empty_list_gets_only_the_repair_the_rule_calls_for(tmp_path, monkeypatch):
    path, result, _ = _clean(tmp_path, monkeypatch, {"steps": []})
    assert _ran(result) == ["extract_patterns", "repair_magnitude",
                            "compute_metrics", "generate_report"]
    changed = read_raw(path)
    after = read_raw(result["cleaned_path"])
    cells = changed["revenue"] != after["revenue"]
    assert sum(cells) == 1 and changed["revenue"][cells].iloc[0] != ""  # no fill


def test_one_step_that_does_not_run_does_not_take_the_others_with_it(tmp_path, monkeypatch):
    steps = [{"tool": "normalize_dates", "params": {"date_columns": ["date"]}},
             *SHORT["steps"]]  # date is not writable
    path, result, _ = _clean(tmp_path, monkeypatch, {"steps": steps})
    assert _table_of(result) == _expected(path)
    assert [b["mcp_tool"] for b in result["constraint_enforcement"]["blocked"]
            if b["effect"] == "step_skipped"] == ["normalize_dates"]


@pytest.mark.parametrize("steps,message", [
    ([{"tool": "fix_everything", "params": {}}], "unknown tool 'fix_everything'"),
    ([{"tool": "handle_missing"}], "needs a params object"),
    ([{"tool": "handle_missing", "params": None}], "needs a params object"),
    ([{"params": {}}], "has no tool"),
    (["deduplicate"], "must be an object"),
    ([{"tool": "deduplicate"}, {"tool": "remove_duplicates"}], "listed twice"),
    ([{"tool": "deduplicate", "params": {"keep": "first"}}], "unsupported parameter"),
], ids=["unknown tool", "no params", "null params", "no tool", "not an object",
        "twice", "unknown parameter"])
def test_a_bad_short_reply_fails_planning(tmp_path, monkeypatch, steps, message):
    _, result, fake = _clean(tmp_path, monkeypatch, {"steps": steps})
    assert (result["error_type"], result["reason"]) == ("planning_failed", "plan_validation")
    assert message in result["message"]
    assert len(fake.requests) == 3 and "cleaned_path" not in result


def test_a_retry_says_what_was_wrong(tmp_path, monkeypatch):
    path, result, fake = _clean(
        tmp_path, monkeypatch, {"steps": [{"tool": "fix_everything"}]}, SHORT)
    assert _table_of(result) == _expected(path)
    assert "unknown tool 'fix_everything'" in fake.requests[1]["messages"][1]["content"]


def test_a_truncated_short_reply_fails_once(tmp_path, monkeypatch):
    _, result, fake = _clean(tmp_path, monkeypatch, json.dumps(SHORT)[:-30],
                             finish_reason="length")
    assert (result["error_type"], result["reason"]) == ("planning_failed", "invalid_json")
    assert len(fake.requests) == 1


def test_the_short_texts_are_part_of_the_planner_identity(monkeypatch):
    before = identity.planner_config_fingerprint()
    monkeypatch.setitem(short_plan.TOOL_TEXTS, "deduplicate", "changed")
    assert identity.planner_config_fingerprint() != before
