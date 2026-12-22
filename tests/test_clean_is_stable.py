"""What W9 needs of the Cleaner: cleaning comes to rest, and looking changes nothing."""

import asyncio
from pathlib import Path

from mcp_server.mcp_app import clean_dataset, profile_dataset, validate_quality
from mcp_server.tools._utils import read_raw
from test_repair import SHOP, _pick, _rule, _scale, shop


def _intent(path):
    return {
        "intent_contract_version": "1", "dataset_path": path, "detected_issues": [],
        "analysis": {"resolved_columns": [
            {"name": c, "role": r} for c, r in SHOP["roles"].items()]},
        "column_scope": {"columns": list(SHOP["roles"]), "mutation": "advisory"},
        "constraints": {
            "constraint_contract_version": "2",
            "permissions": {"write_columns": ["revenue"],
                            "row_removal": ["exact_duplicate"], "schema_change": False},
            "unit_price_rules": [_rule(SHOP)]},
    }


def _clean(tmp_path, frame, name):
    path = tmp_path / f"{name}.csv"
    frame.to_csv(path, index=False)
    result = asyncio.run(clean_dataset(
        str(path), run_id=name, artifact_root=str(tmp_path), intent=_intent(str(path))))
    assert "error_type" not in result, result
    return read_raw(result["cleaned_path"]), result


def test_clean_data_stays_as_it_is(tmp_path):
    frame = shop(1500)
    out, result = _clean(tmp_path, frame, "clean")
    assert out.to_dict("list") == {c: frame[c].tolist() for c in frame}
    assert result["semantic_no_change"] is True and result["needs_review"] is False


def test_a_second_round_has_nothing_left_to_do(tmp_path):
    frame = shop(1500)
    _scale(frame, _pick(frame, .03, 4), "revenue", 10)
    _scale(frame, _pick(frame, .02, 5), "revenue", 7)  # only ever flagged
    frame.loc[_pick(frame, .02, 6), "revenue"] = ""
    once, first = _clean(tmp_path, frame, "once")
    assert first["semantic_no_change"] is False
    _, second = _clean(tmp_path, once, "twice")
    assert second["semantic_no_change"] is True
    rule = second["constraint_enforcement"]["rule_results"][0]
    assert (rule["rows_repaired"], rule["rows_filled"]) == (0, 0)


def test_profiling_and_the_quality_check_leave_the_file_alone(tmp_path):
    frame = shop(300)
    _scale(frame, [3, 40], "revenue", 10)
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    before = Path(path).read_bytes()
    asyncio.run(profile_dataset(str(path), artifact_root=str(tmp_path),
                                intent=_intent(str(path))))
    asyncio.run(validate_quality(str(path), intent=_intent(str(path))))
    assert Path(path).read_bytes() == before
