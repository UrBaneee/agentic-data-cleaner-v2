"""C3: the row map, on synthetic tables."""
import asyncio
import hashlib
import json

import pytest

from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS
from agent.row_map import RowTracker
from mcp_server.mcp_app import clean_dataset
from mcp_server.tools._utils import read_raw

#            0        1        2        3         4        5         6
CSV = "k,v\na,1\nb,2\na,1\nc,3\n a ,1\nd,4000\nb,2\n" + "".join(f"e{i},{i % 5}\n" for i in range(20))


def _step(i, tool, params=None):
    return {"step_id": f"s{i}", "mcp_tool": tool, "depends_on": [],
            "inputs": {"dataset_ref": "current"}, "params": params or {},
            "effects": {"mutates_dataset": False, "produces_new_dataset_version": False,
                        "new_dataset_ref": None, "produces_diff": False,
                        "reversible": "not_applicable"},
            "guards": {"on_guard_fail": "halt"},
            "decision": {"confidence": 0.95, "risk_level": "medium", "why": "t"}}


def _clean(tmp_path, steps, **kwargs):
    csv = tmp_path / "in.csv"
    csv.write_text(CSV)
    plan = {"intent": {"dataset_path": str(csv), "detected_issues": []},
            "global_constraints": DEFAULT_GLOBAL_CONSTRAINTS, "steps": steps}
    result = asyncio.run(clean_dataset(str(csv), plan=json.dumps(plan), run_id="r",
                                       artifact_root=str(tmp_path), **kwargs))
    return str(csv), result


def _load(result):
    info = result["row_map"]
    data = open(info["path"], "rb").read()
    assert hashlib.sha256(data).hexdigest() == info["sha256"]
    content = json.loads(data)
    assert content["kind"] == info["kind"]
    return content


def test_edits_only_is_the_identity(tmp_path):
    csv, result = _clean(tmp_path, [_step(1, "clean_strings")])
    content = _load(result)
    assert content["kind"] == "identity" and content["removed"] == []
    assert content["output_to_input"] == list(range(content["input_rows"]))
    status = json.loads((tmp_path / "r/clean_status.json").read_text())
    assert status["row_map_sha256"] == result["row_map"]["sha256"]


def test_removed_rows_name_their_match_and_follow_chains(tmp_path):
    csv, result = _clean(tmp_path, [
        _step(1, "deduplicate"),                 # 2 -> 0, 6 -> 1
        _step(2, "clean_strings"),               # " a " becomes "a"
        _step(3, "deduplicate"),                 # 4 -> 0
        _step(4, "handle_outliers", {"action": "remove", "columns": ["v"]}),
        _step(5, "deduplicate", {"subset": ["v"]}),
    ])
    content = _load(result)
    removed = {r["input_row"]: r for r in content["removed"]}
    assert removed[2]["duplicate_of"] == 0 and removed[6]["duplicate_of"] == 1
    assert removed[4]["duplicate_of"] == 0
    assert (removed[5]["reason"], removed[5]["duplicate_of"]) == ("outlier", None)
    kept = content["output_to_input"]
    assert kept == sorted(kept) and len(kept) == content["output_rows"]
    assert sorted(kept + list(removed)) == list(range(content["input_rows"]))
    for record in content["removed"]:
        if record["reason"] == "duplicate":
            assert record["duplicate_of"] in kept, record
    before, after = read_raw(csv), read_raw(result["cleaned_path"])
    assert [before["v"][i] for i in kept] == after["v"].tolist()


def test_fuzzy_matches_are_recorded(tmp_path):
    pytest.importorskip("rapidfuzz")
    csv, result = _clean(tmp_path, [_step(1, "deduplicate",
                                          {"method": "fuzzy", "subset": ["k"]})])
    removed = {r["input_row"]: r for r in _load(result)["removed"]}
    assert removed[2]["duplicate_of"] == 0 and removed[2]["match"] == "fuzzy"


def test_no_map_when_it_cannot_be_told(tmp_path):
    source, shorter = tmp_path / "a.csv", tmp_path / "b.csv"
    source.write_text("k\n1\n2\n")
    shorter.write_text("k\n1\n")
    for before, alignment in ((str(source), None), ("elsewhere.csv", None),
                              (str(source), {"kept": [0], "reason": "duplicate",
                                             "duplicate_of": None})):
        tracker = RowTracker(str(source))
        tracker.observe("deduplicate", "r1_s01", before, str(shorter), alignment)
        assert tracker.write(str(shorter), tmp_path / "m.json") is None
    assert RowTracker(str(source)).write(str(shorter), tmp_path / "m.json") is None


def test_alignment_stays_out_of_the_run_log(tmp_path):
    _clean(tmp_path, [_step(1, "deduplicate")])
    assert "row_alignment" not in (tmp_path / "r/run_log_stage2.json").read_text()
