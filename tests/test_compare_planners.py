"""The planner comparison script: its money limit, its scores, a stub run."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare_planners as compare  # noqa: E402


def test_a_request_that_does_not_fit_is_not_sent(tmp_path):
    ledger = compare.Ledger(tmp_path / "money.json")
    first = ledger.reserve("a", 0.6, 1.0)
    ledger.settle(first, 0.5)
    ledger.reserve("b", 0.4, 1.0)
    ledger.close("b")  # ended without settling: charged in full
    assert ledger.read()["spent"] == pytest.approx(0.9)
    with pytest.raises(RuntimeError, match="money limit"):
        ledger.reserve("c", 0.2, 1.0)
    assert ledger.read()["refused"] == 1


def test_either_of_two_identical_rows_may_be_the_one_removed():
    dirty = pd.DataFrame({"revenue": ["50.00", "", "8.00", "8.00"]})
    truth = pd.DataFrame({"revenue": ["5.00", "6.00", "8.00", "8.00"]})
    out = pd.DataFrame({"revenue": ["5", "6.20", "8.00"]})
    got = compare.score(dirty, truth, [2], out, [0, 1, 3])
    assert (got["repaired"], got["estimated"], got["wrongly_changed"], got["missed"]) == (1, 1, 0, 0)
    assert (got["copies_removed"], got["other_rows_removed"]) == (1, 0)


def test_only_the_named_keys_are_read(tmp_path, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "DMX_API_KEY", "DMX_API_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    env = tmp_path / "keys"
    env.write_text("export DMX_API_KEY='d'\nANTHROPIC_API_KEY=a\nOPENAI_API_KEY=o\n")
    assert compare._keys(str(env)) == {"DMX_API_KEY": "d", "ANTHROPIC_API_KEY": "a"}


@pytest.mark.parametrize("limit, valid", [("2", True), ("0.001", False)])
def test_a_stub_run_from_start_to_finish(tmp_path, limit, valid):
    out = tmp_path / "out"
    compare.main(["--stub", "--out", str(out), "--limit-usd", limit,
                  "--tables", "magnitude", "--repeats", "1", "--settings", "haiku,glm-low"])
    results = [json.loads(line) for line in (out / "results.jsonl").read_text().splitlines()]
    assert [r["valid_plan"] for r in results] == [valid, valid]
    money = json.loads((out / "money.json").read_text())
    assert money["spent"] <= float(limit) and not money["open"]
    assert all(("usd" in q) is valid for r in results for q in r["requests"])
