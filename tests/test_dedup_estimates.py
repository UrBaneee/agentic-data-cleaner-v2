"""Cells filled or repaired must not decide what counts as a copy (K6)."""
from mcp_server.tools import deduplicate
from mcp_server.tools._utils import read_raw


def _kept(tmp_path, rows, compare_as):
    path = tmp_path / "v0.csv"
    path.write_text("product,revenue\n" + "".join(f"{p},{r}\n" for p, r in rows))
    out = deduplicate.run(str(path), {"raw_text_compare": True, "compare_as": compare_as},
                          str(tmp_path / "run"))
    return read_raw(out["output_dataset_path"]).values.tolist()


def test_two_different_estimates_for_blank_cells_are_both_kept(tmp_path):
    rows = [("lamp", "20.00"), ("lamp", "25.00")]
    kept = _kept(tmp_path, rows, {"revenue": {"0": "", "1": ""}})
    assert kept == [list(r) for r in rows]


def test_copies_that_were_given_the_same_estimate_are_still_copies(tmp_path):
    rows = [("lamp", "20.00"), ("lamp", "20.00")]
    assert _kept(tmp_path, rows, {"revenue": {"0": "", "1": ""}}) == [list(rows[0])]


def test_an_estimate_does_not_make_a_copy_of_a_recorded_amount(tmp_path):
    rows = [("lamp", "20.00"), ("lamp", "20.00")]
    assert len(_kept(tmp_path, rows, {"revenue": {"1": ""}})) == 2
