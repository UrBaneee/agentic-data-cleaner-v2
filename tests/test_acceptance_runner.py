import json
import subprocess
import sys
from pathlib import Path

from mcp_server.tools._utils import read_raw
from test_repair import SHOP, _money, _rule, _scale, shop

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "run_acceptance.py"


def test_the_runner_writes_the_files_and_prints_only_counts(tmp_path):
    frames = {}
    for name, seed in (("secret-name-a", 1), ("secret-name-b", 2)):
        folder = tmp_path / "scenarios" / name
        folder.mkdir(parents=True)
        frame = shop(rows=300, seed=seed)
        _scale(frame, [7], "revenue", 10)
        frame.at[9, "revenue"] = ""
        frame.to_csv(folder / "input.csv", index=False)
        (folder / "rule.json").write_text(json.dumps(_rule(SHOP)))
        (folder / "columns.json").write_text(json.dumps(SHOP["roles"]))
        frames[name] = frame

    done = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path / "scenarios"), str(tmp_path / "results")],
        capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout == "2 scenarios, 0 failed\n" and done.stderr == ""

    for name, frame in frames.items():
        out = tmp_path / "results" / name
        table = read_raw(str(out / "output.csv"))
        rows = json.loads((out / "row_map.json").read_text())["output_to_input"]
        assert rows == list(range(len(frame)))
        assert list(table.columns) == list(frame.columns)
        assert 7 in json.loads((out / "flags.json").read_text())
        assert float(table.at[7, "revenue"]) == float(_money(float(frame.at[7, "revenue"]) / 10))
        assert table.at[9, "revenue"] != ""
        untouched = [c for c in frame.columns if c != "revenue"]
        assert table[untouched].values.tolist() == frame[untouched].values.tolist()
