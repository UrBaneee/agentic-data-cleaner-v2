"""C1: call protocol "1" (appendix V.1, S1-S18) on a stub LLM."""
import asyncio
import hashlib
import json
import sys
import threading
import time
import types

import pytest

import mcp_server.mcp_app as app
from agent import identity
from mcp_server import call_protocol
from mcp_server.mcp_app import clean_dataset, get_cleaning_plan, health, profile_dataset
from mcp_server.tools._utils import read_raw

CSV = "name,score,note\n a ,1,x\nb,,y\n a ,1,x\n"


def _step(i, tool, params=None, confidence=0.95):
    return {"step_id": f"s{i}", "mcp_tool": tool, "depends_on": [],
            "inputs": {"dataset_ref": "current"}, "params": params or {},
            "effects": {"mutates_dataset": False, "produces_new_dataset_version": False,
                        "new_dataset_ref": None, "produces_diff": False,
                        "reversible": "not_applicable"},
            "guards": {"on_guard_fail": "halt"},
            "decision": {"confidence": confidence, "risk_level": "medium", "why": "t"}}


GOOD = {"intent": {"dataset_path": "whatever.csv", "detected_issues": []},
        "steps": [_step(1, "clean_strings", {"columns": ["name"]}),
                  _step(2, "deduplicate", confidence=0.1)]}


class Stub:
    """Stands in for litellm: each reply is a string, an exception or a callable."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def completion(self, **kwargs):
        self.requests.append(kwargs)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if callable(reply):
            reply = reply(kwargs)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        return types.SimpleNamespace(
            model="stub-model-1",
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=reply))],
            usage=types.SimpleNamespace(
                prompt_tokens=100, completion_tokens=10,
                prompt_tokens_details=types.SimpleNamespace(cached_tokens=40)))


@pytest.fixture
def stub(monkeypatch):
    def install(*replies):
        fake = Stub(*replies)
        monkeypatch.setitem(sys.modules, "litellm", fake)
        return fake

    monkeypatch.delenv("CLEANER_STRICT_RUN_ID", raising=False)
    monkeypatch.delenv("CLEANER_NO_RULE_FALLBACK", raising=False)
    return install


@pytest.fixture
def csv(tmp_path):
    path = tmp_path / "v0.csv"
    path.write_text(CSV)
    return str(path)


def _clean(tmp_path, csv, run_id="r_clean", **kwargs):
    return asyncio.run(clean_dataset(csv, run_id=run_id, artifact_root=str(tmp_path / "a"),
                                     **{"planner_mode": "llm", **kwargs}))


def _tree(tmp_path):
    return {str(p): p.stat().st_mtime_ns for p in (tmp_path / "a").rglob("*")}


def _constraints(write=("name",)):
    return {
        "analysis": {"resolution_status": "full",
                     "resolved_columns": [{"name": c, "role": "dimension"} for c in write]},
        "column_scope": {"columns": list(write)},
        "constraints": {"constraint_contract_version": "2",
                        "permissions": {"write_columns": list(write), "row_removal": [],
                                        "schema_change": False},
                        "unit_price_rules": []}}


USAGE_ONE = {"calls": 1, "prompt_tokens": 100, "cached_prompt_tokens": 40,
             "completion_tokens": 10, "calls_without_usage": 0, "attempts_failed": 0,
             "models": ["stub-model-1"]}


def test_response_keys_usage_and_prompt_copy(tmp_path, csv, stub):
    fake = stub(GOOD)
    result = _clean(tmp_path, csv)
    assert result["call_protocol_version"] == "1" and result["replayed"] is False
    assert result["llm_usage"] == USAGE_ONE
    assert result["row_map"]["kind"] == "identity" and result["semantic_no_change"] is False
    assert len(result["request_sha256"]) == 64
    assert len(result["planner_config_fingerprint"]) == 64
    assert set(result["cleaner_build"]) == {"commit", "dirty", "code_sha256"}

    sent = fake.requests[0]
    assert sent["max_retries"] == 0 and "timeout" not in sent
    assert "tool_choice" not in sent and "tools" not in sent
    prompt = sent["messages"][1]["content"]
    assert str(tmp_path) not in prompt and "generated_at" not in prompt
    assert "- Path: v0.csv\n" in prompt
    plan = json.loads((tmp_path / "a/r_clean/plan_stage2.json").read_text())
    assert plan["intent"]["dataset_path"] == str(csv)

    run_root = tmp_path / "a/r_clean"
    status = json.loads((run_root / "clean_status.json").read_text())
    stored = (run_root / "clean_result.json").read_bytes()
    assert status["state"] == "completed"
    assert status["result_sha256"] == hashlib.sha256(stored).hexdigest()
    assert status["output_sha256"] == result["output_sha256"]
    assert status["input_sha256"] == result["input_sha256"]
    assert status["row_map_sha256"] == result["row_map"]["sha256"]


def test_budget_is_the_timeout_and_zero_never_calls(tmp_path, csv, stub):
    fake = stub(GOOD)
    _clean(tmp_path, csv, planning_budget_s=60)
    assert 0 < fake.requests[0]["timeout"] <= 60

    fake = stub(GOOD)
    result = _clean(tmp_path, csv, run_id="zero", planning_budget_s=0)
    assert (result["error_type"], result["reason"]) == ("planning_failed", "budget_exhausted")
    assert result["llm_usage"]["calls"] == 0 and result["llm_usage"]["prompt_tokens"] == 0
    assert result["request_sha256"] and not fake.requests
    assert not (tmp_path / "a/zero").exists()

    result = _clean(tmp_path, csv, run_id="rule", planner_mode="rule", planning_budget_s=0)
    assert not result.get("error")


def test_budget_runs_out_between_attempts(tmp_path, csv, stub):
    def slow(_):
        time.sleep(0.6)
        return TimeoutError("timed out")

    fake = stub(slow)
    result = _clean(tmp_path, csv, planning_budget_s=0.5)
    assert (result["error_type"], result["reason"]) == ("planning_failed", "budget_exhausted")
    assert len(fake.requests) == 1
    assert result["llm_usage"]["attempts_failed"] == 1
    assert result["llm_usage"]["calls_without_usage"] == 1
    assert result["llm_usage"]["prompt_tokens"] is None


@pytest.mark.parametrize("reply,reason,usage_known", [
    ("not json", "invalid_json", True),
    ("", "invalid_json", True),
    ({"steps": [{"mcp_tool": "nope"}]}, "plan_validation", True),
    (ConnectionError("down"), "provider_error", False),
])
def test_planning_failure_without_rule_fallback(tmp_path, csv, stub, monkeypatch,
                                                reply, reason, usage_known):
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    fake = stub(reply)
    result = _clean(tmp_path, csv)
    assert (result["error_type"], result["reason"]) == ("planning_failed", reason)
    assert len(fake.requests) == 3
    usage = result["llm_usage"]
    assert usage["calls"] == 3 and usage["attempts_failed"] == 3
    assert usage["prompt_tokens"] == (300 if usage_known else None)
    assert "cleaned_path" not in result and result["request_sha256"]


def test_rule_fallback_is_still_the_default_and_reports_usage(tmp_path, csv, stub):
    stub("not json")
    result = _clean(tmp_path, csv)
    assert result["execution_plan"]["planner_mode_used"] == "rule"
    assert result["llm_usage"]["calls"] == 3


def _notes_plan():
    return {"intent": {"dataset_path": "v0.csv", "detected_issues": []},
            "steps": [_step(1, "clean_strings", {"columns": ["name", "note"]})]}


def test_constraints_end_to_end(tmp_path, csv, stub):
    fake = stub(GOOD)
    result = _clean(tmp_path, csv, intent=_constraints())
    assert "Enforced Permissions" in fake.requests[0]["messages"][1]["content"]
    after = read_raw(result["cleaned_path"])
    assert after["name"].tolist() == ["a", "b", "a"]        # writable: trimmed
    assert after["score"].tolist() == ["1", "", "1"]
    assert result["constraint_enforcement"]["enforced"] is True
    # the low-confidence exact dedup reaches the permissions (none here), not the gate
    assert result["llm_usage"] == USAGE_ONE and result["needs_review"] is False


def test_permission_violation_has_usage(tmp_path, csv, stub, monkeypatch):
    from mcp_server.tools import clean_strings
    real = clean_strings.run
    monkeypatch.setattr(clean_strings, "run",
                        lambda dataset_path, params, run_dir: real(dataset_path, {}, run_dir))
    stub(_notes_plan())
    result = _clean(tmp_path, csv, intent=_constraints(write=("note",)))
    assert result.get("error_type") == "permission_violation", result
    assert result["llm_usage"] == USAGE_ONE and result["request_sha256"]
    assert "cleaned_path" not in result


def test_strict_replay_is_verbatim_and_writes_nothing(tmp_path, csv, stub, monkeypatch):
    monkeypatch.setenv("CLEANER_STRICT_RUN_ID", "1")
    fake = stub(GOOD)
    first = _clean(tmp_path, csv)
    assert first["needs_review"] is True
    before = _tree(tmp_path)
    again = _clean(tmp_path, csv, planning_budget_s=30)
    assert again == {**json.loads(json.dumps(first)), "replayed": True}
    assert [(s["execution_status"], s["skip_reason"]) for s in again["execution_plan"]["steps"]] \
        == [("executed", None), ("skipped", "confidence_gate")]
    assert len(fake.requests) == 1 and _tree(tmp_path) == before

    assert _clean(tmp_path, csv, max_rounds=2)["error_type"] == "run_id_in_use"
    with open(first["cleaned_path"], "a") as handle:
        handle.write("z,9,z\n")
    assert _clean(tmp_path, csv)["error_type"] == "run_incomplete"


def test_strict_replays_errors_too(tmp_path, csv, stub, monkeypatch):
    monkeypatch.setenv("CLEANER_STRICT_RUN_ID", "1")
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    fake = stub("not json")
    first = _clean(tmp_path, csv)
    again = _clean(tmp_path, csv)
    assert again == {**first, "replayed": True} and len(fake.requests) == 3


@pytest.mark.parametrize("leftover", ["running", "residue", "garbled"])
def test_strict_does_not_continue_an_unfinished_run(tmp_path, csv, stub, monkeypatch, leftover):
    monkeypatch.setenv("CLEANER_STRICT_RUN_ID", "1")
    stub(GOOD)
    first = _clean(tmp_path, csv)
    status = tmp_path / "a/r_clean/clean_status.json"
    if leftover == "running":
        status.write_text(json.dumps({"state": "running",
                                      "request_sha256": first["request_sha256"]}))
    elif leftover == "residue":
        status.unlink()
    else:
        status.write_text("{")
    before = _tree(tmp_path)
    result = _clean(tmp_path, csv)
    assert result["error_type"] == "run_incomplete" and "llm_usage" not in result
    assert _tree(tmp_path) == before


def test_non_strict_runs_again(tmp_path, csv, stub):
    fake = stub(GOOD)
    _clean(tmp_path, csv)
    assert _clean(tmp_path, csv)["replayed"] is False and len(fake.requests) == 2


def test_refused_before_running_leaves_no_record(tmp_path, csv, stub, monkeypatch):
    monkeypatch.setenv("CLEANER_STRICT_RUN_ID", "1")
    stub(GOOD)
    bad = {**_constraints(), "constraints": {}}
    assert _clean(tmp_path, csv, intent=bad)["error_type"] == "invalid_constraints"
    assert not (tmp_path / "a/r_clean").exists()
    assert not _clean(tmp_path, csv).get("error")


def test_cancelled_request_keeps_the_gate_until_its_thread_ends(tmp_path, csv, stub,
                                                                monkeypatch):
    monkeypatch.setenv("CLEANER_STRICT_RUN_ID", "1")
    release, entered, order = threading.Event(), threading.Event(), []

    def blocked(_):
        entered.set()
        assert release.wait(20)
        order.append("first done")
        return GOOD

    fake = stub(blocked, GOOD)
    real = app._run_clean

    def traced(*args):
        order.append("start " + args[4].rsplit("/", 1)[-1])
        return real(*args)

    monkeypatch.setattr(app, "_run_clean", traced)

    def call(run_id, **kwargs):
        return asyncio.ensure_future(clean_dataset(
            csv, planner_mode="llm", run_id=run_id,
            artifact_root=str(tmp_path / "a"), **kwargs))

    async def scenario():
        first = call("one")
        for _ in range(1000):                           # never wait forever
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set(), first
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert (await call("one"))["error_type"] == "run_in_progress"
        assert (await call("one", max_rounds=2))["error_type"] == "run_id_in_use"

        queued = call("two")
        await asyncio.sleep(0.2)
        assert (await call("two"))["error_type"] == "run_in_progress"
        assert (await health())["status"] == "ok"      # health does not wait
        profile = asyncio.ensure_future(profile_dataset(
            csv, run_id="p", artifact_root=str(tmp_path / "a")))
        dropped = call("three")
        await asyncio.sleep(0.1)
        dropped.cancel()                                # still queued
        await asyncio.sleep(0.1)
        assert order == ["start one"] and not profile.done()

        release.set()
        assert not (await queued).get("error")
        assert not (await profile).get("error")
        assert (await call("one"))["replayed"] is True  # it finished and was stored
        assert not (await call("three")).get("error")   # never started, so fresh

    asyncio.run(scenario())
    assert order[:3] == ["start one", "first done", "start two"]


def test_health_and_identity(tmp_path, stub, monkeypatch):
    report = asyncio.run(health())
    assert report["call_protocol_version"] == "1" and report["strict_run_id"] is False
    assert report["cleaner_build"] == call_protocol.BUILD
    before = report["planner_config_fingerprint"]
    for name, value in (("LLM_MODEL", "openai/other"),
                        ("OPENAI_API_BASE", "http://example.invalid/v1"),
                        ("CLEANER_NO_RULE_FALLBACK", "1")):
        monkeypatch.setenv(name, value)
        after = asyncio.run(health())["planner_config_fingerprint"]
        assert after != before
        before = after


@pytest.mark.parametrize("value,allowed", [
    (None, True), ("", True), ("0", True), ("true", True), ("1", False),
])
def test_health_says_whether_rule_fallback_is_allowed(stub, monkeypatch, value, allowed):
    if value is not None:
        monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", value)
    report = asyncio.run(health())
    assert report["rule_fallback_allowed"] is allowed
    assert report["call_protocol_version"] == "1"


def test_build_identity_outside_a_repository(tmp_path):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent/a.py").write_text("x = 1\n")
    one = identity.cleaner_build(tmp_path)
    assert one["commit"] is None and one["dirty"] is None
    (tmp_path / "agent/a.py").write_text("x = 2\n")
    assert identity.cleaner_build(tmp_path)["code_sha256"] != one["code_sha256"]


def test_null_ratio_is_unrounded(tmp_path, csv):
    columns = asyncio.run(profile_dataset(csv, run_id="p", artifact_root=str(tmp_path)))["columns"]
    score = next(c for c in columns if c["name"] == "score")
    assert score["null_ratio"] == 1 / 3 and score["null_pct"] == 33.33


def test_plan_tool_reports_usage_on_planning_failure(tmp_path, csv, stub, monkeypatch):
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    stub("not json")
    result = asyncio.run(get_cleaning_plan(csv, planner_mode="llm", run_id="g",
                                           artifact_root=str(tmp_path)))
    assert (result["error_type"], result["reason"]) == ("planning_failed", "invalid_json")
    assert result["llm_usage"]["calls"] == 3 and result["cleaner_build"]


def test_over_mcp(tmp_path, csv, stub):
    from mcp.shared.memory import create_connected_server_and_client_session

    stub(GOOD)

    async def scenario():
        async with create_connected_server_and_client_session(app.mcp._mcp_server) as client:
            done = await client.call_tool("clean_dataset", {
                "dataset_path": csv, "planner_mode": "llm", "run_id": "m",
                "artifact_root": str(tmp_path), "planning_budget_s": 30})
            status = await client.call_tool("health", {})
            return json.loads(done.content[0].text), json.loads(status.content[0].text)

    done, status = asyncio.run(scenario())
    assert done["llm_usage"] == USAGE_ONE
    assert done["planner_config_fingerprint"] == status["planner_config_fingerprint"]


def test_an_llm_fuzzy_dedup_is_run_on_whole_rows(tmp_path, csv, stub):
    plan = {"intent": {"dataset_path": "v0.csv", "detected_issues": []},
            "steps": [_step(1, "deduplicate", {"method": "fuzzy", "subset": ["name"]},
                            confidence=0.1)]}
    stub(plan)
    intent = _constraints()
    intent["constraints"]["permissions"]["row_removal"] = ["exact_duplicate"]
    result = _clean(tmp_path, csv, intent=intent)
    assert result["execution_plan"]["steps"][0]["execution_status"] == "executed", result
    assert len(read_raw(result["cleaned_path"])) == 2
