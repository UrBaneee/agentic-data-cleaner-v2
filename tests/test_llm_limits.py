import asyncio
import json
import sys
import types

import pytest

from agent import identity
from agent.llm_provider import LLMProvider
from mcp_server.mcp_app import clean_dataset
from test_call_protocol import GOOD, Stub

CSV = "name,note\n a ,x\nb,y\n"


@pytest.fixture
def stub(monkeypatch):
    def install(reply, finish_reason=None):
        fake = Stub(reply)
        plain = fake.completion

        def completion(**kwargs):
            response = plain(**kwargs)
            if finish_reason:
                response.choices[0].finish_reason = finish_reason
            return response

        fake.completion = completion
        monkeypatch.setitem(sys.modules, "litellm", fake)
        return fake

    for name in ("CLEANER_STRICT_RUN_ID", "CLEANER_NO_RULE_FALLBACK", "CLEANER_LLM_MAX_TOKENS"):
        monkeypatch.delenv(name, raising=False)
    return install


def _clean(tmp_path):
    path = tmp_path / "v0.csv"
    path.write_text(CSV)
    return asyncio.run(clean_dataset(str(path), run_id="r", artifact_root=str(tmp_path),
                                     planner_mode="llm"))


@pytest.mark.parametrize("value,limit", [(None, 4096), ("", 4096), ("16384", 16384)])
def test_the_reply_limit_is_configurable(tmp_path, stub, monkeypatch, value, limit):
    if value is not None:
        monkeypatch.setenv("CLEANER_LLM_MAX_TOKENS", value)
    fake = stub(GOOD, finish_reason="stop")
    result = _clean(tmp_path)
    assert result["execution_plan"]["planner_mode_used"] == "llm", result
    assert [r["max_tokens"] for r in fake.requests] == [limit]


@pytest.mark.parametrize("value", ["0", "-1", "16k", "1.5"])
def test_a_bad_limit_is_an_error(monkeypatch, value):
    monkeypatch.setenv("CLEANER_LLM_MAX_TOKENS", value)
    with pytest.raises(ValueError, match="CLEANER_LLM_MAX_TOKENS"):
        LLMProvider()


def test_the_limit_is_part_of_the_planner_identity(monkeypatch):
    monkeypatch.delenv("CLEANER_LLM_MAX_TOKENS", raising=False)
    default = identity.planner_config_fingerprint()
    monkeypatch.setenv("CLEANER_LLM_MAX_TOKENS", "16384")
    assert identity.planner_config_fingerprint() != default


# a plan cut short, as it might arrive: bare, in a code fence, and after prose
# that already holds a complete small object
CUT = json.dumps(GOOD)[:-40]
TRUNCATED = {
    "bare": CUT,
    "fenced": "```json\n" + CUT,
    "small object first": 'I will use {"method": "exact"} here.\n```json\n{"intent": {"data',
    "nothing at all": "",
    "a whole plan": json.dumps(GOOD),
}


@pytest.mark.parametrize("reply", TRUNCATED.values(), ids=TRUNCATED)
def test_a_cut_off_reply_fails_planning_once_and_is_not_parsed(
        tmp_path, stub, monkeypatch, reply):
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    monkeypatch.setattr(LLMProvider, "_extract_json",
                        staticmethod(lambda text: pytest.fail("parsed a cut off reply")))
    fake = stub(reply, finish_reason="length")
    result = _clean(tmp_path)
    assert (result["error_type"], result["reason"]) == ("planning_failed", "invalid_json")
    assert "cut off at max_tokens=4096" in result["message"]
    assert len(fake.requests) == 1
    assert (result["llm_usage"]["calls"], result["llm_usage"]["attempts_failed"]) == (1, 1)
    assert "cleaned_path" not in result


def test_with_rule_fallback_the_reason_is_recorded(tmp_path, stub):
    fake = stub(TRUNCATED["bare"], finish_reason="length")
    plan = _clean(tmp_path)["execution_plan"]
    assert plan["planner_mode_used"] == "rule"
    assert "finish_reason=length" in plan["planner_fallback_reason"]
    assert len(fake.requests) == 1


@pytest.mark.parametrize("reply", [
    'I will use {"method": "exact"} here.',
    {"intent": {"dataset_path": "v0.csv", "detected_issues": []}},
    {"steps": "none"},
    {"steps": None},
], ids=["small object", "no steps", "not a list", "null"])
def test_a_reply_without_steps_fails_validation(tmp_path, stub, monkeypatch, reply):
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    fake = stub(reply, finish_reason="stop")
    result = _clean(tmp_path)
    assert (result["error_type"], result["reason"]) == ("planning_failed", "plan_validation")
    assert "no steps" in result["message"]
    assert len(fake.requests) == 3  # retried, as any invalid plan is
    assert "cleaned_path" not in result


def test_an_empty_list_of_steps_is_a_plan(tmp_path, stub, monkeypatch):
    monkeypatch.setenv("CLEANER_NO_RULE_FALLBACK", "1")
    fake = stub({"intent": {"dataset_path": "v0.csv", "detected_issues": []}, "steps": []},
                finish_reason="stop")
    result = _clean(tmp_path)
    assert result["execution_plan"]["planner_mode_used"] == "llm", result
    assert result["execution_plan"]["steps"] == [] and result["semantic_no_change"] is True
    assert len(fake.requests) == 1
