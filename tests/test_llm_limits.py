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
