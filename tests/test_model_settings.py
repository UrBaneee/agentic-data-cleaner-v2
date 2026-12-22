"""What a planner request carries on the wire, per setting. No real service."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent.call_context import CURRENT, CallContext, ReplyTruncated
from agent.llm_provider import LLMProvider

SEEN = []
REPLY = {"status": 200, "stop": "end_turn", "text": '{"steps": []}'}


class Service(BaseHTTPRequestHandler):
    """Enough of the Anthropic and the OpenAI-compatible routes."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        SEEN.append((self.path, body))
        if REPLY["status"] != 200:
            out = {"type": "error", "error": {"type": "invalid_request_error", "message": "refused"}}
        elif self.path == "/v1/messages":
            out = {"id": "m", "type": "message", "role": "assistant", "model": body["model"],
                   "content": [{"type": "thinking", "thinking": "hm", "signature": "s"},
                               {"type": "text", "text": REPLY["text"]}][: 2 if REPLY["text"] else 1],
                   "stop_reason": REPLY["stop"],
                   "usage": {"input_tokens": 10, "output_tokens": 5}}
        else:
            out = {"id": "c", "object": "chat.completion", "created": 1, "model": body["model"],
                   "choices": [{"index": 0, "finish_reason": "stop",
                                "message": {"role": "assistant", "content": REPLY["text"]}}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        data = json.dumps(out).encode()
        self.send_response(REPLY["status"])
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def service(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "OPENAI_", "CLEANER_LLM_")):
            monkeypatch.delenv(name)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    for name, value in (("ANTHROPIC_API_BASE", url), ("OPENAI_API_BASE", url + "/v1"),
                        ("ANTHROPIC_API_KEY", "stub"), ("OPENAI_API_KEY", "stub"),
                        ("NO_PROXY", "127.0.0.1")):
        monkeypatch.setenv(name, value)
    SEEN.clear()
    REPLY.update(status=200, stop="end_turn", text='{"steps": []}')
    yield monkeypatch
    server.shutdown()
    server.server_close()


def _ask(model):
    return LLMProvider(model=model).generate("sys", "user")


def test_haiku_is_sent_no_sampling_parameter(service):
    service.setenv("CLEANER_LLM_TEMPERATURE", "none")
    service.setenv("CLEANER_LLM_MAX_TOKENS", "16384")
    context = CallContext()
    token = CURRENT.set(context)
    try:
        assert _ask("anthropic/claude-haiku-5-5") == '{"steps": []}'  # not the thinking
    finally:
        CURRENT.reset(token)
    path, body = SEEN[0]
    assert path == "/v1/messages"
    assert set(body) == {"model", "max_tokens", "system", "messages"}
    assert (body["model"], body["max_tokens"]) == ("claude-haiku-5-5", 16384)
    assert context.usage.as_dict()["completion_tokens"] == 5


@pytest.mark.parametrize("effort", [None, "low"])
def test_glm_is_sent_what_it_was_sent_before(service, effort):
    if effort:
        service.setenv("CLEANER_LLM_REASONING_EFFORT", effort)
    _ask("openai/glm-5.3-flash")
    path, body = SEEN[0]
    assert path == "/v1/chat/completions"
    assert body.pop("reasoning_effort", None) == effort
    assert set(body) == {"model", "max_tokens", "temperature", "messages"}
    assert (body["temperature"], body["max_tokens"]) == (0.0, 4096)


def test_a_reply_cut_off_or_refused_is_not_parsed(service):
    service.setenv("CLEANER_LLM_TEMPERATURE", "none")
    REPLY["stop"] = "max_tokens"
    with pytest.raises(ReplyTruncated):
        _ask("anthropic/claude-haiku-5-5")
    REPLY.update(stop="refusal", text="")
    with pytest.raises(ValueError, match="no text"):
        LLMProvider(model="anthropic/claude-haiku-5-5").generate_json("sys", "user")
    REPLY["status"] = 400
    with pytest.raises(Exception, match="refused"):
        _ask("anthropic/claude-haiku-5-5")


def test_an_unknown_temperature_setting_is_an_error(monkeypatch):
    monkeypatch.setenv("CLEANER_LLM_TEMPERATURE", "off")
    with pytest.raises(ValueError):
        LLMProvider(model="openai/glm-5.3-flash")
