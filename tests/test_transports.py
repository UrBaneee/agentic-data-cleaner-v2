"""The server over its two real transports, in a subprocess (no model, no .env)."""
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
# main() reads .env and so does litellm on import; neither may happen here.
BOOT = ("import dotenv, runpy; dotenv.load_dotenv = lambda *a, **k: False; "
        "runpy.run_module('mcp_server.mcp_app', run_name='__main__')")
WAIT = timedelta(seconds=60)


def _env(**extra):
    return {"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", ""),
            "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1",
            "LITELLM_MODE": "PRODUCTION", "LITELLM_LOCAL_MODEL_COST_MAP": "True", **extra}


async def _exercise(session, tmp_path):
    async def call(name, arguments):
        result = await session.call_tool(name, arguments, read_timeout_seconds=WAIT)
        return json.loads(result.content[0].text)

    await session.initialize()
    status = await call("health", {})
    source = tmp_path / "t.jsonl"   # converted on the way in, which prints a notice
    source.write_text('{"a":"x ","b":1}\n{"a":"y","b":2}\n')
    done = await call("clean_dataset", {"dataset_path": str(source), "run_id": "t",
                                        "artifact_root": str(tmp_path / "a")})
    assert not done.get("error"), done
    assert done["call_protocol_version"] == "1" and done["row_map"]["kind"] == "identity"
    return status


@pytest.mark.parametrize("switch,allowed", [("1", False), ("", True)])
def test_stdio(tmp_path, switch, allowed):
    async def scenario():
        server = StdioServerParameters(command=sys.executable, args=["-c", BOOT],
                                       env=_env(CLEANER_NO_RULE_FALLBACK=switch),
                                       cwd=str(tmp_path))
        with open(tmp_path / "server.log", "w") as log:
            async with stdio_client(server, errlog=log) as (read, write):
                async with ClientSession(read, write) as session:
                    return await _exercise(session, tmp_path)

    status = asyncio.run(scenario())
    assert status["rule_fallback_allowed"] is allowed


def test_http(tmp_path):
    from mcp.client.streamable_http import streamablehttp_client

    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with socket.socket() as probe:
            probe.connect_ex(("127.0.0.1", port))
    except PermissionError:
        pytest.skip("this environment blocks loopback sockets")

    with open(tmp_path / "server.log", "w") as log:
        server = subprocess.Popen(
            [sys.executable, "-c", BOOT, "--transport", "http", "--port", str(port)],
            env=_env(CLEANER_NO_RULE_FALLBACK="1", NO_PROXY="127.0.0.1"),
            cwd=str(tmp_path), stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    try:
        for _ in range(600):
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            assert server.poll() is None, (tmp_path / "server.log").read_text()[-2000:]
            time.sleep(0.1)

        async def scenario():
            import httpx

            def client(headers=None, timeout=None, auth=None):   # ignore proxy settings
                return httpx.AsyncClient(headers=headers, timeout=timeout or 60, auth=auth,
                                         trust_env=False, follow_redirects=True)

            async with streamablehttp_client(f"http://127.0.0.1:{port}/mcp",
                                             httpx_client_factory=client) as (read, write, _):
                async with ClientSession(read, write) as session:
                    return await _exercise(session, tmp_path)

        assert asyncio.run(scenario())["rule_fallback_allowed"] is False
    finally:
        server.terminate()
        server.wait(timeout=20)
