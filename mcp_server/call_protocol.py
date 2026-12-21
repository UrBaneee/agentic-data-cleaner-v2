"""Call protocol "1" (appendix V.1): identity, serial gate, completion mark, replay.

One server process writes to an artifact_root. All pipeline work runs on a
single worker thread, so a cancelled request whose thread is still running
keeps later ones waiting.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from agent import identity

CALL_PROTOCOL_VERSION = "1"
STATUS_FILE = "clean_status.json"
RESULT_FILE = "clean_result.json"

BUILD = identity.cleaner_build()  # the code this process started with

_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cleaner")
_ACTIVE: Dict[str, str] = {}  # run_root -> request_sha256, queued or running
_LOCK = threading.Lock()


def strict_run_id() -> bool:
    return os.getenv("CLEANER_STRICT_RUN_ID", "") == "1"


async def submit(job: Callable[[], Any], on_done: Optional[Callable[[], None]] = None) -> Any:
    future = _WORKER.submit(job)
    if on_done:
        future.add_done_callback(lambda _: on_done())  # also runs if cancelled while queued
    return await asyncio.wrap_future(future)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def server_identity() -> Dict[str, Any]:
    return {"call_protocol_version": CALL_PROTOCOL_VERSION,
            "cleaner_build": dict(BUILD),
            "planner_config_fingerprint": identity.planner_config_fingerprint()}


def request_identity(*, tool: str, source_sha256: str, dataset_path: str, plan: str,
                     planner_mode: str, max_rounds: int, intent: Optional[dict],
                     execution_contract_version: str) -> Dict[str, Any]:
    """S6. run_id, artifact_root and planning_budget_s are not part of it."""
    server = server_identity()
    request = identity.canonical_sha256({
        "tool": tool, "source_sha256": source_sha256, "dataset_path": dataset_path,
        "plan": plan, "planner_mode": planner_mode, "max_rounds": max_rounds,
        "intent": intent, "cleaner_build": server["cleaner_build"],
        "planner_config_fingerprint": server["planner_config_fingerprint"],
        "execution_contract_version": execution_contract_version})
    return {**server, "request_sha256": request, "replayed": False}


def _refusal(error_type: str, message: str, ids: Dict[str, Any]) -> Dict[str, Any]:
    return {"error": True, "error_type": error_type, "message": message, **ids}


def lookup(run_root: Path, ids: Dict[str, Any], sha256_file) -> Optional[Dict[str, Any]]:
    """Strict mode (S3): the answer for a run_id already seen, else None."""
    digest = ids["request_sha256"]
    with _LOCK:
        active = _ACTIVE.get(str(run_root))
    if active is not None:
        if active == digest:
            return _refusal("run_in_progress", "this request is still running", ids)
        return _refusal("run_id_in_use", "run_id belongs to another request", ids)

    incomplete = _refusal("run_incomplete", "an earlier call under this run_id did not "
                          "finish or its files changed; nothing was written", ids)
    status_path = run_root / STATUS_FILE
    if not status_path.exists():
        used = run_root.exists() and (not run_root.is_dir() or any(run_root.iterdir()))
        return incomplete if used else None
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status["request_sha256"] != digest:
            return _refusal("run_id_in_use", "run_id belongs to another request", ids)
        if status["state"] != "completed":
            return incomplete
        data = (run_root / RESULT_FILE).read_bytes()
        if sha256_bytes(data) != status["result_sha256"]:
            return incomplete
        response = json.loads(data)
        cleaned = response.get("cleaned_path")
        if cleaned and sha256_file(cleaned) != status["output_sha256"]:
            return incomplete
    except (OSError, ValueError, KeyError, TypeError):
        return incomplete
    return {**response, "replayed": True}


def register(run_root: Path, request_sha256: str) -> Callable[[], None]:
    """Enter the in-process table before waiting for the gate (S4)."""
    key = str(run_root)
    with _LOCK:
        _ACTIVE[key] = request_sha256

    def release() -> None:
        with _LOCK:
            _ACTIVE.pop(key, None)

    return release


def _replace(path: Path, data: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def write_status(run_root: Path, state: str, run_id: str, request_sha256: str,
                 **hashes: Optional[str]) -> None:
    status = {"state": state, "run_id": run_id, "request_sha256": request_sha256,
              "result_sha256": None, "input_sha256": None, "output_sha256": None,
              "row_map_sha256": None, **hashes}
    _replace(run_root / STATUS_FILE, json.dumps(status).encode("utf-8"))


def commit(run_root: Path, run_id: str, response: Dict[str, Any]) -> None:
    """S7: the result first, the completion mark last."""
    data = json.dumps(response, ensure_ascii=False).encode("utf-8", "surrogatepass")
    _replace(run_root / RESULT_FILE, data)
    write_status(run_root, "completed", run_id, response["request_sha256"],
                 result_sha256=sha256_bytes(data),
                 input_sha256=response.get("input_sha256"),
                 output_sha256=response.get("output_sha256"),
                 row_map_sha256=(response.get("row_map") or {}).get("sha256"))
