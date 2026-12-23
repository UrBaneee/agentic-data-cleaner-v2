"""Which code and which planner configuration answered (S11, S12)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
CODE_DIRS = ("agent", "mcp_server", "skills")
PACKAGES = ("litellm", "pandas", "numpy", "scikit-learn", "rapidfuzz",
            "python-dateutil", "openpyxl")


def canonical_sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _git(root: Path, *args: str) -> Optional[str]:
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                              text=True, timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def cleaner_build(root: Path = ROOT) -> Dict[str, Any]:
    digest = hashlib.sha256()
    files = sorted(
        (p for d in CODE_DIRS for p in (root / d).rglob("*")
         if p.suffix in (".py", ".yaml", ".yml") and p.is_file()),
        key=lambda p: p.relative_to(root).as_posix())
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())

    commit = dirty = None
    top = _git(root, "rev-parse", "--show-toplevel")
    if top and Path(top).resolve() == root.resolve():
        commit = _git(root, "rev-parse", "HEAD")
        status = _git(root, "status", "--porcelain", "--untracked-files=all", "--", *CODE_DIRS)
        dirty = None if status is None else bool(status)
    return {"commit": commit, "dirty": dirty, "code_sha256": digest.hexdigest()}


def _endpoint_sha256(model: str) -> Optional[str]:
    if "claude" in model or "anthropic" in model:
        prefix = "ANTHROPIC"
    elif "/" in model:
        prefix = model.split("/", 1)[0].upper()
    else:
        prefix = "OPENAI"
    urls = [os.getenv(f"{prefix}_{s}") for s in ("API_BASE", "BASE_URL")]
    return canonical_sha256(urls) if any(urls) else None


def _version(package: str) -> Optional[str]:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def planner_config_fingerprint() -> str:
    from agent.contracts.plan import DEFAULT_GLOBAL_CONSTRAINTS
    from agent.llm_planner import LLMPlanner, rule_fallback_allowed
    from agent.skill_registry import SkillRegistry

    planner = LLMPlanner(SkillRegistry.load_default())
    effort = planner.llm.reasoning_effort
    return canonical_sha256({
        **({"reasoning_effort": effort} if effort else {}),
        "system_prompt": planner._build_system_prompt(),
        "user_prompt_template": planner.user_prompt_template(),
        "short_prompt": planner.short_prompt_texts(),
        "model": planner.llm.model,
        "endpoint_sha256": _endpoint_sha256(planner.llm.model),
        "temperature": planner.llm.temperature,
        "max_tokens": planner.llm.max_tokens,
        "max_attempts": planner.max_retries + 1,
        "steps_code_adds": ["repair_magnitude"],
        "skip_columns_code_ignores": ["repair_magnitude"],
        "rule_fallback_allowed": rule_fallback_allowed(),
        "confidence_gates": DEFAULT_GLOBAL_CONSTRAINTS,
        "python": platform.python_version(),
        **{package: _version(package) for package in PACKAGES},
    })
