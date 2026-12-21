"""Per-request state the model calls need (call protocol "1": S8-S10).

Held in a ContextVar so it reaches agent/llm_provider.py without changing the
signatures in between.
"""
from __future__ import annotations

import contextvars
import time
from typing import Any, Dict, Optional

PLANNING_FAILURE_REASONS = ("budget_exhausted", "invalid_json", "plan_validation",
                            "provider_error")


class PlanningFailed(RuntimeError):
    error_type = "planning_failed"

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


class BudgetExhausted(PlanningFailed):
    def __init__(self, message: str = "planning budget exhausted"):
        super().__init__("budget_exhausted", message)


def _get(obj: Any, key: str) -> Any:
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


class LLMUsage:
    def __init__(self):
        self.calls = 0
        self.attempts_failed = 0
        self.calls_with_usage = 0
        self.tokens: Dict[str, Optional[int]] = {
            "prompt_tokens": None, "cached_prompt_tokens": None, "completion_tokens": None}
        self.models: set = set()

    def record(self, response: Any) -> None:
        model = _get(response, "model")
        if isinstance(model, str) and model:
            self.models.add(model)
        usage = _get(response, "usage")
        prompt, completion = _get(usage, "prompt_tokens"), _get(usage, "completion_tokens")
        if not isinstance(prompt, int) or not isinstance(completion, int):
            return
        self.calls_with_usage += 1
        cached = _get(_get(usage, "prompt_tokens_details"), "cached_tokens")
        for key, value in (("prompt_tokens", prompt), ("completion_tokens", completion),
                           ("cached_prompt_tokens", cached)):
            if isinstance(value, int):
                self.tokens[key] = (self.tokens[key] or 0) + value

    def as_dict(self) -> Dict[str, Any]:
        tokens = self.tokens if self.calls else {k: 0 for k in self.tokens}
        return {"calls": self.calls, **tokens,
                "calls_without_usage": self.calls - self.calls_with_usage,
                "attempts_failed": self.attempts_failed,
                "models": sorted(self.models)}


class CallContext:
    def __init__(self, deadline: Optional[float] = None):
        self.deadline = deadline  # time.monotonic() value, or None for no budget
        self.usage = LLMUsage()

    def remaining(self) -> Optional[float]:
        return None if self.deadline is None else self.deadline - time.monotonic()


CURRENT: contextvars.ContextVar[Optional[CallContext]] = contextvars.ContextVar(
    "cleaner_call_context", default=None)
