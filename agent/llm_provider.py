# agent/llm_provider.py

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional

from agent.call_context import CURRENT, BudgetExhausted, ReplyTruncated


MAX_TOKENS_ENV = "CLEANER_LLM_MAX_TOKENS"
DEFAULT_MAX_TOKENS = 4096


def configured_max_tokens() -> int:
    """The reply limit; a value that is not a positive integer is an error."""
    text = os.getenv(MAX_TOKENS_ENV, "").strip()
    if not text:
        return DEFAULT_MAX_TOKENS
    if not (text.isascii() and text.isdigit() and int(text) > 0):
        raise ValueError(f"{MAX_TOKENS_ENV} must be a positive integer, got {text!r}")
    return int(text)


class LLMProvider:
    """
    Thin wrapper around litellm.completion() for multi-provider LLM support.
    Supports Anthropic Claude, OpenAI GPT, Ollama, and 100+ providers via litellm.

    Config via constructor args or environment variables:
        LLM_MODEL           - model identifier (default: claude-sonnet-4-20250514)
        ANTHROPIC_API_KEY   - for Claude models
        OPENAI_API_KEY      - for GPT models
        CLEANER_LLM_MAX_TOKENS - reply limit (default: 4096); reasoning
                              tokens count toward it with some models
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
    ):
        self.model = model or os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")
        self.temperature = temperature
        self.max_tokens = configured_max_tokens() if max_tokens is None else max_tokens

        # Set API key in environment if provided explicitly
        if api_key:
            if "claude" in self.model or "anthropic" in self.model:
                os.environ.setdefault("ANTHROPIC_API_KEY", api_key)
            elif "gpt" in self.model or "openai" in self.model:
                os.environ.setdefault("OPENAI_API_KEY", api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Single-turn completion. Returns the raw text response.
        Raises on API failure.
        """
        import litellm

        context = CURRENT.get()
        limits: Dict[str, Any] = {"max_retries": 0}  # every request is counted (S9)
        if context is not None:
            remaining = context.remaining()
            if remaining is not None:
                if remaining <= 0:
                    raise BudgetExhausted()
                limits["timeout"] = remaining
            context.usage.calls += 1

        response = litellm.completion(
            **limits,
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        if context is not None:
            context.usage.record(response)
        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            raise ReplyTruncated(self.max_tokens)  # before anything parses it
        return choice.message.content

    def generate_json(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """
        Generate and parse JSON from LLM response.
        Extracts JSON from markdown code fences if present.
        Raises ValueError if JSON parsing fails.
        """
        raw = self.generate(system_prompt, user_prompt)
        if not raw:
            raise ValueError("LLM response has no text")
        return self._extract_json(raw)

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """Extract JSON from text, handling ```json fences."""
        text = text.strip()

        # Try direct parse first
        if text.startswith("{"):
            return json.loads(text)

        # Extract from code fence
        match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
        if match:
            return json.loads(match.group(1))

        # Last resort: find first { to last }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(text[start : end + 1])

        raise ValueError(f"Could not extract JSON from LLM response: {text[:200]}...")
