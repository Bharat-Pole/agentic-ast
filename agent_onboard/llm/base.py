"""LLM interface. The agent talks to this, not to any specific provider."""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class LLMResult:
    tool_calls: list = field(default_factory=list)   # [{"name": str, "args": dict}]
    text: str | None = None                          # free-text turn (rare)


class BaseLLM:
    """One turn of conversation. Given the system prompt, message history, and the
    available tool declarations, return either tool calls to execute or a final text."""
    def converse(self, system: str, messages: list, tools: list) -> LLMResult:
        raise NotImplementedError
