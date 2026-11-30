"""Backend interface: anything that can complete a chat conversation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

Message = dict  # {"role": "system" | "user" | "assistant", "content": str}


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def tokens_per_second(self) -> float:
        return self.completion_tokens / self.seconds if self.seconds > 0 else 0.0


class ChatBackend(Protocol):
    name: str

    def chat(self, messages: list[Message], max_tokens: int = 128) -> Completion:
        """Return the assistant reply for the full message history (deterministic: temperature 0)."""
        ...

    def reset(self) -> None:
        """Drop any cached state between independent sessions (e.g. KV cache)."""
        ...
