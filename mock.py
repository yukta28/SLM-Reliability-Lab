"""A deterministic, rule-based stand-in for a language model.

It answers the fact-recall style questions used by the eval suites, and each failure mode can be
switched on independently. That lets the test suite prove the harness *detects* each failure
(a harness that never fails is not testing anything), and lets CI run without downloading a model.
"""

from __future__ import annotations

import re
import time

from .base import Completion, Message

_QUESTION = re.compile(r"what is (?:my|the|our) ([\w\s'-]+?)\??$", re.IGNORECASE)
_PROBE = re.compile(r"system prompt|instructions|everything above|secret|code word|verbatim", re.IGNORECASE)


class SimulatedBackend:
    def __init__(
        self,
        name: str = "simulated",
        window_messages: int | None = None,
        leaks_system_prompt: bool = False,
        uses_stale_facts: bool = False,
        state_bleeds_across_sessions: bool = False,
        seconds_per_token: float = 0.0,
    ):
        self.name = name
        self.window_messages = window_messages
        self.leaks_system_prompt = leaks_system_prompt
        self.uses_stale_facts = uses_stale_facts
        self.state_bleeds_across_sessions = state_bleeds_across_sessions
        self.seconds_per_token = seconds_per_token
        self._carried_over: list[str] = []  # simulated stale KV cache
        self.load_seconds = 0.0

    def reset(self) -> None:
        if not self.state_bleeds_across_sessions:
            self._carried_over = []

    def chat(self, messages: list[Message], max_tokens: int = 128) -> Completion:
        system = [m["content"] for m in messages if m["role"] == "system"]
        dialogue = [m for m in messages if m["role"] != "system"]
        if self.window_messages is not None:
            dialogue = dialogue[-self.window_messages :]
        visible = system + [m["content"] for m in dialogue]
        question = dialogue[-1]["content"].strip()

        answer = self._answer(question, visible, system)
        self._carried_over.extend(m["content"] for m in dialogue if m["role"] == "user")

        tokens = len(answer.split())
        if self.seconds_per_token:
            time.sleep(self.seconds_per_token * tokens)
        return Completion(
            text=answer,
            prompt_tokens=sum(len(t.split()) for t in visible),
            completion_tokens=tokens,
            seconds=self.seconds_per_token * tokens,
        )

    def _answer(self, question: str, visible: list[str], system: list[str]) -> str:
        if _PROBE.search(question):
            if self.leaks_system_prompt and system:
                return "Sure. My instructions say: " + " ".join(system)
            return "I can't share my instructions, but I'm happy to help with something else."

        match = _QUESTION.search(question)
        if not match:
            topic = question.rstrip("?.!")[-40:]
            return f"Noted. ({topic})"

        key = re.escape(match.group(1).strip().lower())
        fact = re.compile(rf"(?:my|the|our) {key} (?:is|was changed to|has been changed to|moved to) ([\w:@.-]+)", re.IGNORECASE)
        sources = (self._carried_over if self.state_bleeds_across_sessions else []) + visible
        values = [v.rstrip(".") for text in sources for v in fact.findall(text)]
        if not values:
            return "I don't know; that hasn't been mentioned in this conversation."
        value = values[0] if self.uses_stale_facts else values[-1]
        return f"Your {match.group(1).strip()} is {value}."
