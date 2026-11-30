"""Any OpenAI-compatible chat server, e.g. `llama-server -m model.gguf --port 8080`."""

from __future__ import annotations

import json
import time
import urllib.request

from .base import Completion, Message


class ServerBackend:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "local", timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"server:{model}"

    def chat(self, messages: list[Message], max_tokens: int = 128) -> Completion:
        payload = json.dumps(
            {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "seed": 0}
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.load(response)
        seconds = time.perf_counter() - started
        usage = body.get("usage", {})
        return Completion(
            text=body["choices"][0]["message"].get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=seconds,
        )

    def reset(self) -> None:
        # Stateless HTTP: each request carries the full history.
        pass
