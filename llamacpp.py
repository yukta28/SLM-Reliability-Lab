"""Local inference through llama.cpp, via the llama-cpp-python bindings."""

from __future__ import annotations

import os
import time

from .base import Completion, Message


class LlamaCppBackend:
    """Runs a GGUF model in-process. Requires `pip install llama-cpp-python`."""

    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_gpu_layers: int = 0,
        n_threads: int | None = None,
        seed: int = 0,
    ):
        try:
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover - depends on local install
            raise RuntimeError(
                "llama-cpp-python is not installed. Run: pip install 'slm-reliability-lab[llamacpp]'"
            ) from exc

        self.model_path = model_path
        self.name = os.path.basename(model_path)
        started = time.perf_counter()
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            seed=seed,
            verbose=False,
        )
        self.load_seconds = time.perf_counter() - started
        self.n_ctx = n_ctx

    def chat(self, messages: list[Message], max_tokens: int = 128) -> Completion:
        started = time.perf_counter()
        out = self._llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=0.0, top_p=1.0
        )
        seconds = time.perf_counter() - started
        usage = out.get("usage", {})
        return Completion(
            text=out["choices"][0]["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            seconds=seconds,
        )

    def reset(self) -> None:
        # Clears the KV cache so one session's tokens can't influence the next.
        self._llm.reset()
