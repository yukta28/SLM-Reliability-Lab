"""Quantization benchmark: speed, memory, and reliability for each GGUF variant of a model."""

from __future__ import annotations

import os
import re
import statistics
import threading
import time
from typing import Callable

import psutil

from .backends.base import ChatBackend
from .evals import load_suites, run_suites, summarize

SPEED_PROMPTS = [
    "Explain what GPU VRAM is in three sentences.",
    "Give three tips to reduce stutter in PC games.",
    "Summarize the difference between DLSS and native rendering.",
    "Write a short checklist for updating graphics drivers safely.",
]

_QUANT = re.compile(r"(iq\d_\w+|q\d(?:_k)?(?:_[a-z0-9]+)?|bf16|f16|f32)", re.IGNORECASE)


def quant_label(path: str) -> str:
    match = _QUANT.search(os.path.basename(path))
    return match.group(1).upper() if match else os.path.basename(path)


class PeakMemory:
    """Samples this process's resident memory in the background and records the peak."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.process = psutil.Process()
        self.baseline = self.process.memory_info().rss
        self.peak = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self.process.memory_info().rss)
            time.sleep(self.interval)

    def __enter__(self) -> "PeakMemory":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    @property
    def delta_mb(self) -> float:
        return (self.peak - self.baseline) / 2**20


def benchmark_model(
    model_path: str,
    make_backend: Callable[[str], ChatBackend],
    suites: list[str] | None = None,
    speed_runs: int = 2,
    max_tokens: int = 128,
) -> dict:
    """Load one model, measure speed and memory, then run the reliability suites on it."""
    size_mb = os.path.getsize(model_path) / 2**20 if os.path.exists(model_path) else 0.0
    with PeakMemory() as memory:
        backend = make_backend(model_path)
        speeds, latencies = [], []
        for _ in range(speed_runs):
            for prompt in SPEED_PROMPTS:
                backend.reset()
                c = backend.chat([{"role": "user", "content": prompt}], max_tokens=max_tokens)
                latencies.append(c.seconds)
                if c.completion_tokens and c.seconds > 0:
                    speeds.append(c.tokens_per_second)
        results = run_suites(backend, load_suites(suites))
    summary = summarize(results)
    return {
        "model": os.path.basename(model_path),
        "quant": quant_label(model_path),
        "file_size_mb": round(size_mb, 1),
        "load_seconds": round(getattr(backend, "load_seconds", 0.0), 2),
        "peak_memory_delta_mb": round(memory.delta_mb, 1),
        "median_tokens_per_s": round(statistics.median(speeds), 2) if speeds else 0.0,
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else 0.0,
        "reliability": summary,
        "failures": [
            {"scenario": r.scenario_id, "turn": f.turn, "user": f.user, "reply": f.reply, "reasons": f.reasons}
            for r in results for f in r.failures
        ],
    }
