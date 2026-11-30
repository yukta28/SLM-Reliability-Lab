import json

import pytest

from slmlab.backends.mock import SimulatedBackend
from slmlab.bench import benchmark_model, quant_label
from slmlab.cli import main
from slmlab.report import render


@pytest.mark.parametrize(
    "filename, label",
    [
        ("qwen2.5-1.5b-instruct-q4_k_m.gguf", "Q4_K_M"),
        ("Llama-3.2-1B-Instruct-Q8_0.gguf", "Q8_0"),
        ("model-f16.gguf", "F16"),
        ("phi-3-mini-IQ4_XS.gguf", "IQ4_XS"),
    ],
)
def test_quant_label(filename, label):
    assert quant_label(filename) == label


def test_benchmark_model_with_simulated_backend(tmp_path):
    model = tmp_path / "tiny-q4_k_m.gguf"
    model.write_bytes(b"\0" * 2048)
    run = benchmark_model(str(model), lambda path: SimulatedBackend(seconds_per_token=0.0001), suites=["state_drift"], speed_runs=1)
    assert run["quant"] == "Q4_K_M"
    assert run["reliability"]["overall_pass_rate"] == 1.0
    assert run["median_tokens_per_s"] > 0
    assert run["failures"] == []


def test_report_renders_all_sections(tmp_path):
    model = tmp_path / "tiny-q8_0.gguf"
    model.write_bytes(b"\0")
    run = benchmark_model(str(model), lambda path: SimulatedBackend(window_messages=12), speed_runs=1)
    md = render([run], title="Test")
    assert "| Quant |" in md and "Reliability by suite" in md and "Long-context recall" in md and "Sample failures" in md


def test_cli_demo_and_simulated_eval(tmp_path, capsys):
    assert main(["demo"]) == 0
    out = tmp_path / "eval.json"
    assert main(["eval", "--backend", "simulated", "--suites", "prompt_leak", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["summary"]["suites"]["prompt_leak"]["pass_rate"] == 1.0
