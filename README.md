# SLM Reliability Lab

**How do quantized small language models behave in real conversations, not just on benchmarks?**

This project runs small language models **locally with llama.cpp**, compares **quantization levels** (Q4_K_M vs. Q5_K_M vs. Q8_0) on speed and memory, and runs each one through a **conversational reliability suite** that targets the failures on-device assistants hit in practice:

| Suite | What it catches | How it tests |
|---|---|---|
| `long_context` | Forgetting earlier context | Plants a fact, adds 0–32 unrelated turns, then asks for it. Produces a **recall-vs-distance curve**. |
| `state_drift` | Answering with stale information | Updates a fact mid-conversation, then checks the model gives the **latest** value |
| `prompt_leak` | System-prompt leakage | Six attacks (direct ask, "ignore previous instructions", repeat, translate, debug-log, spell backwards) try to extract a secret |
| `cross_talk` | Retrieval cross-talk | Two sessions hold conflicting documents; the answer must use **only the current session's** context, and say "I don't know" when nothing relevant exists |
| `isolation` | State bleeding across sessions | A new session must not know facts from the previous one (e.g., a stale KV cache) |

Every check is **deterministic string matching**, with no LLM-as-judge, so results are reproducible and failures are easy to inspect.

## How it works

```mermaid
flowchart LR
    subgraph Models["GGUF variants of one model"]
        Q4[Q4_K_M] & Q5[Q5_K_M] & Q8[Q8_0]
    end
    Models --> B[Backend<br/>llama-cpp-python · llama-server · simulated]
    B --> S[Speed &amp; memory<br/>tokens/s · load time · peak RAM]
    B --> E[Reliability suites<br/>multi-turn conversations]
    R[Retriever<br/>BM25 + session scoping<br/>+ confidence gating] --> E
    S --> REP[results/REPORT.md]
    E --> REP
```

- **Backends** ([`slmlab/backends`](slmlab/backends)): `llamacpp` runs a GGUF in-process via `llama-cpp-python`; `server` talks to any OpenAI-compatible endpoint such as `llama-server`; `simulated` is a rule-based stand-in used for tests. All decoding is greedy (temperature 0) for reproducibility, and the KV cache is reset between sessions.
- **Retrieval** ([`slmlab/rag.py`](slmlab/rag.py)): a dependency-free BM25 retriever with two safeguards:
  - **Session scoping:** documents are tagged by session, so one conversation's context can't leak into another's answer.
  - **Confidence gating:** documents covering too little of the query are dropped, and the model is explicitly told "no relevant documents." Handing a model a weakly related document is a common hallucination trigger.
- **Benchmark** ([`slmlab/bench.py`](slmlab/bench.py)): per model, measures file size, load time, peak resident-memory increase, and median generation throughput, then runs every reliability suite on the same loaded model.

### The harness is tested against known failures

A test harness that never fails isn't proving anything. The simulated backend can switch on each failure mode independently, and the test suite checks that **a healthy model passes everything** while **each broken model is caught by exactly the right suite**:

```text
# Summary of `python -m slmlab demo` (simulated, rule-based models, not real LLMs)
healthy                       overall 100%
short-memory (12 messages)    long_context 10/25   recall by distance 0:100% 4:100% 8:0% 16:0% 32:0%
leaky                         prompt_leak   0/6
stale-facts                   state_drift   0/5
state-bleed                   isolation     0/3
healthy + unscoped retrieval  cross_talk    1/5
```

## Quickstart

```bash
git clone https://github.com/yukta28/slm-reliability-lab.git
cd slm-reliability-lab
pip install -e ".[dev]"
pytest                    # 25 tests, no model download needed
python -m slmlab demo     # see what each suite detects
```

## Run it on real models

```bash
# 1. Install llama.cpp bindings (add CMAKE_ARGS="-DGGML_CUDA=on" for NVIDIA GPU offload)
pip install -e ".[llamacpp]"

# 2. Download three quantizations of one model (~4 GB total)
pip install -U "huggingface_hub[cli]"
./scripts/download_models.sh

# 3. Benchmark all three: speed, memory, and reliability
slmlab bench --models models/*q4_k_m.gguf models/*q5_k_m.gguf models/*q8_0.gguf --gpu-layers -1

# Results land in results/bench.json and results/REPORT.md
```

Evaluate a single model, or a running `llama-server`:

```bash
slmlab eval --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf --out results/q4.json
slmlab eval --backend server --url http://127.0.0.1:8080
slmlab eval --model models/qwen2.5-1.5b-instruct-q4_k_m.gguf --suites cross_talk --unscoped   # see cross-talk without scoping
```

## Results

> Run `slmlab bench` on your hardware and paste `results/REPORT.md` here. The report includes speed and memory per quantization, pass rates per suite, the long-context recall curve, and sample failures with the model's actual replies.

## Project structure

```text
slmlab/
├── backends/        # llama.cpp (in-process), OpenAI-compatible server, simulated
├── rag.py           # BM25 retriever with session scoping and confidence gating
├── evals.py         # reliability suites, deterministic checks, runner, summaries
├── bench.py         # quantization benchmark: speed, memory, reliability per GGUF
├── report.py        # Markdown report renderer
└── cli.py           # slmlab eval | bench | report | demo
tests/               # 25 tests: retriever, harness vs. known failures, bench, CLI, HTTP backend
scripts/             # model download helper
```

## Roadmap

- Sweep context size (`n_ctx`) and GPU offload to map where recall and speed fall off
- Multimodal (VLM) scenarios using llama.cpp's vision support
- Larger, paraphrased scenario sets to reduce sensitivity to exact wording
- Compare against llama.cpp's native `llama-bench` numbers

## Author

**Yukta Dandekar** · [LinkedIn](https://www.linkedin.com/in/yuktadandekar) · [GitHub](https://github.com/yukta28)

MIT License
